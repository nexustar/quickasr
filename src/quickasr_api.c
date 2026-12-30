//go:build !quickasr_system

/*
 * quickasr_api.c - the public C API (quickasr.h) over the qwen_* runtime
 *
 * The runtime keeps process-wide state (thread pool, kernel scratch
 * buffers, --device), so one inference runs at a time: g_busy. A stream
 * runs qwen_transcribe_stream_live() on its own thread over a live audio
 * buffer the caller fills; its updates are merged into one pending
 * (commit, tail) pair that quickasr_stream_next() hands out.
 *
 * Lock order: g_mu, then a stream's mu or its live buffer's mutex.
 */

#include "quickasr_cpu.h"
/* Callers get an error on a CPU that lacks what the library was built for (check_cpu),
 * so nothing here may need it */
QA_ANY_CPU_BEGIN

#include "quickasr.h"
#include "qwen_asr.h"
#include "quickasr_audio.h"
#include "quickasr_kernels.h"
#include "quickasr_fs.h"
#include "quickasr_gguf.h"
#include "quickasr_lang.h"
#include "quickasr_models.h"
#include "quickasr_resample.h"
#include "cohere_asr.h"
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

#ifndef QUICKASR_VERSION_STR
#define QUICKASR_VERSION_STR "dev"
#endif

/* Inference threads get this much stack whatever thread calls in (Rust's
 * threads have 2 MB, macOS secondary threads 512 KB). */
#define QA_STACK_SIZE ((size_t)8 << 20)

/* ========================================================================
 * Errors, process state
 * ======================================================================== */

static _Thread_local char g_err[1024];

static int fail(int code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof(g_err), fmt, ap);
    va_end(ap);
    return code;
}

/* The same with ": <detail>" appended (the last line the library logged on
 * the thread that did the work), when there is one. */
static int fail_d(int code, const char *detail, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof(g_err), fmt, ap);
    va_end(ap);
    if (detail && detail[0]) {
        size_t n = strlen(g_err);
        snprintf(g_err + n, sizeof(g_err) - n, ": %s", detail);
    }
    return code;
}

/* First in what needs no model but calls into the rest of the library; what takes a
 * model has passed it. */
static int check_cpu(void) {
    char missing[160];
    if (!qa_cpu_missing(missing, sizeof(missing))) return QUICKASR_OK;
    return fail(QUICKASR_ERR_UNSUPPORTED, "this CPU lacks %s, which this build of quickasr needs", missing);
}

#define CHECK_CPU()                                \
    do {                                           \
        int cpu_rc_ = check_cpu();                 \
        if (cpu_rc_ != QUICKASR_OK) return cpu_rc_; \
    } while (0)

#define GPU_FAILED_MSG "a GPU computation failed (out of GPU memory?); free the model and " \
                       "load it again, or load it on the CPU"

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_busy;          /* an inference is running (guarded by g_mu) */
static int g_threads_set;   /* the thread pool was sized (guarded by g_mu) */

static void init_threads_locked(void) {
    if (!g_threads_set) {
        qwen_set_threads(qwen_get_num_cpus());
        g_threads_set = 1;
    }
}

static int acquire(void) {
    pthread_mutex_lock(&g_mu);
    if (g_busy) {
        pthread_mutex_unlock(&g_mu);
        return fail(QUICKASR_ERR_BUSY, "another transcription or stream is running in this process");
    }
    g_busy = 1;
    init_threads_locked();
    pthread_mutex_unlock(&g_mu);
    return QUICKASR_OK;
}

static void release(void) {
    pthread_mutex_lock(&g_mu);
    g_busy = 0;
    pthread_mutex_unlock(&g_mu);
}

static int spawn(pthread_t *t, void *(*fn)(void *), void *arg) {
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, QA_STACK_SIZE);
    int rc = pthread_create(t, &at, fn, arg);
    pthread_attr_destroy(&at);
    return rc;
}

/* Option structs: defaults, then the caller's first struct_size bytes. */
#define PARAMS_INIT(T, p, size, defaults)                         \
    do {                                                           \
        if (!(p) || (size) < sizeof(uint32_t)) return;             \
        T d_;                                                      \
        defaults(&d_);                                             \
        memset((p), 0, (size));                                    \
        memcpy((p), &d_, (size) < sizeof(d_) ? (size) : sizeof(d_)); \
        (p)->struct_size = (uint32_t)(size);                       \
    } while (0)

#define PARAMS_READ(T, dst, src, defaults)                                     \
    do {                                                                        \
        defaults(dst);                                                          \
        if (src) {                                                              \
            if ((src)->struct_size < sizeof(uint32_t))                          \
                return fail(QUICKASR_ERR_INVALID, #T ".struct_size is not set (call " #T "_init)"); \
            size_t n_ = (src)->struct_size < sizeof(T) ? (src)->struct_size : sizeof(T); \
            memcpy((dst), (src), n_);                                           \
        }                                                                       \
    } while (0)

typedef struct {
    char *s;
    size_t n, cap;
} sbuf_t;

static int sb_reserve(sbuf_t *b, size_t n) {
    if (n + 1 <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < n + 1) cap *= 2;
    char *s = (char *)realloc(b->s, cap);
    if (!s) return -1;
    b->s = s;
    b->cap = cap;
    return 0;
}

static int sb_append(sbuf_t *b, const char *s) {
    size_t k = strlen(s);
    if (sb_reserve(b, b->n + k) != 0) return -1;
    memcpy(b->s + b->n, s, k + 1);
    b->n += k;
    return 0;
}

static void sb_clear(sbuf_t *b) {
    b->n = 0;
    if (b->s) b->s[0] = '\0';
}

static const char *nonempty(const char *s) { return s && s[0] ? s : NULL; }

/* ========================================================================
 * Library
 * ======================================================================== */

const char *quickasr_version(void) { return QUICKASR_VERSION_STR; }

int quickasr_api_version(void) { return QUICKASR_API_VERSION; }

const char *quickasr_last_error(void) { return g_err; }

const char *quickasr_status_name(int status) {
    switch (status) {
    case QUICKASR_OK: return "QUICKASR_OK";
    case QUICKASR_TIMEOUT: return "QUICKASR_TIMEOUT";
    case QUICKASR_END: return "QUICKASR_END";
    case QUICKASR_ERR_INVALID: return "QUICKASR_ERR_INVALID";
    case QUICKASR_ERR_UNSUPPORTED: return "QUICKASR_ERR_UNSUPPORTED";
    case QUICKASR_ERR_LOAD: return "QUICKASR_ERR_LOAD";
    case QUICKASR_ERR_BUSY: return "QUICKASR_ERR_BUSY";
    case QUICKASR_ERR_STATE: return "QUICKASR_ERR_STATE";
    case QUICKASR_ERR_NOMEM: return "QUICKASR_ERR_NOMEM";
    case QUICKASR_ERR_FAILED: return "QUICKASR_ERR_FAILED";
    case QUICKASR_ERR_IO: return "QUICKASR_ERR_IO";
    case QUICKASR_ERR_CANCELLED: return "QUICKASR_ERR_CANCELLED";
    case QUICKASR_ERR_NOT_FOUND: return "QUICKASR_ERR_NOT_FOUND";
    default: return "QUICKASR_UNKNOWN";
    }
}

void quickasr_free(void *p) { free(p); }

void quickasr_set_log_level(int level) {
    qwen_verbose = level < 0 ? 0 : level > 2 ? 2 : level;
}

void quickasr_set_log_callback(quickasr_log_fn fn, void *userdata) {
    qa_set_log_callback(fn, userdata);
}

int quickasr_set_threads(int n_threads) {
    CHECK_CPU();
    if (n_threads < 0) return fail(QUICKASR_ERR_INVALID, "n_threads must be >= 0");
    pthread_mutex_lock(&g_mu);
    if (g_busy) {
        pthread_mutex_unlock(&g_mu);
        return fail(QUICKASR_ERR_BUSY, "cannot change threads while an inference runs");
    }
    qwen_set_threads(n_threads > 0 ? n_threads : qwen_get_num_cpus());
    g_threads_set = 1;
    pthread_mutex_unlock(&g_mu);
    return QUICKASR_OK;
}

/* A scratch file for qwen_list_devices(); msvcrt's tmpfile() writes to the
 * drive root, which needs admin rights. */
static FILE *scratch_file(void) {
#ifdef _WIN32
    char dir[MAX_PATH], path[MAX_PATH];
    if (!GetTempPathA(sizeof(dir), dir) || !GetTempFileNameA(dir, "qa", 0, path)) return NULL;
    return fopen(path, "w+bTD");   /* T: short-lived, D: deleted on close */
#else
    return tmpfile();
#endif
}

int quickasr_list_devices(char **out_json) {
    if (!out_json) return fail(QUICKASR_ERR_INVALID, "out_json is NULL");
    *out_json = NULL;
    CHECK_CPU();
    pthread_mutex_lock(&g_mu);
    init_threads_locked();
    pthread_mutex_unlock(&g_mu);
    FILE *f = scratch_file();
    if (!f) return fail(QUICKASR_ERR_IO, "cannot create a temporary file: %s", strerror(errno));
    qwen_list_devices(f, 1);
    long n = ftell(f);
    char *buf = n >= 0 ? (char *)malloc((size_t)n + 1) : NULL;
    if (!buf) {
        fclose(f);
        return fail(QUICKASR_ERR_NOMEM, "out of memory");
    }
    rewind(f);
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    while (got > 0 && (buf[got - 1] == '\n' || buf[got - 1] == '\r')) got--;
    buf[got] = '\0';
    *out_json = buf;
    return QUICKASR_OK;
}

/* ========================================================================
 * Audio helpers
 * ======================================================================== */

int quickasr_read_wav(const char *path, float **out_samples, size_t *out_n_samples) {
    if (!path || !out_samples || !out_n_samples)
        return fail(QUICKASR_ERR_INVALID, "NULL argument");
    *out_samples = NULL;
    *out_n_samples = 0;
    CHECK_CPU();
    int n = 0;
    qa_log_clear_last();
    float *x = qwen_load_wav(path, &n);
    if (!x) return fail_d(QUICKASR_ERR_IO, qa_log_last_line(), "cannot read %s as a PCM WAV file", path);
    *out_samples = x;
    *out_n_samples = (size_t)n;
    return QUICKASR_OK;
}

int quickasr_decode_wav(const void *data, size_t size, float **out_samples, size_t *out_n_samples) {
    if (!data || !out_samples || !out_n_samples)
        return fail(QUICKASR_ERR_INVALID, "NULL argument");
    *out_samples = NULL;
    *out_n_samples = 0;
    CHECK_CPU();
    int n = 0;
    qa_log_clear_last();
    float *x = qwen_parse_wav_buffer((const uint8_t *)data, size, &n);
    if (!x) return fail_d(QUICKASR_ERR_IO, qa_log_last_line(), "not a PCM WAV file");
    *out_samples = x;
    *out_n_samples = (size_t)n;
    return QUICKASR_OK;
}

/* ========================================================================
 * Model
 * ======================================================================== */

static void find_defaults(quickasr_find_params *p) {
    memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
}

void quickasr_find_params_init(quickasr_find_params *p, size_t struct_size) {
    PARAMS_INIT(quickasr_find_params, p, struct_size, find_defaults);
}

int quickasr_find_model(const char *name, const quickasr_find_params *params, char **out_path) {
    if (!out_path) return fail(QUICKASR_ERR_INVALID, "out_path is NULL");
    *out_path = NULL;
    CHECK_CPU();   /* before a download of GBs, too */
    quickasr_find_params p;
    PARAMS_READ(quickasr_find_params, &p, params, find_defaults);
    char path[4096];
    qa_log_clear_last();
    qa_download_t d = {qwen_verbose >= 1, p.cancel, p.progress, p.userdata, qa_log_has_callback()};
    switch (qa_model_dir(name, p.download ? &d : NULL, path, sizeof(path))) {
    case 0: break;
    case QA_MODEL_UNKNOWN:
        return fail(QUICKASR_ERR_INVALID, "no model \"%s\": not a directory or .gguf file, nor one of %s",
                    name ? name : "", qa_model_names());
    case QA_MODEL_MISSING:
        return fail(QUICKASR_ERR_NOT_FOUND, "model %s is not downloaded", nonempty(name) ? name : "(default)");
    case QA_MODEL_CANCELLED: return fail(QUICKASR_ERR_CANCELLED, "cancelled");
    default: return fail_d(QUICKASR_ERR_IO, qa_log_last_line(), "cannot get the model");
    }
    *out_path = strdup(path);
    return *out_path ? QUICKASR_OK : fail(QUICKASR_ERR_NOMEM, "out of memory");
}

static int sb_json_string(sbuf_t *b, const char *s) {
    int bad = sb_append(b, "\"");
    for (; *s; s++) {
        char c[3] = {*s == '"' || *s == '\\' ? '\\' : *s, 0, 0};
        if (c[0] != *s || *s == '\\') c[1] = *s;
        if ((unsigned char)*s >= 0x20) bad |= sb_append(b, c);
    }
    return bad | sb_append(b, "\"");
}

int quickasr_list_models(char **out_json) {
    if (!out_json) return fail(QUICKASR_ERR_INVALID, "out_json is NULL");
    *out_json = NULL;
    CHECK_CPU();
    sbuf_t b = {0};
    int bad = sb_append(&b, "[");
    qa_model_info_t m;
    for (int i = 0; qa_model_info(i, &m); i++) {
        bad |= sb_append(&b, i ? ",{\"name\":" : "{\"name\":") | sb_json_string(&b, m.name) |
               sb_append(&b, ",\"aliases\":[");
        for (const char *a = m.aliases; *a;) {
            char alias[64];
            size_t n = strcspn(a, " ");
            snprintf(alias, sizeof(alias), "%.*s", (int)n, a);
            bad |= (a != m.aliases ? sb_append(&b, ",") : 0) | sb_json_string(&b, alias);
            a += n + (a[n] == ' ');
        }
        char t[128];
        snprintf(t, sizeof(t), ",\"bytes\":%llu,\"downloaded\":%s,\"default\":%s,\"path\":", (unsigned long long)m.bytes,
                 m.downloaded ? "true" : "false", m.is_default ? "true" : "false");
        bad |= sb_append(&b, "],\"description\":") | sb_json_string(&b, m.note) | sb_append(&b, t) |
               sb_json_string(&b, m.path) | sb_append(&b, "}");
    }
    if (bad | sb_append(&b, "]")) {
        free(b.s);
        return fail(QUICKASR_ERR_NOMEM, "out of memory");
    }
    *out_json = b.s;
    return QUICKASR_OK;
}

struct quickasr_model {
    qwen_ctx_t *ctx;
    char *device;
    char languages[160];       /* codes its `language` options take, comma-separated */
    quickasr_stream *active;   /* stream running on it (guarded by g_mu) */
    int offline_running;       /* quickasr_transcribe running on it (guarded by g_mu) */
    quickasr_stats stats;      /* of the last call (guarded by g_mu) */
};

static void model_defaults(quickasr_model_params *p) {
    memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
    p->device = NULL;
    p->enc_window_sec = 8.0f;
}

void quickasr_model_params_init(quickasr_model_params *p, size_t struct_size) {
    PARAMS_INIT(quickasr_model_params, p, struct_size, model_defaults);
}

int quickasr_model_load(const char *model_dir, const quickasr_model_params *params,
                        quickasr_model **out_model) {
    if (!model_dir || !out_model) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    *out_model = NULL;
    CHECK_CPU();
    quickasr_model_params p;
    PARAMS_READ(quickasr_model_params, &p, params, model_defaults);
    if (p.enc_window_sec < 1.0f || p.enc_window_sec > 8.0f)
        return fail(QUICKASR_ERR_INVALID, "enc_window_sec must be in [1, 8], got %g", p.enc_window_sec);
    qa_stat_t st;
    if (qa_stat(model_dir, &st) != 0 || !(S_ISDIR(st.st_mode) || S_ISREG(st.st_mode)))
        return fail(QUICKASR_ERR_INVALID, "no model directory or .gguf file %s", model_dir);

    quickasr_model *m = (quickasr_model *)calloc(1, sizeof(*m));
    const char *dev = nonempty(p.device);
    if (!m || (dev && !(m->device = strdup(dev)))) {
        free(m);
        return fail(QUICKASR_ERR_NOMEM, "out of memory");
    }
    int rc = acquire();
    if (rc != QUICKASR_OK) {
        free(m->device);
        free(m);
        return rc;
    }
    qwen_device = dev ? m->device : QA_DEFAULT_DEVICE;   /* read only while loading, as the mmproj */
    qa_gguf_set_mmproj(p.mmproj);
    qa_log_clear_last();
    m->ctx = qa_load(model_dir);
    qwen_device = QA_DEFAULT_DEVICE;
    qa_gguf_set_mmproj(NULL);
    release();
    if (!m->ctx) {
        free(m->device);
        free(m);
        return fail_d(QUICKASR_ERR_LOAD, qa_log_last_line(), "cannot load a model from %s%s%s",
                      model_dir, dev ? " on device " : "", dev ? dev : "");
    }
    int frames = (int)(p.enc_window_sec * 100.0f + 0.5f);
    m->ctx->config.enc_n_window_infer = frames < 100 ? 100 : frames > 800 ? 800 : frames;
    qa_supported_languages(m->ctx, 0, m->languages, sizeof(m->languages));
    *out_model = m;
    return QUICKASR_OK;
}

static void stream_join(quickasr_stream *s);
static void stream_stop_flags(quickasr_stream *s);

void quickasr_model_free(quickasr_model *model) {
    if (!model) return;
    pthread_mutex_lock(&g_mu);
    quickasr_stream *s = model->active;
    pthread_mutex_unlock(&g_mu);
    if (s) {
        quickasr_stream_cancel(s);
        stream_join(s);
    }
    qwen_free(model->ctx);
    free(model->device);
    free(model);
}

int quickasr_model_cancel(quickasr_model *model) {
    if (!model) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    pthread_mutex_lock(&g_mu);
    if (model->active) {
        stream_stop_flags(model->active);
        qa_cancel(model->ctx);
    } else if (model->offline_running) {
        qa_cancel(model->ctx);
    }
    pthread_mutex_unlock(&g_mu);
    return QUICKASR_OK;
}

const char *quickasr_model_name(const quickasr_model *model) {
    if (!model) return NULL;
    if (model->ctx->cohere) return "cohere-transcribe-2";
    return model->ctx->config.enc_layers == 24 ? "qwen3-asr-1.7b" : "qwen3-asr-0.6b";
}

const char *quickasr_model_device(const quickasr_model *model) {
    if (!model) return NULL;
    int gpu = model->ctx->cohere ? cohere_on_gpu(model->ctx->cohere) : model->ctx->ggml_dec != NULL;
    return gpu ? "gpu" : "cpu";
}

const char *quickasr_model_languages(const quickasr_model *model) {
    if (!model) return NULL;
    return model->languages;
}

const char *quickasr_language_name(const char *language) {
    const qa_lang_t *l = qa_lang_find(language);
    return l ? l->name : NULL;
}

const char *quickasr_language_code(const char *language) {
    const qa_lang_t *l = qa_lang_find(language);
    return l ? l->code : NULL;
}

int quickasr_model_stats(const quickasr_model *model, quickasr_stats *out_stats) {
    if (!model || !out_stats) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    if (out_stats->struct_size < sizeof(uint32_t))
        return fail(QUICKASR_ERR_INVALID, "quickasr_stats.struct_size is not set");
    pthread_mutex_lock(&g_mu);
    quickasr_stats st = model->stats;
    pthread_mutex_unlock(&g_mu);
    uint32_t size = out_stats->struct_size;
    memcpy(out_stats, &st, size < sizeof(st) ? size : sizeof(st));
    out_stats->struct_size = size;
    return QUICKASR_OK;
}

/* Under g_mu, at the end of a call. */
static void save_stats_locked(quickasr_model *m) {
    qwen_ctx_t *ctx = m->ctx;
    memset(&m->stats, 0, sizeof(m->stats));
    m->stats.struct_size = sizeof(m->stats);
    m->stats.audio_ms = ctx->perf_audio_ms;
    m->stats.total_ms = ctx->perf_total_ms;
    m->stats.encode_ms = ctx->perf_encode_ms;
    m->stats.decode_ms = ctx->perf_decode_ms;
    m->stats.text_tokens = ctx->perf_text_tokens;
}

/* Language and prompt of a call; with g_busy held. */
static int apply_text_opts(qwen_ctx_t *ctx, const char *language, const char *prompt) {
    language = nonempty(language);
    prompt = nonempty(prompt);
    if (ctx->cohere && prompt)
        return fail(QUICKASR_ERR_UNSUPPORTED, "Cohere models take no prompt");
    if (qwen_set_force_language(ctx, language) != 0) {
        char supported[640];
        qa_supported_languages(ctx, 1, supported, sizeof(supported));
        return fail(QUICKASR_ERR_UNSUPPORTED, "language \"%s\" is not supported; supported: %s",
                    language, supported);
    }
    if (qwen_set_prompt(ctx, prompt) != 0)
        return fail(QUICKASR_ERR_NOMEM, "cannot set the prompt");
    qwen_set_token_callback(ctx, NULL, NULL);
    qwen_set_stream_update_callback(ctx, NULL, NULL);
    ctx->stream_log = 0;
    return QUICKASR_OK;
}

/* ========================================================================
 * Offline transcription
 * ======================================================================== */

static void transcribe_defaults(quickasr_transcribe_params *p) {
    memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
    p->segment_sec = 0.0f;
    p->search_sec = 3.0f;
    p->past_text = 0;
    p->skip_silence = 0;
    p->sample_rate = QWEN_SAMPLE_RATE;
}

void quickasr_transcribe_params_init(quickasr_transcribe_params *p, size_t struct_size) {
    PARAMS_INIT(quickasr_transcribe_params, p, struct_size, transcribe_defaults);
}

static int check_rate(int rate) {
    if (rate >= QA_RESAMPLE_MIN_RATE && rate <= QA_RESAMPLE_MAX_RATE) return QUICKASR_OK;
    return fail(QUICKASR_ERR_INVALID, "sample_rate must be in [%d, %d], got %d",
                QA_RESAMPLE_MIN_RATE, QA_RESAMPLE_MAX_RATE, rate);
}

typedef struct {
    qwen_ctx_t *ctx;
    const float *samples;
    int n_samples;
    char *text;
    char detail[512];   /* last line logged while it ran */
} offline_job_t;

static void *offline_main(void *arg) {
    offline_job_t *j = (offline_job_t *)arg;
    qa_log_clear_last();
    j->text = qwen_transcribe_audio(j->ctx, j->samples, j->n_samples);
    snprintf(j->detail, sizeof(j->detail), "%s", qa_log_last_line());
    return NULL;
}

/* Under g_busy: a model whose GPU failed takes no more work. */
static int check_gpu(qwen_ctx_t *ctx) {
    return qa_gpu_failed(ctx) ? fail(QUICKASR_ERR_FAILED, GPU_FAILED_MSG) : QUICKASR_OK;
}

int quickasr_transcribe(quickasr_model *model, const float *samples, size_t n_samples,
                        const quickasr_transcribe_params *params, char **out_text) {
    if (!model || !out_text || (!samples && n_samples))
        return fail(QUICKASR_ERR_INVALID, "NULL argument");
    *out_text = NULL;
    if (n_samples > INT_MAX) return fail(QUICKASR_ERR_INVALID, "audio too long");
    quickasr_transcribe_params p;
    PARAMS_READ(quickasr_transcribe_params, &p, params, transcribe_defaults);
    if (p.segment_sec < 0.0f || p.search_sec < 0.0f)
        return fail(QUICKASR_ERR_INVALID, "segment_sec and search_sec must be >= 0");
    int rc = check_rate(p.sample_rate);
    if (rc != QUICKASR_OK) return rc;
    if (p.cancel && __atomic_load_n(p.cancel, __ATOMIC_RELAXED))
        return fail(QUICKASR_ERR_CANCELLED, "cancelled");
    if ((double)n_samples * QWEN_SAMPLE_RATE / p.sample_rate < 1.0) {
        *out_text = strdup("");
        return *out_text ? QUICKASR_OK : fail(QUICKASR_ERR_NOMEM, "out of memory");
    }

    rc = acquire();
    if (rc != QUICKASR_OK) return rc;
    qwen_ctx_t *ctx = model->ctx;
    rc = check_gpu(ctx);
    if (rc == QUICKASR_OK) rc = apply_text_opts(ctx, p.language, p.prompt);
    float *resampled = NULL;
    if (rc == QUICKASR_OK && p.sample_rate != QWEN_SAMPLE_RATE) {
        int n = 0;
        qa_log_clear_last();
        resampled = qa_resample_16k(samples, n_samples, p.sample_rate, &n);
        if (!resampled) rc = fail_d(QUICKASR_ERR_NOMEM, qa_log_last_line(), "cannot resample the audio");
        samples = resampled;
        n_samples = (size_t)n;
    }
    if (rc != QUICKASR_OK) {
        release();
        return rc;
    }
    pthread_mutex_lock(&g_mu);
    qa_cancel_reset(ctx);
    model->offline_running = 1;
    pthread_mutex_unlock(&g_mu);
    ctx->cancel_flag = p.cancel;
    ctx->segment_sec = p.segment_sec;
    ctx->search_sec = p.search_sec;
    ctx->past_text_conditioning = p.past_text != 0;
    ctx->skip_silence = p.skip_silence != 0;

    offline_job_t job = {ctx, samples, (int)n_samples, NULL, ""};
    pthread_t t;
    if (spawn(&t, offline_main, &job) == 0) pthread_join(t, NULL);
    else offline_main(&job);
    free(resampled);

    pthread_mutex_lock(&g_mu);
    save_stats_locked(model);
    model->offline_running = 0;
    int cancelled = qa_cancelled(ctx);
    ctx->cancel_flag = NULL;   /* the caller's memory */
    g_busy = 0;
    pthread_mutex_unlock(&g_mu);
    if (!job.text) {
        if (qa_gpu_failed(ctx)) return fail(QUICKASR_ERR_FAILED, GPU_FAILED_MSG);
        if (cancelled) return fail(QUICKASR_ERR_CANCELLED, "cancelled");
        return fail_d(QUICKASR_ERR_FAILED, job.detail, "transcription failed");
    }
    *out_text = job.text;
    return QUICKASR_OK;
}

int quickasr_transcribe_s16(quickasr_model *model, const int16_t *samples, size_t n_samples,
                            const quickasr_transcribe_params *params, char **out_text) {
    if (!model || !out_text || (!samples && n_samples))
        return fail(QUICKASR_ERR_INVALID, "NULL argument");
    *out_text = NULL;
    if (n_samples > INT_MAX) return fail(QUICKASR_ERR_INVALID, "audio too long");
    float *x = (float *)malloc((n_samples ? n_samples : 1) * sizeof(float));
    if (!x) return fail(QUICKASR_ERR_NOMEM, "out of memory");
    for (size_t i = 0; i < n_samples; i++) x[i] = samples[i] / 32768.0f;
    int rc = quickasr_transcribe(model, x, n_samples, params, out_text);
    free(x);
    return rc;
}

/* ========================================================================
 * Streaming
 * ======================================================================== */

struct quickasr_stream {
    quickasr_model *model;     /* used only while running */
    qwen_ctx_t *ctx;
    int running;               /* the decoding thread holds the process (guarded by g_mu) */
    qwen_live_audio_t *live;
    pthread_mutex_t push_mu;   /* one push or finish at a time */
    qa_resampler_t *resampler; /* NULL: the audio is 16 kHz */
    pthread_t thread;
    int started, joined;

    pthread_mutex_t mu;
    pthread_cond_t cv;
    sbuf_t commit, tail;       /* pending update (worker writes) */
    sbuf_t out_commit, out_tail; /* last update handed out (reader owns) */
    int dirty;                 /* commit/tail not read yet */
    int oom;
    int input_done;            /* finish or cancel was called */
    int cancelled;
    int done;                  /* the decoding thread is over */
    int failed;
    char error[600];           /* why it failed */
    char *text;
};

static void stream_defaults(quickasr_stream_params *p) {
    memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
    p->chunk_sec = 2.0f;
    p->max_new_tokens = 32;
    p->skip_silence = 1;
    p->speech_gate = 0.5f;
    p->idle_flush_ms = 800;
    p->pause_reset_ms = 3000;
    p->past_text = 1;
    p->sample_rate = QWEN_SAMPLE_RATE;
}

void quickasr_stream_params_init(quickasr_stream_params *p, size_t struct_size) {
    PARAMS_INIT(quickasr_stream_params, p, struct_size, stream_defaults);
}

/* Decoding thread: one update per step that changed something. */
static void on_update(const char *commit, const char *tail, void *userdata) {
    quickasr_stream *s = (quickasr_stream *)userdata;
    pthread_mutex_lock(&s->mu);
    if (s->cancelled) {   /* text after a cancel is dropped */
        pthread_mutex_unlock(&s->mu);
        return;
    }
    if (sb_append(&s->commit, commit) != 0) s->oom = 1;
    sb_clear(&s->tail);
    if (sb_append(&s->tail, tail) != 0) s->oom = 1;
    s->dirty = 1;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

static void *stream_main(void *arg) {
    quickasr_stream *s = (quickasr_stream *)arg;
    quickasr_model *m = s->model;
    qa_log_clear_last();
    char *text = qwen_transcribe_stream_live(m->ctx, s->live);
    qwen_set_stream_update_callback(m->ctx, NULL, NULL);
    int gpu_failed = qa_gpu_failed(m->ctx);
    char detail[512];
    snprintf(detail, sizeof(detail), "%s", qa_log_last_line());

    /* Free the process for the next inference before the reader sees END. */
    pthread_mutex_lock(&g_mu);
    save_stats_locked(m);
    if (m->active == s) m->active = NULL;
    s->running = 0;
    g_busy = 0;
    pthread_mutex_unlock(&g_mu);

    pthread_mutex_lock(&s->mu);
    s->text = text;
    s->failed = gpu_failed || (!text && !s->cancelled) || s->oom;
    if (gpu_failed)
        snprintf(s->error, sizeof(s->error), "%s", GPU_FAILED_MSG);
    else if (s->oom)
        snprintf(s->error, sizeof(s->error), "out of memory");
    else
        snprintf(s->error, sizeof(s->error), "streaming failed%s%s", detail[0] ? ": " : "", detail);
    s->done = 1;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
    return NULL;
}

static void stream_destroy(quickasr_stream *s) {
    if (s->live) qwen_live_audio_free(s->live);
    qa_resampler_free(s->resampler);
    pthread_mutex_destroy(&s->push_mu);
    pthread_mutex_destroy(&s->mu);
    pthread_cond_destroy(&s->cv);
    free(s->commit.s);
    free(s->tail.s);
    free(s->out_commit.s);
    free(s->out_tail.s);
    free(s->text);
    free(s);
}

int quickasr_stream_start(quickasr_model *model, const quickasr_stream_params *params,
                          quickasr_stream **out_stream) {
    if (!model || !out_stream) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    *out_stream = NULL;
    quickasr_stream_params p;
    PARAMS_READ(quickasr_stream_params, &p, params, stream_defaults);
    if (p.chunk_sec < 1.0f || p.chunk_sec > 8.0f)
        return fail(QUICKASR_ERR_INVALID, "chunk_sec must be in [1, 8], got %g", p.chunk_sec);
    if (p.max_new_tokens <= 0)
        return fail(QUICKASR_ERR_INVALID, "max_new_tokens must be > 0");
    if (p.speech_gate < 0.0f || p.speech_gate > 1.0f)
        return fail(QUICKASR_ERR_INVALID, "speech_gate must be in [0, 1]");
    if (p.idle_flush_ms < 0 || p.pause_reset_ms < 0)
        return fail(QUICKASR_ERR_INVALID, "idle_flush_ms and pause_reset_ms must be >= 0");
    int rc = check_rate(p.sample_rate);
    if (rc != QUICKASR_OK) return rc;

    quickasr_stream *s = (quickasr_stream *)calloc(1, sizeof(*s));
    if (!s) return fail(QUICKASR_ERR_NOMEM, "out of memory");
    pthread_mutex_init(&s->push_mu, NULL);
    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->cv, NULL);
    s->model = model;
    s->live = qa_live_audio_new();
    if (p.sample_rate != QWEN_SAMPLE_RATE) s->resampler = qa_resampler_new(p.sample_rate, QWEN_SAMPLE_RATE);
    if (!s->live || (!s->resampler && p.sample_rate != QWEN_SAMPLE_RATE) || sb_reserve(&s->commit, 0) || sb_reserve(&s->tail, 0) ||
        sb_reserve(&s->out_commit, 0) || sb_reserve(&s->out_tail, 0)) {
        stream_destroy(s);
        return fail(QUICKASR_ERR_NOMEM, "out of memory");
    }
    s->commit.s[0] = s->tail.s[0] = s->out_commit.s[0] = s->out_tail.s[0] = '\0';

    rc = acquire();
    if (rc != QUICKASR_OK) {
        stream_destroy(s);
        return rc;
    }
    qwen_ctx_t *ctx = model->ctx;
    rc = check_gpu(ctx);
    if (rc == QUICKASR_OK) rc = apply_text_opts(ctx, p.language, p.prompt);
    if (rc != QUICKASR_OK) {
        release();
        stream_destroy(s);
        return rc;
    }
    s->ctx = ctx;
    ctx->stream_chunk_sec = p.chunk_sec;
    ctx->stream_max_new_tokens = p.max_new_tokens;
    ctx->skip_silence = p.skip_silence != 0;
    ctx->stream_speech_gate = p.speech_gate;
    ctx->stream_idle_flush_ms = p.idle_flush_ms;
    ctx->stream_pause_reset_ms = p.pause_reset_ms;
    ctx->past_text_conditioning = p.past_text != 0;
    ctx->stream_log = qwen_verbose >= 1;
    qwen_set_stream_update_callback(ctx, on_update, s);

    pthread_mutex_lock(&g_mu);
    qa_cancel_reset(ctx);
    model->active = s;
    s->running = 1;
    pthread_mutex_unlock(&g_mu);
    if (spawn(&s->thread, stream_main, s) != 0) {
        qwen_set_stream_update_callback(ctx, NULL, NULL);
        pthread_mutex_lock(&g_mu);
        model->active = NULL;
        s->running = 0;
        g_busy = 0;
        pthread_mutex_unlock(&g_mu);
        stream_destroy(s);
        return fail(QUICKASR_ERR_FAILED, "cannot start the decoding thread");
    }
    s->started = 1;
    *out_stream = s;
    return QUICKASR_OK;
}

static int push_check(quickasr_stream *s) {
    pthread_mutex_lock(&s->mu);
    int input_done = s->input_done, done = s->done;
    pthread_mutex_unlock(&s->mu);
    if (input_done) return fail(QUICKASR_ERR_STATE, "audio pushed after finish or cancel");
    if (done) return fail(QUICKASR_ERR_STATE, "the stream has ended");
    return QUICKASR_OK;
}

/* Under push_mu: hand samples, or with `end` the resampler's rest, to the stream. */
static int push_locked(quickasr_stream *s, const float *samples, size_t n, int end) {
    if (s->resampler) {
        samples = qa_resampler_run(s->resampler, samples, n, end, &n);
        if (!samples) return fail(QUICKASR_ERR_NOMEM, "out of memory");
    }
    if (n > 0 && qa_live_audio_push(s->live, samples, (int64_t)n) != 0)
        return fail(QUICKASR_ERR_NOMEM, "out of memory");
    return QUICKASR_OK;
}

int quickasr_stream_push(quickasr_stream *stream, const float *samples, size_t n_samples) {
    if (!stream || (!samples && n_samples)) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    pthread_mutex_lock(&stream->push_mu);
    int rc = push_check(stream);
    if (rc == QUICKASR_OK && n_samples > 0) rc = push_locked(stream, samples, n_samples, 0);
    pthread_mutex_unlock(&stream->push_mu);
    return rc;
}

int quickasr_stream_push_s16(quickasr_stream *stream, const int16_t *samples, size_t n_samples) {
    if (!stream || (!samples && n_samples)) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    pthread_mutex_lock(&stream->push_mu);
    int rc = push_check(stream);
    float buf[4096];
    while (rc == QUICKASR_OK && n_samples > 0) {
        size_t k = n_samples < 4096 ? n_samples : 4096;
        for (size_t i = 0; i < k; i++) buf[i] = samples[i] / 32768.0f;
        rc = push_locked(stream, buf, k, 0);
        samples += k;
        n_samples -= k;
    }
    pthread_mutex_unlock(&stream->push_mu);
    return rc;
}

int quickasr_stream_finish(quickasr_stream *stream) {
    if (!stream) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    int rc = QUICKASR_OK;
    pthread_mutex_lock(&stream->push_mu);
    pthread_mutex_lock(&stream->mu);
    int first = !stream->input_done;
    stream->input_done = 1;
    pthread_mutex_unlock(&stream->mu);
    if (first && stream->resampler) rc = push_locked(stream, NULL, 0, 1);
    qa_live_audio_end(stream->live, 0);
    pthread_mutex_unlock(&stream->push_mu);
    return rc;
}

/* Mark cancelled and end the input; the caller stops the step in progress
 * (qa_cancel) if the stream is still running. */
static void stream_stop_flags(quickasr_stream *s) {
    pthread_mutex_lock(&s->mu);
    s->input_done = 1;
    if (!s->done) s->cancelled = 1;
    pthread_mutex_unlock(&s->mu);
    qa_live_audio_end(s->live, 1);
}

int quickasr_stream_cancel(quickasr_stream *stream) {
    if (!stream) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    stream_stop_flags(stream);
    /* Only while running: once it is over, its model may run something else. */
    pthread_mutex_lock(&g_mu);
    if (stream->running) qa_cancel(stream->ctx);
    pthread_mutex_unlock(&g_mu);
    return QUICKASR_OK;
}

int quickasr_stream_next(quickasr_stream *stream, int timeout_ms,
                         const char **commit, const char **tail) {
    if (commit) *commit = NULL;
    if (tail) *tail = NULL;
    if (!stream) return fail(QUICKASR_ERR_INVALID, "NULL argument");
    struct timespec deadline = {0, 0};
    if (timeout_ms > 0) {
        struct timeval tv;
        gettimeofday(&tv, NULL);
        int64_t us = (int64_t)tv.tv_sec * 1000000 + tv.tv_usec + (int64_t)timeout_ms * 1000;
        deadline.tv_sec = (time_t)(us / 1000000);
        deadline.tv_nsec = (long)(us % 1000000) * 1000;
    }
    quickasr_stream *s = stream;
    pthread_mutex_lock(&s->mu);
    for (;;) {
        if (s->dirty) {
            sbuf_t t = s->out_commit; s->out_commit = s->commit; s->commit = t;
            t = s->out_tail; s->out_tail = s->tail; s->tail = t;
            sb_clear(&s->commit);
            s->dirty = 0;
            if (commit) *commit = s->out_commit.s;
            if (tail) *tail = s->out_tail.s;
            pthread_mutex_unlock(&s->mu);
            return QUICKASR_OK;
        }
        if (s->done) {
            int failed = s->failed;
            if (failed) fail(QUICKASR_ERR_FAILED, "%s", s->error);
            pthread_mutex_unlock(&s->mu);
            return failed ? QUICKASR_ERR_FAILED : QUICKASR_END;
        }
        if (timeout_ms == 0) break;
        if (timeout_ms < 0) {
            pthread_cond_wait(&s->cv, &s->mu);
        } else if (pthread_cond_timedwait(&s->cv, &s->mu, &deadline) == ETIMEDOUT) {
            if (!s->dirty && !s->done) break;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return QUICKASR_TIMEOUT;
}

const char *quickasr_stream_text(quickasr_stream *stream) {
    if (!stream) return NULL;
    pthread_mutex_lock(&stream->mu);
    const char *text = stream->done ? stream->text : NULL;
    pthread_mutex_unlock(&stream->mu);
    return text;
}

static void stream_join(quickasr_stream *s) {
    if (s->started && !s->joined) {
        pthread_join(s->thread, NULL);
        s->joined = 1;
    }
}

void quickasr_stream_free(quickasr_stream *stream) {
    if (!stream) return;
    quickasr_stream_cancel(stream);
    stream_join(stream);
    stream_destroy(stream);
}

QA_ANY_CPU_END
