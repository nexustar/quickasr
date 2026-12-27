//go:build !quickasr_system

/*
 * qwen_ggml.c - encoder and decoder on a ggml GPU (--device)
 *
 * The same computation as qwen_encoder_forward and qwen_decoder_forward,
 * built as a ggml graph per call. Weights are converted to f16 once at load;
 * the decoder KV cache is f16 on the device and indexed like the CPU one, so
 * callers keep moving ctx->kv_cache_len to reuse or drop a prefix.
 */

#ifdef USE_GGML

#define _GNU_SOURCE   /* dladdr */
#include "qwen_ggml.h"
#include "quickasr_kernels.h"
#include "quickasr_safetensors.h"
#include "quickasr_fs.h"
#include "quickasr_models.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#ifdef GGML_BACKEND_DL
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

#define GRAPH_MAX 8192

typedef struct {
    struct ggml_tensor *wq, *wk, *wv, *wo;
    struct ggml_tensor *q_norm, *k_norm, *in_norm, *post_norm;
    struct ggml_tensor *gate, *up, *down;
} gdec_layer_t;

typedef struct {
    ggml_backend_t dev, cpu;
    ggml_backend_sched_t sched;
    struct ggml_context *probe_ctx;
    struct ggml_cgraph *probe;      /* empty graph, see compute() */

    qa_ggml_files_t *files;
    struct ggml_context *wctx;
    ggml_backend_buffer_t wbuf;
    struct ggml_tensor *tok_emb;    /* [dim, vocab] f16 or Q8_0, tied lm_head */
    /* decoder layer weights: f16, or Q8_0 for an int8 model */
    struct ggml_tensor *norm;
    gdec_layer_t layers[QWEN_MAX_DEC_LAYERS];

    struct ggml_context *kvctx;
    ggml_backend_buffer_t kvbuf;
    struct ggml_tensor *k[QWEN_MAX_DEC_LAYERS], *v[QWEN_MAX_DEC_LAYERS];
    int kv_max;

    void *meta;                     /* graph-building arena */
    size_t meta_size;
    ggml_fp16_t *mask;
    size_t mask_cap;
    float *logits;                  /* [rows][vocab] */
    size_t logits_cap;

    /* Encoder, on the same device unless QWEN_GPU_ENC=0 */
    struct ggml_context *ectx;
    ggml_backend_buffer_t ebuf;
    struct ggml_tensor *c1w, *c1b, *c2w, *c2b, *c3w, *c3b, *conv_out;
    struct ggml_tensor *ln_post_w, *ln_post_b, *p1w, *p1b, *p2w, *p2b;
    struct {
        struct ggml_tensor *wq, *bq, *wk, *bk, *wv, *bv, *wo, *bo;
        struct ggml_tensor *ln1_w, *ln1_b, *fc1, *b1, *fc2, *b2, *ln2_w, *ln2_b;
    } enc[QWEN_MAX_ENC_LAYERS];
    int no_stem;                    /* warmup: encoder graphs without the convolutions */
} gdec_t;

static int upload_f32_as_f16(struct ggml_tensor *t, const float *src) {
    size_t n = (size_t)ggml_nelements(t);
    const size_t chunk = 1 << 20;
    ggml_fp16_t *h = (ggml_fp16_t *)malloc(chunk * sizeof(ggml_fp16_t));
    if (!h) return -1;
    for (size_t off = 0; off < n; off += chunk) {
        size_t m = n - off < chunk ? n - off : chunk;
        ggml_fp32_to_fp16_row(src + off, h, (int64_t)m);
        ggml_backend_tensor_set(t, h, off * sizeof(ggml_fp16_t), m * sizeof(ggml_fp16_t));
    }
    free(h);
    return 0;
}

static void upload_f32(struct ggml_tensor *t, const float *src) {
    ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t));
}

static int upload_bf16(struct ggml_tensor *t, const uint16_t *src) {
    size_t n = (size_t)ggml_nelements(t);
    const size_t chunk = 1 << 20;
    float *f = (float *)malloc(chunk * sizeof(float));
    ggml_fp16_t *h = (ggml_fp16_t *)malloc(chunk * sizeof(ggml_fp16_t));
    if (!f || !h) { free(f); free(h); return -1; }
    for (size_t off = 0; off < n; off += chunk) {
        size_t m = n - off < chunk ? n - off : chunk;
        ggml_bf16_to_fp32_row((const ggml_bf16_t *)src + off, f, (int64_t)m);
        ggml_fp32_to_fp16_row(f, h, (int64_t)m);
        ggml_backend_tensor_set(t, h, off * sizeof(ggml_fp16_t), m * sizeof(ggml_fp16_t));
    }
    free(f);
    free(h);
    return 0;
}

/* An int8 model's weight as ggml Q8_0: per 32 weights an fp16 scale and the
 * 32 int8 values. Rows first_row, first_row + row_step, ... of w (gate and up
 * are interleaved in the fused matrix). */
static int upload_q8(struct ggml_tensor *t, const qwen_q8_t *w, int first_row, int row_step) {
    int rows = (int)t->ne[1], cols = (int)t->ne[0], nb = cols / QWEN_Q8_BLOCK;
    size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, cols);
    if (cols != w->cols || row_bytes != (size_t)nb * (2 + QWEN_Q8_BLOCK)) return -1;
    if (w->blk && !w->blk2 && row_step == 1) {   /* already Q8_0, rows in order */
        ggml_backend_tensor_set(t, w->blk + (size_t)first_row * row_bytes, 0, (size_t)rows * row_bytes);
        return 0;
    }
    const int chunk_rows = 256;
    uint8_t *buf = (uint8_t *)malloc((size_t)chunk_rows * row_bytes);
    if (!buf) return -1;
    for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
        int n = rows - r0 < chunk_rows ? rows - r0 : chunk_rows;
        for (int r = 0; r < n; r++) {
            size_t src = (size_t)(first_row + (size_t)(r0 + r) * row_step);
            if (w->blk) {
                memcpy(buf + (size_t)r * row_bytes, qwen_q80_row(w->blk, w->blk2, row_bytes, (int)src), row_bytes);
                continue;
            }
            const int8_t *qs = w->qs + src * cols;
            const float *d = w->d + src * nb;
            uint8_t *out = buf + (size_t)r * row_bytes;
            for (int b = 0; b < nb; b++) {
                ggml_fp16_t h = ggml_fp32_to_fp16(d[b]);
                memcpy(out, &h, 2);
                memcpy(out + 2, qs + (size_t)b * QWEN_Q8_BLOCK, QWEN_Q8_BLOCK);
                out += 2 + QWEN_Q8_BLOCK;
            }
        }
        ggml_backend_tensor_set(t, buf, (size_t)r0 * row_bytes, (size_t)n * row_bytes);
    }
    free(buf);
    return 0;
}

struct qa_ggml_files {
    multi_safetensors_t *ms;
    ggml_backend_buffer_t buf[SAFETENSORS_MAX_SHARDS];   /* a file used in place, or NULL */
    size_t lo[SAFETENSORS_MAX_SHARDS], hi[SAFETENSORS_MAX_SHARDS];   /* the part of it that is */
    size_t in_place;
};

qa_ggml_files_t *qa_ggml_files_new(ggml_backend_t dev, void *safetensors) {
    qa_ggml_files_t *f = (qa_ggml_files_t *)calloc(1, sizeof(*f));
    if (!f) return NULL;
    f->ms = (multi_safetensors_t *)safetensors;
    ggml_backend_dev_t d = ggml_backend_get_device(dev);
    struct ggml_backend_dev_props props;
    ggml_backend_dev_get_props(d, &props);
    const char *copy = getenv("QUICKASR_GPU_COPY");
    if (!f->ms || !props.caps.buffer_from_host_ptr || (copy && copy[0] == '1')) return f;
    for (int i = 0; i < f->ms->num_shards; i++) {
        safetensors_file_t *sf = f->ms->shards[i];
        /* Only the pages from the first Q8_0 tensor to the last: what lies outside
         * (the token embeddings of a Qwen3-ASR file) is copied, and a page of the
         * device buffer that the CPU has read stays in the process for good */
        size_t biggest = 0, lo = sf->file_size, hi = 0, pg = multi_safetensors_page_size();
        for (int k = 0; k < sf->num_tensors; k++) {
            const safetensor_t *t = &sf->tensors[k];
            if (t->dtype != DTYPE_Q8_0 || !t->ptr) continue;
            size_t off = (size_t)((const char *)t->ptr - (const char *)sf->data);
            if (t->data_size > biggest) biggest = t->data_size;
            if (off < lo) lo = off;
            if (off + t->data_size > hi) hi = off + t->data_size;
        }
        if (!biggest) continue;
        lo = lo / pg * pg;
        hi = (hi + pg - 1) / pg * pg;
        if (hi > sf->file_size) hi = sf->file_size;
        f->buf[i] = ggml_backend_dev_buffer_from_host_ptr(d, (char *)sf->data + lo, hi - lo, biggest);
        f->lo[i] = lo;
        f->hi[i] = hi;
    }
    return f;
}

void qa_ggml_files_free(qa_ggml_files_t *f) {
    if (!f) return;
    if (qwen_verbose >= 2 && f->in_place)
        qa_log("ggml: %.0f MB of weights used in place\n", f->in_place / 1048576.0);
    for (int i = 0; i < SAFETENSORS_MAX_SHARDS; i++)
        if (f->buf[i]) ggml_backend_buffer_free(f->buf[i]);
    free(f);
}

/* The file [p, p + n) lies in, or -1 */
static int files_shard(const qa_ggml_files_t *f, const void *p, size_t n) {
    for (int i = 0; f && f->ms && p && i < f->ms->num_shards; i++) {
        const char *base = (const char *)f->ms->shards[i]->data;
        size_t size = f->ms->shards[i]->file_size;
        if (base && (const char *)p >= base && (size_t)((const char *)p - base) <= size &&
            n <= size - (size_t)((const char *)p - base))
            return i;
    }
    return -1;
}

/* Copied to the device: the file pages are not needed any more, except those
 * that back a device buffer. */
static void files_drop(qa_ggml_files_t *f, const void *p, size_t n) {
    int s = files_shard(f, p, n);
    if (s < 0) return;
    if (f->buf[s]) {
        size_t off = (size_t)((const char *)p - (const char *)f->ms->shards[s]->data);
        if (off + n > f->lo[s] && off < f->hi[s]) {
            if (off >= f->lo[s]) return;
            n = f->lo[s] - off;   /* the part before the buffer */
        }
    }
    multi_safetensors_drop(f->ms, p, n);
}

static void files_drop_q8(qa_ggml_files_t *f, const qwen_q8_t *q) {
    size_t nb = (size_t)q->cols / QWEN_Q8_BLOCK;
    if (q->blk && !q->blk2) files_drop(f, q->blk, (size_t)q->rows * nb * QWEN_Q80_BLOCK_BYTES);
    if (q->qs) files_drop(f, q->qs, (size_t)q->rows * q->cols);
    if (q->d) files_drop(f, q->d, (size_t)q->rows * nb * sizeof(float));
}

struct ggml_tensor *qa_ggml_new_w(qa_ggml_files_t *f, struct ggml_context *c, const qwen_w_t *w) {
    int q8 = qwen_q8_set(&w->q);
    struct ggml_tensor *t = ggml_new_tensor_2d(c, q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, w->in, w->out);
    if (t && q8 && w->q.blk && !w->q.blk2 && w->q.rows == w->out) {
        int s = files_shard(f, w->q.blk, ggml_nbytes(t));
        if (s >= 0 && f->buf[s] &&
            (size_t)((const char *)w->q.blk - (const char *)f->ms->shards[s]->data) >= f->lo[s] &&
            ggml_backend_tensor_alloc(f->buf[s], t, (void *)w->q.blk) == GGML_STATUS_SUCCESS)
            f->in_place += ggml_nbytes(t);
    }
    return t;
}

int qa_ggml_upload_w(qa_ggml_files_t *f, struct ggml_tensor *t, const qwen_w_t *w) {
    if (t->ne[0] != w->in || t->ne[1] != w->out) return -1;
    if (qwen_q8_set(&w->q)) {
        if (t->type != GGML_TYPE_Q8_0) return -1;
        if (t->data == (const void *)w->q.blk) return 0;   /* used in place */
        if (upload_q8(t, &w->q, 0, 1)) return -1;
        files_drop_q8(f, &w->q);
        return 0;
    }
    if (t->type != GGML_TYPE_F16 || !w->h || upload_bf16(t, w->h)) return -1;
    files_drop(f, w->h, (size_t)w->in * w->out * sizeof(uint16_t));
    return 0;
}

static int kv_alloc(gdec_t *g, const qwen_config_t *cfg, int kv_max) {
    int kv_dim = cfg->dec_kv_heads * cfg->dec_head_dim;
    struct ggml_init_params p = { (size_t)2 * cfg->dec_layers * ggml_tensor_overhead(), NULL, true };
    struct ggml_context *c = ggml_init(p);
    if (!c) return -1;
    struct ggml_tensor *k[QWEN_MAX_DEC_LAYERS], *v[QWEN_MAX_DEC_LAYERS];
    for (int l = 0; l < cfg->dec_layers; l++) {
        k[l] = ggml_new_tensor_2d(c, GGML_TYPE_F16, kv_dim, kv_max);
        v[l] = ggml_new_tensor_2d(c, GGML_TYPE_F16, kv_dim, kv_max);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, g->dev);
    if (!buf) { ggml_free(c); return -1; }

    /* Keep what the old cache held (rare: the context outgrew it). */
    if (g->kvbuf) {
        size_t row = (size_t)kv_dim * sizeof(ggml_fp16_t);
        size_t bytes = row * (size_t)g->kv_max;
        void *tmp = malloc(bytes);
        if (!tmp) { ggml_backend_buffer_free(buf); ggml_free(c); return -1; }
        for (int l = 0; l < cfg->dec_layers; l++) {
            ggml_backend_tensor_get(g->k[l], tmp, 0, bytes);
            ggml_backend_tensor_set(k[l], tmp, 0, bytes);
            ggml_backend_tensor_get(g->v[l], tmp, 0, bytes);
            ggml_backend_tensor_set(v[l], tmp, 0, bytes);
        }
        free(tmp);
        ggml_backend_buffer_free(g->kvbuf);
        ggml_free(g->kvctx);
    }
    g->kvctx = c;
    g->kvbuf = buf;
    memcpy(g->k, k, sizeof(k));
    memcpy(g->v, v, sizeof(v));
    g->kv_max = kv_max;
    return 0;
}

/* ggml logs to stderr by default; keep it to errors unless --debug. */
static void qwen_ggml_log(enum ggml_log_level level, const char *text, void *user) {
    static enum ggml_log_level last = GGML_LOG_LEVEL_NONE;
    (void)user;
    if (level != GGML_LOG_LEVEL_CONT) last = level;
    if (qwen_verbose >= 2 || (qwen_verbose >= 1 && last == GGML_LOG_LEVEL_ERROR))
        qa_log_text(text);
}

#ifdef GGML_BACKEND_DL
/* Directory (UTF-8) of the file this code was linked into: the CLI, the
 * shared library, or a program or addon that linked the static one. The
 * ggml backend modules are installed next to it. */
static int module_dir(char *out, size_t cap) {
#ifdef _WIN32
    HMODULE h = NULL;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)(void *)&module_dir, &h))
        return -1;
    wchar_t w[4096];
    DWORD n = GetModuleFileNameW(h, w, (DWORD)(sizeof(w) / sizeof(w[0])));
    if (n == 0 || n >= sizeof(w) / sizeof(w[0])) return -1;
    while (n > 0 && w[n - 1] != L'\\' && w[n - 1] != L'/') n--;
    if (n == 0) return -1;
    w[n - 1] = L'\0';
    return WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)cap, NULL, NULL) > 0 ? 0 : -1;
#else
    Dl_info info;
    if (!dladdr((void *)&module_dir, &info) || !info.dli_fname) return -1;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash) return -1;
    size_t n = slash == info.dli_fname ? 1 : (size_t)(slash - info.dli_fname);
    if (n + 1 > cap) return -1;
    memcpy(out, info.dli_fname, n);
    out[n] = '\0';
    return 0;
#endif
}
#endif

void qa_ggml_setup(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    ggml_log_set(qwen_ggml_log, NULL);
#ifdef GGML_BACKEND_DL
    /* Backend modules next to this binary or library, else next to the
     * executable or in the current directory (ggml's own search). Without a
     * driver only the CPU backend loads. */
    char dir[4096];
    /* Vulkan: keep the SPIR-V ggml makes of its shaders (every process compiles it
     * otherwise; scripts/ggml-vulkan-spirv-cache.patch) */
    if (!getenv("GGML_VK_SPIRV_CACHE") && qa_cache_dir("shaders", dir, sizeof(dir)) == 0) {
#ifdef _WIN32
        wchar_t *w = qa_wide(dir);   /* getenv() there gives it in the code page fopen() takes */
        if (w) _wputenv_s(L"GGML_VK_SPIRV_CACHE", w);
        free(w);
#else
        setenv("GGML_VK_SPIRV_CACHE", dir, 0);
#endif
    }
    size_t before = ggml_backend_reg_count();
    if (module_dir(dir, sizeof(dir)) == 0) {
        if (qwen_verbose >= 2) qa_log("ggml: backends from %s\n", dir);
        ggml_backend_load_all_from_path(dir);
    }
    if (ggml_backend_reg_count() == before) ggml_backend_load_all();
#endif
}

/* --device gpu: the first discrete GPU, else the first integrated one. ggml's
 * CPU backend is never offered; this program's CPU path is faster. */
static ggml_backend_dev_t default_device(void) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

/* ggml's CPU backend (ops the GPU lacks) defaults to 4 threads. */
static void set_threads(ggml_backend_t b) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
    ggml_backend_set_n_threads_t fn = (ggml_backend_set_n_threads_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn) fn(b, qwen_get_threads());
}

static void print_json_string(FILE *out, const char *s) {
    fputc('"', out);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', out);
        if ((unsigned char)*s >= 0x20) fputc(*s, out);
    }
    fputc('"', out);
}

int qwen_ggml_list_devices(FILE *out, int json, int gpu_is_default) {
    qa_ggml_setup();
    ggml_backend_dev_t def = default_device();
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        size_t free_mem = 0, total = 0;
        ggml_backend_dev_memory(dev, &free_mem, &total);
        int igpu = type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        if (json) {
            fprintf(out, ",{\"name\":");
            print_json_string(out, ggml_backend_dev_name(dev));
            fprintf(out, ",\"description\":");
            print_json_string(out, ggml_backend_dev_description(dev));
            fprintf(out, ",\"type\":\"%s\",\"free_mib\":%zu,\"total_mib\":%zu,\"default\":%s,\"gpu_default\":%s}",
                   igpu ? "igpu" : "gpu", free_mem >> 20, total >> 20,
                   dev == def && gpu_is_default ? "true" : "false", dev == def ? "true" : "false");
        } else {
            fprintf(out, "%s: %s (%s, %zu MiB free of %zu MiB)%s\n", ggml_backend_dev_name(dev),
                   ggml_backend_dev_description(dev), igpu ? "integrated gpu" : "gpu",
                   free_mem >> 20, total >> 20, dev != def ? "" : gpu_is_default ? " [gpu, default]" : " [gpu]");
        }
    }
    return 0;
}

/* The device --device names: NULL, with *err -1 (no GPU) or -2 (no such name) */
static ggml_backend_dev_t pick_device(int *err) {
    qa_ggml_setup();
    if (strcasecmp(qwen_device, "gpu") == 0) {
        ggml_backend_dev_t dev = default_device();
        *err = dev ? 0 : -1;
        return dev;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(qwen_device);
    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        qa_log("qa_load: no device named %s\n", qwen_device);
        qa_no_device = 1;
        *err = -2;
        return NULL;
    }
    *err = 0;
    return dev;
}

int qwen_ggml_warmup(void) {
    int err;
    ggml_backend_dev_t dev = pick_device(&err);
    if (!dev) return -1;
    ggml_backend_t b = ggml_backend_dev_init(dev, NULL);
    if (!b) {
        qa_log("ggml: cannot initialize %s\n", ggml_backend_dev_name(dev));
        return -1;
    }
    ggml_backend_free(b);
    return 0;
}

static int backends_new(gdec_t *g, ggml_backend_dev_t dev) {
    g->dev = ggml_backend_dev_init(dev, NULL);
    g->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!g->dev || !g->cpu) {
        qa_log("ggml: cannot initialize %s\n", ggml_backend_dev_name(dev));
        if (g->dev) ggml_backend_free(g->dev);
        if (g->cpu) ggml_backend_free(g->cpu);
        g->dev = g->cpu = NULL;
        return -1;
    }
    set_threads(g->dev);
    set_threads(g->cpu);
    return 0;
}

/* What the graphs need besides the weights: KV cache, scheduler, arena. */
static int state_new(gdec_t *g, const qwen_config_t *cfg) {
    if (kv_alloc(g, cfg, 2048) != 0) return -1;
    ggml_backend_t backends[2] = { g->dev, g->cpu };
    g->sched = ggml_backend_sched_new(backends, NULL, 2, GRAPH_MAX, false, true);
    struct ggml_init_params pp = { ggml_graph_overhead(), NULL, true };
    g->probe_ctx = ggml_init(pp);
    if (g->probe_ctx) g->probe = ggml_new_graph(g->probe_ctx);
    g->meta_size = ggml_tensor_overhead() * GRAPH_MAX + ggml_graph_overhead_custom(GRAPH_MAX, false);
    g->meta = malloc(g->meta_size);
    return g->sched && g->probe_ctx && g->meta ? 0 : -1;
}

static void state_free(gdec_t *g) {
    if (g->sched) ggml_backend_sched_free(g->sched);
    if (g->probe_ctx) ggml_free(g->probe_ctx);
    if (g->kvbuf) ggml_backend_buffer_free(g->kvbuf);
    if (g->kvctx) ggml_free(g->kvctx);
    free(g->meta);
    free(g->mask);
    free(g->logits);
}

int qwen_ggml_decoder_init(qwen_ctx_t *ctx) {
    const qwen_config_t *cfg = &ctx->config;
    qwen_decoder_t *dec = &ctx->decoder;

    int err;
    ggml_backend_dev_t dev = pick_device(&err);
    if (!dev) return err;

    gdec_t *g = (gdec_t *)calloc(1, sizeof(*g));
    if (!g) return -1;
    if (backends_new(g, dev) != 0) { free(g); return -1; }
    if (qwen_verbose >= 1)
        qa_log("GPU: %s\n", ggml_backend_name(g->dev));

    int dim = cfg->dec_hidden;
    int inter = cfg->dec_intermediate;
    int hd = cfg->dec_head_dim;

    g->files = qa_ggml_files_new(g->dev, ctx->safetensors);
    if (!g->files) { free(g); return -1; }
    struct ggml_init_params p = { (size_t)(16 * cfg->dec_layers + 4) * ggml_tensor_overhead(), NULL, true };
    g->wctx = ggml_init(p);
    struct ggml_context *c = g->wctx;
    g->tok_emb = qa_ggml_new_w(g->files, c, &dec->tok_emb);
    g->norm = ggml_new_tensor_1d(c, GGML_TYPE_F32, dim);
    for (int i = 0; i < cfg->dec_layers; i++) {
        gdec_layer_t *L = &g->layers[i];
        const qwen_dec_layer_t *l = &dec->layers[i];
        L->wq = qa_ggml_new_w(g->files, c, &l->wq);
        L->wk = qa_ggml_new_w(g->files, c, &l->wk);
        L->wv = qa_ggml_new_w(g->files, c, &l->wv);
        L->wo = qa_ggml_new_w(g->files, c, &l->wo);
        /* q8-1 files hold gate and up fused, rows interleaved */
        if (l->gate_up.q.qs) {
            L->gate = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, dim, inter);
            L->up = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, dim, inter);
        } else {
            L->gate = qa_ggml_new_w(g->files, c, &l->gate);
            L->up = qa_ggml_new_w(g->files, c, &l->up);
        }
        L->down = qa_ggml_new_w(g->files, c, &l->down);
        L->q_norm = ggml_new_tensor_1d(c, GGML_TYPE_F32, hd);
        L->k_norm = ggml_new_tensor_1d(c, GGML_TYPE_F32, hd);
        L->in_norm = ggml_new_tensor_1d(c, GGML_TYPE_F32, dim);
        L->post_norm = ggml_new_tensor_1d(c, GGML_TYPE_F32, dim);
    }
    g->wbuf = ggml_backend_alloc_ctx_tensors(c, g->dev);
    if (!g->wbuf) { qa_log("ggml: weight allocation failed\n"); free(g); return -1; }

    int bad = qa_ggml_upload_w(g->files, g->tok_emb, &dec->tok_emb);
    ggml_backend_tensor_set(g->norm, dec->norm, 0, (size_t)dim * sizeof(float));
    for (int i = 0; i < cfg->dec_layers && !bad; i++) {
        qwen_dec_layer_t *l = &dec->layers[i];
        gdec_layer_t *L = &g->layers[i];
        bad |= qa_ggml_upload_w(g->files, L->wq, &l->wq) | qa_ggml_upload_w(g->files, L->wk, &l->wk) |
               qa_ggml_upload_w(g->files, L->wv, &l->wv) | qa_ggml_upload_w(g->files, L->wo, &l->wo) |
               qa_ggml_upload_w(g->files, L->down, &l->down);
        if (l->gate_up.q.qs) {
            bad |= upload_q8(L->gate, &l->gate_up.q, 0, 2) | upload_q8(L->up, &l->gate_up.q, 1, 2);
            if (!bad) files_drop_q8(g->files, &l->gate_up.q);
        } else
            bad |= qa_ggml_upload_w(g->files, L->gate, &l->gate) | qa_ggml_upload_w(g->files, L->up, &l->up);
        ggml_backend_tensor_set(L->q_norm, l->q_norm_weight, 0, (size_t)hd * sizeof(float));
        ggml_backend_tensor_set(L->k_norm, l->k_norm_weight, 0, (size_t)hd * sizeof(float));
        ggml_backend_tensor_set(L->in_norm, l->input_norm, 0, (size_t)dim * sizeof(float));
        ggml_backend_tensor_set(L->post_norm, l->post_attn_norm, 0, (size_t)dim * sizeof(float));
    }
    if (bad || state_new(g, cfg) != 0) { qa_log("ggml: upload failed\n"); free(g); return -1; }

    ctx->ggml_dec = g;
    return 0;
}

/* Metal runs a graph asynchronously and reports a failed command buffer (out
 * of memory, say) only by putting the backend into an error state, which the
 * next graph sees. An empty graph after each one finds out at once. */
static int compute(gdec_t *g, struct ggml_cgraph *gf) {
    if (qa_ggml_fail_test()) return 0;
    return ggml_backend_sched_graph_compute(g->sched, gf) == GGML_STATUS_SUCCESS &&
           ggml_backend_graph_compute(g->dev, g->probe) == GGML_STATUS_SUCCESS;
}

int qa_ggml_fail_test(void) {
    static int at = -1, count = 0;
    if (at < 0) {
        const char *e = getenv("QUICKASR_GPU_FAIL_AT");
        at = e ? atoi(e) : 0;
    }
    return at > 0 && ++count == at;
}

void qwen_ggml_lost(qwen_ctx_t *ctx) {
    if (!ctx->gpu_failed)
        qa_log("GPU computation failed (out of GPU memory?); use the CPU\n");
    ctx->gpu_failed = 1;
}

void qwen_ggml_decoder_free(qwen_ctx_t *ctx) {
    gdec_t *g = (gdec_t *)ctx->ggml_dec;
    if (!g) return;
    state_free(g);
    ggml_backend_buffer_free(g->wbuf);
    ggml_free(g->wctx);
    if (g->ebuf) ggml_backend_buffer_free(g->ebuf);
    if (g->ectx) ggml_free(g->ectx);
    qa_ggml_files_free(g->files);
    ggml_backend_free(g->cpu);
    ggml_backend_free(g->dev);
    free(g);
    ctx->ggml_dec = NULL;
}

/* --debug: once per graph kind, where its nodes ran. */
static void report_sched(gdec_t *g, struct ggml_cgraph *gf, const char *what) {
    static int seen[3];
    int k = what[0] == 'e' ? 0 : what[0] == 'p' ? 1 : 2;
    if (qwen_verbose < 2 || seen[k]++) return;
    int n_dev = 0, n_cpu = 0, n_other = 0;
    qa_log("ggml %s: %d nodes, %d splits, %d copies\n", what, ggml_graph_n_nodes(gf),
           ggml_backend_sched_get_n_splits(g->sched), ggml_backend_sched_get_n_copies(g->sched));
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        struct ggml_tensor *t = ggml_graph_node(gf, i);
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(g->sched, t);
        if (b == g->dev) n_dev++;
        else if (b == g->cpu) { n_cpu++; qa_log("  on CPU: %s (%s)\n", ggml_op_desc(t), t->name); }
        else n_other++;
    }
    qa_log("  %s: %d nodes, CPU: %d, unassigned: %d\n", ggml_backend_name(g->dev), n_dev, n_cpu, n_other);
}

static struct ggml_tensor *norm_mul(struct ggml_context *c, struct ggml_tensor *x,
                                    struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

int qwen_ggml_decode(qwen_ctx_t *ctx, const float *embeds, int n, int want_logits) {
    gdec_t *g = (gdec_t *)ctx->ggml_dec;
    if (ctx->gpu_failed) return -1;
    const qwen_config_t *cfg = &ctx->config;
    int dim = cfg->dec_hidden;
    int n_heads = cfg->dec_heads, n_kv = cfg->dec_kv_heads, hd = cfg->dec_head_dim;
    int q_dim = n_heads * hd, kv_dim = n_kv * hd;
    float eps = cfg->dec_rms_norm_eps;
    int p0 = ctx->kv_cache_len;
    int kv_len = p0 + n;
    /* A prefill may also return the next-token logits of one row (ctx->probe_row). */
    int probe = (!want_logits && ctx->probe_row >= 0 && ctx->probe_row < n) ? ctx->probe_row : -1;
    ctx->probe_ready = 0;

    if (kv_len > g->kv_max) {
        int m = g->kv_max;
        while (m < kv_len) m *= 2;
        if (kv_alloc(g, cfg, m) != 0) { qwen_ggml_lost(ctx); return -1; }
    }

    struct ggml_init_params p = { g->meta_size, g->meta, true };
    struct ggml_context *c = ggml_init(p);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, GRAPH_MAX, false);

    struct ggml_tensor *inp = ggml_new_tensor_2d(c, GGML_TYPE_F32, dim, n);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    struct ggml_tensor *mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, kv_len, n);
    ggml_set_input(inp);
    ggml_set_input(pos);
    ggml_set_input(mask);

    float scale = 1.0f / sqrtf((float)hd);
    struct ggml_tensor *x = inp;
    for (int layer = 0; layer < cfg->dec_layers; layer++) {
        gdec_layer_t *L = &g->layers[layer];
        int last = layer == cfg->dec_layers - 1;

        struct ggml_tensor *h = norm_mul(c, x, L->in_norm, eps);
        struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, L->wq, h), hd, n_heads, n);
        struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, L->wk, h), hd, n_kv, n);
        struct ggml_tensor *v = ggml_mul_mat(c, L->wv, h);
        q = norm_mul(c, q, L->q_norm, eps);
        k = norm_mul(c, k, L->k_norm, eps);
        q = ggml_rope_ext(c, q, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, cfg->dec_rope_theta,
                          1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(c, k, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, cfg->dec_rope_theta,
                          1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        /* Write rows p0..p0+n-1; expanded before the attention that reads them. */
        size_t row = g->k[layer]->nb[1];
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_reshape_2d(c, k, kv_dim, n),
                                              ggml_view_2d(c, g->k[layer], kv_dim, n, row, (size_t)p0 * row)));
        ggml_build_forward_expand(gf, ggml_cpy(c, v,
                                              ggml_view_2d(c, g->v[layer], kv_dim, n, row, (size_t)p0 * row)));
        if (last && !want_logits && probe < 0) break;   /* only the KV of the last layer is needed */

        struct ggml_tensor *kc = ggml_permute(c, ggml_view_3d(c, g->k[layer], hd, n_kv, kv_len,
                                                             (size_t)hd * sizeof(ggml_fp16_t), row, 0),
                                              0, 2, 1, 3);
        struct ggml_tensor *vc = ggml_permute(c, ggml_view_3d(c, g->v[layer], hd, n_kv, kv_len,
                                                             (size_t)hd * sizeof(ggml_fp16_t), row, 0),
                                              0, 2, 1, 3);
        struct ggml_tensor *a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kc, vc, mask,
                                                    scale, 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        a = ggml_reshape_2d(c, a, q_dim, n);
        x = ggml_add(c, x, ggml_mul_mat(c, L->wo, a));

        h = norm_mul(c, x, L->post_norm, eps);
        struct ggml_tensor *m = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, L->gate, h)),
                                         ggml_mul_mat(c, L->up, h));
        x = ggml_add(c, x, ggml_mul_mat(c, L->down, m));
    }
    struct ggml_tensor *logits = NULL;
    if (want_logits) {
        logits = ggml_mul_mat(c, g->tok_emb, norm_mul(c, x, g->norm, eps));
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
    } else if (probe >= 0) {
        struct ggml_tensor *xr = ggml_view_2d(c, x, dim, 1, x->nb[1], (size_t)probe * x->nb[1]);
        logits = ggml_mul_mat(c, g->tok_emb, norm_mul(c, ggml_cont(c, xr), g->norm, eps));
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
    }

    ggml_backend_sched_reset(g->sched);
    if (!ggml_backend_sched_alloc_graph(g->sched, gf)) { ggml_free(c); qwen_ggml_lost(ctx); return -1; }

    ggml_backend_tensor_set(inp, embeds, 0, (size_t)n * dim * sizeof(float));
    int32_t *pv = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    for (int i = 0; i < n; i++) pv[i] = p0 + i;
    ggml_backend_tensor_set(pos, pv, 0, (size_t)n * sizeof(int32_t));
    free(pv);
    size_t mn = (size_t)n * kv_len;
    if (mn > g->mask_cap) {
        free(g->mask);
        g->mask = (ggml_fp16_t *)malloc(mn * sizeof(ggml_fp16_t));
        g->mask_cap = g->mask ? mn : 0;
        if (!g->mask) { ggml_free(c); qwen_ggml_lost(ctx); return -1; }
    }
    const uint16_t neg_inf = 0xFC00, zero = 0;   /* f16 -inf, 0 */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < kv_len; j++)
            memcpy(&g->mask[(size_t)i * kv_len + j], j <= p0 + i ? &zero : &neg_inf, 2);
    ggml_backend_tensor_set(mask, g->mask, 0, mn * sizeof(ggml_fp16_t));

    if (!compute(g, gf)) { ggml_free(c); qwen_ggml_lost(ctx); return -1; }
    report_sched(g, gf, want_logits ? (n > 1 ? "batch" : "decode") : "prefill");

    if (logits) {
        size_t need = (size_t)(want_logits ? n : 1) * cfg->vocab_size;
        if (need > g->logits_cap) {
            free(g->logits);
            g->logits = (float *)malloc(need * sizeof(float));
            g->logits_cap = g->logits ? need : 0;
            if (!g->logits) { ggml_free(c); qwen_ggml_lost(ctx); return -1; }
        }
        ggml_backend_tensor_get(logits, g->logits, 0, need * sizeof(float));
        if (probe >= 0) ctx->probe_ready = 1;
    }
    ggml_free(c);
    return 0;
}

const float *qwen_ggml_logits(qwen_ctx_t *ctx, int row) {
    gdec_t *g = (gdec_t *)ctx->ggml_dec;
    return g->logits + (size_t)row * ctx->config.vocab_size;
}

/* ========================================================================
 * Encoder: per-chunk conv stem, windowed attention, projector
 * ======================================================================== */

int qwen_ggml_encoder_init(qwen_ctx_t *ctx) {
    gdec_t *g = (gdec_t *)ctx->ggml_dec;
    const qwen_config_t *cfg = &ctx->config;
    qwen_encoder_t *enc = &ctx->encoder;
    if (!g) return -1;
    int d = cfg->enc_d_model, ffn = cfg->enc_ffn_dim, od = cfg->enc_output_dim;
    int ch = QWEN_CONV_HIDDEN;

    struct ggml_init_params p = { (size_t)(16 * cfg->enc_layers + 16) * ggml_tensor_overhead(), NULL, true };
    g->ectx = ggml_init(p);
    struct ggml_context *c = g->ectx;
    g->c1w = ggml_new_tensor_4d(c, GGML_TYPE_F16, 3, 3, 1, ch);
    g->c2w = ggml_new_tensor_4d(c, GGML_TYPE_F16, 3, 3, ch, ch);
    g->c3w = ggml_new_tensor_4d(c, GGML_TYPE_F16, 3, 3, ch, ch);
    g->c1b = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, ch, 1);
    g->c2b = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, ch, 1);
    g->c3b = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, ch, 1);
    g->conv_out = qa_ggml_new_w(g->files, c, &enc->conv_out);
    g->ln_post_w = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
    g->ln_post_b = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
    g->p1w = qa_ggml_new_w(g->files, c, &enc->proj1);
    g->p1b = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
    g->p2w = qa_ggml_new_w(g->files, c, &enc->proj2);
    g->p2b = ggml_new_tensor_1d(c, GGML_TYPE_F32, od);
    for (int i = 0; i < cfg->enc_layers; i++) {
        g->enc[i].wq = qa_ggml_new_w(g->files, c, &enc->layers[i].wq);
        g->enc[i].wk = qa_ggml_new_w(g->files, c, &enc->layers[i].wk);
        g->enc[i].wv = qa_ggml_new_w(g->files, c, &enc->layers[i].wv);
        g->enc[i].wo = qa_ggml_new_w(g->files, c, &enc->layers[i].wo);
        g->enc[i].fc1 = qa_ggml_new_w(g->files, c, &enc->layers[i].fc1);
        g->enc[i].fc2 = qa_ggml_new_w(g->files, c, &enc->layers[i].fc2);
        g->enc[i].bq = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
        g->enc[i].bk = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
        g->enc[i].bv = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
        g->enc[i].bo = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
        g->enc[i].b1 = ggml_new_tensor_1d(c, GGML_TYPE_F32, ffn);
        g->enc[i].b2 = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
        g->enc[i].ln1_w = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
        g->enc[i].ln1_b = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
        g->enc[i].ln2_w = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
        g->enc[i].ln2_b = ggml_new_tensor_1d(c, GGML_TYPE_F32, d);
    }
    g->ebuf = ggml_backend_alloc_ctx_tensors(c, g->dev);
    if (!g->ebuf) return -1;

    int bad = upload_f32_as_f16(g->c1w, enc->conv1_weight) | upload_f32_as_f16(g->c2w, enc->conv2_weight) |
              upload_f32_as_f16(g->c3w, enc->conv3_weight) | qa_ggml_upload_w(g->files, g->conv_out, &enc->conv_out) |
              qa_ggml_upload_w(g->files, g->p1w, &enc->proj1) | qa_ggml_upload_w(g->files, g->p2w, &enc->proj2);
    upload_f32(g->c1b, enc->conv1_bias);
    upload_f32(g->c2b, enc->conv2_bias);
    upload_f32(g->c3b, enc->conv3_bias);
    upload_f32(g->ln_post_w, enc->ln_post_weight);
    upload_f32(g->ln_post_b, enc->ln_post_bias);
    upload_f32(g->p1b, enc->proj1_bias);
    upload_f32(g->p2b, enc->proj2_bias);
    for (int i = 0; i < cfg->enc_layers && !bad; i++) {
        qwen_enc_layer_t *l = &enc->layers[i];
        bad |= qa_ggml_upload_w(g->files, g->enc[i].wq, &l->wq) | qa_ggml_upload_w(g->files, g->enc[i].wk, &l->wk) |
               qa_ggml_upload_w(g->files, g->enc[i].wv, &l->wv) | qa_ggml_upload_w(g->files, g->enc[i].wo, &l->wo) |
               qa_ggml_upload_w(g->files, g->enc[i].fc1, &l->fc1) | qa_ggml_upload_w(g->files, g->enc[i].fc2, &l->fc2);
        upload_f32(g->enc[i].bq, l->wq_bias);
        upload_f32(g->enc[i].bk, l->wk_bias);
        upload_f32(g->enc[i].bv, l->wv_bias);
        upload_f32(g->enc[i].bo, l->wo_bias);
        upload_f32(g->enc[i].b1, l->fc1_bias);
        upload_f32(g->enc[i].b2, l->fc2_bias);
        upload_f32(g->enc[i].ln1_w, l->attn_norm_weight);
        upload_f32(g->enc[i].ln1_b, l->attn_norm_bias);
        upload_f32(g->enc[i].ln2_w, l->ffn_norm_weight);
        upload_f32(g->enc[i].ln2_b, l->ffn_norm_bias);
    }
    return bad ? -1 : 0;
}

static struct ggml_tensor *conv_stem(struct ggml_context *c, gdec_t *g, struct ggml_tensor *in) {
    struct ggml_tensor *x = ggml_gelu(c, ggml_add(c, ggml_conv_2d(c, g->c1w, in, 2, 2, 1, 1, 1, 1), g->c1b));
    x = ggml_gelu(c, ggml_add(c, ggml_conv_2d(c, g->c2w, x, 2, 2, 1, 1, 1, 1), g->c2b));
    return ggml_gelu(c, ggml_add(c, ggml_conv_2d(c, g->c3w, x, 2, 2, 1, 1, 1, 1), g->c3b));
}

/* [w3, 16, 480, N] stem output -> [d, w3 * N] tokens with per-chunk position embeddings */
static struct ggml_tensor *stem_tokens(struct ggml_context *c, gdec_t *g, struct ggml_tensor *s,
                                       struct ggml_tensor *pe, int d) {
    int w3 = (int)s->ne[0], n = (int)s->ne[3];
    struct ggml_tensor *t = ggml_cont(c, ggml_permute(c, s, 2, 0, 1, 3));   /* [16, 480, w3, N] */
    t = ggml_reshape_3d(c, t, s->ne[1] * s->ne[2], w3, n);
    t = ggml_mul_mat(c, g->conv_out, t);                                   /* [d, w3, N] */
    t = ggml_add(c, t, ggml_view_2d(c, pe, d, w3, pe->nb[1], 0));
    return ggml_reshape_2d(c, t, d, w3 * n);
}

static struct ggml_tensor *layer_norm(struct ggml_context *c, struct ggml_tensor *x,
                                      struct ggml_tensor *w, struct ggml_tensor *b) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), w), b);
}

static struct ggml_tensor *linear(struct ggml_context *c, struct ggml_tensor *w,
                                  struct ggml_tensor *b, struct ggml_tensor *x) {
    return ggml_add(c, ggml_mul_mat(c, w, x), b);
}

static float *encoder_forward_once(qwen_ctx_t *ctx, const float *mel, int mel_frames, int *out_seq_len) {
    gdec_t *g = (gdec_t *)ctx->ggml_dec;
    const qwen_config_t *cfg = &ctx->config;
    int d = cfg->enc_d_model, hd = cfg->enc_head_dim, heads = cfg->enc_heads;
    int cs = cfg->enc_chunk_size;
    int n_full = mel_frames / cs, rem = mel_frames % cs;
    int tpc = ((((cs + 1) / 2) + 1) / 2 + 1) / 2;                      /* 13 tokens per full chunk */
    int w1 = (rem + 1) / 2, w2 = (w1 + 1) / 2, w3r = rem ? (w2 + 1) / 2 : 0;
    int T = n_full * tpc + w3r;
    if (T <= 0 || ctx->gpu_failed) return NULL;
    int W = tpc * (cfg->enc_n_window_infer / cs);                      /* attention window, tokens */
    int n_win = (T + W - 1) / W, Tp = n_win * W;

    struct ggml_init_params p = { g->meta_size, g->meta, true };
    struct ggml_context *c = ggml_init(p);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, GRAPH_MAX, false);

    struct ggml_tensor *pe = ggml_new_tensor_2d(c, GGML_TYPE_F32, d, tpc);
    ggml_set_input(pe);
    struct ggml_tensor *in_full = NULL, *in_part = NULL, *x = NULL;
    if (g->no_stem) {
        x = ggml_new_tensor_2d(c, GGML_TYPE_F32, d, T);
        ggml_set_input(x);
        n_full = rem = 0;
    }
    if (n_full > 0) {
        in_full = ggml_new_tensor_4d(c, GGML_TYPE_F32, cs, 128, 1, n_full);
        ggml_set_input(in_full);
        x = stem_tokens(c, g, conv_stem(c, g, in_full), pe, d);
    }
    if (rem > 0) {
        in_part = ggml_new_tensor_4d(c, GGML_TYPE_F32, rem, 128, 1, 1);
        ggml_set_input(in_part);
        struct ggml_tensor *xp = stem_tokens(c, g, conv_stem(c, g, in_part), pe, d);
        x = x ? ggml_concat(c, x, xp, 1) : xp;
    }

    /* Windows are attention batches; the padded tail of the last one is masked. */
    struct ggml_tensor *mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, W, W, 1, n_win);
    ggml_set_input(mask);
    float scale = 1.0f / sqrtf((float)hd);
    for (int i = 0; i < cfg->enc_layers; i++) {
        struct ggml_tensor *h = layer_norm(c, x, g->enc[i].ln1_w, g->enc[i].ln1_b);
        struct ggml_tensor *q = linear(c, g->enc[i].wq, g->enc[i].bq, h);
        struct ggml_tensor *k = linear(c, g->enc[i].wk, g->enc[i].bk, h);
        struct ggml_tensor *v = linear(c, g->enc[i].wv, g->enc[i].bv, h);
        if (Tp > T) {
            q = ggml_pad(c, q, 0, Tp - T, 0, 0);
            k = ggml_pad(c, k, 0, Tp - T, 0, 0);
            v = ggml_pad(c, v, 0, Tp - T, 0, 0);
        }
        q = ggml_permute(c, ggml_reshape_4d(c, q, hd, heads, W, n_win), 0, 2, 1, 3);
        k = ggml_permute(c, ggml_reshape_4d(c, k, hd, heads, W, n_win), 0, 2, 1, 3);
        v = ggml_permute(c, ggml_reshape_4d(c, v, hd, heads, W, n_win), 0, 2, 1, 3);
        struct ggml_tensor *a = ggml_flash_attn_ext(c, q, k, v, mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        a = ggml_reshape_2d(c, a, d, Tp);
        if (Tp > T) a = ggml_view_2d(c, a, d, T, a->nb[1], 0);
        x = ggml_add(c, x, linear(c, g->enc[i].wo, g->enc[i].bo, a));

        h = layer_norm(c, x, g->enc[i].ln2_w, g->enc[i].ln2_b);
        h = ggml_gelu(c, linear(c, g->enc[i].fc1, g->enc[i].b1, h));
        x = ggml_add(c, x, linear(c, g->enc[i].fc2, g->enc[i].b2, h));
    }
    x = layer_norm(c, x, g->ln_post_w, g->ln_post_b);
    x = linear(c, g->p2w, g->p2b, ggml_gelu(c, linear(c, g->p1w, g->p1b, x)));
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    ggml_backend_sched_reset(g->sched);
    if (!ggml_backend_sched_alloc_graph(g->sched, gf)) { ggml_free(c); qwen_ggml_lost(ctx); return NULL; }

    float *pe_host = (float *)malloc((size_t)tpc * d * sizeof(float));
    float *buf = (float *)malloc((size_t)(n_full > 0 ? n_full : 1) * cs * 128 * sizeof(float));
    ggml_fp16_t *m = (ggml_fp16_t *)malloc((size_t)W * W * n_win * sizeof(ggml_fp16_t));
    float *out = (float *)malloc((size_t)T * cfg->enc_output_dim * sizeof(float));
    if (!pe_host || !buf || !m || !out) {
        free(pe_host); free(buf); free(m); free(out); ggml_free(c); qwen_ggml_lost(ctx); return NULL;
    }
    qwen_sinusoidal_pe(pe_host, tpc, d);
    if (!g->no_stem) ggml_backend_tensor_set(pe, pe_host, 0, (size_t)tpc * d * sizeof(float));
    /* mel is [128][mel_frames]; chunks are [128][cs] slices of it */
    for (int k = 0; k < n_full; k++)
        for (int b = 0; b < 128; b++)
            memcpy(buf + ((size_t)k * 128 + b) * cs, mel + (size_t)b * mel_frames + (size_t)k * cs,
                   (size_t)cs * sizeof(float));
    if (in_full) ggml_backend_tensor_set(in_full, buf, 0, ggml_nbytes(in_full));
    if (in_part) {
        for (int b = 0; b < 128; b++)
            memcpy(buf + (size_t)b * rem, mel + (size_t)b * mel_frames + (size_t)n_full * cs,
                   (size_t)rem * sizeof(float));
        ggml_backend_tensor_set(in_part, buf, 0, ggml_nbytes(in_part));
    }
    const uint16_t neg_inf = 0xFC00, zero = 0;
    for (int w = 0; w < n_win; w++) {
        int valid = T - w * W < W ? T - w * W : W;
        for (int i = 0; i < W; i++)
            for (int j = 0; j < W; j++)
                memcpy(&m[((size_t)w * W + i) * W + j], j < valid ? &zero : &neg_inf, 2);
    }
    ggml_backend_tensor_set(mask, m, 0, ggml_nbytes(mask));

    int ok = compute(g, gf);
    if (ok) report_sched(g, gf, "encoder");
    if (ok) ggml_backend_tensor_get(x, out, 0, (size_t)T * cfg->enc_output_dim * sizeof(float));
    free(pe_host); free(buf); free(m);
    ggml_free(c);
    if (!ok) { free(out); qwen_ggml_lost(ctx); return NULL; }
    *out_seq_len = T;
    return out;
}

/* Long audio as several graphs of whole attention windows (they don't see each
 * other, so the result is the same): one graph for half an hour of audio would
 * need tens of GB. mel is [128][mel_frames]. */
float *qwen_ggml_encoder_forward(qwen_ctx_t *ctx, const float *mel, int mel_frames, int *out_seq_len) {
    const qwen_config_t *cfg = &ctx->config;
    int cs = cfg->enc_chunk_size;
    int win = (cfg->enc_n_window_infer / cs) * cs;
    if (win <= 0) win = cs;
    int group = win * (3200 / win > 0 ? 3200 / win : 1);
    if (mel_frames <= group) return encoder_forward_once(ctx, mel, mel_frames, out_seq_len);

    int od = cfg->enc_output_dim, total = 0, cap = 0;
    float *out = NULL;
    float *slice = (float *)malloc((size_t)128 * group * sizeof(float));
    if (!slice) return NULL;
    for (int f0 = 0; f0 < mel_frames; f0 += group) {
        int n = mel_frames - f0 < group ? mel_frames - f0 : group;
        for (int b = 0; b < 128; b++)
            memcpy(slice + (size_t)b * n, mel + (size_t)b * mel_frames + f0, (size_t)n * sizeof(float));
        if (qa_cancelled(ctx)) { free(slice); free(out); return NULL; }
        int t = 0;
        float *part = encoder_forward_once(ctx, slice, n, &t);
        if (!part) { free(slice); free(out); return NULL; }
        if (total + t > cap) {
            cap = (total + t) * 2;
            float *grown = (float *)realloc(out, (size_t)cap * od * sizeof(float));
            if (!grown) { free(part); free(slice); free(out); return NULL; }
            out = grown;
        }
        memcpy(out + (size_t)total * od, part, (size_t)t * od * sizeof(float));
        total += t;
        free(part);
    }
    free(slice);
    *out_seq_len = total;
    return out;
}

/* ========================================================================
 * Warmup
 * ======================================================================== */

/* ggml's Vulkan backend compiles a pipeline when a graph first needs it, and picks it by
 * op, types and shape. The layers all use the same ones, so a model cut to two layers (the
 * last one stops early in a plain prefill) reaches them all; its graphs are quick,
 * so go through the shapes densely rather than track ggml's thresholds. Most of the time is
 * the driver compiling on one core: several threads, each with its own backend and caches
 * over the same weights, compile different pipelines at once. */

#define WARM_THREADS 4            /* more gain little time and each needs its own memory */

int qa_warm_next(qa_warm_t *w) {
    int k = __atomic_fetch_add(&w->next, 1, __ATOMIC_RELAXED);
    return k < w->n ? (int)((size_t)k * w->stride % w->n) : -1;
}

int qa_warm_run(qa_warm_t *w, void *(*worker)(void *), void *arg) {
    /* in an order that has the threads need different pipelines from the start */
    int a, b;
    for (w->stride = w->n * 5 / 8 | 1;; w->stride += 2) {
        for (a = w->stride, b = w->n; b; ) { int t = a % b; a = b; b = t; }
        if (a == 1) break;
    }
    w->next = w->failed = 0;
    pthread_t th[WARM_THREADS];
    int nt = qwen_get_threads(), started = 0;
    if (nt > WARM_THREADS) nt = WARM_THREADS;
    for (int i = 1; i < nt; i++)
        if (pthread_create(&th[started], NULL, worker, arg) == 0) started++;
    worker(arg);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    if (w->failed) qa_log("warmup: a GPU computation failed\n");
    return w->failed ? -1 : 0;
}

/* mel > 0: encoder over that many frames. Else n decoder rows ending at position len. */
typedef enum { WARM_LOGITS, WARM_PREFILL, WARM_PROBE } warm_kind_t;
typedef struct { int mel, no_stem, n, len; warm_kind_t kind; } warm_shape_t;
typedef struct {
    qa_warm_t run;                /* first: shared by the threads */
    const qwen_ctx_t *ctx;
    const warm_shape_t *shapes;
} warm_qwen_t;

#define WARM_STEM 400             /* mel frames up to which the convolutions run too: they need
                                   * much memory on long audio, where their pipelines are the same */
#define WARM_MAX_LEN 2048
#define WARM_MAX_BATCH 16         /* rows with logits: the draft check's batches */

static int warm_shape(qwen_ctx_t *ctx, const warm_shape_t *s, const float *zeros) {
    gdec_t *g = (gdec_t *)ctx->ggml_dec;
    if (s->mel > 0) {
        int len;
        g->no_stem = s->no_stem;
        float *out = encoder_forward_once(ctx, zeros, s->mel, &len);
        free(out);
        return out ? 0 : -1;
    }
    ctx->kv_cache_len = s->len - s->n;
    ctx->probe_row = s->kind == WARM_PROBE ? s->n - 1 : -1;
    return qwen_ggml_decode(ctx, zeros, s->n, s->kind == WARM_LOGITS);
}

static void *warm_worker(void *arg) {
    warm_qwen_t *w = (warm_qwen_t *)arg;
    const gdec_t *g0 = (const gdec_t *)w->ctx->ggml_dec;
    qwen_ctx_t *ctx = (qwen_ctx_t *)malloc(sizeof(*ctx));
    gdec_t *g = (gdec_t *)malloc(sizeof(*g));
    size_t mel = 128 * WARM_STEM, emb = (size_t)WARM_MAX_LEN * w->ctx->config.dec_hidden;
    float *zeros = (float *)calloc(mel > emb ? mel : emb, sizeof(float));
    int ok = ctx && g && zeros;
    if (ok) {
        *ctx = *w->ctx;
        *g = *g0;                 /* the weights; the rest is this thread's own */
        ctx->ggml_dec = g;
        g->dev = g->cpu = NULL;
        g->sched = NULL;
        g->probe_ctx = g->kvctx = NULL;
        g->kvbuf = NULL;
        g->meta = NULL;
        g->mask = NULL;
        g->logits = NULL;
        g->mask_cap = g->logits_cap = 0;
        ok = backends_new(g, ggml_backend_get_device(g0->dev)) == 0 && state_new(g, &ctx->config) == 0;
        for (int k; ok && (k = qa_warm_next(&w->run)) >= 0; )
            ok = warm_shape(ctx, &w->shapes[k], zeros) == 0;
        state_free(g);
        if (g->cpu) ggml_backend_free(g->cpu);
        if (g->dev) ggml_backend_free(g->dev);
    }
    if (!ok) __atomic_store_n(&w->run.failed, 1, __ATOMIC_RELAXED);
    free(zeros);
    free(g);
    free(ctx);
    return NULL;
}

int qa_ggml_warmup_model(qwen_ctx_t *ctx) {
    static const int lens[] = {1, 8, 16, 24, 32, 50, 64, 100, 128, 200, 256, 384, 500, 512, 768, 1000, 1024, 2048};
    static const int prefill[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 40, 48, 50, 64, 65, 96, 100, 128,
                                  130, 192, 200, 256, 300, 384, 500, 512, 700, 768, 1000, 1024};
#define N_OF(a) (int)(sizeof(a) / sizeof(*(a)))
    warm_shape_t *s = (warm_shape_t *)calloc(1000 + N_OF(lens) * WARM_MAX_BATCH + N_OF(prefill) * 4, sizeof(*s));
    if (!s) return -1;
    int n = 0;
    if (ctx->ggml_enc) {
        for (int f = 1; f < 100; f++) s[n++] = (warm_shape_t){.mel = f};
        for (int f = 100; f <= WARM_STEM; f += 25) s[n++] = (warm_shape_t){.mel = f};
        /* every token count of one attention window, then up to the four of a graph */
        for (int f = 4; f <= 800; f += 8) s[n++] = (warm_shape_t){.mel = f, .no_stem = 1};
        for (int f = 804; f <= 3200; f += 8) {
            int t = f / 100 * 13 + (f % 100 + 7) / 8;
            if (t % 32 == 0 || t % 50 == 0 || t % 104 == 0) s[n++] = (warm_shape_t){.mel = f, .no_stem = 1};
        }
    }
    for (int i = 0; i < N_OF(lens); i++)
        for (int b = 1; b <= WARM_MAX_BATCH; b++)
            s[n++] = (warm_shape_t){.n = b, .len = lens[i] > b ? lens[i] : b, .kind = WARM_LOGITS};
    for (int i = 0; i < N_OF(prefill); i++)
        for (int k = 0; k < 4; k++)     /* from the start, and after a reused prefix */
            s[n++] = (warm_shape_t){.n = prefill[i], .len = prefill[i] + (k & 1 ? 300 : 0),
                                    .kind = k & 2 ? WARM_PROBE : WARM_PREFILL};
    warm_qwen_t w = {{.n = n}, ctx, s};
    int rc = qa_warm_run(&w.run, warm_worker, &w);
    free(s);
    return rc;
}

#if defined(__APPLE__) && defined(QUICKASR_METALLIB_DIR)
/* ggml's Metal shaders, compiled at build time (scripts/build-ggml.sh) and
 * linked in here: ggml loads them through this hook instead of compiling its
 * shader source on the first GPU run (6-8 s whenever macOS had no cached copy).
 * ggml-tensor.metallib holds the tensor API kernels of M5 and later; empty when
 * the SDK lacks them. */
#define QA_INCBIN(sym, file) \
    __asm__(".section __TEXT,__const\n.p2align 4\n" \
            ".globl _" #sym "_start\n_" #sym "_start:\n" \
            ".incbin \"" QUICKASR_METALLIB_DIR "/" file "\"\n" \
            ".globl _" #sym "_end\n_" #sym "_end:\n.text\n")
QA_INCBIN(qa_metallib_default, "default.metallib");
QA_INCBIN(qa_metallib_tensor, "ggml-tensor.metallib");
extern const char qa_metallib_default_start[], qa_metallib_default_end[];
extern const char qa_metallib_tensor_start[], qa_metallib_tensor_end[];

const void *ggml_metal_embedded_metallib(const char *name, size_t *size) {
    const char *s = NULL, *e = NULL;
    if (strcmp(name, "default") == 0) { s = qa_metallib_default_start; e = qa_metallib_default_end; }
    else if (strcmp(name, "ggml-tensor") == 0) { s = qa_metallib_tensor_start; e = qa_metallib_tensor_end; }
    *size = s ? (size_t)(e - s) : 0;
    return *size ? s : NULL;
}
#endif

#endif /* USE_GGML */
