/*
 * quickasr_node.c - Node-API addon over the C API (quickasr.h); bindings/node/index.js
 * wraps it into the `quickasr` package's Model and Stream classes.
 *
 * Calls that block (loading, transcribing, waiting for a stream update) run
 * as async work on libuv's thread pool and settle a promise. Stream updates
 * are pulled with quickasr_stream_next; only log lines (setLogCallback) come
 * from other threads, through a thread-safe function.
 * On Windows the napi_* functions come from the host process at run time
 * (quickasr_node_win.c): one build loads in node.exe and electron.exe.
 *
 * Lifetimes: a model or stream is freed by close() or, failing that, when it
 * is garbage collected. Async work holds a reference to what it uses, and a
 * close() while work is pending only cancels; the free happens when the last
 * work completes, on the JS thread.
 *
 * Cancelling: a token (cancelToken / cancelSet) holds the C API's cancel flag
 * of one call; index.js sets it for an AbortSignal, cancel() and close(). It
 * also holds how far a download is, which index.js polls (tokenProgress).
 */

#include "quickasr_cpu.h"
/* Loads on a CPU the library cannot run on, whose functions then say so */
QA_ANY_CPU_BEGIN

#define NAPI_VERSION 8
#ifdef _WIN32
#define NAPI_EXTERN /* plain declarations: defined in quickasr_node_win.c */
#endif
#include <node_api.h>

#define QUICKASR_STATIC /* the library is linked in */
#include "quickasr.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_ARGS 4

/* A failed napi call leaves an exception pending, or we throw one. */
#define NAPI_OK(env, call)                                         \
    do {                                                           \
        if ((call) != napi_ok) {                                   \
            bool pending_ = false;                                 \
            napi_is_exception_pending((env), &pending_);           \
            if (!pending_) napi_throw_error((env), NULL, #call " failed"); \
            return NULL;                                           \
        }                                                          \
    } while (0)

/* ======================================================================
 * Values
 * ====================================================================== */

/* Error with .code ("QUICKASR_ERR_BUSY") and .status (-4). */
static napi_value make_error(napi_env env, int status, const char *msg) {
    napi_value m, code, err, st;
    napi_create_string_utf8(env, msg && msg[0] ? msg : quickasr_status_name(status), NAPI_AUTO_LENGTH, &m);
    napi_create_string_utf8(env, quickasr_status_name(status), NAPI_AUTO_LENGTH, &code);
    napi_create_error(env, code, m, &err);
    napi_create_int32(env, status, &st);
    napi_set_named_property(env, err, "status", st);
    return err;
}

static napi_value throw_status(napi_env env, int status, const char *msg) {
    napi_throw(env, make_error(env, status, msg));
    return NULL;
}

static napi_value str_or_null(napi_env env, const char *s) {
    napi_value v;
    if (s) napi_create_string_utf8(env, s, NAPI_AUTO_LENGTH, &v);
    else napi_get_null(env, &v);
    return v;
}

/* malloc'd UTF-8 copy of a string value; NULL (with an exception) if not one */
static char *get_string(napi_env env, napi_value v) {
    size_t len = 0;
    if (napi_get_value_string_utf8(env, v, NULL, 0, &len) != napi_ok) {
        napi_throw_type_error(env, NULL, "expected a string");
        return NULL;
    }
    char *s = (char *)malloc(len + 1);
    if (!s) return NULL;
    napi_get_value_string_utf8(env, v, s, len + 1, &len);
    return s;
}

/* Option `name` of object `obj`, if present and not undefined/null. */
static int get_opt(napi_env env, napi_value obj, const char *name, napi_value *out) {
    napi_valuetype t;
    if (!obj || napi_typeof(env, obj, &t) != napi_ok || t != napi_object) return 0;
    bool has = false;
    if (napi_has_named_property(env, obj, name, &has) != napi_ok || !has) return 0;
    if (napi_get_named_property(env, obj, name, out) != napi_ok) return 0;
    if (napi_typeof(env, *out, &t) != napi_ok) return 0;
    return t != napi_undefined && t != napi_null;
}

static int opt_string(napi_env env, napi_value obj, const char *name, char **out) {
    napi_value v;
    if (!get_opt(env, obj, name, &v)) return 0;
    *out = get_string(env, v);
    return *out ? 1 : -1;
}

static int opt_double(napi_env env, napi_value obj, const char *name, double *out) {
    napi_value v;
    if (!get_opt(env, obj, name, &v)) return 0;
    if (napi_get_value_double(env, v, out) != napi_ok) {
        char m[96];
        snprintf(m, sizeof(m), "option %s must be a number", name);
        napi_throw_type_error(env, NULL, m);
        return -1;
    }
    return 1;
}

static int opt_bool(napi_env env, napi_value obj, const char *name, int *out) {
    napi_value v;
    if (!get_opt(env, obj, name, &v)) return 0;
    bool b;
    if (napi_get_value_bool(env, v, &b) != napi_ok) {
        char m[96];
        snprintf(m, sizeof(m), "option %s must be a boolean", name);
        napi_throw_type_error(env, NULL, m);
        return -1;
    }
    *out = b;
    return 1;
}

static napi_value float32_array(napi_env env, const float *x, size_t n) {
    napi_value ab, ta;
    void *data = NULL;
    NAPI_OK(env, napi_create_arraybuffer(env, n * sizeof(float), &data, &ab));
    if (n) memcpy(data, x, n * sizeof(float));
    NAPI_OK(env, napi_create_typedarray(env, napi_float32_array, n, ab, 0, &ta));
    return ta;
}

static void token_finalize(napi_env env, void *data, void *hint) {
    (void)env;
    (void)hint;
    free(data);
}

typedef struct {
    int cancel;
    uint64_t done, total;   /* of a download; total 0: none so far */
} token_t;

/* cancelToken() -> external: shared with the thread of one call */
static napi_value js_cancel_token(napi_env env, napi_callback_info info) {
    (void)info;
    token_t *t = (token_t *)calloc(1, sizeof(token_t));
    napi_value ext;
    if (!t) return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    if (napi_create_external(env, t, token_finalize, NULL, &ext) != napi_ok) {
        free(t);
        return NULL;
    }
    return ext;
}

static napi_value js_cancel_set(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    void *p = NULL;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc > 0 && napi_get_value_external(env, argv[0], &p) == napi_ok && p)
        __atomic_store_n(&((token_t *)p)->cancel, 1, __ATOMIC_RELAXED);
    return NULL;
}

/* tokenProgress(token) -> {done, total} */
static napi_value js_token_progress(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1], out, v;
    void *p = NULL;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc < 1 || napi_get_value_external(env, argv[0], &p) != napi_ok || !p) return NULL;
    token_t *t = (token_t *)p;
    NAPI_OK(env, napi_create_object(env, &out));
    NAPI_OK(env, napi_create_double(env, (double)__atomic_load_n(&t->total, __ATOMIC_ACQUIRE), &v));
    NAPI_OK(env, napi_set_named_property(env, out, "total", v));
    NAPI_OK(env, napi_create_double(env, (double)__atomic_load_n(&t->done, __ATOMIC_RELAXED), &v));
    NAPI_OK(env, napi_set_named_property(env, out, "done", v));
    return out;
}

/* ======================================================================
 * Library
 * ====================================================================== */

static napi_value js_version(napi_env env, napi_callback_info info) {
    (void)info;
    return str_or_null(env, quickasr_version());
}

/* languageName(language), languageCode(language): a string, or null if it is no language. */
static napi_value language_lookup(napi_env env, napi_callback_info info,
                                  const char *(*lookup)(const char *)) {
    size_t argc = 1;
    napi_value argv[1];
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    char *s = argc > 0 ? get_string(env, argv[0]) : NULL;
    if (!s) return NULL;
    napi_value out = str_or_null(env, lookup(s));
    free(s);
    return out;
}

static napi_value js_language_name(napi_env env, napi_callback_info info) {
    return language_lookup(env, info, quickasr_language_name);
}

static napi_value js_language_code(napi_env env, napi_callback_info info) {
    return language_lookup(env, info, quickasr_language_code);
}

static napi_value js_set_log_level(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    int32_t level = 0;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc > 0) NAPI_OK(env, napi_get_value_int32(env, argv[0], &level));
    quickasr_set_log_level(level);
    return NULL;
}

/* setLogCallback(fn or null). The library logs from any thread, holding a lock: a
 * line is queued for the JS thread of the environment that set the callback. */
typedef struct {
    napi_threadsafe_function fn;
} logger_t;

/* The callback is the process's, but each worker thread of Node loads this addon */
static logger_t *g_logger;
static char g_logger_lock;

static void on_log(const char *line, void *userdata) {
    char *s = strdup(line);
    if (s && napi_call_threadsafe_function(((logger_t *)userdata)->fn, s, napi_tsfn_nonblocking) != napi_ok) free(s);
}

static void log_deliver(napi_env env, napi_value fn, void *context, void *data) {
    (void)context;
    napi_value undefined, line, err;
    bool thrown = false;
    if (env && napi_get_undefined(env, &undefined) == napi_ok &&
        napi_create_string_utf8(env, (char *)data, NAPI_AUTO_LENGTH, &line) == napi_ok) {
        napi_call_function(env, undefined, fn, 1, &line, NULL);
        /* An exception in the callback: uncaughtException, as in any event handler */
        if (napi_is_exception_pending(env, &thrown) == napi_ok && thrown &&
            napi_get_and_clear_last_exception(env, &err) == napi_ok)
            napi_fatal_exception(env, err);
    }
    free(data);
}

/* Make l (or NULL: stderr) the library's, if `only` (or NULL: anything) is now. */
static void logger_swap(logger_t *l, logger_t *only) {
    while (__atomic_test_and_set(&g_logger_lock, __ATOMIC_ACQUIRE)) {}
    logger_t *old = g_logger;
    if (!only || old == only) {
        /* Once this returns, no thread is in on_log with the old one */
        quickasr_set_log_callback(l ? on_log : NULL, l);
        g_logger = l;
        if (old) napi_release_threadsafe_function(old->fn, napi_tsfn_release);
    }
    __atomic_clear(&g_logger_lock, __ATOMIC_RELEASE);
}

/* The environment ends (before its thread-safe functions do) */
static void logger_cleanup(void *arg) {
    logger_swap(NULL, (logger_t *)arg);
}

static void logger_finalize(napi_env env, void *data, void *hint) {
    (void)hint;
    napi_remove_env_cleanup_hook(env, logger_cleanup, data);
    free(data);
}

static napi_value js_set_log_callback(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1], name;
    napi_valuetype t = napi_undefined;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc > 0) NAPI_OK(env, napi_typeof(env, argv[0], &t));
    if (t == napi_undefined || t == napi_null) {
        logger_swap(NULL, NULL);
        return NULL;
    }
    if (t != napi_function) return throw_status(env, QUICKASR_ERR_INVALID, "setLogCallback(function or null)");
    NAPI_OK(env, napi_create_string_utf8(env, "quickasr.log", NAPI_AUTO_LENGTH, &name));
    logger_t *l = (logger_t *)calloc(1, sizeof(logger_t));
    if (!l) return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    if (napi_create_threadsafe_function(env, argv[0], NULL, name, 0, 1, l, logger_finalize, NULL,
                                        log_deliver, &l->fn) != napi_ok) {
        free(l);
        return throw_status(env, QUICKASR_ERR_FAILED, "cannot set the log callback");
    }
    napi_unref_threadsafe_function(env, l->fn);   /* waiting for messages keeps no process alive */
    /* After the function's own hook, so that it runs before it */
    napi_add_env_cleanup_hook(env, logger_cleanup, l);
    logger_swap(l, NULL);
    return NULL;
}

static napi_value js_set_threads(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    int32_t n = 0;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc > 0) NAPI_OK(env, napi_get_value_int32(env, argv[0], &n));
    int rc = quickasr_set_threads(n);
    if (rc != QUICKASR_OK) return throw_status(env, rc, quickasr_last_error());
    return NULL;
}

static napi_value js_list_devices(napi_env env, napi_callback_info info) {
    (void)info;
    char *json = NULL;
    int rc = quickasr_list_devices(&json);
    if (rc != QUICKASR_OK) return throw_status(env, rc, quickasr_last_error());
    napi_value v = str_or_null(env, json);
    quickasr_free(json);
    return v;
}

static napi_value js_list_models(napi_env env, napi_callback_info info) {
    (void)info;
    char *json = NULL;
    int rc = quickasr_list_models(&json);
    if (rc != QUICKASR_OK) return throw_status(env, rc, quickasr_last_error());
    napi_value v = str_or_null(env, json);
    quickasr_free(json);
    return v;
}

/* ======================================================================
 * Model
 * ====================================================================== */

typedef struct {
    quickasr_model *m;
    int pending;   /* async work using m (JS thread only) */
    int closing;   /* close() while work was pending: free after it */
} model_t;

static void model_release(model_t *w) {
    if (w->m) {
        quickasr_model_free(w->m);
        w->m = NULL;
    }
}

static void model_finalize(napi_env env, void *data, void *hint) {
    (void)env;
    (void)hint;
    model_t *w = (model_t *)data;
    model_release(w);
    free(w);
}

static model_t *get_model(napi_env env, napi_value v) {
    void *p = NULL;
    if (napi_get_value_external(env, v, &p) != napi_ok || !p || !((model_t *)p)->m) {
        throw_status(env, QUICKASR_ERR_STATE, "the model is closed");
        return NULL;
    }
    return (model_t *)p;
}

/* Work done on the thread pool, and its result. */
typedef struct job job_t;
struct job {
    napi_async_work work;
    napi_deferred deferred;
    napi_ref ref;              /* the model or stream external */
    napi_ref token;            /* the cancel token's external */
    void (*execute)(job_t *);
    napi_value (*resolve)(napi_env, job_t *);   /* NULL on failure */
    void (*done)(napi_env, job_t *);            /* bookkeeping on the JS thread */
    const char *name;
    int again;                 /* set by execute: not over, queue it once more */
    int rc;
    char err[1024];
    /* inputs and outputs */
    char *s1, *s2;             /* model dir, device / language, prompt / model name */
    char *file;                /* mmproj; audio: a WAV file, its bytes, or samples */
    void *wav;
    float *samples;
    int16_t *pcm;              /* or these */
    size_t n;
    token_t *shared;           /* of token, or NULL */
    const int *cancel;
    double d[8];
    int flags;
    model_t *model;
    void *stream;
    quickasr_model *loaded;
    char *text, *commit, *tail;
};

static void job_execute(napi_env env, void *data) {
    (void)env;
    job_t *j = (job_t *)data;
    j->execute(j);
    if (j->rc < 0) snprintf(j->err, sizeof(j->err), "%s", quickasr_last_error());
}

static void job_free(napi_env env, job_t *j) {
    if (j->ref) napi_delete_reference(env, j->ref);
    if (j->token) napi_delete_reference(env, j->token);
    if (j->work) napi_delete_async_work(env, j->work);
    free(j->file);
    free(j->wav);
    free(j->s1);
    free(j->s2);
    free(j->samples);
    free(j->pcm);
    free(j->text);
    free(j->commit);
    free(j->tail);
    free(j);
}

static int job_queue(napi_env env, job_t *j);

static void job_complete(napi_env env, napi_status status, void *data) {
    job_t *j = (job_t *)data;
    if (status == napi_ok && j->again) {
        j->again = 0;
        if (job_queue(env, j) == 0) return;
        j->rc = QUICKASR_ERR_FAILED;
        snprintf(j->err, sizeof(j->err), "cannot queue the work");
    }
    if (j->done) j->done(env, j);
    napi_value result = NULL;
    if (status == napi_ok && j->rc >= 0) result = j->resolve(env, j);
    if (result) {
        napi_resolve_deferred(env, j->deferred, result);
    } else {
        bool pending = false;
        napi_is_exception_pending(env, &pending);
        napi_value err;
        if (pending) napi_get_and_clear_last_exception(env, &err);
        else err = make_error(env, j->rc < 0 ? j->rc : QUICKASR_ERR_FAILED, j->err);
        napi_reject_deferred(env, j->deferred, err);
    }
    job_free(env, j);
}

/* Hand j to libuv's thread pool. */
static int job_queue(napi_env env, job_t *j) {
    napi_value rname;
    if (j->work) napi_delete_async_work(env, j->work);   /* one is good for one run */
    j->work = NULL;
    return napi_create_string_utf8(env, j->name, NAPI_AUTO_LENGTH, &rname) == napi_ok &&
           napi_create_async_work(env, NULL, rname, job_execute, job_complete, j, &j->work) == napi_ok &&
           napi_queue_async_work(env, j->work) == napi_ok ? 0 : -1;
}

/* Queue j; returns its promise. ref_target: the external it uses, if any. */
static napi_value job_start(napi_env env, job_t *j, napi_value ref_target, const char *name) {
    napi_value promise;
    j->name = name;
    if (ref_target) NAPI_OK(env, napi_create_reference(env, ref_target, 1, &j->ref));
    NAPI_OK(env, napi_create_promise(env, &j->deferred, &promise));
    if (job_queue(env, j) != 0) return throw_status(env, QUICKASR_ERR_FAILED, "cannot queue the work");
    return promise;
}

/* The optional cancel token argument of a call; it lives as long as the job. */
static int job_token(napi_env env, job_t *j, napi_value token) {
    napi_valuetype t;
    void *p = NULL;
    if (!token || napi_typeof(env, token, &t) != napi_ok || t != napi_external) return 0;
    if (napi_get_value_external(env, token, &p) != napi_ok ||
        napi_create_reference(env, token, 1, &j->token) != napi_ok)
        return -1;
    j->shared = (token_t *)p;
    j->cancel = &j->shared->cancel;
    return 0;
}

/* --- readWav(path) / decodeWav(bytes) -> Promise<Float32Array>, 16 kHz mono --- */

/* The job's WAV, from its file or bytes, as samples. */
static int wav_samples(job_t *j) {
    float *x = NULL;
    j->rc = j->file ? quickasr_read_wav(j->file, &x, &j->n) : quickasr_decode_wav(j->wav, j->n, &x, &j->n);
    if (j->rc == QUICKASR_OK) j->samples = x;
    return j->rc;
}

static void wav_execute(job_t *j) {
    wav_samples(j);
}

static napi_value wav_resolve(napi_env env, job_t *j) {
    return float32_array(env, j->samples, j->n);
}

static napi_value wav_start(napi_env env, job_t *j, const char *name) {
    j->execute = wav_execute;
    j->resolve = wav_resolve;
    return job_start(env, j, NULL, name);
}

static napi_value js_read_wav(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc < 1) return throw_status(env, QUICKASR_ERR_INVALID, "readWav(path)");
    job_t *j = (job_t *)calloc(1, sizeof(job_t));
    if (!j) return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    if (!(j->file = get_string(env, argv[0]))) {
        job_free(env, j);
        return NULL;
    }
    return wav_start(env, j, "quickasr.readWav");
}

static napi_value js_decode_wav(napi_env env, napi_callback_info info) {
    size_t argc = 1, len = 0;
    napi_value argv[1];
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    bool is_ta = false;
    napi_typedarray_type type;
    void *data = NULL;
    if (argc < 1 || napi_is_typedarray(env, argv[0], &is_ta) != napi_ok || !is_ta ||
        napi_get_typedarray_info(env, argv[0], &type, &len, &data, NULL, NULL) != napi_ok || type != napi_uint8_array)
        return throw_status(env, QUICKASR_ERR_INVALID, "decodeWav(Uint8Array or Buffer)");
    job_t *j = (job_t *)calloc(1, sizeof(job_t));
    if (!j || !(j->wav = malloc(len ? len : 1))) {
        free(j);
        return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    }
    if (len) memcpy(j->wav, data, len);
    j->n = len;
    return wav_start(env, j, "quickasr.decodeWav");
}

/* --- findModel(name, download, token) -> Promise<path> --- */

static void find_progress(uint64_t done, uint64_t total, void *userdata) {
    token_t *t = (token_t *)userdata;
    __atomic_store_n(&t->done, done, __ATOMIC_RELAXED);
    __atomic_store_n(&t->total, total, __ATOMIC_RELEASE);
}

static void find_execute(job_t *j) {
    quickasr_find_params p;
    quickasr_find_params_init(&p, sizeof(p));
    p.download = j->flags;
    p.cancel = j->cancel;
    if (j->shared) {
        p.progress = find_progress;
        p.userdata = j->shared;
    }
    char *path = NULL;
    j->rc = quickasr_find_model(j->s1, &p, &path);
    j->text = path;
}

static napi_value text_resolve(napi_env env, job_t *j) {
    return str_or_null(env, j->text ? j->text : "");
}

static napi_value js_find_model(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value argv[3] = {NULL, NULL, NULL};
    bool download = false;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc < 1) return throw_status(env, QUICKASR_ERR_INVALID, "findModel(name)");
    if (argc > 1) napi_get_value_bool(env, argv[1], &download);
    job_t *j = (job_t *)calloc(1, sizeof(job_t));
    if (!j) return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    j->execute = find_execute;
    j->resolve = text_resolve;
    j->flags = download;
    if (!(j->s1 = get_string(env, argv[0])) || job_token(env, j, argv[2]) != 0) {
        job_free(env, j);
        return NULL;
    }
    return job_start(env, j, NULL, "quickasr.findModel");
}

/* --- modelLoad(dir, {device, encWindowSec, mmproj, maxConcurrent}) -> Promise<external> --- */

static void load_execute(job_t *j) {
    quickasr_model_params p;
    quickasr_model_params_init(&p, sizeof(p));
    p.device = j->s2;
    p.mmproj = j->file;
    if (j->flags & 1) p.enc_window_sec = (float)j->d[0];
    if (j->flags & 2) p.max_concurrent = j->d[1] >= 1 && j->d[1] <= 1000 ? (int)j->d[1] : 0;   /* 0: refused */
    j->rc = quickasr_model_load(j->s1, &p, &j->loaded);
}

static napi_value load_resolve(napi_env env, job_t *j) {
    model_t *w = (model_t *)calloc(1, sizeof(model_t));
    napi_value ext;
    if (!w) {
        quickasr_model_free(j->loaded);
        return NULL;
    }
    w->m = j->loaded;
    if (napi_create_external(env, w, model_finalize, NULL, &ext) != napi_ok) {
        model_finalize(env, w, NULL);
        return NULL;
    }
    return ext;
}

static napi_value js_model_load(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2] = {NULL, NULL};
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc < 1) return throw_status(env, QUICKASR_ERR_INVALID, "loadModel(dir, options)");
    job_t *j = (job_t *)calloc(1, sizeof(job_t));
    if (!j) return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    j->execute = load_execute;
    j->resolve = load_resolve;
    if (!(j->s1 = get_string(env, argv[0])) ||
        opt_string(env, argc > 1 ? argv[1] : NULL, "device", &j->s2) < 0 ||
        opt_string(env, argc > 1 ? argv[1] : NULL, "mmproj", &j->file) < 0) {
        job_free(env, j);
        return NULL;
    }
    int r = opt_double(env, argc > 1 ? argv[1] : NULL, "encWindowSec", &j->d[0]);
    int r2 = r < 0 ? r : opt_double(env, argc > 1 ? argv[1] : NULL, "maxConcurrent", &j->d[1]);
    if (r2 < 0) {
        job_free(env, j);
        return NULL;
    }
    if (r > 0) j->flags |= 1;
    if (r2 > 0) j->flags |= 2;
    return job_start(env, j, NULL, "quickasr.load");
}

/* After work on a model: free it if close() came meanwhile. */
static void model_done(napi_env env, job_t *j) {
    (void)env;
    model_t *w = j->model;
    if (--w->pending == 0 && w->closing) model_release(w);
}

static napi_value js_model_close(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    void *p = NULL;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc < 1 || napi_get_value_external(env, argv[0], &p) != napi_ok || !p) return NULL;
    model_t *w = (model_t *)p;
    if (!w->m) return NULL;
    if (w->pending > 0) {
        w->closing = 1;
        quickasr_model_cancel(w->m);
    } else {
        model_release(w);
    }
    return NULL;
}

static napi_value js_model_cancel(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    model_t *w = argc ? get_model(env, argv[0]) : NULL;
    if (w) quickasr_model_cancel(w->m);
    return NULL;
}

static napi_value js_model_info(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1], o;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    model_t *w = argc ? get_model(env, argv[0]) : NULL;
    if (!w) return NULL;
    NAPI_OK(env, napi_create_object(env, &o));
    napi_set_named_property(env, o, "name", str_or_null(env, quickasr_model_name(w->m)));
    napi_set_named_property(env, o, "device", str_or_null(env, quickasr_model_device(w->m)));
    napi_set_named_property(env, o, "languages", str_or_null(env, quickasr_model_languages(w->m)));
    return o;
}

static napi_value js_model_stats(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1], o, v;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    model_t *w = argc ? get_model(env, argv[0]) : NULL;
    if (!w) return NULL;
    quickasr_stats st;
    memset(&st, 0, sizeof(st));
    st.struct_size = sizeof(st);
    quickasr_model_stats(w->m, &st);
    NAPI_OK(env, napi_create_object(env, &o));
    napi_create_double(env, st.audio_ms, &v);
    napi_set_named_property(env, o, "audioMs", v);
    napi_create_double(env, st.total_ms, &v);
    napi_set_named_property(env, o, "totalMs", v);
    napi_create_double(env, st.encode_ms, &v);
    napi_set_named_property(env, o, "encodeMs", v);
    napi_create_double(env, st.decode_ms, &v);
    napi_set_named_property(env, o, "decodeMs", v);
    napi_create_int32(env, st.text_tokens, &v);
    napi_set_named_property(env, o, "textTokens", v);
    return o;
}

/* --- transcribe(model, Float32Array | Int16Array | WAV path | WAV bytes, options, token) -> Promise<string> --- */

static void transcribe_execute(job_t *j) {
    if ((j->file || j->wav) && wav_samples(j) != QUICKASR_OK) return;
    quickasr_transcribe_params p;
    quickasr_transcribe_params_init(&p, sizeof(p));
    p.language = j->s1;
    p.prompt = j->s2;
    p.cancel = j->cancel;
    if (j->flags & 1) p.segment_sec = (float)j->d[0];
    if (j->flags & 2) p.search_sec = (float)j->d[1];
    if (j->flags & 4) p.past_text = (int)j->d[2];
    if (j->flags & 8) p.skip_silence = (int)j->d[3];
    if ((j->flags & 16) && !j->file && !j->wav) p.sample_rate = (int)j->d[4];   /* a WAV has its own */
    j->rc = j->pcm ? quickasr_transcribe_s16(j->model->m, j->pcm, j->n, &p, &j->text)
                   : quickasr_transcribe(j->model->m, j->samples, j->n, &p, &j->text);
}

static napi_value js_transcribe(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value argv[4] = {NULL, NULL, NULL, NULL};
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    model_t *w = argc ? get_model(env, argv[0]) : NULL;
    if (!w) return NULL;
    bool is_ta = false;
    napi_valuetype vt = napi_undefined;
    napi_typedarray_type type = napi_float32_array;
    size_t len = 0;
    void *data = NULL;
    if (argc > 1) napi_typeof(env, argv[1], &vt);
    if (vt != napi_string &&
        (vt != napi_object || napi_is_typedarray(env, argv[1], &is_ta) != napi_ok || !is_ta ||
         napi_get_typedarray_info(env, argv[1], &type, &len, &data, NULL, NULL) != napi_ok ||
         (type != napi_float32_array && type != napi_int16_array && type != napi_uint8_array)))
        return throw_status(env, QUICKASR_ERR_INVALID,
                            "transcribe(Float32Array or Int16Array of mono samples, WAV file path or WAV bytes)");
    job_t *j = (job_t *)calloc(1, sizeof(job_t));
    if (!j) return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    napi_value o = argc > 2 ? argv[2] : NULL;
    int bad = opt_string(env, o, "language", &j->s1) < 0 || opt_string(env, o, "prompt", &j->s2) < 0;
    int r, b;
    if (!bad && (r = opt_double(env, o, "segmentSec", &j->d[0])) != 0) { if (r < 0) bad = 1; else j->flags |= 1; }
    if (!bad && (r = opt_double(env, o, "searchSec", &j->d[1])) != 0) { if (r < 0) bad = 1; else j->flags |= 2; }
    if (!bad && (r = opt_bool(env, o, "pastText", &b)) != 0) { if (r < 0) bad = 1; else { j->flags |= 4; j->d[2] = b; } }
    if (!bad && (r = opt_bool(env, o, "skipSilence", &b)) != 0) { if (r < 0) bad = 1; else { j->flags |= 8; j->d[3] = b; } }
    if (!bad && (r = opt_double(env, o, "sampleRate", &j->d[4])) != 0) { if (r < 0) bad = 1; else j->flags |= 16; }
    if (!bad && job_token(env, j, argv[3]) != 0) bad = 1;
    if (!bad && vt == napi_string) {
        bad = !(j->file = get_string(env, argv[1]));
    } else if (!bad && (len || type == napi_uint8_array)) {
        size_t size = len * (type == napi_uint8_array ? 1 : type == napi_int16_array ? sizeof(int16_t) : sizeof(float));
        void *copy = malloc(size ? size : 1);
        if (!copy) bad = 1, throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
        else if (size) memcpy(copy, data, size);
        if (type == napi_uint8_array) j->wav = copy;
        else if (type == napi_int16_array) j->pcm = (int16_t *)copy;
        else j->samples = (float *)copy;
    }
    if (bad) {
        job_free(env, j);
        return NULL;
    }
    j->n = len;
    j->model = w;
    j->execute = transcribe_execute;
    j->resolve = text_resolve;
    j->done = model_done;
    napi_value promise = job_start(env, j, argv[0], "quickasr.transcribe");
    if (promise) w->pending++;
    return promise;
}

/* ======================================================================
 * Stream
 * ====================================================================== */

typedef struct {
    quickasr_stream *s;
    napi_ref model_ref;   /* the model stays alive while its stream does */
    int pending;          /* streamNext work in flight (JS thread only) */
    int closing;          /* read by that work too: atomic */
} stream_t;

static void stream_release(napi_env env, stream_t *w) {
    if (w->s) {
        quickasr_stream_free(w->s);
        w->s = NULL;
    }
    if (w->model_ref) {
        napi_delete_reference(env, w->model_ref);
        w->model_ref = NULL;
    }
}

static void stream_finalize(napi_env env, void *data, void *hint) {
    (void)hint;
    stream_t *w = (stream_t *)data;
    stream_release(env, w);
    free(w);
}

static stream_t *get_stream(napi_env env, napi_value v) {
    void *p = NULL;
    if (napi_get_value_external(env, v, &p) != napi_ok || !p || !((stream_t *)p)->s) {
        throw_status(env, QUICKASR_ERR_STATE, "the stream is closed");
        return NULL;
    }
    return (stream_t *)p;
}

/* streamStart(model, options) -> external */
static napi_value js_stream_start(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2] = {NULL, NULL};
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    model_t *mw = argc ? get_model(env, argv[0]) : NULL;
    if (!mw) return NULL;
    napi_value o = argc > 1 ? argv[1] : NULL;
    quickasr_stream_params p;
    quickasr_stream_params_init(&p, sizeof(p));
    char *language = NULL, *prompt = NULL;
    double d;
    int b, r, bad = 0;
    bad |= opt_string(env, o, "language", &language) < 0;
    bad |= !bad && opt_string(env, o, "prompt", &prompt) < 0;
    if (!bad && (r = opt_double(env, o, "chunkSec", &d)) != 0) { if (r < 0) bad = 1; else p.chunk_sec = (float)d; }
    if (!bad && (r = opt_double(env, o, "maxNewTokens", &d)) != 0) { if (r < 0) bad = 1; else p.max_new_tokens = (int)d; }
    if (!bad && (r = opt_bool(env, o, "skipSilence", &b)) != 0) { if (r < 0) bad = 1; else p.skip_silence = b; }
    if (!bad && (r = opt_double(env, o, "speechGate", &d)) != 0) { if (r < 0) bad = 1; else p.speech_gate = (float)d; }
    if (!bad && (r = opt_double(env, o, "idleFlushMs", &d)) != 0) { if (r < 0) bad = 1; else p.idle_flush_ms = (int)ceil(d); }
    if (!bad && (r = opt_double(env, o, "pauseResetMs", &d)) != 0) { if (r < 0) bad = 1; else p.pause_reset_ms = (int)ceil(d); }
    if (!bad && (r = opt_bool(env, o, "pastText", &b)) != 0) { if (r < 0) bad = 1; else p.past_text = b; }
    if (!bad && (r = opt_double(env, o, "sampleRate", &d)) != 0) { if (r < 0) bad = 1; else p.sample_rate = (int)d; }
    quickasr_stream *s = NULL;
    int rc = QUICKASR_OK;
    if (!bad) {
        p.language = language;
        p.prompt = prompt;
        rc = quickasr_stream_start(mw->m, &p, &s);
    }
    free(language);
    free(prompt);
    if (bad) return NULL;
    if (rc != QUICKASR_OK) return throw_status(env, rc, quickasr_last_error());

    stream_t *w = (stream_t *)calloc(1, sizeof(stream_t));
    napi_value ext;
    if (!w) {
        quickasr_stream_free(s);
        return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    }
    w->s = s;
    if (napi_create_reference(env, argv[0], 1, &w->model_ref) != napi_ok ||
        napi_create_external(env, w, stream_finalize, NULL, &ext) != napi_ok) {
        stream_finalize(env, w, NULL);
        return NULL;
    }
    return ext;
}

/* streamPush(stream, Float32Array | Int16Array | Uint8Array of s16le bytes) */
static napi_value js_stream_push(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2];
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    stream_t *w = argc ? get_stream(env, argv[0]) : NULL;
    if (!w) return NULL;
    bool is_ta = false;
    napi_typedarray_type type;
    size_t len = 0;
    void *data = NULL;
    if (argc < 2 || napi_is_typedarray(env, argv[1], &is_ta) != napi_ok || !is_ta)
        return throw_status(env, QUICKASR_ERR_INVALID, "push(Float32Array, Int16Array or Buffer of s16le)");
    NAPI_OK(env, napi_get_typedarray_info(env, argv[1], &type, &len, &data, NULL, NULL));
    int rc;
    if (type == napi_float32_array) {
        rc = quickasr_stream_push(w->s, (const float *)data, len);
    } else if (type == napi_int16_array) {
        rc = quickasr_stream_push_s16(w->s, (const int16_t *)data, len);
    } else if (type == napi_uint8_array) {
        /* s16le bytes, as audio capture and ffmpeg deliver them */
        if (len % 2) return throw_status(env, QUICKASR_ERR_INVALID, "a Buffer of s16le samples has an even length");
        if (((uintptr_t)data & 1) == 0) {
            rc = quickasr_stream_push_s16(w->s, (const int16_t *)data, len / 2);
        } else {
            int16_t *tmp = (int16_t *)malloc(len);
            if (!tmp) return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
            memcpy(tmp, data, len);
            rc = quickasr_stream_push_s16(w->s, tmp, len / 2);
            free(tmp);
        }
    } else {
        return throw_status(env, QUICKASR_ERR_INVALID, "push(Float32Array, Int16Array or Buffer of s16le)");
    }
    if (rc != QUICKASR_OK) return throw_status(env, rc, quickasr_last_error());
    return NULL;
}

static napi_value js_stream_finish(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    stream_t *w = argc ? get_stream(env, argv[0]) : NULL;
    if (w) quickasr_stream_finish(w->s);
    return NULL;
}

static napi_value js_stream_cancel(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    stream_t *w = argc ? get_stream(env, argv[0]) : NULL;
    if (w) quickasr_stream_cancel(w->s);
    return NULL;
}

static napi_value js_stream_text(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    stream_t *w = argc ? get_stream(env, argv[0]) : NULL;
    if (!w) return NULL;
    return str_or_null(env, quickasr_stream_text(w->s));
}

static napi_value js_stream_close(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    void *p = NULL;
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    if (argc < 1 || napi_get_value_external(env, argv[0], &p) != napi_ok || !p) return NULL;
    stream_t *w = (stream_t *)p;
    if (!w->s) return NULL;
    __atomic_store_n(&w->closing, 1, __ATOMIC_RELAXED);
    if (w->pending > 0) quickasr_stream_cancel(w->s);   /* freed when that work ends */
    else stream_release(env, w);
    return NULL;
}

/* streamNext(stream, timeoutMs) -> Promise<{commit, tail} | null at the end>.
 * It waits in slices, so a close() is noticed while it waits, and goes to the end of
 * libuv's queue after each: the pool has 4 threads by default, and as many waiting streams
 * would keep fs and dns from running. A timeout rejects with QUICKASR_TIMEOUT. */
static void next_execute(job_t *j) {
    stream_t *w = (stream_t *)j->stream;
    double left = j->d[0];   /* < 0: no limit */
    int slice = 200;
    if (left >= 0 && left < slice) slice = (int)ceil(left);   /* 0.5 ms must not become a busy poll */
    const char *c = NULL, *t = NULL;
    j->rc = quickasr_stream_next(w->s, slice, &c, &t);
    if (j->rc == QUICKASR_OK) {
        j->commit = strdup(c ? c : "");
        j->tail = strdup(t ? t : "");
    }
    if (j->rc != QUICKASR_TIMEOUT) return;
    if (__atomic_load_n(&w->closing, __ATOMIC_RELAXED)) {
        j->rc = QUICKASR_END;
        return;
    }
    if (left >= 0 && (j->d[0] = left - slice) <= 0) return;
    j->again = 1;
}

static napi_value next_resolve(napi_env env, job_t *j) {
    napi_value o;
    if (j->rc == QUICKASR_END) {
        napi_get_null(env, &o);
        return o;
    }
    if (j->rc == QUICKASR_TIMEOUT) return throw_status(env, j->rc, "no update in time");
    if (napi_create_object(env, &o) != napi_ok) return NULL;
    napi_set_named_property(env, o, "commit", str_or_null(env, j->commit));
    napi_set_named_property(env, o, "tail", str_or_null(env, j->tail));
    return o;
}

static void next_done(napi_env env, job_t *j) {
    stream_t *w = (stream_t *)j->stream;
    if (--w->pending == 0 && __atomic_load_n(&w->closing, __ATOMIC_RELAXED)) stream_release(env, w);
}

static napi_value js_stream_next(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2] = {NULL, NULL};
    NAPI_OK(env, napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
    stream_t *w = argc ? get_stream(env, argv[0]) : NULL;
    if (!w) return NULL;
    if (w->pending > 0) return throw_status(env, QUICKASR_ERR_STATE, "one next() at a time");
    double timeout = -1;
    if (argc > 1) {
        napi_valuetype t;
        napi_typeof(env, argv[1], &t);
        if (t == napi_number) napi_get_value_double(env, argv[1], &timeout);
    }
    job_t *j = (job_t *)calloc(1, sizeof(job_t));
    if (!j) return throw_status(env, QUICKASR_ERR_NOMEM, "out of memory");
    j->stream = w;
    j->d[0] = timeout;
    j->execute = next_execute;
    j->resolve = next_resolve;
    j->done = next_done;
    napi_value promise = job_start(env, j, argv[0], "quickasr.next");
    if (promise) w->pending++;
    return promise;
}

/* ======================================================================
 * Module
 * ====================================================================== */

NAPI_MODULE_INIT() {
    static const struct {
        const char *name;
        napi_callback fn;
    } fns[] = {
        {"version", js_version},
        {"languageName", js_language_name},
        {"languageCode", js_language_code},
        {"setLogLevel", js_set_log_level},
        {"setLogCallback", js_set_log_callback},
        {"setThreads", js_set_threads},
        {"listDevices", js_list_devices},
        {"listModels", js_list_models},
        {"readWav", js_read_wav},
        {"decodeWav", js_decode_wav},
        {"cancelToken", js_cancel_token},
        {"cancelSet", js_cancel_set},
        {"tokenProgress", js_token_progress},
        {"findModel", js_find_model},
        {"modelLoad", js_model_load},
        {"modelClose", js_model_close},
        {"modelCancel", js_model_cancel},
        {"modelInfo", js_model_info},
        {"modelStats", js_model_stats},
        {"transcribe", js_transcribe},
        {"streamStart", js_stream_start},
        {"streamPush", js_stream_push},
        {"streamFinish", js_stream_finish},
        {"streamCancel", js_stream_cancel},
        {"streamNext", js_stream_next},
        {"streamText", js_stream_text},
        {"streamClose", js_stream_close},
    };
    for (size_t i = 0; i < sizeof(fns) / sizeof(fns[0]); i++) {
        napi_value f;
        if (napi_create_function(env, fns[i].name, NAPI_AUTO_LENGTH, fns[i].fn, NULL, &f) != napi_ok ||
            napi_set_named_property(env, exports, fns[i].name, f) != napi_ok)
            return NULL;
    }
    return exports;
}

QA_ANY_CPU_END
