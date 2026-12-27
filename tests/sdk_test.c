/*
 * sdk_test.c - checks of the quickasr C API (quickasr.h)
 *
 *   sdk_test <model_dir> <file.wav> [device [--gpu-fail offline|stream | --exit-running]]
 *
 * --gpu-fail makes a GPU computation fail (QUICKASR_GPU_FAIL_AT) and checks
 * the model reports it, refuses more work, and can be freed and reloaded.
 * --exit-running returns from main with a model loaded and a stream decoding:
 * the exit status must still be 0.
 *
 * Prints one line per check and, last, the offline and streaming texts as
 * "offline: ..." / "stream: ..." (asr_regression.py --sdk-check-only
 * compares them with the CLI). Exit status 1 if a check failed.
 */
#include "quickasr.h"
#include <ctype.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static int n_fail;

static void check(int ok, const char *what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        printf("     last error: %s\n", quickasr_last_error());
        n_fail++;
    }
    fflush(stdout);
}

static double now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec / 1e3;
}

typedef struct {
    char *s;
    size_t n;
} buf_t;

static void buf_add(buf_t *b, const char *s) {
    size_t k = strlen(s);
    b->s = realloc(b->s, b->n + k + 1);
    memcpy(b->s + b->n, s, k + 1);
    b->n += k;
}

static char *trim(char *s) {
    while (isspace((unsigned char)*s)) s++;
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) s[--n] = '\0';
    return s;
}

/* Log callback: lines received */
static int n_log_lines;
static char last_log[512];
static void on_log(const char *line, void *ud) {
    (void)ud;
    n_log_lines++;
    snprintf(last_log, sizeof last_log, "%s", line);
}

/* quickasr_transcribe on a thread, to cancel it from another */
typedef struct {
    quickasr_model *model;
    const float *x;
    size_t n;
    int rc;
    double ms;
    const int *cancel;
} job_t;

static void *transcribe_thread(void *arg) {
    job_t *j = (job_t *)arg;
    char *text = NULL;
    double t0 = now_ms();
    quickasr_transcribe_params p;
    quickasr_transcribe_params_init(&p, sizeof p);
    p.cancel = j->cancel;
    j->rc = quickasr_transcribe(j->model, j->x, j->n, &p, &text);
    j->ms = now_ms() - t0;
    quickasr_free(text);
    return NULL;
}

static void set_env(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

/* QUICKASR_GPU_FAIL_AT: one GPU computation fails; the model must say so,
 * take no more work, and free; a new load must work. */
static int gpu_fail_test(const char *model_dir, const char *device, const char *where,
                         const float *audio, size_t n) {
    set_env("QUICKASR_GPU_FAIL_AT", "3");
    quickasr_model_params mp;
    quickasr_model_params_init(&mp, sizeof mp);
    mp.device = device;
    quickasr_model *model = NULL;
    int rc = quickasr_model_load(model_dir, &mp, &model);
    check(rc == 0 && strcmp(quickasr_model_device(model), "gpu") == 0, "gpu-fail: load on the GPU");
    if (rc) return 1;
    char *text = NULL;
    if (strcmp(where, "stream") == 0) {
        quickasr_stream *s;
        rc = quickasr_stream_start(model, NULL, &s);
        check(rc == 0, "gpu-fail: stream start");
        quickasr_stream_push(s, audio, n);
        quickasr_stream_finish(s);
        const char *c, *t;
        while ((rc = quickasr_stream_next(s, -1, &c, &t)) == QUICKASR_OK) {}
        check(rc == QUICKASR_ERR_FAILED && strstr(quickasr_last_error(), "GPU"), "gpu-fail: stream FAILED");
        printf("     %s\n", quickasr_last_error());
        check(quickasr_stream_text(s) == NULL, "gpu-fail: no stream text");
        quickasr_stream_free(s);
    } else {
        rc = quickasr_transcribe(model, audio, n, NULL, &text);
        check(rc == QUICKASR_ERR_FAILED && !text && strstr(quickasr_last_error(), "GPU"), "gpu-fail: transcribe FAILED");
        printf("     %s\n", quickasr_last_error());
    }
    double t0 = now_ms();
    rc = quickasr_transcribe(model, audio, n, NULL, &text);
    check(rc == QUICKASR_ERR_FAILED && now_ms() - t0 < 50, "gpu-fail: later transcribe FAILED at once");
    quickasr_stream *s2 = NULL;
    check(quickasr_stream_start(model, NULL, &s2) == QUICKASR_ERR_FAILED && !s2, "gpu-fail: later stream FAILED");
    quickasr_model_free(model);
    check(1, "gpu-fail: model freed");
    rc = quickasr_model_load(model_dir, &mp, &model);
    check(rc == 0, "gpu-fail: load again");
    if (rc) return 1;
    rc = quickasr_transcribe(model, audio, n, NULL, &text);
    check(rc == 0 && text && strlen(text) > 10, "gpu-fail: transcribe after reload");
    quickasr_free(text);
    quickasr_model_free(model);
    printf("%s: %d failed\n", n_fail ? "FAILED" : "PASSED", n_fail);
    return n_fail ? 1 : 0;
}

/* Exit with everything still in use, as a program that ends early does. */
static int exit_running(const char *model_dir, const char *device, const float *audio, size_t n) {
    quickasr_model_params mp;
    quickasr_model_params_init(&mp, sizeof mp);
    mp.device = device;
    quickasr_model *model;
    quickasr_stream *s;
    const char *c, *t;
    if (quickasr_model_load(model_dir, &mp, &model) || quickasr_stream_start(model, NULL, &s)) {
        printf("FAIL %s\n", quickasr_last_error());
        return 1;
    }
    for (int i = 0; i < 4; i++) quickasr_stream_push(s, audio, n);
    quickasr_stream_next(s, -1, &c, &t);
    printf("ok   exiting while a stream decodes on %s\n", quickasr_model_device(model));
    fflush(stdout);
    return 0;
}

/* Push in 100 ms pieces, reading updates as they come, then finish and
 * drain. Returns the commits joined; *last_tail gets the final tail. */
static int run_stream(quickasr_stream *s, const float *x, size_t n, int s16,
                      buf_t *commits, char **last_tail, int *n_updates) {
    const size_t piece = 1600;
    int16_t *tmp = s16 ? malloc(piece * sizeof(int16_t)) : NULL;
    const char *c, *t;
    *n_updates = 0;
    for (size_t i = 0; i < n; i += piece) {
        size_t k = n - i < piece ? n - i : piece;
        int rc;
        if (s16) {
            for (size_t j = 0; j < k; j++) {
                float v = x[i + j] * 32768.0f;
                tmp[j] = (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
            }
            rc = quickasr_stream_push_s16(s, tmp, k);
        } else {
            rc = quickasr_stream_push(s, x + i, k);
        }
        if (rc) { free(tmp); return rc; }
        while (quickasr_stream_next(s, 0, &c, &t) == QUICKASR_OK) {
            buf_add(commits, c);
            free(*last_tail);
            *last_tail = strdup(t);
            (*n_updates)++;
        }
    }
    free(tmp);
    quickasr_stream_finish(s);
    int rc;
    while ((rc = quickasr_stream_next(s, -1, &c, &t)) == QUICKASR_OK) {
        buf_add(commits, c);
        free(*last_tail);
        *last_tail = strdup(t);
        (*n_updates)++;
    }
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model_dir> <file.wav> [device [--gpu-fail offline|stream | --exit-running]]\n", argv[0]);
        return 2;
    }
    const char *model_dir = argv[1];
    int rc;
    char what[256];

    /* Library */
    check(quickasr_version()[0] != '\0', "version");
    check(quickasr_api_version() == QUICKASR_API_VERSION, "api version");
    check(strcmp(quickasr_status_name(QUICKASR_ERR_BUSY), "QUICKASR_ERR_BUSY") == 0, "status name");
    char *devices = NULL;
    rc = quickasr_list_devices(&devices);
    check(rc == 0 && devices && devices[0] == '[' && strstr(devices, "\"name\":\"cpu\""), "list devices");
    printf("     %s\n", devices ? devices : "(null)");
    quickasr_free(devices);

    float *audio;
    size_t n;
    check(quickasr_read_wav("no/such.wav", &audio, &n) == QUICKASR_ERR_IO, "read_wav: missing file is IO");
    printf("     %s\n", quickasr_last_error());
    rc = quickasr_read_wav(argv[2], &audio, &n);
    check(rc == 0 && n > 16000, "read_wav");
    if (rc) return 1;
    if (argc > 5 && strcmp(argv[4], "--gpu-fail") == 0)
        return gpu_fail_test(model_dir, argv[3], argv[5], audio, n);

    if (argc > 4 && strcmp(argv[4], "--exit-running") == 0)
        return exit_running(model_dir, argv[3], audio, n);

    /* Model names, in an empty cache */
    {
        char *path = NULL;
        rc = quickasr_find_model(".", NULL, &path);   /* not model_dir: it may be called like a model */
        check(rc == 0 && path && strcmp(path, ".") == 0, "find_model: a path is returned as it is");
        quickasr_free(path);
        rc = quickasr_find_model("no-such-model", NULL, &path);
        check(rc == QUICKASR_ERR_INVALID && !path && strstr(quickasr_last_error(), "qwen"), "find_model: unknown name is INVALID");
        char *cache = getenv("QUICKASR_CACHE");
        char *saved = strdup(cache ? cache : "");
        set_env("QUICKASR_CACHE", "tests/no-such-cache");
        rc = quickasr_find_model("qwen3-asr-0.6b", NULL, &path);
        check(rc == QUICKASR_ERR_NOT_FOUND && !path, "find_model: not downloaded is NOT_FOUND");
        char *models = NULL;
        rc = quickasr_list_models(&models);
        check(rc == 0 && models && models[0] == '[' && strstr(models, "\"name\":\"qwen3-asr-0.6b\",\"aliases\":[\"qwen-0.6b\"") &&
              strstr(models, "\"downloaded\":false") && !strstr(models, "\"downloaded\":true"), "list models");
        quickasr_free(models);
        set_env("QUICKASR_CACHE", saved);
        free(saved);
    }

    /* Log callback: a directory that is no model */
    quickasr_model *bad = NULL;
    quickasr_set_log_callback(on_log, NULL);
    rc = quickasr_model_load("tests", NULL, &bad);
    quickasr_set_log_callback(NULL, NULL);
    snprintf(what, sizeof what, "load: not a model is LOAD, with the logged reason (%d lines)", n_log_lines);
    check(rc == QUICKASR_ERR_LOAD && !bad && n_log_lines > 0 && last_log[0] &&
          strstr(quickasr_last_error(), last_log), what);
    printf("     %s\n", quickasr_last_error());

    /* Load errors */
    quickasr_model *model = NULL;
    check(quickasr_model_load("no/such/dir", NULL, &model) == QUICKASR_ERR_INVALID && !model,
          "load: missing dir is INVALID");
    quickasr_model_params mp;
    memset(&mp, 0, sizeof mp);
    check(quickasr_model_load(model_dir, &mp, &model) == QUICKASR_ERR_INVALID,
          "load: struct_size 0 is INVALID");
    quickasr_model_params_init(&mp, sizeof mp);
    mp.enc_window_sec = 0.5f;
    check(quickasr_model_load(model_dir, &mp, &model) == QUICKASR_ERR_INVALID,
          "load: enc_window_sec 0.5 is INVALID");

    if (strstr(model_dir, "gguf") || strstr(model_dir, "GGUF")) {
        quickasr_model_params_init(&mp, sizeof mp);
        mp.mmproj = "no/such.gguf";
        check(quickasr_model_load(model_dir, &mp, &model) == QUICKASR_ERR_LOAD && !model, "load: missing mmproj is LOAD");
        printf("     %s\n", quickasr_last_error());
    }

    /* Load */
    quickasr_model_params_init(&mp, sizeof mp);
    if (argc > 3) mp.device = argv[3];
    double t0 = now_ms();
    rc = quickasr_model_load(model_dir, &mp, &model);
    check(rc == 0 && model, "load");
    if (rc) return 1;
    printf("     %s on %s, %.0f ms\n", quickasr_model_name(model), quickasr_model_device(model),
           now_ms() - t0);
    {   /* codes only, each with a name */
        const char *list = quickasr_model_languages(model);
        int n = 0, named = 0;
        while (*list) {
            char code[16];
            size_t len = strcspn(list, ",");
            snprintf(code, sizeof(code), "%.*s", (int)len, list);
            const char *same = quickasr_language_code(code);
            named += quickasr_language_name(code) && same && strcmp(same, code) == 0;
            n++;
            list += len + (list[len] == ',');
        }
        check(n >= 14 && named == n, "languages: codes with names");
        check(strcmp(quickasr_language_name("ZH"), "Chinese") == 0 &&
              strcmp(quickasr_language_code(" chinese "), "zh") == 0 &&
              strcmp(quickasr_language_code("tl"), "fil") == 0 &&
              strcmp(quickasr_language_code("zh-CN"), "zh") == 0 &&
              strcmp(quickasr_language_code("en_US"), "en") == 0 &&
              strcmp(quickasr_language_code("zh-Hant-TW"), "zh") == 0 &&
              strcmp(quickasr_language_code("yue-HK"), "yue") == 0 &&
              !quickasr_language_code("Chinese-CN") &&
              !quickasr_language_code("eng-US") && !quickasr_language_code("zh CN") &&
              !quickasr_language_code("xx") && !quickasr_language_name(NULL), "language names and codes");
    }

    /* Offline */
    quickasr_transcribe_params tp;
    quickasr_transcribe_params_init(&tp, sizeof tp);
    tp.language = "Klingon";
    char *text = NULL;
    check(quickasr_transcribe(model, audio, n, &tp, &text) == QUICKASR_ERR_UNSUPPORTED && !text,
          "transcribe: unknown language is UNSUPPORTED");
    quickasr_transcribe_params_init(&tp, sizeof tp);
    tp.segment_sec = -1;
    check(quickasr_transcribe(model, audio, n, &tp, &text) == QUICKASR_ERR_INVALID,
          "transcribe: segment_sec -1 is INVALID");
    check(quickasr_transcribe(model, audio, 0, NULL, &text) == 0 && text && !text[0],
          "transcribe: no audio gives \"\"");
    quickasr_free(text);
    rc = quickasr_transcribe(model, audio, n, NULL, &text);
    check(rc == 0 && text && strlen(text) > 10, "transcribe");
    char *offline = text ? strdup(text) : strdup("");
    quickasr_free(text);
    quickasr_transcribe_params_init(&tp, sizeof tp);
    tp.language = " Auto ";
    text = NULL;
    rc = quickasr_transcribe(model, audio, n, &tp, &text);
    check(rc == 0 && text && strcmp(text, offline) == 0 && !quickasr_language_code("auto"),
          "transcribe: language \"auto\" detects it");
    quickasr_free(text);
    {
        int16_t *pcm = malloc(n * sizeof *pcm);
        float *same = malloc(n * sizeof *same);   /* pcm as float: the same text */
        for (size_t i = 0; i < n; i++) {
            float v = audio[i] * 32768.0f;
            pcm[i] = (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
            same[i] = pcm[i] / 32768.0f;
        }
        char *a = NULL, *b = NULL;
        rc = quickasr_transcribe_s16(model, pcm, n, NULL, &a);
        check(rc == 0 && quickasr_transcribe(model, same, n, NULL, &b) == 0 && a[0] && strcmp(a, b) == 0,
              "transcribe_s16: the text of the same float samples");
        quickasr_free(a);
        quickasr_free(b);
        a = NULL;
        check(quickasr_transcribe_s16(model, NULL, n, NULL, &a) == QUICKASR_ERR_INVALID && !a &&
              quickasr_transcribe_s16(model, pcm, 0, NULL, &a) == 0 && a && !a[0], "transcribe_s16: no samples");
        quickasr_free(a);
        free(pcm);
        free(same);
    }
    quickasr_stats st;
    memset(&st, 0, sizeof st);
    st.struct_size = sizeof st;
    rc = quickasr_model_stats(model, &st);
    snprintf(what, sizeof what, "stats (audio %.0f ms, total %.0f ms, %d tokens)",
             st.audio_ms, st.total_ms, st.text_tokens);
    check(rc == 0 && st.audio_ms > n / 16.0 - 50 && st.audio_ms < n / 16.0 + 50 &&
          st.total_ms > 0 && st.text_tokens > 0, what);

    /* Stream */
    quickasr_stream_params sp;
    quickasr_stream_params_init(&sp, sizeof sp);
    sp.chunk_sec = 0.5f;
    quickasr_stream *s = NULL;
    check(quickasr_stream_start(model, &sp, &s) == QUICKASR_ERR_INVALID && !s,
          "stream: chunk_sec 0.5 is INVALID");
    rc = quickasr_stream_start(model, NULL, &s);
    check(rc == 0 && s, "stream start");
    if (rc) return 1;
    const char *c, *t;
    check(quickasr_stream_next(s, 0, &c, &t) == QUICKASR_TIMEOUT && !c && !t, "next: poll is TIMEOUT");
    t0 = now_ms();
    rc = quickasr_stream_next(s, 50, &c, &t);
    check(rc == QUICKASR_TIMEOUT && now_ms() - t0 >= 45, "next: 50 ms wait is TIMEOUT");
    check(quickasr_transcribe(model, audio, n, NULL, &text) == QUICKASR_ERR_BUSY, "transcribe while streaming is BUSY");
    quickasr_stream *s2 = NULL;
    check(quickasr_stream_start(model, NULL, &s2) == QUICKASR_ERR_BUSY && !s2, "second stream is BUSY");
    check(quickasr_set_threads(2) == QUICKASR_ERR_BUSY, "set_threads while streaming is BUSY");

    buf_t commits = {0};
    char *last_tail = NULL;
    int n_updates = 0;
    t0 = now_ms();
    rc = run_stream(s, audio, n, 0, &commits, &last_tail, &n_updates);
    snprintf(what, sizeof what, "stream ends with END (%d updates, %.0f ms)", n_updates, now_ms() - t0);
    check(rc == QUICKASR_END && n_updates > 1, what);
    check(last_tail && !last_tail[0], "stream: last tail is \"\"");
    const char *stext = quickasr_stream_text(s);
    char *joined = strdup(commits.s ? commits.s : "");
    check(stext && strcmp(trim(joined), stext) == 0, "stream: commits joined == stream_text");
    char *stream_text = strdup(stext ? stext : "");
    check(quickasr_stream_push(s, audio, 1600) == QUICKASR_ERR_STATE, "push after END is STATE");
    check(quickasr_stream_next(s, 0, &c, &t) == QUICKASR_END, "next after END is END");
    quickasr_stream_free(s);
    free(joined);
    free(commits.s);
    commits = (buf_t){0};
    free(last_tail);
    last_tail = NULL;

    /* The stream left the process free */
    rc = quickasr_transcribe(model, audio, 16000 * 2, NULL, &text);
    check(rc == 0, "transcribe after a stream");
    quickasr_free(text);

    /* int16 input, a language */
    quickasr_stream_params_init(&sp, sizeof sp);
    sp.language = "English";
    rc = quickasr_stream_start(model, &sp, &s);
    check(rc == 0, "stream start (English)");
    if (rc == 0) {
        rc = run_stream(s, audio, n, 1, &commits, &last_tail, &n_updates);
        stext = quickasr_stream_text(s);
        check(rc == QUICKASR_END && stext && strlen(stext) > 10, "stream: push_s16");
        printf("     %s\n", stext ? stext : "(null)");
        quickasr_stream_free(s);
        free(commits.s);
        commits = (buf_t){0};
        free(last_tail);
        last_tail = NULL;
    }

    /* Another sample rate: 48 kHz, each sample three times */
    {
        float *x3 = malloc(3 * n * sizeof(float));
        for (size_t i = 0; i < 3 * n; i++) x3[i] = audio[i / 3];
        quickasr_transcribe_params_init(&tp, sizeof tp);
        tp.sample_rate = 100;
        check(quickasr_transcribe(model, x3, 3 * n, &tp, &text) == QUICKASR_ERR_INVALID, "transcribe: sample_rate 100 is INVALID");
        tp.sample_rate = 48000;
        check(quickasr_transcribe(model, x3, 2, &tp, &text) == 0 && text && !text[0], "transcribe: less than one 16 kHz sample gives \"\"");
        quickasr_free(text);
        rc = quickasr_transcribe(model, x3, 3 * n, &tp, &text);
        quickasr_model_stats(model, &st);
        check(rc == 0 && strlen(text) > 10 && st.audio_ms > n / 16.0 - 1 && st.audio_ms < n / 16.0 + 1, "transcribe at 48 kHz");
        printf("     %s\n", text ? text : "(null)");
        quickasr_free(text);
        quickasr_stream_params_init(&sp, sizeof sp);
        sp.sample_rate = 48000;
        rc = quickasr_stream_start(model, &sp, &s);
        check(rc == 0, "stream start (48 kHz)");
        if (rc == 0) {
            rc = run_stream(s, x3, 3 * n, 0, &commits, &last_tail, &n_updates);
            stext = quickasr_stream_text(s);
            quickasr_model_stats(model, &st);
            check(rc == QUICKASR_END && stext && strlen(stext) > 10 && st.audio_ms > n / 16.0 - 1 &&
                  st.audio_ms < n / 16.0 + 1, "stream at 48 kHz");
            printf("     %s\n", stext ? stext : "(null)");
            quickasr_stream_free(s);
            free(commits.s);
            commits = (buf_t){0};
            free(last_tail);
            last_tail = NULL;
        }
        free(x3);
    }

    /* Cancel a transcription from another thread */
    {
        /* 3 min or more, so the cancel comes first even on a fast GPU */
        size_t reps = (180 * 16000 + n - 1) / n, ln = n * reps;
        float *longer = malloc(ln * sizeof(float));
        for (size_t r = 0; r < reps; r++) memcpy(longer + r * n, audio, n * sizeof(float));
        job_t job = {model, longer, ln, 0, 0, NULL};
        pthread_t th;
        pthread_create(&th, NULL, transcribe_thread, &job);
        double tc = now_ms();
        while (now_ms() - tc < 200) {}
        quickasr_model_cancel(model);
        double tcancel = now_ms();
        pthread_join(th, NULL);
        double after = now_ms() - tcancel;
        if (job.rc == QUICKASR_OK && job.ms <= 200) {
            printf("skip model_cancel stops a transcription (done in %.0f ms, before the cancel)\n", job.ms);
        } else {
            snprintf(what, sizeof what, "model_cancel stops a transcription (%.0f ms after the cancel)", after);
            check(job.rc == QUICKASR_ERR_CANCELLED && after < 3000, what);
        }

        /* The same with the call's own flag; set beforehand, it does not start */
        int flag = 0;
        job.cancel = &flag;
        pthread_create(&th, NULL, transcribe_thread, &job);
        tc = now_ms();
        while (now_ms() - tc < 200) {}
        __atomic_store_n(&flag, 1, __ATOMIC_RELAXED);
        tcancel = now_ms();
        pthread_join(th, NULL);
        after = now_ms() - tcancel;
        snprintf(what, sizeof what, "the cancel flag stops a transcription (%.0f ms after)", after);
        check(job.rc == QUICKASR_ERR_CANCELLED && after < 3000, what);
        transcribe_thread(&job);
        check(job.rc == QUICKASR_ERR_CANCELLED && job.ms < 20, "a flag already set: CANCELLED at once");
        free(longer);
        check(quickasr_model_cancel(model) == 0, "model_cancel with nothing running");
        rc = quickasr_transcribe(model, audio, 16000 * 2, NULL, &text);
        check(rc == 0, "transcribe after a cancel");
        quickasr_free(text);
    }

    /* Cancel a stream through its model */
    rc = quickasr_stream_start(model, NULL, &s);
    if (rc == 0) {
        quickasr_stream_push(s, audio, n);
        quickasr_stream_next(s, -1, &c, &t);
        t0 = now_ms();
        quickasr_model_cancel(model);
        while ((rc = quickasr_stream_next(s, -1, &c, &t)) == QUICKASR_OK) {}
        snprintf(what, sizeof what, "model_cancel ends a stream (%.0f ms)", now_ms() - t0);
        check(rc == QUICKASR_END && now_ms() - t0 < 5000 && !quickasr_stream_text(s), what);
        quickasr_stream_free(s);
    }

    /* Freeing a stream that ended does not touch the next one on the model */
    {
        quickasr_stream *a = NULL, *b = NULL;
        quickasr_stream_start(model, NULL, &a);
        quickasr_stream_push(a, audio, 16000);
        quickasr_stream_finish(a);
        while (quickasr_stream_next(a, -1, &c, &t) == QUICKASR_OK) {}
        rc = quickasr_stream_start(model, NULL, &b);
        quickasr_stream_free(a);
        buf_t bc = {0};
        char *bt = NULL;
        int bu = 0;
        if (rc == 0) rc = run_stream(b, audio, n, 0, &bc, &bt, &bu);
        check(rc == QUICKASR_END && quickasr_stream_text(b) && strcmp(quickasr_stream_text(b), stream_text) == 0,
              "freeing an ended stream leaves the next one running");
        quickasr_stream_free(b);
        free(bc.s);
        free(bt);
    }

    /* Cancel: all audio in, stop at the first update */
    rc = quickasr_stream_start(model, NULL, &s);
    check(rc == 0, "stream start (cancel)");
    if (rc == 0) {
        quickasr_stream_push(s, audio, n);
        rc = quickasr_stream_next(s, -1, &c, &t);
        t0 = now_ms();
        quickasr_stream_cancel(s);
        check(quickasr_stream_push(s, audio, 1600) == QUICKASR_ERR_STATE, "push after cancel is STATE");
        while ((rc = quickasr_stream_next(s, -1, &c, &t)) == QUICKASR_OK) {}
        snprintf(what, sizeof what, "cancel ends the stream (%.0f ms)", now_ms() - t0);
        check(rc == QUICKASR_END && now_ms() - t0 < 5000, what);
        quickasr_stream_free(s);
    }

    /* Free a stream that is still running */
    rc = quickasr_stream_start(model, NULL, &s);
    if (rc == 0) {
        quickasr_stream_push(s, audio, n);
        quickasr_stream_next(s, -1, &c, &t);
        t0 = now_ms();
        quickasr_stream_free(s);
        snprintf(what, sizeof what, "free a running stream (%.0f ms)", now_ms() - t0);
        check(now_ms() - t0 < 5000, what);
    }

    /* Free the model under a running stream */
    rc = quickasr_stream_start(model, NULL, &s);
    check(rc == 0, "stream start (model free)");
    if (rc == 0) {
        quickasr_stream_push(s, audio, n);
        quickasr_stream_next(s, -1, &c, &t);
        quickasr_model_free(model);
        model = NULL;
        while ((rc = quickasr_stream_next(s, -1, &c, &t)) == QUICKASR_OK) {}
        check(rc == QUICKASR_END, "model free cancels its stream");
        quickasr_stream_free(s);
    }
    quickasr_model_free(model);
    check(quickasr_set_threads(0) == 0, "set_threads when idle");

    printf("offline: %s\n", offline);
    printf("stream: %s\n", stream_text);
    free(offline);
    free(stream_text);
    quickasr_free(audio);
    printf("%s: %d failed\n", n_fail ? "FAILED" : "PASSED", n_fail);
    return n_fail ? 1 : 0;
}
