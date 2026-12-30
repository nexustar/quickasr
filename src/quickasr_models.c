//go:build !quickasr_system

/*
 * quickasr_models.c - model names, the model cache, and downloading
 */

#include "quickasr_models.h"
#include "quickasr_fs.h"
#include "quickasr_log.h"
#include "quickasr_proc.h"
#include "quickasr_sha256.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <process.h>
#include <windows.h>
#define SEP "\\"
#define getpid_ _getpid
#else
#include <signal.h>
#include <unistd.h>
#define SEP "/"
#define getpid_ getpid
#endif

typedef struct {
    const char *name;           /* also its path in the repository */
    uint64_t size;
    const char *sha256;
} file_t;

typedef struct {
    const char *name;
    const char *aliases;        /* other -m names, space separated; the first is shown */
    const char *repo;           /* Hugging Face repository */
    const char *revision;       /* its commit that the files are of */
    const char *dir;            /* directory in the cache */
    const char *note;
    const file_t *files;
} model_t;

static const file_t FILES_GGUF_06[] = {
    {"Qwen3-ASR-0.6B-Q8_0.gguf", 785307520,
     "d08b4a6816a5e4f84b2692efc521eeedb5e004da5bcccf653ede348d72b4882b"},
    {"mmproj-Qwen3-ASR-0.6B-BF16.gguf", 378575584,
     "97dd3ba96e1cdf8809a4beb78a37d7dd9a752b457f10ed56111411733410c393"},
    {NULL, 0, NULL}};

static const file_t FILES_GGUF_17[] = {
    {"Qwen3-ASR-1.7B-Q8_0.gguf", 2126145408,
     "6aaca9c3caa1bef27266ce25f09363e7c23c505075a39b7fa39e0460cf5c0084"},
    {"mmproj-Qwen3-ASR-1.7B-BF16.gguf", 641774016,
     "5171b26a195fbbe4036a919fa7fc964a987f0bd0ce06c4b33fd7fa30fde36380"},
    {NULL, 0, NULL}};

static const file_t FILES_GGUF_NANO[] = {
    {"cohere-transcribe-2.0-nano-Q8_0.gguf", 105293184,
     "8c471d74acd8d9583e9ad22713b1112d06066a3740045d9de121e417fd331cec"},
    {"mmproj-cohere-transcribe-2.0-nano-Q8_0.gguf", 410943392,
     "f464271702c976a1ee7b53d6e3a3245cebab5037cee027cb94abf19eb0a1dcab"},
    {NULL, 0, NULL}};

static const file_t FILES_GGUF_2B[] = {
    {"cohere-transcribe-2.0-Q8_0.gguf", 176659520,
     "79888dbc13749a72060b280b4206fff3e289b4ac0327a2abcc4c140450894f31"},
    {"mmproj-cohere-transcribe-2.0-Q8_0.gguf", 2148202048,
     "1b1b56935af211792ab28f3ebd5150e249d22ef70d418ca25060f1bc66445241"},
    {NULL, 0, NULL}};

static const file_t FILES_06[] = {
    {"config.json", 6193,
     "76d3ae4601ce939830b2517f4a6cadb86cc51316c3900af6b020b051c21a478c"},
    {"generation_config.json", 142,
     "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c"},
    {"vocab.json", 2776833,
     "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"},
    {"merges.txt", 1671853,
     "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"},
    {"model.safetensors", 1876091704,
     "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea"},
    {NULL, 0, NULL}};

static const file_t FILES_17[] = {
    {"config.json", 6194,
     "2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f"},
    {"generation_config.json", 142,
     "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c"},
    {"vocab.json", 2776833,
     "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"},
    {"merges.txt", 1671853,
     "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"},
    {"model.safetensors.index.json", 64821,
     "f994739fe38e5210b9e3e8ce6c6307315e2ceac3cb630e7b7414d69dce520f60"},
    {"model-00001-of-00002.safetensors", 4220320824,
     "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6"},
    {"model-00002-of-00002.safetensors", 478200688,
     "6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc"},
    {NULL, 0, NULL}};

static const file_t FILES_NANO[] = {
    {"config.json", 1936,
     "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95"},
    {"generation_config.json", 250,
     "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4"},
    {"processor_config.json", 1187,
     "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"},
    {"special_tokens_map.json", 4086,
     "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf"},
    {"tokenizer.json", 1816684,
     "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"},
    {"tokenizer_config.json", 4238,
     "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3"},
    {"alignment_tokenizer/tokenizer.json", 1639617,
     "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587"},
    {"alignment_tokenizer/tokenizer_config.json", 269,
     "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68"},
    {"model.safetensors", 912147414,
     "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"},
    {NULL, 0, NULL}};

static const file_t FILES_2B[] = {
    {"config.json", 1938,
     "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68"},
    {"generation_config.json", 250,
     "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4"},
    {"processor_config.json", 1187,
     "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"},
    {"special_tokens_map.json", 4086,
     "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf"},
    {"tokenizer.json", 1816684,
     "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"},
    {"tokenizer_config.json", 4238,
     "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3"},
    {"alignment_tokenizer/tokenizer.json", 1639617,
     "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587"},
    {"alignment_tokenizer/tokenizer_config.json", 269,
     "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68"},
    {"model.safetensors", 4294823566,
     "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30"},
    {NULL, 0, NULL}};

/* The Q8_0 GGUF models of the quickasr Hugging Face org, then the original weights. */
static const model_t MODELS[] = {
    {"qwen3-asr-0.6b", "qwen-0.6b 0.6b", "quickasr/Qwen3-ASR-0.6B-GGUF",
     "4fdd69ebbfc30edc969b8b5efba3b0c7492a8af5", "qwen3-asr-0.6b-gguf",
     "30 languages", FILES_GGUF_06},
    {"qwen3-asr-1.7b", "qwen 1.7b large", "quickasr/Qwen3-ASR-1.7B-GGUF",
     "bbf4e09ef2cb48b6c06ae14badef1f01cfbc1468", "qwen3-asr-1.7b-gguf",
     "30 languages, more accurate, about half as fast", FILES_GGUF_17},
    {"cohere-transcribe-2-nano", "cohere-nano", "quickasr/cohere-transcribe-2.0-nano-GGUF",
     "89142cfd93d66c0348f2d9a94572fc5dc15704e6", "cohere-transcribe-2.0-nano-gguf",
     "14 languages, fast, splits long audio itself", FILES_GGUF_NANO},
    {"cohere-transcribe-2", "cohere cohere-2b", "quickasr/cohere-transcribe-2.0-GGUF",
     "8aecc673eb82eb328148e682a5a5e0efaa1366be", "cohere-transcribe-2.0-gguf",
     "14 languages, for a GPU: slow on the CPU", FILES_GGUF_2B},
    {"qwen3-asr-0.6b-bf16", "0.6b-bf16", "Qwen/Qwen3-ASR-0.6B",
     "5eb144179a02acc5e5ba31e748d22b0cf3e303b0", "qwen3-asr-0.6b",
     "original weights", FILES_06},
    {"qwen3-asr-1.7b-bf16", "1.7b-bf16", "Qwen/Qwen3-ASR-1.7B",
     "7278e1e70fe206f11671096ffdd38061171dd6e5", "qwen3-asr-1.7b",
     "original weights", FILES_17},
    {"cohere-transcribe-2-nano-bf16", "cohere-nano-bf16", "CohereLabs/cohere-transcribe-2.0-nano",
     "d99838e261282b5198596c33d7a106ca66230ff0", "cohere-transcribe-2.0-nano",
     "original weights", FILES_NANO},
    {"cohere-transcribe-2-bf16", "cohere-bf16", "CohereLabs/cohere-transcribe-2.0",
     "e7a14c47621a0b2f905fe22e42f601ac0e218201", "cohere-transcribe-2.0",
     "original weights", FILES_2B},
};
#define N_MODELS ((int)(sizeof(MODELS) / sizeof(MODELS[0])))

const char *qa_model_names(void) {
    return "qwen3-asr-1.7b (qwen), qwen3-asr-0.6b (qwen-0.6b), cohere-transcribe-2 (cohere), "
           "cohere-transcribe-2-nano (cohere-nano), or one of these with -bf16 for the original "
           "weights; default: " QA_DEFAULT_MODEL;
}

static const model_t *find_model(const char *name) {
    size_t n = strlen(name);
    for (int i = 0; i < N_MODELS; i++) {
        if (strcasecmp(name, MODELS[i].name) == 0) return &MODELS[i];
        for (const char *a = MODELS[i].aliases; *a; ) {
            size_t l = strcspn(a, " ");
            if (l == n && strncasecmp(name, a, n) == 0) return &MODELS[i];
            a += l + (a[l] == ' ');
        }
    }
    return NULL;
}

static int is_dir(const char *p) {
    qa_stat_t st;
    return qa_stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

static int is_file(const char *p) {
    qa_stat_t st;
    return qa_stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static uint64_t file_size(const char *path) {
    qa_stat_t st;
    return qa_stat(path, &st) == 0 ? (uint64_t)st.st_size : 0;
}

/* A file as it should be. For the tests, which have no gigabytes to serve,
 * QUICKASR_TEST_FILE=<size>:<sha256> is what every file should be. */
static file_t expected(const file_t *f) {
    static _Thread_local char sha256[65];
    file_t x = *f;
    unsigned long long size;
    const char *e = qa_getenv("QUICKASR_TEST_FILE");
    if (e && sscanf(e, "%llu:%64s", &size, sha256) == 2) {
        x.size = size;
        x.sha256 = sha256;
    }
    return x;
}

/* The size only: hashing gigabytes at every start would take too long, and the
 * download did it. It tells a file that was cut off, or of another revision. */
static int have_file(const char *path, const file_t *f) {
    return is_file(path) && file_size(path) == expected(f).size;
}

static uint64_t model_bytes(const model_t *m) {
    uint64_t n = 0;
    for (const file_t *f = m->files; f->name; f++) n += f->size;
    return n;
}

static int cache_path(const char *sub, char *out, size_t cap) {
    const char *e = qa_getenv("QUICKASR_CACHE");
    int n;
    if (e && *e) {
        n = snprintf(out, cap, "%s" SEP "%s", e, sub);
    } else {
#ifdef _WIN32
        e = qa_getenv("LOCALAPPDATA");
        if (!e || !*e) return -1;
        n = snprintf(out, cap, "%s\\quickasr\\%s", e, sub);
#else
        const char *x = qa_getenv("XDG_CACHE_HOME");
        if (x && *x) {
            n = snprintf(out, cap, "%s/quickasr/%s", x, sub);
        } else {
            e = qa_getenv("HOME");
            if (!e || !*e) return -1;
            n = snprintf(out, cap, "%s/.cache/quickasr/%s", e, sub);
        }
#endif
    }
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

static int mkdirs(const char *path) {
    char p[4096];
    if (snprintf(p, sizeof(p), "%s", path) >= (int)sizeof(p)) return -1;
    for (char *s = p + 1; *s; s++) {
        if ((*s == '/' || *s == '\\') && s[-1] != ':') {
            char c = *s;
            *s = '\0';
            if (!is_dir(p) && qa_mkdir(p) != 0 && errno != EEXIST) return -1;
            *s = c;
        }
    }
    return is_dir(p) || qa_mkdir(p) == 0 || errno == EEXIST ? 0 : -1;
}

int qa_cache_dir(const char *sub, char *out, size_t cap) {
    return cache_path(sub, out, cap) == 0 && mkdirs(out) == 0 ? 0 : -1;
}

static int complete(const model_t *m, const char *dir) {
    char p[4096];
    for (const file_t *f = m->files; f->name; f++) {
        snprintf(p, sizeof(p), "%s" SEP "%s", dir, f->name);
        if (!have_file(p, f)) return 0;
    }
    return 1;
}

static void sleep_ms(int ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
#endif
}

static int pid_alive(long pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD code = 0;
    int alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
#else
    return kill((pid_t)pid, 0) == 0 || errno == EPERM;
#endif
}

/* A download in progress */
typedef struct {
    const qa_download_t *o;
    const model_t *m;
    const char *dir;
    uint64_t total, done;       /* bytes of the model, and last reported */
} fetch_t;

static void report(fetch_t *f, uint64_t done) {
    if (!f->o->progress || done == f->done) return;
    f->done = done;
    f->o->progress(done, f->total, f->o->userdata);
}

/* While a download runs (this process's or another's): report what is on disk.
 * Nonzero: stop. */
static int tick(void *userdata) {
    fetch_t *f = (fetch_t *)userdata;
    if (f->o->cancel && __atomic_load_n(f->o->cancel, __ATOMIC_RELAXED)) return 1;
    if (!f->o->progress) return 0;
    uint64_t done = 0;
    for (const file_t *x = f->m->files; x->name; x++) {
        char p[4400];
        int n = snprintf(p, sizeof(p) - 5, "%s" SEP "%s", f->dir, x->name);
        if (!have_file(p, x)) memcpy(p + n, ".part", 6);
        done += file_size(p);
    }
    /* All of it is reported at the end only, when the files are checked */
    report(f, done < f->total ? done : f->total - 1);
    return 0;
}

/* One download of a model at a time: the lock file holds the pid. A lock
 * whose process is gone (killed mid-download) is taken over. */
static int lock_take(const char *path, fetch_t *f) {
    int verbose = f->o->verbose;
    int told = 0;
    for (int waited = 0;; waited++) {
        if (tick(f)) return QA_MODEL_CANCELLED;
        if (waited % 10) {   /* look once a second, at cancel more often */
            sleep_ms(100);
            continue;
        }
        int fd = qa_open(path, O_CREAT | O_EXCL | O_WRONLY, 0644);
        if (fd >= 0) {
            char b[32];
            int n = snprintf(b, sizeof(b), "%ld\n", (long)getpid_());
            if (write(fd, b, (unsigned)n) != n) { /* the pid is only a hint */ }
            close(fd);
            return 0;
        }
        if (errno != EEXIST) {
            qa_log("cannot create %s: %s\n", path, strerror(errno));
            return -1;
        }
        long pid = 0;
        FILE *lock = qa_fopen(path, "r");
        if (lock) {
            if (fscanf(lock, "%ld", &pid) != 1) pid = 0;
            fclose(lock);
        }
        qa_stat_t st;
        int fresh = qa_stat(path, &st) == 0 && time(NULL) - st.st_mtime < 10;
        if (pid > 0 ? !pid_alive(pid) : !fresh) {
            qa_remove(path);
            waited = -1;
            continue;
        }
        if (verbose && !told) {
            qa_log("Waiting for another quickasr (process %ld) that is downloading this model...\n", pid);
            told = 1;
        }
    }
}

/* 0: the file at path is what it should be; 1: it is not; or QA_MODEL_CANCELLED */
static int check_file(const char *path, const file_t *want, fetch_t *f) {
    if (file_size(path) != want->size) return 1;
    FILE *in = qa_fopen(path, "rb");
    size_t cap = 1 << 20, n;
    unsigned char *buf = (unsigned char *)malloc(cap);
    int rc = in && buf ? 0 : 1;
    char hex[65] = "";
    qa_sha256_t sum;
    qa_sha256_init(&sum);
    while (rc == 0 && (n = fread(buf, 1, cap, in)) > 0) {
        qa_sha256_update(&sum, buf, n);
        if (tick(f)) rc = QA_MODEL_CANCELLED;
    }
    qa_sha256_final(&sum, hex);
    if (rc == 0 && strcmp(hex, want->sha256) != 0) rc = 1;
    free(buf);
    if (in) fclose(in);
    return rc;
}

#define FETCH_TRIES 4

/* curl url -> dest, through dest.part, which a later try or run goes on from, and
 * which becomes dest once its size and hash are right.
 * The tries are ours, not curl's --retry: with that, curl 8.14.1 (macOS's) exits
 * with 0 when the download failed. */
static int fetch(const char *url, const char *dest, const file_t *file, fetch_t *f) {
    file_t want = expected(file);
    char part[4400];
    snprintf(part, sizeof(part), "%s.part", dest);
    const char *argv[] = {"curl", "-fL", "-C", "-", "-sS", "-o", part, url, NULL};
    for (int try = 1;; try++) {
        if (file_size(part) > want.size) qa_remove(part);
        uint64_t before = file_size(part);
        /* A part that is whole: stopped before it was checked */
        int rc = before == want.size ? 0 : qa_run(argv, NULL, NULL, f->o->quiet, tick, f);
        if (rc == QA_RUN_NOT_FOUND || rc == 127) return QA_RUN_NOT_FOUND;
        if (rc == QA_RUN_CANCELLED) return QA_MODEL_CANCELLED;
        if (rc == 0) {
            rc = check_file(part, &want, f);
            if (rc == QA_MODEL_CANCELLED) return rc;
            if (rc == 0) {
                qa_remove(dest);
                if (qa_rename(part, dest) == 0) return 0;
                qa_log("cannot rename %s: %s\n", part, strerror(errno));
                return -1;
            }
            qa_remove(part);
            if (before > 0) continue;   /* it went on from a bad part: start over */
            qa_log("what was downloaded from %s is not the expected file (its size or SHA-256 differs). "
                   "Try again, or without a mirror or proxy (HF_ENDPOINT).\n", url);
            return -1;
        }
        if (try >= FETCH_TRIES) {
            qa_log("downloading %s failed (curl exit status %d). Check the connection; to use a "
                   "Hugging Face mirror, set HF_ENDPOINT (e.g. https://hf-mirror.com).\n", url, rc);
            return -1;
        }
        if (rc == 33) qa_remove(part);   /* the server can't go on from it */
        for (int i = 0; i < 20; i++) {
            if (tick(f)) return QA_MODEL_CANCELLED;
            sleep_ms(100);
        }
    }
}

static int download(const model_t *m, const char *dir, const qa_download_t *o) {
    int verbose = o->verbose;
    fetch_t f = {o, m, dir, model_bytes(m), UINT64_MAX};
    if (mkdirs(dir) != 0) {
        qa_log("cannot create %s: %s\n", dir, strerror(errno));
        return -1;
    }
    char lock[4200];
    snprintf(lock, sizeof(lock), "%s" SEP ".download.lock", dir);
    int rc = lock_take(lock, &f);
    if (rc != 0) return rc;

    const char *ep = qa_getenv("HF_ENDPOINT");
    char endpoint[512];
    snprintf(endpoint, sizeof(endpoint), "%s", ep && *ep ? ep : "https://huggingface.co");
    size_t el = strlen(endpoint);
    while (el > 0 && endpoint[el - 1] == '/') endpoint[--el] = '\0';

    int announced = 0;
    for (const file_t *x = m->files; x->name && rc == 0; x++) {
        char dest[4200], url[1024];
        snprintf(dest, sizeof(dest), "%s" SEP "%s", dir, x->name);
        if (have_file(dest, x)) continue;   /* earlier run, or the process we waited for */
        if (verbose && !announced) {
            qa_log("Downloading model %s (%.1f GB) to %s - first use only\n", m->name, f.total / 1e9, dir);
            announced = 1;
        }
        if (verbose) qa_log("  %s%s\n", x->name, is_file(dest) ? " (the one here is cut off, or of another version)" : "");
        /* files in a subdirectory (alignment_tokenizer/...) */
        const char *slash = strrchr(x->name, '/');
        if (slash) {
            char sub[4200];
            snprintf(sub, sizeof(sub), "%s" SEP "%.*s", dir, (int)(slash - x->name), x->name);
            if (mkdirs(sub) != 0) {
                qa_log("cannot create %s: %s\n", sub, strerror(errno));
                rc = -1;
                break;
            }
        }
        snprintf(url, sizeof(url), "%s/%s/resolve/%s/%s", endpoint, m->repo, m->revision, x->name);
        rc = tick(&f) ? QA_MODEL_CANCELLED : fetch(url, dest, x, &f);   /* a small file may never see a tick */
        if (rc == QA_RUN_NOT_FOUND) {
            qa_log("Downloading the model needs curl, which was not found. Install curl, or download "
                   "the files of %s/%s/tree/%s into %s yourself.\n",
                   endpoint, m->repo, m->revision, dir);
            rc = -1;
        }
    }
    qa_remove(lock);
    if (rc == 0) report(&f, f.total);
    if (rc == 0 && announced && verbose) qa_log("Model %s is ready.\n", m->name);
    return rc;
}

int qa_model_dir(const char *spec, const qa_download_t *dl, char *out, size_t cap) {
    if (!spec || !*spec) spec = qa_getenv("QUICKASR_MODEL");
    if (!spec || !*spec) spec = QA_DEFAULT_MODEL;
    /* A name is a name even beside a directory called the same: ./<dir> for that */
    const model_t *m = find_model(spec);
    size_t sl = strlen(spec);
    if (!m && (is_dir(spec) || (sl > 5 && strcmp(spec + sl - 5, ".gguf") == 0 && is_file(spec)))) {
        if (snprintf(out, cap, "%s", spec) >= (int)cap) return -1;
        return 0;
    }
    if (!m) {
        qa_log("Unknown model \"%s\": not a directory or .gguf file, nor one of %s\n", spec, qa_model_names());
        return QA_MODEL_UNKNOWN;
    }
    char root[4096];
    if (cache_path("models", root, sizeof(root)) != 0) {
        qa_log("No directory for downloaded models: set QUICKASR_CACHE\n");
        return -1;
    }
    if (snprintf(out, cap, "%s" SEP "%s", root, m->dir) >= (int)cap) return -1;
    if (complete(m, out)) return 0;
    return dl ? download(m, out, dl) : QA_MODEL_MISSING;
}

const char *qa_model_name(const char *spec) {
    if (!spec || !*spec) spec = qa_getenv("QUICKASR_MODEL");
    if (!spec || !*spec) spec = QA_DEFAULT_MODEL;
    const model_t *m = find_model(spec);
    return m ? m->name : NULL;
}

int qa_model_info(int i, qa_model_info_t *info) {
    if (i < 0 || i >= N_MODELS) return 0;
    const model_t *m = &MODELS[i];
    const char *def = qa_getenv("QUICKASR_MODEL");
    if (!def || !*def) def = QA_DEFAULT_MODEL;
    char root[4000];
    info->name = m->name;
    info->aliases = m->aliases;
    info->note = m->note;
    info->bytes = model_bytes(m);
    info->is_default = find_model(def) == m;
    info->path[0] = '\0';
    if (cache_path("models", root, sizeof(root)) == 0)
        snprintf(info->path, sizeof(info->path), "%s" SEP "%s", root, m->dir);
    info->downloaded = info->path[0] && complete(m, info->path);
    return 1;
}
