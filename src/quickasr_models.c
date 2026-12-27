//go:build !quickasr_system

/*
 * quickasr_models.c - model names, the model cache, and downloading
 */

#include "quickasr_models.h"
#include "quickasr_fs.h"
#include "quickasr_log.h"
#include "quickasr_proc.h"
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
    const char *name;
    const char *aliases;        /* other -m names, space separated; the first is shown */
    const char *repo;           /* Hugging Face repository */
    const char *dir;            /* directory in the cache */
    const char *note;
    uint64_t bytes;             /* of its files */
    const char *const *files;
} model_t;

static const char *const FILES_ONE[] = {
    "config.json", "generation_config.json", "vocab.json", "merges.txt", "model.safetensors", NULL};
static const char *const FILES_TWO[] = {
    "config.json", "generation_config.json", "vocab.json", "merges.txt",
    "model.safetensors.index.json", "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors", NULL};
static const char *const FILES_COHERE[] = {
    "config.json", "generation_config.json", "processor_config.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json", "model.safetensors", NULL};

static const char *const FILES_GGUF_06[] = {
    "Qwen3-ASR-0.6B-Q8_0.gguf", "mmproj-Qwen3-ASR-0.6B-BF16.gguf", NULL};
static const char *const FILES_GGUF_17[] = {
    "Qwen3-ASR-1.7B-Q8_0.gguf", "mmproj-Qwen3-ASR-1.7B-BF16.gguf", NULL};
static const char *const FILES_GGUF_NANO[] = {
    "cohere-transcribe-2.0-nano-Q8_0.gguf", "mmproj-cohere-transcribe-2.0-nano-Q8_0.gguf", NULL};
static const char *const FILES_GGUF_2B[] = {
    "cohere-transcribe-2.0-Q8_0.gguf", "mmproj-cohere-transcribe-2.0-Q8_0.gguf", NULL};

/* The Q8_0 GGUF models of the quickasr Hugging Face org, then the original weights. */
static const model_t MODELS[] = {
    {"qwen3-asr-0.6b", "qwen-0.6b 0.6b", "quickasr/Qwen3-ASR-0.6B-GGUF", "qwen3-asr-0.6b-gguf",
     "30 languages", 1163883104, FILES_GGUF_06},
    {"qwen3-asr-1.7b", "qwen 1.7b large", "quickasr/Qwen3-ASR-1.7B-GGUF", "qwen3-asr-1.7b-gguf",
     "30 languages, more accurate, about half as fast", 2767919424, FILES_GGUF_17},
    {"cohere-transcribe-2-nano", "cohere-nano", "quickasr/cohere-transcribe-2.0-nano-GGUF",
     "cohere-transcribe-2.0-nano-gguf", "14 languages, fast, splits long audio itself", 516236576, FILES_GGUF_NANO},
    {"cohere-transcribe-2", "cohere cohere-2b", "quickasr/cohere-transcribe-2.0-GGUF",
     "cohere-transcribe-2.0-gguf", "14 languages, for a GPU: slow on the CPU", 2324861568, FILES_GGUF_2B},
    {"qwen3-asr-0.6b-bf16", "0.6b-bf16", "Qwen/Qwen3-ASR-0.6B", "qwen3-asr-0.6b",
     "original weights", 1880546725, FILES_ONE},
    {"qwen3-asr-1.7b-bf16", "1.7b-bf16", "Qwen/Qwen3-ASR-1.7B", "qwen3-asr-1.7b",
     "original weights", 4703041355, FILES_TWO},
    {"cohere-transcribe-2-nano-bf16", "cohere-nano-bf16", "CohereLabs/cohere-transcribe-2.0-nano",
     "cohere-transcribe-2.0-nano", "original weights", 915615681, FILES_COHERE},
    {"cohere-transcribe-2-bf16", "cohere-bf16", "CohereLabs/cohere-transcribe-2.0",
     "cohere-transcribe-2.0", "original weights", 4298291835, FILES_COHERE},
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
    for (int i = 0; m->files[i]; i++) {
        snprintf(p, sizeof(p), "%s" SEP "%s", dir, m->files[i]);
        if (!is_file(p)) return 0;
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
    uint64_t done;              /* last reported */
} fetch_t;

static uint64_t file_size(const char *path) {
    qa_stat_t st;
    return qa_stat(path, &st) == 0 ? (uint64_t)st.st_size : 0;
}

static void report(fetch_t *f, uint64_t done) {
    if (!f->o->progress || done == f->done) return;
    f->done = done;
    f->o->progress(done, f->m->bytes, f->o->userdata);
}

/* While a download runs (this process's or another's): report what is on disk.
 * Nonzero: stop. */
static int tick(void *userdata) {
    fetch_t *f = (fetch_t *)userdata;
    if (f->o->cancel && __atomic_load_n(f->o->cancel, __ATOMIC_RELAXED)) return 1;
    if (!f->o->progress) return 0;
    uint64_t done = 0;
    for (int i = 0; f->m->files[i]; i++) {
        char p[4400];
        int n = snprintf(p, sizeof(p) - 5, "%s" SEP "%s", f->dir, f->m->files[i]);
        uint64_t size = file_size(p);
        if (!size) {
            memcpy(p + n, ".part", 6);
            size = file_size(p);
        }
        done += size;
    }
    /* The size is what it was at this release: all of it is reported at the end only */
    report(f, done < f->m->bytes ? done : f->m->bytes - 1);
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

#define FETCH_TRIES 4

/* curl url -> dest, through dest.part, which a later try or run goes on from.
 * The tries are ours, not curl's --retry: with that, curl 8.14.1 (macOS's) exits
 * with 0 when the download failed, and a cut-off file would pass for a whole one. */
static int fetch(const char *url, const char *dest, fetch_t *f) {
    char part[4400];
    snprintf(part, sizeof(part), "%s.part", dest);
    const char *argv[] = {"curl", "-fL", "-C", "-", "-sS", "-o", part, url, NULL};
    for (int try = 1;; try++) {
        int rc = qa_run(argv, NULL, NULL, f->o->quiet, tick, f);
        if (rc == QA_RUN_NOT_FOUND || rc == 127) return QA_RUN_NOT_FOUND;
        if (rc == QA_RUN_CANCELLED) return QA_MODEL_CANCELLED;
        if (rc == 0) {
            qa_remove(dest);
            if (qa_rename(part, dest) != 0) {
                qa_log("cannot rename %s: %s\n", part, strerror(errno));
                return -1;
            }
            return 0;
        }
        /* 33: the server can't go on from the part. 22, an HTTP error, may be
         * for a part that is already whole (416): start over, but only once
         * waiting didn't help, as it may be gigabytes. */
        int over = is_file(part) && (rc == 33 || (rc == 22 && try == FETCH_TRIES));
        if (over) qa_remove(part);
        if (try >= FETCH_TRIES && !(over && rc == 22)) {
            qa_log("downloading %s failed (curl exit status %d). Check the connection; to use a "
                   "Hugging Face mirror, set HF_ENDPOINT (e.g. https://hf-mirror.com).\n", url, rc);
            return -1;
        }
        for (int i = 0; i < 20; i++) {
            if (tick(f)) return QA_MODEL_CANCELLED;
            sleep_ms(100);
        }
    }
}

static int download(const model_t *m, const char *dir, const qa_download_t *o) {
    int verbose = o->verbose;
    fetch_t f = {o, m, dir, UINT64_MAX};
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
    for (int i = 0; m->files[i] && rc == 0; i++) {
        char dest[4200], url[1024];
        snprintf(dest, sizeof(dest), "%s" SEP "%s", dir, m->files[i]);
        if (is_file(dest)) continue;   /* earlier run, or the process we waited for */
        if (verbose && !announced) {
            qa_log("Downloading model %s (%.1f GB) to %s - first use only\n", m->name, m->bytes / 1e9, dir);
            announced = 1;
        }
        if (verbose) qa_log("  %s\n", m->files[i]);
        /* files in a subdirectory (alignment_tokenizer/...) */
        const char *slash = strrchr(m->files[i], '/');
        if (slash) {
            char sub[4200];
            snprintf(sub, sizeof(sub), "%s" SEP "%.*s", dir, (int)(slash - m->files[i]), m->files[i]);
            if (mkdirs(sub) != 0) {
                qa_log("cannot create %s: %s\n", sub, strerror(errno));
                rc = -1;
                break;
            }
        }
        snprintf(url, sizeof(url), "%s/%s/resolve/main/%s", endpoint, m->repo, m->files[i]);
        rc = tick(&f) ? QA_MODEL_CANCELLED : fetch(url, dest, &f);   /* a small file may never see a tick */
        if (rc == QA_RUN_NOT_FOUND) {
            qa_log("Downloading the model needs curl, which was not found. Install curl, or download "
                   "the files of %s/%s into %s yourself.\n",
                   endpoint, m->repo, dir);
            rc = -1;
        }
    }
    qa_remove(lock);
    if (rc == 0) report(&f, m->bytes);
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

int qa_model_info(int i, qa_model_info_t *info) {
    if (i < 0 || i >= N_MODELS) return 0;
    const model_t *m = &MODELS[i];
    const char *def = qa_getenv("QUICKASR_MODEL");
    if (!def || !*def) def = QA_DEFAULT_MODEL;
    char root[4000];
    info->name = m->name;
    info->aliases = m->aliases;
    info->note = m->note;
    info->bytes = m->bytes;
    info->is_default = find_model(def) == m;
    info->path[0] = '\0';
    if (cache_path("models", root, sizeof(root)) == 0)
        snprintf(info->path, sizeof(info->path), "%s" SEP "%s", root, m->dir);
    info->downloaded = info->path[0] && complete(m, info->path);
    return 1;
}
