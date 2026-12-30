/*
 * quickasr_models.h - model names, the model cache, and downloading
 *
 * `-m qwen3-asr-1.7b` (short: `qwen`) and the others in quickasr_models.c (Q8_0
 * GGUF from the quickasr Hugging Face org; with -bf16 the original weights) are kept in
 * <cache>/models/ and downloaded with curl on first use, from a fixed revision
 * and checked against its sizes and SHA-256 sums; a file there of another size is
 * downloaded again. The cache is
 * $QUICKASR_CACHE, else $XDG_CACHE_HOME/quickasr or ~/.cache/quickasr
 * (Windows: %LOCALAPPDATA%\quickasr); $HF_ENDPOINT picks a Hugging Face
 * mirror.
 */
#ifndef QUICKASR_MODELS_H
#define QUICKASR_MODELS_H

#include <stddef.h>
#include <stdint.h>

/* Without -m, -d or $QUICKASR_MODEL. */
#if defined(__APPLE__) && defined(__aarch64__)
#define QA_DEFAULT_MODEL "qwen3-asr-1.7b"
#define QA_DEFAULT_MODEL_SIZE "2.8 GB"
#else
#define QA_DEFAULT_MODEL "qwen3-asr-0.6b"
#define QA_DEFAULT_MODEL_SIZE "1.2 GB"
#endif

typedef struct {
    int verbose;                /* report what happens (qa_log) */
    const int *cancel;          /* NULL, or set nonzero by another thread: stop */
    void (*progress)(uint64_t done, uint64_t total, void *userdata);   /* or NULL; bytes, on this thread */
    void *userdata;
    int quiet;                  /* keep curl's own errors off stderr */
} qa_download_t;

/* The directory of model `spec`: a model name (NULL or "": $QUICKASR_MODEL,
 * else QA_DEFAULT_MODEL), else an existing directory or .gguf file as it is.
 * A named model missing from the cache is downloaded first, unless download is
 * NULL. 0 on success, else a QA_MODEL_* code, with the reason logged for the
 * first two. */
#define QA_MODEL_FAILED (-1)
#define QA_MODEL_UNKNOWN (-2)     /* no such name or path */
#define QA_MODEL_MISSING (-3)     /* not downloaded, and download is NULL */
#define QA_MODEL_CANCELLED (-4)
int qa_model_dir(const char *spec, const qa_download_t *download, char *out, size_t cap);

/* The full name of the model `spec` names (NULL or "": as above); NULL for a path. */
const char *qa_model_name(const char *spec);

/* The i-th named model; returns 0 past the last one. */
typedef struct {
    const char *name;
    const char *aliases;        /* space separated, the shortest first */
    const char *note;
    uint64_t bytes;
    int is_default;
    int downloaded;
    char path[4096];            /* where it is, or would be ("": no cache directory) */
} qa_model_info_t;
int qa_model_info(int i, qa_model_info_t *info);

/* The path of <cache>/<sub>, created if missing. 0 on success. */
int qa_cache_dir(const char *sub, char *out, size_t cap);

/* Comma-separated model names, for messages. */
const char *qa_model_names(void);

#endif
