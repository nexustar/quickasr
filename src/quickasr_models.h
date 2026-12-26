/*
 * quickasr_models.h - model names, the model cache, and downloading (CLI)
 *
 * `-m qwen3-asr-1.7b` (short: `qwen`) and the others in quickasr_models.c (Q8_0
 * GGUF from the quickasr Hugging Face org; with -bf16 the original weights) are kept in
 * <cache>/models/ and downloaded with curl on first use. The cache is
 * $QUICKASR_CACHE, else $XDG_CACHE_HOME/quickasr or ~/.cache/quickasr
 * (Windows: %LOCALAPPDATA%\quickasr); $HF_ENDPOINT picks a Hugging Face
 * mirror.
 */
#ifndef QUICKASR_MODELS_H
#define QUICKASR_MODELS_H

#include <stddef.h>
#include <stdio.h>

/* Without -m, -d or $QUICKASR_MODEL. */
#if defined(__APPLE__) && defined(__aarch64__)
#define QA_DEFAULT_MODEL "qwen3-asr-1.7b"
#define QA_DEFAULT_MODEL_SIZE "2.8 GB"
#else
#define QA_DEFAULT_MODEL "qwen3-asr-0.6b"
#define QA_DEFAULT_MODEL_SIZE "1.2 GB"
#endif

/* The directory of model `spec`: a model name (NULL or "": $QUICKASR_MODEL,
 * else QA_DEFAULT_MODEL), else an existing directory or .gguf file as it is.
 * A named model missing from the cache is downloaded first when download is
 * set; verbose prints what happens to stderr. 0 on success, else -1 with the
 * reason logged. */
int qa_model_dir(const char *spec, int download, int verbose, char *out, size_t cap);

/* The model names with their size, and which are in the cache. */
void qa_models_print(FILE *out);

/* The path of <cache>/<sub>, created if missing. 0 on success. */
int qa_cache_dir(const char *sub, char *out, size_t cap);

/* Comma-separated model names, for messages. */
const char *qa_model_names(void);

#endif
