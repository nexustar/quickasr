/*
 * quickasr_models.h - model names, the model cache, and downloading (CLI)
 *
 * `-m 0.6b` (the default), `1.7b`, `cohere-nano`, `cohere` (Q8_0 GGUF from the
 * quickasr Hugging Face org) and `0.6b-bf16`, `1.7b-bf16`, `cohere-nano-bf16`,
 * `cohere-bf16` (the original weights) are kept in
 * <cache>/models/ and downloaded with curl on first use. The cache is
 * $QUICKASR_CACHE, else $XDG_CACHE_HOME/quickasr or ~/.cache/quickasr
 * (Windows: %LOCALAPPDATA%\quickasr); $HF_ENDPOINT picks a Hugging Face
 * mirror.
 */
#ifndef QUICKASR_MODELS_H
#define QUICKASR_MODELS_H

#include <stddef.h>
#include <stdio.h>

#define QA_DEFAULT_MODEL "0.6b"

/* The directory of model `spec`: an existing directory as it is, else a
 * model name (NULL or "": $QUICKASR_MODEL, else QA_DEFAULT_MODEL). A named
 * model missing from the cache is downloaded first when download is set;
 * verbose prints what happens to stderr. 0 on success, else -1 with the
 * reason logged. */
int qa_model_dir(const char *spec, int download, int verbose, char *out, size_t cap);

/* The model names with their size, and which are in the cache. */
void qa_models_print(FILE *out);

/* The path of <cache>/<sub>, created if missing. 0 on success. */
int qa_cache_dir(const char *sub, char *out, size_t cap);

/* Comma-separated model names, for messages. */
const char *qa_model_names(void);

#endif
