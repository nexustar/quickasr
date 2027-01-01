/*
 * cohere_asr.h - Cohere Transcribe 2 (cohere-transcribe-2.0, -nano) support
 *
 * FastConformer encoder + small Transformer decoder with cross-attention.
 * qa_load() detects these models from config.json and the qwen_* API
 * dispatches to the functions below, so the CLI is shared.
 */
#ifndef COHERE_ASR_H
#define COHERE_ASR_H

#include "qwen_asr.h"

/* 1 if model_dir/config.json declares model_type "cohere_asr_v2". */
int cohere_is_model_dir(const char *model_dir);

/* Load from an opened multi_safetensors_t* (owned by the qwen ctx). NULL on error. */
void *cohere_load(const char *model_dir, void *safetensors);
void cohere_free(void *co);
/* As qa_ctx_share(): the same weights, a state of its own. NULL if out of (GPU) memory. */
void *cohere_share(const void *co);

/* Have the --device GPU compile the shaders this model uses, with only two layers of
 * it loaded; the driver caches them for later runs. -1 on error. */
int cohere_warmup(const char *model_dir, void *safetensors);

/* Language as a code of quickasr_lang.h ("ja"); NULL or "" = auto.
 * Returns -1 if the model does not support it. */
int cohere_set_language(void *co, const char *code);
/* 1 if the Cohere models take this code. */
int cohere_has_language(const char *code);

/* 1 if the model runs on a GPU (--device). */
int cohere_on_gpu(void *co);

/* 1 if the model has its CTC head, which times the characters. */
int cohere_has_times(void *co);

/* 1 once a GPU computation failed (see qa_gpu_failed). */
int cohere_gpu_failed(void *co);

/* Offline transcription (audio longer than 30 s is split at quiet points). */
char *cohere_transcribe_audio(qwen_ctx_t *ctx, const float *samples, int n_samples);

/* Streaming: file (samples) or live (live != NULL). */
char *cohere_transcribe_stream(qwen_ctx_t *ctx, const float *samples, int n_samples,
                               qwen_live_audio_t *live);

#endif
