/*
 * qwen_ggml.h - encoder and decoder on a ggml device (Metal, Vulkan; --device)
 */

#ifndef QWEN_GGML_H
#define QWEN_GGML_H

#include "qwen_asr.h"

#ifdef USE_GGML
/* Once per process: route ggml's log to qa_log, set the Vulkan shader cache. */
void qa_ggml_setup(void);

/* Print the ggml GPUs to out (--list-devices), marking the one
 * --device gpu picks, as the default too with gpu_is_default; with json, as
 * ",{...}" array elements. 0 on success. */
int qwen_ggml_list_devices(FILE *out, int json, int gpu_is_default);
/* Initialize the --device GPU and free it again: compiles its shaders */
int qwen_ggml_warmup(void);
/* Run the graphs of a loaded model, cut to two layers, over the shapes that
 * decide which Vulkan pipelines they use. 0 on success. */
int qa_ggml_warmup_model(qwen_ctx_t *ctx);

/* Shared by the model warmups: up to four threads run worker(arg), which takes
 * shapes 0..n-1 off qa_warm_next() (-1: done) and sets failed on an error. */
typedef struct { int n, stride, next, failed; } qa_warm_t;
int qa_warm_next(qa_warm_t *w);
int qa_warm_run(qa_warm_t *w, void *(*worker)(void *), void *arg);

/* Upload the loaded decoder weights to the qwen_device GPU. 0 on success,
 * -1 when "gpu" finds none, -2 when no GPU has that name. */
int qwen_ggml_decoder_init(qwen_ctx_t *ctx);
void qwen_ggml_decoder_free(qwen_ctx_t *ctx);
/* The ggml_dec of a ctx that shares the weights of another's: its own backend, KV cache
 * and scheduler. NULL if out of (GPU) memory. */
void *qa_ggml_share(const void *ggml_dec, const qwen_config_t *cfg);

/* A GPU computation failed (out of memory, say): report it once and set
 * ctx->gpu_failed. Every later GPU call then fails at once, and the
 * transcription returns NULL rather than a wrong result. */
void qwen_ggml_lost(qwen_ctx_t *ctx);

/* QUICKASR_GPU_FAIL_AT=n (debug): the n-th GPU computation of the process
 * fails, to test that path. 1 when this one should. */
int qa_ggml_fail_test(void);

/* Run n embeddings at positions kv_cache_len.. and append them to the device
 * KV cache. With want_logits, the logits of all n rows are kept for
 * qwen_ggml_logits(). Does not advance ctx->kv_cache_len. 0 on success. */
int qwen_ggml_decode(qwen_ctx_t *ctx, const float *embeds, int n, int want_logits);
const float *qwen_ggml_logits(qwen_ctx_t *ctx, int row);

/* Encoder on the same device; qwen_ggml_encoder_forward mirrors
 * qwen_encoder_forward (returns malloc'd [seq, output_dim] or NULL). */
int qwen_ggml_encoder_init(qwen_ctx_t *ctx);
/* The weights' way from the mapped model files (multi_safetensors_t) to the
 * device. Where it can use host memory in place (Metal on Apple silicon), a
 * Q8_0 matrix of a GGUF file is used straight from the mapping; the rest is
 * copied, and the file pages it came from are dropped from memory. Off with
 * QUICKASR_GPU_COPY=1, which copies everything. */
typedef struct qa_ggml_files qa_ggml_files_t;
struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_context;
struct ggml_tensor;
qa_ggml_files_t *qa_ggml_files_new(struct ggml_backend *dev, void *safetensors);
void qa_ggml_files_free(qa_ggml_files_t *f);
/* A weight's device tensor [ne0 = in, ne1 = out]: Q8_0 for int8 weights, else
 * F16. Call before allocating the context's other tensors: one used in place
 * already has its memory. Then its upload, 0 on success. */
struct ggml_tensor *qa_ggml_new_w(qa_ggml_files_t *f, struct ggml_context *c, const qwen_w_t *w);
int qa_ggml_upload_w(qa_ggml_files_t *f, struct ggml_tensor *t, const qwen_w_t *w);
/* Allocate the tensors of c, which hold weights: the GPU may not write to them. */
struct ggml_backend_buffer *qa_ggml_alloc_weights(struct ggml_context *c, struct ggml_backend *dev);
float *qwen_ggml_encoder_forward(qwen_ctx_t *ctx, const float *mel, int mel_frames, int *out_seq_len);
#endif

#endif /* QWEN_GGML_H */
