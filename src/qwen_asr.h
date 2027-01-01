/*
 * qwen_asr.h - Qwen3-ASR Pure C Inference Engine
 *
 * Supports both Qwen3-ASR-1.7B and Qwen3-ASR-0.6B models.
 */

#ifndef QWEN_ASR_H
#define QWEN_ASR_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>
#include "quickasr_kernels.h"

/* ========================================================================
 * Constants
 * ======================================================================== */

#define QWEN_SAMPLE_RATE      16000
#define QWEN_MEL_BINS         128
#define QWEN_HOP_LENGTH       160
#define QWEN_WINDOW_SIZE      400
#define QWEN_VOCAB_SIZE       151936

/* Maximum layer counts (for static array sizing) */
#define QWEN_MAX_ENC_LAYERS   24
#define QWEN_MAX_DEC_LAYERS   28

/* Special token IDs */
#define QWEN_TOKEN_IM_START     151644
#define QWEN_TOKEN_IM_END       151645
#define QWEN_TOKEN_ENDOFTEXT    151643
#define QWEN_TOKEN_AUDIO_START  151669
#define QWEN_TOKEN_AUDIO_END    151670
#define QWEN_TOKEN_AUDIO_PAD    151676
#define QWEN_TOKEN_ASR_TEXT     151704

/* Conv2D stem constants */
#define QWEN_CONV_HIDDEN      480
#define QWEN_CONV_KERNEL      3

/* ========================================================================
 * Model Configuration (populated from config.json)
 * ======================================================================== */

typedef struct {
    /* Audio encoder */
    int enc_d_model;           /* 1024 or 896 */
    int enc_layers;            /* 24 or 18 */
    int enc_heads;             /* 16 or 14 */
    int enc_head_dim;          /* 64 */
    int enc_ffn_dim;           /* 4096 or 3584 */
    int enc_output_dim;        /* 2048 or 1024 */
    int enc_n_window;          /* 50 */
    int enc_n_window_infer;    /* 800 */
    int enc_chunk_size;        /* n_window * 2 = 100 */
    int enc_conv_proj_dim;     /* CONV_HIDDEN * 16 = 7680 */

    /* LLM decoder */
    int dec_hidden;            /* 2048 or 1024 */
    int dec_layers;            /* 28 */
    int dec_heads;             /* 16 */
    int dec_kv_heads;          /* 8 */
    int dec_head_dim;          /* 128 */
    int dec_intermediate;      /* 6144 or 3072 */
    int vocab_size;            /* 151936 */
    float dec_rms_norm_eps;    /* 1e-6 */
    float dec_rope_theta;      /* 1e6 */
    int hf_layout;             /* 1 = -hf repo naming (model.* instead of thinker.*) */
} qwen_config_t;

/* ========================================================================
 * Audio Encoder Layer
 * ======================================================================== */

typedef struct {
    /* Self-attention (ALL have biases). With qa_enc_f32(), qa_encoder_expand_f32()
     * adds f32 copies of the bf16 matrices (w.f). */
    qwen_w_t wq, wk, wv, wo;   /* [d_model, d_model] */
    float *wq_bias;            /* [d_model] */
    float *wk_bias;            /* [d_model] */
    float *wv_bias;            /* [d_model] */
    float *wo_bias;            /* [d_model] */

    /* Pre-attention LayerNorm (with bias) */
    float *attn_norm_weight;   /* [d_model] */
    float *attn_norm_bias;     /* [d_model] */

    /* FFN: GELU(fc1(x)) -> fc2 (ALL have biases) */
    qwen_w_t fc1;              /* [ffn_dim, d_model] */
    float *fc1_bias;           /* [ffn_dim] */
    qwen_w_t fc2;              /* [d_model, ffn_dim] */
    float *fc2_bias;           /* [d_model] */

    /* Pre-FFN LayerNorm (with bias) */
    float *ffn_norm_weight;    /* [d_model] */
    float *ffn_norm_bias;      /* [d_model] */
} qwen_enc_layer_t;

typedef struct {
    /* Conv2D stem (3 layers, each 3x3, stride 2) */
    float *conv1_weight;       /* [480, 1, 3, 3] */
    float *conv1_bias;         /* [480] */
    float *conv2_weight;       /* [480, 480, 3, 3] */
    float *conv2_bias;         /* [480] */
    float *conv3_weight;       /* [480, 480, 3, 3] */
    float *conv3_bias;         /* [480] */

    /* Conv output projection */
    qwen_w_t conv_out;         /* [d_model, 7680] */

    /* Transformer layers */
    qwen_enc_layer_t layers[QWEN_MAX_ENC_LAYERS];

    /* Final LayerNorm */
    float *ln_post_weight;     /* [d_model] */
    float *ln_post_bias;       /* [d_model] */

    /* Projection layers */
    qwen_w_t proj1;            /* [d_model, d_model] */
    float *proj1_bias;         /* [d_model] */
    qwen_w_t proj2;            /* [output_dim, d_model] */
    float *proj2_bias;         /* [output_dim] */
} qwen_encoder_t;

/* ========================================================================
 * LLM Decoder Layer
 * ======================================================================== */

typedef struct {
    /* Self-attention (NO biases in decoder) */
    qwen_w_t wq;               /* [n_heads*head_dim, hidden] */
    qwen_w_t wk;               /* [n_kv_heads*head_dim, hidden] */
    qwen_w_t wv;               /* [n_kv_heads*head_dim, hidden] */
    qwen_w_t wo;               /* [hidden, n_heads*head_dim] */

    /* Per-head Q/K RMSNorm */
    float *q_norm_weight;      /* [head_dim] = [128] */
    float *k_norm_weight;      /* [head_dim] = [128] */

    /* RMSNorm (no bias) */
    float *input_norm;         /* [hidden] */
    float *post_attn_norm;     /* [hidden] */

    /* SwiGLU MLP (NO biases) */
    qwen_w_t gate;             /* [intermediate, hidden]; unset in q8-1 models */
    qwen_w_t up;               /* [intermediate, hidden]; unset in q8-1 models */
    qwen_w_t down;             /* [hidden, intermediate] */

    /* gate and up with their rows interleaved [2*intermediate, hidden], for the
     * CPU decoder: fused in q8-1 files, two Q8_0 matrices read in turn, or for
     * bf16 a heap copy (qa_decoder_fuse_gate_up()) */
    qwen_w_t gate_up;
} qwen_dec_layer_t;

typedef struct {
    /* Token embeddings (tied with lm_head) */
    qwen_w_t tok_emb;              /* [vocab_size, hidden], the output layer too: bf16 or Q8_0 */

    /* Transformer layers */
    qwen_dec_layer_t layers[QWEN_MAX_DEC_LAYERS];

    /* Final RMSNorm */
    float *norm;               /* [hidden] */
} qwen_decoder_t;

/* ========================================================================
 * Token Callback (streaming output)
 * ======================================================================== */

/* Called for each decoded text token during autoregressive generation.
 * 'piece' is the decoded token string (UTF-8). */
typedef void (*qwen_token_cb)(const char *piece, void *userdata);

/* Streaming update callback, called once per decoded chunk when anything
 * changed. `commit` is new text that is final and will not be revised; append
 * it. `tail` is the current provisional continuation after all committed text;
 * it replaces the previous tail and may be rewritten or withdrawn. Both are
 * valid UTF-8 and either may be empty. */
typedef void (*qwen_stream_update_cb)(const char *commit, const char *tail, void *userdata);

/* A subtitle cue: its times in seconds and its text, one line or two. */
typedef void (*qa_cue_cb)(double start, double end, const char *text, void *userdata);

/* ========================================================================
 * Main Context
 * ======================================================================== */

typedef struct {
    int shares;                /* made by qa_ctx_share(): the weights, files and tokenizer are another's */
    qa_scratch_t *scratch;     /* the kernels' buffers */
    qwen_config_t config;
    void *cohere;              /* Cohere Transcribe model (cohere_asr.c), else NULL */
    qwen_encoder_t encoder;
    qwen_decoder_t decoder;

    /* Model files (kept open for mmap) */
    void *safetensors;         /* multi_safetensors_t* */
    char model_dir[512];
    struct qwen_tokenizer *tokenizer;  /* loaded and freed with the model (not in a warmup) */

    /* KV cache for decoder */
    float *kv_cache_k;         /* [layers, max_seq, kv_heads * head_dim] */
    float *kv_cache_v;
    int kv_cache_len;
    int kv_cache_max;
    void *ggml_dec;            /* decoder on a ggml GPU (--device), else NULL */
    int ggml_enc;              /* encoder on that device too (QWEN_GPU_ENC, default on) */

    /* Persistent decoder buffers (single-token generation) */
    float *dec_x, *dec_x_norm, *dec_q, *dec_k, *dec_v;
    float *dec_attn_out, *dec_proj_out;
    float *dec_gate, *dec_up, *dec_ffn_out;
    float *dec_rope_cos, *dec_rope_sin;

    /* Persistent decoder prefill buffers (multi-token prefill) */
    float *pref_x, *pref_x_norm, *pref_q, *pref_k, *pref_v;
    float *pref_attn_out, *pref_proj_out, *pref_ffn_out;
    float *pref_gate, *pref_gate_up;
    int pref_seq_cap;

    /* Row buffers of qwen_decoder_forward_batch */
    float *bat_x, *bat_x_norm, *bat_q, *bat_k, *bat_v;
    float *bat_attn_out, *bat_proj_out, *bat_gate, *bat_ffn_out;
    int bat_cap;                              /* rows */

    /* The decoder step qwen_decoder_next_excluding refers to */
    const float *last_x;                      /* CPU: its final hidden state */
    int last_row;                             /* GPU: its row of the last logits */

    /* Cached RoPE tables for decoder positions */
    float *rope_cache_cos, *rope_cache_sin;   /* [pos, head_dim] */
    float *rope_inv_freq;                     /* [head_dim / 2] */
    int rope_cache_cap;                       /* cached positions */
    int rope_inv_freq_half;                   /* cached half-dim */

    /* Token streaming callback (optional) */
    qwen_token_cb token_cb;
    void *token_cb_userdata;
    qwen_stream_update_cb stream_update_cb;
    void *stream_update_cb_userdata;
    qa_cue_cb cue_cb;              /* offline: subtitle cues, segment by segment (quickasr_subtitle.h) */
    void *cue_cb_userdata;

    /* Segmentation settings */
    float segment_sec;             /* 0 = by itself: 30 s for audio over a minute */
    float search_sec;              /* segment-cutting silence search window ± seconds (default 3) */

    /* Streaming settings */
    float stream_chunk_sec;        /* chunk interval in seconds (default 2.0) */
    int stream_rollback;           /* tokens to roll back per chunk (default 5) */
    int stream_unfixed_chunks;     /* cold-start chunks without prefix (default 2) */
    int stream_max_new_tokens;     /* max generated tokens per streaming step (default 32) */
    int past_text_conditioning;    /* 1=enable past text conditioning in -S/--stream (default: off).
                                    * In segmented mode, this also enables boundary cleanup/post-processing. */
    int skip_silence;              /* 1=drop long silent spans before transcription */
    int stream_idle_flush_ms;      /* live stream: when no audio arrives for this long, decode what
                                    * is buffered and emit the held-back tail (default 800, 0=off) */
    int stream_pause_reset_ms;     /* live stream: after a pause this long, drop the text prefix and older
                                    * cached audio so the next speech starts clean (default 3000, 0=off) */
    float stream_speech_gate;      /* stream with a forced language: skip a step whose own "language"
                                    * prediction is None at least this likely (default 0.5, 0=off) */
    int stream_log;                /* stream: log resets, recoveries and language changes to stderr */

    /* Optional prompt/language controls */
    char *prompt;                  /* system prompt text (UTF-8) */
    char *force_language;          /* normalized language name, or NULL */
    int *prompt_tokens;            /* cached token ids for prompt text */
    int n_prompt_tokens;
    int *force_prompt_tokens;      /* cached token ids for "language X" + <asr_text> */
    int none_lang_token;           /* first token of "None" after "language" (speech gate) */
    int lang_word_token;           /* the "language" token that opens the language header */
    int probe_row;                 /* row of the next prefill whose next-token logits to keep (-1: none) */
    int probe_ready;               /* the GPU prefill left that row's logits in its logits buffer */
    int n_force_prompt_tokens;
    int prompt_tokens_ready;       /* cache valid flag */

    /* Stop conditions, checked by the decode and stream loops */
    int cancel;                    /* qa_cancel() from another thread: stop now */
    const int *cancel_flag;        /* the caller's own flag for this call, or NULL */
    int gpu_failed;                /* a GPU computation failed (qwen_ggml_lost) */

    /* Per-run performance stats (populated by last transcription call) */
    double perf_total_ms;          /* end-to-end inference time in milliseconds */
    int perf_text_tokens;          /* emitted text tokens (after <asr_text>) */
    double perf_audio_ms;          /* input audio duration in milliseconds */
    double perf_encode_ms;         /* mel + encoder time in milliseconds */
    double perf_decode_ms;         /* decoder prefill + decode time in milliseconds */
} qwen_ctx_t;

/* ========================================================================
 * Live Audio (quickasr_audio.h)
 * ======================================================================== */

typedef struct {
    /* Written by the thread that pushes, under mutex */
    float *samples;
    int64_t sample_offset;      /* global index of samples[0] */
    int64_t n_samples;          /* number of valid samples in buffer */
    int64_t capacity;           /* allocated capacity (in samples) */
    int eof;
    int abort;                  /* stop streaming now, without decoding the rest */
    pthread_mutex_t mutex;
    pthread_cond_t cond;
} qwen_live_audio_t;

/* ========================================================================
 * API Functions
 * ======================================================================== */

/* Load model from directory */
qwen_ctx_t *qa_load(const char *model_dir);

/* QUICKASR_ENC_F32=1: a CPU encoder keeps f32 copies of its matrices (a little faster,
 * twice their size in the file) instead of converting the bf16 ones in every call. */
int qa_enc_f32(void);

/* __metadata__ value of the int8 safetensors models of earlier releases, still read */
#define QWEN_Q8_FORMAT "q8-1"

/* A ctx on the weights of another (one from qa_load()), with a state of its own: the two can
 * run at the same time. To be freed before that one. NULL if out of (GPU) memory. */
qwen_ctx_t *qa_ctx_share(const qwen_ctx_t *ctx);

/* Free all resources */
void qwen_free(qwen_ctx_t *ctx);

/* Stop the transcription or stream running on ctx (from another thread):
 * it returns NULL soon, after the step in progress. qa_cancel_reset()
 * before the next one. */
void qa_cancel(qwen_ctx_t *ctx);
void qa_cancel_reset(qwen_ctx_t *ctx);
int qa_cancelled(qwen_ctx_t *ctx);

/* A GPU computation failed: the model's GPU state is unusable, and every
 * transcription returns NULL. Free the model and load it again. */
int qa_gpu_failed(qwen_ctx_t *ctx);

/* Either of the two: loops stop. */
int qa_should_stop(qwen_ctx_t *ctx);

/* First guess of a live stream: samples after which it is decoded once ahead of the
 * first chunk, for its tail only (0: not for this stream). */
int qa_first_guess_samples(const qwen_ctx_t *ctx);
/* 1 if those samples are loud enough to decode. */
int qa_first_guess_audible(const float *samples, int n, int chunk_samples);

/* Set a callback to receive each decoded token as it's generated.
 * Set cb=NULL to disable. The callback is invoked during transcription. */
void qwen_set_token_callback(qwen_ctx_t *ctx, qwen_token_cb cb, void *userdata);

/* Set a callback receiving committed text plus the provisional tail in
 * --stream mode. Set to NULL to disable. */
void qwen_set_stream_update_callback(qwen_ctx_t *ctx, qwen_stream_update_cb cb, void *userdata);

/* Set a callback receiving subtitle cues, in order, as qwen_transcribe_audio()
 * decodes each segment. NULL: none. -1 if the model does not time its text: Qwen3-ASR,
 * or a Cohere model without its CTC head. */
int qa_set_cue_callback(qwen_ctx_t *ctx, qa_cue_cb cb, void *userdata);

/* Set optional system prompt text (UTF-8). Pass NULL or "" to clear.
 * Returns 0 on success, -1 on allocation/encoding errors. */
int qwen_set_prompt(qwen_ctx_t *ctx, const char *prompt);

/* Set optional forced language: a code ("zh") or English name ("Chinese") of
 * quickasr_lang.h; NULL or "" clears it. Returns 0 on success, -1 if the
 * loaded model does not have the language. */
int qwen_set_force_language(qwen_ctx_t *ctx, const char *language);

/* The languages the loaded model takes, in out: their codes "zh,en,..." for
 * programs, or with_names "Chinese (zh), English (en), ..." for messages
 * (640 bytes hold either). */
void qa_supported_languages(const qwen_ctx_t *ctx, int with_names, char *out, size_t cap);

/* Transcribe a WAV file, returns allocated string (caller must free) */
char *qwen_transcribe(qwen_ctx_t *ctx, const char *wav_path);

/* Transcribe from raw audio samples (mono float32, 16kHz) */
char *qwen_transcribe_audio(qwen_ctx_t *ctx, const float *samples, int n_samples);

/* Streaming transcription: process audio in chunks with prefix rollback.
 * Re-encodes growing audio and uses previous text as decoder context.
 * Tokens are emitted via the token callback as they become "fixed". */
char *qwen_transcribe_stream(qwen_ctx_t *ctx, const float *samples, int n_samples);

/* Live streaming transcription from an incrementally-filled audio source.
 * The streaming loop waits for new data instead of terminating at EOF.
 * Tokens are emitted via the token callback as they become "fixed". */
char *qwen_transcribe_stream_live(qwen_ctx_t *ctx, qwen_live_audio_t *live);

/* ========================================================================
 * Internal Functions
 * ======================================================================== */

/* Audio encoder forward pass */
float *qwen_encoder_forward(qwen_ctx_t *ctx, const float *mel, int mel_frames,
                             int *out_seq_len);

/* Decoder prefill (multiple tokens) */
void qwen_decoder_prefill(qwen_ctx_t *ctx, const float *input_embeds, int seq_len);

/* Decoder forward (single token, uses KV cache, returns greedy token) */
int qwen_decoder_forward(qwen_ctx_t *ctx, const float *input_embed);
int qwen_decoder_next_excluding(qwen_ctx_t *ctx, int excl);
/* Next-token distribution at one row of the last prefill (on a GPU decoder, the
 * row set in ctx->probe_row): probabilities of ids[0..n), and the most likely
 * token. -1 when not available. */
int qwen_decoder_prefill_row_probs(qwen_ctx_t *ctx, int row, const int *ids, int n,
                                   float *probs, int *top);

/* n <= QWEN_MULTI_MAX_X consecutive qwen_decoder_forward steps in one pass over
 * the weights; pred[i] is the token the step for embeds[i] returns. */
int qwen_decoder_forward_batch(qwen_ctx_t *ctx, const float *embeds, int n, int *pred);
/* Make qwen_decoder_next_excluding refer to row i of the last batch. */
void qwen_decoder_select_batch_row(qwen_ctx_t *ctx, int i);

/* Global verbose flag */
extern int qwen_verbose;

/* Without --device, and in the C API without a device */
#if defined(USE_GGML) && defined(__APPLE__) && defined(__aarch64__)
#define QA_DEFAULT_DEVICE "gpu"    /* Apple silicon: faster than the CPU with every model */
#else
#define QA_DEFAULT_DEVICE "cpu"
#endif

/* --device, set before qa_load(); QA_DEFAULT_DEVICE at first. "cpu": this program's CPU path.
 * "gpu": the encoder and decoder on the default GPU through ggml (a `make gpu`
 * build), or the CPU when there is none. Otherwise a GPU name from
 * --list-devices (e.g. "Vulkan1"); qa_load() fails if none has it. */
extern const char *qwen_device;
/* 1: the last qa_load() failed because no device has that name. */
extern int qa_no_device;

/* --list-devices: print the devices --device accepts to out, as text or,
 * with json, one JSON array. */
int qwen_list_devices(FILE *out, int json);
/* Initialize the --device GPU (macOS only; elsewhere nothing), without a model, so
 * the system caches its compiled shaders for the next run; 0 on success (or
 * nothing to do), -1 on failure */
int qwen_warmup_device(void);
/* The same for the shaders one model uses, on any GPU, loading a small part of it.
 * 0 on success. */
int qa_warmup_model(const char *model_dir);

/* Monitor mode: show inline Unicode symbols on stderr for streaming diagnostics.
 * Symbols: ▶ encoder  · prefill  ▪ decode  ▸ slow decode  ⟳ window eviction */
extern int qwen_monitor;

#endif /* QWEN_ASR_H */
