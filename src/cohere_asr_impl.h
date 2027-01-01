/*
 * cohere_asr_impl.h - internals of the Cohere Transcribe port shared by
 * cohere_asr.c (CPU) and cohere_ggml.c (GPU through ggml)
 */
#ifndef COHERE_ASR_IMPL_H
#define COHERE_ASR_IMPL_H

#include <stdint.h>
#include "qwen_asr.h"
#include "quickasr_kernels.h"

#define CO_MAX_ENC_LAYERS 64
#define CO_MAX_DEC_LAYERS 16
#define CO_MEL 128
#define CO_NFFT 512
#define CO_HOP 160
#define CO_WIN 400
#define CO_NFREQ (CO_NFFT / 2 + 1)
#define CO_PROMPT_LEN 6
#define CO_MAX_LEN 512            /* generation_config max_length, prompt included */
#define CO_CLIP_SEC 35.0f         /* max_audio_clip_s */
#define CO_DITHER_N (36 * 16000)  /* a clip, and a bit */
#define CO_SPLIT_SEARCH_SEC 5.0f  /* overlap_chunk_second */


typedef struct {
    float *n_ff1, *n_att, *n_conv, *n_ff2;
    qwen_w_t ff1_gate, ff1_up, ff1_down, ff2_gate, ff2_up, ff2_down;
    qwen_w_t ff1_gu, ff2_gu;   /* f32 mode: gate and up as one [2I, D] matrix (f set), else unset */
    float *ff1_gu_b, *ff2_gu_b;
    float *ff1_gate_b, *ff1_up_b, *ff1_down_b, *ff2_gate_b, *ff2_up_b, *ff2_down_b;
    qwen_w_t wq, wk, wv, wo;
    float *wo_b, *q_norm, *k_norm;
    qwen_w_t pw1, pw2;
    float *pw1_b, *pw2_b;
    float *dw_w, *dw_b;  /* [D, K], BatchNorm folded in */
    float *dw_wt;        /* the same as [K][D] */
} co_enc_layer_t;

typedef struct {
    float *self_norm, *cross_norm, *ffn_norm;
    qwen_w_t sq, sk, sv, so;
    float *sq_norm, *sk_norm;
    qwen_w_t cq, ck, cv, co;
    float *cq_norm, *ck_norm;
    qwen_w_t gate, up, down;
} co_dec_layer_t;

/* BPE merge of the alignment vocabulary: labels a, b -> id; the lowest rank goes first */
#define CO_MERGE_SLOTS 65536
typedef struct { int a, b, id, rank; } co_merge_t;   /* id 0: empty slot */

typedef struct {
    /* config */
    int D, n_layers, n_heads, hd, inter, ksize, sub_ch, ctc_layer;
    float eps, enc_theta;
    int Hd, n_dec, dh, dkv, dhd, dinter, vocab;
    float dec_theta;
    int enc_f32;         /* the encoder's matrices have f32 copies (CPU only) */

    /* encoder */
    float *c0_w, *c0_b, *c2_w, *c2_b, *c5_w, *c5_b;  /* conv0 [C,1,3,3]; depthwise [C,9] */
    float *c0_wt, *c2_wt, *c5_wt;                     /* the same as [9][C] */
    qwen_w_t c3, c6, pre_out;
    float *c3_b, *c6_b, *pre_out_b;
    co_enc_layer_t L[CO_MAX_ENC_LAYERS];
    float *final_norm;

    /* decoder */
    uint16_t *emb;
    qwen_w_t bridge;
    co_dec_layer_t DL[CO_MAX_DEC_LAYERS];
    float *dec_norm;

    /* CTC (word timestamp) head on the output of block ctc_layer, and its vocabulary */
    qwen_w_t ctc_w;
    float *ctc_b;
    int ctc_V, ablank, has_ctc;
    int abyte[256];      /* labels of the byte pieces "<0xNN>", -1: none */
    unsigned *achar_cp; int *achar_id; int n_achar;   /* single-character labels, by code point */
    co_merge_t *amerge;  /* [CO_MERGE_SLOTS] BPE merges, a hash table on the pair */

    /* tokenizer */
    char **pieces;       /* [vocab] decoded piece text ("▁" -> " "), NULL for specials and bytes */
    short *byte_of;      /* byte value of <0xHH> pieces, -1 otherwise */
    char **special;      /* [n_special] names of the special tokens (e.g. "<|ja|>") */
    int tok_eos, tok_space, tok_ctx, tok_sot, tok_pnc, tok_verbatim, tok_clean, tok_unklang;
    int n_special;       /* ids below this are special */

    /* settings from the environment */
    int clean_mode;
    int no_repeat_ngram;

    /* mel */
    float *mel_fb;       /* [128, 257] */
    float hann[CO_NFFT];
    float tw_re[CO_NFFT / 2], tw_im[CO_NFFT / 2];

    /* ---- From here on a co_model_t's own: cohere_share() copies what is above ---- */
    int shares;          /* made by cohere_share(): the above is another's */
    void *gpu;           /* cohere_ggml.c state when running on a GPU, else NULL */
    int gpu_failed;      /* a GPU computation failed: every later one fails at once */
    qwen_ctx_t *call;    /* the ctx of the call in progress, for qa_cancelled() */
    int lang_tok;        /* <|xx|> or <|unklang|> */
    char lang_code[8];   /* "" for auto */
    int loop_met;        /* it stopped one in the last text */
    int loop_guard;      /* a decoder loop is stopped as it starts */
    float *dither;       /* [CO_DITHER_N] noise added to the audio, made on first use */

    /* decoder state */
    float *kv_k, *kv_v;  /* [n_dec, CO_MAX_LEN, dkv] */
    /* Buffers that grow with the window and are needed at every step (encoder front end
     * x2, CTC logits): kept and only enlarged, since freed blocks of ever-changing sizes
     * pile up in the allocator's cache */
    float *scr[3];
    size_t scr_cap[3];
    float *ck, *cv;      /* [n_dec, S_cap, dh] */
    int s_cap;
    int S;
} co_model_t;

#ifdef USE_GGML
/* GPU (cohere_ggml.c). init: 0 ok, -1 no GPU, -2 no such device. encode: mel
 * [T, 128] -> S, cross-attention K/V kept for decode, optional CTC hidden [S, D]
 * (malloc'd). decode: n tokens at pos0.. -> each row's greedy token. */
int co_gpu_init(co_model_t *m, void *safetensors);   /* multi_safetensors_t* */
int co_gpu_share(co_model_t *m, const co_model_t *of);   /* m->gpu on the weights of of->gpu; 0 ok */
void co_gpu_free(co_model_t *m);
int co_gpu_encode(co_model_t *m, const float *mel, int T, float **hid);
int co_gpu_decode(co_model_t *m, const int *toks, int n, int pos0, int *best);
int co_gpu_warmup(co_model_t *m, int max_batch);     /* run every graph shape (cohere_warmup) */
void co_gpu_logits_row(co_model_t *m, int r, float *out);  /* row r of the last co_gpu_decode */
#endif

#endif
