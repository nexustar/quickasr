/*
 * quickasr_kernels.h - Math kernels for Qwen3-ASR inference
 *
 * Low-level math operations. All operate on float32 tensors in row-major order.
 * Adapted from voxtral-realtime project.
 */

#ifndef QUICKASR_KERNELS_H
#define QUICKASR_KERNELS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "quickasr_log.h"

/* ========================================================================
 * Basic Operations
 * ======================================================================== */

void qwen_add_inplace(float *a, const float *b, int n);
void qwen_mul_inplace(float *a, const float *b, int n);
void qwen_scale(float *x, float s, int n);
void qwen_copy(float *dst, const float *src, int n);

/* ========================================================================
 * Matrix Operations
 * ======================================================================== */

/* C = A @ B^T: A[M,K], B[N,K], C[M,N] */
void qwen_matmul_t(float *C, const float *A, const float *B, int M, int K, int N);

/* y = x @ W^T + b: x[seq,in], W[out,in], b[out], y[seq,out] */
void qwen_linear(float *y, const float *x, const float *W, const float *b,
                 int seq_len, int in_dim, int out_dim);

void qwen_linear_nobias(float *y, const float *x, const float *W,
                         int seq_len, int in_dim, int out_dim);

/* bf16 weight variants */
void qwen_linear_bf16(float *y, const float *x, const uint16_t *W_bf16,
                      const float *b, int seq_len, int in_dim, int out_dim);

void qwen_linear_nobias_bf16(float *y, const float *x, const uint16_t *W_bf16,
                              int seq_len, int in_dim, int out_dim);

/* seq=1 decoder fast path: compute Q/K/V matvecs with one threaded dispatch */
void qwen_linear_nobias_bf16_qkv(float *q, float *k, float *v, const float *x,
                                 const uint16_t *Wq_bf16,
                                 const uint16_t *Wk_bf16,
                                 const uint16_t *Wv_bf16,
                                 int in_dim, int q_dim, int kv_dim);

void qwen_matmul_t_bf16(float *C, const float *A, const uint16_t *B_bf16,
                         int M, int K, int N);

/* y[r*ldy + o] = W[o] . x[r*ldx] for r < nx <= QWEN_MULTI_MAX_X, one pass over W */
#define QWEN_MULTI_MAX_X 16
void qwen_matvec_bf16_multi(float *y, int ldy, const float *x, int ldx,
                            const uint16_t *W_bf16, int in_dim, int out_dim, int nx);
void qwen_matvec_bf16_qkv_multi(float *q, float *k, float *v, const float *x, int ldx,
                                const uint16_t *Wq_bf16, const uint16_t *Wk_bf16,
                                const uint16_t *Wv_bf16,
                                int in_dim, int q_dim, int kv_dim, int nx);
void qwen_argmax_matvec_bf16_multi(const float *x, int ldx, const uint16_t *W_bf16,
                                   int in_dim, int out_dim, int nx, int *best);

/* Int8 weights, row-major, one scale per 32; pointers into the mapped file.
 * Either q8-1 (int8 safetensors of earlier releases): qs and d apart, f32 scales; or Q8_0 (GGUF):
 * blk, per 32 values a f16 scale and the 32 values. With blk2 set, the rows of
 * blk and blk2 interleave (fused gate and up): row 2r is blk's r, 2r+1 blk2's. */
#define QWEN_Q8_BLOCK 32

typedef struct {
    const int8_t *qs;    /* [rows * cols] */
    const float *d;      /* [rows * cols / QWEN_Q8_BLOCK] */
    const uint8_t *blk;  /* Q8_0 instead of qs and d */
    const uint8_t *blk2;
    int rows;
    int cols;
} qwen_q8_t;

/* Q8_0 (ggml): per 32 values a f16 scale, then the 32 int8 values: 34 bytes */
#define QWEN_Q80_BLOCK_BYTES 34

static inline float qwen_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) {
        if (m == 0) f = s;
        else {                      /* subnormal: normalize */
            e = 1;
            while (!(m & 0x400)) { m <<= 1; e--; }
            m &= 0x3ff;
            f = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) f = s | 0x7f800000 | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float r;
    memcpy(&r, &f, 4);
    return r;
}

/* Row o of a Q8_0 matrix: at w0 + o * rb, or with w1 set (two matrices whose
 * rows interleave, like gate and up) row o / 2 of w1 for odd o, of w0 for even */
static inline const uint8_t *qwen_q80_row(const uint8_t *w0, const uint8_t *w1, size_t rb, int o) {
    return w1 ? (o & 1 ? w1 : w0) + (size_t)(o >> 1) * rb : w0 + (size_t)o * rb;
}

/* does W hold weights */
static inline int qwen_q8_set(const qwen_q8_t *W) { return W->qs || W->blk; }

/* A weight matrix [out, in] as the model holds it: int8 (q, when set), else
 * f32 (f, a copy made for a CPU encoder), else bf16 (h, usually mapped). The
 * qwen_w_* functions take whichever it is. */
typedef struct {
    const float *f;
    const uint16_t *h;
    qwen_q8_t q;
    int out, in;
} qwen_w_t;

static inline int qwen_w_set(const qwen_w_t *w) { return qwen_q8_set(&w->q) || w->f || w->h; }

/* y [seq, out] = x [seq, in] W^T (+ b) */
void qwen_w_linear(float *y, const float *x, const qwen_w_t *w, const float *b, int seq);
/* one token through q, k and v */
void qwen_w_qkv(float *q, float *k, float *v, const float *x,
                const qwen_w_t *wq, const qwen_w_t *wk, const qwen_w_t *wv);
/* nx tokens (rows ldx / ldy apart), one pass over the weights */
void qwen_w_matvec_multi(float *y, int ldy, const float *x, int ldx, const qwen_w_t *w, int nx);
void qwen_w_qkv_multi(float *q, float *k, float *v, const float *x, int ldx,
                      const qwen_w_t *wq, const qwen_w_t *wk, const qwen_w_t *wv, int nx);

/* seq=1: x is quantized to int8 blocks and dotted with int8 weights;
 * seq>1: weights are dequantized to f32 and multiplied with BLAS. */
void qwen_linear_nobias_q8(float *y, const float *x, const qwen_q8_t *W,
                           int seq_len, int in_dim, int out_dim);
void qwen_linear_nobias_q8_qkv(float *q, float *k, float *v, const float *x,
                               const qwen_q8_t *Wq, const qwen_q8_t *Wk,
                               const qwen_q8_t *Wv,
                               int in_dim, int q_dim, int kv_dim);
void qwen_matvec_q8_multi(float *y, int ldy, const float *x, int ldx, const qwen_q8_t *W,
                          int in_dim, int out_dim, int nx);
void qwen_matvec_q8_qkv_multi(float *q, float *k, float *v, const float *x, int ldx,
                              const qwen_q8_t *Wq, const qwen_q8_t *Wk, const qwen_q8_t *Wv,
                              int in_dim, int q_dim, int kv_dim, int nx);

/* ========================================================================
 * 2D Convolution (for audio encoder conv stem)
 * ======================================================================== */

/*
 * 2D Convolution: out = conv2d(in, weight, bias)
 * in: [C_in, H, W]
 * weight: [C_out, C_in, kH, kW]
 * bias: [C_out] (can be NULL)
 * out: [C_out, H_out, W_out]
 * H_out = (H + 2*padding - kH) / stride + 1
 * W_out = (W + 2*padding - kW) / stride + 1
 */
void qwen_conv2d(float *out, const float *in, const float *weight, const float *bias,
                 int c_in, int c_out, int h_in, int w_in,
                 int kh, int kw, int stride, int padding);

/* ========================================================================
 * Normalization
 * ======================================================================== */

/* LayerNorm with bias: out = (x - mean) / sqrt(var + eps) * weight + bias */
void qwen_layer_norm(float *out, const float *x, const float *weight, const float *bias,
                     int seq_len, int hidden, float eps);

/* RMS Normalization: out = x / rms(x) * weight */
void qwen_rms_norm(float *out, const float *x, const float *weight,
                   int seq_len, int hidden, float eps);

/* Per-head RMS Normalization for Q/K norms in decoder
 * x: [seq, n_heads, head_dim], weight: [head_dim]
 * Normalizes each head independently */
void qwen_rms_norm_per_head(float *x, const float *weight,
                             int seq_len, int n_heads, int head_dim, float eps);

/* ========================================================================
 * Activation Functions
 * ======================================================================== */

/* y = SiLU(a) * b (b may be NULL), vectorized exp where available; y may alias a. */
void qwen_silu_mul_range(float *y, const float *a, const float *b, int n);
/* Run fn(tid, n_threads, arg) on the kernel thread pool (tid 0 on the caller). */
void qwen_parallel_for(void (*fn)(int tid, int n_threads, void *arg), void *arg);
void qwen_gelu(float *x, int n);
void qwen_softmax(float *x, int rows, int cols);
/* out[seq,inter] = SiLU(gate_up[seq,2*inter][:,even]) * gate_up[:,odd] */
void qwen_swiglu_multiply(float *out, const float *gate_up, int seq_len, int intermediate);

/* ========================================================================
 * Attention Operations
 * ======================================================================== */

/*
 * Bidirectional windowed attention (encoder).
 * Q, K, V: [seq, n_heads * head_dim]
 * out: [seq, n_heads * head_dim]
 * window_starts: array of window start positions
 * window_starts[n_windows] = seq (sentinel)
 * All heads have same dimensions (no GQA in encoder).
 */
void qwen_bidirectional_attention(float *out, const float *Q, const float *K,
                                   const float *V, int seq, int n_heads,
                                   int head_dim, float scale,
                                   const int *window_starts, int n_windows);

/*
 * Causal attention with GQA (decoder).
 * Q: [seq_q, n_heads * head_dim]
 * K: [seq_k, n_kv_heads * head_dim]
 * V: [seq_k, n_kv_heads * head_dim]
 * q_offset: global position of first query (for causal mask)
 */
void qwen_causal_attention(float *out, const float *Q, const float *K, const float *V,
                            int seq_q, int seq_k, int n_heads, int n_kv_heads,
                            int head_dim, float scale, int q_offset);

/* ========================================================================
 * Position Embeddings
 * ======================================================================== */

/*
 * Sinusoidal position embeddings (encoder).
 * pe: output [n_pos, d_model]
 * First half = sin, second half = cos.
 */
void qwen_sinusoidal_pe(float *pe, int n_pos, int d_model);

/*
 * NeoX-style RoPE: compute cos/sin for positions.
 * cos_out, sin_out: [seq, head_dim]
 * cos[d] and cos[half+d] are the same (duplicated for full head_dim).
 */
void qwen_compute_rope_neox(float *cos_out, float *sin_out, const int *positions,
                              int seq, int head_dim, float theta);

/*
 * Apply NeoX-style RoPE to Q or K.
 * x: [seq, n_heads * head_dim] (in-place)
 * cos_vals, sin_vals: [seq, head_dim]
 */
void qwen_apply_rope_neox(float *x, const float *cos_vals, const float *sin_vals,
                            int seq, int n_heads, int head_dim);

/* The token embeddings [vocab, dim], which are the output layer too: bf16 (h) or
 * Q8_0 (q.blk). x is used as it is, and Q8_0 weights at the values they stand for. */
/* argmax(W @ x) without materializing the logits: the row with the highest dot product */
int qwen_w_argmax(const float *x, const qwen_w_t *w);
/* Same, ignoring row `excl`: the runner-up when `excl` was the winner. */
int qwen_w_argmax_excl(const float *x, const qwen_w_t *w, int excl);
/* Same for nx vectors (rows ldx apart) in one pass over the weights */
void qwen_w_argmax_multi(const float *x, int ldx, const qwen_w_t *w, int nx, int *best);
/* y [out] = W @ x */
void qwen_w_logits(float *y, const float *x, const qwen_w_t *w);
/* One row as f32 */
void qwen_w_row(float *dst, const qwen_w_t *w, int row);

/* ========================================================================
 * Threading
 * ======================================================================== */

/* Set number of threads for parallel operations (default: 1).
 * Creates a persistent thread pool, which all inferences share. Not while one runs. */
void qwen_set_threads(int n);

/* Threads of the pool (as set by qwen_set_threads) */
int qwen_get_threads(void);

/* The buffers the kernels keep between calls. Each inference running at the same time
 * needs its own: qa_scratch_use() sets those of the calling thread (NULL: the thread's
 * own, never freed), qwen_transcribe_*() do it for their ctx. */
typedef struct qa_scratch qa_scratch_t;
qa_scratch_t *qa_scratch_new(void);
void qa_scratch_free(qa_scratch_t *s);
void qa_scratch_use(qa_scratch_t *s);

/* Default thread count: CPU cores (performance cores on Apple Silicon) */
int qwen_get_num_cpus(void);

/* Global verbose flag */
extern int qwen_verbose;

#endif /* QUICKASR_KERNELS_H */
