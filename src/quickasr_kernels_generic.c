//go:build !quickasr_system

/*
 * quickasr_kernels_generic.c - architecture-generic hot kernels
 */

#include "quickasr_kernels_impl.h"

#include <string.h>

void qwen_bf16_matvec_fused_generic(float *y, const float *x, const uint16_t *W_bf16,
                                    const float *bias, int in_dim, int out_dim) {
    for (int o = 0; o < out_dim; o++) {
        const uint16_t *w_row = W_bf16 + (size_t)o * in_dim;
        float sum = bias ? bias[o] : 0.0f;
        for (int k = 0; k < in_dim; k++) {
            uint32_t f32_bits = ((uint32_t)w_row[k]) << 16;
            float w_val;
            memcpy(&w_val, &f32_bits, sizeof(float));
            sum += w_val * x[k];
        }
        y[o] = sum;
    }
}

void qwen_argmax_bf16_range_generic(const float *x, const uint16_t *W_bf16,
                                    int in_dim, int start, int end,
                                    int *best_out, float *best_val_out) {
    int best = start;
    float best_val = -1e30f;

    for (int o = start; o < end; o++) {
        const uint16_t *w_row = W_bf16 + (size_t)o * in_dim;
        float sum = 0.0f;
        for (int k = 0; k < in_dim; k++) {
            uint32_t f32_bits = ((uint32_t)w_row[k]) << 16;
            float w_val;
            memcpy(&w_val, &f32_bits, sizeof(float));
            sum += w_val * x[k];
        }
        if (sum > best_val) {
            best_val = sum;
            best = o;
        }
    }

    *best_out = best;
    *best_val_out = best_val;
}

static float q8_row_dot_generic(const int8_t *xq, const float *xd,
                                const int8_t *w, const float *wd, int nb) {
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        int32_t isum = 0;
        for (int j = 0; j < 32; j++) isum += (int32_t)w[b * 32 + j] * xq[b * 32 + j];
        sum += (float)isum * (wd[b] * xd[b]);
    }
    return sum;
}

void qwen_q8_matvec_generic(float *y, const int8_t *xq, const float *xd,
                            const int8_t *wq, const float *wd, int in_dim, int out_dim) {
    int nb = in_dim / 32;
    for (int o = 0; o < out_dim; o++)
        y[o] = q8_row_dot_generic(xq, xd, wq + (size_t)o * in_dim, wd + (size_t)o * nb, nb);
}

void qwen_q80_matvec_generic(float *y, const int8_t *xq, const float *xd,
                             const uint8_t *w0, const uint8_t *w1, int in_dim, int r0, int r1) {
    int nb = in_dim / 32;
    size_t rb = (size_t)nb * QWEN_Q80_BLOCK_BYTES;
    for (int o = r0; o < r1; o++) {
        const uint8_t *w = qwen_q80_row(w0, w1, rb, o);
        float sum = 0.0f;
        for (int b = 0; b < nb; b++, w += QWEN_Q80_BLOCK_BYTES) {
            uint16_t h;
            memcpy(&h, w, 2);
            const int8_t *q = (const int8_t *)(w + 2);
            int32_t isum = 0;
            for (int j = 0; j < 32; j++) isum += (int32_t)q[j] * xq[b * 32 + j];
            sum += (float)isum * (qwen_f16_to_f32(h) * xd[b]);
        }
        y[o - r0] = sum;
    }
}

void qwen_q80_matvec_f32_generic(float *y, const float *x, const uint8_t *w, int in_dim,
                                 int r0, int r1) {
    int nb = in_dim / 32;
    w += (size_t)r0 * nb * QWEN_Q80_BLOCK_BYTES;
    for (int o = r0; o < r1; o++) {
        float sum = 0.0f;
        for (int b = 0; b < nb; b++, w += QWEN_Q80_BLOCK_BYTES) {
            uint16_t h;
            memcpy(&h, w, 2);
            const int8_t *q = (const int8_t *)(w + 2);
            float s = 0.0f;
            for (int j = 0; j < 32; j++) s += (float)q[j] * x[b * 32 + j];
            sum += s * qwen_f16_to_f32(h);
        }
        y[o - r0] = sum;
    }
}

float qwen_dot_f32_generic(const float *a, const float *b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

void qwen_vec_scale_inplace_generic(float *dst, float scale, int n) {
    for (int i = 0; i < n; i++) dst[i] *= scale;
}

void qwen_vec_axpy_inplace_generic(float *dst, const float *src, float alpha, int n) {
    for (int i = 0; i < n; i++) dst[i] += alpha * src[i];
}

void qwen_vec_scale_add_generic(float *dst, const float *src, float correction, int n) {
    for (int i = 0; i < n; i++) dst[i] = dst[i] * correction + src[i];
}
