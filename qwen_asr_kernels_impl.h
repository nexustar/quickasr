/*
 * qwen_asr_kernels_impl.h - internal architecture dispatch for hot kernels
 */

#ifndef QWEN_ASR_KERNELS_IMPL_H
#define QWEN_ASR_KERNELS_IMPL_H

#include <stdint.h>
#include "qwen_asr_kernels.h"

/* y[i] for rows r0 + i < r1 of a Q8_0 matrix, x quantized like q8 above */
void qwen_q80_matvec_generic(float *y, const int8_t *xq, const float *xd,
                             const uint8_t *w0, const uint8_t *w1, int in_dim, int r0, int r1);
/* y[i] for rows r0 + i < r1 of a Q8_0 matrix, x as it is (no rounding of x) */
void qwen_q80_matvec_f32_generic(float *y, const float *x, const uint8_t *w, int in_dim,
                                 int r0, int r1);

void qwen_bf16_matvec_fused_generic(float *y, const float *x, const uint16_t *W_bf16,
                                    const float *bias, int in_dim, int out_dim);
void qwen_argmax_bf16_range_generic(const float *x, const uint16_t *W_bf16,
                                    int in_dim, int start, int end,
                                    int *best_out, float *best_val_out);
/* y[o] = sum_b dot(wq[o, b], xq[b]) * wd[o, b] * xd[b] over in_dim/32 blocks */
void qwen_q8_matvec_generic(float *y, const int8_t *xq, const float *xd,
                            const int8_t *wq, const float *wd, int in_dim, int out_dim);
float qwen_dot_f32_generic(const float *a, const float *b, int n);
void qwen_vec_scale_inplace_generic(float *dst, float scale, int n);
void qwen_vec_axpy_inplace_generic(float *dst, const float *src, float alpha, int n);
void qwen_vec_scale_add_generic(float *dst, const float *src, float correction, int n);

#ifdef __ARM_NEON
void qwen_bf16_matvec_fused_neon(float *y, const float *x, const uint16_t *W_bf16,
                                 const float *bias, int in_dim, int out_dim);
void qwen_argmax_bf16_range_neon(const float *x, const uint16_t *W_bf16,
                                 int in_dim, int start, int end,
                                 int *best_out, float *best_val_out);
float qwen_dot_f32_neon(const float *a, const float *b, int n);
void qwen_vec_scale_inplace_neon(float *dst, float scale, int n);
void qwen_vec_axpy_inplace_neon(float *dst, const float *src, float alpha, int n);
void qwen_vec_scale_add_neon(float *dst, const float *src, float correction, int n);
void qwen_q8_matvec_neon(float *y, const int8_t *xq, const float *xd,
                         const int8_t *wq, const float *wd, int in_dim, int out_dim);

void qwen_q80_matvec_neon(float *y, const int8_t *xq, const float *xd,
                          const uint8_t *w0, const uint8_t *w1, int in_dim, int r0, int r1);
/* y[i] for rows r0 + i < r1 of a Q8_0 matrix, x as it is (no rounding of x) */
void qwen_q80_matvec_f32_neon(float *y, const float *x, const uint8_t *w, int in_dim,
                              int r0, int r1);
#define qwen_q8_matvec_impl qwen_q8_matvec_neon
#define qwen_q80_matvec_impl qwen_q80_matvec_neon
#define qwen_q80_matvec_f32_impl qwen_q80_matvec_f32_neon
#define qwen_bf16_matvec_fused_impl qwen_bf16_matvec_fused_neon
#define qwen_argmax_bf16_range_impl qwen_argmax_bf16_range_neon
#define qwen_dot_f32_impl qwen_dot_f32_neon
#define qwen_vec_scale_inplace_impl qwen_vec_scale_inplace_neon
#define qwen_vec_axpy_inplace_impl qwen_vec_axpy_inplace_neon
#define qwen_vec_scale_add_impl qwen_vec_scale_add_neon

#elif defined(__AVX2__) && defined(__FMA__)
void qwen_bf16_matvec_fused_avx(float *y, const float *x, const uint16_t *W_bf16,
                                 const float *bias, int in_dim, int out_dim);
void qwen_argmax_bf16_range_avx(const float *x, const uint16_t *W_bf16,
                                 int in_dim, int start, int end,
                                 int *best_out, float *best_val_out);
float qwen_dot_f32_avx(const float *a, const float *b, int n);
void qwen_vec_scale_inplace_avx(float *dst, float scale, int n);
void qwen_vec_axpy_inplace_avx(float *dst, const float *src, float alpha, int n);
void qwen_vec_scale_add_avx(float *dst, const float *src, float correction, int n);

void qwen_q8_matvec_avx(float *y, const int8_t *xq, const float *xd,
                        const int8_t *wq, const float *wd, int in_dim, int out_dim);

void qwen_q80_matvec_avx(float *y, const int8_t *xq, const float *xd,
                         const uint8_t *w0, const uint8_t *w1, int in_dim, int r0, int r1);
/* y[i] for rows r0 + i < r1 of a Q8_0 matrix, x as it is (no rounding of x) */
void qwen_q80_matvec_f32_avx(float *y, const float *x, const uint8_t *w, int in_dim,
                             int r0, int r1);
#define qwen_q8_matvec_impl qwen_q8_matvec_avx
#define qwen_q80_matvec_impl qwen_q80_matvec_avx
#define qwen_q80_matvec_f32_impl qwen_q80_matvec_f32_avx
#define qwen_bf16_matvec_fused_impl qwen_bf16_matvec_fused_avx
#define qwen_argmax_bf16_range_impl qwen_argmax_bf16_range_avx
#define qwen_dot_f32_impl qwen_dot_f32_avx
#define qwen_vec_scale_inplace_impl qwen_vec_scale_inplace_avx
#define qwen_vec_axpy_inplace_impl qwen_vec_axpy_inplace_avx
#define qwen_vec_scale_add_impl qwen_vec_scale_add_avx

#else
#define qwen_q8_matvec_impl qwen_q8_matvec_generic
#define qwen_q80_matvec_impl qwen_q80_matvec_generic
#define qwen_q80_matvec_f32_impl qwen_q80_matvec_f32_generic
#define qwen_bf16_matvec_fused_impl qwen_bf16_matvec_fused_generic
#define qwen_argmax_bf16_range_impl qwen_argmax_bf16_range_generic
#define qwen_dot_f32_impl qwen_dot_f32_generic
#define qwen_vec_scale_inplace_impl qwen_vec_scale_inplace_generic
#define qwen_vec_axpy_inplace_impl qwen_vec_axpy_inplace_generic
#define qwen_vec_scale_add_impl qwen_vec_scale_add_generic
#endif

#endif /* QWEN_ASR_KERNELS_IMPL_H */
