/*
 * silu_test.c - SiLU far below zero: exp(-a) must not overflow, since -ffast-math turns
 * a / (1 + inf) into NaN on x86. Built without -ffast-math, so that isfinite() works.
 */
#include "quickasr_kernels.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int qwen_verbose;   /* qwen_asr.c's */

#define N 67    /* vector blocks and a scalar tail */

static int check(const char *what, const float *got, const float *a, const float *b) {
    for (int i = 0; i < N; i++) {
        double want = a[i] / (1.0 + exp(-(double)a[i])) * (b ? b[i] : 1.0);
        if (!isfinite(got[i]) || fabs(got[i] - want) > 1e-5 * (1.0 + fabs(want))) {
            printf("FAIL %s: SiLU(%g) = %g, not %g\n", what, a[i], got[i], want);
            return 1;
        }
    }
    printf("ok   %s\n", what);
    return 0;
}

int main(void) {
    static const float v[] = {-1, -50, -87.5f, -88.5f, -89, -200, -1000, -1e30f, 0, 3, 100};
    float a[N], b[N], gu[2 * N], y[2 * N];
    for (int i = 0; i < N; i++) {
        gu[2 * i] = a[i] = v[i % 11];
        gu[2 * i + 1] = b[i] = 0.5f + (float)(i % 3);
    }
    int bad = 0;
    qwen_silu_mul_range(y, a, NULL, N);
    bad |= check("silu", y, a, NULL);
    qwen_silu_mul_range(y, a, b, N);
    bad |= check("silu * b", y, a, b);
    memcpy(y, a, sizeof a);     /* the Cohere subsampling works in place */
    qwen_silu_mul_range(y, y, NULL, N);
    bad |= check("silu in place", y, a, NULL);
    qwen_swiglu_multiply(y, gu, 1, N);
    bad |= check("swiglu", y, a, b);
    qwen_swiglu_multiply(gu, gu, 1, N);
    bad |= check("swiglu in place", gu, a, b);
    return bad;
}
