//go:build !quickasr_system

/*
 * quickasr_resample.c - sample rate conversion: a windowed-sinc filter in
 * polyphase form
 *
 * With out:in = L:M in lowest terms, output i lies at input position i * M / L,
 * so only L different fractions occur (48 kHz -> 16 kHz: 1, 44.1 kHz: 160). The
 * filter of each is computed once, a row of the table; an output sample is then
 * one dot product.
 */

#include "quickasr_resample.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Zero crossings of the sinc on each side (its cutoff is the lower Nyquist
 * frequency), and the Kaiser window's beta. To 16 kHz: flat to 7.6 kHz, -6 dB at
 * 8 kHz, and what is left above 8.4 kHz is 70 dB down. A cutoff below 8 kHz, for
 * no aliasing at all, empties the top mel bands, and the models then make more
 * errors (0.97: half as many again on the samples/ clips). */
#define ZEROS 48
#define BETA  6.8

struct qa_resampler {
    int64_t L, M;
    int half;             /* input samples used on each side of a position */
    float *table;         /* L rows of 2 * half */
    float *in;            /* input still needed, in[0] being sample in_base */
    int64_t in_base;
    size_t in_n, in_cap;
    int64_t total;        /* input samples so far */
    int64_t next;         /* next output sample */
    float *out;
    size_t out_cap;
};

static double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    for (int k = 1; k <= 30; k++) {
        term *= x * x / (4.0 * k * k);
        sum += term;
    }
    return sum;
}

qa_resampler_t *qa_resampler_new(int in_rate, int out_rate) {
    if (in_rate < QA_RESAMPLE_MIN_RATE || in_rate > QA_RESAMPLE_MAX_RATE ||
        out_rate < QA_RESAMPLE_MIN_RATE || out_rate > QA_RESAMPLE_MAX_RATE) return NULL;
    qa_resampler_t *r = (qa_resampler_t *)calloc(1, sizeof(*r));
    if (!r) return NULL;
    int a = in_rate, b = out_rate;
    while (b) { int t = a % b; a = b; b = t; }
    r->L = out_rate / a;
    r->M = in_rate / a;
    /* Downsampling: the filter is as much longer as the cutoff is lower */
    double scale = in_rate > out_rate ? (double)out_rate / in_rate : 1.0;
    r->half = (int)ceil(ZEROS / scale);
    int taps = 2 * r->half;
    r->table = (float *)malloc((size_t)r->L * taps * sizeof(float));
    double *row = (double *)malloc(taps * sizeof(double));
    if (!r->table || !row) {
        free(row);
        qa_resampler_free(r);
        return NULL;
    }
    for (int64_t p = 0; p < r->L; p++) {
        double frac = (double)p / r->L, sum = 0.0;
        for (int k = 0; k < taps; k++) {
            double d = k - r->half + 1 - frac;   /* from the position to the tap */
            double x = M_PI * d * scale, u = d / r->half;
            row[k] = (fabs(x) < 1e-9 ? 1.0 : sin(x) / x) *
                     (u * u < 1.0 ? bessel_i0(BETA * sqrt(1.0 - u * u)) : 0.0);
            sum += row[k];
        }
        for (int k = 0; k < taps; k++) r->table[p * taps + k] = (float)(row[k] / sum);
    }
    free(row);
    /* Silence before the start */
    r->in_cap = 4 * (size_t)taps;
    r->in = (float *)calloc(r->in_cap, sizeof(float));
    if (!r->in) {
        qa_resampler_free(r);
        return NULL;
    }
    r->in_n = r->half;
    r->in_base = -r->half;
    return r;
}

static int reserve(float **buf, size_t *cap, size_t n) {
    if (n <= *cap) return 0;
    if (n > SIZE_MAX / sizeof(float) / 2) return -1;
    size_t c = n + n / 2;
    float *p = (float *)realloc(*buf, c * sizeof(float));
    if (!p) return -1;
    *buf = p;
    *cap = c;
    return 0;
}

const float *qa_resampler_run(qa_resampler_t *r, const float *in, size_t n, int end, size_t *out_n) {
    *out_n = 0;
    size_t pad = end ? r->half : 0;   /* silence after the end */
    if (reserve(&r->in, &r->in_cap, r->in_n + n + pad) != 0) return NULL;
    if (n) memcpy(r->in + r->in_n, in, n * sizeof(float));
    memset(r->in + r->in_n + n, 0, pad * sizeof(float));
    r->in_n += n + pad;
    r->total += (int64_t)n;

    /* Output i needs input up to floor(i * M / L) + half */
    int64_t avail = r->in_base + (int64_t)r->in_n - r->half;   /* positions below this */
    int64_t stop = avail <= 0 ? 0 : (avail * r->L + r->M - 1) / r->M;
    if (end) stop = r->total * r->L / r->M;
    size_t count = stop > r->next ? (size_t)(stop - r->next) : 0;
    if (reserve(&r->out, &r->out_cap, count ? count : 1) != 0) return NULL;

    const int taps = 2 * r->half;
    for (size_t i = 0; i < count; i++, r->next++) {
        int64_t at = r->next * r->M, pos = at / r->L;
        const float *restrict h = r->table + (at % r->L) * taps;
        const float *restrict x = r->in + (pos - r->half + 1 - r->in_base);
        float acc = 0.0f;
        for (int k = 0; k < taps; k++) acc += h[k] * x[k];
        r->out[i] = acc;
    }

    /* Drop the input no later output reaches */
    int64_t keep = r->next * r->M / r->L - r->half + 1 - r->in_base;
    if (keep > (int64_t)r->in_n) keep = (int64_t)r->in_n;
    if (keep > 0) {
        memmove(r->in, r->in + keep, (r->in_n - (size_t)keep) * sizeof(float));
        r->in_n -= (size_t)keep;
        r->in_base += keep;
    }
    *out_n = count;
    return r->out;
}

void qa_resampler_free(qa_resampler_t *r) {
    if (!r) return;
    free(r->table);
    free(r->in);
    free(r->out);
    free(r);
}
