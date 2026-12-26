/*
 * resample_test.c - checks of src/quickasr_resample.c: response, speed, and the
 * same output however the input is cut. Exit status 1 if a check failed.
 */
#include "quickasr_resample.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int n_fail;

static void check(int ok, const char *what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) n_fail++;
}

/* All of x in pieces of 1..max samples (0: at once). Caller frees. */
static float *convert(int rate, const float *x, size_t n, size_t max, size_t *out_n) {
    qa_resampler_t *r = qa_resampler_new(rate, 16000);
    float *out = malloc((n * 4 + 16) * sizeof(float));
    size_t have = 0, i = 0, k;
    while (i < n) {
        size_t piece = max ? 1 + (size_t)rand() % max : n;
        if (piece > n - i) piece = n - i;
        const float *y = qa_resampler_run(r, x + i, piece, 0, &k);
        memcpy(out + have, y, k * sizeof(float));
        have += k;
        i += piece;
    }
    const float *y = qa_resampler_run(r, NULL, 0, 1, &k);
    memcpy(out + have, y, k * sizeof(float));
    qa_resampler_free(r);
    *out_n = have + k;
    return out;
}

/* Gain in dB of a sine, and how far the output is from the ideal one. */
static double gain(int rate, double hz, double *err) {
    size_t n = rate, m;
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) x[i] = (float)(0.5 * sin(2 * M_PI * hz * i / rate));
    float *y = convert(rate, x, n, 0, &m);
    double e = 0, d = 0;
    for (size_t i = 1000; i + 1000 < m; i++) {
        double want = 0.5 * sin(2 * M_PI * hz * i / 16000);
        e += (double)y[i] * y[i];
        if (fabs(y[i] - want) > d) d = fabs(y[i] - want);
    }
    if (err) *err = d;
    free(x);
    free(y);
    return 10 * log10(e / (m - 2000) / 0.125 + 1e-20);
}

int main(void) {
    static const int rates[] = {8000, 11025, 16000, 22050, 24000, 32000, 44100, 44099, 48000, 96000, 192000};
    char what[160];
    for (size_t i = 0; i < sizeof rates / sizeof *rates; i++) {
        int rate = rates[i];
        size_t n = 2 * rate + 123, a, b, c;
        float *x = malloc(n * sizeof(float));
        for (size_t k = 0; k < n; k++) x[k] = (float)((double)rand() / RAND_MAX - 0.5);
        float *whole = convert(rate, x, n, 0, &a), *small = convert(rate, x, n, 7, &b), *big = convert(rate, x, n, 5000, &c);
        snprintf(what, sizeof what, "%d Hz: the same output in pieces", rate);
        int same = a == b && a == c;
        for (size_t k = 0; same && k < a; k++) same = fabsf(whole[k] - small[k]) < 1e-5f && fabsf(whole[k] - big[k]) < 1e-5f;
        check(same && a == (size_t)((long long)n * 16000 / rate), what);
        free(x); free(whole); free(small); free(big);

        double err, low = gain(rate, 1000, &err), nyq = (rate < 16000 ? rate : 16000) / 2.0;
        double edge = gain(rate, nyq * 0.92, NULL);
        snprintf(what, sizeof what, "%d Hz: 1 kHz %+.3f dB (error %.1e), %.0f Hz %+.2f dB", rate, low, err, nyq * 0.92, edge);
        check(fabs(low) < 0.01 && err < 1e-3 && fabs(edge) < 0.5, what);
        if (rate > 16000) {
            double g = gain(rate, 7900, NULL);
            snprintf(what, sizeof what, "%d Hz: 7.9 kHz %+.1f dB (the top mel bands are not emptied)", rate, g);
            check(g > -6, what);
        }
        if (rate > 20000) {
            double worst = -200;
            for (double hz = 8450; hz < rate / 2.0 && hz < 40000; hz += 1187) {
                double g = gain(rate, hz, NULL);
                if (g > worst) worst = g;
            }
            snprintf(what, sizeof what, "%d Hz: at most %.1f dB of what is above 8.45 kHz", rate, worst);
            check(worst < -60, what);
        }
    }
    check(!qa_resampler_new(3999, 16000) && !qa_resampler_new(400000, 16000), "rates out of range are refused");

    size_t n = 48000 * 600, m;
    float *x = calloc(n, sizeof(float));
    clock_t t = clock();
    float *y = convert(48000, x, n, 0, &m);
    double sec = (double)(clock() - t) / CLOCKS_PER_SEC;
    printf("     10 min of 48 kHz in %.2f s\n", sec);
    free(x); free(y);
    printf("%s: %d failed\n", n_fail ? "FAILED" : "PASSED", n_fail);
    return n_fail != 0;
}
