/*
 * quickasr_resample.h - sample rate conversion, whole or piece by piece
 */
#ifndef QUICKASR_RESAMPLE_H
#define QUICKASR_RESAMPLE_H

#include <stddef.h>

#define QA_RESAMPLE_MIN_RATE 4000
#define QA_RESAMPLE_MAX_RATE 384000

typedef struct qa_resampler qa_resampler_t;

/* Mono float from in_rate to out_rate Hz, both in the range above. NULL when
 * they are not, or out of memory. */
qa_resampler_t *qa_resampler_new(int in_rate, int out_rate);

/* Convert the next n samples. Returns what can be computed so far, *out_n
 * samples (maybe 0) valid until the next call, or NULL when out of memory. The
 * output lags the input by about 3 ms at 16 kHz; `end` (no more input) gives the
 * rest. However the input is cut, the output is the same: floor(total * out_rate /
 * in_rate) samples, aligned with the input. */
const float *qa_resampler_run(qa_resampler_t *r, const float *in, size_t n, int end, size_t *out_n);

void qa_resampler_free(qa_resampler_t *r);

#endif /* QUICKASR_RESAMPLE_H */
