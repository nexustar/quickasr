//go:build !quickasr_system

/*
 * quickasr_audio.c - WAV loading and mel spectrogram computation
 *
 * Mel spectrogram parameters (WhisperFeatureExtractor):
 *   Sample rate: 16000 Hz
 *   Mel bins: 128
 *   Hop length: 160 (10ms)
 *   Window size: 400 (25ms)
 *
 * Key difference from Voxtral: uses dynamic maximum for clamping
 * instead of a fixed global_log_mel_max = 1.5.
 */

#include "quickasr_audio.h"
#include "quickasr_kernels.h"
#include "quickasr_fs.h"
#include "quickasr_resample.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define SAMPLE_RATE  16000
#define N_MEL        128
#define HOP_LENGTH   160
#define WIN_LENGTH   400
#define N_FFT        400
#define N_FREQ       (N_FFT / 2 + 1)    /* 201 bins */

/* ========================================================================
 * WAV File Loading (adapted from voxtral)
 * ======================================================================== */

static uint16_t read_u16(const uint8_t *p) { return p[0] | (p[1] << 8); }
static uint32_t read_u32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24); }

int qa_wav_parse(const uint8_t *data, size_t size, qa_wav_t *w) {
    memset(w, 0, sizeof(*w));
    if (size < 44 || memcmp(data, "RIFF", 4) != 0 || memcmp(data + 8, "WAVE", 4) != 0) {
        qa_log("not a valid WAV file\n");
        return -1;
    }
    const uint8_t *p = data + 12, *end = data + size;
    while (end - p >= 8) {
        uint32_t chunk_size = read_u32(p + 4);
        if (memcmp(p, "data", 4) == 0) {
            w->data_offset = (size_t)(p + 8 - data);
            w->data_size = chunk_size;
            break;
        }
        if ((size_t)(end - p - 8) < chunk_size) break;
        if (memcmp(p, "fmt ", 4) == 0 && chunk_size >= 16) {
            w->format = read_u16(p + 8);
            w->channels = read_u16(p + 10);
            w->sample_rate = (int)read_u32(p + 12);
            w->bits = read_u16(p + 22);
            /* WAVE_FORMAT_EXTENSIBLE: the real format leads the SubFormat GUID */
            if (w->format == 0xFFFE && chunk_size >= 40) w->format = read_u16(p + 8 + 24);
        }
        p += 8 + chunk_size;
        if ((chunk_size & 1) && p < end) p++;
    }

    int b = w->bits;
    int int_ok = w->format == 1 && (b == 8 || b == 16 || b == 24 || b == 32);
    int float_ok = w->format == 3 && (b == 32 || b == 64);
    if (!(int_ok || float_ok) || w->channels < 1) {
        qa_log("unsupported WAV format (PCM 8/16/24/32-bit or float 32/64-bit "
               "only, got fmt=%d bits=%d)\n", w->format, b);
        return -1;
    }
    if (!w->data_offset) {
        qa_log("no data chunk found in the WAV file\n");
        return -1;
    }
    if (w->sample_rate < QA_RESAMPLE_MIN_RATE || w->sample_rate > QA_RESAMPLE_MAX_RATE) {
        qa_log("unsupported WAV sample rate %d Hz\n", w->sample_rate);
        return -1;
    }
    w->frame_bytes = (size_t)w->channels * (b / 8);
    return 0;
}

void qa_wav_mono(const qa_wav_t *w, const uint8_t *pcm, size_t n_frames, float *out) {
    int bps = w->bits / 8;
    for (size_t i = 0; i < n_frames; i++) {
        const uint8_t *f = pcm + i * w->frame_bytes;
        float sum = 0;
        for (int c = 0; c < w->channels; c++) {
            const uint8_t *q = f + (size_t)c * bps;
            float v;
            if (w->format == 3) {
                if (bps == 4) { float x; memcpy(&x, q, 4); v = x; }
                else { double x; memcpy(&x, q, 8); v = (float)x; }
            } else if (bps == 1) {
                v = (q[0] - 128) / 128.0f;
            } else if (bps == 2) {
                v = (int16_t)(q[0] | (q[1] << 8)) / 32768.0f;
            } else if (bps == 3) {
                int32_t x = (int32_t)((uint32_t)q[0] << 8 | (uint32_t)q[1] << 16 | (uint32_t)q[2] << 24) >> 8;
                v = x / 8388608.0f;
            } else {
                v = (int32_t)read_u32(q) / 2147483648.0f;
            }
            sum += v;
        }
        out[i] = w->channels == 1 ? sum : sum / w->channels;
    }
}

float *qa_resample_16k(const float *samples, size_t n, int rate, int *out_n) {
    *out_n = 0;
    if ((double)n * SAMPLE_RATE / rate > INT_MAX) {
        qa_log("audio too long\n");
        return NULL;
    }
    float *out = NULL;
    size_t k = 0;
    qa_resampler_t *r = qa_resampler_new(rate, SAMPLE_RATE);
    const float *x = r ? qa_resampler_run(r, samples, n, 1, &k) : NULL;
    if (x) out = (float *)malloc((k ? k : 1) * sizeof(float));
    if (out) {
        memcpy(out, x, k * sizeof(float));
        *out_n = (int)k;
    }
    qa_resampler_free(r);
    return out;
}

float *qwen_parse_wav_buffer(const uint8_t *data, size_t file_size, int *out_n_samples) {
    qa_wav_t w;
    if (qa_wav_parse(data, file_size, &w) != 0) return NULL;
    /* A WAV written to a pipe has no size yet (0xFFFFFFFF): take what is there */
    size_t left = file_size - w.data_offset;
    size_t n_frames = (left < w.data_size ? left : w.data_size) / w.frame_bytes;
    if (n_frames > INT_MAX) n_frames = INT_MAX;
    float *samples = (float *)malloc((n_frames > 0 ? n_frames : 1) * sizeof(float));
    if (!samples) return NULL;
    qa_wav_mono(&w, data + w.data_offset, n_frames, samples);
    if (w.sample_rate == SAMPLE_RATE) {
        *out_n_samples = (int)n_frames;
        return samples;
    }
    float *out = qa_resample_16k(samples, n_frames, w.sample_rate, out_n_samples);
    free(samples);
    return out;
}

float *qwen_load_wav(const char *path, int *out_n_samples) {
    FILE *f = qa_fopen(path, "rb");
    if (!f) {
        qa_log("qwen_load_wav: cannot open %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    if (file_size <= 0) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    uint8_t *data = (uint8_t *)malloc(file_size);
    if (!data || fread(data, 1, file_size, f) != (size_t)file_size) {
        fclose(f); free(data); return NULL;
    }
    fclose(f);
    float *samples = qwen_parse_wav_buffer(data, (size_t)file_size, out_n_samples);
    free(data);
    return samples;
}

/* ========================================================================
 * Mel Filter Bank (Slaney-style)
 * ======================================================================== */

static float hertz_to_mel(float freq) {
    const float min_log_hertz = 1000.0f;
    const float min_log_mel = 15.0f;
    const float logstep = 27.0f / logf(6.4f);
    float mels = 3.0f * freq / 200.0f;
    if (freq >= min_log_hertz) mels = min_log_mel + logf(freq / min_log_hertz) * logstep;
    return mels;
}

static float mel_to_hertz(float mels) {
    const float min_log_hertz = 1000.0f;
    const float min_log_mel = 15.0f;
    const float logstep = logf(6.4f) / 27.0f;
    float freq = 200.0f * mels / 3.0f;
    if (mels >= min_log_mel) freq = min_log_hertz * expf(logstep * (mels - min_log_mel));
    return freq;
}

static float *build_mel_filters(void) {
    float *filters = (float *)calloc((size_t)N_MEL * N_FREQ, sizeof(float));
    if (!filters) return NULL;

    float fft_freqs[N_FREQ];
    for (int i = 0; i < N_FREQ; i++)
        fft_freqs[i] = (float)i * ((float)SAMPLE_RATE / 2.0f) / (float)(N_FREQ - 1);

    float mel_min = hertz_to_mel(0.0f);
    float mel_max = hertz_to_mel((float)SAMPLE_RATE / 2.0f);

    float filter_freqs[N_MEL + 2];
    float filter_diff[N_MEL + 1];
    for (int i = 0; i < N_MEL + 2; i++) {
        float mel = mel_min + (mel_max - mel_min) * (float)i / (float)(N_MEL + 1);
        filter_freqs[i] = mel_to_hertz(mel);
    }
    for (int i = 0; i < N_MEL + 1; i++) {
        filter_diff[i] = filter_freqs[i + 1] - filter_freqs[i];
        if (filter_diff[i] == 0.0f) filter_diff[i] = 1e-6f;
    }

    for (int m = 0; m < N_MEL; m++) {
        float enorm = 2.0f / (filter_freqs[m + 2] - filter_freqs[m]);
        for (int f = 0; f < N_FREQ; f++) {
            float down = (fft_freqs[f] - filter_freqs[m]) / filter_diff[m];
            float up = (filter_freqs[m + 2] - fft_freqs[f]) / filter_diff[m + 1];
            float val = fminf(down, up);
            if (val < 0.0f) val = 0.0f;
            filters[(size_t)m * N_FREQ + f] = val * enorm;
        }
    }
    return filters;
}

/* ========================================================================
 * Mel Spectrogram (dynamic max, returns [128, n_frames])
 * ======================================================================== */

float *qwen_mel_spectrogram(const float *samples, int n_samples, int *out_frames) {
    int n_fft = N_FFT;
    int n_freqs = N_FREQ;
    int pad_len = n_fft / 2; /* center=True padding (reflect) */

    /* Reflect-pad the signal */
    int padded_len = n_samples + 2 * pad_len;
    float *padded = (float *)malloc(padded_len * sizeof(float));
    for (int i = 0; i < pad_len; i++) {
        int src = pad_len - i;
        padded[i] = (src < n_samples) ? samples[src] : 0.0f;
    }
    memcpy(padded + pad_len, samples, n_samples * sizeof(float));
    for (int i = 0; i < pad_len; i++) {
        int src = n_samples - 2 - i;
        padded[pad_len + n_samples + i] = (src >= 0) ? samples[src] : 0.0f;
    }

    int n_frames_total = (padded_len - n_fft) / HOP_LENGTH + 1;
    int n_frames = n_frames_total - 1; /* drop last frame */
    if (n_frames <= 0) {
        qa_log("qwen_mel_spectrogram: audio too short (%d samples)\n", n_samples);
        free(padded);
        return NULL;
    }

    float *mel_filters = build_mel_filters();
    if (!mel_filters) { free(padded); return NULL; }

    /* Periodic Hann window */
    float window[WIN_LENGTH];
    for (int i = 0; i < WIN_LENGTH; i++)
        window[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)WIN_LENGTH));

    /* Precompute DFT tables */
    float *dft_cos = (float *)malloc((size_t)N_FREQ * N_FFT * sizeof(float));
    float *dft_sin = (float *)malloc((size_t)N_FREQ * N_FFT * sizeof(float));
    for (int k = 0; k < N_FREQ; k++) {
        for (int n = 0; n < N_FFT; n++) {
            float angle = 2.0f * (float)M_PI * (float)k * (float)n / (float)N_FFT;
            dft_cos[k * N_FFT + n] = cosf(angle);
            dft_sin[k * N_FFT + n] = sinf(angle);
        }
    }

    /* First pass: compute mel values and find global max.
     * Store as [n_frames, N_MEL] temporarily for convenient max search. */
    float *mel_tmp = (float *)calloc(n_frames * N_MEL, sizeof(float));
    float windowed[N_FFT];
    float power[N_FREQ];
    float global_max = -1e30f;

    for (int t = 0; t < n_frames; t++) {
        int start = t * HOP_LENGTH;
        for (int i = 0; i < N_FFT; i++)
            windowed[i] = padded[start + i] * window[i];

        for (int k = 0; k < n_freqs; k++) {
            float re = 0, im = 0;
            const float *cos_row = dft_cos + k * N_FFT;
            const float *sin_row = dft_sin + k * N_FFT;
            for (int n = 0; n < N_FFT; n++) {
                re += windowed[n] * cos_row[n];
                im += windowed[n] * sin_row[n];
            }
            power[k] = re * re + im * im;
        }

        for (int m = 0; m < N_MEL; m++) {
            float sum = 0.0f;
            const float *filt = mel_filters + (size_t)m * n_freqs;
            for (int k = 0; k < n_freqs; k++) sum += filt[k] * power[k];
            if (sum < 1e-10f) sum = 1e-10f;
            float val = log10f(sum);
            mel_tmp[t * N_MEL + m] = val;
            if (val > global_max) global_max = val;
        }
    }

    /* Second pass: clamp with dynamic max and normalize.
     * Output layout: [N_MEL, n_frames] for Conv2D compatibility. */
    float *mel = (float *)malloc((size_t)N_MEL * n_frames * sizeof(float));
    float min_val = global_max - 8.0f;

    for (int t = 0; t < n_frames; t++) {
        for (int m = 0; m < N_MEL; m++) {
            float val = mel_tmp[t * N_MEL + m];
            if (val < min_val) val = min_val;
            /* Store as [mel_bin, frame] for Conv2D input */
            mel[m * n_frames + t] = (val + 4.0f) / 4.0f;
        }
    }

    free(mel_tmp);
    free(dft_cos);
    free(dft_sin);
    free(padded);
    free(mel_filters);

    *out_frames = n_frames;
    return mel;
}

/* ========================================================================
 * Live Audio: a buffer filled while the stream decodes
 * ======================================================================== */

#include <pthread.h>

/* Append n_new float samples to la->samples under mutex + signal condvar.
 * 0 on success, -1 when out of memory. */
static int live_audio_append(qwen_live_audio_t *la, const float *data, int64_t n_new) {
    if (!la || !data || n_new <= 0) return 0;

    pthread_mutex_lock(&la->mutex);
    int64_t need = la->n_samples + n_new;
    if (need > la->capacity) {
        int64_t new_cap = la->capacity > 0 ? la->capacity : 32000;
        while (new_cap < need) new_cap *= 2;
        if ((uint64_t)new_cap > (uint64_t)(SIZE_MAX / sizeof(float))) {
            pthread_mutex_unlock(&la->mutex);
            return -1;
        }
        float *tmp = (float *)realloc(la->samples, (size_t)new_cap * sizeof(float));
        if (!tmp) {
            pthread_mutex_unlock(&la->mutex);
            return -1;
        }
        la->samples = tmp;
        la->capacity = new_cap;
    }
    memcpy(la->samples + (size_t)la->n_samples, data, (size_t)n_new * sizeof(float));
    la->n_samples += n_new;
    pthread_cond_signal(&la->cond);
    pthread_mutex_unlock(&la->mutex);
    return 0;
}

qwen_live_audio_t *qa_live_audio_new(void) {
    qwen_live_audio_t *la = (qwen_live_audio_t *)calloc(1, sizeof(qwen_live_audio_t));
    if (!la) return NULL;
    pthread_mutex_init(&la->mutex, NULL);
    pthread_cond_init(&la->cond, NULL);
    return la;
}

int qa_live_audio_push(qwen_live_audio_t *la, const float *samples, int64_t n_samples) {
    return live_audio_append(la, samples, n_samples);
}

void qa_live_audio_end(qwen_live_audio_t *la, int abort) {
    if (!la) return;
    pthread_mutex_lock(&la->mutex);
    la->eof = 1;
    if (abort) la->abort = 1;
    pthread_cond_signal(&la->cond);
    pthread_mutex_unlock(&la->mutex);
}

void qwen_live_audio_free(qwen_live_audio_t *la) {
    if (!la) return;
    pthread_mutex_destroy(&la->mutex);
    pthread_cond_destroy(&la->cond);
    free(la->samples);
    free(la);
}
