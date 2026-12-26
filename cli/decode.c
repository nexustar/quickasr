/*
 * decode.c - MP3 and FLAC for the CLI, with the decoders in vendor/
 */

#include "decode.h"
#include "quickasr_audio.h"
#include "quickasr_resample.h"
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DR_MP3_IMPLEMENTATION
#define DR_MP3_NO_STDIO
#define DRMP3_API static __attribute__((unused))
#include "vendor/dr_mp3.h"
#define DR_FLAC_IMPLEMENTATION
#define DR_FLAC_NO_STDIO
#define DR_FLAC_NO_OGG
#define DRFLAC_API static __attribute__((unused))
#include "vendor/dr_flac.h"

/* The size of an ID3v2 tag at the start, 0 without one. */
static size_t id3_size(const unsigned char *d, size_t n) {
    if (n < 10 || memcmp(d, "ID3", 3) != 0) return 0;
    size_t size = (size_t)(d[6] & 0x7f) << 21 | (size_t)(d[7] & 0x7f) << 14 | (size_t)(d[8] & 0x7f) << 7 | (d[9] & 0x7f);
    size += (d[5] & 0x10) ? 20 : 10;
    return size < n ? size : n;
}

/* Interleaved frames from one of the decoders */
typedef uint64_t (*read_fn)(void *decoder, uint64_t frames, float *out);
static uint64_t read_mp3(void *p, uint64_t n, float *out) { return drmp3_read_pcm_frames_f32((drmp3 *)p, n, out); }
static uint64_t read_flac(void *p, uint64_t n, float *out) { return drflac_read_pcm_frames_f32((drflac *)p, n, out); }

/* All of it, mixed to mono and resampled to 16 kHz. NULL if there is nothing. */
static float *read_all(read_fn read, void *decoder, unsigned channels, unsigned rate, int *out_n) {
    enum { FRAMES = 4096 };
    float *x = NULL, *out = NULL;
    size_t have = 0, cap = 0;
    qa_resampler_t *r = NULL;
    if (channels < 1 || channels > 8 || rate > INT_MAX) return NULL;
    if (rate != QWEN_SAMPLE_RATE && !(r = qa_resampler_new((int)rate, QWEN_SAMPLE_RATE))) return NULL;
    x = (float *)malloc(FRAMES * channels * sizeof(float));
    for (int end = !x; !end;) {
        size_t n = (size_t)read(decoder, FRAMES, x);
        end = n == 0;
        for (size_t i = 0; i < n; i++) {
            float sum = 0;
            for (unsigned c = 0; c < channels; c++) sum += x[i * channels + c];
            x[i] = sum / channels;
        }
        const float *y = r ? qa_resampler_run(r, x, n, end, &n) : x;
        if (have + n > cap) {
            cap = (have + n) * 2;
            float *bigger = cap <= INT_MAX ? (float *)realloc(out, cap * sizeof(float)) : NULL;
            if (!bigger) y = NULL;
            else out = bigger;
        }
        if (!y) {
            have = 0;
            break;
        }
        if (n) memcpy(out + have, y, n * sizeof(float));
        have += n;
    }
    qa_resampler_free(r);
    free(x);
    if (have == 0) {
        free(out);
        return NULL;
    }
    *out_n = (int)have;
    return out;
}

float *decode_audio(const unsigned char *data, size_t size, int *out_n_samples) {
    float *out = NULL;
    *out_n_samples = 0;
    size_t at = id3_size(data, size);
    if (size - at < 4) return NULL;
    const unsigned char *d = data + at;
    if (memcmp(d, "fLaC", 4) == 0) {
        drflac *f = drflac_open_memory(data, size, NULL);
        if (!f) return NULL;
        out = read_all(read_flac, f, f->channels, f->sampleRate, out_n_samples);
        drflac_close(f);
    } else if (d[0] == 0xff && (d[1] & 0xe6) == 0xe2) {   /* frame sync, layer III */
        drmp3 *m = (drmp3 *)calloc(1, sizeof(*m));
        if (m && drmp3_init_memory(m, data, size, NULL)) {
            out = read_all(read_mp3, m, m->channels, m->sampleRate, out_n_samples);
            drmp3_uninit(m);
        }
        free(m);
    }
    return out;
}
