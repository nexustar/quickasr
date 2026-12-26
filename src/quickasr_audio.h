/*
 * quickasr_audio.h - WAV loading and mel spectrogram computation
 */

#ifndef QUICKASR_AUDIO_H
#define QUICKASR_AUDIO_H

#include <stddef.h>
#include <stdint.h>
#include "qwen_asr.h"

/* Load a WAV file, returns mono float32 samples in [-1,1] at 16kHz.
 * Any PCM format qa_wav_parse takes; channels are mixed, other rates resampled.
 * Returns NULL on error. Caller must free returned buffer. */
float *qwen_load_wav(const char *path, int *out_n_samples);

/* Parse a WAV file from a memory buffer. Caller must free returned buffer. */
float *qwen_parse_wav_buffer(const uint8_t *data, size_t size, int *out_n_samples);

/* What a WAV header says */
typedef struct {
    int format;            /* 1 integer, 3 float */
    int channels, sample_rate, bits;
    size_t frame_bytes;
    size_t data_offset;    /* where the samples start */
    uint32_t data_size;    /* bytes of them; a WAV being written has 0xFFFFFFFF */
} qa_wav_t;

/* Read the header at the start of data, which need not hold the samples too.
 * -1 when it is no WAV, or one of a format or rate not supported (logged). */
int qa_wav_parse(const uint8_t *data, size_t size, qa_wav_t *w);

/* Samples of that format to mono float, at its own rate. */
void qa_wav_mono(const qa_wav_t *w, const uint8_t *pcm, size_t n_frames, float *out);

/* Mono samples of another rate (quickasr_resample.h) at 16 kHz. Caller must
 * free; NULL when too long or out of memory. */
float *qa_resample_16k(const float *samples, size_t n, int rate, int *out_n);

/* Compute log-mel spectrogram from audio samples.
 * Uses dynamic maximum for clamping (unlike Voxtral's fixed 1.5).
 * samples: mono float32 at 16kHz
 * n_samples: number of samples
 * out_frames: set to number of mel frames produced
 * Returns: [128, n_frames] mel spectrogram (caller must free)
 * Note: Returns in [mel_bins, frames] layout for Conv2D compatibility. */
float *qwen_mel_spectrogram(const float *samples, int n_samples, int *out_frames);

/* A live audio buffer, filled with qa_live_audio_push() while
 * qwen_transcribe_stream_live() decodes. */
qwen_live_audio_t *qa_live_audio_new(void);

/* Append mono 16 kHz float samples and wake the stream. 0, or -1 when out of memory. */
int qa_live_audio_push(qwen_live_audio_t *la, const float *samples, int64_t n_samples);

/* End of input: the stream decodes what is left and returns. With abort it
 * returns after the step in progress, without decoding the rest. */
void qa_live_audio_end(qwen_live_audio_t *la, int abort);

/* Free it; nothing may push any more. */
void qwen_live_audio_free(qwen_live_audio_t *la);

#endif /* QUICKASR_AUDIO_H */
