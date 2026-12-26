/*
 * audio.h - reading audio files and stdin for the CLI
 */
#ifndef AUDIO_H
#define AUDIO_H

#include "quickasr_audio.h"

/* Audio of any file as 16 kHz mono float: WAV, MP3 and FLAC directly,
 * anything else (m4a, mp4, ...) through ffmpeg. NULL on failure, with the reason on stderr. */
float *load_audio(const char *path, int *out_n_samples);

/* All of stdin as 16 kHz mono float: a WAV, or raw s16le 16 kHz mono. */
float *read_stdin_audio(int *out_n_samples);

/* The same while it arrives, on a thread: a buffer for
 * qwen_transcribe_stream_live(). NULL on failure. One per process. */
qwen_live_audio_t *live_stdin_start(void);

/* Wait for the end of stdin, and free the buffer. */
void live_stdin_free(qwen_live_audio_t *la);

#endif
