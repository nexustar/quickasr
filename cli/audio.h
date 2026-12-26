/*
 * audio.h - reading audio files for the CLI
 */
#ifndef AUDIO_H
#define AUDIO_H

/* Audio of any file as 16 kHz mono float: WAV directly, anything else (mp3,
 * m4a, mp4, ...) through ffmpeg. NULL on failure, with the reason on stderr. */
float *load_audio(const char *path, int *out_n_samples);

#endif
