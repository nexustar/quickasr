/*
 * decode.h - the compressed formats the CLI reads without ffmpeg
 */
#ifndef DECODE_H
#define DECODE_H

#include <stddef.h>

/* An MP3 or FLAC file in memory as 16 kHz mono float. NULL if it is neither, or
 * cannot be decoded. Caller frees. */
float *decode_audio(const unsigned char *data, size_t size, int *out_n_samples);

#endif
