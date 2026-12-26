/*
 * audio.c - reading audio files for the CLI: WAV, the rest through ffmpeg
 */

#include "audio.h"
#include "quickasr_fs.h"
#include "quickasr_proc.h"
#include "quickasr_audio.h"
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float *load_audio(const char *path, int *out_n_samples) {
    *out_n_samples = 0;
    FILE *f = qa_fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    unsigned char head[12] = {0};
    size_t got = fread(head, 1, sizeof(head), f);
    fclose(f);
    if (got == sizeof(head) && memcmp(head, "RIFF", 4) == 0 && memcmp(head + 8, "WAVE", 4) == 0) {
        float *x = qwen_load_wav(path, out_n_samples);
        if (x) return x;
        /* a WAV we cannot read (ADPCM, ...): ffmpeg may */
    }

    const char *argv[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path,
                          "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000",
                          "-", NULL};
    unsigned char *pcm = NULL;
    size_t n = 0;
    int rc = qa_run(argv, &pcm, &n, 0, NULL, NULL);
    if (rc == QA_RUN_NOT_FOUND || rc == 127) {
        free(pcm);
        fprintf(stderr, "%s is not a WAV file, and reading other formats needs ffmpeg, which was not found.\n"
               "Install it (macOS: brew install ffmpeg, Debian/Ubuntu: apt install ffmpeg, Windows: "
               "winget install ffmpeg), or convert the file to WAV first.\n", path);
        return NULL;
    }
    if (rc != 0 || n < 2) {
        free(pcm);
        fprintf(stderr, "ffmpeg could not decode %s (exit status %d)\n", path, rc);
        return NULL;
    }
    size_t frames = n / 2;
    if (frames > INT_MAX) frames = INT_MAX;
    float *x = (float *)malloc(frames * sizeof(float));
    if (!x) {
        free(pcm);
        return NULL;
    }
    for (size_t i = 0; i < frames; i++) x[i] = (int16_t)(pcm[2 * i] | (pcm[2 * i + 1] << 8)) / 32768.0f;
    free(pcm);
    *out_n_samples = (int)frames;
    return x;
}
