/*
 * audio.c - reading audio for the CLI: files (WAV, MP3, FLAC, the rest
 * through ffmpeg) and stdin
 */

#include "audio.h"
#include "decode.h"
#include "quickasr_fs.h"
#include "quickasr_proc.h"
#include "quickasr_resample.h"
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

/* The whole file, or NULL. */
static unsigned char *read_file(FILE *f, size_t *size) {
    unsigned char *d = NULL;
    long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (n > 0 && fseek(f, 0, SEEK_SET) == 0) d = (unsigned char *)malloc((size_t)n);
    if (d && fread(d, 1, (size_t)n, f) != (size_t)n) {
        free(d);
        d = NULL;
    }
    *size = d ? (size_t)n : 0;
    return d;
}

float *load_audio(const char *path, int *out_n_samples) {
    *out_n_samples = 0;
    FILE *f = qa_fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    unsigned char head[12] = {0};
    size_t got = fread(head, 1, sizeof(head), f);
    float *x = NULL;
    if (got == sizeof(head) && memcmp(head, "RIFF", 4) == 0 && memcmp(head + 8, "WAVE", 4) == 0) {
        x = qwen_load_wav(path, out_n_samples);
        /* else a WAV we cannot read (ADPCM, ...): ffmpeg may */
    } else if (memcmp(head, "ID3", 3) == 0 || memcmp(head, "fLaC", 4) == 0 || head[0] == 0xff) {
        size_t size;
        unsigned char *data = read_file(f, &size);
        if (data) x = decode_audio(data, size, out_n_samples);
        free(data);
    }
    fclose(f);
    if (x) return x;

    const char *argv[] = {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path,
                          "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000",
                          "-", NULL};
    unsigned char *pcm = NULL;
    size_t n = 0;
    int rc = qa_run(argv, &pcm, &n, 0, NULL, NULL);
    if (rc == QA_RUN_NOT_FOUND || rc == 127) {
        free(pcm);
        fprintf(stderr, "%s is not a WAV, MP3 or FLAC file, and other formats need ffmpeg, which was not found.\n"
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
    x = (float *)malloc(frames * sizeof(float));
    if (!x) {
        free(pcm);
        return NULL;
    }
    for (size_t i = 0; i < frames; i++) x[i] = (int16_t)(pcm[2 * i] | (pcm[2 * i + 1] << 8)) / 32768.0f;
    free(pcm);
    *out_n_samples = (int)frames;
    return x;
}

/* ------------------------------------------------------------------ stdin */

/* stdin that does not start with a WAV header: s16le, 16 kHz, mono */
static const qa_wav_t RAW = {1, 1, QWEN_SAMPLE_RATE, 16, 2, 0, UINT32_MAX};

/* Windows opens stdin in text mode, which mangles \r\n and stops at 0x1A */
static void stdin_set_binary(void) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
}

float *read_stdin_audio(int *out_n_samples) {
    *out_n_samples = 0;
    size_t cap = 1024 * 1024, size = 0, got;
    unsigned char *buf = (unsigned char *)malloc(cap);
    stdin_set_binary();
    while (buf && (got = fread(buf + size, 1, cap - size, stdin)) > 0) {
        size += got;
        if (size < cap) continue;
        unsigned char *bigger = (unsigned char *)realloc(buf, cap *= 2);
        if (!bigger) free(buf);
        buf = bigger;
    }
    if (!buf) {
        fprintf(stderr, "out of memory\n");
        return NULL;
    }
    float *x = NULL;
    if (size < 4) {
        fprintf(stderr, "no data on stdin\n");
    } else if (memcmp(buf, "RIFF", 4) == 0) {
        x = qwen_parse_wav_buffer(buf, size, out_n_samples);
    } else {
        size_t frames = size / 2;
        if (frames > INT_MAX) frames = INT_MAX;
        x = (float *)malloc(frames * sizeof(float));
        if (x) {
            qa_wav_mono(&RAW, buf, frames, x);
            *out_n_samples = (int)frames;
        }
    }
    free(buf);
    return x;
}

/* The most one read() hands over: 2 s of 16 kHz mono */
#define LIVE_BYTES 65536

static struct {
    qwen_live_audio_t *la;
    qa_wav_t fmt;
    qa_resampler_t *resampler;   /* NULL: already 16 kHz */
    uint64_t left;               /* bytes of samples still to come */
    unsigned char *buf;          /* LIVE_BYTES */
    size_t have;
    float *x;
    pthread_t thread;
} g_live;

/* Hand over the whole frames in buf; with `end`, what the resampler holds too. */
static int live_feed(int end) {
    size_t n = g_live.have / g_live.fmt.frame_bytes, used = n * g_live.fmt.frame_bytes;
    qa_wav_mono(&g_live.fmt, g_live.buf, n, g_live.x);
    memmove(g_live.buf, g_live.buf + used, g_live.have - used);
    g_live.have -= used;
    const float *x = g_live.x;
    if (g_live.resampler && !(x = qa_resampler_run(g_live.resampler, x, n, end, &n))) return -1;
    return n ? qa_live_audio_push(g_live.la, x, (int64_t)n) : 0;
}

static void *live_reader(void *arg) {
    (void)arg;
    int rc = live_feed(0);
    while (rc == 0 && g_live.left > 0) {
        size_t want = LIVE_BYTES - g_live.have;
        if (want > g_live.left) want = (size_t)g_live.left;
        /* What there is: fread() would wait for all of it, and hold back the
         * audio before a pause */
        ssize_t got = read(STDIN_FILENO, g_live.buf + g_live.have, want);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        g_live.have += (size_t)got;
        g_live.left -= (uint64_t)got;
        rc = live_feed(0);
    }
    if (rc == 0) rc = live_feed(1);
    if (rc != 0) fprintf(stderr, "out of memory\n");
    qa_live_audio_end(g_live.la, 0);
    return NULL;
}

qwen_live_audio_t *live_stdin_start(void) {
    memset(&g_live, 0, sizeof(g_live));
    /* The header: enough for one with other chunks before the samples */
    unsigned char head[4096];
    stdin_set_binary();
    setvbuf(stdin, NULL, _IONBF, 0);   /* so stdio keeps nothing from read() */
    size_t n = fread(head, 1, sizeof(head), stdin);
    if (n < 4) {
        fprintf(stderr, "no data on stdin\n");
        return NULL;
    }
    g_live.fmt = RAW;
    if (memcmp(head, "RIFF", 4) == 0 && qa_wav_parse(head, n, &g_live.fmt) != 0) return NULL;
    /* A WAV written to a pipe has no real size: read on to the end */
    g_live.left = g_live.fmt.data_size > INT32_MAX ? UINT64_MAX : g_live.fmt.data_size;
    n -= g_live.fmt.data_offset;
    if (n > g_live.left) n = (size_t)g_live.left;
    g_live.left -= n;

    int rate = g_live.fmt.sample_rate;
    if (rate != QWEN_SAMPLE_RATE) g_live.resampler = qa_resampler_new(rate, QWEN_SAMPLE_RATE);
    g_live.buf = (unsigned char *)malloc(LIVE_BYTES);
    g_live.x = (float *)malloc((LIVE_BYTES / g_live.fmt.frame_bytes + 1) * sizeof(float));
    g_live.la = qa_live_audio_new();
    if (g_live.fmt.frame_bytes <= LIVE_BYTES && g_live.buf && g_live.x && g_live.la && (g_live.resampler || rate == QWEN_SAMPLE_RATE)) {
        memcpy(g_live.buf, head + g_live.fmt.data_offset, n);
        g_live.have = n;
        if (pthread_create(&g_live.thread, NULL, live_reader, NULL) == 0) return g_live.la;
    }
    fprintf(stderr, "cannot read audio from stdin\n");
    qa_resampler_free(g_live.resampler);
    free(g_live.buf);
    free(g_live.x);
    qwen_live_audio_free(g_live.la);
    return NULL;
}

void live_stdin_free(qwen_live_audio_t *la) {
    pthread_join(g_live.thread, NULL);
    qa_resampler_free(g_live.resampler);
    free(g_live.buf);
    free(g_live.x);
    qwen_live_audio_free(la);
}
