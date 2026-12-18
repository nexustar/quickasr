/*
 * transcribe.c - quickasr C API example
 *
 *   transcribe <model_dir> <file.wav>            offline
 *   transcribe <model_dir> <file.wav> --stream   streaming, 100 ms pushes
 *
 * Build: make lib && make examples
 */
#include "quickasr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int die(const char *what, int rc) {
    fprintf(stderr, "%s: %s (%s)\n", what, quickasr_last_error(), quickasr_status_name(rc));
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model_dir> <file.wav> [--stream]\n", argv[0]);
        return 1;
    }
    int stream = argc > 3 && strcmp(argv[3], "--stream") == 0;

    float *audio;
    size_t n;
    int rc = quickasr_read_wav(argv[2], &audio, &n);
    if (rc) return die("read_wav", rc);

    quickasr_model *model;
    rc = quickasr_model_load(argv[1], NULL, &model);
    if (rc) return die("model_load", rc);
    fprintf(stderr, "%s on %s\n", quickasr_model_name(model), quickasr_model_device(model));

    if (!stream) {
        char *text;
        rc = quickasr_transcribe(model, audio, n, NULL, &text);
        if (rc) return die("transcribe", rc);
        printf("%s\n", text);
        quickasr_free(text);
    } else {
        quickasr_stream *s;
        rc = quickasr_stream_start(model, NULL, &s);
        if (rc) return die("stream_start", rc);

        /* A real program pushes from its audio callback and reads updates
         * on another thread; here both happen in one loop. */
        const size_t piece = 1600; /* 100 ms */
        for (size_t i = 0; i < n; i += piece) {
            quickasr_stream_push(s, audio + i, n - i < piece ? n - i : piece);
            const char *commit, *tail;
            while (quickasr_stream_next(s, 0, &commit, &tail) == QUICKASR_OK) {
                fputs(commit, stdout);
                fflush(stdout);
            }
        }
        quickasr_stream_finish(s);
        const char *commit, *tail;
        while ((rc = quickasr_stream_next(s, -1, &commit, &tail)) == QUICKASR_OK) {
            fputs(commit, stdout);
            fflush(stdout);
        }
        if (rc != QUICKASR_END) return die("stream_next", rc);
        printf("\n");
        fflush(stdout);
        quickasr_stream_free(s);
    }

    quickasr_stats st = {.struct_size = sizeof st};
    quickasr_model_stats(model, &st);
    fprintf(stderr, "%.1f s of audio in %.1f s\n", st.audio_ms / 1000, st.total_ms / 1000);
    quickasr_model_free(model);
    quickasr_free(audio);
    return 0;
}
