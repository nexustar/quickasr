/*
 * main.c - CLI entry point for Qwen3-ASR
 *
 * Usage: quickasr -d <model_dir> -i <input.wav> [options]
 */

#include "qwen_asr.h"
#include "cohere_asr.h"
#include "qwen_asr_audio.h"
#include "qwen_asr_kernels.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

/* Token streaming callback: print each piece as it's decoded */
static void stream_token(const char *piece, void *userdata) {
    (void)userdata;
    fputs(piece, stdout);
    fflush(stdout);
}

/* --stream-json: one {"commit":"...","tail":"..."} object per line. */
static void json_put_string(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", stdout); break;
        case '\\': fputs("\\\\", stdout); break;
        case '\n': fputs("\\n", stdout); break;
        case '\r': fputs("\\r", stdout); break;
        case '\t': fputs("\\t", stdout); break;
        default:
            if (*p < 0x20) printf("\\u%04x", *p);
            else putchar(*p);
        }
    }
    putchar('"');
}

static void stream_update_json(const char *commit, const char *tail, void *userdata) {
    (void)userdata;
    fputs("{\"commit\":", stdout);
    json_put_string(commit);
    fputs(",\"tail\":", stdout);
    json_put_string(tail);
    fputs("}\n", stdout);
    fflush(stdout);
}

/* Parse --past-text value.
 * out_mode:  1=yes, 0=no, -1=auto */
static int parse_past_text_mode(const char *s, int *out_mode) {
    char buf[16];
    size_t n = strlen(s);
    if (n == 0 || n >= sizeof(buf)) return -1;
    for (size_t i = 0; i < n; i++) {
        buf[i] = (char)tolower((unsigned char)s[i]);
    }
    buf[n] = '\0';

    if (strcmp(buf, "yes") == 0) {
        *out_mode = 1;
        return 0;
    }
    if (strcmp(buf, "no") == 0) {
        *out_mode = 0;
        return 0;
    }
    if (strcmp(buf, "auto") == 0) {
        *out_mode = -1;
        return 0;
    }
    return -1;
}

static void usage(const char *prog) {
    fprintf(stderr, "quickasr — Qwen3-ASR speech-to-text (pure C)\n\n");
    fprintf(stderr, "Usage: %s -d <model_dir> (-i <input.wav> | --stdin) [options]\n", prog);
    fprintf(stderr, "       %s quantize <model_dir> <out_dir> [-t <n>] [--silent]\n", prog);
    fprintf(stderr, "         Write an int8 copy of a model to out_dir: smaller, uses less\n");
    fprintf(stderr, "         memory. Use it with -d like any model.\n\n");
    fprintf(stderr, "Required:\n");
    fprintf(stderr, "  -d <dir>      Model directory (with *.safetensors, vocab.json or tokenizer.json)\n");
    fprintf(stderr, "  -i <file>     Input WAV file (16-bit PCM, any sample rate)\n");
    fprintf(stderr, "  --stdin       Read audio from stdin (auto-detect WAV or raw s16le 16kHz mono)\n");
    fprintf(stderr, "\nOptions:\n");
    fprintf(stderr, "  --device <d>  cpu (default), gpu (the default GPU, through ggml; needs a `make gpu`\n");
    fprintf(stderr, "                build), or a GPU name from --list-devices, e.g. Vulkan1. The first\n");
    fprintf(stderr, "                GPU run compiles shaders, which can take ~10 s on macOS\n");
    fprintf(stderr, "  --list-devices [json]  List the devices for --device and exit; json: one\n");
    fprintf(stderr, "                array of {name, description, type, threads | free_mib, total_mib,\n");
    fprintf(stderr, "                default, gpu_default}\n");
    fprintf(stderr, "  -t <n>        Number of threads (default: all CPUs; performance cores on Apple Silicon)\n");
    fprintf(stderr, "  -S <secs>     Segment target seconds (default: 0 = full-audio decode)\n");
    fprintf(stderr, "  -W <secs>     Segment-cutting silence search window ± seconds (default: 3.0)\n");
    fprintf(stderr, "  --stream      Streaming mode: process in chunks with prefix rollback\n");
    fprintf(stderr, "  --stream-max-new-tokens <n>  Max generated tokens per stream step (default: 32);\n");
    fprintf(stderr, "                             a step covering more audio may write 10 per second\n");
    fprintf(stderr, "  --stream-chunk-sec <secs>  Streaming chunk size in seconds (1..8, default 2)\n");
    fprintf(stderr, "                             Raise on larger models / slower hardware if per-chunk\n");
    fprintf(stderr, "                             processing > chunk_sec (display latency grows over time)\n");
    fprintf(stderr, "  --stream-idle-flush-ms <ms>  With --stdin --stream: when no audio arrives for this\n");
    fprintf(stderr, "                             long, emit the text still held back (default 800, 0=off)\n");
    fprintf(stderr, "  --stream-pause-reset-ms <ms>  With --stdin --stream: after a pause this long, start\n");
    fprintf(stderr, "                             the next speech without the earlier text as context\n");
    fprintf(stderr, "                             (default 3000, 0=off). A pause is a stall of the input,\n");
    fprintf(stderr, "                             or with --skip-silence quiet audio\n");
    fprintf(stderr, "  --speech-gate <p>          With --stream and --language: skip a step when the model\n");
    fprintf(stderr, "                             would have called its audio no speech with probability\n");
    fprintf(stderr, "                             >= p, so noise is not written as text (default 0.5, 0=off)\n");
    fprintf(stderr, "  --stream-json              With --stream: print one JSON object per line,\n");
    fprintf(stderr, "                             {\"commit\":..., \"tail\":...}: commit is final text to\n");
    fprintf(stderr, "                             append, tail is the provisional rest and replaces the\n");
    fprintf(stderr, "                             last one. Resets and recoveries are logged to stderr\n");
    fprintf(stderr, "  --enc-window-sec <secs>    Encoder attention window in seconds (1..8, default 8)\n");
    fprintf(stderr, "  --past-text <yes|no|auto>  Reuse previously decoded text as context for the next\n");
    fprintf(stderr, "                             segment/chunk (continuity bias; auto=yes for --stream)\n");
    fprintf(stderr, "  --skip-silence             Drop silent spans (offline) / skip silent chunks (stream);\n");
    fprintf(stderr, "                             on by default with --stdin --stream, off otherwise\n");
    fprintf(stderr, "  --no-skip-silence          Turn it off for --stdin --stream\n");
    fprintf(stderr, "  --prompt <text>            System prompt for biasing (example: \"Preserve spelling: CPU, CUDA, PostgreSQL, Redis\")\n");
    fprintf(stderr, "  --language <lang>          Force output language via token conditioning\n");
    fprintf(stderr, "                             (usually auto-detected if omitted)\n");
    fprintf(stderr, "  --monitor     Show inline Unicode symbols on stderr (streaming diagnostics)\n");
    fprintf(stderr, "  --debug       Debug output (per-layer details)\n");
    fprintf(stderr, "  --silent      No status output (only final transcription on stdout)\n");
    fprintf(stderr, "                 with -i + --stream, uses non-interactive final refinement\n");
    fprintf(stderr, "  -h            Show this help\n");
}

/* quickasr quantize <model_dir> <out_dir> [-t <n>] [--silent] */
static int quantize_main(int argc, char **argv, const char *prog) {
    const char *dirs[2] = { NULL, NULL };
    int n_dirs = 0, n_threads = 0, verbosity = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--silent") == 0) {
            verbosity = 0;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(prog);
            return 0;
        } else if (argv[i][0] != '-') {
            if (n_dirs == 2) {
                fprintf(stderr, "Error: quantize takes two directories, got another: %s\n", argv[i]);
                return 1;
            }
            dirs[n_dirs++] = argv[i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(prog);
            return 1;
        }
    }
    if (n_dirs != 2) {
        usage(prog);
        return 1;
    }
    qwen_verbose = verbosity;
    qwen_set_threads(n_threads > 0 ? n_threads : qwen_get_num_cpus());
    return qwen_quantize_model(dirs[0], dirs[1]) == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    /* Transcripts are UTF-8 */
    SetConsoleOutputCP(CP_UTF8);
#endif
    if (argc > 1 && strcmp(argv[1], "quantize") == 0)
        return quantize_main(argc - 1, argv + 1, argv[0]);

    const char *model_dir = NULL;
    const char *input_wav = NULL;
    int verbosity = 1;
    int use_stdin = 0;
    int n_threads = 0; /* 0 = auto-detect */
    float segment_sec = -1; /* -1 = use default (0) */
    float search_sec = -1;  /* -1 = use default (3) */
    int stream_mode = 0;
    int stream_max_new_tokens = -1; /* -1 = use default (32) */
    float stream_chunk_sec = -1; /* -1 = use default (2s) */
    int stream_idle_flush_ms = -1; /* -1 = use default (800) */
    int stream_pause_reset_ms = -1; /* -1 = use default (3000) */
    float speech_gate = -1.0f;      /* -1 = use default (0.5) */
    int stream_json = 0;
    float enc_window_sec = -1;   /* -1 = use default (8s) */
    const char *prompt_text = NULL;
    const char *force_language = NULL;
    int past_text_conditioning_mode = -1; /* -1 auto, 0 off, 1 on */
    int skip_silence = -1;          /* -1: on for --stdin --stream */
    int list_devices = 0;
    int emit_tokens = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            input_wav = argv[++i];
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-S") == 0 && i + 1 < argc) {
            segment_sec = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "-W") == 0 && i + 1 < argc) {
            search_sec = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--stream") == 0) {
            stream_mode = 1;
        } else if (strcmp(argv[i], "--stream-max-new-tokens") == 0 && i + 1 < argc) {
            stream_max_new_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--stream-chunk-sec") == 0 && i + 1 < argc) {
            stream_chunk_sec = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--stream-pause-reset-ms") == 0 && i + 1 < argc) {
            stream_pause_reset_ms = atoi(argv[++i]);
            if (stream_pause_reset_ms < 0) {
                fprintf(stderr, "Error: --stream-pause-reset-ms must be >= 0\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--stream-idle-flush-ms") == 0 && i + 1 < argc) {
            stream_idle_flush_ms = atoi(argv[++i]);
            if (stream_idle_flush_ms < 0) {
                fprintf(stderr, "Error: --stream-idle-flush-ms must be >= 0\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--speech-gate") == 0 && i + 1 < argc) {
            speech_gate = (float)atof(argv[++i]);
            if (speech_gate < 0.0f || speech_gate > 1.0f) {
                fprintf(stderr, "Error: --speech-gate must be in [0, 1]\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--stream-json") == 0) {
            stream_json = 1;
        } else if (strcmp(argv[i], "--enc-window-sec") == 0 && i + 1 < argc) {
            enc_window_sec = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--past-text") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (parse_past_text_mode(mode, &past_text_conditioning_mode) != 0) {
                fprintf(stderr, "Error: --past-text must be one of yes|no|auto, got '%s'\n", mode);
                return 1;
            }
        } else if (strcmp(argv[i], "--past-text") == 0) {
            fprintf(stderr, "Error: --past-text requires an argument: yes|no|auto\n");
            return 1;
        } else if (strcmp(argv[i], "--skip-silence") == 0) {
            skip_silence = 1;
        } else if (strcmp(argv[i], "--no-skip-silence") == 0) {
            skip_silence = 0;
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            qwen_device = argv[++i];
        } else if (strcmp(argv[i], "--list-devices") == 0) {
            list_devices = 1;
            if (i + 1 < argc && strcmp(argv[i + 1], "json") == 0) {
                list_devices = 2;
                i++;
            }
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt_text = argv[++i];
        } else if (strcmp(argv[i], "--language") == 0 && i + 1 < argc) {
            force_language = argv[++i];
        } else if (strcmp(argv[i], "--stdin") == 0) {
            use_stdin = 1;
        } else if (strcmp(argv[i], "--monitor") == 0) {
            qwen_monitor = 1;
        } else if (strcmp(argv[i], "--debug") == 0) {
            verbosity = 2;
        } else if (strcmp(argv[i], "--silent") == 0) {
            verbosity = 0;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    if (list_devices) {
        qwen_verbose = verbosity;
        qwen_set_threads(n_threads > 0 ? n_threads : qwen_get_num_cpus());
        return qwen_list_devices(stdout, list_devices == 2) == 0 ? 0 : 1;
    }
    if (!model_dir || (!input_wav && !use_stdin)) {
        usage(argv[0]);
        return 1;
    }
    if (enc_window_sec >= 0 && (enc_window_sec < 1.0f || enc_window_sec > 8.0f)) {
        fprintf(stderr, "Error: --enc-window-sec must be in [1, 8], got %.3f\n", enc_window_sec);
        return 1;
    }
    if (stream_chunk_sec >= 0 && (stream_chunk_sec < 1.0f || stream_chunk_sec > 8.0f)) {
        fprintf(stderr, "Error: --stream-chunk-sec must be in [1, 8], got %.3f\n", stream_chunk_sec);
        return 1;
    }
    if (stream_json && !stream_mode) {
        fprintf(stderr, "Error: --stream-json requires --stream\n");
        return 1;
    }
    if (stream_max_new_tokens == 0 || stream_max_new_tokens < -1) {
        fprintf(stderr, "Error: --stream-max-new-tokens must be > 0\n");
        return 1;
    }
    if (input_wav && use_stdin) {
        fprintf(stderr, "Error: -i and --stdin are mutually exclusive\n");
        return 1;
    }

    qwen_verbose = verbosity;
    emit_tokens = (verbosity > 0);

    /* Initialize thread pool */
    if (n_threads <= 0) n_threads = qwen_get_num_cpus();
    qwen_set_threads(n_threads);

    /* Load model */
    qwen_ctx_t *ctx = qwen_load(model_dir);
    if (!ctx) {
        fprintf(stderr, "Failed to load model from %s\n", model_dir);
        return 1;
    }

    /* Apply segmentation settings */
    if (segment_sec >= 0) ctx->segment_sec = segment_sec;
    if (search_sec >= 0) ctx->search_sec = search_sec;
    if (enc_window_sec >= 0) {
        int window_frames = (int)(enc_window_sec * 100.0f + 0.5f);
        if (window_frames < 100) window_frames = 100;
        if (window_frames > 800) window_frames = 800;
        ctx->config.enc_n_window_infer = window_frames;
    }
    if (stream_max_new_tokens > 0) ctx->stream_max_new_tokens = stream_max_new_tokens;
    if (stream_chunk_sec >= 0) ctx->stream_chunk_sec = stream_chunk_sec;
    if (stream_idle_flush_ms >= 0) ctx->stream_idle_flush_ms = stream_idle_flush_ms;
    if (stream_pause_reset_ms >= 0) ctx->stream_pause_reset_ms = stream_pause_reset_ms;
    if (speech_gate >= 0.0f) ctx->stream_speech_gate = speech_gate;
    if (past_text_conditioning_mode >= 0)
        ctx->past_text_conditioning = past_text_conditioning_mode;
    else if (stream_mode)
        /* Official streaming path uses prefix rollback by default.
         * Keep segmented mode default unchanged (off). */
        ctx->past_text_conditioning = 1;
    /* Live, decoding silence wastes compute and a long pause can lose the
     * next sentence to a reset; the skip only skips chunks with no speech. */
    if (skip_silence < 0) skip_silence = stream_mode && use_stdin;
    if (skip_silence) ctx->skip_silence = 1;
    if (prompt_text && qwen_set_prompt(ctx, prompt_text) != 0) {
        fprintf(stderr, "Failed to set --prompt text\n");
        qwen_free(ctx);
        return 1;
    }
    if (force_language && qwen_set_force_language(ctx, force_language) != 0) {
        fprintf(stderr, "Unsupported language for --language: %s\n",
                force_language);
        fprintf(stderr, "Supported languages: %s\n",
                ctx->cohere ? cohere_supported_languages_csv() : qwen_supported_languages_csv());
        qwen_free(ctx);
        return 1;
    }

    /* Stream tokens to stdout only in non-silent mode.
     * In silent mode we print the final string returned by the API. */
    if (stream_json) {
        qwen_set_token_callback(ctx, NULL, NULL);
        qwen_set_stream_update_callback(ctx, stream_update_json, NULL);
        ctx->stream_log = (verbosity >= 1);
    } else if (emit_tokens) qwen_set_token_callback(ctx, stream_token, NULL);
    else qwen_set_token_callback(ctx, NULL, NULL);

    /* Transcribe */
    char *text = NULL;
    if (stream_mode && use_stdin) {
        /* Live incremental streaming from stdin */
        qwen_live_audio_t *live = qwen_live_audio_start_stdin();
        if (live) {
            text = qwen_transcribe_stream_live(ctx, live);
            qwen_live_audio_free(live);
        }
    } else if (stream_mode) {
        /* File-based streaming: load audio fully, then stream-transcribe */
        int ns = 0;
        float *samps = qwen_load_wav(input_wav, &ns);
        if (samps) {
            text = qwen_transcribe_stream(ctx, samps, ns);
            free(samps);
        }
    } else if (use_stdin) {
        text = qwen_transcribe_stdin(ctx);
    } else {
        text = qwen_transcribe(ctx, input_wav);
    }

    if (text) {
        if (stream_json) { /* everything was already reported line by line */ }
        else if (emit_tokens) printf("\n");
        else printf("%s\n", text);
        free(text);
    } else {
        fprintf(stderr, "Transcription failed\n");
        qwen_free(ctx);
        return 1;
    }

    if (verbosity >= 1) {
        double tokens_per_sec = 0.0;
        if (ctx->perf_total_ms > 0) {
            tokens_per_sec = (1000.0 * (double)ctx->perf_text_tokens) / ctx->perf_total_ms;
        }
        fprintf(stderr,
                "Inference: %.0f ms, %d text tokens (%.2f tok/s, encoding: %.0fms, decoding: %.0fms)\n",
                ctx->perf_total_ms, ctx->perf_text_tokens, tokens_per_sec,
                ctx->perf_encode_ms, ctx->perf_decode_ms);
        if (ctx->perf_audio_ms > 0 && ctx->perf_total_ms > 0) {
            double audio_s = ctx->perf_audio_ms / 1000.0;
            double infer_s = ctx->perf_total_ms / 1000.0;
            double realtime_x = audio_s / infer_s;
            fprintf(stderr, "Audio: %.1f s processed in %.1f s (%.2fx realtime)\n",
                    audio_s, infer_s, realtime_x);
        }
    }

    qwen_free(ctx);
    return 0;
}
