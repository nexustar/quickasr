/*
 * main.c - CLI entry point for Qwen3-ASR
 *
 * Usage: quickasr -d <model_dir> -i <input.wav> [options]
 */

#include "quickasr_cpu.h"
/* main reports a CPU that lacks what the rest was built for */
QA_ANY_CPU_BEGIN

#include "qwen_asr.h"
#include "cohere_asr.h"
#include "quickasr_audio.h"
#include "quickasr_kernels.h"
#include "quickasr_models.h"
#include "quickasr_gguf.h"
#include "quickasr_subtitle.h"
#include "audio.h"
#include "quickasr_log.h"
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

#ifndef QUICKASR_VERSION_STR
#define QUICKASR_VERSION_STR "dev"
#endif

/* Token streaming callback: print each piece as it's decoded */
static void stream_token(const char *piece, void *userdata) {
    (void)userdata;
    fputs(piece, stdout);
    fflush(stdout);
}

#define SRT_NEEDS_COHERE "--format srt needs a model that times its text: -m cohere-nano or -m cohere, not Qwen3-ASR"

/* --format srt: one cue */
static void srt_cue(double start, double end, const char *text, void *userdata) {
    int *n = (int *)userdata;
    char a[32], b[32];
    qa_srt_time(start, a);
    qa_srt_time(end, b);
    printf("%d\n%s --> %s\n%s\n\n", ++*n, a, b, text);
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

/* With --stream-json, an error is the last line on stdout, so that programs need not
 * read the messages on stderr: {"error":{"code":"...","message":"..."}}. The codes
 * are listed in docs/streaming.md. */
static int json_errors;

static int json_error(const char *code, const char *message) {
    if (json_errors) {
        printf("{\"error\":{\"code\":\"%s\",\"message\":", code);
        json_put_string(message);
        fputs("}}\n", stdout);
        fflush(stdout);
    }
    return 1;
}

/* The same after what the library logged about it. */
static int logged_error(const char *code) {
    const char *line = qa_log_last_line();
    return json_error(code, line[0] ? line : "failed");
}

/* Both print an error and return the exit status. */
static int error(const char *code, const char *fmt, ...) QA_PRINTF(2, 3);
static int error(const char *code, const char *fmt, ...) {
    char message[4096 + 512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(message, sizeof(message), fmt, ap);
    va_end(ap);
    fprintf(stderr, "Error: %s\n", message);
    return json_error(code, message);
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

/* -h: what most uses need */
static void usage_short(FILE *out, const char *prog) {
    fprintf(out,
        "quickasr - speech to text on this machine (Qwen3-ASR, Cohere Transcribe 2)\n"
        "\n"
        "Usage:\n"
        "  %s <audio file> [options]   transcribe it; the text goes to stdout\n"
        "  %s --stdin [options]        audio from stdin (WAV, or raw s16le 16 kHz mono)\n"
        "  %s download [model]         download a model now (otherwise on first use)\n"
        "  %s models                   list the models and where they are kept\n"
        "\n"
        "Any audio or video format: WAV, MP3 and FLAC directly, others through ffmpeg (if installed).\n"
        "The first run downloads the default model (" QA_DEFAULT_MODEL ", " QA_DEFAULT_MODEL_SIZE ") once.\n"
        "\n"
        "Options:\n"
        "  -m <model>         qwen (Qwen3-ASR 1.7B), qwen-0.6b (lighter), cohere (14 languages,\n"
        "                     for a GPU), cohere-nano (the same 14, fast), or a model directory;\n"
        "                     default " QA_DEFAULT_MODEL " (quickasr models)\n"
        "  --language <lang>  zh, en, ja, ... or Chinese, English, ... (default: detected)\n"
        "  --device gpu       run on the GPU (Metal, Vulkan) when there is one, or cpu;\n"
        "                     default " QA_DEFAULT_DEVICE "\n"
        "  -S <secs>          decode in segments of about this many seconds (default: 30 for\n"
        "                     recordings over a minute, shorter ones at once)\n"
        "  --format srt       subtitles instead of plain text; needs -m cohere-nano or -m cohere\n"
        "  --stream           streaming mode for live audio (with --stdin)\n"
        "  --prompt <text>    context that biases spelling, e.g. \"Names: Tanaka, PostgreSQL\"\n"
        "  --silent           the transcription only, nothing on stderr\n"
        "\n"
        "%s --help-all lists every option.\n", prog, prog, prog, prog, prog);
}

/* --help-all */
static void usage(const char *prog) {
    FILE *o = stdout;
    fprintf(o, "quickasr - speech to text on this machine (Qwen3-ASR, Cohere Transcribe 2)\n\n");
    fprintf(o, "Usage: %s <audio file> [options]\n", prog);
    fprintf(o, "       %s --stdin [options]\n", prog);
    fprintf(o, "       %s download [model...] [--silent]\n", prog);
    fprintf(o, "         Download models (default: " QA_DEFAULT_MODEL ") and print their directories\n");
    fprintf(o, "       %s models\n", prog);
    fprintf(o, "         List the model names, their sizes, and which are downloaded\n\n");
    fprintf(o, "Input:\n");
    fprintf(o, "  <file>, -i <file>  Audio or video file: WAV (PCM or float), MP3 and FLAC directly,\n");
    fprintf(o, "                anything else through ffmpeg, which must then be installed\n");
    fprintf(o, "  --stdin, -    Read audio from stdin (auto-detect WAV or raw s16le 16kHz mono)\n");
    fprintf(o, "\nModel:\n");
    fprintf(o, "  -m <model>    A model name, downloaded on first use: qwen3-asr-1.7b (qwen),\n");
    fprintf(o, "                qwen3-asr-0.6b (qwen-0.6b), cohere-transcribe-2 (cohere),\n");
    fprintf(o, "                cohere-transcribe-2-nano (cohere-nano), all 8-bit (GGUF Q8_0);\n");
    fprintf(o, "                the full name with -bf16 for the original weights. Or a model\n");
    fprintf(o, "                directory or .gguf file. Default: $QUICKASR_MODEL, else\n");
    fprintf(o, "                " QA_DEFAULT_MODEL " (quickasr models)\n");
    fprintf(o, "  -d <dir>      Model directory (with *.safetensors, vocab.json or tokenizer.json),\n");
    fprintf(o, "                or with a GGUF model and its mmproj file: of several, the largest\n");
    fprintf(o, "                that quickasr reads. Or the .gguf file of the model itself\n");
    fprintf(o, "  --mmproj <f>  The mmproj file of a GGUF model (default: $QUICKASR_MMPROJ, else the\n");
    fprintf(o, "                largest one beside the model that fits it)\n");
    fprintf(o, "\nOptions:\n");
    fprintf(o, "  --device <d>  cpu, gpu (the default GPU, through ggml; needs a `make gpu` build), or\n");
    fprintf(o, "                a GPU name from --list-devices, e.g. Vulkan1 (default: " QA_DEFAULT_DEVICE ")\n");
    fprintf(o, "  --list-devices [json]  List the devices for --device and exit; json: one\n");
    fprintf(o, "                array of {name, description, type, threads | free_mib, total_mib,\n");
    fprintf(o, "                default, gpu_default}\n");
    fprintf(o, "  -t <n>        Number of threads (default: all CPUs; performance cores on Apple Silicon)\n");
    fprintf(o, "  -S <secs>     Segment target seconds (default: 0 = 30 for audio over a minute, shorter at once)\n");
    fprintf(o, "  --format <f>  text (default) or srt: subtitles, with a Cohere model (-m cohere-nano,\n");
    fprintf(o, "                -m cohere), not with --stream\n");
    fprintf(o, "  -W <secs>     Segment-cutting silence search window ± seconds (default: 3.0)\n");
    fprintf(o, "  --stream      Streaming mode: process in chunks with prefix rollback\n");
    fprintf(o, "  --stream-max-new-tokens <n>  Max generated tokens per stream step (default: 32);\n");
    fprintf(o, "                             a step covering more audio may write 10 per second\n");
    fprintf(o, "  --stream-chunk-sec <secs>  Streaming chunk size in seconds (1..8, default 2)\n");
    fprintf(o, "                             Raise on larger models / slower hardware if per-chunk\n");
    fprintf(o, "                             processing > chunk_sec (display latency grows over time)\n");
    fprintf(o, "  --stream-idle-flush-ms <ms>  With --stdin --stream: when no audio arrives for this\n");
    fprintf(o, "                             long, emit the text still held back (default 800, 0=off)\n");
    fprintf(o, "  --stream-pause-reset-ms <ms>  With --stdin --stream: after a pause this long, start\n");
    fprintf(o, "                             the next speech without the earlier text as context\n");
    fprintf(o, "                             (default 3000, 0=off). A pause is a stall of the input,\n");
    fprintf(o, "                             or with --skip-silence quiet audio\n");
    fprintf(o, "  --speech-gate <p>          With --stream and --language: skip a step when the model\n");
    fprintf(o, "                             would have called its audio no speech with probability\n");
    fprintf(o, "                             >= p, so noise is not written as text (default 0.5, 0=off)\n");
    fprintf(o, "  --stream-json              With --stream: print one JSON object per line,\n");
    fprintf(o, "                             {\"commit\":..., \"tail\":...}: commit is final text to\n");
    fprintf(o, "                             append, tail is the provisional rest and replaces the\n");
    fprintf(o, "                             last one. Resets and recoveries are logged to stderr.\n");
    fprintf(o, "                             On failure the last line is {\"error\":{\"code\":...,\n");
    fprintf(o, "                             \"message\":...}}\n");
    fprintf(o, "  --enc-window-sec <secs>    Encoder attention window in seconds (1..8, default 8)\n");
    fprintf(o, "  --past-text <yes|no|auto>  Reuse previously decoded text as context for the next\n");
    fprintf(o, "                             segment/chunk (continuity bias; auto=yes for --stream)\n");
    fprintf(o, "  --skip-silence             Drop silent spans (offline) / skip silent chunks (stream);\n");
    fprintf(o, "                             on by default with --stdin --stream, off otherwise\n");
    fprintf(o, "  --no-skip-silence          Turn it off for --stdin --stream\n");
    fprintf(o, "  --prompt <text>            System prompt for biasing (example: \"Preserve spelling: CPU, CUDA, PostgreSQL, Redis\")\n");
    fprintf(o, "  --language <lang>          Force the language: a name (Chinese), code (zh)\n");
    fprintf(o, "                             or locale (zh-CN);\n");
    fprintf(o, "                             detected if omitted\n");
    fprintf(o, "  --monitor     Show inline Unicode symbols on stderr (streaming diagnostics)\n");
    fprintf(o, "  --debug       Debug output (per-layer details)\n");
    fprintf(o, "  --silent      No status output (only final transcription on stdout)\n");
    fprintf(o, "                 with -i + --stream, uses non-interactive final refinement\n");
    fprintf(o, "  -h            Short help; --help-all: this list; --version: the version\n");
    fprintf(o, "\nEnvironment: QUICKASR_MODEL (default -m), QUICKASR_MMPROJ (default --mmproj),\n");
    fprintf(o, "QUICKASR_CACHE (where models are downloaded), HF_ENDPOINT (a Hugging Face mirror,\n");
    fprintf(o, "e.g. https://hf-mirror.com)\n");
}

/* On a terminal, a line rewritten in place. The cursor waits at its start, so that
 * what is logged meanwhile (log_over_progress) overwrites it. */
static void show_progress(uint64_t done, uint64_t total, void *userdata) {
    int *percent = (int *)userdata;
    int p = (int)(done * 100.0 / total);
    if (p == *percent) return;
    *percent = p;
    fprintf(stderr, "  %3d%%  %.2f of %.2f GB%s", p, done / 1e9, total / 1e9, done == total ? "\n" : "\r");
    fflush(stderr);
}

static void log_over_progress(const char *line, void *userdata) {
    (void)userdata;
    fprintf(stderr, "%-30s\n", line);
}

/* The directory of the model -m names, downloaded on first use. */
static int find_model(const char *spec, int verbose, char *out, size_t cap) {
#ifdef _WIN32
    int tty = _isatty(_fileno(stderr));
#else
    int tty = isatty(fileno(stderr));
#endif
    int percent = -1;
    tty = tty && verbose;
    qa_download_t d = {verbose, NULL, tty ? show_progress : NULL, &percent, 0};
    if (tty) qa_set_log_callback(log_over_progress, NULL);
    int rc = qa_model_dir(spec, &d, out, cap);
    if (tty) qa_set_log_callback(NULL, NULL);
    return rc;
}

/* quickasr models */
static void print_models(void) {
    qa_model_info_t m;
    for (int i = 0; qa_model_info(i, &m); i++) {
        if (i == 0) {
            int n = (int)strlen(m.path);
            while (n > 0 && m.path[n - 1] != '/' && m.path[n - 1] != '\\') n--;
            printf("Models for -m (downloaded on first use to %.*s):\n", n > 1 ? n - 1 : 40,
                   n > 1 ? m.path : "(no cache directory: set QUICKASR_CACHE)");
        }
        char name[64];
        snprintf(name, sizeof(name), "%s (%.*s)", m.name, (int)strcspn(m.aliases, " "), m.aliases);
        printf("  %-48s %3.1f GB  %-10s  %s%s\n", name, m.bytes / 1e9, m.downloaded ? "downloaded" : "-",
               m.note, m.is_default ? " [default]" : "");
    }
    printf("The first four are 8-bit (GGUF Q8_0): as accurate as the original weights, less memory.\n"
           "-m also takes a model directory or .gguf file: any Qwen3-ASR or Cohere Transcribe 2\n"
           "download.\n"
           "Cohere models: Arabic, Chinese, Dutch, English, French, German, Greek, Italian,\n"
           "Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese; no --prompt.\n");
}

/* quickasr download [model...] [--silent] */
static int download_main(int argc, char **argv, const char *prog) {
    const char *names[32];
    int n = 0, verbose = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--silent") == 0) {
            verbose = 0;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s download [model...] [--silent]\n"
                   "Download models (default: " QA_DEFAULT_MODEL ") and print their directories.\n"
                   "Models: %s\n", prog, qa_model_names());
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "Unknown option: %s (%s download -h)\n", argv[i], prog);
            return 1;
        } else if (n < 32) {
            names[n++] = argv[i];
        }
    }
    if (n == 0) names[n++] = NULL;
    for (int i = 0; i < n; i++) {
        char dir[4096];
        if (find_model(names[i], verbose, dir, sizeof(dir)) != 0) return 1;
        printf("%s\n", dir);
    }
    return 0;
}

#ifdef _WIN32
/* The command line in UTF-8: main's argv is in the ANSI code page. */
static char **utf8_args(int *argc, char **argv) {
    int n = 0;
    wchar_t **w = CommandLineToArgvW(GetCommandLineW(), &n);
    char **a = w ? (char **)calloc((size_t)n + 1, sizeof(char *)) : NULL;
    for (int i = 0; a && i < n; i++) {
        int len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, NULL, 0, NULL, NULL);
        a[i] = len > 0 ? (char *)malloc((size_t)len) : NULL;
        if (!a[i]) return argv;
        WideCharToMultiByte(CP_UTF8, 0, w[i], -1, a[i], len, NULL, NULL);
    }
    if (!a) return argv;
    *argc = n;
    return a;
}
#endif

#ifdef QUICKASR_CLI_IN_LIB   /* npm and Python packages: called by cli/launcher.c */
#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
int quickasr_cli_main(int argc, char **argv) {
#else
int main(int argc, char **argv) {
#endif
#ifdef _WIN32
    /* Transcripts are UTF-8, and so are the paths the library takes */
    SetConsoleOutputCP(CP_UTF8);
    argv = utf8_args(&argc, argv);
#endif
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], "--stream-json") == 0) json_errors = 1;

    char missing[160];
    if (qa_cpu_missing(missing, sizeof(missing)))
        return error("unsupported_cpu", "this CPU lacks %s, which this build of quickasr needs", missing);

    if (argc > 1 && strcmp(argv[1], "download") == 0)
        return download_main(argc - 1, argv + 1, argv[0]);
    if (argc > 1 && strcmp(argv[1], "models") == 0) {
        print_models();
        return 0;
    }
    if (argc == 1) {
        usage_short(stderr, argv[0]);
        return 1;
    }

    const char *model_dir = NULL;
    const char *model_spec = NULL;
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
    int warmup = 0;
    int emit_tokens = 1;
    int srt = 0, n_cues = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_spec = argv[++i];
        } else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) {
            qa_gguf_set_mmproj(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            if (input_wav) {
                return error("usage", "one input file at a time (got %s and %s)", input_wav, argv[i + 1]);
            }
            input_wav = argv[++i];
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-S") == 0 && i + 1 < argc) {
            char *end;
            segment_sec = strtof(argv[++i], &end);
            if (end == argv[i] || *end || !(segment_sec >= 0.0f)) {
                return error("usage", "-S must be 0 (automatic) or a number of seconds, got '%s'; for no segments "
                             "give more than the length of the recording, e.g. -S 3600", argv[i]);
            }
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
                return error("usage", "--stream-pause-reset-ms must be >= 0");
            }
        } else if (strcmp(argv[i], "--stream-idle-flush-ms") == 0 && i + 1 < argc) {
            stream_idle_flush_ms = atoi(argv[++i]);
            if (stream_idle_flush_ms < 0) {
                return error("usage", "--stream-idle-flush-ms must be >= 0");
            }
        } else if (strcmp(argv[i], "--speech-gate") == 0 && i + 1 < argc) {
            speech_gate = (float)atof(argv[++i]);
            if (speech_gate < 0.0f || speech_gate > 1.0f) {
                return error("usage", "--speech-gate must be in [0, 1]");
            }
        } else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            const char *format = argv[++i];
            srt = strcmp(format, "srt") == 0;
            if (!srt && strcmp(format, "text") != 0) {
                return error("usage", "--format must be text or srt, got '%s'", format);
            }
        } else if (strcmp(argv[i], "--stream-json") == 0) {
            stream_json = 1;
        } else if (strcmp(argv[i], "--enc-window-sec") == 0 && i + 1 < argc) {
            enc_window_sec = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--past-text") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (parse_past_text_mode(mode, &past_text_conditioning_mode) != 0) {
                return error("usage", "--past-text must be one of yes|no|auto, got '%s'", mode);
            }
        } else if (strcmp(argv[i], "--past-text") == 0) {
            return error("usage", "--past-text requires an argument: yes|no|auto");
        } else if (strcmp(argv[i], "--skip-silence") == 0) {
            skip_silence = 1;
        } else if (strcmp(argv[i], "--no-skip-silence") == 0) {
            skip_silence = 0;
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            qwen_device = argv[++i];
        } else if (strcmp(argv[i], "--warmup") == 0) {   /* for apps, not in the help: docs/usage.md */
            warmup = 1;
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
        } else if (strcmp(argv[i], "--stdin") == 0 || strcmp(argv[i], "-") == 0) {
            use_stdin = 1;
        } else if (strcmp(argv[i], "--monitor") == 0) {
            qwen_monitor = 1;
        } else if (strcmp(argv[i], "--debug") == 0) {
            verbosity = 2;
        } else if (strcmp(argv[i], "--silent") == 0) {
            verbosity = 0;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage_short(stdout, argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--version") == 0) {
            printf("quickasr %s\n", QUICKASR_VERSION_STR);
            return 0;
        } else if (strcmp(argv[i], "--help-all") == 0) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-') {
            if (input_wav) {
                return error("usage", "one input file at a time (got %s and %s)", input_wav, argv[i]);
            }
            input_wav = argv[i];
        } else {
            int takes_value = i + 1 >= argc;
            return error("usage", "%s %s (%s -h for help)", argv[i],
                    takes_value ? "needs a value, or is unknown" : "is not an option", argv[0]);
        }
    }

    if (list_devices) {
        qwen_verbose = verbosity;
        qwen_set_threads(n_threads > 0 ? n_threads : qwen_get_num_cpus());
        return qwen_list_devices(stdout, list_devices == 2) == 0 ? 0 : 1;
    }
    if (warmup) {
        qwen_verbose = verbosity;
        if ((!model_dir && !model_spec) || strcasecmp(qwen_device, "cpu") == 0)
            return qwen_warmup_device() == 0 ? 0 : 1;
        char path[4096];
        if (!model_dir) {
            if (find_model(model_spec, verbosity >= 1, path, sizeof(path)) != 0) return 1;
            model_dir = path;
        }
        qwen_set_threads(n_threads > 0 ? n_threads : qwen_get_num_cpus());
        return qa_warmup_model(model_dir) == 0 ? 0 : 1;
    }
    if (!input_wav && !use_stdin) {
        return error("usage", "no audio: give a file (%s <file>) or --stdin (%s -h for help)",
                argv[0], argv[0]);
    }
    if (model_dir && model_spec) {
        return error("usage", "-d and -m both name the model; give one");
    }
    if (enc_window_sec >= 0 && (enc_window_sec < 1.0f || enc_window_sec > 8.0f)) {
        return error("usage", "--enc-window-sec must be in [1, 8], got %.3f", enc_window_sec);
    }
    if (stream_chunk_sec >= 0 && (stream_chunk_sec < 1.0f || stream_chunk_sec > 8.0f)) {
        return error("usage", "--stream-chunk-sec must be in [1, 8], got %.3f", stream_chunk_sec);
    }
    if (stream_json && !stream_mode) {
        return error("usage", "--stream-json requires --stream");
    }
    if (srt && stream_mode) {
        return error("usage", "--format srt does not work with --stream");
    }
    const char *model_name = model_dir ? NULL : qa_model_name(model_spec);
    if (srt && model_name && strncmp(model_name, "qwen", 4) == 0) {   /* before it is downloaded */
        return error("usage", SRT_NEEDS_COHERE);
    }
    if (stream_max_new_tokens == 0 || stream_max_new_tokens < -1) {
        return error("usage", "--stream-max-new-tokens must be > 0");
    }
    if (input_wav && use_stdin) {
        return error("usage", "a file and --stdin are mutually exclusive");
    }

    qwen_verbose = verbosity;
    emit_tokens = (verbosity > 0);

    /* The audio first: a file we cannot read should not cost a model download */
    float *file_samples = NULL;
    int file_n = 0;
    if (input_wav) {
        file_samples = load_audio(input_wav, &file_n);
        if (!file_samples) return logged_error("bad_audio");
    }

    /* -d, else -m / $QUICKASR_MODEL / the default, downloaded on first use */
    char model_path[4096];
    if (!model_dir) {
        int rc = find_model(model_spec, verbosity >= 1, model_path, sizeof(model_path));
        if (rc != 0) {
            free(file_samples);
            return logged_error(rc == QA_MODEL_UNKNOWN ? "unknown_model" : "download_failed");
        }
        model_dir = model_path;
    }

    /* Initialize thread pool */
    if (n_threads <= 0) n_threads = qwen_get_num_cpus();
    qwen_set_threads(n_threads);

    /* Load model */
    qa_log_clear_last();
    qwen_ctx_t *ctx = qa_load(model_dir);
    if (!ctx) {
        fprintf(stderr, "Failed to load model from %s%s\n", model_dir, strcasecmp(qwen_device, "cpu") == 0 ? "" :
                " (--list-devices lists the devices; --device cpu does without the GPU)");
        if (!qa_no_device) return logged_error("load_failed");
        char message[256];
        snprintf(message, sizeof(message), "no device named %s", qwen_device);
        return json_error("no_device", message);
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
        qwen_free(ctx);
        return error("failed", "cannot set the --prompt text");
    }
    if (force_language && qwen_set_force_language(ctx, force_language) != 0) {
        char supported[640];
        qa_supported_languages(ctx, 1, supported, sizeof(supported));
        int rc = error("unsupported_language", "unsupported language for --language: %s; supported: %s",
                       force_language, supported);
        qwen_free(ctx);
        return rc;
    }

    /* Stream tokens to stdout only in non-silent mode.
     * In silent mode we print the final string returned by the API. */
    if (stream_json) {
        qwen_set_token_callback(ctx, NULL, NULL);
        qwen_set_stream_update_callback(ctx, stream_update_json, NULL);
        ctx->stream_log = (verbosity >= 1);
    } else if (srt) {
        qwen_set_token_callback(ctx, NULL, NULL);
        if (qa_set_cue_callback(ctx, srt_cue, &n_cues) != 0) {
            int rc = error("usage", ctx->cohere ? "--format srt needs the model's CTC head, which this file lacks" : SRT_NEEDS_COHERE);
            free(file_samples);
            qwen_free(ctx);
            return rc;
        }
    } else if (emit_tokens) qwen_set_token_callback(ctx, stream_token, NULL);
    else qwen_set_token_callback(ctx, NULL, NULL);

    /* Transcribe */
    char *text = NULL;
    int no_audio = 0;
    qwen_live_audio_t *live = NULL;
    qa_log_clear_last();
    if (stream_mode && use_stdin) {
        /* Live incremental streaming from stdin */
        live = live_stdin_start();
        no_audio = !live;
        if (live) text = qwen_transcribe_stream_live(ctx, live);
    } else if (stream_mode) {
        /* File-based streaming: load audio fully, then stream-transcribe */
        text = qwen_transcribe_stream(ctx, file_samples, file_n);
    } else if (use_stdin) {
        file_samples = read_stdin_audio(&file_n);
        no_audio = !file_samples;
        if (file_samples) text = qwen_transcribe_audio(ctx, file_samples, file_n);
    } else {
        text = qwen_transcribe_audio(ctx, file_samples, file_n);
    }
    free(file_samples);
    file_samples = NULL;

    if (!text || qa_gpu_failed(ctx)) {
        fprintf(stderr, "Transcription failed\n");
        if (no_audio) logged_error("bad_audio");
        else if (qa_gpu_failed(ctx)) json_error("gpu_failed", "GPU computation failed (out of GPU memory?); use the CPU");
        else logged_error("failed");
        fflush(stdout);
        /* Without waiting for the reader of stdin, which goes on until the other side
         * closes it: that side waits for text, or for us to exit */
        if (live) _exit(1);
        free(text);
        qwen_free(ctx);
        return 1;
    }
    if (live) live_stdin_free(live);
    if (stream_json || srt) { /* everything was already printed */ }
    else if (emit_tokens) {
        printf("\n");
        fflush(stdout);   /* before the summary on stderr */
    }
    else printf("%s\n", text);
    free(text);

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

QA_ANY_CPU_END
