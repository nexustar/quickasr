/*
 * quickasr.h - public C API of quickasr (libquickasr)
 *
 * Load a model, transcribe audio offline, or stream it live. Handles are
 * opaque and option structs carry their own size, so a program built
 * against this header keeps working with a newer library of the same
 * QUICKASR_API_VERSION.
 *
 * Audio is mono: float samples in [-1, 1] or signed 16-bit, 16 kHz unless
 * sample_rate says otherwise (the models hear 16 kHz: it is resampled).
 * quickasr_read_wav / quickasr_decode_wav convert WAV files.
 *
 * Threads
 *   A model runs up to max_concurrent transcriptions and streams (of
 *   quickasr_model_params; default 1) at the same time, on one copy of its
 *   weights; a call beyond that fails with QUICKASR_ERR_BUSY. Models do
 *   not limit each other. All of them share the CPU threads
 *   (quickasr_set_threads). The functions of one stream may be
 *   called from different threads (push from an audio thread, next from
 *   a reader thread), all but quickasr_stream_free.
 *
 * Errors
 *   Functions returning int give QUICKASR_OK (0), or a negative
 *   quickasr_status; quickasr_last_error() then describes the failure,
 *   for the calling thread. The library's own messages go to stderr, or to
 *   a callback (quickasr_set_log_callback); quickasr_set_log_level sets how
 *   many.
 *
 * GPU
 *   If a GPU computation fails (out of GPU memory, say), the call fails
 *   with QUICKASR_ERR_FAILED and so does every later one on that model:
 *   free it and load it again, or load it on the CPU.
 *
 * Strings are UTF-8, paths too, also on Windows. Strings the library allocates for the caller are
 * released with quickasr_free().
 */
#ifndef QUICKASR_H
#define QUICKASR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(QUICKASR_STATIC)
#  define QUICKASR_API
#elif defined(_WIN32)
#  ifdef QUICKASR_BUILD
#    define QUICKASR_API __declspec(dllexport)
#  else
#    define QUICKASR_API __declspec(dllimport)
#  endif
#else
#  define QUICKASR_API __attribute__((visibility("default")))
#endif

/* Bumped on incompatible changes. Fields are only ever appended to the
 * option structs, and new functions added, within one version. */
#define QUICKASR_API_VERSION 1

typedef enum {
    QUICKASR_OK = 0,
    QUICKASR_TIMEOUT = 1,            /* stream_next: no update within the timeout */
    QUICKASR_END = 2,                /* stream_next: the stream is over, every update was read */

    QUICKASR_ERR_INVALID = -1,       /* bad argument or option value */
    QUICKASR_ERR_UNSUPPORTED = -2,   /* not supported by this model or build (language, prompt, device),
                                        or the CPU lacks instructions the build needs */
    QUICKASR_ERR_LOAD = -3,          /* the model could not be loaded */
    QUICKASR_ERR_BUSY = -4,          /* the model runs max_concurrent calls already; set_threads: something runs */
    QUICKASR_ERR_STATE = -5,         /* not in this state (audio pushed after finish, ...) */
    QUICKASR_ERR_NOMEM = -6,
    QUICKASR_ERR_FAILED = -7,        /* inference failed */
    QUICKASR_ERR_IO = -8,            /* a file could not be read or decoded */
    QUICKASR_ERR_CANCELLED = -9,     /* quickasr_model_cancel or a cancel flag stopped it */
    QUICKASR_ERR_NOT_FOUND = -10     /* find_model: the model is not downloaded */
} quickasr_status;

typedef struct quickasr_model quickasr_model;
typedef struct quickasr_stream quickasr_stream;

/* ========================================================================
 * Library
 * ======================================================================== */

/* Library version, e.g. "0.6.0" (git describe for local builds). */
QUICKASR_API const char *quickasr_version(void);

/* QUICKASR_API_VERSION the library was built with. */
QUICKASR_API int quickasr_api_version(void);

/* Message of the last failed call on this thread ("" if none). */
QUICKASR_API const char *quickasr_last_error(void);

/* Name of a status code ("QUICKASR_ERR_BUSY"). */
QUICKASR_API const char *quickasr_status_name(int status);

/* Free a string or buffer the library returned. NULL is fine. */
QUICKASR_API void quickasr_free(void *p);

/* How much the library reports: 0 errors only (default), 1 info, 2 debug. */
QUICKASR_API void quickasr_set_log_level(int level);

/* Send the library's messages to fn instead of stderr, one line at a time
 * (no newline). Calls come from library threads, never two at once; fn
 * must not call quickasr functions. NULL: stderr again. */
typedef void (*quickasr_log_fn)(const char *line, void *userdata);
QUICKASR_API void quickasr_set_log_callback(quickasr_log_fn fn, void *userdata);

/* Threads used for inference, for the whole process; 0 = one per
 * performance core (default). Not while an inference runs or a model loads (BUSY). */
QUICKASR_API int quickasr_set_threads(int n_threads);

/* Devices a model can load on, as a JSON array of
 * {"name","description","type":"cpu"|"gpu"|"igpu",...}; GPUs only in a
 * GPU build. *out_json is freed with quickasr_free. */
QUICKASR_API int quickasr_list_devices(char **out_json);

/* ========================================================================
 * Audio helpers
 * ======================================================================== */

/* Read a WAV file (integer or float PCM, any rate and channel count) as 16 kHz mono
 * float. *out_samples is freed with quickasr_free. */
QUICKASR_API int quickasr_read_wav(const char *path, float **out_samples, size_t *out_n_samples);

/* The same for a WAV file already in memory. */
QUICKASR_API int quickasr_decode_wav(const void *data, size_t size,
                                     float **out_samples, size_t *out_n_samples);

/* ========================================================================
 * Model
 * ======================================================================== */

/* Bytes of the model on disk so far, and in all; on the thread that called
 * quickasr_find_model, a few times a second. done == total only at the end. */
typedef void (*quickasr_progress_fn)(uint64_t done, uint64_t total, void *userdata);

typedef struct {
    uint32_t struct_size;    /* sizeof(quickasr_find_params), set by _init */
    int download;            /* download the model if it is missing, 0/1 (default 0) */
    const int *cancel;       /* NULL, or a flag another thread sets nonzero to stop
                                the download (QUICKASR_ERR_CANCELLED); a later one
                                resumes it */
    quickasr_progress_fn progress;   /* NULL, or called while it downloads */
    void *userdata;          /* for progress */
} quickasr_find_params;

QUICKASR_API void quickasr_find_params_init(quickasr_find_params *p, size_t struct_size);

/* Where a model is, for quickasr_model_load: name is one the CLI's -m takes
 * ("qwen3-asr-0.6b", "qwen", "cohere-nano", ... `quickasr models` lists them), kept in the
 * same cache; NULL or "" is the default model, and an existing directory or
 * .gguf file is returned as it is. Not downloaded: QUICKASR_ERR_NOT_FOUND, or,
 * with params->download, it is fetched with curl (gigabytes: blocks for
 * minutes). Runs beside an inference.
 * *out_path is freed with quickasr_free. */
QUICKASR_API int quickasr_find_model(const char *name, const quickasr_find_params *params,
                                     char **out_path);

/* The models quickasr_find_model knows by name, as a JSON array of {"name",
 * "aliases":[...],"description","bytes","downloaded","path","default"}; path is
 * where the model is or would be. *out_json is freed with quickasr_free. */
QUICKASR_API int quickasr_list_models(char **out_json);

typedef struct {
    uint32_t struct_size;    /* sizeof(quickasr_model_params), set by _init */
    const char *device;      /* "cpu", "gpu" (falls back to the CPU without one),
                                or a device name from quickasr_list_devices;
                                NULL (default): "gpu" on Apple silicon in a GPU
                                build, else "cpu" */
    float enc_window_sec;    /* Qwen encoder attention window, 1..8 s (default 8) */
    const char *mmproj;      /* GGUF models: the mmproj file; NULL = $QUICKASR_MMPROJ,
                                else the one beside the model */
    int max_concurrent;      /* transcriptions and streams that may run on the model at the
                                same time, 1..64 (default 1). Each beyond the first takes
                                memory of its own when first needed, kept until the model is
                                freed: a fraction of the weights', which they share */
} quickasr_model_params;

QUICKASR_API void quickasr_model_params_init(quickasr_model_params *p, size_t struct_size);

/* Load a model directory (Qwen3-ASR 0.6B / 1.7B, their int8 copies, or
 * Cohere Transcribe 2), or the .gguf file of a model. params may be NULL for
 * the defaults. */
QUICKASR_API int quickasr_model_load(const char *model_dir, const quickasr_model_params *params,
                                     quickasr_model **out_model);

/* Free a model. Its streams still running are cancelled first; the stream
 * handles themselves must still be freed. No quickasr_transcribe may run on it. */
QUICKASR_API void quickasr_model_free(quickasr_model *model);

/* Stop all that runs on the model, from another thread: quickasr_transcribe
 * then returns QUICKASR_ERR_CANCELLED, a stream ends as with
 * quickasr_stream_cancel. Takes effect after the step in progress. Nothing
 * happens if nothing runs: to stop a call that may not have started yet, use
 * the cancel flag of quickasr_transcribe_params. */
QUICKASR_API int quickasr_model_cancel(quickasr_model *model);

/* "qwen3-asr-0.6b", "qwen3-asr-1.7b" or "cohere-transcribe-2". */
QUICKASR_API const char *quickasr_model_name(const quickasr_model *model);

/* "cpu" or "gpu": where the model actually runs. */
QUICKASR_API const char *quickasr_model_device(const quickasr_model *model);

/* The languages the model's `language` options accept: their codes, comma-separated
 * and nothing else ("zh,en,yue,..."). Valid until the model is freed. */
QUICKASR_API const char *quickasr_model_languages(const quickasr_model *model);

/* English name ("Chinese") and code ("zh") of a language, given as either or as a
 * locale ("zh-CN", "en_US": its first part counts), in any case: the name to show for
 * a code of quickasr_model_languages(), and the code of what a user typed or the
 * system is set to. NULL if it is no language of any model. */
QUICKASR_API const char *quickasr_language_name(const char *language);
QUICKASR_API const char *quickasr_language_code(const char *language);

typedef struct {
    uint32_t struct_size;    /* set by the caller to sizeof(quickasr_stats) */
    double audio_ms;         /* audio processed */
    double total_ms;         /* inference time (streams: compute only, not waiting) */
    double encode_ms;        /* mel + encoder */
    double decode_ms;        /* decoder prefill + generation */
    int text_tokens;
} quickasr_stats;

/* Stats of the model's transcription or stream that ended last. */
QUICKASR_API int quickasr_model_stats(const quickasr_model *model, quickasr_stats *out_stats);

/* ========================================================================
 * Offline transcription
 * ======================================================================== */

typedef struct {
    uint32_t struct_size;    /* sizeof(quickasr_transcribe_params), set by _init */
    const char *language;    /* NULL = detect; else a code ("zh"), locale ("zh-CN") or
                                English name ("Chinese") of quickasr_model_languages() */
    const char *prompt;      /* context text, Qwen only; NULL = none */
    float segment_sec;       /* > 0 = split into segments of about this long; 0 (default) =
                                audio over a minute in segments of 30 s, shorter at once */
    float search_sec;        /* segment cut search window, +- s (default 3) */
    int past_text;           /* segments: condition on the previous text, 0/1 (default 0) */
    int skip_silence;        /* drop long silent spans first, 0/1 (default 0) */
    const int *cancel;       /* NULL, or a flag another thread sets nonzero (atomically)
                                to stop this call, even before it has started:
                                QUICKASR_ERR_CANCELLED */
    int sample_rate;         /* of the samples, 4000..384000 Hz (default 16000) */
} quickasr_transcribe_params;

QUICKASR_API void quickasr_transcribe_params_init(quickasr_transcribe_params *p, size_t struct_size);

/* Transcribe mono audio. Blocks until done (params->cancel or
 * quickasr_model_cancel stops it). *out_text is freed with quickasr_free. */
QUICKASR_API int quickasr_transcribe(quickasr_model *model, const float *samples, size_t n_samples,
                                     const quickasr_transcribe_params *params, char **out_text);

/* The same for signed 16-bit samples. */
QUICKASR_API int quickasr_transcribe_s16(quickasr_model *model, const int16_t *samples, size_t n_samples,
                                         const quickasr_transcribe_params *params, char **out_text);

/* ========================================================================
 * Streaming
 *
 * Push audio as it arrives and read updates with quickasr_stream_next().
 * Decoding runs on a thread of the stream; pushing never waits for it.
 *
 * An update is (commit, tail): commit is new final text, to append, never
 * revised; tail is the provisional text after all committed text, which
 * replaces the previous tail (and may be ""). Updates not read yet are
 * merged (commits joined, the latest tail), so a slow reader loses
 * nothing.
 *
 * When no audio arrives for idle_flush_ms, what is buffered is decoded and
 * the tail committed; after pause_reset_ms the text context is dropped so
 * the next speech starts fresh. quickasr_stream_finish() ends the input:
 * the rest is decoded and committed, then next() returns QUICKASR_END.
 * ======================================================================== */

typedef struct {
    uint32_t struct_size;    /* sizeof(quickasr_stream_params), set by _init */
    const char *language;    /* NULL = detect, as in quickasr_transcribe_params */
    const char *prompt;      /* Qwen only; NULL = none */
    float chunk_sec;         /* decode step, 1..8 s (default 2) */
    int max_new_tokens;      /* tokens per step (default 32) */
    int skip_silence;        /* skip chunks without speech, 0/1 (default 1) */
    float speech_gate;       /* with a language: skip a step the model reads as no
                                speech with at least this probability; 0 = off
                                (default 0.5) */
    int idle_flush_ms;       /* 0 = off (default 800) */
    int pause_reset_ms;      /* 0 = off (default 3000) */
    int past_text;           /* feed committed text back as context, 0/1 (default 1) */
    int sample_rate;         /* of the audio pushed, 4000..384000 Hz (default 16000) */
} quickasr_stream_params;

QUICKASR_API void quickasr_stream_params_init(quickasr_stream_params *p, size_t struct_size);

/* Start a stream. params may be NULL for the defaults. */
QUICKASR_API int quickasr_stream_start(quickasr_model *model, const quickasr_stream_params *params,
                                       quickasr_stream **out_stream);

/* Append audio. STATE after finish or cancel. */
QUICKASR_API int quickasr_stream_push(quickasr_stream *stream, const float *samples, size_t n_samples);
QUICKASR_API int quickasr_stream_push_s16(quickasr_stream *stream, const int16_t *samples, size_t n_samples);

/* No more audio: decode the rest and end. Returns at once. */
QUICKASR_API int quickasr_stream_finish(quickasr_stream *stream);

/* Stop after the step in progress; text not committed yet is dropped, and
 * next() then returns QUICKASR_END. Returns at once: the stream is over,
 * and another inference can start, once next() returned QUICKASR_END or
 * the stream is freed. */
QUICKASR_API int quickasr_stream_cancel(quickasr_stream *stream);

/* Next update. timeout_ms: -1 waits for one, 0 polls. Returns QUICKASR_OK
 * with *commit and *tail set (valid until the next call or free),
 * QUICKASR_TIMEOUT, QUICKASR_END once the stream is over and every update
 * was read, or QUICKASR_ERR_FAILED if decoding failed. Either pointer
 * argument may be NULL. One reader at a time. */
QUICKASR_API int quickasr_stream_next(quickasr_stream *stream, int timeout_ms,
                                      const char **commit, const char **tail);

/* Whole text of a stream that ended (QUICKASR_END): all commits joined,
 * with outer whitespace trimmed. NULL before, and after a cancel or a
 * failure. Valid until free. */
QUICKASR_API const char *quickasr_stream_text(quickasr_stream *stream);

/* Cancel if still running, wait for the decoding thread, free. */
QUICKASR_API void quickasr_stream_free(quickasr_stream *stream);

#ifdef __cplusplus
}
#endif

#endif /* QUICKASR_H */
