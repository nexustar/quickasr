# C API (libquickasr)

`quickasr.h` is the public C API: load a model, transcribe audio offline, or stream
it live. It is the base for the language bindings (Node, Python, Go, Rust). Handles are
opaque and option structs carry their size, so programs keep working with newer
libraries of the same `QUICKASR_API_VERSION`.

The `qwen_*` functions in `qwen_asr.h` are internal; they change without notice.

## Building

```bash
make lib          # libquickasr.a + libquickasr.dylib/.so/quickasr.dll (and the CLI), BLAS backend
make gpu-lib      # the same with --device gpu (Metal on macOS, Vulkan elsewhere)
make install PREFIX=/usr/local   # quickasr.h, the libraries built last, lib/pkgconfig/quickasr.pc
```

The GPU backend is part of the library; on Linux and Windows it opens the system's Vulkan loader
at run time, and without one the library runs on the CPU.

Or take `libquickasr-<version>-<platform>` from the
[GitHub releases](https://github.com/nexustar/quickasr/releases): the header, the shared library and a
`quickasr.pc` that works wherever it is unpacked (`PKG_CONFIG_PATH=<dir>/lib/pkgconfig`). The macOS
and Linux archives also have the static library; the Windows one does not.

The libraries define only the `quickasr_*` functions, with one exception: the static library that
`make` builds on Windows also exposes the internal functions of quickasr and ggml, so a program
cannot link another ggml next to it. A static link also needs the system libraries listed in
`quickasr.pc` (`Libs.private`):

```bash
cc app.c $(pkg-config --cflags quickasr) -lquickasr                  # shared
cc app.c $(pkg-config --cflags --static --libs quickasr) -static ... # static
```

On Windows, define `QUICKASR_STATIC` when linking the static library (the header
otherwise declares the functions `dllimport`). On macOS, name `libquickasr.a` by path
for a static link: with the dylib in the same directory, `-lquickasr` takes the dylib.

`make examples` builds `examples/c/transcribe.c`; `make sdk-test MODEL=<dir>` runs the
API checks in `tests/sdk_test.c`.

## Offline

```c
#include "quickasr.h"

float *audio; size_t n;
quickasr_read_wav("audio.wav", &audio, &n);           /* any rate/channels -> 16 kHz mono */

quickasr_find_params f;                                /* or your own model directory */
quickasr_find_params_init(&f, sizeof f);
f.download = 1;
char *path;
quickasr_model *model;
if (quickasr_find_model("qwen3-asr-0.6b", &f, &path) != QUICKASR_OK ||
    quickasr_model_load(path, NULL, &model) != QUICKASR_OK) {
    fprintf(stderr, "%s\n", quickasr_last_error());
    return 1;
}
quickasr_free(path);

quickasr_transcribe_params p;
quickasr_transcribe_params_init(&p, sizeof p);
p.language = "English";                                /* optional */

char *text;
quickasr_transcribe(model, audio, n, &p, &text);
puts(text);
quickasr_free(text);
quickasr_free(audio);
quickasr_model_free(model);
```

`quickasr_transcribe_s16` takes signed 16-bit samples.

## Finding models

`quickasr_find_model(name, params, &path)` takes what the CLI's `-m` takes and gives the
path for `quickasr_model_load`, in the cache the CLI uses (`QUICKASR_CACHE` moves it).
A model not downloaded is `QUICKASR_ERR_NOT_FOUND`; with `params.download` it is fetched
first, with `curl`, which blocks for minutes. Setting `*params.cancel` from another
thread stops that, and the next call resumes it. `params.progress` is called with the
bytes so far and in all, a few times a second, on the calling thread.
`quickasr_list_models(&json)` lists the names, with sizes, paths and what is downloaded.
A download is checked against the SHA-256 of the file this version expects
([usage.md](usage.md#models-and-input)); one that differs is `QUICKASR_ERR_IO`.

Nothing else downloads: `quickasr_model_load` takes a path, of a model directory or a
`.gguf` file (its mmproj file is the one beside it, or `params.mmproj`).

## Streaming

Push audio (mono, float or int16) as it arrives; read updates with
`quickasr_stream_next`. Decoding runs on a thread of the stream, so pushing never
waits, and no callback crosses into the caller: a binding reads updates from
whatever thread suits it.

```c
quickasr_stream *s;
quickasr_stream_start(model, NULL, &s);                /* NULL: default options */

/* audio thread */
quickasr_stream_push_s16(s, pcm, n_samples);
...
quickasr_stream_finish(s);                             /* end of input */

/* reader thread */
const char *commit, *tail;
int rc;
while ((rc = quickasr_stream_next(s, -1, &commit, &tail)) == QUICKASR_OK) {
    append_final(commit);     /* new final text, never revised */
    show_provisional(tail);   /* replaces the previous tail */
}
/* rc == QUICKASR_END, or QUICKASR_ERR_FAILED (quickasr_last_error says why) */
quickasr_stream_free(s);
```

An update is the same pair as a `--stream-json` line. Updates not read yet are merged
(commits joined, latest tail), so a slow reader loses nothing. `timeout_ms` 0 polls,
a positive value waits at most that long (`QUICKASR_TIMEOUT`).

The stream behaves like `--stdin --stream`: silence skipping on, idle flush after
800 ms without audio, pause reset after 3 s, speech gate 0.5 with a language. Each
is an option in `quickasr_stream_params`. `quickasr_stream_cancel` stops after the
step in progress, dropping text not committed yet.

## Sample rate

The models hear 16 kHz mono. Audio of another rate, such as a microphone's 48 kHz, needs
its rate in `sample_rate` of `quickasr_transcribe_params` or `quickasr_stream_params`
(4000..384000), and is then resampled; the library cannot tell a wrong rate, only the text
suffers. `quickasr_read_wav` and `quickasr_decode_wav` already return 16 kHz.

## Concurrency

A model runs one transcription or stream at a time, and a second one fails with
`QUICKASR_ERR_BUSY`. To run several, on one copy of the weights, say how many when loading:

```c
quickasr_model_params mp;
quickasr_model_params_init(&mp, sizeof mp);
mp.max_concurrent = 4;                                 /* 1..64, default 1 */
quickasr_model_load(path, &mp, &model);
```

Then up to four threads may be in `quickasr_transcribe`, or four streams be open, or a mix. One
more is `QUICKASR_ERR_BUSY`: nothing is queued. Each has its own language, prompt and cancel, and
gives the text it would give alone. In the bindings: `maxConcurrent` (Node), `max_concurrent`
(Python, Rust), `MaxConcurrent` (Go).

- They share the CPU threads (`quickasr_set_threads`) and the GPU, so each gets slower
  as more run; what several gain in all is in [performance.md](performance.md#several-at-once). A live
  stream falls behind once the sum of the *busy* shares there nears 100%.
- Each beyond the first has buffers and a KV cache of its own, made when that many first
  run and kept until the model is freed. If the memory for it is not there, the call
  fails with `QUICKASR_ERR_NOMEM` and the others go on.
- Different models run beside each other, and a model can load meanwhile.
- `quickasr_model_cancel` stops all of them, `quickasr_model_stats` is about the one that
  ended last.

## Cancelling

`quickasr_transcribe_params.cancel` points to an `int` of the caller's that stops this one
call when another thread sets it nonzero (atomically), also if it has not started yet:
it returns `QUICKASR_ERR_CANCELLED`. The bindings use it for `AbortSignal`, `context`
and `CancelToken`.

`quickasr_model_cancel(model)`, from any thread, stops what runs on the model:
`quickasr_transcribe` returns `QUICKASR_ERR_CANCELLED`, a stream ends as with
`quickasr_stream_cancel`. It does nothing when nothing runs, so a call about to start is
missed. Either takes effect within one encoder layer, decoder layer
or decoder step: 0.3 s at most for 3 min of audio on the CPU (the mel spectrogram,
done first, cannot be stopped).

## Logging

The library reports to stderr: errors, and with `quickasr_set_log_level(1)` or `(2)`
info and debug detail. `quickasr_set_log_callback(fn, userdata)` sends it to `fn`
instead, one line at a time without the newline. Calls come from library threads,
never two at once; `fn` must not call into the library. A failing call's
`quickasr_last_error()` includes the last line the library logged about it
(`cannot load a model from x: qa_load: cannot open safetensors in x`). In the bindings:
`setLogCallback` (Node), `set_log_callback` (Python, Rust), `SetLogCallback` (Go).

## Device

`quickasr_model_params.device` is `"cpu"`, `"gpu"` or a name from `quickasr_list_devices`.
Without one it is the CLI's default: the GPU on Apple silicon in a GPU build, else the CPU.
`quickasr_model_device` tells which of the two a model runs on.

## Languages

The `language` options take a code (`zh`), a locale that starts with one (`zh-CN`,
`en_US`, `zh-Hant-TW`: the region and script are ignored) or an English name (`Chinese`), in any case;
`NULL` lets the model detect it (so do `""` and `"auto"`). `quickasr_model_languages` gives the codes a model takes,
comma-separated and nothing else (`zh,en,yue,...`): Qwen3-ASR has 30, Cohere 14. For a
language menu, split it and show `quickasr_language_name(code)`; store the code.
`quickasr_language_code` gives the code of either form (`" chinese "` → `zh`), both return
`NULL` for what is no language of any model. A language the model lacks fails with
`QUICKASR_ERR_UNSUPPORTED`. In the bindings: `model.languages` with `languageName` /
`languageCode` (Node), `language_name` / `language_code` (Python, Rust), `LanguageName` /
`LanguageCode` (Go). The table is `src/quickasr_lang.c`.

## CPU requirements

The library uses the instructions it was built for (`-march`): the released ones need AVX2 and
FMA (x86-64-v3) or ARMv8.2, a `make` build those of the machine that built it. On a CPU
that lacks them, loading a model, finding one and the other calls that need no model fail with
`QUICKASR_ERR_UNSUPPORTED`, and `quickasr_last_error` names what is missing.

## GPU failures

If a GPU computation fails (out of GPU memory, usually), the call fails with
`QUICKASR_ERR_FAILED`, and so does every later call on that model, at once: its GPU
state cannot be trusted. What else runs on the model at that moment goes on. Free the
model and load it again, or load it on the CPU. The process goes on; other models are not affected. `QUICKASR_GPU_FAIL_AT=n` (debug) makes
the n-th GPU computation of the process fail, to test this path.

## Exiting

A process may exit with models loaded and a stream running, on the GPU too: nothing
needs to be freed first.

## Rules

- **A stream keeps its place** among the model's `max_concurrent` calls until
  `quickasr_stream_next` returns `QUICKASR_END` or `QUICKASR_ERR_FAILED`, or until it is
  freed. `finish` and `cancel` only ask it to end: the next one can start after that, not
  right after them.
- **Threads.** All functions on one stream may be called from different threads,
  except `quickasr_stream_free`; `next` has one reader at a time.
  `quickasr_transcribe` blocks; bindings call it off their main thread.
- **Options.** Call `*_params_init(&p, sizeof p)` first; it sets the defaults and
  `struct_size`. `NULL` options mean the defaults.
- **Memory.** Free what the library returns with `quickasr_free`; strings from
  `stream_next` and `stream_text` belong to the stream.
- **Paths** are UTF-8, on Windows too.
- **Errors.** Negative `quickasr_status`; `quickasr_last_error()` has the message
  (per thread).
