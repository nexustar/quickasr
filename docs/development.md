# Building, Releasing, Testing

## Building

```bash
make blas       # BLAS acceleration (Accelerate on macOS, OpenBLAS on Linux and Windows)
make gpu        # blas plus GPU support (Metal on macOS, Vulkan elsewhere)
make test       # Run regression checks (requires built binary + model files)
make test-stream-cache  # Check stream cache on/off equivalence
make clean      # Clean build artifacts
```

For Linux, install OpenBLAS first:
```bash
# Ubuntu/Debian
sudo apt install libopenblas-dev

# Fedora
sudo dnf install openblas-devel
```

For Windows, build in an [MSYS2](https://www.msys2.org/) UCRT64 shell
(MSVC is not supported):
```bash
pacman -S make mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-openblas
make blas       # produces quickasr.exe
```

`make gpu` needs CMake. It runs `scripts/build-ggml.sh`, which downloads a pinned ggml
release (checksum-verified) into `.ggml/` and builds it; `GGML_SRC=/path/to/ggml` builds a
local checkout instead (apply `scripts/ggml-*.patch` for the platform to it). ggml is linked
statically. On macOS its Metal shaders are compiled at build time and linked into the binary
(`scripts/ggml-metal-embedded-metallib.patch` lets ggml load them from there): compiled
from source at run time, as ggml does by default, the first GPU run took 6-8 s whenever
macOS had no cached copy. This needs the Metal Toolchain
(`xcodebuild -downloadComponent MetalToolchain`); the tensor API kernels of M5 and later
need SDK 26 or later. On Linux and Windows it also needs `patch` and Python (in MSYS2:
`patch mingw-w64-ucrt-x86_64-{cmake,python}`), but no Vulkan SDK: the script downloads the
Vulkan headers, ggml the shader compiler it links in. `scripts/ggml-vulkan-loader.patch` makes ggml
open the system's Vulkan loader at run time instead of linking it, so a machine without a Vulkan
driver still runs, on the CPU.
`scripts/ggml-vulkan-spirv-cache.patch` keeps the SPIR-V that ggml compiles at run time in
`shaders` in the cache directory, or in `GGML_VK_SPIRV_CACHE`.

## CPU check

There is no dispatch at run time: `-march` decides which kernels are compiled in, and the compiler
uses the same instructions anywhere else. `src/quickasr_cpu.c` compares what the build uses with
what the CPU has; the C API and the CLI ask it first and fail with an error instead of SIGILL. What
runs before that (`quickasr_api.c`, `cli/main.c`, the Node addon, ...) is compiled for any x86-64
CPU, between `QA_ANY_CPU_BEGIN` and `QA_ANY_CPU_END`. GCC undefines `__AVX2__` and the
like in between, so nothing there can go by them. OpenBLAS has a constructor, which runs before
any check: the release scripts compile its `driver/others`, which has no kernels, for any CPU too. To see it fail on a Mac with Rosetta, which
has no AVX-512: `make lib CC="clang -arch x86_64" ARCH_FLAGS=-march=x86-64-v4`.

## Prebuilt binary (npm)

Linux x86-64 with AVX2/FMA (Haswell or newer) or Linux arm64 with ARMv8.2
(Cortex-A55/A76 or newer, Asahi Linux), both with glibc >= 2.28, macOS
13.3+ (Apple Silicon or Intel), or Windows x86-64 with AVX2/FMA:
```bash
npm install -g quickasr
quickasr samples/jfk.wav
```

Each platform's binary is in its own package (`@quickasr/darwin-arm64`,
`@quickasr/linux-x64`, ...), an optional dependency of `quickasr`, so npm
downloads only the one for the machine. All but the Intel Mac binary are
`make gpu` builds and support `--device gpu` (Metal on Apple Silicon, Vulkan on
Linux and Windows).

Release binaries are built by `scripts/build-linux.sh` (inside
`manylinux_2_28`; x86-64-v3 or ARMv8.2, OpenBLAS linked statically, `make gpu`
with Vulkan) and
`scripts/build-darwin.sh` (Apple M1 with `make gpu`, or x86-64-v3; Accelerate) and
`scripts/build-windows.sh` (MSYS2 UCRT64; x86-64-v3, OpenBLAS and MinGW
runtime linked statically, `make gpu` with Vulkan). The Makefile
accepts the same overrides for custom builds:
```bash
make blas ARCH_FLAGS=-march=x86-64-v3 OPENBLAS_CFLAGS=-I/opt/openblas/include \
    OPENBLAS_LIBS=/opt/openblas/lib/libopenblas.a
```

Set `version` in `Cargo.toml` before tagging; the npm packages take theirs from
the tag. Pushing a `v*` tag runs `.github/workflows/release.yml`, which builds all
platforms into `bindings/node/platforms/<platform>/`, runs a transcription smoke test on
Linux and Windows (macOS runners are too often unavailable; check the Mac builds
locally with `scripts/build-darwin.sh`), and publishes the platform packages and then `quickasr` to npm. The same
CLI goes, as one static program, to the tag's GitHub release as `quickasr-<version>-<platform>.tar.gz`
(`.zip` on Windows, `scripts/package-cli.sh`); the test job runs that archive's
binary, which downloads its default model like a first use. The C library goes there too, as
`libquickasr-<version>-<platform>` (`scripts/package-lib.sh`), and the test job links the Rust crate
with it. The archives, npm platform packages and wheels carry `LICENSE` and `THIRD-PARTY-LICENSES`, which
`scripts/copy-licenses.sh` puts together from the sources of what is linked in: a new static
dependency goes there too.


## Converting A Model To GGUF

The Q8_0 models are made with llama.cpp's converter and `scripts/llama-cpp-convert.patch`
(made against llama.cpp `868803e`), which keeps Cohere's CTC head and its tokenizer in the
mmproj and leaves out Qwen3-ASR's `lm_head` (the same bytes as the token embeddings, which
the loaders use when there is no `output.weight`). `<src>` is a full download of the
official repository or a fine-tune in that layout:

```bash
git -C llama.cpp apply quickasr/scripts/llama-cpp-convert.patch
# decoder: matrices Q8_0, token embeddings BF16
python llama.cpp/convert_hf_to_gguf.py <src> --outtype bf16 --outfile text-bf16.gguf
llama-quantize --token-embedding-type bf16 text-bf16.gguf <out>/<name>-Q8_0.gguf Q8_0
# encoder: BF16 for Qwen3-ASR, Q8_0 for Cohere
python llama.cpp/convert_hf_to_gguf.py <src> --mmproj --outtype bf16 --outfile <out>/mmproj-<name>-BF16.gguf
python llama.cpp/convert_hf_to_gguf.py <src> --mmproj --outtype q8_0 --outfile <out>/mmproj-<name>-Q8_0.gguf
```

`<out>` then holds the two files quickasr and llama.cpp need. Check it with
`tests/asr_regression.py --binary ./quickasr --model-dir <out>` (Cohere: `--cohere-check-only`).
A model card should name the source model and its revision, state that the weights were
modified, and keep its license.

`src/quickasr_models.c` names the revision (commit) of each repository that `-m` downloads,
and the size and SHA-256 of its files. After an upload, update them there: released versions
keep downloading the revision they name. So never squash or rewrite the history of a
published repository, which would break their downloads.

## Regression Tests

The repository includes `tests/asr_regression.py`, a stdlib-only regression harness.
It scans `samples/**/*.wav` recursively:
- quality regression runs on WAV files that already have a sibling `.txt` reference
- focused checks (segmented conditioning, streaming and its error lines, stream-cache equivalence) use fixed targets

The tests take the original weights from the current directory; to link them there:
```bash
for m in 0.6b 1.7b; do ln -s "$(./quickasr download qwen3-asr-$m-bf16)" qwen3-asr-$m; done
```

Generate references (using the larger model and full-context decode):

```bash
tests/asr_regression.py --generate-missing \
    --binary ./quickasr --model-dir qwen3-asr-1.7b
```

Run regression checks:

```bash
tests/asr_regression.py \
    --binary ./quickasr --model-dir qwen3-asr-1.7b
```

Or run the default regression profile via make:

```bash
make test
```

Streaming cache equivalence regression (cache on vs off):

```bash
tests/asr_regression.py --stream-cache-check-only \
    --binary ./quickasr --stream-cache-model-dir qwen3-asr-0.6b
```

Or via make:

```bash
make test-stream-cache
```

Cohere Transcribe 2 against its reference implementation (no text for silence, word times):

```bash
tests/asr_regression.py --cohere-check-only --binary ./quickasr --model-dir <nano dir>
```

Subtitles, on a Cohere model (format, text, and the start times on `jfk.wav`):

```bash
tests/asr_regression.py --srt-check-only --binary ./quickasr --model-dir <nano dir>
```

Output format:
- Each sample starts with a progress line: `START i/N`.
- Live model text is shown while that sample is transcribed.
- The sample closes with `DONE: OK i/N` (only `OK` is green) or `DONE: FAIL i/N` (status in red).

Example:

```text
[START 1/22] jfk.wav ...
And so, my fellow Americans, ask not what your country can do for you...
[DONE: OK 1/22] jfk.wav | exact 0/108 (0.000) | norm 0/104 (0.000) | 2.6s
```

Per sample, the tool reports two distances:
- `exact`: character-level Levenshtein distance on raw text.
- `norm`: character-level Levenshtein distance after normalization
  (punctuation -> spaces, lowercase, whitespace collapsed).


## C API

`quickasr.h` (`make lib`) is the public, stable C API; see [c-api.md](c-api.md).
The release workflow builds it on every platform (`scripts/build-lib.sh`, called by
`scripts/build-<os>.sh` before the CLI build) and runs `tests/sdk_test` against each
shared library; the library itself is not published. The
`qwen_*` functions of `qwen_asr.h` are internal and change without notice.

`make lib` / `gpu-lib` also build the Node addon of the npm package
(`bindings/node/quickasr_node.c` → `quickasr.node`) when the Node-API headers are found (those
of the `node` on PATH, or `NODE_API_INC`; `scripts/fetch-node-api-headers.sh` gets
them). Test it with `QUICKASR_ADDON=$PWD/quickasr.node QUICKASR_TEST_MODEL=<dir> node
--test bindings/node/test/addon.test.js`. On Windows it takes the `napi_*` functions from the
host process at run time (`bindings/node/quickasr_node_win.c`, generated by
`bindings/node/gen_napi_win.py`), so it needs no `node.lib` and loads in Electron too.

The C library is in `src/`, the CLI in `cli/`. What needs quickasr's own knowledge or state
belongs to the library: inference, the models' names, files and cache. What is generic or for a
person at a terminal belongs to the CLI: options and hints that name them, other audio formats
(`cli/decode.c`: MP3 and FLAC, with the decoders in `cli/vendor/`; `cli/audio.c`: ffmpeg for the rest), the progress line, printed lists. The library API is made for programs,
not for the CLI, which uses internal functions where it needs more (`--warmup`, `--monitor`, text
while it decodes a file).

The Go package (`quickasr.go`, module at
the repository root) forwards to `src/engine.go`: cgo compiles only the C files of its own
package's directory. The Rust crate (`Cargo.toml` at the root, so that a packaged crate
includes `src/`; code in `bindings/rust`) builds them with `cc`. Both take every `.c` file in
`src/`; its first line, `//go:build !quickasr_system`, leaves it out of a Go build that links an
installed library instead. The crate's `gpu` feature
runs `scripts/build-ggml.sh` in cargo's output directory and, except on Windows, links ggml and the
library into one object that exports only `quickasr_*`, so that a program can contain another ggml
as well; its tests run on the GPU with `QUICKASR_TEST_DEVICE=gpu cargo test --release --features gpu`.
With `QUICKASR_DIR` it links the library of a release archive (`scripts/package-lib.sh`) instead:
the static one, or on Windows `quickasr.dll`, through `raw-dylib` in `sys.rs`, so that MSVC needs no
import library. Tests: `QUICKASR_TEST_MODEL=<dir> go test .` and `QUICKASR_TEST_MODEL=<dir> cargo
test --release`.

The download tests run a local server (`HF_ENDPOINT`) that sends ten bytes for every file;
`QUICKASR_TEST_FILE=<size>:<sha256>` makes the library expect that of all files.

The Node, Python, Go and Rust APIs are meant to stay alike: loading takes a path and
`findModel` / `downloadModel` turn a name into one, options left out are the C defaults, each
transcription has its own cancel (`AbortSignal`, `context`, `CancelToken`s, all the C API's flag),
a stream is pushed, finished and iterated. What several of them need goes into the C API.
The log callback only differs in when it is called: Node gets its lines later, on the event loop, the
others from the thread that logs, where it must not call the library.

`scripts/ggml-metal-exit.patch` keeps ggml's Metal device alive at exit: ggml frees it in a
static destructor, which aborts if a model is still loaded (`tests/sdk_test <dir> <wav> gpu
--exit-running`).

The npm and Python packages share one library per platform (`make lib PACKAGE=1`, `pkg/`): a
`libquickasr` that also holds the CLI's code (`quickasr_cli_main`), used by a tiny `quickasr`
(`cli/launcher.c`), the Node addon and Python. With a copy in each, the Apple silicon package
would be twice as large. Their `quickasr` runs only next to that library; the one from `make`
and in the GitHub release is a program of its own.

The Python package (`bindings/python`) calls the shared library through `ctypes`, so one wheel
per platform serves every Python 3. `scripts/build-wheel.sh <key> <version>` packs a wheel, on any
machine, from the files `scripts/build-<os>.sh` leaves in `bindings/node/platforms/<key>/`. Waiting calls run off the main thread, for Ctrl-C. Tests:
`QUICKASR_LIBRARY=$PWD/libquickasr.dylib QUICKASR_TEST_MODEL=<dir> python3
bindings/python/tests/test_quickasr.py` (after `make lib`; without `QUICKASR_LIBRARY` they
test the installed package). A tag uploads the wheels to PyPI, which must have
`release.yml` as the project's trusted publisher.

A tag also publishes the Rust crate to crates.io, with `release.yml` as the crate's trusted publisher
too. Its version is the one in `Cargo.toml` and must match the tag; a version already on crates.io is
skipped.

CI runs the Node and Python tests on Linux and Windows, Go and Rust on Linux. Go and Rust also build
on Windows, from an MSYS2 UCRT64 shell with `mingw-w64-ucrt-x86_64-{gcc,pkgconf,openblas}` (Rust: the
`x86_64-pc-windows-gnu` toolchain).

`tests/asr_regression.py --sdk-check-only --model-dir <dir>` (after `make lib && make
tests/sdk_test`) runs `tests/sdk_test` and checks that its offline and streaming texts
equal the CLI's (`-i`, `--stdin --stream`). `make tests/resample_test && tests/resample_test`
checks the resampler (`src/quickasr_resample.c`): response, aliasing, and the same output
however the input is cut. `make tests/silu_test && tests/silu_test` checks that SiLU
stays finite far below zero.

### Several at once

- A model has `max_concurrent` slots, each a `qwen_ctx_t` (`slot_acquire()` in `quickasr_api.c`).
  The first is the loaded one and owns the weights. The others come from `qa_ctx_share()`
  when first needed: they point at the same weights and have their own buffers, KV cache and,
  on the GPU, ggml backend and scheduler.
- What a call changes belongs in its ctx, never in a file static. In the structs that are
  copied for sharing (Cohere, the ggml decoders) the fields from `shares` on are each ctx's
  own, those before it are shared and only read after loading.
- The kernels' buffers are a `qa_scratch_t` per ctx; the entry points set it for their
  thread with `qa_scratch_use()`.
- On Metal, `scripts/ggml-metal-several.patch` keeps the ctx from waiting for each other on the GPU:
  each backend has a command queue of its own, and Metal does not track hazards on the buffers
  of `qa_ggml_alloc_weights()`, so nothing may write to them on the GPU.
- All inferences use one thread pool with a queue of jobs. The caller works on its own job
  only, so it never waits for another inference. A job has the same parts whatever else
  runs, which keeps the results the same.
- `tests/sdk_test <dir> <wav> <device> --concurrent n` compares the texts of n calls at once with
  those of each alone, and checks the limit, cancelling, and loading a second model meanwhile;
  the SDK check runs it with 3.

## Stream loop internals

What each mechanism of the Qwen stream loop (`stream_impl` in `qwen_asr.c`) does, and
the switches that turn one off for A/B runs. Read this before changing the loop.

Current streaming behavior in `qwen_transcribe_stream()`:
- Chunk-by-chunk audio growth (default 2s)
- Encoder cache for completed local-attention windows
- Re-encode only current partial tail window
- Decoder prefill reuse by longest unchanged embedding prefix
- Rolled-back tokens from the previous step are a draft, checked up to 16 per decoder pass; where the step goes another way, the draft is picked up again at the nearest two matching tokens (`quickasr_draft.h`, shared with Cohere)
- Prefix rollback policy for token stability
- Text is committed, and fed back as prefix, only once two consecutive steps decoded it the same
- Held text (after the last agreed point) is decoded again each step: the step token limit includes it, and a periodic reset waits for it to be committed
- A stall reset (steps with speech but no new text) drops the text prefix and decodes the stalled audio again from the cached encoder windows
- Chunks over 2 s: a stall is declared after 8 s instead of 4 chunks, and the first 4 s instead of 2 chunks are left unfixed (2 s and shorter chunks are unchanged)
- Without `--language`, while the model's `language X<asr_text>` header is still at the start of the prefix, each step sets its language to the one the model reads from the audio at that position; once the prefix is capped the header is dropped on purpose
- With `--language`, a step whose prediction at the forced `language` position is None with P >= `--speech-gate` is skipped like a silent chunk; two in a row with no held text are a pause reset
- First guess: a live stream's first second is decoded once with `transcribe_segment()` and sent as the tail only; it leaves no state behind, so the first chunk starts as it would without it (Cohere: a step whose hypothesis is dropped)
- Loop recovery: a block of up to 32 tokens repeated 4+ times in a step at its token limit, or one of 33-96 tokens written twice in a row, is cut back to one copy
- Monotonic commit frontier (no retracting already-emitted text)

Debug/env switch:
- `QWEN_STREAM_NO_ENC_CACHE=1` disables encoder window cache (debug/regression only)
- `QWEN_GPU_ENC=0` with a GPU `--device` keeps the encoder on the CPU (debug/A-B only)
- `QWEN_STREAM_NO_AGREE=1` commits without waiting for two steps to agree (debug/A-B only)
- `QWEN_STREAM_NO_BACKLOG=1` limits a step's tokens by its new audio only, not by the held text it decodes again (debug/A-B only)
- `QWEN_STREAM_NO_HELD_WAIT=1` lets a periodic reset drop held text instead of waiting for it to be committed (debug/A-B only)
- `QWEN_STREAM_NO_STALL_KEEP=1` lets a stall reset drop the audio of the stall instead of decoding it again (debug/A-B only)
- `QWEN_STREAM_NO_FLOOR_CAP=1` lets the pause test's noise floor come within 10 dB of the loud end again (live music then reads as silence; debug/A-B only)
- `QWEN_STREAM_NO_LANG_UPDATE=1` keeps the language header the model first wrote (debug/A-B only)
- `QWEN_STREAM_NO_LONG_LOOP=1` leaves loops of 33-96 tokens to the other checks (debug/A-B only)
- `QWEN_STREAM_NO_GATE_RESET=1` keeps the speech gate but without the pause reset after two skipped steps (debug/A-B only)
- `QUICKASR_STREAM_NO_FIRST_GUESS=1` leaves out the first guess (Cohere too; debug/A-B only)
- `QUICKASR_ENC_F32=1` keeps f32 copies of the encoder weights for a CPU encoder instead of converting them in every call (a little faster, more memory)
- `QUICKASR_GPU_FAIL_AT=n` makes the n-th GPU computation fail (tests that path)
- `QUICKASR_GPU_COPY=1` copies every weight to the GPU; by default Metal uses the Q8_0 matrices of a GGUF file straight from its mapping (debug/A-B only; output is identical either way)
- `QWEN_STREAM_NO_DRAFT=1` disables reusing the previous step's tokens as a draft (debug/regression only; output is identical either way)


## Subtitles

`src/quickasr_subtitle.c` makes the cues of `--format srt`: `cohere_transcribe_audio()` gives
`qa_segment_cues()` each decoded clip with the CTC end time of every character, and it cuts the text at
sentence ends, long pauses and by length. Qwen3-ASR has no such times. Estimating them from
the pauses in the audio was tried: within 0.5 s in clear speech, but off by seconds in films and noise.

## Cohere internals

`cohere_asr.c` (CPU) and `cohere_ggml.c` (GPU); the stream loop is described in
[streaming.md](streaming.md#how-cohere-transcribe-2-streams).

Environment variables (for experiments, not needed in normal use):

| Variable | |
|---|---|
| `QUICKASR_COHERE_NO_REPEAT_NGRAM` | no-repeat n-gram size for decoding (default 6, `0` off): the third time an n-gram comes up it is ruled out, which stops loops on repeated interjections; a character written as several byte tokens counts once. Not in the reference |
| `QUICKASR_COHERE_CLEAN=1` | clean transcript (fillers removed) instead of verbatim |
| `QUICKASR_ENC_F32=1` | keep f32 copies of the encoder weights on the CPU: a little faster, more memory (Qwen3-ASR too; `QUICKASR_COHERE_ENC_F32` still works) |
| `QUICKASR_COHERE_TRIM`, `QUICKASR_COHERE_OVERLAP` | streaming window length before a cut (15 s) and context kept (3 s) |
| `QUICKASR_COHERE_PROF=1` | time per stage, printed at exit |
| `QUICKASR_COHERE_DUMP=<dir>` | write the mel, encoder output and CTC hidden state of each clip (f32) |
| `QUICKASR_COHERE_TIMES=1` | offline: print the CTC end time of each character |

`--debug` prints every streaming step (window, hypothesis, committed bytes, cuts).

Offline, `co_decode_parts()` decodes a clip and again in halves if speech was left out:
`co_ctc_unwritten()` counts the labels the CTC head hears in the gaps of the aligned text. Clips
that were fine have under 25 as a rule, those cut short 75 to 250; train noise can reach 200,
so the halves are taken only if they leave a third less. In Nano's head one label (8834) that
means nothing outweighs all others in every frame and has to be left out.

A decoder loop is stopped as it starts (`loop_guard`: back to its first round and on another way, a
second one ends the text). Words really said over and over look the same, and what follows them
would be lost, so the audio is then also decoded without the guard, and the text the CTC head
scores higher is taken (`co_real_repeats()`): per added character real repeats gain 4 to 40, a
loop loses 0.5 to 8.

Reference checks: the mel spectrogram and encoder output match transformers (fp32)
within 1e-4 (its dither aside: noise of the same level, but not the same numbers), and with
the n-gram ban off the offline text matches token for token, except where the model wavers
with the noise in the reference too. The word end times are those of the reference's CTC
head; its word boundary head, which refines them to 10 ms, is not used.
`tests/asr_regression.py --cohere-check-only --model-dir <nano dir>` checks silence and word times.
