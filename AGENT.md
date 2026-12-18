This file is the practical guide for agents working on this repository.
It is intentionally implementation-oriented: what to change, where, how to test,
and which behaviors are considered contractually stable.

## Project Scope

quickasr: low-latency (especially streaming latency) speech-to-text runtime
for consumer hardware, forked from antirez/qwen-asr. It runs the Qwen3-ASR
models:
- `Qwen3-ASR-0.6B`
- `Qwen3-ASR-1.7B`

and Cohere Transcribe 2 (`cohere-transcribe-2.0-nano`, `cohere-transcribe-2.0`, HF
repo layout as downloaded), in `cohere_asr.c` / `cohere_ggml.c` (see "Cohere Models" below).

Primary target is CPU inference (BLAS + architecture-specific SIMD paths);
`make gpu` adds an optional ggml GPU path (`--device gpu`).

## Source Of Truth

When docs and code disagree, trust these files first:
- CLI behavior and options: `main.c`
- Public C API: `quickasr.h` (see `docs/c-api.md`)
- Internal API and runtime state: `qwen_asr.h`
- Offline + segmented + streaming orchestration: `qwen_asr.c`
- Encoder math + load path: `qwen_asr_encoder.c`
- Decoder math + KV cache path: `qwen_asr_decoder.c`
- Kernel dispatch and hot loops: `qwen_asr_kernels*.c`, `qwen_asr_kernels_impl.h`
- Test harness: `asr_regression.py`
- Build targets: `Makefile`

Architecture/background references:
- `MODEL.md`
- `MODEL_CARD_OFFICIAL.md`

## Supported Runtime Modes

- Offline full-context (default): `-S 0`
- Offline segmented: `-S <secs>`
- Streaming: `--stream`
- Input from file: `-i file.wav`
- Input from stdin: `--stdin` (WAV or raw s16le 16k mono)
- Device: `--device cpu|gpu|<name>` (default `cpu`, this program's CPU path, never ggml's
  CPU backend); `gpu`/`<name>` need a `make gpu` build (encoder and decoder through ggml;
  same stream logic). `--list-devices` lists them. `gpu` with no GPU falls back to the CPU
  path; an unknown name fails `qwen_load`

## User-Facing Behavior Contract (Do Not Break)

- `--silent` must still print transcription to stdout.
- `--silent` suppresses status/debug noise (stderr), not the text output.
- Without `--debug`, stderr should be concise:
  - model loading info
  - final inference summary lines
- `--debug` enables verbose internal diagnostics.
- `--language` is the only language forcing flag (no `--force-language`).
- `--past-text` accepted values are exactly `yes|no|auto`.
- `--past-text auto` means:
  - `yes` for `--stream`
  - `no` for non-stream modes

## Model + Inference Facts

- Model variant is auto-detected from weights (0.6B vs 1.7B).
- Encoder uses per-chunk Conv2D + windowed attention.
- Decoder uses causal Qwen3 with KV cache and prefill reuse.
- Encoder weights are loaded as f32 (converted at load where needed).
- Decoder large weights are bf16 mmapped and consumed via bf16 kernels.
- Int8 models (`quickasr quantize`) are detected from their weights: decoder weights are int8
  mmapped and consumed via q8 kernels; on a GPU device they are uploaded as ggml Q8_0.

## Important Defaults

From `qwen_load()` and CLI:
- Segment mode default: `-S 0` (full-audio decode)
- Segment cut search window: `-W 3.0`
- Stream chunk: `2.0s`
- Stream rollback: `5` tokens
- Stream unfixed chunks: `2`
- Stream max new tokens/chunk: `32`
- `--skip-silence`: on for `--stdin --stream` (`--no-skip-silence` turns it off), off otherwise
- `--speech-gate`: 0.5 for `--stream` with `--language` (`0` turns it off)
- Encoder infer attention window: `8s` (`--enc-window-sec` in `[1,8]`)

## Repository Map

- `main.c`
  - CLI parsing, defaults, reporting, callback wiring
- `quickasr.h` / `quickasr_api.c`
  - public C API (`make lib`), checked by `tests/sdk_test.c`
- `quickasr_log.c`
  - `qa_log()`: use it instead of `fprintf(stderr, ...)` in the library
- `qwen_asr.c`
  - high-level transcription flows
  - segmented logic + optional past-text cleanup path
  - streaming chunk loop, encoder-window cache, rollback commit logic
- `qwen_asr_encoder.c`
  - audio tower load + forward
- `qwen_asr_decoder.c`
  - decoder load + prefill + token step + KV cache
- `qwen_asr_audio.c`
  - WAV/stdin decoding, resampling, mel prep helpers
- `qwen_asr_tokenizer.c`
  - tokenizer encode/decode
- `qwen_asr_safetensors.c`
  - safetensors loading and mmap
- `qwen_asr_quantize.c`
  - `quickasr quantize`: writes an int8 copy of a model (format in `MODEL.md`)
- `qwen_asr_kernels.c`
  - common math, threading, BLAS paths
- `qwen_asr_kernels_generic.c`
  - generic hot kernels
- `qwen_asr_kernels_neon.c`
  - ARM NEON hot kernels
- `qwen_asr_kernels_avx.c`
  - x86 AVX hot kernels
- `qwen_asr_kernels_impl.h`
  - architecture dispatch macros
- `qwen_asr_ggml.c`
  - GPU path: encoder and decoder as ggml graphs, device KV cache (only with `USE_GGML`)
- `cohere_asr.c` / `cohere_asr.h`
  - Cohere Transcribe 2: front end, FastConformer encoder, cross-attention decoder,
    CTC-head forced alignment, offline and streaming flows (own stream loop)
- `cohere_ggml.c` / `cohere_asr_impl.h`
  - Cohere on a ggml GPU (only with `USE_GGML`); the model structs shared with `cohere_asr.c`
- `scripts/build-ggml.sh`
  - fetches the pinned ggml release (sha256) into `.ggml/` and builds it for `make gpu`
- `scripts/build-vulkan-tools.sh`
  - builds pinned glslc + Vulkan/SPIR-V headers into `.vulkan/` (Linux release builds; `VULKAN_SDK=.vulkan`)
- `asr_regression.py`
  - quality + focused regression checks
- `bench/`
  - real-time streaming latency benchmark (public AISHELL / LibriSpeech test sets, downloaded)
- `download_model.sh`
  - interactive small/large model downloader (`--q8`: int8 copies from the `quickasr` HF org)

## Build + Run

Build:
```bash
make blas
```

GPU build (fetches ggml; needs CMake, and off macOS glslc + Vulkan/SPIR-V headers + loader):
```bash
make gpu
```

Smoke run:
```bash
./quickasr -d qwen3-asr-0.6b -i samples/jfk.wav
```

Stdin path:
```bash
cat samples/jfk.wav | ./quickasr -d qwen3-asr-0.6b --stdin
```

## Regression Workflow

Primary suite:
```bash
make test
# equivalent to:
./asr_regression.py --binary ./quickasr --model-dir qwen3-asr-1.7b
```

Focused checks:
```bash
./asr_regression.py --segment-check-only --binary ./quickasr --model-dir qwen3-asr-1.7b
./asr_regression.py --stream-check-only --binary ./quickasr --model-dir qwen3-asr-1.7b
./asr_regression.py --stream-cache-check-only --binary ./quickasr --stream-cache-model-dir qwen3-asr-0.6b
./asr_regression.py --sdk-check-only --binary ./quickasr --model-dir qwen3-asr-0.6b
```

Notes:
- Quality regression only runs on WAVs that already have sibling `.txt` refs.
- `make test` includes stream-cache equivalence check by default.
- This means both model dirs are typically required:
  - main model (`--model-dir`, default `qwen3-asr-1.7b`)
  - stream-cache model (`--stream-cache-model-dir`, default `qwen3-asr-0.6b`)

Reference management:
```bash
./asr_regression.py --generate-missing --binary ./quickasr --model-dir qwen3-asr-1.7b
./asr_regression.py --refresh-refs --binary ./quickasr --model-dir qwen3-asr-1.7b
```

## Streaming Implementation Notes

Current streaming behavior in `qwen_transcribe_stream()`:
- Chunk-by-chunk audio growth (default 2s)
- Encoder cache for completed local-attention windows
- Re-encode only current partial tail window
- Decoder prefill reuse by longest unchanged embedding prefix
- Rolled-back tokens from the previous step checked in one decoder pass (draft reuse)
- Prefix rollback policy for token stability
- Text is committed, and fed back as prefix, only once two consecutive steps decoded it the same
- Held text (after the last agreed point) is decoded again each step: the step token limit includes it, and a periodic reset waits for it to be committed
- A stall reset (steps with speech but no new text) drops the text prefix and decodes the stalled audio again from the cached encoder windows
- Chunks over 2 s: a stall is declared after 8 s instead of 4 chunks, and the first 4 s instead of 2 chunks are left unfixed (2 s and shorter chunks are unchanged)
- Without `--language`, while the model's `language X<asr_text>` header is still at the start of the prefix, each step sets its language to the one the model reads from the audio at that position; once the prefix is capped the header is dropped on purpose
- With `--language`, a step whose prediction at the forced `language` position is None with P >= `--speech-gate` is skipped like a silent chunk; two in a row with no held text are a pause reset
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
- `QUICKASR_GPU_FAIL_AT=n` makes the n-th GPU computation fail (tests that path)
- `QWEN_STREAM_NO_DRAFT=1` disables reusing the previous step's tokens as a one-pass draft (debug/regression only; output is identical either way)

## Cohere Models

- `qwen_load()` checks `config.json` for `model_type: cohere_asr_v2` and loads
  `ctx->cohere` instead of the Qwen weights; `qwen_transcribe_audio`, the stream entry
  points, `--language` (code or English name) and `--prompt` (rejected) dispatch to
  `cohere_asr.c`. Nothing else in the Qwen path knows about it.
- Encoder weights are f32 unless that would pass ~2.5 GB (the 2B model stays bf16,
  converted per call) or a GPU is requested; `QUICKASR_COHERE_ENC_F32=0|1` overrides. Decoder
  weights are bf16 mmapped.
- `--device gpu` (`make gpu`): `cohere_ggml.c` uploads all encoder and decoder matrices as
  f16. One graph per clip/window runs the encoder, the bridge and every decoder layer's
  cross-attention K/V (kept on the device, only the CTC hidden state comes back); one
  graph per decoder batch returns each row's argmax (the full logits row is read only when
  a no-repeat-ngram ban needs it). The depthwise time convolution is `ggml_ssm_conv` on the
  padded sequence. The CTC head, alignment and stream logic stay on the CPU. Output
  matches the CPU path on the test clips.
- Decoding is greedy with `no_repeat_ngram_size` 6 (`QUICKASR_COHERE_NO_REPEAT_NGRAM`, 0 off);
  `QUICKASR_COHERE_CLEAN=1` asks for the clean transcript instead of verbatim.
- Offline: audio over 30 s is split at quiet points exactly like transformers'
  `CohereAsrFeatureExtractor` (35 s chunks, 5 s search).
- Streaming (`cohere_transcribe_stream`): every chunk the window [b, t] is decoded
  from scratch, the previous step's tokens serve as a draft checked up to 16 at a time
  (same result as token-by-token greedy). The committed text in the window is taken
  off the hypothesis (content-character prefix, else edit-distance prefix, else by CTC
  time), the rest is compared with the previous step's (punctuation ignored) and the
  common prefix is committed. Times come from forced alignment of the text's
  characters on the CTC head (`aux_ctc.heads.<word_timestamp_layer>`) with the
  alignment tokenizer's single-character labels; times of committed text are capped at
  the previous step's window end. Past `QUICKASR_COHERE_TRIM` s (15) the window start moves
  to the committed end minus `QUICKASR_COHERE_OVERLAP` s (3). A window of 8 s or more with
  under 3 content characters per second of speech is decoded again as two halves (split
  at a quiet point near the middle), kept if that holds clearly more. If the hypothesis
  stops 3 s or more before a window that still has speech, the rest is decoded on its own
  and appended. Past 25 s without a cut, everything is committed and the window restarts.
- Debug: `QUICKASR_COHERE_PROF=1` (stage times at exit, GPU build/alloc/compute split), `QUICKASR_COHERE_DUMP=<dir>` (mel,
  encoder output and CTC hidden state of each clip as f32), `QUICKASR_COHERE_TIMES=1`
  (offline: CTC time of each character), `--debug` (per-step stream log).
- Reference checks: mel and encoder output match transformers (fp32) within 1e-4;
  offline text matches token for token on test clips.

## Segmented Mode Notes

When `-S > 0`:
- split points are chosen near low-energy regions inside `-W`
- default emission is token-by-token ASAP

When `--past-text yes` in segmented mode:
- boundary cleanup/post-processing path is enabled
- output is buffered per segment before emission
- collapse guardrails can retry segments unconditioned and disable conditioning after repeated collapses

## Performance Reporting Contract

Final stderr summary line format is:
```text
Inference: <ms> ms, <tokens> text tokens (<tok/s> tok/s, encoding: <ms>ms, decoding: <ms>ms)
Audio: <audio_s> s processed in <infer_s> s (<x>x realtime)
```

`encoding` = mel + encoder time
`decoding` = decoder prefill + autoregressive decode

## Naming

`qwen_*` is the pre-fork name, kept in old code. New code: `quickasr_*` for the public
API, `qa_*` internally, `quickasr_*.c` files, `QUICKASR_*` env vars.

## Kernel/Optimization Rules

- Architecture dispatch is centralized in `qwen_asr_kernels_impl.h`.
- Keep generic/NEON/AVX variants functionally equivalent.
- If you optimize one path, verify no regression on others.
- Favor meaningful speedups; avoid complexity for tiny wins.

## Change Checklist For Agents

Before editing:
1. Identify behavioral contract impacted (CLI, output, speed, quality, memory).
2. Read corresponding source-of-truth file(s).

After editing:
1. Build: `make blas`
2. Run focused sanity command(s) for changed area.
3. Run regression:
   - at minimum relevant focused checks
   - ideally full `make test` for non-trivial changes
4. Update `README.md` and `docs/` if CLI/runtime behavior changed.
5. Keep `AGENT.md` aligned if workflow/test defaults changed.

## Local-Only Artifacts (Do Not Depend On In Commits)

Common local directories/files are intentionally ignored:
- `qwen3-asr-0.6b/`, `qwen3-asr-1.7b/`
- `Qwen3-ASR/`
- `samples/extra/`
- `TODO.md`
- virtualenv folders

Do not make code rely on these being present unless guarded by checks.
