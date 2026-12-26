quickasr: low-latency streaming speech-to-text for consumer hardware (Qwen3-ASR 0.6B/1.7B,
Cohere Transcribe 2), forked from antirez/qwen-asr. CPU first; `make gpu` adds a ggml GPU
path (`--device`). Background: README.md, docs/ (MODEL.md: the models). When docs and code disagree,
the code wins.

## Do not break

- stdout carries only the transcription (agents and scripts read it); status, download
  progress and errors go to stderr. `--silent` silences stderr, not the transcription.
- Without `--debug`, stderr is the model loading info plus the final summary:
  `Inference: <ms> ms, <tokens> text tokens (<tok/s> tok/s, encoding: <ms>ms, decoding: <ms>ms)`
  `Audio: <audio_s> s processed in <infer_s> s (<x>x realtime)`
  (encoding = mel + encoder, decoding = prefill + generation).
- `--language` is the only language flag; `--past-text` takes exactly `yes|no|auto`
  (auto: yes with `--stream`, no otherwise).
- `--device` defaults to `gpu` on Apple silicon (CLI only), else `cpu`. `cpu` is this
  program's CPU path, never ggml's CPU backend; `gpu` without a GPU
  falls back to it.
- Streaming never retracts text it emitted.
- `quickasr.h` (public C API, docs/c-api.md): only append fields to its option structs.

## Build and test

- `make blas` (`make gpu`: with GPU; `make lib`: with the C library).
- `make test` = `tests/asr_regression.py --binary ./quickasr --model-dir qwen3-asr-1.7b`; it also
  needs `qwen3-asr-0.6b` (stream-cache check). Focused: `--segment-check-only`,
  `--stream-check-only`, `--stream-cache-check-only`, `--sdk-check-only`, `--cohere-check-only`.
- Quality checks use only WAVs with a sibling `.txt`; `--generate-missing` /
  `--refresh-refs` (re)write those references.
- After a change: build, run the focused checks for the area, `make test` unless trivial;
  update README.md and docs/ if behavior changed.

## Code

- Layout: `src/` the C library, `cli/main.c`, `bindings/node/` (the npm packages).
- Before changing the stream loop, read "Stream loop internals" in docs/development.md
  (what each mechanism does, `QWEN_STREAM_NO_*` A/B switches).
- Cohere: `qa_load()` picks it from `config.json`, the entry points dispatch to
  `cohere_asr.c`; nothing else in the Qwen path knows about it (docs/streaming.md,
  docs/development.md "Cohere internals").
- Model formats: GGUF is handled in `quickasr_gguf.c` alone, which presents its tensors
  and files under the original safetensors names (docs/MODEL.md); keep format checks out of
  the inference code.
- Kernels: dispatch in `quickasr_kernels_impl.h`; keep generic/NEON/AVX equivalent, check
  the other paths when optimizing one; no complexity for tiny wins.
- Library messages go through `qa_log()`, not `fprintf(stderr, ...)` (`cli/main.c` aside).
- Naming: `qwen_*` is the pre-fork name, kept in old code. New code: `quickasr_*` public,
  `qa_*` internal, `QUICKASR_*` env vars. Files in `src/`: `qwen_*` and `cohere_*` for one
  model family, `quickasr_*` for the rest.
- Never require local-only files: model dirs, `Qwen3-ASR/`, `samples/extra/`, `TODO.md`, venvs.
