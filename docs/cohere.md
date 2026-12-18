# Cohere Transcribe 2

quickasr also runs Cohere's open-weight speech models, as downloaded from Hugging Face:

| Model | Parameters | Languages |
|---|---|---|
| [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 456M | ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh |
| [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2B | same |

```bash
quickasr audio.m4a -m cohere-nano --language ja     # downloaded on first use (0.9 GB)
quickasr audio.m4a -m cohere --device gpu           # 2B (4.3 GB)
quickasr -m cohere-nano --stdin --stream --stream-json --language ja
```

`-d <dir>` takes a copy downloaded otherwise (`hf download ... --local-dir <dir>`).

The model type is detected from `config.json`; the options are the same as for Qwen3-ASR,
with these differences:

- `--device gpu` (a `make gpu` build) runs the encoder and decoder through ggml (Metal,
  Vulkan); the CTC alignment and the stream logic stay on the CPU.
- `--language` takes a code (`ja`) or an English name (`Japanese`); without it the model
  detects the language. `--prompt` is not supported.
- Offline mode splits audio longer than 30 s at quiet points into chunks of up to 35 s, as
  the reference implementation does; `-S` is not used.
- The Qwen streaming options (`--past-text`, `--speech-gate`, `--stream-max-new-tokens`)
  do not apply; `--stream-chunk-sec`, idle flush and pause reset do.

## Results

Japanese conversations (bandad, 66 clips, 93 min, hand-annotated; CER), Apple M1 Pro:

| | Offline | Streaming (2 s chunks) |
|---|---|---|
| Cohere Nano, CPU | 9.09% | 9.71% |
| Cohere Nano, GPU (Metal) | 9.11% | 9.16% (1 s chunks: 9.09%) |
| Qwen3-ASR 0.6B | 28.25% (13% without two clips that loop) | 14.29% |
| Qwen3-ASR 1.7B | 10.61% | — |

The GPU differs only by its f16 weights (the CPU streaming figure predates later fixes to
the streaming logic, which took the GPU figure from 9.79% to 9.16%). On the Liella live
stream (2 x 30 min, fan subtitles as reference) Nano streams at 32.59% with 2 s chunks and
31.32% with 1 s chunks, against 31.71% offline.

`--stream-chunk-sec 1` halves the latency (live English: shown p50 0.54 s instead of 1.10 s,
commit p50 1.98 s instead of 3.55 s) for about 1.65x the compute (GPU busy 16% instead of 9%;
CPU 23%, 0.56 CPU s per audio s).

Speed on one 99 s clip (times faster than real
time, model loading excluded):

| | Nano CPU | Nano GPU | 2B CPU | 2B GPU |
|---|---|---|---|---|
| Offline | 43x | 59x | — | 22x |
| Streaming (`--stream`, file) | 8.2x | 14.8x | 2.4x | 5.3x |

Live English (LibriSpeech test-clean, 180 s fed in real time, `bench/`):

| | WER | shown p50/p90 | commit p50/p90 | busy | CPU s per audio s |
|---|---|---|---|---|---|
| Cohere Nano, CPU | 3.17% | 1.14 / 2.12 s | 3.60 / 4.70 s | 13% | 0.31 |
| Cohere Nano, GPU | 3.17% | 1.10 / 2.07 s | 3.55 / 4.68 s | 10% | 0.07 |
| Cohere 2B, GPU | 2.95% | 1.35 / 2.34 s | 3.88 / 5.09 s | 24% | 0.26 |
| Qwen3-ASR 0.6B, CPU | 2.04% | 1.55 / 2.53 s | 3.61 / 4.79 s | 32% | 0.86 |

On the CPU the 2B model keeps its encoder weights bf16 and converts them for each call
(about 4.5 GB resident instead of 8+ GB), which makes it slow; on a GPU it is fine for live
captions.

## How streaming works

The encoder attends over the whole input, so nothing is cached between steps: every chunk
the window `[b, t]` is decoded from scratch. To keep that cheap, the previous step's tokens
are used as a draft and checked up to 16 at a time; the output is the same as token-by-token
greedy decoding.

1. The text already committed inside the window is taken off the front of the hypothesis:
   by matching its letters (punctuation and spaces ignored), else by edit distance, else by
   time.
2. What is left is compared with the previous step's leftover, punctuation ignored, and the
   common prefix is committed (whole words for languages with spaces). The rest is the
   provisional tail.
3. Character times come from the model's CTC head (`aux_ctc`) by forced alignment of the
   characters of the hypothesis. Times of committed text are capped at the previous step's
   window end, since that step already had the text.
4. Once the window is longer than 15 s, its start moves to 3 s before the end of the
   committed text, so the model sees some context before the new speech.
5. The decoder sometimes skips speech in a long window. If a window of 8 s or more has
   fewer than 3 characters per second of speech, its two halves (split at a quiet point
   near the middle) are decoded on their own, and that text is used when it holds clearly
   more. If the hypothesis stops 3 s or more before the end of a window that still has
   speech, the rest is decoded on its own and appended.
6. A window that reaches 25 s without a cut commits everything and starts over.

Known weak spot: on chaotic audio (several people talking at once over music) the decoder
can skip speech in the middle of a window, and that text is lost.

## Tuning and debugging

Environment variables (for experiments, not needed in normal use):

| Variable | |
|---|---|
| `QUICKASR_COHERE_NO_REPEAT_NGRAM` | no-repeat n-gram size for decoding (default 6, `0` off): stops loops on repeated interjections |
| `QUICKASR_COHERE_CLEAN=1` | clean transcript (fillers removed) instead of verbatim |
| `QUICKASR_COHERE_ENC_F32=0\|1` | f32 encoder weights (default: when they fit in about 2.5 GB, i.e. Nano) |
| `QUICKASR_COHERE_TRIM`, `QUICKASR_COHERE_OVERLAP` | streaming window length before a cut (15 s) and context kept (3 s) |
| `QUICKASR_COHERE_PROF=1` | time per stage, printed at exit |
| `QUICKASR_COHERE_DUMP=<dir>` | write the mel, encoder output and CTC hidden state of each clip (f32) |
| `QUICKASR_COHERE_TIMES=1` | offline: print the CTC end time of each character |

`--debug` prints every streaming step (window, hypothesis, committed bytes, cuts).

Reference checks: the mel spectrogram and encoder output match transformers (fp32)
within 1e-4, and the offline text matches token for token on the test clips.
