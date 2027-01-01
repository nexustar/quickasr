# Performance and Memory

Measured on an **Apple M1 Pro** (6 performance + 2 efficiency cores, 14-core GPU, 16 GB)
with a `make gpu` build and the default threads (the 6 performance cores). Unless a table
says otherwise the models are the 8-bit GGUF files (Q8_0); [Model formats](#model-formats)
compares them with the original weights.

- [Live streaming latency](#live-streaming-latency): audio fed in real time
- [Files](#files): how fast a recording is transcribed
- [Memory](#memory)
- [Several at once](#several-at-once): `max_concurrent` of the library
- [Model formats](#model-formats): Q8_0 and the original BF16 weights

The README's table is taken from this page: file speed offline (`-S 30` for Qwen3-ASR)
and with `--stream`, the *shown* p50 at 2 s chunks, and the `--stream` memory.

## Live Streaming Latency

The main use case: audio fed to `--stdin --stream --stream-json` at 1x, 180 s each of
Chinese (AISHELL-1 test) and English (LibriSpeech test-clean) speech, built and scored
with the scripts in [bench/](../bench/README.md) (the audio is downloaded, not in the
repository). Latency is the time from the end of a word in the audio to its appearance:
*shown* counts the provisional `tail`, *committed* only final text. Seconds, p50 / p90:

| Model, device, chunk | zh shown | zh committed | en shown | en committed | busy (zh / en) | CER zh / WER en |
|---|---|---|---|---|---|---|
| Qwen3-ASR 0.6B, CPU, 2 s | 1.29 / 2.14 | 3.95 / 5.45 | 1.53 / 2.49 | 3.60 / 4.85 | 26% / 30% | 2.7% / 2.0% |
| Qwen3-ASR 0.6B, GPU, 2 s | 1.09 / 1.92 | 3.83 / 5.34 | 1.31 / 2.28 | 3.42 / 4.68 | 15% / 18% | 2.2% / 2.0% |
| Qwen3-ASR 1.7B, CPU, 2 s | 1.77 / 2.66 | 4.54 / 6.06 | 2.02 / 3.08 | 4.10 / 5.36 | 52% / 58% | 1.1% / 1.4% |
| Qwen3-ASR 1.7B, GPU, 2 s | 1.23 / 2.17 | 4.06 / 5.53 | 1.43 / 2.44 | 3.51 / 4.74 | 23% / 27% | 1.1% / 1.4% |
| Cohere Nano, CPU, 2 s | 0.95 / 1.87 | 3.06 / 4.00 | 1.13 / 2.07 | 3.60 / 4.73 | 12% / 12% | 3.4% / 1.6% |
| Cohere Nano, GPU, 2 s | 0.89 / 1.81 | 2.99 / 3.95 | 1.06 / 2.02 | 3.54 / 4.67 | 9% / 9% | 3.4% / 1.6% |
| Cohere 2B, CPU, 2 s | 1.59 / 2.49 | 3.75 / 4.83 | 1.71 / 2.68 | 4.18 / 5.28 | 44% / 42% | 2.5% / 1.6% |
| Cohere 2B, GPU, 2 s | 1.23 / 2.12 | 3.36 / 4.42 | 1.35 / 2.30 | 3.80 / 4.89 | 24% / 24% | 2.5% / 1.6% |
| Qwen3-ASR 0.6B, CPU, 1 s | 0.75 / 1.35 | 3.16 / 4.21 | 0.92 / 1.64 | 2.33 / 3.22 | 44% / 48% | 2.2% / 2.0% |
| Qwen3-ASR 0.6B, GPU, 1 s | 0.53 / 1.12 | 2.90 / 4.00 | 0.72 / 1.41 | 2.11 / 3.01 | 24% / 26% | 2.7% / 2.0% |
| Qwen3-ASR 1.7B, CPU, 1 s | 1.17 / 1.85 | 3.85 / 5.05 | 2.13 / 3.34 | 3.64 / 4.96 | 87% / 96% | 0.9% / 2.0% |
| Qwen3-ASR 1.7B, GPU, 1 s | 0.62 / 1.25 | 3.23 / 4.30 | 0.84 / 1.60 | 2.28 / 3.15 | 38% / 43% | 1.8% / 1.4% |
| Cohere Nano, CPU, 1 s | 0.45 / 1.08 | 1.52 / 2.22 | 0.61 / 1.34 | 2.05 / 2.92 | 23% / 24% | 3.6% / 1.6% |
| Cohere Nano, GPU, 1 s | 0.38 / 1.04 | 1.47 / 2.17 | 0.53 / 1.24 | 1.96 / 2.83 | 16% / 17% | 3.6% / 1.6% |
| Cohere 2B, CPU, 1 s | 0.99 / 1.64 | 2.05 / 2.72 | 1.13 / 1.91 | 2.60 / 3.47 | 79% / 78% | 1.8% / 1.6% |
| Cohere 2B, GPU, 1 s | 0.65 / 1.29 | 1.70 / 2.36 | 0.80 / 1.55 | 2.25 / 3.14 | 44% / 44% | 1.8% / 1.6% |

*busy* is compute time as a share of the audio duration. Everything keeps up; Qwen3-ASR
1.7B on the CPU with 1 s chunks runs at the limit, and on English shows text no sooner
than with 2 s chunks. The error rates are those of these two 180 s streams only, where
two or three errors are half a point; the README compares the models on larger sets.

Committed text trails the shown text. Qwen3-ASR keeps the last 5 tokens open (rollback),
commits text only once two steps decoded it the same, and commits nothing during the first
chunks. Cohere commits what its last steps agree on. A pause commits everything at once.
Word end times come from segment timestamps interpolated per character, so the latencies
are approximate.

With `--device gpu` the CPU has little to do: 0.05-0.07 s of CPU time per second of audio
for Qwen3-ASR and Cohere Nano, 0.20 s for Cohere 2B (the CTC alignment and the stream
logic stay on the CPU), against 0.3-1.8 s on the CPU path.

## Files

`119s_theres_supposed_to_be_another_broadcast.wav` (119 s, in `samples/`), times faster
than real time, from the `Inference` line of the summary (model loading excluded), mean of
2 runs:

| | Qwen3-ASR 0.6B | Qwen3-ASR 1.7B | Cohere Nano | Cohere 2B |
|---|---|---|---|---|
| CPU, offline | 15.8x (`-S 0`), 17.9x (`-S 30`) | 9.1x, 9.5x | 63x | 18.6x |
| GPU, offline | 25.8x (`-S 0`), 27.0x (`-S 30`) | 15.8x, 16.0x | 88x | 29.4x |
| CPU, `--stream` | 4.5x | 2.1x | 9.0x | 2.2x |
| GPU, `--stream` | 9.4x | 5.1x | 16.7x | 4.9x |

Cohere splits long audio itself (chunks of up to 35 s), so it has no `-S`. For recordings,
offline mode is several times faster than `--stream`, which decodes its window again at
every chunk. With 1 s chunks `--stream` costs nearly twice as much (Cohere Nano on the GPU
9.3x, Qwen3-ASR 1.7B on the GPU 3.2x).

Speed depends on the audio: on the other two clips of that directory (45 s and 89 s)
Qwen3-ASR 0.6B on the GPU runs at 40x and 16x with `-S 0`.

Cohere scores better streaming than offline on long conversations: on 66 Japanese clips
(93 min) Nano has a character error rate of 7.7% offline and 7.1% with `--stream`. The
streaming windows are shorter, and shorter stretches the decoder leaves out are decoded
again ([streaming.md](streaming.md#how-cohere-transcribe-2-streams)); offline that takes
about 6 s of speech.

## Memory

Peak memory of the process on the 119 s file, model included. On the CPU this is the peak
resident size: the model file is mapped and its pages count. On the GPU it is the peak
memory footprint plus the weights Metal reads straight from the model file (0.4 GB for
Qwen3-ASR 0.6B and Cohere Nano, 1.4 GB for Qwen3-ASR 1.7B, 2.1 GB for Cohere 2B), which
macOS does not count as the process's.

| | Qwen3-ASR 0.6B | Qwen3-ASR 1.7B | Cohere Nano | Cohere 2B |
|---|---|---|---|---|
| CPU, offline | 1.4 GB (`-S 30`) | 3.1 GB (`-S 30`) | 0.7 GB | 2.5 GB |
| CPU, `--stream` | 1.5 GB | 3.2 GB | 0.9 GB | 2.6 GB |
| GPU, offline | 1.2 GB (`-S 30`) | 2.8 GB (`-S 30`) | 0.6 GB | 2.3 GB |
| GPU, `--stream` | 1.3 GB | 2.8 GB | 0.7 GB | 2.4 GB |

A long stream does not grow, since its window is bounded
([streaming.md](streaming.md)): the live CPU runs above (180 s in real time) peak at the
same sizes or lower.

Where it goes:
- The weights, mapped from the model file. Q8_0 matrices are used as they are by the CPU
  kernels and by ggml. Metal reads them from the mapping without a copy; the pages of
  whatever was copied to the GPU are given back to the system.
- On the CPU, encoder weights that are not Q8_0 (the Qwen3-ASR encoder is BF16) are
  converted in every call; `QUICKASR_ENC_F32=1` keeps f32 copies instead (a little
  faster, more memory).
- The KV cache and the buffers of one decoding pass, which grow with the length of the
  segment or window.

### Qwen3-ASR Offline: Decoding At Once Grows With The Audio

Files over a minute are decoded in segments of 30 s by default, which keeps memory flat. In one
pass (`-S 3600`; `-S 0` in these tables, from when that was the default) the buffers grow with the
audio. Peak memory, as defined above:

| Audio | 0.6B CPU `-S 0` | 0.6B CPU `-S 20` | 0.6B GPU `-S 0` | 1.7B CPU `-S 0` | 1.7B CPU `-S 20` | 1.7B GPU `-S 0` |
|---|---|---|---|---|---|---|
| 11 s | 1.29 GB | 1.29 GB | 1.22 GB | 2.93 GB | 2.92 GB | 2.76 GB |
| 45 s | 1.45 GB | 1.36 GB | 1.24 GB | 3.12 GB | 3.03 GB | 2.78 GB |
| 89 s | 1.74 GB | 1.38 GB | 1.26 GB | 3.45 GB | 3.04 GB | 2.82 GB |
| 119 s | 1.89 GB | 1.38 GB | 1.27 GB | 3.63 GB | 3.04 GB | 2.83 GB |

For one segment the buffers scale with the sequence length:

- `mel_frames ~= floor(audio_seconds * 100)`
- `enc_tokens ~= 13 * floor(mel_frames / 100) + ceil((mel_frames % 100) / 8)`
- `total_seq = enc_tokens + 15` (plus prompt/language/past-text tokens if used)
- `prefill_len = total_seq - 1`, `pref_cap = next_pow2(prefill_len)`, `kv_max = prefill_len + 1024`
- KV cache: `2 * 28 * kv_max * 1024 * 4` bytes
- Prefill buffers: `77,824 * pref_cap` bytes (0.6B), `131,072 * pref_cap` bytes (1.7B)

Segments are also a little faster, and a decoder loop costs less there.
`--past-text yes` adds the previous text to each segment's prompt and costs some memory
again. Cohere always splits long audio, so it stays flat.

## Several At Once

The library runs up to `max_concurrent` transcriptions and streams on one copy of the weights
([c-api.md](c-api.md#concurrency)). Audio transcribed per second by all of them together, and the
memory footprint, which leaves out the weights read from the mapped file (they are there once,
whatever the number); an 11 s clip over and over, streams fed as fast as they take it:

| | 1 | 4 at once |
|---|---|---|
| Qwen3-ASR 0.6B, CPU, offline | 15.4x, 0.19 GB | 23.9x, 0.57 GB |
| Qwen3-ASR 0.6B, CPU, stream | 5.7x, 0.19 GB | 9.2x, 0.55 GB |
| Qwen3-ASR 0.6B, GPU, offline | 24.1x, 0.77 GB | 32.5x, 0.83 GB |
| Qwen3-ASR 0.6B, GPU, stream | 11.8x, 0.79 GB | 15.9x, 0.88 GB |
| Qwen3-ASR 1.7B, CPU, offline | 7.7x, 0.31 GB | 9.9x, 0.94 GB |
| Qwen3-ASR 1.7B, GPU, offline | 14.3x, 1.33 GB | 16.8x, 1.40 GB |
| Cohere Nano, CPU, offline | 50.3x, 0.14 GB | 88.2x, 0.50 GB |
| Cohere Nano, GPU, offline | 80.8x, 0.17 GB | 102x, 0.43 GB |
| Cohere Nano, GPU, stream | 25.3x, 0.19 GB | 29.5x, 0.50 GB |
| Cohere 2B, GPU, offline | 26.8x, 0.21 GB | 32.0x, 0.57 GB |

One call leaves part of the machine idle: on the CPU it keeps about 3 of the 8 cores busy (6 threads
are 1.5x as fast as one), on the GPU it has the GPU wait for the CPU 13-18% of the time, and the
small kernels of a decoding step do not fill it. Several calls fill these gaps, but each takes
longer than alone. Four processes do as much on the CPU and, for Cohere Nano, more on the GPU (121x),
with more memory: Qwen3-ASR 0.6B takes 0.8 GB on the CPU and 3.1 GB on the GPU then. All of this is on the Mac; on Vulkan
several at once have not been measured.

## Model Formats

The same 119 s file; offline is `-S 30` for Qwen3-ASR, memory is the `--stream` peak as
defined above.

| Model | Format | Size | Offline, CPU / GPU | `--stream`, CPU / GPU | Memory, CPU / GPU |
|---|---|---|---|---|---|
| Qwen3-ASR 0.6B | GGUF Q8_0 | 1.2 GB | 17.9x / 27.0x | 4.5x / 9.4x | 1.5 / 1.3 GB |
| | original (BF16) | 1.9 GB | 15.6x / 25.1x | 4.1x / 9.0x | 2.2 / 1.6 GB |
| Qwen3-ASR 1.7B | GGUF Q8_0 | 2.8 GB | 9.5x / 16.0x | 2.1x / 5.1x | 3.2 / 2.8 GB |
| | original (BF16) | 4.7 GB | 7.5x / 12.3x | 1.9x / 4.7x | 5.8 / 4.1 GB |
| Cohere Nano | GGUF Q8_0 | 0.5 GB | 63x / 88x | 9.0x / 16.7x | 0.9 / 0.7 GB |
| | original (BF16) | 0.9 GB | 58x / 87x | 8.8x / 17.2x | 1.3 / 1.0 GB |
| Cohere 2B | GGUF Q8_0 | 2.3 GB | 18.6x / 29.4x | 2.2x / 4.9x | 2.6 / 2.4 GB |
| | original (BF16) | 4.3 GB | 17.7x / 29.5x | 2.2x / 5.1x | 4.5 / 4.3 GB |

Q8_0 stores the weight matrices as 8-bit integers with one scale per 32 weights. For
Qwen3-ASR only the decoder is quantized; the Cohere files keep the model's CTC head.

Accuracy is that of the original weights. Streaming on the GPU with 2 s chunks:

| | 0.6B original | 0.6B Q8_0 | Nano original | Nano Q8_0 |
|---|---|---|---|---|
| Japanese conversations (CER) | 14.3% | 14.3% | 8.3% | 8.1% |
| Chinese, AISHELL-1 (CER) | 1.9% | 1.9% | 4.0% | 4.0% |
| English, LibriSpeech (WER) | 3.2% | 3.2% | 2.9% | 2.9% |
| German / Spanish / French, FLEURS (WER) | 6.8 / 6.1 / 10.0% | 5.9 / 6.1 / 9.9% | 5.0 / 4.6 / 6.5% | 5.0 / 4.6 / 6.5% |
| Japanese / Korean / Chinese, FLEURS (CER) | 9.5 / 4.9 / 10.1% | 9.5 / 5.3 / 10.1% | 5.3 / 3.0 / 9.8% | 5.2 / 3.0 / 9.8% |

The Japanese conversations are 66 hand-annotated clips (93 min); FLEURS is about 8 min per
language, LibriSpeech 10 min each of test-clean and test-other, AISHELL-1 10 min. The
README's model table uses the same sets.

The two large models score like their originals too: on the Japanese conversations
Qwen3-ASR 1.7B has 10.8% as Q8_0 against 11.1%, and Cohere 2B the same error rate in both
formats.

GGUF files from llama.cpp's own converter work as they are; its Cohere files have no CTC
head ([usage.md](usage.md#models-and-input)).
