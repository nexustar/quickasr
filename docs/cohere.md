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
  do not apply; `--stream-chunk-sec`, idle flush and pause reset do. `--skip-silence` has no
  effect either: the model writes nothing for silence and for most noise without speech.

## Results

Japanese conversations (bandad, 66 clips, 93 min, hand-annotated; CER), Apple M1 Pro:

| | Offline | Streaming (2 s chunks) |
|---|---|---|
| Cohere Nano, CPU | 9.09% | 8.43% |
| Cohere Nano, GPU (Metal) | 9.11% | 8.45% (1 s chunks: 8.07%) |
| Qwen3-ASR 0.6B | 28.25% (13% without two clips that loop) | 14.29% |
| Qwen3-ASR 1.7B | 10.61% | — |

The GPU differs only by its f16 weights. Streaming comes out ahead of offline: its windows
are shorter, and speech the decoder leaves out of a window is decoded again (step 7 below),
which offline does not do. The 2B model streams at 7.15% on the GPU. On the Liella live
stream (2 x 30 min of several people talking over music, fan subtitles as reference) Nano
streams at 27.7% with 2 s chunks, against 31.7% offline.

`--stream-chunk-sec 1` halves the latency (live English, Nano on the GPU: shown p50 0.56 s
instead of 1.08 s, commit p50 1.98 s instead of 3.52 s) for about 1.8x the compute (GPU busy
16% instead of 9%; on the CPU 22% instead of 12%).

Speed on one 99 s clip (times faster than real
time, model loading excluded):

| | Nano CPU | Nano GPU | 2B CPU | 2B GPU |
|---|---|---|---|---|
| Offline | 47x | 67x | 15.0x | 24x |
| Streaming (`--stream`, file) | 9.1x | 17.0x | 2.4x | 5.3x |
| Streaming, 1 s chunks | 5.4x | 10.4x | — | 3.1x |

Live English (LibriSpeech test-clean, 180 s fed in real time, `bench/`):

| | WER | shown p50/p90 | commit p50/p90 | busy | CPU s per audio s |
|---|---|---|---|---|---|
| Cohere Nano, CPU | 1.59% | 1.17 / 2.12 s | 3.61 / 4.67 s | 12% | 0.30 |
| Cohere Nano, GPU | 1.59% | 1.08 / 2.03 s | 3.52 / 4.60 s | 9% | 0.07 |
| Cohere 2B, CPU | 1.59% | 1.74 / 2.70 s | 4.19 / 5.30 s | 42% | 1.06 |
| Cohere 2B, GPU | 1.59% | 1.37 / 2.34 s | 3.82 / 4.91 s | 24% | 0.27 |
| Cohere Nano, GPU, 1 s chunks | 1.59% | 0.56 / 1.31 s | 1.98 / 2.83 s | 16% | 0.13 |
| Cohere 2B, GPU, 1 s chunks | 1.59% | 0.83 / 1.55 s | 2.28 / 3.14 s | 44% | 0.45 |
| Qwen3-ASR 0.6B, CPU | 2.04% | 1.55 / 2.53 s | 3.61 / 4.79 s | 32% | 0.86 |

On the CPU the 2B model keeps its encoder weights bf16 and converts them for each call
(about 4.5 GB resident instead of 8+ GB), which makes it slow; on a GPU it is fine for live
captions.

## How streaming works

The encoder attends over the whole input, so nothing is cached between steps: every chunk
the window `[b, t]` is decoded from scratch. To keep that cheap, the previous step's tokens
are used as a draft and checked up to 16 at a time; the output is the same as token-by-token
greedy decoding.

1. The tokens already committed inside the window are forced on the decoder, which goes
   on after them. Committed text is never decoded a second time, so there is nothing to
   match against it and no seam where a word could come out twice or go missing.
2. What follows is compared with the continuations of earlier steps (the last four
   different ones since the last commit), punctuation ignored, and the longest common
   prefix is committed, in whole tokens (whole words for languages with spaces, and never
   part of a character that is written as several byte tokens). The rest is the
   provisional tail.
3. When people talk over each other the decoder wavers on a word at every step and no
   prefix is ever common. Text that ends 6 s or more before the window does is therefore
   also committed where the continuation agrees loosely with an earlier one: up to a point
   where three characters in a row are the same in both, with three fifths of the text
   before it, in either, made of such runs in the same order.
4. A decoder loop ("you talk to people, you talk about it, you talk ...") gets past the
   n-gram ban when a word in it varies; a word said a few times over crosstalk sets one
   off. Text of which half the characters, through 64 of them, repeat the one a fixed
   distance (up to 20) before is taken as one. The decoder looks for it every 8 tokens:
   it goes back to the end of the first round and on with its next best token there, so
   that what follows is decoded from a clean context; a second loop ends the text. A
   loop that only shows with the text before it is removed afterwards, the first round
   and what follows it stay.
5. Character times come from the model's CTC head (`aux_ctc`) by forced alignment of the
   hypothesis, split into the labels of the head's own BPE vocabulary as the reference
   does: word by word, or token by token in Chinese and Japanese. The characters of a
   label share its frames; one without a piece of its own is aligned as its UTF-8 bytes.
   Times of committed text are capped at the previous step's window end, since that step
   already had the text.
6. Once the window is longer than 15 s, its start moves to where a committed token ends,
   3 s before the end of the committed text, and the tokens before the cut leave the forced
   prefix: the model keeps some audio, and its text, before the new speech. (A model
   without the CTC head is cut at a quiet point instead, once the text decoded up to that
   point is that of the first committed tokens.)
7. The decoder sometimes leaves speech out of a long window: it ends early or jumps
   ahead. The times show that as 3 s or more between two characters (or after the last
   one, or after the committed text, whose end time is known) with speech in between.
   Where the text ends early, the decoder goes on from it on the same audio and has to
   write a letter next instead of ending, at least three characters in all. Where it
   jumps ahead, the window is decoded again from a few tokens before the gap, with those
   forced. Either way the new text replaces the rest when it holds more and the CTC head
   finds it no worse a fit for the audio (its alignment score may drop by 2 for each
   character added).
8. A pause (no audio for `--stream-idle-flush-ms`) commits the tail. Its final punctuation
   is committed too but not forced: the decoder ends any audio with a period, and writes
   on from the last word when the sentence goes on after the pause.
9. A window that reaches 25 s without a cut commits everything and starts over.

Known weak spots: on chaotic audio (several people talking at once over music) the
decoder still skips speech, and gaps under 3 s are not looked for; text committed by
loose agreement is the newer step's reading of a passage the model was not sure of. Over
loud babble with nobody speaking to the microphone the model itself writes sentences
that were not said, offline as well.

## Tuning and debugging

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

Reference checks: the mel spectrogram and encoder output match transformers (fp32)
within 1e-4 (its dither aside: noise of the same level, but not the same numbers), and with
the n-gram ban off the offline text matches token for token, except where the model wavers
with the noise in the reference too. The word end times are those of the reference's CTC
head; its word boundary head, which refines them to 10 ms, is not used.
`./asr_regression.py --cohere-check-only --model-dir <nano dir>` checks silence and word times.
