# Streaming (`--stream`)

```bash
./quickasr -m qwen-0.6b -i long_recording.wav --stream
```

Text comes out while the audio arrives. Qwen3-ASR and Cohere Transcribe 2 take the same
options and write the same output, but decode differently: Qwen3-ASR below, Cohere in
[How Cohere Transcribe 2 streams](#how-cohere-transcribe-2-streams).

## How Qwen3-ASR streams

Audio is processed in **2-second chunks** with rollback text conditioning:

1. Audio arrives chunk by chunk.
2. Encoder uses local windows (`--enc-window-sec`, default `8s`); completed windows are cached, only the current partial tail window is re-encoded.
3. Decoder prompt includes previous output minus a rollback suffix (5 tokens by default) to stabilize chunk boundaries.
4. Per chunk decode is bounded by `--stream-max-new-tokens` (default `32`). A step that covers more than one chunk of audio (after skipped silence, or decoding kept audio again after a reset) may write up to 10 tokens per second of that audio instead.
5. Only stable text is emitted: text is committed, and fed back to the decoder as prefix, once two consecutive steps decoded it the same. A step that has heard only the first word of a sentence can guess the rest; the next step, with more audio, overwrites the guess instead of building on it. While steps disagree, the text after the last agreed point is held and decoded again each step, so a step may write that held text plus its new audio's share; the periodic reset waits a few chunks for held text to be committed rather than drop it. The final chunk flushes remaining text.
6. With live stdin, a pause also flushes: when no audio arrives for `--stream-idle-flush-ms` (default `800`), or with `--skip-silence` once the audio has stayed near its noise floor for a second after speech (checked as audio arrives, not only at chunk boundaries), the buffered audio is decoded and the held-back text is emitted. The stream stays open and decoding continues from there when audio resumes. Without this a source that stops sending during silence (a voice gate, a paused capture) leaves the end of each utterance unprinted until the speaker resumes.
7. With live stdin, after a longer pause (`--stream-pause-reset-ms`, default `3000`; an input stall, or with `--skip-silence` audio near its noise floor) the next speech is decoded without the earlier text as context, so what was said before the break stops shaping what follows (for example Japanese text turning a switch to English into comma-separated single words). Without `--language` the language is detected again, so a speaker who switches language after a pause is followed. Speech already printed is not transcribed again.
8. With `--language`, the speech gate (`--speech-gate`, default `0.5`, `0` disables) skips steps with no speech in them. The prompt already holds `language X`, so the model cannot answer `language None` as it does without `--language` and writes text on noise instead (street, traffic, a station). At the position of `language` it still predicts what it would have said there: a step whose prediction is `None` with at least that probability is skipped like a silent chunk, and two skipped steps in a row with no held text are a pause reset. Speech, singing and speech over music almost never come near the threshold; real speech in another language is not skipped. The prediction covers the whole audio window (about 30 s), so the gate stops text on stretches of noise with no one speaking; a pause of a few seconds between sentences is left to the silence skip. Narrowband speech under heavy static (radio, old phone recordings) can read as no speech when the window is mostly static: for such sources raise `--speech-gate` (0.9) or turn it off. `--debug` logs the prediction of every step.
9. Without `--language` the model writes `language X<asr_text>` itself. While that header is still at the start of the prefix, each step reads the language the model would write at its `language` token, where it sees only the audio, and the next step's header uses it: a first guess from a few seconds of speech (Japanese read as Korean) is corrected a step later instead of lasting until a pause. Once the prefix is capped the header goes with the start of the text, on purpose: kept in front of later text, it keeps pushing one language, which on audio that mixes or switches languages costs more than it helps. The text written so far carries the language from there on.
10. A loop is cut back to one copy and decoding restarts from it: a short block (up to 32 tokens) repeated at least four times in a step that ran into its token limit, or a long one (33 to 96 tokens, a sentence or two) written twice in a row. Long loops come a step at a time at about the pace of speech, so the token limit does not catch them; speech does not repeat a block that long word for word right away.
11. First guess: with live input, the start of the stream is decoded once more after its first second, before the first chunk is full, so the first words show about a second sooner. The guess is only a `tail` (`--stream-json`, C API), never committed, and the first chunk replaces it; a second of speech is little, so it is wrong more often than later tails. Everything after it is the same as without it. It needs a chunk of 1.5 s or more, happens once per stream, not after a pause, and is left out when that second is silent. Cohere does the same.

This keeps encoder recomputation under control. For long streams, a **sliding window** automatically bounds both encoder and decoder context so that memory and compute stay flat indefinitely:

- **Encoder window eviction**: only the most recent 4 encoder attention windows (~32 s of audio context) are kept; older windows are freed.
- **Decoder prefix capping**: only the most recent ~150 tokens of previously decoded text are fed as decoder prefix context. Internal token history is still tracked for streaming commit/dedup decisions, while only the capped tail is embedded into the decoder input.

These limits activate automatically when the stream is long enough to exceed them. For short files or live sessions under ~40 s, they have no effect.

## Output

`--stream --silent` streams the same way and prints only the final text.

`--stream-json` replaces the plain token stream with one JSON object per line:

```
{"commit":"And so, my fellow","tail":" Americans, ask not."}
{"commit":" Americans, ask not what your","tail":" country can do."}
```

`commit` is text that will not change; append it. `tail` is the model's current guess at what follows, including the rollback tokens that plain mode holds back and everything decoded during the first `unfixed_chunks`; it replaces the previous tail and can be rewritten or withdrawn. Show it for low latency, but split sentences on `commit` only: the tail routinely ends in a period that the next chunk takes back.

### Errors

When quickasr fails with `--stream-json`, the last line on stdout says why, also with
`--silent`, and the exit status is 1:

```
{"error":{"code":"gpu_failed","message":"GPU computation failed (out of GPU memory?); use the CPU"}}
```

Go by `code`; `message` is for people and may change. There may be more codes later.

| `code` | |
|---|---|
| `usage` | A wrong option or value |
| `bad_audio` | The file or stdin could not be read or decoded, or stdin ended without audio |
| `unknown_model` | `-m` is no model name, directory or `.gguf` file |
| `download_failed` | The model could not be downloaded, or is not the expected file |
| `load_failed` | The model could not be loaded |
| `unsupported_cpu` | The CPU lacks instructions this build needs (AVX2 and FMA on x86-64) |
| `no_device` | No device has the name given with `--device` |
| `unsupported_language` | The model does not have the `--language` |
| `gpu_failed` | A GPU computation failed, usually out of GPU memory: use the CPU or a smaller model |
| `failed` | Anything else |

quickasr then exits without waiting for the end of stdin. A process that was killed or
crashed writes no such line, so look at the exit status too.

### Event log

With `--stream-json` (unless `--silent`) the stream also logs to stderr, one line per event, stamped with the position in the input: pause, stall and periodic resets, loop recoveries with their cause and the looping text, a loop broken with the runner-up token, the detected language when it changes, and, live, input waiting to be decoded when decoding falls behind:

```
[stream 4.0s] language Japanese
[stream 32.0s] loop broken with the runner-up token
[stream 68.0s] recovery: loop while decoding, "嬉しい"
[stream 96.0s] pause reset
[stream 128.0s] 12.0s of input not decoded yet
```

## Settings

Defaults (the ones marked Qwen3-ASR do not apply to Cohere):
- `chunk_size`: 2s (`--stream-chunk-sec`, range `1..8`)
- `idle_flush`: 800 ms (`--stream-idle-flush-ms`, `0` disables; live stdin only)
- `pause_reset`: 3000 ms (`--stream-pause-reset-ms`, `0` disables; live stdin only)
- `encoder_window`: 8s (`--enc-window-sec`, range `1..8`; Qwen3-ASR)
- `rollback`: 5 tokens (Qwen3-ASR)
- `unfixed_chunks`: 2 (Qwen3-ASR)
- `max_new_tokens`: 32 (`--stream-max-new-tokens`; Qwen3-ASR)
- `past_text`: `auto` by default (effectively `yes` for `--stream`, `no` otherwise; Qwen3-ASR)
- `speech_gate`: 0.5 (`--speech-gate`, `0` disables; with `--language` only; Qwen3-ASR)

Streaming tuning:

```bash
# default streaming
./quickasr -m qwen-0.6b -i audio.wav --stream

# larger chunk for slower hardware (see notes below)
./quickasr -m qwen -i audio.wav --stream --stream-chunk-sec 4

# narrower encoder window (less compute per chunk; may reduce quality)
./quickasr -m qwen-0.6b -i audio.wav --stream --enc-window-sec 4

# allow more text generation per chunk
./quickasr -m qwen-0.6b -i audio.wav --stream --stream-max-new-tokens 64
```

Picking `--stream-chunk-sec`:

Each chunk's audio has to arrive before it is decoded, so a smaller chunk shows text
sooner and costs more compute (more decoder passes per second of audio). Fed in real
time on an Apple M1 Pro, the share of the audio duration spent computing, and the median
delay before a word is shown (180 s of Chinese speech):

| Model, device | `--stream-chunk-sec 2` (default) | `--stream-chunk-sec 1` |
|---|---|---|
| Qwen3-ASR 0.6B, CPU | 26% busy, shown after 1.3 s | 44% busy, shown after 0.8 s |
| Qwen3-ASR 0.6B, GPU | 15% busy, shown after 1.1 s | 24% busy, shown after 0.5 s |
| Qwen3-ASR 1.7B, CPU | 52% busy, shown after 1.8 s | 87% busy, shown after 1.2 s; on English 96% busy and no sooner |
| Qwen3-ASR 1.7B, GPU | 23% busy, shown after 1.2 s | 38% busy, shown after 0.6 s |
| Cohere Nano, CPU | 12% busy, shown after 1.0 s | 23% busy, shown after 0.5 s |
| Cohere Nano, GPU | 9% busy, shown after 0.9 s | 16% busy, shown after 0.4 s |
| Cohere 2B, CPU | 44% busy, shown after 1.6 s | 79% busy, shown after 1.0 s |
| Cohere 2B, GPU | 24% busy, shown after 1.2 s | 44% busy, shown after 0.7 s |

(8-bit models; all the numbers are in [performance.md](performance.md).)

Use 1 s when there is headroom (the GPU, or a small model on a fast CPU); raise it on slower
hardware once the busy share approaches 100% and text starts to lag behind the audio.
Prefer raising `--stream-chunk-sec` over lowering `--enc-window-sec`, which also shrinks
the model's attention context. Larger chunks cost some accuracy on long natural speech:
on 10 TED talks (1.7B, GPU) the word error rate was 2.06% with 2 s chunks and 2.21% with
4 s chunks.

## How Cohere Transcribe 2 streams

`--skip-silence` has no effect: the model writes nothing for silence and for most noise
without speech.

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
   that what follows is decoded from a clean context; a second loop ends the text.
   Words really said over and over look the same, so the window is then also decoded
   without this, and the text the CTC head scores higher is taken. A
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

## Monitor Mode (`--monitor`)

Qwen3-ASR only.

```bash
./quickasr -m qwen-0.6b -i audio.wav --stream --monitor
```

Shows inline Unicode symbols on stderr alongside the transcription, useful for diagnosing streaming pipeline behavior in real time:

| Symbol | Meaning |
|--------|---------|
| `▶` | Encoder chunk processed |
| `·` | Decoder prefill completed |
| `▪` | Decode step (normal speed) |
| `▸` | Decode step (slow, >30 ms/token) |
| `⟳` | Encoder window evicted (sliding window) |

Example output (stderr + stdout interleaved):
```
▶·▪▶·▪▶·▪And so, my fellow Americans,▶·▪ ask not what your country...
```

Monitor output goes to stderr and does not affect the transcription text on stdout. It can be combined with `--debug` for full diagnostics, or used alone for a lightweight visual heartbeat.
