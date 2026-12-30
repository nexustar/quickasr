# Usage

Offline transcription, segmented mode, GPU, language and prompt options, stdin input.
Streaming has its own page: [streaming.md](streaming.md).

## Models and Input

```bash
quickasr recording.m4a              # the default model, downloaded on first use
quickasr recording.m4a -m qwen      # another model by name
quickasr recording.wav -d my-model  # a model directory
```

| `-m` | Short name | | Download |
|---|---|---|---|
| `qwen3-asr-1.7b` | `qwen` | 30 languages, more accurate, about half as fast as 0.6B | 2.8 GB |
| `qwen3-asr-0.6b` | `qwen-0.6b` | 30 languages | 1.2 GB |
| `cohere-transcribe-2` | `cohere` | Cohere's 2B model: 14 languages, for a GPU, slow on the CPU ([below](#cohere-transcribe-2)) | 2.3 GB |
| `cohere-transcribe-2-nano` | `cohere-nano` | 14 languages, fast, splits long audio itself | 0.5 GB |

The full name with `-bf16` (`qwen3-asr-1.7b-bf16`) is the model with its original weights
(4.7, 1.9, 4.3 and 0.9 GB). `1.7b`, `large`, `0.6b` and `cohere-2b` from earlier versions
still work.

The default is `qwen3-asr-1.7b` on Apple silicon and `qwen3-asr-0.6b` elsewhere. The
default device differs too: the GPU on Apple silicon, else the CPU. Name both where every
machine should do the same.

The four are 8-bit (GGUF Q8_0, from the
[quickasr organization](https://huggingface.co/quickasr) on Hugging Face): as accurate as
the original weights, with less memory ([performance.md](performance.md)).

Named models are fetched from Hugging Face with `curl` the first time they are used
(an interrupted download resumes; two processes wait for one another) into
`~/.cache/quickasr/models` (`$XDG_CACHE_HOME/quickasr`; Windows:
`%LOCALAPPDATA%\quickasr`). `quickasr models` lists them and what is downloaded,
`quickasr download <model>` fetches one ahead of time and prints its directory.
Each version of quickasr downloads a fixed revision of every model and checks the size and
SHA-256 of its files. Later only the sizes are looked at: a file in the cache of another
size (cut off, or put there by hand from another revision) counts as not downloaded and is
fetched again; use `-d` for such a model.
`-m` also takes a directory or a `.gguf` file, like `-d`: any Qwen3-ASR or Cohere
Transcribe 2 download. A model name always means the model in the cache; for a directory
called the same, write `./qwen3-asr-1.7b` or use `-d`.

`-d` and `-m` read these model formats:
- The official Hugging Face repositories (safetensors, BF16), and fine-tunes in the same
  layout: Qwen3-ASR (also the transformers-native `-hf` repositories) and Cohere
  Transcribe 2.
- GGUF as llama.cpp converts them: a directory with the model and its `mmproj` file, BF16
  or Q8_0 (for example [ggml-org/Qwen3-ASR-0.6B-GGUF](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF)).
  Q8_0 scores like the original weights and needs less memory
  ([performance.md](performance.md)). A Cohere GGUF without the CTC head (llama.cpp's
  converter leaves it out) runs, but streams with a cruder cut of its window
  ([MODEL.md](MODEL.md)).

  A directory may hold several models and mmproj files, as a whole repository with every
  precision does. quickasr then takes the largest model it can read (F32, F16, BF16 and
  Q8_0 weights; Q4 and the like are passed over) and the largest mmproj file that fits
  it, so BF16 before Q8_0; `--debug` shows which. To choose yourself, download only the
  pair you want, or give the files: `-m <model.gguf>` (or `-d`) and
  `--mmproj <mmproj.gguf>`. Without `--mmproj` the mmproj is looked for beside the model.

Environment: `QUICKASR_MODEL` sets the default for `-m`, `QUICKASR_MMPROJ` the one for
`--mmproj`, `QUICKASR_CACHE` the cache
directory, `HF_ENDPOINT` a Hugging Face mirror (e.g. `https://hf-mirror.com`).

Input: WAV files are read directly (PCM 8/16/24/32-bit or float, any sample rate and
channel count), as are MP3 and FLAC. Other audio and video formats (m4a, mp4, ogg, ...) are
decoded with `ffmpeg`, which must then be installed. `--stdin` (or `-`) reads a WAV
or raw s16le 16 kHz mono stream.

### Cohere Transcribe 2

[Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M parameters) and
[2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0): ar, de, el, en, es, fr, it,
ja, ko, nl, pl, pt, vi, zh. The model type is detected from the model files; the options
are those of Qwen3-ASR, with these differences:

- `--device gpu` runs the encoder and decoder through ggml; the CTC alignment and the
  stream logic stay on the CPU.
- `--language` takes a code (`ja`) or an English name (`Japanese`); without it the model
  detects the language. `--prompt` is not supported.
- Offline mode splits audio longer than 30 s at quiet points into chunks of up to 35 s, as
  the reference implementation does; `-S` is not used.
- Streaming works differently inside and takes fewer options:
  [streaming.md](streaming.md#how-cohere-transcribe-2-streams).

## Normal Mode (Default)

```bash
./quickasr -m qwen-0.6b -i recording.wav
```

This is the default mode, and defaults to `-S 0` (full-audio offline decode).
The model sees the entire recording in one shot, which is usually best for short/medium files.
For long files, memory/time grow with sequence length, so segmented mode (`-S 20` or similar) is often preferable.

Tokens stream to stdout as they are generated. By default, timing info is printed to stderr (`Inference: ...` and `Audio: ... (Xx realtime)`). Use `--silent` or `--debug` to control verbosity:

```bash
./quickasr -m qwen-0.6b -i audio.wav --silent    # no stderr output
./quickasr -m qwen-0.6b -i audio.wav --debug      # per-layer/per-chunk details
```

Token emission behavior depends on mode:
- With `-S 0`, text is emitted token-by-token as soon as each decode step produces it.
- With segmented mode (`-S > 0`), default behavior is still token-by-token ASAP.
- With segmented mode plus `--past-text yes`, boundary cleanup is enabled automatically and output is emitted once per segment after post-processing.

For very long files, decoder cost still grows with sequence history. Use `--stream` when you need incremental output while audio is arriving.

## Which Mode To Use (By File Length)

- **Up to ~60s**: use `-S 0` (which is the default) for best quality if speed is acceptable.
- **Large prerecorded files**: use segmented offline mode, e.g. `-S 20` (or `-S 30`, or even more).
- **Long live/continuous audio or low-latency UI needs**: use `--stream`.
- **Batch/offline file transcription**: prefer `-S 20`/`-S 30`; it is usually much faster than interactive `--stream`.
- **If segmented output drops/warps around boundaries**: try a different segment size and keep default `--past-text auto`.
- **If you want stronger continuity across segments/chunks**: try `--past-text yes` (can help continuity, can also cause drift on some files).

Large-file tradeoff summary:
- `-S 20`: offline segmented decode, usually best throughput on long files, stable memory, and token-by-token output.
- `-S 20 --past-text yes`: buffered per-segment output with boundary cleanup and continuity bias.
- `--stream`: incremental output while audio arrives, lower interaction latency, but usually higher total compute for full prerecorded files.

## Segment Splitting (`-S`)

```bash
./quickasr -m qwen-0.6b -i long_recording.wav -S 20
```

Splits audio into segments of ~N seconds, finding segment-cutting silence boundaries within a search window (`-W`, default 3 seconds). Segments are transcribed and concatenated.

Default segmented behavior (`-S > 0`) emits tokens ASAP, like full offline mode.

When `--past-text yes` is used, segmented mode switches to buffered per-segment emission and enables boundary post-processing:
- Split points are chosen near low-energy (silence-like) regions within the `-W` window to avoid cutting in the middle of words.
- If past-text conditioning causes a segment collapse (too short for its duration) or large duplicate span, that segment is retried without conditioning.
- If collapses keep happening, past-text conditioning is disabled for the remainder of the run.
- Boundary whitespace and spacing are normalized when segments are appended.

By default (`--past-text auto`), segmented mode does **not** use past-text conditioning. This is usually more stable on long files.
If you want extra continuity bias across boundaries, enable conditioning explicitly:

```bash
./quickasr -m qwen-0.6b -i lecture.wav -S 20 --past-text yes
```

If repeated conditioned segment collapses are detected, conditioning is disabled automatically for the rest of the run (fail-open behavior).

`--past-text` also applies to `--stream`, where `auto` means `yes`.

## Silence Skipping (`--skip-silence`)

```bash
./quickasr -m qwen-0.6b -i recording.wav --skip-silence
```

When enabled, long silent spans are removed before transcription (short pauses are kept). This reduces compute on recordings with long dead-air sections.

With live input (`--stdin --stream`) it is on by default (`--no-skip-silence` turns it off): a chunk is skipped only when none of its 30 ms frames rises above the noise floor, and the pause detection behind the flush and the pause reset uses the same frames. The noise floor is the quietest tenth of the last minute, but never closer than 10 dB to its loudest tenth: in live music that never gets quiet the floor would otherwise be the music itself, and singing would be skipped as silence. Decoding long silence wastes compute and can lose the sentence after the pause to a reset. Elsewhere it is off by default.

Tradeoffs:
- Useful for podcasts, meetings, and captured audio with long pauses.
- Can slightly alter timing-sensitive boundary behavior and punctuation.

## Subtitles (`--format srt`)

```bash
quickasr talk.mp4 -m cohere-nano --format srt > talk.srt
```

Prints SRT cues instead of plain text, as each segment is decoded. A cue is a sentence or part of
one: at most two lines of 42 columns (Chinese and Japanese: one line of about 20 characters) and
about 7 s; short sentences close together share one.

It needs a Cohere model (`-m cohere-nano` or `-m cohere`), whose CTC head times every character, and
so one of their [14 languages](#cohere-transcribe-2). Qwen3-ASR writes no times, and `--format srt`
is an error with it, as it is with `--stream` or a Cohere GGUF without the CTC head. The C API and
its bindings do not have it yet.

## GPU (`--device`)

```bash
make gpu
./quickasr -m qwen --stdin --stream --device gpu
```

With a `make gpu` build, `--device gpu` runs the encoder and decoder on the GPU through
ggml; the streaming logic is the same as on the CPU. On an Apple M1 Pro (14-core GPU) it
is 1.4-1.7x faster than the CPU path offline and about twice as fast with `--stream` (see
[performance.md](performance.md)), and a real-time stream leaves the CPU almost idle (5-7%
of one core; 20% for Cohere 2B).
Q8_0 weights are used on the device as they are (on Apple silicon read straight from the
model file, without a copy), others as f16; [performance.md](performance.md) has the
memory use.

The first run on a GPU is slower, while the system prepares the shaders. `--warmup` does this
ahead of time and exits:

- **Windows and Linux**: recommended once for each model before its first use, so that the
  first run does not stall: `quickasr --device gpu --warmup -m qwen` (or `-d <dir>`).
- **macOS**: optional, makes the first run a little faster; needs no model:
  `quickasr --device gpu --warmup`.

A GPU driver or system update may call for it again.

`--device` takes `cpu`, `gpu`, or a GPU name from `--list-devices`. The default is `gpu` on
Apple silicon (in a `make gpu` build) and `cpu` elsewhere, in the C API and its bindings too:
```text
$ quickasr --list-devices
cpu: CPU (6 threads)
MTL0: Apple M1 Pro (gpu, 10922 MiB free of 10922 MiB) [gpu, default]
```

For programs, `--list-devices json` prints the same as one JSON array; `default` marks
what runs without `--device`, `gpu_default` what `--device gpu` picks:
```text
$ quickasr --list-devices json
[{"name":"cpu","description":"CPU","type":"cpu","threads":6,"default":false,"gpu_default":false},{"name":"MTL0","description":"Apple M1 Pro","type":"gpu","free_mib":10922,"total_mib":10922,"default":true,"gpu_default":true}]
```

Notes:
- `gpu` is the first discrete GPU, else the first integrated one (marked `[gpu]` in the
  list); with several, name one (e.g. `--device Vulkan1`). With no GPU, or no Vulkan
  driver on Linux and Windows, `--device gpu` prints a notice and runs on the CPU; a
  name that matches no GPU is an error.
- `cpu` is this program's own CPU path, not ggml's CPU backend, which is 1.5-2.5x slower
  here (M1 Pro, same output).
- Without a `make gpu` build, `--device gpu` prints a notice and runs on the CPU.

## Language (`--language`)

```bash
./quickasr -m qwen-0.6b -i audio.wav --language Italian
```

Forces the model to transcribe (or translate) into the specified language by adding language tokens into the decoder prompt. If omitted, language is usually auto-detected from the audio. The 0.6b and 1.7b models can behave differently, with the smaller model being more likely to translate when forced into a different language than the source audio.

Example of this behavior:

```
$ ./quickasr -m qwen-0.6b -i samples/jfk.wav --language Italian --silent
E così, miei amici americani, chiedete non ciò che il vostro paese può
fare per voi, chiedete ciò che voi possiate fare per il vostro paese.
```

Supported languages: Chinese, English, Cantonese, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Korean, Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek, Romanian, Hungarian, Macedonian. Each can also be given by its code: `zh`, `en`, `yue`, `ar`, `de`, `fr`, `es`, `pt`, `id`, `it`, `ko`, `ru`, `th`, `vi`, `ja`, `tr`, `hi`, `ms`, `nl`, `sv`, `da`, `fi`, `pl`, `cs`, `fil`, `fa`, `el`, `ro`, `hu`, `mk`. A locale counts as its language: `zh-CN`, `en_US`, `zh-Hant-TW` (the region and script are ignored).

## System Prompt (`--prompt`)

```bash
./quickasr -m qwen-0.6b -i audio.wav --prompt "Preserve spelling: PostgreSQL, Redis, CUDA"
```

Injects a system prompt into the model's chat template. This slightly biases the model without changing the fundamental transcription behavior. Useful for:

- **Preserving technical terms**: `--prompt "Preserve spelling: PostgreSQL, CUDA, FFmpeg"`
- **Domain context**: `--prompt "This is a medical consultation about cardiology."`
- **Style hints**: `--prompt "Use formal punctuation and capitalization."`

The prompt is encoded once and prepended to every segment/chunk. Its effect is subtle — it nudges the model's token probabilities rather than forcing specific output.

## Reading Audio from Stdin

The **`--stdin` flag** reads audio from standard input. The format is auto-detected: if the data starts with a RIFF header it is parsed as WAV (any rate and channels, with `--stream` too), otherwise it is treated as **raw signed 16-bit little-endian, 16 kHz, mono** (`s16le`).

```bash
# Transcribe an MP3 file
ffmpeg -i podcast.mp3 -f s16le -ar 16000 -ac 1 - 2>/dev/null | \
    ./quickasr -m qwen-0.6b --stdin

# Pipe a WAV directly
cat recording.wav | ./quickasr -m qwen-0.6b --stdin

# Live transcription of a web radio stream
curl -sL http://stream.live.vc.bbcmedia.co.uk/bbc_world_service | \
    ffmpeg -i pipe:0 -ar 16000 -ac 1 -f s16le pipe:1 2>/dev/null | \
    ./quickasr -m qwen-0.6b --stdin --stream --monitor

# Same flow, but keep WAV framing on stdin
curl -sL http://stream.live.vc.bbcmedia.co.uk/bbc_world_service | \
    ffmpeg -i pipe:0 -f wav pipe:1 2>/dev/null | \
    ./quickasr -m qwen-0.6b --stdin --stream --monitor
```

To convert files to WAV format, just use ffmpeg:

    ffmpeg -i input.ogg output.wav

Example WAV files are under `samples/`: `jfk.wav`, `test_speech.wav` and clips from *Night of the Living Dead* (1968, public domain) in `samples/night_of_the_living_dead_1968/`.
