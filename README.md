# quickasr

quickasr is a speech-to-text runtime for consumer hardware, focused on latency, streaming latency above all: how soon text appears after it is spoken. It runs the [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) models (0.6B and 1.7B) and [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Nano and 2B).

On the CPU it is plain C with its own NEON and AVX kernels plus BLAS (Accelerate on macOS,
OpenBLAS on Linux and Windows); on the GPU it uses ggml (Metal on macOS, Vulkan elsewhere).
The lighter models keep up with live speech on most recent laptops and desktops
([How Fast Is It?](#how-fast-is-it)).

## Install

Prebuilt binaries via npm (Linux x86-64/arm64, macOS 13.3+, Windows x86-64):
```bash
npm install -g quickasr       # or, with Python: uv tool install quickasr (pip install quickasr)
quickasr audio.mp3            # the text goes to stdout
```

Or without Node: download `quickasr-<version>-<platform>.tar.gz` (Windows: `.zip`) from
[GitHub Releases](https://github.com/nexustar/quickasr/releases), extract it, and put the
folder on `PATH`. A macOS browser download is quarantined; clear it with
`xattr -d com.apple.quarantine quickasr`.

Or build from source:
```bash
make blas       # CPU (Accelerate on macOS; on Linux first: apt install libopenblas-dev)
make gpu        # CPU plus --device gpu (Metal on macOS, Vulkan elsewhere; needs CMake,
                # and on macOS the Metal Toolchain: xcodebuild -downloadComponent MetalToolchain)
```

The model is downloaded on first use into `~/.cache/quickasr`: Qwen3-ASR 1.7B on Apple
silicon, 0.6B elsewhere; `-m` picks another. `quickasr models` lists them, and
`quickasr download qwen` fetches one ahead of time. `-d <dir>` takes a model directory
instead: an official Hugging Face download or a GGUF model with its
mmproj file ([docs/usage.md](docs/usage.md#models-and-input)).

## Usage

```bash
# Transcribe a file (text streams to stdout as it is decoded); WAV, MP3 and FLAC directly,
# other audio and video formats through ffmpeg
quickasr audio.m4a
quickasr meeting.mp4 -m qwen --language zh

# A WAV (any rate) or raw 16 kHz mono s16le stream on stdin
ffmpeg -i audio.mp3 -f s16le -ar 16000 -ac 1 - 2>/dev/null | \
    quickasr -m qwen-0.6b --stdin

# Live microphone (macOS): streaming mode, on the GPU
ffmpeg -f avfoundation -i ":0" -ar 16000 -ac 1 -f s16le - 2>/dev/null | \
    quickasr -m qwen --stdin --stream --device gpu

# Long recordings are decoded in segments (much faster than --stream for files)
quickasr lecture.wav -m qwen-0.6b

# Subtitles (docs/usage.md#subtitles---format-srt)
quickasr talk.mp4 -m cohere-nano --format srt > talk.srt
```

For applications, `--stream-json` prints one object per line: `commit` is final text to
append, `tail` is a provisional guess to show and replace:
```
{"commit":"And so, my fellow","tail":" Americans, ask not."}
{"commit":" Americans, ask not what your","tail":" country can do."}
```
If it fails, the last line is `{"error":{"code":"...","message":"..."}}`
([codes](docs/streaming.md#errors)).

Common options:

| Option | |
|---|---|
| `--stream` | Streaming mode: 2 s chunks (`--stream-chunk-sec`), text as soon as it is stable |
| `--stream-json` | JSON lines with `commit` / `tail` (with `--stream`) |
| `--device cpu\|gpu\|<name>` | Where to run (default: `gpu` on Apple silicon, else `cpu`); `--list-devices` lists the GPUs |
| `-S <secs>` | Segment length for files (default: 30 for those over a minute, shorter ones at once) |
| `--format srt` | Subtitles instead of plain text (Cohere models, offline) |
| `--language <name>` | Force the language (otherwise auto-detected), e.g. `Chinese`, `English` |
| `--prompt <text>` | System prompt to bias spelling, e.g. `"Preserve spelling: PostgreSQL"` |
| `--skip-silence` | Skip silent audio; on by default with `--stdin --stream` (`--no-skip-silence` turns it off) |
| `--speech-gate <p>` | With `--stream` and `--language`: skip steps the model itself calls speech-free, so noise is not written as text (default `0.5`, `0` turns it off) |
| `--silent` / `--debug` | Only the text on stdout / verbose diagnostics on stderr |

`quickasr -h` shows the common options, `quickasr --help-all` every one.

## Which Model?

**TL;DR**: use `-m qwen` for better Chinese and more languages; otherwise use `-m cohere`,
which is more accurate and faster in its [14 languages](docs/usage.md#cohere-transcribe-2).
Without a GPU, use their lighter versions: `-m qwen-0.6b` and `-m cohere-nano`.

Error rates when streaming (GPU, 2 s chunks, language set; lower is better):

| | Qwen3-ASR 0.6B | Qwen3-ASR 1.7B | Cohere Nano | Cohere 2B |
|---|---|---|---|---|
| Japanese conversations (CER) | 14.3% | 10.8% | 8.1% | **6.6%** |
| Japanese, FLEURS (CER) | 9.5% | 6.3% | 5.2% | **3.1%** |
| Korean, FLEURS (CER) | 5.3% | 3.7% | 3.0% | **2.1%** |
| Chinese, FLEURS (CER) | 10.1% | 9.4% | 9.8% | **7.8%** |
| Chinese, AISHELL-1 (CER) | 1.9% | **1.2%** | 4.0% | 2.5% |
| Cantonese, FLEURS (CER) | 6.9% | **5.5%** | not supported | not supported |
| English, LibriSpeech (WER) | 3.2% | 2.9% | 2.9% | **2.7%** |
| German / Spanish / French, FLEURS (WER) | 5.9 / 6.1 / 9.9% | **3.9** / 4.9 / 9.4% | 5.0 / 4.6 / 6.5% | 4.0 / **3.9** / **5.1**% |
| Download, Q8_0 | 1.2 GB | 2.8 GB | 0.5 GB | 2.3 GB |

All columns are the Q8_0 models, which score like the original weights (the gap on these
sets is at most about one point, in either direction). The test sets are described in
[docs/performance.md](docs/performance.md#model-formats).

## How Fast Is It?

Reference machine: **Apple M1 Pro** (16 GB), with the 8-bit models (GGUF Q8_0), the
recommended ones.

- **Speed**: seconds of audio transcribed per second of computing. At 10x a minute of audio
  takes 6 s; live audio needs more than 1x.
- **Latency**: how long after a word is spoken it first shows, with speech fed in real time
  in the default 2 s chunks.
- **Memory**: the most the process used while streaming, model included.

| | Offline | Streaming | Live latency, p50 (Chinese / English) | Memory |
|---|---|---|---|---|
| Qwen3-ASR 0.6B, CPU | 17.9x | 4.5x | 1.29 / 1.53 s | 1.5 GB |
| Qwen3-ASR 0.6B, GPU | 27.0x | 9.4x | 1.09 / 1.31 s | 1.3 GB |
| Qwen3-ASR 1.7B, CPU | 9.5x | 2.1x | 1.77 / 2.02 s | 3.2 GB |
| Qwen3-ASR 1.7B, GPU | 16.0x | 5.1x | 1.23 / 1.43 s | 2.8 GB |
| Cohere Transcribe 2 Nano, CPU | 63x | 9.0x | 0.95 / 1.13 s | 0.9 GB |
| Cohere Transcribe 2 Nano, GPU | 88x | 16.7x | 0.89 / 1.06 s | 0.7 GB |
| Cohere Transcribe 2 2B, CPU | 18.6x | 2.2x | 1.59 / 1.71 s | 2.6 GB |
| Cohere Transcribe 2 2B, GPU | 29.4x | 4.9x | 1.23 / 1.35 s | 2.4 GB |

Offline is in segments of about 30 s. Streaming decodes the recent audio again at every
chunk to keep the text stable, so it costs more; `--stream-chunk-sec 1` about halves the
latency and doubles the work. The original weights (BF16) are as accurate, take up to
twice the memory, and are somewhat slower on the CPU. How these were measured, and all the
numbers: [docs/performance.md](docs/performance.md).

## Not Planned

- **More models**, unless one is significantly better. Qwen3-ASR 0.6B and Cohere Nano are
  optimized to run smoothly even on low-end devices, and none of the many other models we
  tested did as well overall.
- **CUDA or ROCm**. They are heavy dependencies, and Vulkan is fast enough.

## From AI Agents

Models without audio input (Claude, ...) can transcribe with quickasr. For Claude Code,
install the [skill](skills/quickasr/SKILL.md), which tells it when and how:
```bash
mkdir -p ~/.claude/skills/quickasr
curl -fsSL https://raw.githubusercontent.com/nexustar/quickasr/main/skills/quickasr/SKILL.md \
    -o ~/.claude/skills/quickasr/SKILL.md
```
Other agents: tell them to run `npx -y quickasr <file> --silent` and read stdout.

## As a Library

The same engine runs in-process, offline or streaming (push audio as it arrives, read
committed and provisional text):

```js
// Node (npm install quickasr): prebuilt, CPU and GPU
const { Model, downloadModel } = require('quickasr');
const model = await Model.load(await downloadModel('qwen-0.6b'), { device: 'gpu' });
console.log(await model.transcribe('talk.wav'));
const stream = model.stream({ language: 'en' });
mic.on('data', (pcm) => stream.push(pcm));         // s16le Buffer, Int16Array or Float32Array
for await (const { commit, tail } of stream) { /* commit: final; tail: provisional */ }
```

```python
# Python (pip install quickasr): prebuilt, CPU and GPU
import quickasr
model = quickasr.Model(quickasr.download_model("qwen-0.6b"), device="gpu")
print(model.transcribe("talk.wav"))
with model.stream(language="en") as stream:        # stream.push(samples), stream.finish()
    for commit, tail in stream: ...                # commit: final; tail: provisional
```

```go
// Go (go get github.com/nexustar/quickasr): cgo, Accelerate or OpenBLAS
path, _ := quickasr.DownloadModel(ctx, "qwen-0.6b", nil)
m, _ := quickasr.LoadModel(path, nil)
text, _ := m.TranscribeWAV(ctx, "talk.wav", nil)                 // Transcribe, TranscribeInt16: samples
s, _ := m.StartStream(&quickasr.StreamOptions{Language: "en"})   // s.Push(samples), s.Finish()
for u, err := range s.Updates(ctx) { /* u.Commit: final; u.Tail: provisional */ }
```

```rust
// Rust (cargo add quickasr): built from source, Accelerate or OpenBLAS
let model = quickasr::Model::load(quickasr::download_model("qwen-0.6b", Default::default())?, &Default::default())?;
let text = model.transcribe_wav("talk.wav", &Default::default())?;   // transcribe, transcribe_i16: samples
let stream = model.stream(&Default::default())?;   // stream.push(&samples)?, stream.finish()?
for update in stream.updates() { /* update?.commit: final; .tail: provisional */ }
```

In all of them:

- **Models**: `downloadModel` (`findModel`: without downloading) takes the names of `-m`;
  loading takes a path (your own model directory too).
- **Audio**: a WAV file or mono samples, 16 kHz unless `sampleRate` says otherwise. Other
  formats are the CLI's (MP3 and FLAC itself, the rest through ffmpeg).
- **Device**: as in the CLI, the GPU by default on Apple silicon, else the CPU. The npm and Python
  packages have the GPU path; Go and Rust build the CPU one from source. For the GPU, Rust has the
  `gpu` feature, or links the library of a [release](https://github.com/nexustar/quickasr/releases)
  (`QUICKASR_DIR`); Go links an installed library (`-tags quickasr_system`).
- **Concurrency**: a model runs one transcription or stream at a time, or up to
  `maxConcurrent` of them on one copy of the weights ([docs/c-api.md](docs/c-api.md#concurrency)).

C: [docs/c-api.md](docs/c-api.md). Rust, what building needs: [bindings/rust](bindings/rust/README.md).

## Documentation

- [docs/streaming.md](docs/streaming.md): how streaming works (Qwen3-ASR and Cohere), defaults, `--stream-json` and its event log, picking `--stream-chunk-sec`, `--monitor`
- [docs/usage.md](docs/usage.md): models and their formats (GGUF too), Cohere's differences, offline and segmented modes, `--past-text`, silence skipping, GPU devices, language, prompt, stdin
- [docs/performance.md](docs/performance.md): all benchmarks and memory use
- [docs/c-api.md](docs/c-api.md): the C library (`quickasr.h`, `make lib`) for embedding quickasr
- [docs/development.md](docs/development.md): building (Linux, Windows, Vulkan), npm packages and releases, regression tests, debug switches
- [docs/MODEL.md](docs/MODEL.md): model architecture and weight formats (safetensors, GGUF)

## Credits

quickasr started as a fork of [antirez/qwen-asr](https://github.com/antirez/qwen-asr).
