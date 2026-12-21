# quickasr

quickasr is a speech-to-text runtime for consumer hardware (laptops, desktops, small ARM boards), focused on latency, streaming latency above all: how soon text appears after it is spoken. It currently runs the [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) models (0.6B and 1.7B). The core is plain C with no dependencies beyond the C standard library and a BLAS implementation (Accelerate on macOS, OpenBLAS on Linux and Windows); `make gpu` adds an optional GPU path (Metal, Vulkan) through ggml.

quickasr started as a fork of [antirez/qwen-asr](https://github.com/antirez/qwen-asr).

## How Fast Is It?

Reference machine: **Apple M1 Pro** (16 GB). Compare yours with it to see what will run.

Speed is how many seconds of audio one second of computing transcribes: at 10x, a minute of
audio takes 6 s. For live audio anything above 1x keeps up. Measured with
`samples/night_of_the_living_dead_1968/119s_theres_supposed_to_be_another_broadcast.wav`
(119 s, in the repository), model loading excluded. Latency is how long after a word is
spoken it first shows, with speech fed in real time (180 s each of AISHELL-1 and
LibriSpeech test speech), streaming in the default 2 s chunks.

| | Offline | Streaming | Live latency, p50 (Chinese / English) |
|---|---|---|---|
| Qwen3-ASR 0.6B, CPU | 14.7x | 4.3x | 1.35 / 1.58 s |
| Qwen3-ASR 0.6B, GPU | 24.8x | 10.1x | 1.11 / 1.30 s |
| Qwen3-ASR 1.7B, CPU | 7.1x | 1.9x | 1.96 / 2.22 s |
| Qwen3-ASR 1.7B, GPU | 11.8x | 4.9x | 1.29 / 1.46 s |
| Cohere Transcribe 2 Nano, CPU | 61x | 9.9x | 0.98 / 1.17 s |
| Cohere Transcribe 2 Nano, GPU | 89x | 18.3x | 0.93 / 1.08 s |
| Cohere Transcribe 2 2B, CPU | 17.7x | 2.3x | 1.65 / 1.74 s |
| Cohere Transcribe 2 2B, GPU | 29x | 5.0x | 1.26 / 1.37 s |

Offline is in segments of about 30 s (`-S 30` for Qwen3-ASR; Cohere models always split at
quiet points). Streaming decodes the recent audio again at every chunk to keep the text
stable, so it costs more than offline. Halving the chunk (`--stream-chunk-sec 1`) about
halves the latency and doubles the work: Nano on the GPU goes from 18.3x to 10.1x and from
1.08 s to 0.56 s (English), Qwen3-ASR 1.7B on the GPU from 4.9x to 3.2x and from 1.29 s to
0.62 s. A setup with speed to spare can show text sooner that way.

All numbers, how they were measured and memory use are in
[docs/performance.md](docs/performance.md) and [docs/cohere.md](docs/cohere.md).

## Which Model?

Error rates when streaming (GPU, 2 s chunks, language set; lower is better):

| | Qwen3-ASR 0.6B | Qwen3-ASR 1.7B | Cohere Nano | Cohere 2B |
|---|---|---|---|---|
| Japanese conversations (CER) | 14.3% | 11.1% | 8.5% | **7.2%** |
| Japanese, FLEURS (CER) | 9.6% | 6.0% | 5.3% | **3.3%** |
| Korean, FLEURS (CER) | 4.9% | 3.7% | 3.1% | **2.2%** |
| Chinese, FLEURS (CER) | 10.1% | 9.1% | 9.8% | **8.0%** |
| Chinese, AISHELL-1 (CER) | 1.9% | **1.2%** | 4.2% | 2.7% |
| Cantonese, FLEURS (CER) | 6.9% | **5.5%** | not supported | not supported |
| English, LibriSpeech (WER) | 3.2% | 2.9% | 2.9% | **2.8%** |
| German / Spanish / French, FLEURS (WER) | 6.8 / 6.1 / 10.0% | 4.0 / 5.0 / 9.2% | 4.9 / 4.6 / 6.3% | **3.8 / 3.8 / 5.0%** |

- **Japanese, Korean**: Cohere. Nano is the light choice and beats Qwen3-ASR 1.7B; 2B is
  the most accurate, on a GPU.
- **English, German, Spanish, French**: Cohere 2B on a GPU. Nano is the light choice here
  too: level with Qwen3-ASR 1.7B in English, ahead in Spanish and French, behind in German.
- **Chinese**: Qwen3-ASR 1.7B or Cohere 2B; Nano falls behind on read Mandarin.
- **Cantonese and the other languages only Qwen3-ASR has**: Qwen3-ASR, 1.7B where the
  machine allows it.
- **Weak CPU, no GPU**: Nano (its languages) or Qwen3-ASR 0.6B.

The Japanese conversations are 66 hand-annotated clips (93 min); FLEURS is about 8 min per
language, LibriSpeech 10 min each of test-clean and test-other, AISHELL-1 10 min.

## Install

Prebuilt binaries via npm (Linux x86-64/arm64, macOS 13.3+, Windows x86-64):
```bash
npm install -g quickasr
```

Or without Node: download `quickasr-<version>-<platform>.tar.gz` (Windows: `.zip`) from
[GitHub Releases](https://github.com/nexustar/quickasr/releases), extract it, and put the
folder on `PATH` (keep its files together: on Linux and Windows the GPU libraries sit
next to the binary). A macOS browser download is quarantined; clear it with
`xattr -d com.apple.quarantine quickasr`.

Or build from source:
```bash
make blas       # CPU (Accelerate on macOS; on Linux first: apt install libopenblas-dev)
make gpu        # CPU plus --device gpu (Metal on macOS, Vulkan elsewhere; needs CMake,
                # and on macOS the Metal Toolchain: xcodebuild -downloadComponent MetalToolchain)
```

The model is downloaded on first use (the int8 copy of
[0.6B](https://huggingface.co/quickasr/Qwen3-ASR-0.6B-q8), 1.2 GB) into
`~/.cache/quickasr`; `-m 1.7b` picks the [1.7B](https://huggingface.co/quickasr/Qwen3-ASR-1.7B-q8)
one, more accurate and about half as fast. `quickasr models` lists them, and
`quickasr download 1.7b` fetches one ahead of time. `-d <dir>` takes a model directory
instead, e.g. from `./download_model.sh` (interactive, original bf16 weights too).

quickasr also runs Cohere Transcribe 2 (Nano, 456M, and 2B; 14 languages), on the CPU or
the GPU: `-m cohere-nano` (0.9 GB) or `-m cohere` (4.3 GB); see [docs/cohere.md](docs/cohere.md).
```bash
quickasr --stdin --stream -m cohere-nano --language ja
```

## Usage

```bash
# Transcribe a file (text streams to stdout as it is decoded); WAV directly,
# other audio and video formats through ffmpeg
quickasr audio.m4a
quickasr meeting.mp4 -m 1.7b --language zh

# A WAV or raw 16 kHz s16le stream on stdin
ffmpeg -i audio.mp3 -f s16le -ar 16000 -ac 1 - 2>/dev/null | \
    ./quickasr -d qwen3-asr-0.6b --stdin

# Live microphone (macOS): streaming mode, on the GPU
ffmpeg -f avfoundation -i ":0" -ar 16000 -ac 1 -f s16le - 2>/dev/null | \
    ./quickasr -d qwen3-asr-1.7b --stdin --stream --device gpu

# Long recordings: segmented offline mode (much faster than --stream for files)
./quickasr -d qwen3-asr-0.6b -i lecture.wav -S 30
```

For applications, `--stream-json` prints one object per line: `commit` is final text to
append, `tail` is a provisional guess to show and replace:
```
{"commit":"And so, my fellow","tail":" Americans, ask not."}
{"commit":" Americans, ask not what your","tail":" country can do."}
```

Common options:

| Option | |
|---|---|
| `--stream` | Streaming mode: 2 s chunks (`--stream-chunk-sec`), text as soon as it is stable |
| `--stream-json` | JSON lines with `commit` / `tail` (with `--stream`) |
| `--device cpu\|gpu\|<name>` | Where to run; `--list-devices` lists the GPUs |
| `-S <secs>` | Segmented offline mode for long files |
| `--language <name>` | Force the language (otherwise auto-detected), e.g. `Chinese`, `English` |
| `--prompt <text>` | System prompt to bias spelling, e.g. `"Preserve spelling: PostgreSQL"` |
| `--skip-silence` | Skip silent audio; on by default with `--stdin --stream` (`--no-skip-silence` turns it off) |
| `--speech-gate <p>` | With `--stream` and `--language`: skip steps the model itself calls speech-free, so noise is not written as text (default `0.5`, `0` turns it off) |
| `--silent` / `--debug` | Only the text on stdout / verbose diagnostics on stderr |

`quickasr -h` shows the common options, `quickasr --help-all` every one. `./quickasr quantize <model_dir> <out_dir>` writes an
int8 copy of a model, smaller and lighter on memory, on the CPU and the GPU.

## From AI Agents

Models without audio input (Claude, ...) can transcribe with quickasr. For Claude Code,
install the [skill](skills/quickasr/SKILL.md), which tells it when and how:
```bash
mkdir -p ~/.claude/skills/quickasr
curl -fsSL https://raw.githubusercontent.com/nexustar/quickasr/main/skills/quickasr/SKILL.md \
    -o ~/.claude/skills/quickasr/SKILL.md
```
Other agents: tell them to run `npx -y quickasr <file> --silent` and read stdout.

## Documentation

- [docs/streaming.md](docs/streaming.md): how streaming works, defaults, `--stream-json` and its event log, picking `--stream-chunk-sec`, `--monitor`
- [docs/usage.md](docs/usage.md): offline and segmented modes, `--past-text`, silence skipping, GPU devices, int8 models, language, prompt, stdin
- [docs/performance.md](docs/performance.md): all benchmarks and memory use
- [docs/c-api.md](docs/c-api.md): the C library (`quickasr.h`, `make lib`) for embedding quickasr
- [docs/development.md](docs/development.md): building (Linux, Windows, Vulkan), npm packages and releases, regression tests
- [docs/cohere.md](docs/cohere.md): Cohere Transcribe 2 models, results, how their streaming works
- [MODEL.md](MODEL.md): model architecture and weight format

## License

MIT
