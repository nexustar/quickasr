# quickasr

Prebuilt CLI for [quickasr](https://github.com/nexustar/quickasr), a
low-latency speech-to-text runtime for consumer hardware, running the
Qwen3-ASR (0.6B / 1.7B) models.

## Install

```bash
npm install -g quickasr
```

Supported platforms:

- Linux x86-64 with AVX2/FMA (x86-64-v3, Haswell or newer), glibc >= 2.28.
- Linux arm64 with ARMv8.2 (Cortex-A55/A76 or newer, e.g. Raspberry Pi 5,
  Neoverse servers, Apple Silicon under Asahi Linux), glibc >= 2.28.
  Raspberry Pi 3/4 are not supported.
- On Linux, OpenBLAS is statically linked; the only other runtime dependency
  is libstdc++ (for the bundled ggml libraries). `--device gpu` runs on the
  GPU through Vulkan when the system has a Vulkan driver (`libvulkan.so.1`), and
  on the CPU otherwise.
- macOS 13.3+ on Apple Silicon or Intel (every Intel Mac that runs macOS 13
  has the AVX2/FMA the binary needs), using the system Accelerate framework.
  On Apple Silicon it runs on the GPU (Metal) by default; `--device cpu` uses
  the CPU.
- Windows x86-64 with AVX2/FMA (x86-64-v3, Haswell or newer). OpenBLAS and
  the MinGW runtime are statically linked; no DLLs to install.
  `--device gpu` runs on the GPU through Vulkan (included with current GPU
  drivers).
- With several GPUs, `quickasr --list-devices` lists them and
  `--device <name>` (e.g. `Vulkan1`) picks one instead of the default.

The binary for each platform is in its own package (`@quickasr/darwin-arm64`,
`@quickasr/linux-x64`, ...), an optional dependency of `quickasr`; npm
installs only the one for the machine.

## Usage

```bash
quickasr audio.m4a                    # WAV directly, other formats through ffmpeg
quickasr meeting.mp4 -m qwen --language zh
cat audio.wav | quickasr --stdin
quickasr -h
```

The model is downloaded on first use (Apple Silicon: Qwen3-ASR 1.7B, 2.8 GB;
elsewhere 0.6B, 1.2 GB; `-m` picks another) into
`~/.cache/quickasr` (Windows: `%LOCALAPPDATA%\quickasr`; `QUICKASR_CACHE` moves it).
`quickasr models` lists the models, `-d <dir>` takes a model directory instead.

See the [repository README](https://github.com/nexustar/quickasr#readme) for
all options (segmented mode, streaming, language forcing, ...).

## From Node

Programs that run the binary themselves (rather than through the `quickasr`
launcher) can get its path:

```js
const { binaryPath } = require('quickasr');

const bin = binaryPath();  // e.g. .../node_modules/@quickasr/darwin-arm64/quickasr
```

`binaryPath()` picks the arm64 binary for x64 Node under Rosetta, and throws
an Error with `code` `QUICKASR_UNSUPPORTED_PLATFORM` (no binary for this
OS / CPU architecture) or `QUICKASR_UNSUPPORTED_CPU` (CPU below the build
baseline) when none can run here, for example when optional dependencies
were not installed (`--omit=optional`). Add the package to
`optionalDependencies` so installs on other platforms still succeed.

## License

MIT. The Linux and Windows binaries statically link OpenBLAS (BSD-3-Clause,
see `LICENSE-OpenBLAS` in their packages); the Apple Silicon binary statically
links ggml (MIT, see `LICENSE-ggml`).
