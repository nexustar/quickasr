# quickasr

Prebuilt CLI and Node library of [quickasr](https://github.com/nexustar/quickasr), a
low-latency speech-to-text runtime for consumer hardware, running the
Qwen3-ASR (0.6B / 1.7B) and Cohere Transcribe 2 (Nano / 2B) models.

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
  is libstdc++. `--device gpu` runs on the GPU through Vulkan when the system has
  a Vulkan driver (`libvulkan.so.1`), and on the CPU otherwise.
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
quickasr audio.m4a                    # WAV, MP3 and FLAC directly, others through ffmpeg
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

The library runs in-process (a Node-API addon next to the binary in the platform
package; Node 16+, Electron); types are in `index.d.ts`:

```js
const { Model, downloadModel } = require('quickasr');

const path = await downloadModel('qwen-0.6b');              // once, then found in the cache; or your own model dir
const model = await Model.load(path, { device: 'gpu' });    // default: gpu on Apple silicon, else cpu
const text = await model.transcribe('talk.wav', {           // or mono samples: Float32Array, Int16Array (16 kHz, or sampleRate)
  signal: AbortSignal.timeout(60_000),                      // optional
});

const stream = model.stream({ language: 'en' });            // live audio
mic.on('data', (pcm) => stream.push(pcm));                  // Buffer of s16le, Int16Array or Float32Array
mic.on('end', () => stream.finish());
for await (const { commit, tail } of stream) {
  // commit: final text to append; tail: provisional rest, replaces the last one
}
model.close();
```

Decoding runs on its own threads; `push()` never blocks. It takes samples only: skip the
header of a WAV. `stream.next(timeoutMs)` rejects with `QUICKASR_TIMEOUT` when no update
comes in time. A `signal` stops one transcription or download, `stream.cancel()` a
stream, `model.cancel()` whatever runs on the model. `findModel(name)` only looks in the
cache (`QUICKASR_ERR_NOT_FOUND`); `listModels()` gives the names, sizes and what is
downloaded, and `downloadModel(name, { onProgress: (done, total) => … })` reports how far
it is. Audio other than WAV is for you to decode: the library takes samples (only the CLI
reads other formats).

A model runs one transcription or stream at a time; until it is over, another one fails with
`code` `QUICKASR_ERR_BUSY`. For more, on the same copy of the weights, load it with
`{ maxConcurrent: n }`; they share the CPU threads and the GPU. A transcription holds one
of libuv's threads, of which there are 4: set `UV_THREADPOOL_SIZE` higher to run that many.

`stream.close()` on a stream that is still decoding waits for the step in progress, and
blocks the event loop meanwhile (up to 0.2 s on an M1 Pro's CPU, more on slower machines);
so does `model.close()` with a stream running. (Leaving a `for await` early closes the
stream without blocking.) Where that matters, as in a server, cancel the stream and read it to its end first; `close()` then
returns at once:

```js
stream.cancel();                                 // text not committed yet is dropped; finish() keeps it
while ((await stream.next()) !== null) {}        // or let the for await loop that reads it end
stream.close();
```

The library reports to stderr: errors, and more with `setLogLevel(1)`.
`setLogCallback((line) => …)` gets these messages instead.

Errors carry `code` and `status` from the C API ([docs/c-api.md](https://github.com/nexustar/quickasr/blob/main/docs/c-api.md)).

Programs that run the binary themselves (rather than through the `quickasr`
launcher) can get its path:

```js
const { binaryPath } = require('quickasr');

const bin = binaryPath();  // e.g. .../node_modules/@quickasr/darwin-arm64/quickasr
```

Run it where it is: the engine is in the library next to it, which the Node API uses too.
(The CLI of the [GitHub releases](https://github.com/nexustar/quickasr/releases) is a program of its own.)

`binaryPath()` picks the arm64 binary for x64 Node under Rosetta, and throws
an Error with `code` `QUICKASR_UNSUPPORTED_PLATFORM` (no binary for this
OS / CPU architecture) or `QUICKASR_UNSUPPORTED_CPU` (CPU below the build
baseline) when none can run here, for example when optional dependencies
were not installed (`--omit=optional`). Add the package to
`optionalDependencies` so installs on other platforms still succeed.

## License

MIT. What the binaries link in (ggml; on Linux and Windows also OpenBLAS, Shaderc
and more) is listed with its licenses in `THIRD-PARTY-LICENSES` in their packages.
