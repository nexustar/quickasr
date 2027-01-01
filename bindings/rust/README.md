# quickasr

Rust library of [quickasr](https://github.com/nexustar/quickasr), low-latency speech to
text for consumer hardware with the Qwen3-ASR (0.6B / 1.7B) and Cohere Transcribe 2
models. It runs in-process and offline, on the CPU or the GPU (Metal, Vulkan).

```sh
cargo add quickasr
```

```rust
use quickasr::{Model, ModelOptions, TranscribeOptions};

let path = quickasr::download_model("qwen-0.6b", Default::default())?;
let model = Model::load(path, &ModelOptions::default())?;
let text = model.transcribe_wav("talk.wav", &TranscribeOptions::default())?;
```

`download_model` keeps the model in the cache of the `quickasr` CLI and downloads it only
once; `Model::load` takes any model directory or `.gguf` file. Audio other than WAV is for
you to decode: `transcribe` and `transcribe_i16` take mono samples.

Live audio:

```rust
use quickasr::StreamOptions;

let stream = model.stream(&StreamOptions::default())?;
std::thread::scope(|s| {
    s.spawn(|| {
        for samples in audio {    // chunks of 16 kHz mono f32, as they arrive
            stream.push(&samples)?;
        }
        stream.finish()
    });
    for update in stream.updates() {
        let update = update?;     // update.commit: final text to append; update.tail: provisional rest
    }
    Ok::<(), quickasr::Error>(())
})?;
```

A model runs one transcription or stream at a time; another fails with `Status::Busy`. With
`ModelOptions { max_concurrent: n, .. }` it runs up to `n`, on one copy of the weights.

## Building

By default the crate compiles quickasr's C code for the CPU. That takes a C compiler, and on
Linux OpenBLAS (`apt install libopenblas-dev`).

For the GPU, either:

- link the prebuilt library: unpack `libquickasr-<version>-<platform>`, of the same version as the
  crate, from the [releases](https://github.com/nexustar/quickasr/releases) and set the environment
  variable `QUICKASR_DIR` to its directory (Intel Macs: CPU only);
- or build it from source with the `gpu` feature, which needs CMake, on Linux also `patch` and Python.

On Windows use the prebuilt library, for the CPU too, and ship its `quickasr.dll` with your
program. The MSVC toolchain cannot build the C code.

More on this and the whole API: [docs.rs/quickasr](https://docs.rs/quickasr).
