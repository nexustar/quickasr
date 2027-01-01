# quickasr

Python library of [quickasr](https://github.com/nexustar/quickasr), low-latency
speech to text for consumer hardware with the Qwen3-ASR (0.6B / 1.7B) and Cohere
Transcribe 2 models. It runs in-process, on the CPU or the GPU (Metal, Vulkan), and
needs no other packages.

```python
import quickasr

model = quickasr.Model(quickasr.download_model("qwen-0.6b"), device="gpu")  # default: "gpu" on Apple silicon, else "cpu"
text = model.transcribe("talk.wav", language="en")    # or mono samples (numpy, array; 16 kHz, or sample_rate=)
```

`download_model` keeps the model in the cache of the `quickasr` CLI and downloads it
only once (`progress=` reports how far it is, `models()` lists the names); `Model` takes any
model directory or `.gguf` file. Audio other than WAV is for you to decode: the library takes
samples (only the CLI reads other formats).

The package has the `quickasr` command too: `quickasr talk.mp3`, or without installing
`uvx quickasr talk.mp3`.

Live audio, here from [sounddevice](https://pypi.org/project/sounddevice/):

```python
with model.stream() as stream, sounddevice.InputStream(
    samplerate=16000, channels=1, callback=lambda data, *_: stream.push(data)
):
    for commit, tail in stream:
        ...   # commit: final text to append; tail: provisional rest, replaces the last one
```

`push()` never waits, and may be called from another thread than the one that reads;
`finish()` ends the input. A model runs one transcription or stream at a time (another
raises `BusyError`), or as many as `Model(..., max_concurrent=n)` says, from different
threads and on one copy of the weights. A `CancelToken`, or Ctrl-C, stops a transcription or a
download. Failures raise `quickasr.Error`, with the C API's status in `code`. With asyncio,
use `asyncio.to_thread(model.transcribe, ...)`.

Wheels: macOS 13.3+ (Apple silicon; Intel, CPU only), Linux x86-64 with AVX2 and arm64
with ARMv8.2 (glibc 2.28+), Windows x86-64 with AVX2. Elsewhere, or for your own build,
`make lib` in the repository and set `QUICKASR_LIBRARY` to the library's path.
