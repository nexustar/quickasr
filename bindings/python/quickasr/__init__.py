"""Speech to text on this machine: Qwen3-ASR and Cohere Transcribe 2, offline and streaming.

    import quickasr

    model = quickasr.Model(quickasr.download_model("qwen-0.6b"), device="gpu")
    print(model.transcribe("talk.wav"))

    with model.stream(language="en") as stream:
        ...                               # stream.push(samples) from the audio thread,
        for update in stream:             # stream.finish() at its end
            print(update.commit, update.tail)

Audio is mono, 16 kHz unless sample_rate says otherwise. Times are in seconds; an option left at None has the library's
default. Calls that wait release the GIL, and Ctrl-C stops them. A model runs max_concurrent
transcriptions and streams at a time (default 1); another raises BusyError.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import math
import os
import sys
import threading
import time
from array import array
from contextlib import contextmanager
from ctypes import byref, c_char_p, c_float, c_int, c_int16, c_size_t, c_void_p
from typing import Any, Callable, Iterator, NamedTuple, Optional, TypeVar, Union

from . import _lib
from ._lib import BusyError, CancelledError, Error, NotFoundError, check, lib, params, take_string

__all__ = [
    "BusyError", "CancelToken", "CancelledError", "Device", "Error", "Model", "ModelInfo",
    "NotFoundError", "Stats", "Stream", "Update", "decode_wav", "devices", "download_model",
    "find_model", "language_code", "language_name", "models", "read_wav",
    "set_log_callback", "set_log_level", "set_threads", "version",
]

_T = TypeVar("_T")
_Path = Union[str, "os.PathLike[str]"]


class Device(NamedTuple):
    """A device a model can load on; ``name`` is what Model's ``device`` takes."""

    name: str
    description: str
    type: str  #: "cpu", "gpu" or "igpu"


class ModelInfo(NamedTuple):
    """A model find_model and download_model know by name."""

    name: str
    aliases: list[str]  #: other names for it, the shortest first
    description: str
    bytes: int  #: download size
    downloaded: bool
    path: str  #: where it is, or would be
    default: bool  #: the one meant when no name is given


class Stats(NamedTuple):
    """Of a model's last transcription or stream; times in seconds."""

    audio: float
    total: float
    encode: float
    decode: float
    text_tokens: int


class Update(NamedTuple):
    """``commit``: new final text to append, never revised. ``tail``: the provisional text
    after all committed text; it replaces the previous one."""

    commit: str
    tail: str


def version() -> str:
    """Version of the C library."""
    return lib.quickasr_version().decode()


def language_name(language: str) -> Optional[str]:
    """English name ("Chinese") of a language given by code or name, in any case; None if it is none."""
    name = lib.quickasr_language_name(language.encode())
    return name.decode() if name else None


def language_code(language: str) -> Optional[str]:
    """Code ("zh") of a language given by code or name, in any case; None if it is none."""
    code = lib.quickasr_language_code(language.encode())
    return code.decode() if code else None


def set_log_level(level: int) -> None:
    """What the library reports: 0 errors only (default), 1 info, 2 debug; to stderr, or
    set_log_callback's function."""
    lib.quickasr_set_log_level(level)


_log_lock = threading.Lock()
_log_callback = _lib.LOG_FN()  # the one set, kept alive


def set_log_callback(fn: Optional[Callable[[str], object]]) -> None:
    """Get the library's messages, a line at a time, instead of having them on stderr; None:
    stderr again. For the whole process. Calls come from the library's threads too, never two
    at once; fn must not call this package, and the library waits for it."""
    global _log_callback

    def on_line(line: bytes, _: object) -> None:
        assert fn is not None
        fn(line.decode("utf-8", "replace"))

    callback = _lib.LOG_FN(on_line) if fn is not None else _lib.LOG_FN()
    with _log_lock:
        lib.quickasr_set_log_callback(callback, None)  # returns when no thread is in the old one
        _log_callback = callback


# A thread still decoding must not log into an interpreter that is gone
atexit.register(set_log_callback, None)


def set_threads(n: int) -> None:
    """Inference threads of the process; 0: one per performance core."""
    check(lib.quickasr_set_threads(n))


def devices() -> list[Device]:
    """The CPU and the GPUs."""
    p = c_void_p()
    check(lib.quickasr_list_devices(byref(p)))
    return [Device(d["name"], d["description"], d["type"]) for d in json.loads(take_string(p))]


# --------------------------------------------------------------------------- audio


def _samples(p: c_void_p, n: c_size_t) -> array:
    try:
        out = array("f")
        out.frombytes(ctypes.string_at(p, n.value * 4))
        return out
    finally:
        lib.quickasr_free(p)


def read_wav(path: _Path) -> array:
    """A WAV file (any rate and channels) as 16 kHz mono samples: an ``array('f')``,
    which ``numpy.asarray`` wraps without a copy."""
    p, n = c_void_p(), c_size_t()
    check(lib.quickasr_read_wav(os.fsencode(path), byref(p), byref(n)))
    return _samples(p, n)


def decode_wav(data: Union[bytes, bytearray, memoryview]) -> array:
    """read_wav for a file already in memory."""
    data = bytes(data)
    p, n = c_void_p(), c_size_t()
    check(lib.quickasr_decode_wav(data, len(data), byref(p), byref(n)))
    return _samples(p, n)


def _pcm(audio: Any) -> tuple[Any, int, bool]:
    """(C array, samples, is int16) of an object with the buffer protocol: float32, float64
    or int16 samples, or bytes of 16-bit PCM. The C array keeps the buffer alive."""
    try:
        view = memoryview(audio)
    except TypeError:
        raise TypeError(f"expected samples (a numpy array, array.array or bytes), not {type(audio).__name__}") from None
    if sum(d != 1 for d in view.shape or ()) > 1:
        raise ValueError(f"expected mono samples, got an array of shape {view.shape}")
    kind = view.format.lstrip("@=<") if view.format else "B"
    if kind == "d":
        view, kind = memoryview(array("f", array("d", view.tobytes()))), "f"
    if kind in ("B", "b", "c"):
        if view.nbytes % 2:
            raise ValueError("bytes of 16-bit samples have an even length")
        kind = "h"
    if kind not in ("f", "h"):
        raise TypeError(f"expected float32, float64 or int16 samples, not format {view.format!r}")
    ctype = c_float if kind == "f" else c_int16
    n = view.nbytes // ctypes.sizeof(ctype)
    if n and view.c_contiguous and not view.readonly:
        return (ctype * n).from_buffer(view), n, kind == "h"
    return (ctype * n).from_buffer_copy(view.tobytes()), n, kind == "h"


# --------------------------------------------------------------------------- cancelling


class CancelToken:
    """Stops the calls it is given to, from any thread, also one that has not started
    yet. Once cancelled it stays so."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flags: set[_Flag] = set()
        self._cancelled = False

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            for f in self._flags:
                f.set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def _add(self, flag: _Flag) -> None:
        with self._lock:
            self._flags.add(flag)
            if self._cancelled:
                flag.set()

    def _remove(self, flag: _Flag) -> None:
        with self._lock:
            self._flags.discard(flag)


class _Flag:
    """The C API's cancel flag of one call."""

    def __init__(self) -> None:
        self.c = c_int(0)

    def set(self) -> None:
        self.c.value = 1

    @property
    def pointer(self) -> Any:
        return ctypes.pointer(self.c)


@contextmanager
def _cancellable(*tokens: Optional[CancelToken]) -> Iterator[_Flag]:
    """A flag that any of the tokens sets."""
    flag = _Flag()
    for t in tokens:
        if t is not None:
            t._add(flag)
    try:
        yield flag
    finally:
        for t in tokens:
            if t is not None:
                t._remove(flag)


def _run(flag: _Flag, call: Callable[[], _T]) -> _T:
    """call(), which waits in C. Python handles signals on the main thread only, between
    bytecodes: there, run it on another one, so that Ctrl-C can set the flag."""
    if threading.current_thread() is not threading.main_thread():
        return call()
    result: list[_T] = []
    failure: list[BaseException] = []
    done = threading.Event()  # not join(): interrupted, it can take a running thread for ended (3.9)

    def work() -> None:
        try:
            result.append(call())
        except BaseException as e:
            failure.append(e)
        finally:
            done.set()

    threading.Thread(target=work, name="quickasr", daemon=True).start()
    try:
        while not done.wait(0.1):  # Windows sees Ctrl-C only between waits
            pass
    except BaseException:
        flag.set()
        done.wait()
        raise
    if failure:
        try:
            raise failure[0]
        finally:
            failure.clear()  # no reference cycle through the traceback
    return result[0]


# --------------------------------------------------------------------------- models


def models() -> list[ModelInfo]:
    """The models known by name."""
    p = c_void_p()
    check(lib.quickasr_list_models(byref(p)))
    return [ModelInfo(**{k: m[k] for k in ModelInfo._fields}) for m in json.loads(take_string(p))]


def _find(
    name: str,
    download: bool,
    cancel: Optional[CancelToken] = None,
    progress: Optional[Callable[[int, int], object]] = None,
) -> str:
    failure: list[BaseException] = []
    with _cancellable(cancel) as flag:

        def on_progress(done: int, total: int, _: object) -> None:
            assert progress is not None
            try:
                if not failure:
                    progress(done, total)
            except BaseException as e:  # ctypes would only print it
                failure.append(e)
                flag.set()

        def call() -> str:
            p = c_void_p()
            callback = _lib.PROGRESS_FN(on_progress) if progress else None
            o = params(_lib.FindParams, download=download, cancel=flag.pointer, progress=callback)
            rc = lib.quickasr_find_model(os.fsencode(name), byref(o), byref(p))
            if failure:
                lib.quickasr_free(p)
                raise failure.pop()
            check(rc)
            return take_string(p)

        return _run(flag, call)


def find_model(name: str = "") -> str:
    """The path, for Model, of a model named as for the CLI's -m ("qwen-0.6b",
    "cohere-nano", ...; default: the CLI's default model). NotFoundError: it is not downloaded."""
    return _find(name, False)


def download_model(
    name: str = "",
    *,
    progress: Optional[Callable[[int, int], object]] = None,
    cancel: Optional[CancelToken] = None,
) -> str:
    """find_model, downloading the model first if it is missing (gigabytes, with curl, into
    the CLI's cache). A download that was cancelled or failed resumes the next time.

    progress(done, total) is called with bytes, a few times a second while it downloads,
    on another thread than the caller's."""
    return _find(name, True, cancel, progress)


class _Handle:
    """A C object several threads may use: close() waits for the calls inside it."""

    _what = "object"

    def __init__(self, pointer: c_void_p) -> None:
        self._pointer: Optional[c_void_p] = pointer
        self._cond = threading.Condition()
        self._users = 0

    @contextmanager
    def _use(self) -> Iterator[c_void_p]:
        with self._cond:
            p = self._pointer
            if p is None:
                raise _lib.error(_lib.STATE, f"the {self._what} is closed")
            self._users += 1
        try:
            yield p
        finally:
            with self._cond:
                self._users -= 1
                self._cond.notify_all()

    def _stop(self, p: c_void_p) -> None:
        raise NotImplementedError

    def _free(self, p: c_void_p) -> None:
        raise NotImplementedError

    def close(self) -> None:
        """Free it, cancelling what runs. Also at the end of a ``with`` block."""
        with self._cond:
            p, self._pointer = self._pointer, None
        if p is None:
            return
        self._stop(p)
        with self._cond:
            self._cond.wait_for(lambda: self._users == 0)
        self._free(p)

    def __enter__(self: _T) -> _T:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        # Not while the interpreter goes away: the process may exit with everything in use
        if getattr(self, "_pointer", None) is not None and not sys.is_finalizing():
            self.close()


class Model(_Handle):
    """A loaded model: a directory (Qwen3-ASR 0.6B / 1.7B or Cohere Transcribe 2,
    safetensors or GGUF) or a .gguf file with its mmproj file beside it; find_model and
    download_model give a named model's.

    device: "cpu", "gpu" (falls back to the CPU without one) or a name from devices();
    default: the GPU on Apple silicon, else the CPU. enc_window: Qwen encoder attention window, 1..8 s (default 8).
    mmproj: for a GGUF model, the mmproj file when it is not the one beside it.
    max_concurrent: transcriptions and streams that may run on it at the same time, from
        different threads, 1..64 (default 1); another raises BusyError. Each beyond the first
        takes some memory of its own; they share the weights.
    """

    _what = "model"

    def __init__(
        self,
        path: _Path,
        *,
        device: Optional[str] = None,
        enc_window: Optional[float] = None,
        mmproj: Optional[_Path] = None,
        max_concurrent: Optional[int] = None,
    ) -> None:
        p = c_void_p()
        o = params(
            _lib.ModelParams,
            device=device,
            enc_window_sec=enc_window,
            mmproj=None if mmproj is None else os.fsencode(mmproj),
            max_concurrent=max_concurrent,
        )
        check(lib.quickasr_model_load(os.fsencode(path), byref(o), byref(p)))
        super().__init__(p)
        self._calls = CancelToken()  # of the transcriptions running or about to
        #: "qwen3-asr-0.6b", "qwen3-asr-1.7b" or "cohere-transcribe-2"
        self.name: str = lib.quickasr_model_name(p).decode()
        #: "cpu" or "gpu": where it actually runs
        self.device: str = lib.quickasr_model_device(p).decode()
        #: Codes of the languages the language options accept ("zh", "en", ...); language_name() names one
        self.languages: list[str] = lib.quickasr_model_languages(p).decode().split(",")

    def __repr__(self) -> str:
        return f"<quickasr.Model {self.name} on {self.device}{'' if self._pointer else ', closed'}>"

    def transcribe(
        self,
        audio: Any,
        *,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        segment: Optional[float] = None,
        search: Optional[float] = None,
        past_text: Optional[bool] = None,
        skip_silence: Optional[bool] = None,
        sample_rate: Optional[int] = None,
        cancel: Optional[CancelToken] = None,
    ) -> str:
        """The text of audio: the path of a WAV file, its content as bytes, or mono samples
        (a numpy array or array.array, float or int16).

        language: force it, by name ("Chinese") or code ("zh"); None detects it.
        prompt: context that biases spelling (Qwen only).
        segment: split into segments of about this many seconds (default: 30 for audio over a
            minute, shorter at once).
        search: look for a pause this far around a segment's end to cut there (default 3).
        past_text: condition segments on the previous text (default False).
        skip_silence: drop long silent spans first (default False).
        sample_rate: of the samples, 4000..384000 Hz (default 16000); a WAV file has its own.
        cancel: a CancelToken that stops it with CancelledError.
        """
        if isinstance(audio, (str, os.PathLike)):
            audio, sample_rate = read_wav(audio), None
        elif isinstance(audio, (bytes, bytearray)):
            audio, sample_rate = decode_wav(audio), None
        samples, n, int16 = _pcm(audio)
        transcribe = lib.quickasr_transcribe_s16 if int16 else lib.quickasr_transcribe
        with self._use() as p, _cancellable(cancel, self._calls) as flag:

            def call() -> str:
                out = c_void_p()
                o = params(
                    _lib.TranscribeParams, language=language, prompt=prompt, segment_sec=segment, search_sec=search,
                    past_text=past_text, skip_silence=skip_silence, sample_rate=sample_rate, cancel=flag.pointer,
                )
                check(transcribe(p, samples, n, byref(o), byref(out)))
                return take_string(out)

            return _run(flag, call)

    def stream(
        self,
        *,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        chunk: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        skip_silence: Optional[bool] = None,
        speech_gate: Optional[float] = None,
        idle_flush: Optional[float] = None,
        pause_reset: Optional[float] = None,
        past_text: Optional[bool] = None,
        sample_rate: Optional[int] = None,
    ) -> Stream:
        """Start a stream.

        language, prompt: as for transcribe.
        chunk: decode step, 1..8 s (default 2).
        max_new_tokens: tokens per step (default 32).
        skip_silence: skip chunks without speech (default True).
        speech_gate: with a language, skip steps the model reads as no speech with at least
            this probability (default 0.5; 0: off).
        idle_flush: decode what is buffered after this long without audio (default 0.8; 0: off).
        pause_reset: drop the text context after a pause this long (default 3; 0: off).
        past_text: feed committed text back as context (default True).
        sample_rate: of the audio pushed, 4000..384000 Hz (default 16000).
        """
        o = params(
            _lib.StreamParams, language=language, prompt=prompt, chunk_sec=chunk, max_new_tokens=max_new_tokens,
            skip_silence=skip_silence, speech_gate=speech_gate, idle_flush_ms=_ms(idle_flush),
            pause_reset_ms=_ms(pause_reset), past_text=past_text, sample_rate=sample_rate,
        )
        with self._use() as p:
            s = c_void_p()
            check(lib.quickasr_stream_start(p, byref(o), byref(s)))
            return Stream(s, self)

    def cancel(self) -> None:
        """Stop its transcriptions (CancelledError) and its stream."""
        with self._use() as p:
            calls, self._calls = self._calls, CancelToken()
            calls.cancel()
            lib.quickasr_model_cancel(p)

    def stats(self) -> Stats:
        """Of its last transcription or stream."""
        st = _lib.Stats(struct_size=ctypes.sizeof(_lib.Stats))
        with self._use() as p:
            check(lib.quickasr_model_stats(p, byref(st)))
        return Stats(st.audio_ms / 1e3, st.total_ms / 1e3, st.encode_ms / 1e3, st.decode_ms / 1e3, st.text_tokens)

    def _stop(self, p: c_void_p) -> None:
        self._calls.cancel()  # for good: also a call that is only starting
        lib.quickasr_model_cancel(p)

    def _free(self, p: c_void_p) -> None:
        lib.quickasr_model_free(p)


def _ms(seconds: Optional[float]) -> Optional[int]:
    return None if seconds is None else math.ceil(seconds * 1000)


class Stream(_Handle):
    """Made by Model.stream(). push(), finish() and cancel() may be called from another
    thread than the one that iterates over it."""

    _what = "stream"

    def __init__(self, pointer: c_void_p, model: Model) -> None:
        super().__init__(pointer)
        self._model = model  # stays loaded
        self._reader = threading.Lock()

    def push(self, samples: Any) -> None:
        """Append mono samples: a numpy array or array.array (float or int16), or
        bytes of 16-bit PCM. Never waits for decoding."""
        data, n, int16 = _pcm(samples)
        with self._use() as p:
            check((lib.quickasr_stream_push_s16 if int16 else lib.quickasr_stream_push)(p, data, n))

    def finish(self) -> None:
        """No more audio: the rest is decoded and committed, then the updates end."""
        with self._use() as p:
            check(lib.quickasr_stream_finish(p))

    def cancel(self) -> None:
        """Stop after the step in progress, dropping text not committed yet."""
        with self._use() as p:
            self._stop(p)

    def next(self, timeout: Optional[float] = None) -> Optional[Update]:
        """The next update, waiting for it; None once the stream is over. TimeoutError: none
        came within timeout seconds."""
        end = None if timeout is None else time.monotonic() + timeout
        with self._use() as p, self._reader:
            commit, tail = c_char_p(), c_char_p()
            while True:
                # In slices, for Ctrl-C
                left = 0.1 if end is None else min(0.1, max(0.0, end - time.monotonic()))
                rc = check(lib.quickasr_stream_next(p, _ms(left), byref(commit), byref(tail)))
                if rc == _lib.OK:
                    return Update((commit.value or b"").decode("utf-8", "replace"),
                                  (tail.value or b"").decode("utf-8", "replace"))
                if rc == _lib.END:
                    return None
                if end is not None and time.monotonic() >= end:
                    raise TimeoutError(f"no update within {timeout} s")

    def __iter__(self) -> Stream:
        return self

    def __next__(self) -> Update:
        u = self.next()
        if u is None:
            raise StopIteration
        return u

    @property
    def text(self) -> Optional[str]:
        """All committed text once the stream is over; None before, and after a cancel."""
        with self._use() as p:
            t = lib.quickasr_stream_text(p)
        return None if t is None else t.decode("utf-8", "replace")

    def _stop(self, p: c_void_p) -> None:
        lib.quickasr_stream_cancel(p)

    def _free(self, p: c_void_p) -> None:
        lib.quickasr_stream_free(p)
