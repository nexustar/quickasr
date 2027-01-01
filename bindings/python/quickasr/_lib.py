"""quickasr.h through ctypes: finding and loading the library, its declarations, errors."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from ctypes import POINTER, c_char_p, c_double, c_float, c_int, c_int16, c_size_t, c_uint32, c_uint64, c_void_p

API_VERSION = 1

OK, TIMEOUT, END = 0, 1, 2
INVALID, STATE, BUSY, CANCELLED, NOT_FOUND = -1, -5, -4, -9, -10


class Error(Exception):
    """A failure of the library. ``code`` is the C status name ("QUICKASR_ERR_LOAD"),
    ``status`` its number."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.code = lib.quickasr_status_name(status).decode()


class BusyError(Error):
    """Another transcription or stream is running in this process."""


class CancelledError(Error):
    """A CancelToken, or cancel() or close() of the model, stopped it."""


class NotFoundError(Error):
    """find_model: the model is not downloaded."""


_CLASSES = {BUSY: BusyError, CANCELLED: CancelledError, NOT_FOUND: NotFoundError}


def error(status: int, message: str) -> Error:
    return _CLASSES.get(status, Error)(status, message)


def check(rc: int) -> int:
    """rc, or the error of the call that just failed on this thread (the message is per thread)."""
    if rc < 0:
        raise error(rc, lib.quickasr_last_error().decode("utf-8", "replace"))
    return rc


def take_string(p: c_void_p) -> str:
    """A string the library allocated, freed."""
    try:
        return ctypes.string_at(p).decode("utf-8", "replace")
    finally:
        lib.quickasr_free(p)


PROGRESS_FN = ctypes.CFUNCTYPE(None, c_uint64, c_uint64, c_void_p)
LOG_FN = ctypes.CFUNCTYPE(None, c_char_p, c_void_p)


class FindParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("download", c_int),
        ("cancel", POINTER(c_int)),
        ("progress", PROGRESS_FN),
        ("userdata", c_void_p),
    ]


class ModelParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("device", c_char_p),
        ("enc_window_sec", c_float),
        ("mmproj", c_char_p),
        ("max_concurrent", c_int),
    ]


class Stats(ctypes.Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("audio_ms", c_double),
        ("total_ms", c_double),
        ("encode_ms", c_double),
        ("decode_ms", c_double),
        ("text_tokens", c_int),
    ]


class TranscribeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("language", c_char_p),
        ("prompt", c_char_p),
        ("segment_sec", c_float),
        ("search_sec", c_float),
        ("past_text", c_int),
        ("skip_silence", c_int),
        ("cancel", POINTER(c_int)),
        ("sample_rate", c_int),
    ]


class StreamParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("language", c_char_p),
        ("prompt", c_char_p),
        ("chunk_sec", c_float),
        ("max_new_tokens", c_int),
        ("skip_silence", c_int),
        ("speech_gate", c_float),
        ("idle_flush_ms", c_int),
        ("pause_reset_ms", c_int),
        ("past_text", c_int),
        ("sample_rate", c_int),
    ]


def params(cls, **values):
    """An option struct: the C defaults, then the values that are not None."""
    p = cls()
    init = {
        FindParams: lib.quickasr_find_params_init,
        ModelParams: lib.quickasr_model_params_init,
        TranscribeParams: lib.quickasr_transcribe_params_init,
        StreamParams: lib.quickasr_stream_params_init,
    }[cls]
    init(ctypes.byref(p), ctypes.sizeof(p))
    for name, v in values.items():
        if v is not None:
            setattr(p, name, v.encode() if isinstance(v, str) else v)
    return p


_out = POINTER(c_void_p)
_DECLARATIONS = {
    "quickasr_version": (c_char_p, []),
    "quickasr_api_version": (c_int, []),
    "quickasr_last_error": (c_char_p, []),
    "quickasr_status_name": (c_char_p, [c_int]),
    "quickasr_free": (None, [c_void_p]),
    "quickasr_set_log_level": (None, [c_int]),
    "quickasr_set_log_callback": (None, [LOG_FN, c_void_p]),
    "quickasr_set_threads": (c_int, [c_int]),
    "quickasr_list_devices": (c_int, [_out]),
    "quickasr_read_wav": (c_int, [c_char_p, _out, POINTER(c_size_t)]),
    "quickasr_decode_wav": (c_int, [c_char_p, c_size_t, _out, POINTER(c_size_t)]),
    "quickasr_find_params_init": (None, [POINTER(FindParams), c_size_t]),
    "quickasr_find_model": (c_int, [c_char_p, POINTER(FindParams), _out]),
    "quickasr_list_models": (c_int, [_out]),
    "quickasr_model_params_init": (None, [POINTER(ModelParams), c_size_t]),
    "quickasr_model_load": (c_int, [c_char_p, POINTER(ModelParams), _out]),
    "quickasr_model_free": (None, [c_void_p]),
    "quickasr_model_cancel": (c_int, [c_void_p]),
    "quickasr_model_name": (c_char_p, [c_void_p]),
    "quickasr_model_device": (c_char_p, [c_void_p]),
    "quickasr_model_languages": (c_char_p, [c_void_p]),
    "quickasr_language_name": (c_char_p, [c_char_p]),
    "quickasr_language_code": (c_char_p, [c_char_p]),
    "quickasr_model_stats": (c_int, [c_void_p, POINTER(Stats)]),
    "quickasr_transcribe_params_init": (None, [POINTER(TranscribeParams), c_size_t]),
    "quickasr_transcribe": (c_int, [c_void_p, POINTER(c_float), c_size_t, POINTER(TranscribeParams), _out]),
    "quickasr_transcribe_s16": (c_int, [c_void_p, POINTER(c_int16), c_size_t, POINTER(TranscribeParams), _out]),
    "quickasr_stream_params_init": (None, [POINTER(StreamParams), c_size_t]),
    "quickasr_stream_start": (c_int, [c_void_p, POINTER(StreamParams), _out]),
    "quickasr_stream_push": (c_int, [c_void_p, POINTER(c_float), c_size_t]),
    "quickasr_stream_push_s16": (c_int, [c_void_p, POINTER(c_int16), c_size_t]),
    "quickasr_stream_finish": (c_int, [c_void_p]),
    "quickasr_stream_cancel": (c_int, [c_void_p]),
    "quickasr_stream_next": (c_int, [c_void_p, c_int, POINTER(c_char_p), POINTER(c_char_p)]),
    "quickasr_stream_text": (c_char_p, [c_void_p]),
    "quickasr_stream_free": (None, [c_void_p]),
}


def _check_cpu() -> None:
    """Below the build baseline of the Linux wheels the library dies with SIGILL."""
    machine = os.uname().machine
    field, needed = {
        "x86_64": ("flags", {"avx2", "fma", "f16c", "bmi2"}),
        "aarch64": ("Features", {"atomics"}),
    }.get(machine, ("", set()))
    try:
        with open("/proc/cpuinfo") as f:
            have = next((set(l.split(":", 1)[1].split()) for l in f if l.split(":")[0].strip() == field), None)
    except OSError:
        return
    if have is not None and needed - have:
        raise ImportError(f"quickasr: this CPU lacks {', '.join(sorted(needed - have))}")


def _load() -> ctypes.CDLL:
    """$QUICKASR_LIBRARY, else the library in the wheel, else an installed one."""
    path = os.environ.get("QUICKASR_LIBRARY")
    if not path:
        name = {"darwin": "libquickasr.dylib", "win32": "quickasr.dll"}.get(sys.platform, "libquickasr.so")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        if os.path.exists(path):
            if sys.platform == "linux":
                _check_cpu()
        else:
            path = ctypes.util.find_library("quickasr")
    if not path:
        raise ImportError(
            "quickasr: no libquickasr: install a wheel for this platform, or build the library "
            "(make lib) and set QUICKASR_LIBRARY to its path"
        )
    cdll = ctypes.CDLL(path)
    for name, (restype, argtypes) in _DECLARATIONS.items():
        try:
            fn = getattr(cdll, name)
        except AttributeError:
            raise ImportError(f"quickasr: {path} is too old: it has no {name}") from None
        fn.restype, fn.argtypes = restype, argtypes
    if cdll.quickasr_api_version() != API_VERSION:
        raise ImportError(f"quickasr: {path} has API version {cdll.quickasr_api_version()}, not {API_VERSION}")
    return cdll


lib = _load()
