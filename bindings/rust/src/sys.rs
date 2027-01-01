//! Raw declarations of quickasr.h, field for field. The safe API is in the
//! crate root; use these only for what it does not cover.

#![allow(non_camel_case_types)]

use std::os::raw::{c_char, c_int, c_void};

pub const QUICKASR_API_VERSION: c_int = 1;

pub const QUICKASR_OK: c_int = 0;
pub const QUICKASR_TIMEOUT: c_int = 1;
pub const QUICKASR_END: c_int = 2;
pub const QUICKASR_ERR_INVALID: c_int = -1;
pub const QUICKASR_ERR_UNSUPPORTED: c_int = -2;
pub const QUICKASR_ERR_LOAD: c_int = -3;
pub const QUICKASR_ERR_BUSY: c_int = -4;
pub const QUICKASR_ERR_STATE: c_int = -5;
pub const QUICKASR_ERR_NOMEM: c_int = -6;
pub const QUICKASR_ERR_FAILED: c_int = -7;
pub const QUICKASR_ERR_IO: c_int = -8;
pub const QUICKASR_ERR_CANCELLED: c_int = -9;
pub const QUICKASR_ERR_NOT_FOUND: c_int = -10;

#[repr(C)]
pub struct quickasr_model {
    _private: [u8; 0],
}

#[repr(C)]
pub struct quickasr_stream {
    _private: [u8; 0],
}

#[repr(C)]
pub struct quickasr_find_params {
    pub struct_size: u32,
    pub download: c_int,
    pub cancel: *const c_int,
    pub progress: quickasr_progress_fn,
    pub userdata: *mut c_void,
}

#[repr(C)]
pub struct quickasr_model_params {
    pub struct_size: u32,
    pub device: *const c_char,
    pub enc_window_sec: f32,
    pub mmproj: *const c_char,
    pub max_concurrent: c_int,
}

#[repr(C)]
#[derive(Default)]
pub struct quickasr_stats {
    pub struct_size: u32,
    pub audio_ms: f64,
    pub total_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub text_tokens: c_int,
}

#[repr(C)]
pub struct quickasr_transcribe_params {
    pub struct_size: u32,
    pub language: *const c_char,
    pub prompt: *const c_char,
    pub segment_sec: f32,
    pub search_sec: f32,
    pub past_text: c_int,
    pub skip_silence: c_int,
    pub cancel: *const c_int,
    pub sample_rate: c_int,
}

#[repr(C)]
pub struct quickasr_stream_params {
    pub struct_size: u32,
    pub language: *const c_char,
    pub prompt: *const c_char,
    pub chunk_sec: f32,
    pub max_new_tokens: c_int,
    pub skip_silence: c_int,
    pub speech_gate: f32,
    pub idle_flush_ms: c_int,
    pub pause_reset_ms: c_int,
    pub past_text: c_int,
    pub sample_rate: c_int,
}

/// One line of the library's log; must not call quickasr functions.
pub type quickasr_log_fn = Option<unsafe extern "C" fn(line: *const c_char, userdata: *mut c_void)>;

/// How far a download is, in bytes.
pub type quickasr_progress_fn = Option<unsafe extern "C" fn(done: u64, total: u64, userdata: *mut c_void)>;

#[cfg_attr(quickasr_dll, link(name = "quickasr", kind = "raw-dylib"))]
extern "C" {
    pub fn quickasr_version() -> *const c_char;
    pub fn quickasr_api_version() -> c_int;
    pub fn quickasr_last_error() -> *const c_char;
    pub fn quickasr_status_name(status: c_int) -> *const c_char;
    pub fn quickasr_free(p: *mut c_void);
    pub fn quickasr_set_log_level(level: c_int);
    pub fn quickasr_set_log_callback(f: quickasr_log_fn, userdata: *mut c_void);
    pub fn quickasr_set_threads(n_threads: c_int) -> c_int;
    pub fn quickasr_list_devices(out_json: *mut *mut c_char) -> c_int;

    pub fn quickasr_read_wav(path: *const c_char, out_samples: *mut *mut f32, out_n_samples: *mut usize) -> c_int;
    pub fn quickasr_decode_wav(data: *const c_void, size: usize, out_samples: *mut *mut f32, out_n_samples: *mut usize) -> c_int;

    pub fn quickasr_find_params_init(p: *mut quickasr_find_params, struct_size: usize);
    pub fn quickasr_find_model(name: *const c_char, params: *const quickasr_find_params, out_path: *mut *mut c_char) -> c_int;
    pub fn quickasr_list_models(out_json: *mut *mut c_char) -> c_int;

    pub fn quickasr_model_params_init(p: *mut quickasr_model_params, struct_size: usize);
    pub fn quickasr_model_load(model_dir: *const c_char, params: *const quickasr_model_params, out_model: *mut *mut quickasr_model) -> c_int;
    pub fn quickasr_model_free(model: *mut quickasr_model);
    pub fn quickasr_model_cancel(model: *mut quickasr_model) -> c_int;
    pub fn quickasr_model_name(model: *const quickasr_model) -> *const c_char;
    pub fn quickasr_model_device(model: *const quickasr_model) -> *const c_char;
    pub fn quickasr_model_languages(model: *const quickasr_model) -> *const c_char;
    pub fn quickasr_language_name(language: *const c_char) -> *const c_char;
    pub fn quickasr_language_code(language: *const c_char) -> *const c_char;
    pub fn quickasr_model_stats(model: *const quickasr_model, out_stats: *mut quickasr_stats) -> c_int;

    pub fn quickasr_transcribe_params_init(p: *mut quickasr_transcribe_params, struct_size: usize);
    pub fn quickasr_transcribe(model: *mut quickasr_model, samples: *const f32, n_samples: usize, params: *const quickasr_transcribe_params, out_text: *mut *mut c_char) -> c_int;
    pub fn quickasr_transcribe_s16(model: *mut quickasr_model, samples: *const i16, n_samples: usize, params: *const quickasr_transcribe_params, out_text: *mut *mut c_char) -> c_int;

    pub fn quickasr_stream_params_init(p: *mut quickasr_stream_params, struct_size: usize);
    pub fn quickasr_stream_start(model: *mut quickasr_model, params: *const quickasr_stream_params, out_stream: *mut *mut quickasr_stream) -> c_int;
    pub fn quickasr_stream_push(stream: *mut quickasr_stream, samples: *const f32, n_samples: usize) -> c_int;
    pub fn quickasr_stream_push_s16(stream: *mut quickasr_stream, samples: *const i16, n_samples: usize) -> c_int;
    pub fn quickasr_stream_finish(stream: *mut quickasr_stream) -> c_int;
    pub fn quickasr_stream_cancel(stream: *mut quickasr_stream) -> c_int;
    pub fn quickasr_stream_next(stream: *mut quickasr_stream, timeout_ms: c_int, commit: *mut *const c_char, tail: *mut *const c_char) -> c_int;
    pub fn quickasr_stream_text(stream: *mut quickasr_stream) -> *const c_char;
    pub fn quickasr_stream_free(stream: *mut quickasr_stream);
}
