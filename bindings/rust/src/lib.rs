//! Speech to text on this machine: Qwen3-ASR and Cohere Transcribe 2 models,
//! offline or streaming, through quickasr's C library (built from source by
//! this crate: Accelerate on macOS, OpenBLAS elsewhere).
//!
//! ```no_run
//! use quickasr::{Model, ModelOptions, StreamOptions, TranscribeOptions};
//!
//! let model = Model::load(quickasr::download_model("qwen-0.6b", Default::default())?, &ModelOptions::default())?;
//! let text = model.transcribe_wav("talk.wav", &TranscribeOptions::default())?;
//! let audio = quickasr::read_wav("talk.wav")?; // samples: transcribe, transcribe_i16
//!
//! let stream = model.stream(&StreamOptions::default())?;
//! stream.push(&audio)?;          // from an audio thread, as it arrives
//! stream.finish()?;
//! for update in stream.updates() {
//!     let update = update?;      // update.commit: final text; update.tail: provisional rest
//! }
//! # Ok::<(), quickasr::Error>(())
//! ```
//!
//! A [`Model`] is a handle to share: clones and [`Stream`]s keep the model loaded.
//!
//! The crate builds the CPU library. The `gpu` feature adds the GPU (Metal on macOS, Vulkan on
//! Linux and Windows), linked into the program: no GPU libraries to ship, and it still runs, on the
//! CPU, where there is no Vulkan driver. Building it needs CMake, on Linux and Windows also `patch`
//! and Python, and downloads a pinned ggml (unless `GGML_SRC` names a patched checkout). On
//! macOS, without Xcode's Metal Toolchain, compiling the shaders is left to the first GPU run.
//! On Windows this takes the gnu toolchain and an MSYS2 UCRT64 shell.
//!
//! On Linux and Windows both builds use the system's OpenBLAS, normally a shared library the
//! program then needs (on Windows `libopenblas.dll` and the MinGW DLLs that one needs). The
//! prebuilt library, next, has it linked in.
//!
//! With the environment variable `QUICKASR_DIR` the crate compiles no C code: it links the library
//! in that directory, an unpacked `libquickasr-<version>-<platform>` of the
//! [GitHub releases](https://github.com/nexustar/quickasr/releases), GPU included (but for Intel
//! Macs). Take the version of the crate. The program's `.cargo/config.toml` can set it:
//!
//! ```toml
//! [env]
//! QUICKASR_DIR = { value = "third_party/libquickasr-<version>-win32-x64", relative = true }
//! ```
//!
//! This is the recommended way on Windows, and the only one with the MSVC toolchain. There, ship
//! `lib\quickasr.dll` next to the program; a build script of a crate that depends on this one finds
//! its directory in `DEP_QUICKASR_RUNTIME_DIR`. Elsewhere the library is linked in.
//!
//! A model runs [`ModelOptions::max_concurrent`] transcriptions and streams at a time
//! (default 1); another fails with [`Status::Busy`].

pub mod sys;

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// Why a call failed: the C library's quickasr_status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Status {
    Invalid,
    Unsupported,
    Load,
    Busy,
    State,
    NoMem,
    Failed,
    Io,
    Cancelled,
    /// [`find_model`]: the model is not downloaded.
    NotFound,
    Other(i32),
}

impl Status {
    fn from_code(rc: c_int) -> Status {
        match rc {
            sys::QUICKASR_ERR_INVALID => Status::Invalid,
            sys::QUICKASR_ERR_UNSUPPORTED => Status::Unsupported,
            sys::QUICKASR_ERR_LOAD => Status::Load,
            sys::QUICKASR_ERR_BUSY => Status::Busy,
            sys::QUICKASR_ERR_STATE => Status::State,
            sys::QUICKASR_ERR_NOMEM => Status::NoMem,
            sys::QUICKASR_ERR_FAILED => Status::Failed,
            sys::QUICKASR_ERR_IO => Status::Io,
            sys::QUICKASR_ERR_CANCELLED => Status::Cancelled,
            sys::QUICKASR_ERR_NOT_FOUND => Status::NotFound,
            other => Status::Other(other),
        }
    }

    fn code(self) -> c_int {
        match self {
            Status::Invalid => sys::QUICKASR_ERR_INVALID,
            Status::Unsupported => sys::QUICKASR_ERR_UNSUPPORTED,
            Status::Load => sys::QUICKASR_ERR_LOAD,
            Status::Busy => sys::QUICKASR_ERR_BUSY,
            Status::State => sys::QUICKASR_ERR_STATE,
            Status::NoMem => sys::QUICKASR_ERR_NOMEM,
            Status::Failed => sys::QUICKASR_ERR_FAILED,
            Status::Io => sys::QUICKASR_ERR_IO,
            Status::Cancelled => sys::QUICKASR_ERR_CANCELLED,
            Status::NotFound => sys::QUICKASR_ERR_NOT_FOUND,
            Status::Other(code) => code,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Error {
    pub status: Status,
    pub message: String,
}

impl Error {
    /// The C name of the status ("QUICKASR_ERR_BUSY"), as the other languages' errors have it.
    pub fn code(&self) -> &'static str {
        // A string literal of the library
        unsafe { CStr::from_ptr(sys::quickasr_status_name(self.status.code())) }.to_str().unwrap_or_default()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// The error of a failed call, made on this thread (the message is per thread).
fn check(rc: c_int) -> Result<c_int> {
    if rc >= 0 {
        Ok(rc)
    } else {
        Err(Error { status: Status::from_code(rc), message: cstr(unsafe { sys::quickasr_last_error() }) })
    }
}

fn invalid(message: &str) -> Error {
    Error { status: Status::Invalid, message: message.to_string() }
}

fn c_path(p: &Path) -> Result<CString> {
    CString::new(p.to_string_lossy().as_bytes()).map_err(|_| invalid("path holds a NUL"))
}

fn millis(d: Option<Duration>) -> c_int {
    // Not 0, which is off, for less than one
    d.map_or(0, |d| d.as_nanos().div_ceil(1_000_000).clamp(1, i32::MAX as u128) as c_int)
}

fn c_opt(s: &Option<String>) -> Result<Option<CString>> {
    s.as_deref().map(CString::new).transpose().map_err(|_| invalid("a string option holds a NUL"))
}

fn ptr_of(s: &Option<CString>) -> *const c_char {
    s.as_ref().map_or(ptr::null(), |c| c.as_ptr())
}

fn language_lookup(language: &str, f: unsafe extern "C" fn(*const c_char) -> *const c_char) -> Option<String> {
    let c = CString::new(language).ok()?;
    let p = unsafe { f(c.as_ptr()) };
    (!p.is_null()).then(|| cstr(p))
}

/// English name ("Chinese") of a language given by code or name, in any case; `None` if it is none.
pub fn language_name(language: &str) -> Option<String> {
    language_lookup(language, sys::quickasr_language_name)
}

/// Code ("zh") of a language given by code or name, in any case; `None` if it is none.
pub fn language_code(language: &str) -> Option<String> {
    language_lookup(language, sys::quickasr_language_code)
}

/// The C library's version ("0.6.0").
pub fn version() -> String {
    cstr(unsafe { sys::quickasr_version() })
}

/// What the library reports: 0 errors only (default), 1 info, 2 debug; to stderr, or
/// [`set_log_callback`]'s function.
pub fn set_log_level(level: i32) {
    unsafe { sys::quickasr_set_log_level(level) }
}

/// What [`set_log_callback`] takes.
pub type LogCallback = Box<dyn FnMut(&str) + Send>;

/// The callback the C library has, from `Box::into_raw`; null: none.
struct LogPtr(*mut LogCallback);
unsafe impl Send for LogPtr {}

static LOG: Mutex<LogPtr> = Mutex::new(LogPtr(ptr::null_mut()));

unsafe extern "C" fn on_log(line: *const c_char, userdata: *mut c_void) {
    (*userdata.cast::<LogCallback>())(&CStr::from_ptr(line).to_string_lossy())
}

/// Get the library's messages, a line at a time, instead of having them on stderr; `None`:
/// stderr again. For the whole process. Calls come from the library's threads too, never
/// two at once; the callback must not panic or call this crate, and the library waits for it.
pub fn set_log_callback(callback: Option<LogCallback>) {
    let new = callback.map_or(ptr::null_mut(), |f| Box::into_raw(Box::new(f)));
    let old = {
        let mut current = LOG.lock().unwrap_or_else(|e| e.into_inner());
        let f: sys::quickasr_log_fn = if new.is_null() { None } else { Some(on_log) };
        // Returns when no thread is in the old one
        unsafe { sys::quickasr_set_log_callback(f, new.cast()) };
        std::mem::replace(&mut *current, LogPtr(new))
    };
    if !old.0.is_null() {
        drop(unsafe { Box::from_raw(old.0) });
    }
}

/// Inference threads of the process; 0: one per performance core.
pub fn set_threads(n: u32) -> Result<()> {
    check(unsafe { sys::quickasr_set_threads(n as c_int) }).map(|_| ())
}

/// A device a model can load on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    /// What [`ModelOptions::device`] takes.
    pub name: String,
    pub description: String,
    /// "cpu", "gpu" or "igpu".
    pub kind: String,
}

fn json_list(list: unsafe extern "C" fn(*mut *mut c_char) -> c_int) -> Result<Vec<serde_json::Value>> {
    let mut p: *mut c_char = ptr::null_mut();
    check(unsafe { list(&mut p) })?;
    let json = cstr(p);
    unsafe { sys::quickasr_free(p.cast()) };
    serde_json::from_str(&json).map_err(|e| Error { status: Status::Failed, message: format!("bad list: {e}") })
}

fn field(v: &serde_json::Value, key: &str) -> String {
    v[key].as_str().unwrap_or_default().to_string()
}

/// The CPU and, in a GPU build, the GPUs.
pub fn devices() -> Result<Vec<Device>> {
    Ok(json_list(sys::quickasr_list_devices)?
        .iter()
        .map(|d| Device { name: field(d, "name"), description: field(d, "description"), kind: field(d, "type") })
        .collect())
}

/// Stops the calls it is given to, from any thread, also one that has not started
/// yet. Clones are the same token; once cancelled it stays so.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<Mutex<TokenState>>);

#[derive(Debug, Default)]
struct TokenState {
    cancelled: bool,
    /// Of the calls it was given to
    flags: Vec<Arc<AtomicI32>>,
}

impl CancelToken {
    pub fn new() -> CancelToken {
        CancelToken::default()
    }

    fn state(&self) -> MutexGuard<'_, TokenState> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn cancel(&self) {
        let mut state = self.state();
        state.cancelled = true;
        for f in &state.flags {
            f.store(1, Ordering::Relaxed);
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.state().cancelled
    }
}

/// The C API's cancel flag of one call, which any of its tokens sets.
struct CallFlag {
    flag: Arc<AtomicI32>,
    tokens: Vec<CancelToken>,
}

impl CallFlag {
    fn new(tokens: impl IntoIterator<Item = CancelToken>) -> CallFlag {
        let flag = Arc::new(AtomicI32::new(0));
        let tokens: Vec<_> = tokens.into_iter().collect();
        for t in &tokens {
            let mut state = t.state();
            state.flags.push(flag.clone());
            if state.cancelled {
                flag.store(1, Ordering::Relaxed);
            }
        }
        CallFlag { flag, tokens }
    }

    fn as_ptr(&self) -> *const c_int {
        self.flag.as_ptr().cast_const()
    }
}

impl Drop for CallFlag {
    fn drop(&mut self) {
        for t in &self.tokens {
            t.state().flags.retain(|f| !Arc::ptr_eq(f, &self.flag));
        }
    }
}

/// A model that [`find_model`] and [`download_model`] know by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    /// Other names for it, the shortest first.
    pub aliases: Vec<String>,
    pub description: String,
    /// Download size.
    pub bytes: u64,
    pub downloaded: bool,
    /// Where it is, or would be.
    pub path: PathBuf,
    /// The one "" means.
    pub is_default: bool,
}

/// The models known by name.
pub fn models() -> Result<Vec<ModelInfo>> {
    let is = |m: &serde_json::Value, key: &str| m[key].as_bool().unwrap_or_default();
    Ok(json_list(sys::quickasr_list_models)?
        .iter()
        .map(|m| ModelInfo {
            name: field(m, "name"),
            aliases: m["aliases"].as_array().into_iter().flatten().filter_map(|a| a.as_str().map(String::from)).collect(),
            description: field(m, "description"),
            bytes: m["bytes"].as_u64().unwrap_or_default(),
            downloaded: is(m, "downloaded"),
            path: field(m, "path").into(),
            is_default: is(m, "default"),
        })
        .collect())
}

/// Options of [`download_model`].
#[derive(Default)]
pub struct DownloadOptions<'a> {
    pub cancel: Option<CancelToken>,
    /// Called with the bytes so far and in all, a few times a second while it
    /// downloads. It must not panic.
    pub progress: Option<Box<dyn FnMut(u64, u64) + 'a>>,
}

unsafe extern "C" fn on_progress(done: u64, total: u64, userdata: *mut c_void) {
    (*userdata.cast::<Box<dyn FnMut(u64, u64) + '_>>())(done, total)
}

fn find(name: &str, download: bool, mut options: DownloadOptions) -> Result<PathBuf> {
    let name = CString::new(name).map_err(|_| invalid("the name holds a NUL"))?;
    let mut p: sys::quickasr_find_params = unsafe { std::mem::zeroed() };
    unsafe { sys::quickasr_find_params_init(&mut p, std::mem::size_of_val(&p)) };
    p.download = download as c_int;
    let flag = CallFlag::new(options.cancel.take());
    p.cancel = flag.as_ptr();
    if let Some(f) = options.progress.as_mut() {
        p.progress = Some(on_progress);
        p.userdata = ptr::from_mut(f).cast();
    }
    let mut out: *mut c_char = ptr::null_mut();
    check(unsafe { sys::quickasr_find_model(name.as_ptr(), &p, &mut out) })?;
    let path = cstr(out);
    unsafe { sys::quickasr_free(out.cast()) };
    Ok(path.into())
}

/// The path, for [`Model::load`], of a model named as for the CLI's -m ("qwen-0.6b",
/// "cohere-nano", ...; "": the CLI's default model). [`Status::NotFound`]: it is not downloaded.
pub fn find_model(name: &str) -> Result<PathBuf> {
    find(name, false, DownloadOptions::default())
}

/// [`find_model`], downloading the model first if it is missing (gigabytes, with curl,
/// into the CLI's cache; blocks). It resumes a download that was cancelled or failed.
pub fn download_model(name: &str, options: DownloadOptions) -> Result<PathBuf> {
    find(name, true, options)
}

fn samples_from(p: *mut f32, n: usize) -> Vec<f32> {
    let v = if n == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(p, n) }.to_vec() };
    unsafe { sys::quickasr_free(p.cast()) };
    v
}

/// A WAV file (integer or float PCM, any rate and channels) as 16 kHz mono samples.
pub fn read_wav(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let path = c_path(path.as_ref())?;
    let (mut p, mut n) = (ptr::null_mut(), 0usize);
    check(unsafe { sys::quickasr_read_wav(path.as_ptr(), &mut p, &mut n) })?;
    Ok(samples_from(p, n))
}

/// [`read_wav`] for a file already in memory.
pub fn decode_wav(data: &[u8]) -> Result<Vec<f32>> {
    let (mut p, mut n) = (ptr::null_mut(), 0usize);
    check(unsafe { sys::quickasr_decode_wav(data.as_ptr().cast(), data.len(), &mut p, &mut n) })?;
    Ok(samples_from(p, n))
}

/// How to load a model; `Default` is the C library's defaults.
#[derive(Debug, Clone)]
pub struct ModelOptions {
    /// "cpu", "gpu" (falls back to the CPU without one) or a device name. `None`: the GPU on
    /// Apple silicon when the library has the GPU path, else the CPU.
    pub device: Option<String>,
    /// Qwen encoder attention window, 1..8 s.
    pub enc_window: Duration,
    /// GGUF models: the mmproj file, when it is not the one beside the model.
    pub mmproj: Option<PathBuf>,
    /// Transcriptions and streams that may run on the model at the same time, 1..=64
    /// (default 1). Each beyond the first takes some memory of its own; they share the weights.
    pub max_concurrent: u32,
}

impl Default for ModelOptions {
    fn default() -> Self {
        let mut p: sys::quickasr_model_params = unsafe { std::mem::zeroed() };
        unsafe { sys::quickasr_model_params_init(&mut p, std::mem::size_of_val(&p)) };
        ModelOptions {
            device: None,
            enc_window: Duration::from_secs_f32(p.enc_window_sec),
            mmproj: None,
            max_concurrent: p.max_concurrent as u32,
        }
    }
}

/// Statistics of a model's last transcription or stream.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub audio: Duration,
    pub total: Duration,
    pub encode: Duration,
    pub decode: Duration,
    pub text_tokens: u32,
}

/// The C model, freed with its last user.
struct RawModel {
    ptr: NonNull<sys::quickasr_model>,
    /// Of the transcriptions running or about to
    calls: Mutex<CancelToken>,
}

// The C library's per-model calls are thread-safe; freeing has the only reference left (Drop).
unsafe impl Send for RawModel {}
unsafe impl Sync for RawModel {}

impl Drop for RawModel {
    fn drop(&mut self) {
        unsafe { sys::quickasr_model_free(self.ptr.as_ptr()) };
    }
}

/// A loaded model; clones share it. It takes calls from any thread, up to
/// [`ModelOptions::max_concurrent`] at a time (others fail with [`Status::Busy`]).
#[derive(Clone)]
pub struct Model {
    raw: Arc<RawModel>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model").field("name", &self.name()).field("device", &self.device()).finish()
    }
}

impl Model {
    /// Load a model directory (Qwen3-ASR 0.6B/1.7B or Cohere Transcribe 2, safetensors
    /// or GGUF) or a .gguf file with its mmproj file beside it; [`find_model`] and
    /// [`download_model`] give a named model's.
    pub fn load(path: impl AsRef<Path>, options: &ModelOptions) -> Result<Model> {
        let path = c_path(path.as_ref())?;
        let device = c_opt(&options.device)?;
        let mmproj = options.mmproj.as_deref().map(c_path).transpose()?;
        let mut p: sys::quickasr_model_params = unsafe { std::mem::zeroed() };
        unsafe { sys::quickasr_model_params_init(&mut p, std::mem::size_of_val(&p)) };
        p.device = ptr_of(&device);
        p.enc_window_sec = options.enc_window.as_secs_f32();
        p.mmproj = ptr_of(&mmproj);
        p.max_concurrent = options.max_concurrent.min(c_int::MAX as u32) as c_int;
        let mut m = ptr::null_mut();
        check(unsafe { sys::quickasr_model_load(path.as_ptr(), &p, &mut m) })?;
        let ptr = NonNull::new(m).expect("quickasr_model_load returned no model");
        Ok(Model { raw: Arc::new(RawModel { ptr, calls: Mutex::default() }) })
    }

    fn ptr(&self) -> *mut sys::quickasr_model {
        self.raw.ptr.as_ptr()
    }

    /// "qwen3-asr-0.6b", "qwen3-asr-1.7b" or "cohere-transcribe-2".
    pub fn name(&self) -> String {
        cstr(unsafe { sys::quickasr_model_name(self.ptr()) })
    }

    /// "cpu" or "gpu": where it actually runs.
    pub fn device(&self) -> String {
        cstr(unsafe { sys::quickasr_model_device(self.ptr()) })
    }

    /// Codes of the languages the `language` options accept ("zh", "en", ...); [`language_name`] names one.
    pub fn languages(&self) -> Vec<String> {
        let csv = cstr(unsafe { sys::quickasr_model_languages(self.ptr()) });
        csv.split(',').map(str::to_string).collect()
    }

    fn calls(&self) -> MutexGuard<'_, CancelToken> {
        self.raw.calls.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Stop its transcriptions ([`Status::Cancelled`]) and its streams, from another thread.
    pub fn cancel(&self) {
        std::mem::take(&mut *self.calls()).cancel(); // later calls get a new token
        unsafe { sys::quickasr_model_cancel(self.ptr()) };
    }

    pub fn stats(&self) -> Stats {
        let mut st = sys::quickasr_stats { struct_size: std::mem::size_of::<sys::quickasr_stats>() as u32, ..Default::default() };
        unsafe { sys::quickasr_model_stats(self.ptr(), &mut st) };
        let ms = |v: f64| Duration::from_secs_f64(v.max(0.0) / 1000.0);
        Stats {
            audio: ms(st.audio_ms),
            total: ms(st.total_ms),
            encode: ms(st.encode_ms),
            decode: ms(st.decode_ms),
            text_tokens: st.text_tokens.max(0) as u32,
        }
    }

    /// Transcribe mono samples; blocks until done ([`TranscribeOptions::cancel`]
    /// and [`Model::cancel`] stop it: [`Status::Cancelled`]).
    pub fn transcribe(&self, samples: &[f32], options: &TranscribeOptions) -> Result<String> {
        self.run(options, options.sample_rate, |p, out| unsafe {
            sys::quickasr_transcribe(self.ptr(), samples.as_ptr(), samples.len(), p, out)
        })
    }

    /// [`Model::transcribe`] for 16-bit samples.
    pub fn transcribe_i16(&self, samples: &[i16], options: &TranscribeOptions) -> Result<String> {
        self.run(options, options.sample_rate, |p, out| unsafe {
            sys::quickasr_transcribe_s16(self.ptr(), samples.as_ptr(), samples.len(), p, out)
        })
    }

    /// [`Model::transcribe`] for a WAV file, which has its own sample rate.
    pub fn transcribe_wav(&self, path: impl AsRef<Path>, options: &TranscribeOptions) -> Result<String> {
        let samples = read_wav(path)?;
        self.run(options, 16000, |p, out| unsafe {
            sys::quickasr_transcribe(self.ptr(), samples.as_ptr(), samples.len(), p, out)
        })
    }

    fn run(
        &self,
        options: &TranscribeOptions,
        sample_rate: u32,
        call: impl FnOnce(*const sys::quickasr_transcribe_params, *mut *mut c_char) -> c_int,
    ) -> Result<String> {
        let calls = self.calls().clone();
        let flag = CallFlag::new(options.cancel.iter().cloned().chain([calls]));
        let language = c_opt(&options.language)?;
        let prompt = c_opt(&options.prompt)?;
        let mut p: sys::quickasr_transcribe_params = unsafe { std::mem::zeroed() };
        unsafe { sys::quickasr_transcribe_params_init(&mut p, std::mem::size_of_val(&p)) };
        p.language = ptr_of(&language);
        p.prompt = ptr_of(&prompt);
        p.segment_sec = options.segment.map_or(0.0, |d| d.as_secs_f32());
        p.search_sec = options.search.as_secs_f32();
        p.cancel = flag.as_ptr();
        p.past_text = options.past_text as c_int;
        p.skip_silence = options.skip_silence as c_int;
        p.sample_rate = sample_rate as c_int;
        let mut out: *mut c_char = ptr::null_mut();
        check(call(&p, &mut out))?;
        let text = cstr(out);
        unsafe { sys::quickasr_free(out.cast()) };
        Ok(text)
    }

    /// Start a stream on this model, which it keeps loaded.
    pub fn stream(&self, options: &StreamOptions) -> Result<Stream> {
        let language = c_opt(&options.language)?;
        let prompt = c_opt(&options.prompt)?;
        let mut p: sys::quickasr_stream_params = unsafe { std::mem::zeroed() };
        unsafe { sys::quickasr_stream_params_init(&mut p, std::mem::size_of_val(&p)) };
        p.language = ptr_of(&language);
        p.prompt = ptr_of(&prompt);
        p.chunk_sec = options.chunk.as_secs_f32();
        p.max_new_tokens = options.max_new_tokens as c_int;
        p.skip_silence = options.skip_silence as c_int;
        p.speech_gate = options.speech_gate.unwrap_or(0.0);
        p.idle_flush_ms = millis(options.idle_flush);
        p.pause_reset_ms = millis(options.pause_reset);
        p.past_text = options.past_text as c_int;
        p.sample_rate = options.sample_rate as c_int;
        let mut s = ptr::null_mut();
        check(unsafe { sys::quickasr_stream_start(self.ptr(), &p, &mut s) })?;
        Ok(Stream {
            raw: NonNull::new(s).expect("quickasr_stream_start returned no stream"),
            reader: Mutex::new(()),
            _model: self.raw.clone(),
        })
    }
}

/// Offline options; `Default` is the C library's defaults.
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// Force the language: a name ("Chinese") or code ("zh"); `None` detects it.
    pub language: Option<String>,
    /// Context that biases spelling (Qwen only).
    pub prompt: Option<String>,
    /// Split into segments of about this long; `None`: 30 s for audio over a minute, shorter at once.
    pub segment: Option<Duration>,
    /// Look for a pause this far around a segment's end to cut there.
    pub search: Duration,
    /// Segments: condition on the previous text.
    pub past_text: bool,
    /// Drop long silent spans first.
    pub skip_silence: bool,
    /// Of the samples, 4000..384000 Hz.
    pub sample_rate: u32,
    /// Stops the call.
    pub cancel: Option<CancelToken>,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        let mut p: sys::quickasr_transcribe_params = unsafe { std::mem::zeroed() };
        unsafe { sys::quickasr_transcribe_params_init(&mut p, std::mem::size_of_val(&p)) };
        TranscribeOptions {
            language: None,
            prompt: None,
            segment: (p.segment_sec > 0.0).then(|| Duration::from_secs_f32(p.segment_sec)),
            search: Duration::from_secs_f32(p.search_sec),
            past_text: p.past_text != 0,
            skip_silence: p.skip_silence != 0,
            sample_rate: p.sample_rate as u32,
            cancel: None,
        }
    }
}

/// Streaming options; `Default` is the C library's defaults.
#[derive(Debug, Clone)]
pub struct StreamOptions {
    pub language: Option<String>,
    /// Qwen only.
    pub prompt: Option<String>,
    /// Decode step, 1..8 s.
    pub chunk: Duration,
    /// Tokens per step.
    pub max_new_tokens: u32,
    /// Skip chunks without speech.
    pub skip_silence: bool,
    /// With a language: skip steps the model reads as no speech with at least this probability; `None`: off.
    pub speech_gate: Option<f32>,
    /// Decode what is buffered after this long without audio; `None`: off.
    pub idle_flush: Option<Duration>,
    /// Drop the text context after a pause this long; `None`: off.
    pub pause_reset: Option<Duration>,
    /// Feed committed text back as context.
    pub past_text: bool,
    /// Of the audio pushed, 4000..384000 Hz.
    pub sample_rate: u32,
}

impl Default for StreamOptions {
    fn default() -> Self {
        let mut p: sys::quickasr_stream_params = unsafe { std::mem::zeroed() };
        unsafe { sys::quickasr_stream_params_init(&mut p, std::mem::size_of_val(&p)) };
        StreamOptions {
            language: None,
            prompt: None,
            chunk: Duration::from_secs_f32(p.chunk_sec),
            max_new_tokens: p.max_new_tokens.max(0) as u32,
            skip_silence: p.skip_silence != 0,
            speech_gate: (p.speech_gate > 0.0).then_some(p.speech_gate),
            idle_flush: (p.idle_flush_ms > 0).then(|| Duration::from_millis(p.idle_flush_ms as u64)),
            pause_reset: (p.pause_reset_ms > 0).then(|| Duration::from_millis(p.pause_reset_ms as u64)),
            past_text: p.past_text != 0,
            sample_rate: p.sample_rate as u32,
        }
    }
}

/// `commit`: new final text to append, never revised. `tail`: the
/// provisional text after all committed text; it replaces the previous one.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Update {
    pub commit: String,
    pub tail: String,
}

/// What [`Stream::next_timeout`] got.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Next {
    Update(Update),
    Timeout,
    End,
}

/// A stream on a model: push audio as it arrives, read updates. Shared
/// between threads (push from an audio thread, read from another).
///
/// Dropping it cancels what is left.
pub struct Stream {
    raw: NonNull<sys::quickasr_stream>,
    reader: Mutex<()>, // one reader at a time
    _model: Arc<RawModel>, // dropped after Drop frees the stream
}

unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Append mono samples; never waits for decoding.
    pub fn push(&self, samples: &[f32]) -> Result<()> {
        check(unsafe { sys::quickasr_stream_push(self.raw.as_ptr(), samples.as_ptr(), samples.len()) }).map(|_| ())
    }

    /// Append mono 16-bit samples.
    pub fn push_i16(&self, samples: &[i16]) -> Result<()> {
        check(unsafe { sys::quickasr_stream_push_s16(self.raw.as_ptr(), samples.as_ptr(), samples.len()) }).map(|_| ())
    }

    /// No more audio: the rest is decoded and committed, then the updates end.
    pub fn finish(&self) -> Result<()> {
        check(unsafe { sys::quickasr_stream_finish(self.raw.as_ptr()) }).map(|_| ())
    }

    /// Stop after the step in progress, dropping text not committed yet.
    pub fn cancel(&self) -> Result<()> {
        check(unsafe { sys::quickasr_stream_cancel(self.raw.as_ptr()) }).map(|_| ())
    }

    /// The next update, waiting at most `timeout`.
    pub fn next_timeout(&self, timeout: Duration) -> Result<Next> {
        self.next_ms(if timeout.is_zero() { 0 } else { millis(Some(timeout)) })
    }

    /// The next update, waiting for it; `None` once the stream is over.
    pub fn next(&self) -> Result<Option<Update>> {
        match self.next_ms(-1)? {
            Next::Update(u) => Ok(Some(u)),
            _ => Ok(None),
        }
    }

    fn next_ms(&self, ms: c_int) -> Result<Next> {
        let _one = self.reader.lock().unwrap_or_else(|e| e.into_inner());
        let (mut c, mut t): (*const c_char, *const c_char) = (ptr::null(), ptr::null());
        match check(unsafe { sys::quickasr_stream_next(self.raw.as_ptr(), ms, &mut c, &mut t) })? {
            sys::QUICKASR_OK => Ok(Next::Update(Update { commit: cstr(c), tail: cstr(t) })),
            sys::QUICKASR_TIMEOUT => Ok(Next::Timeout),
            _ => Ok(Next::End),
        }
    }

    /// Every update until the stream is over.
    pub fn updates(&self) -> Updates<'_> {
        Updates { stream: self }
    }

    /// All committed text once the stream is over; `None` before, and after a cancel.
    pub fn text(&self) -> Option<String> {
        let p = unsafe { sys::quickasr_stream_text(self.raw.as_ptr()) };
        (!p.is_null()).then(|| cstr(p))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { sys::quickasr_stream_free(self.raw.as_ptr()) };
    }
}

/// Iterator of [`Stream::updates`].
pub struct Updates<'s> {
    stream: &'s Stream,
}

impl Iterator for Updates<'_> {
    type Item = Result<Update>;

    fn next(&mut self) -> Option<Self::Item> {
        self.stream.next().transpose()
    }
}
