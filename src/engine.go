// Package engine is the cgo part of github.com/nexustar/quickasr: this
// directory holds the C library, which cgo compiles only from the package's
// own directory. Import the module's root package instead.
package engine

/*
#cgo !quickasr_system CFLAGS: -O3 -ffast-math -DUSE_BLAS -DQUICKASR_STATIC
#cgo darwin,!quickasr_system CFLAGS: -DACCELERATE_NEW_LAPACK
#cgo darwin,!quickasr_system LDFLAGS: -framework Accelerate
#cgo quickasr_native CFLAGS: -march=native
#cgo darwin,arm64,!quickasr_native CFLAGS: -mcpu=apple-m1
#cgo amd64,!quickasr_native CFLAGS: -march=x86-64-v3
#cgo linux,arm64,!quickasr_native CFLAGS: -march=armv8-a
#cgo linux,!quickasr_system windows,!quickasr_system CFLAGS: -DUSE_OPENBLAS
#cgo linux,!quickasr_system windows,!quickasr_system pkg-config: openblas
#cgo linux,!quickasr_system LDFLAGS: -lm -lpthread
#cgo quickasr_system pkg-config: quickasr
#include <stdlib.h>
#include "quickasr.h"
extern void quickasrGoProgress(uint64_t done, uint64_t total, void *userdata);
extern void quickasrGoLog(char *line, void *userdata);
*/
import "C"

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"iter"
	"runtime"
	"runtime/cgo"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

// Error is a failure of the C library: Status is its quickasr_status, Code
// its name (e.g. "QUICKASR_ERR_BUSY"). errors.Is(err, ErrBusy) tests the status.
type Error struct {
	Status  int
	Code    string
	Message string
}

func (e *Error) Error() string { return e.Message }

func (e *Error) Is(target error) bool {
	t, ok := target.(*Error)
	// ErrClosed shares ErrState's status, but not every ErrState is a closed handle
	return ok && t != ErrClosed && t.Status == e.Status
}

var (
	ErrInvalid     = &Error{Status: -1, Code: "QUICKASR_ERR_INVALID"}
	ErrUnsupported = &Error{Status: -2, Code: "QUICKASR_ERR_UNSUPPORTED"}
	ErrLoad        = &Error{Status: -3, Code: "QUICKASR_ERR_LOAD"}
	ErrBusy        = &Error{Status: -4, Code: "QUICKASR_ERR_BUSY"}
	ErrState       = &Error{Status: -5, Code: "QUICKASR_ERR_STATE"}
	ErrNoMem       = &Error{Status: -6, Code: "QUICKASR_ERR_NOMEM"}
	ErrFailed      = &Error{Status: -7, Code: "QUICKASR_ERR_FAILED"}
	ErrIO          = &Error{Status: -8, Code: "QUICKASR_ERR_IO"}
	ErrCancelled   = &Error{Status: -9, Code: "QUICKASR_ERR_CANCELLED"}
	// ErrNotFound: FindModel's model is not downloaded.
	ErrNotFound = &Error{Status: -10, Code: "QUICKASR_ERR_NOT_FOUND"}
	// ErrClosed: the Model or Stream was closed.
	ErrClosed = &Error{Status: -5, Code: "QUICKASR_ERR_STATE", Message: "closed"}
)

// call runs f and, if it fails, takes the C library's error message, which is
// per OS thread: both on the same thread.
func call(f func() C.int) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	rc := f()
	if rc >= 0 {
		return nil
	}
	return &Error{
		Status:  int(rc),
		Code:    C.GoString(C.quickasr_status_name(rc)),
		Message: C.GoString(C.quickasr_last_error()),
	}
}

func cstring(s string) *C.char {
	if s == "" {
		return nil
	}
	return C.CString(s)
}

// LanguageName: English name ("Chinese") of a language given by code or name, in any case; "" if it is none.
func LanguageName(language string) string {
	c := C.CString(language)
	defer C.free(unsafe.Pointer(c))
	return C.GoString(C.quickasr_language_name(c))
}

// LanguageCode: code ("zh") of a language given by code or name, in any case; "" if it is none.
func LanguageCode(language string) string {
	c := C.CString(language)
	defer C.free(unsafe.Pointer(c))
	return C.GoString(C.quickasr_language_code(c))
}

// Version of the C library ("dev" for a source build).
func Version() string { return C.GoString(C.quickasr_version()) }

// SetLogLevel sets what the library reports: 0 errors only (default), 1 info, 2 debug; to
// stderr, or SetLogCallback's function.
func SetLogLevel(level int) { C.quickasr_set_log_level(C.int(level)) }

var (
	logMu sync.Mutex // held to change the callback
	logFn atomic.Pointer[func(line string)]
)

//export quickasrGoLog
func quickasrGoLog(line *C.char, _ unsafe.Pointer) {
	if fn := logFn.Load(); fn != nil {
		(*fn)(C.GoString(line))
	}
}

// SetLogCallback gives the library's messages to fn, a line at a time, instead of writing
// them to stderr; nil: stderr again. For the whole process. Calls come from the library's
// threads too, never two at once; fn must not call this package, and the library waits for it.
func SetLogCallback(fn func(line string)) {
	logMu.Lock()
	defer logMu.Unlock()
	// The C call returns when no thread is in the callback: the old fn is not called after it
	if fn == nil {
		C.quickasr_set_log_callback(nil, nil)
		logFn.Store(nil)
		return
	}
	logFn.Store(&fn)
	C.quickasr_set_log_callback(C.quickasr_log_fn(C.quickasrGoLog), nil)
}

// SetThreads sets the inference threads of the process; 0: one per performance core.
func SetThreads(n int) error {
	return call(func() C.int { return C.quickasr_set_threads(C.int(n)) })
}

// Device is one place a model can run (see ModelOptions.Device).
type Device struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Type        string `json:"type"`
}

// Devices lists the CPU and, in a GPU build, the GPUs.
func Devices() ([]Device, error) {
	var js *C.char
	if err := call(func() C.int { return C.quickasr_list_devices(&js) }); err != nil {
		return nil, err
	}
	defer C.quickasr_free(unsafe.Pointer(js))
	var out []Device
	err := json.Unmarshal([]byte(C.GoString(js)), &out)
	return out, err
}

// ModelInfo is a model that FindModel and DownloadModel know by name.
type ModelInfo struct {
	Name        string   `json:"name"`
	Aliases     []string `json:"aliases"` // other names for it, the shortest first
	Description string   `json:"description"`
	Bytes       int64    `json:"bytes"` // download size
	Downloaded  bool     `json:"downloaded"`
	Path        string   `json:"path"`    // where it is, or would be
	Default     bool     `json:"default"` // the one "" means
}

// Models lists the models known by name.
func Models() ([]ModelInfo, error) {
	var js *C.char
	if err := call(func() C.int { return C.quickasr_list_models(&js) }); err != nil {
		return nil, err
	}
	defer C.quickasr_free(unsafe.Pointer(js))
	var out []ModelInfo
	err := json.Unmarshal([]byte(C.GoString(js)), &out)
	return out, err
}

func samplesFrom(x *C.float, n C.size_t) []float32 {
	defer C.quickasr_free(unsafe.Pointer(x))
	if n == 0 {
		return []float32{}
	}
	out := make([]float32, int(n))
	copy(out, unsafe.Slice((*float32)(unsafe.Pointer(x)), int(n)))
	return out
}

// ReadWAV reads a WAV file (integer or float PCM, any rate and channels) as
// 16 kHz mono samples.
func ReadWAV(path string) ([]float32, error) {
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	var x *C.float
	var n C.size_t
	if err := call(func() C.int { return C.quickasr_read_wav(p, &x, &n) }); err != nil {
		return nil, err
	}
	return samplesFrom(x, n), nil
}

// DecodeWAV is ReadWAV for a file already in memory.
func DecodeWAV(data []byte) ([]float32, error) {
	if len(data) == 0 {
		return nil, &Error{Status: -1, Code: "QUICKASR_ERR_INVALID", Message: "no data"}
	}
	var x *C.float
	var n C.size_t
	err := call(func() C.int {
		return C.quickasr_decode_wav(unsafe.Pointer(&data[0]), C.size_t(len(data)), &x, &n)
	})
	if err != nil {
		return nil, err
	}
	return samplesFrom(x, n), nil
}

// A cancel flag of the C API: an int that a C call polls and other goroutines set.
type cancelFlag struct {
	v   *int32
	pin runtime.Pinner
}

// The caller must unpin it (flag.pin.Unpin), whatever happens: the runtime
// panics when it collects a pinned one.
func newCancelFlag() *cancelFlag {
	f := &cancelFlag{v: new(int32)}
	f.pin.Pin(f.v)
	return f
}

func (f *cancelFlag) c() *C.int { return (*C.int)(unsafe.Pointer(f.v)) }
func (f *cancelFlag) set()      { atomic.StoreInt32(f.v, 1) }

// under runs call with the flag, which ctx ending sets.
func (f *cancelFlag) under(ctx context.Context, call func() error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	defer context.AfterFunc(ctx, f.set)()
	err := call()
	if errors.Is(err, ErrCancelled) && ctx.Err() != nil {
		return ctx.Err()
	}
	return err
}

//export quickasrGoProgress
func quickasrGoProgress(done, total C.uint64_t, userdata unsafe.Pointer) {
	(*(*cgo.Handle)(userdata)).Value().(func(done, total int64))(int64(done), int64(total))
}

func findModel(ctx context.Context, name string, download bool, progress func(done, total int64)) (string, error) {
	var path string
	flag := newCancelFlag()
	defer flag.pin.Unpin()
	err := flag.under(ctx, func() error {
		var p C.quickasr_find_params
		C.quickasr_find_params_init(&p, C.size_t(unsafe.Sizeof(p)))
		p.download, p.cancel = cbool(download), flag.c()
		if progress != nil {
			h := cgo.NewHandle(progress)
			defer h.Delete()
			var pin runtime.Pinner
			pin.Pin(&h)
			defer pin.Unpin()
			p.progress, p.userdata = C.quickasr_progress_fn(C.quickasrGoProgress), unsafe.Pointer(&h)
		}
		cname := cstring(name)
		defer C.free(unsafe.Pointer(cname))
		var out *C.char
		if err := call(func() C.int { return C.quickasr_find_model(cname, &p, &out) }); err != nil {
			return err
		}
		path = C.GoString(out)
		C.quickasr_free(unsafe.Pointer(out))
		return nil
	})
	return path, err
}

// FindModel gives the path, for LoadModel, of a model named as for the CLI's -m
// ("qwen-0.6b", "cohere-nano", ...; "": the CLI's default model). ErrNotFound: it
// is not downloaded.
func FindModel(name string) (string, error) {
	return findModel(context.Background(), name, false, nil)
}

// DownloadModel is FindModel, but downloads the model first if it is missing
// (gigabytes, with curl, into the CLI's cache). It resumes a download that ctx or a
// failure ended. progress (may be nil) is called with the bytes so far and in all, a
// few times a second while it downloads.
func DownloadModel(ctx context.Context, name string, progress func(done, total int64)) (string, error) {
	return findModel(ctx, name, true, progress)
}

// ModelOptions: zero values are the defaults.
type ModelOptions struct {
	// "cpu", "gpu" (falls back to the CPU without one) or a name from Devices. Default: the GPU
	// on Apple silicon when the library has the GPU path, else the CPU.
	Device string
	// Qwen encoder attention window, 1..8 s (default 8 s).
	EncWindow time.Duration
	// GGUF models: the mmproj file, when it is not the one beside the model.
	MMProj string
	// Transcriptions and streams that may run on the model at the same time, 1..64
	// (default 1); another fails with ErrBusy. Each beyond the first takes some memory of
	// its own; they share the weights.
	MaxConcurrent int
}

// Model is a loaded model. Its methods may be called from several goroutines.
type Model struct {
	name, device string
	languages    []string

	mu sync.RWMutex // write-held only to free it
	m  *C.quickasr_model

	callsMu sync.Mutex
	closing bool
	calls   map[*cancelFlag]struct{} // transcriptions running or about to
}

// LoadModel loads a model directory (Qwen3-ASR 0.6B/1.7B or Cohere Transcribe
// 2, safetensors or GGUF) or a .gguf file with its mmproj file beside it;
// FindModel and DownloadModel give a named model's. opts may be nil.
func LoadModel(path string, opts *ModelOptions) (*Model, error) {
	var o ModelOptions
	if opts != nil {
		o = *opts
	}
	var p C.quickasr_model_params
	C.quickasr_model_params_init(&p, C.size_t(unsafe.Sizeof(p)))
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	dev := cstring(o.Device)
	defer C.free(unsafe.Pointer(dev))
	p.device = dev
	mmproj := cstring(o.MMProj)
	defer C.free(unsafe.Pointer(mmproj))
	p.mmproj = mmproj
	if o.EncWindow != 0 {
		p.enc_window_sec = C.float(o.EncWindow.Seconds())
	}
	if o.MaxConcurrent != 0 {
		p.max_concurrent = C.int(o.MaxConcurrent)
	}
	var m *C.quickasr_model
	if err := call(func() C.int { return C.quickasr_model_load(cpath, &p, &m) }); err != nil {
		return nil, err
	}
	model := &Model{
		m:      m,
		name:   C.GoString(C.quickasr_model_name(m)),
		device: C.GoString(C.quickasr_model_device(m)),
		calls:  map[*cancelFlag]struct{}{},
	}
	model.languages = strings.Split(C.GoString(C.quickasr_model_languages(m)), ",")
	runtime.SetFinalizer(model, (*Model).Close)
	return model, nil
}

// stop sets the flags of the model's transcriptions, and ends its streams.
func (m *Model) stop(closing bool) {
	m.callsMu.Lock()
	m.closing = m.closing || closing
	for f := range m.calls {
		f.set()
	}
	m.callsMu.Unlock()
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.m != nil {
		C.quickasr_model_cancel(m.m)
	}
}

// Close frees the model; what still runs on it is cancelled first.
func (m *Model) Close() {
	m.stop(true)
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.m != nil {
		C.quickasr_model_free(m.m)
		m.m = nil
	}
	runtime.SetFinalizer(m, nil)
}

// with runs f on the open model.
func (m *Model) with(f func(*C.quickasr_model) error) error {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.m == nil {
		return ErrClosed
	}
	return f(m.m)
}

// Name: "qwen3-asr-0.6b", "qwen3-asr-1.7b" or "cohere-transcribe-2".
func (m *Model) Name() string { return m.name }

// Device: "cpu" or "gpu", where it actually runs.
func (m *Model) Device() string { return m.device }

// Languages: codes of the languages the Language options accept ("zh", "en", ...); LanguageName names one.
func (m *Model) Languages() []string { return append([]string(nil), m.languages...) }

// Cancel stops the transcriptions and streams running on the model.
func (m *Model) Cancel() { m.stop(false) }

// Stats of the model's last transcription or stream.
type Stats struct {
	Audio, Total, Encode, Decode time.Duration
	TextTokens                   int
}

func (m *Model) Stats() Stats {
	var st C.quickasr_stats
	st.struct_size = C.uint32_t(unsafe.Sizeof(st))
	m.with(func(cm *C.quickasr_model) error {
		C.quickasr_model_stats(cm, &st)
		return nil
	})
	ms := func(v C.double) time.Duration { return time.Duration(float64(v) * float64(time.Millisecond)) }
	return Stats{Audio: ms(st.audio_ms), Total: ms(st.total_ms), Encode: ms(st.encode_ms),
		Decode: ms(st.decode_ms), TextTokens: int(st.text_tokens)}
}

// TranscribeOptions: zero values are the defaults.
type TranscribeOptions struct {
	// Force the language: a name ("Chinese") or code ("zh"); "" detects it.
	Language string
	// Context that biases spelling (Qwen only).
	Prompt string
	// Split into segments of about this long; 0: 30 s for audio over a minute, shorter at once.
	Segment time.Duration
	// Look for a pause this far around a segment's end to cut there (default 3 s; negative: do not).
	Search time.Duration
	// Segments: condition on the previous text.
	PastText bool
	// Drop long silent spans first.
	SkipSilence bool
	// Of the samples, 4000..384000 Hz (default 16000).
	SampleRate int
}

func cbool(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

// Transcribe mono samples. When ctx ends first it stops and returns
// ctx.Err(); Cancel and Close stop it with ErrCancelled. opts may be nil.
func (m *Model) Transcribe(ctx context.Context, samples []float32, opts *TranscribeOptions) (string, error) {
	return m.transcribe(ctx, opts, func(cm *C.quickasr_model, p *C.quickasr_transcribe_params, out **C.char) C.int {
		return C.quickasr_transcribe(cm, (*C.float)(unsafe.Pointer(unsafe.SliceData(samples))), C.size_t(len(samples)), p, out)
	})
}

// TranscribeInt16 is Transcribe for 16-bit samples.
func (m *Model) TranscribeInt16(ctx context.Context, samples []int16, opts *TranscribeOptions) (string, error) {
	return m.transcribe(ctx, opts, func(cm *C.quickasr_model, p *C.quickasr_transcribe_params, out **C.char) C.int {
		return C.quickasr_transcribe_s16(cm, (*C.int16_t)(unsafe.Pointer(unsafe.SliceData(samples))), C.size_t(len(samples)), p, out)
	})
}

// TranscribeWAV is Transcribe for a WAV file, which has its own sample rate.
func (m *Model) TranscribeWAV(ctx context.Context, path string, opts *TranscribeOptions) (string, error) {
	samples, err := ReadWAV(path)
	if err != nil {
		return "", err
	}
	var o TranscribeOptions
	if opts != nil {
		o = *opts
	}
	o.SampleRate = 0 // ReadWAV's
	return m.Transcribe(ctx, samples, &o)
}

func (m *Model) transcribe(ctx context.Context, opts *TranscribeOptions,
	run func(*C.quickasr_model, *C.quickasr_transcribe_params, **C.char) C.int) (string, error) {
	var o TranscribeOptions
	if opts != nil {
		o = *opts
	}
	var p C.quickasr_transcribe_params
	C.quickasr_transcribe_params_init(&p, C.size_t(unsafe.Sizeof(p)))
	lang, prompt := cstring(o.Language), cstring(o.Prompt)
	defer C.free(unsafe.Pointer(lang))
	defer C.free(unsafe.Pointer(prompt))
	p.language, p.prompt = lang, prompt
	p.segment_sec = C.float(o.Segment.Seconds())
	if o.Search != 0 {
		p.search_sec = C.float(max(0, o.Search.Seconds()))
	}
	p.past_text, p.skip_silence = cbool(o.PastText), cbool(o.SkipSilence)
	if o.SampleRate != 0 {
		p.sample_rate = C.int(o.SampleRate)
	}

	flag := newCancelFlag()
	defer flag.pin.Unpin()
	p.cancel = flag.c()
	m.callsMu.Lock()
	if m.closing {
		m.callsMu.Unlock()
		return "", ErrClosed
	}
	m.calls[flag] = struct{}{}
	m.callsMu.Unlock()
	defer func() {
		m.callsMu.Lock()
		delete(m.calls, flag)
		m.callsMu.Unlock()
	}()

	var text string
	err := m.with(func(cm *C.quickasr_model) error {
		return flag.under(ctx, func() error {
			var out *C.char
			if err := call(func() C.int { return run(cm, &p, &out) }); err != nil {
				return err
			}
			text = C.GoString(out)
			C.quickasr_free(unsafe.Pointer(out))
			return nil
		})
	})
	return text, err
}

// StreamOptions: zero values are the defaults.
type StreamOptions struct {
	// Force the language, as in TranscribeOptions.
	Language string
	// Context that biases spelling (Qwen only).
	Prompt string
	// Decode step, 1..8 s (default 2 s).
	Chunk time.Duration
	// Tokens per step (default 32).
	MaxNewTokens int
	// Decode chunks without speech too, instead of skipping them.
	KeepSilence bool
	// With a language: skip steps the model reads as no speech with at least this
	// probability (default 0.5; negative: never).
	SpeechGate float32
	// Decode what is buffered after this long without audio (default 800 ms; negative: never).
	IdleFlush time.Duration
	// Drop the text context after a pause this long (default 3 s; negative: never).
	PauseReset time.Duration
	// Do not feed committed text back as context.
	NoPastText bool
	// Of the audio pushed, 4000..384000 Hz (default 16000).
	SampleRate int
}

// millis gives an option in ms: 0 the default, negative off (0 in the C API).
func millis(d time.Duration, def C.int) C.int {
	switch {
	case d == 0:
		return def
	case d < 0:
		return 0
	}
	return C.int(min((d+time.Millisecond-1)/time.Millisecond, 1<<31-1))
}

// Stream takes audio as it arrives and gives the text: see Next. Push,
// Finish, Cancel and Next may be called from different goroutines; Next from
// one at a time.
type Stream struct {
	mu    sync.RWMutex // write-held only to free it
	s     *C.quickasr_stream
	model *Model // kept alive while the stream is
}

// Update: Commit is new final text to append, never revised; Tail the
// provisional text after all committed text, which replaces the previous one.
type Update struct {
	Commit, Tail string
}

// StartStream starts a stream. opts may be nil.
func (m *Model) StartStream(opts *StreamOptions) (*Stream, error) {
	var o StreamOptions
	if opts != nil {
		o = *opts
	}
	var p C.quickasr_stream_params
	C.quickasr_stream_params_init(&p, C.size_t(unsafe.Sizeof(p)))
	lang, prompt := cstring(o.Language), cstring(o.Prompt)
	defer C.free(unsafe.Pointer(lang))
	defer C.free(unsafe.Pointer(prompt))
	p.language, p.prompt = lang, prompt
	if o.Chunk != 0 {
		p.chunk_sec = C.float(o.Chunk.Seconds())
	}
	if o.MaxNewTokens != 0 {
		p.max_new_tokens = C.int(o.MaxNewTokens)
	}
	if o.SpeechGate != 0 {
		p.speech_gate = C.float(max(0, o.SpeechGate))
	}
	p.idle_flush_ms = millis(o.IdleFlush, p.idle_flush_ms)
	p.pause_reset_ms = millis(o.PauseReset, p.pause_reset_ms)
	p.skip_silence, p.past_text = cbool(!o.KeepSilence), cbool(!o.NoPastText)
	if o.SampleRate != 0 {
		p.sample_rate = C.int(o.SampleRate)
	}
	var s *C.quickasr_stream
	err := m.with(func(cm *C.quickasr_model) error {
		return call(func() C.int { return C.quickasr_stream_start(cm, &p, &s) })
	})
	if err != nil {
		return nil, err
	}
	st := &Stream{s: s, model: m}
	runtime.SetFinalizer(st, (*Stream).Close)
	return st, nil
}

func (s *Stream) with(f func(*C.quickasr_stream) error) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.s == nil {
		return ErrClosed
	}
	return f(s.s)
}

// Push appends mono samples. It never waits for decoding.
func (s *Stream) Push(samples []float32) error {
	if len(samples) == 0 {
		return nil
	}
	return s.with(func(cs *C.quickasr_stream) error {
		return call(func() C.int {
			return C.quickasr_stream_push(cs, (*C.float)(unsafe.Pointer(&samples[0])), C.size_t(len(samples)))
		})
	})
}

// PushInt16 appends mono 16-bit samples.
func (s *Stream) PushInt16(samples []int16) error {
	if len(samples) == 0 {
		return nil
	}
	return s.with(func(cs *C.quickasr_stream) error {
		return call(func() C.int {
			return C.quickasr_stream_push_s16(cs, (*C.int16_t)(unsafe.Pointer(&samples[0])), C.size_t(len(samples)))
		})
	})
}

// Finish ends the input: the rest is decoded and committed, then Next
// returns io.EOF.
func (s *Stream) Finish() error {
	return s.with(func(cs *C.quickasr_stream) error {
		C.quickasr_stream_finish(cs)
		return nil
	})
}

// Cancel stops after the step in progress, dropping text not committed yet.
func (s *Stream) Cancel() error {
	return s.with(func(cs *C.quickasr_stream) error {
		C.quickasr_stream_cancel(cs)
		return nil
	})
}

// Next waits for the next update. It returns io.EOF once the stream is over
// and every update was read, ctx.Err() when ctx ends first.
func (s *Stream) Next(ctx context.Context) (Update, error) {
	var u Update
	err := s.with(func(cs *C.quickasr_stream) error {
		for {
			if err := ctx.Err(); err != nil {
				return err
			}
			wait := int64(-1)
			if ctx.Done() != nil {
				wait = 50 // slices, to notice ctx
			}
			if d, ok := ctx.Deadline(); ok {
				wait = max(0, min(wait, time.Until(d).Milliseconds()+1))
			}
			var c, t *C.char
			var rc C.int
			err := call(func() C.int {
				rc = C.quickasr_stream_next(cs, C.int(wait), &c, &t)
				return rc
			})
			if err != nil {
				return err
			}
			switch rc {
			case C.QUICKASR_OK:
				u = Update{Commit: C.GoString(c), Tail: C.GoString(t)}
				return nil
			case C.QUICKASR_END:
				return io.EOF
			}
		}
	})
	return u, err
}

// Updates ranges over the updates until the stream is over. An error (ctx.Err()
// when ctx ends first) is the last pair. Leaving the loop does not end the stream.
func (s *Stream) Updates(ctx context.Context) iter.Seq2[Update, error] {
	return func(yield func(Update, error) bool) {
		for {
			u, err := s.Next(ctx)
			if err == io.EOF || !yield(u, err) || err != nil {
				return
			}
		}
	}
}

// Text is all committed text once the stream is over ("" before, and after a cancel).
func (s *Stream) Text() string {
	var t string
	s.with(func(cs *C.quickasr_stream) error {
		t = C.GoString(C.quickasr_stream_text(cs))
		return nil
	})
	return t
}

// Close cancels the stream if it still runs and frees it.
func (s *Stream) Close() {
	s.mu.RLock()
	if s.s != nil {
		C.quickasr_stream_cancel(s.s)
	}
	s.mu.RUnlock()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.s != nil {
		C.quickasr_stream_free(s.s)
		s.s = nil
	}
	s.model = nil
	runtime.SetFinalizer(s, nil)
}
