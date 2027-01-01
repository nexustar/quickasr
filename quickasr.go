// Package quickasr is speech to text on this machine: Qwen3-ASR and Cohere
// Transcribe 2 models, offline or streaming, through the C library of
// github.com/nexustar/quickasr (quickasr.h), which cgo compiles from this
// module's sources.
//
// It needs a C compiler and BLAS: Accelerate on macOS, OpenBLAS elsewhere
// (Debian/Ubuntu: apt install libopenblas-dev; found with pkg-config). It
// builds for the CPU (x86-64-v3 on amd64); -tags quickasr_native tunes it to
// the build machine.
//
// For the GPU, build and install the C library with it (make gpu-lib install in
// the repository) and use -tags quickasr_system, which links that library, found
// with pkg-config, instead of compiling the sources.
//
//	path, err := quickasr.DownloadModel(ctx, "qwen-0.6b", nil)
//	m, err := quickasr.LoadModel(path, nil)
//	text, err := m.TranscribeWAV(ctx, "talk.wav", nil) // or Transcribe, TranscribeInt16: samples
//
//	s, err := m.StartStream(&quickasr.StreamOptions{Language: "en"})
//	go func() { // from the audio source, as it arrives
//		s.Push(samples)
//		s.Finish()
//	}()
//	for u, err := range s.Updates(ctx) {
//		// u.Commit: final text to append; u.Tail: provisional, replaces the last one
//	}
//
// A model runs ModelOptions.MaxConcurrent transcriptions and streams at a time (default
// 1); another fails with ErrBusy.
//
// The types are those of the engine package (directory src, with the C code
// cgo compiles), where their methods are documented.
package quickasr

import (
	"context"

	engine "github.com/nexustar/quickasr/src"
)

type (
	// Model is a loaded model. Its methods may be called from several goroutines.
	Model = engine.Model
	// Stream takes audio as it arrives and gives the text: Push, Finish, Updates.
	Stream = engine.Stream
	// Update is what a stream gives: final text to append, and the provisional rest.
	Update = engine.Update

	// ModelOptions: zero values are the defaults.
	ModelOptions = engine.ModelOptions
	// TranscribeOptions: zero values are the defaults.
	TranscribeOptions = engine.TranscribeOptions
	// StreamOptions: zero values are the defaults.
	StreamOptions = engine.StreamOptions

	// Stats of a model's last transcription or stream.
	Stats = engine.Stats
	// Device is one place a model can run (see ModelOptions.Device).
	Device = engine.Device
	// ModelInfo is a model that FindModel and DownloadModel know by name.
	ModelInfo = engine.ModelInfo
	// Error is a failure of the C library; errors.Is(err, ErrBusy) tests its status.
	Error = engine.Error
)

var (
	ErrInvalid     = engine.ErrInvalid
	ErrUnsupported = engine.ErrUnsupported
	ErrLoad        = engine.ErrLoad
	ErrBusy        = engine.ErrBusy
	ErrState       = engine.ErrState
	ErrNoMem       = engine.ErrNoMem
	ErrFailed      = engine.ErrFailed
	ErrIO          = engine.ErrIO
	ErrCancelled   = engine.ErrCancelled
	// ErrNotFound: FindModel's model is not downloaded.
	ErrNotFound = engine.ErrNotFound
	// ErrClosed: the Model or Stream was closed.
	ErrClosed = engine.ErrClosed
)

// LoadModel loads a model directory (Qwen3-ASR 0.6B/1.7B or Cohere Transcribe
// 2, safetensors or GGUF) or a .gguf file with its mmproj file beside it;
// FindModel and DownloadModel give a named model's. opts may be nil.
func LoadModel(path string, opts *ModelOptions) (*Model, error) { return engine.LoadModel(path, opts) }

// FindModel gives the path, for LoadModel, of a model named as for the CLI's -m
// ("qwen-0.6b", "cohere-nano", ...; "": the CLI's default model). ErrNotFound: it
// is not downloaded.
func FindModel(name string) (string, error) { return engine.FindModel(name) }

// DownloadModel is FindModel, but downloads the model first if it is missing
// (gigabytes, with curl, into the CLI's cache). It resumes a download that ctx or a
// failure ended. progress (may be nil) is called with the bytes so far and in all, a
// few times a second while it downloads.
func DownloadModel(ctx context.Context, name string, progress func(done, total int64)) (string, error) {
	return engine.DownloadModel(ctx, name, progress)
}

// Models lists the models known by name.
func Models() ([]ModelInfo, error) { return engine.Models() }

// ReadWAV reads a WAV file (integer or float PCM, any rate and channels) as
// 16 kHz mono samples.
func ReadWAV(path string) ([]float32, error) { return engine.ReadWAV(path) }

// DecodeWAV is ReadWAV for a file already in memory.
func DecodeWAV(data []byte) ([]float32, error) { return engine.DecodeWAV(data) }

// Devices lists the CPU and, in a GPU build, the GPUs.
func Devices() ([]Device, error) { return engine.Devices() }

// SetThreads sets the inference threads of the process; 0: one per performance core.
func SetThreads(n int) error { return engine.SetThreads(n) }

// SetLogLevel sets what the library reports: 0 errors only (default), 1 info, 2 debug; to
// stderr, or SetLogCallback's function.
func SetLogLevel(level int) { engine.SetLogLevel(level) }

// SetLogCallback gives the library's messages to fn, a line at a time, instead of writing
// them to stderr; nil: stderr again. For the whole process. Calls come from the library's
// threads too, never two at once; fn must not call this package, and the library waits for it.
func SetLogCallback(fn func(line string)) { engine.SetLogCallback(fn) }

// LanguageName: English name ("Chinese") of a language given by code or name, in any case; "" if it is none.
func LanguageName(language string) string { return engine.LanguageName(language) }

// LanguageCode: code ("zh") of a language given by code or name, in any case; "" if it is none.
func LanguageCode(language string) string { return engine.LanguageCode(language) }

// Version of the C library ("dev" for a source build).
func Version() string { return engine.Version() }
