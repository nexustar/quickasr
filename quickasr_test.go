package quickasr

// QUICKASR_TEST_MODEL=<model dir> [QUICKASR_TEST_DEVICE=gpu] go test
// Without QUICKASR_TEST_MODEL only the model-free tests run.

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const jfk = "samples/jfk.wav"

var jfkText = regexp.MustCompile(`(?i)ask not what your country can do for you`)

func TestLibrary(t *testing.T) {
	if Version() == "" {
		t.Error("no version")
	}
	devs, err := Devices()
	if err != nil || len(devs) == 0 || devs[0].Name != "cpu" {
		t.Errorf("Devices: %v %v", devs, err)
	}
	x, err := ReadWAV(jfk)
	if err != nil || len(x) < 16000*10 {
		t.Fatalf("ReadWAV: %d samples, %v", len(x), err)
	}
	data, _ := os.ReadFile(jfk)
	if y, err := DecodeWAV(data); err != nil || len(y) != len(x) {
		t.Errorf("DecodeWAV: %d samples, %v", len(y), err)
	}
	copied := filepath.Join(t.TempDir(), "语音.wav")
	if err := os.WriteFile(copied, data, 0o600); err != nil {
		t.Fatal(err)
	}
	if y, err := ReadWAV(copied); err != nil || len(y) != len(x) {
		t.Errorf("ReadWAV of a non-ASCII path: %d samples, %v", len(y), err)
	}
	if _, err := ReadWAV("no/such.wav"); !errors.Is(err, ErrIO) {
		t.Errorf("ReadWAV of a missing file: %v", err)
	}
	if _, err := LoadModel("no/such/dir", nil); !errors.Is(err, ErrInvalid) {
		t.Errorf("LoadModel of a missing dir: %v", err)
	}
	t.Setenv("QUICKASR_CACHE", t.TempDir())
	if p, err := FindModel("samples"); err != nil || p != "samples" {
		t.Errorf("FindModel of a directory: %q %v", p, err)
	}
	if _, err := FindModel("no-such-model"); !errors.Is(err, ErrInvalid) {
		t.Errorf("FindModel of an unknown name: %v", err)
	}
	if _, err := FindModel("qwen-0.6b"); !errors.Is(err, ErrNotFound) {
		t.Errorf("FindModel of a model not downloaded: %v", err)
	}
}

func TestLogCallback(t *testing.T) {
	var lines []string
	SetLogCallback(func(line string) { lines = append(lines, line) })
	defer SetLogCallback(nil)
	_, err := LoadModel("samples", nil)
	if err == nil || len(lines) == 0 || !strings.Contains(err.Error(), lines[len(lines)-1]) {
		t.Fatalf("LoadModel: %v, lines %q", err, lines)
	}
	n, other := len(lines), 0
	SetLogCallback(func(string) { other++ })
	LoadModel("samples", nil)
	SetLogCallback(nil)
	LoadModel("samples", nil) // on stderr
	if len(lines) != n || other != n {
		t.Errorf("%d lines, then %d to the first callback and %d to the second", n, len(lines)-n, other)
	}
}

// Against a local server that sends half a file, then hangs: ctx stops it; then whole files.
func TestDownload(t *testing.T) {
	var slow atomic.Bool
	slow.Store(true)
	started := make(chan struct{}, 16)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !slow.Load() {
			http.ServeContent(w, r, "", time.Time{}, strings.NewReader("0123456789"))
			return
		}
		w.Header().Set("Content-Length", "10")
		w.Write([]byte("0123"))
		w.(http.Flusher).Flush()
		started <- struct{}{}
		<-r.Context().Done()
	}))
	defer srv.Close()
	t.Setenv("QUICKASR_CACHE", filepath.Join(t.TempDir(), "测试"))
	t.Setenv("HF_ENDPOINT", srv.URL)
	// The size and SHA-256 of what the server sends for every file
	t.Setenv("QUICKASR_TEST_FILE", "10:84d89877f0d4041efb6bf91a16f0248f2fd573e6af05c19f96bedb9f882f7882")
	ctx, cancel := context.WithCancel(context.Background())
	go func() { <-started; cancel() }()
	if _, err := DownloadModel(ctx, "qwen-0.6b", nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled download: %v", err)
	}
	slow.Store(false)
	var seen [][2]int64
	dir, err := DownloadModel(context.Background(), "qwen-0.6b", func(done, total int64) { seen = append(seen, [2]int64{done, total}) })
	if err != nil {
		t.Fatal(err)
	}
	if p, err := FindModel("qwen-0.6b"); err != nil || p != dir {
		t.Errorf("FindModel after the download: %q %v, want %q", p, err, dir)
	}
	models, err := Models()
	if err != nil || len(models) == 0 {
		t.Fatal(models, err)
	}
	for _, m := range models {
		if is := m.Name == "qwen3-asr-0.6b"; m.Downloaded != is || (m.Path == dir) != is || m.Bytes < 1e8 {
			t.Errorf("Models: %+v", m)
		} else if is && (len(seen) == 0 || seen[len(seen)-1] != [2]int64{m.Bytes, m.Bytes}) {
			t.Errorf("progress: %v", seen)
		}
	}
	files, _ := os.ReadDir(dir)
	for _, f := range files {
		if b, _ := os.ReadFile(filepath.Join(dir, f.Name())); string(b) != "0123456789" {
			t.Errorf("%s: %q", f.Name(), b)
		}
	}
	if len(files) < 2 {
		t.Errorf("files: %v", files)
	}
}

func loadTestModel(t *testing.T) (*Model, []float32) {
	dir := os.Getenv("QUICKASR_TEST_MODEL")
	if dir == "" {
		t.Skip("QUICKASR_TEST_MODEL is not set")
	}
	m, err := LoadModel(dir, &ModelOptions{Device: os.Getenv("QUICKASR_TEST_DEVICE")})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Close)
	x, err := ReadWAV(jfk)
	if err != nil {
		t.Fatal(err)
	}
	return m, x
}

func int16s(x []float32) []int16 {
	v := make([]int16, len(x))
	for i, a := range x {
		v[i] = int16(max(-32768, min(32767, a*32768)))
	}
	return v
}

// stream feeds x in 100 ms pieces, then collects every update.
func stream(t *testing.T, m *Model, x []float32, asInt16 bool, rate int) (commits, tail, text string) {
	s, err := m.StartStream(&StreamOptions{MaxNewTokens: 32, SampleRate: rate}) // the rest default
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for i := 0; i < len(x); i += 1600 {
		f := x[i:min(i+1600, len(x))]
		if asInt16 {
			err = s.PushInt16(int16s(f))
		} else {
			err = s.Push(f)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	s.Finish()
	for u, err := range s.Updates(context.Background()) {
		if err != nil {
			t.Fatal(err)
		}
		commits += u.Commit
		tail = u.Tail
	}
	return commits, tail, s.Text()
}

func TestModel(t *testing.T) {
	m, x := loadTestModel(t)
	ctx := context.Background()

	if !strings.Contains(m.Name(), "qwen") && !strings.Contains(m.Name(), "cohere") {
		t.Errorf("Name: %q", m.Name())
	}
	text, err := m.Transcribe(ctx, x, nil)
	if err != nil || !jfkText.MatchString(text) {
		t.Fatalf("Transcribe: %q %v", text, err)
	}
	if wav, err := m.TranscribeWAV(ctx, jfk, &TranscribeOptions{SampleRate: 48000}); err != nil || wav != text {
		t.Errorf("TranscribeWAV: %q %v, want %q", wav, err, text)
	}
	if _, err := m.TranscribeWAV(ctx, "no/such.wav", nil); !errors.Is(err, ErrIO) {
		t.Errorf("TranscribeWAV of a missing file: %v", err)
	}
	if text, err := m.TranscribeInt16(ctx, int16s(x), nil); err != nil || !jfkText.MatchString(text) {
		t.Errorf("TranscribeInt16: %q %v", text, err)
	}
	if text, err := m.TranscribeInt16(ctx, nil, nil); err != nil || text != "" {
		t.Errorf("TranscribeInt16 of nothing: %q %v", text, err)
	}
	if st := m.Stats(); st.Audio < 10*time.Second || st.TextTokens == 0 {
		t.Errorf("Stats: %+v", st)
	}
	if _, err := m.Transcribe(ctx, x, &TranscribeOptions{Language: "Klingon"}); !errors.Is(err, ErrUnsupported) {
		t.Errorf("unknown language: %v", err)
	}
	if text, err := m.Transcribe(ctx, x, &TranscribeOptions{Segment: 5 * time.Second}); err != nil || text == "" {
		t.Errorf("Transcribe in segments: %q %v", text, err)
	}
	if l := m.Languages(); !slices.Contains(l, "en") || LanguageName(l[len(l)-1]) == "" ||
		LanguageName("en") != "English" || LanguageCode(" english ") != "en" || LanguageCode("xx") != "" {
		t.Errorf("Languages: %q", l)
	}

	for _, asInt16 := range []bool{false, true} {
		commits, tail, stext := stream(t, m, x, asInt16, 0)
		if !jfkText.MatchString(stext) || strings.TrimSpace(commits) != stext || tail != "" {
			t.Errorf("stream (int16 %v): commits %q, tail %q, text %q", asInt16, commits, tail, stext)
		}
	}
}

func TestSampleRate(t *testing.T) {
	m, x := loadTestModel(t)
	x3 := make([]float32, 3*len(x))
	for i := range x3 {
		x3[i] = x[i/3]
	}
	ctx := context.Background()
	text, err := m.Transcribe(ctx, x3, &TranscribeOptions{SampleRate: 48000})
	if err != nil || !jfkText.MatchString(text) {
		t.Errorf("Transcribe at 48 kHz: %q %v", text, err)
	}
	if _, _, text := stream(t, m, x3, true, 48000); !jfkText.MatchString(text) {
		t.Errorf("stream at 48 kHz: %q", text)
	}
	if _, err := m.Transcribe(ctx, x, &TranscribeOptions{SampleRate: 100}); !errors.Is(err, ErrInvalid) {
		t.Errorf("SampleRate 100: %v", err)
	}
}

func TestMaxConcurrent(t *testing.T) {
	one, x := loadTestModel(t)
	ctx := context.Background()
	want, err := one.Transcribe(ctx, x, nil)
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadModel(os.Getenv("QUICKASR_TEST_MODEL"), &ModelOptions{Device: one.Device(), MaxConcurrent: 3})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	s, err := m.StartStream(nil)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if text, err := m.Transcribe(ctx, x, nil); err != nil || text != want {
				t.Errorf("beside others: %q, %v; alone: %q", text, err, want)
			}
		}()
	}
	s.Push(x)
	s.Finish()
	for _, err := range s.Updates(ctx) {
		if err != nil {
			t.Error(err)
		}
	}
	wg.Wait()
	s.Close()
	for i := 0; i < 3; i++ {
		s, err := m.StartStream(nil)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
	}
	if _, err := m.StartStream(nil); !errors.Is(err, ErrBusy) {
		t.Errorf("a fourth stream: %v", err)
	}
}

func TestBusyAndCancel(t *testing.T) {
	m, x := loadTestModel(t)
	ctx := context.Background()

	s, err := m.StartStream(nil)
	if err != nil {
		t.Fatal(err)
	}
	short, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
	t0 := time.Now()
	if _, err := s.Next(short); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Next with no audio: %v", err)
	}
	if d := time.Since(t0); d > time.Second {
		t.Errorf("Next with a 50 ms deadline took %v", d)
	}
	cancel()
	if _, err := m.Transcribe(ctx, x, nil); !errors.Is(err, ErrBusy) {
		t.Errorf("Transcribe while streaming: %v", err)
	}
	s.Push(x)
	if _, err := s.Next(ctx); err != nil {
		t.Fatal(err)
	}
	s.Cancel()
	for {
		if _, err := s.Next(ctx); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
	}
	if err := s.Push(x); !errors.Is(err, ErrState) || errors.Is(err, ErrClosed) {
		t.Errorf("Push after Cancel: %v", err)
	}
	s.Close()
	if err := s.Push(x); !errors.Is(err, ErrClosed) {
		t.Errorf("Push after Close: %v", err)
	}

	long := make([]float32, 0, len(x)*12)
	for i := 0; i < 12; i++ {
		long = append(long, x...)
	}
	cctx, stop := context.WithCancel(ctx)
	time.AfterFunc(300*time.Millisecond, stop)
	t0 = time.Now()
	if _, err := m.Transcribe(cctx, long, nil); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled Transcribe: %v", err)
	}
	if d := time.Since(t0); d > 3*time.Second {
		t.Errorf("cancel took %v", d)
	}
	if _, err := m.Transcribe(cctx, long, nil); !errors.Is(err, context.Canceled) {
		t.Errorf("Transcribe with an ended context: %v", err)
	}
	time.AfterFunc(300*time.Millisecond, m.Cancel)
	if _, err := m.Transcribe(ctx, long, nil); !errors.Is(err, ErrCancelled) {
		t.Errorf("Transcribe stopped by Cancel: %v", err)
	}

	// Cancelled at any moment around its start (Cancel: once it is called), it always ends early
	for i := range 40 {
		cctx, stop := context.WithCancel(ctx)
		d := time.Duration(i%8) * 200 * time.Microsecond
		want := error(context.Canceled)
		if i%2 == 0 {
			go func() { time.Sleep(d); stop() }()
		} else {
			want = ErrCancelled
			go func() { time.Sleep(d + 30*time.Millisecond); m.Cancel() }()
		}
		if _, err := m.Transcribe(cctx, long, nil); !errors.Is(err, want) {
			t.Errorf("cancel after %v: %v, want %v", d, err, want)
		}
		stop()
	}

	// Closing the model under a running stream
	s2, err := m.StartStream(nil)
	if err != nil {
		t.Fatal(err)
	}
	s2.Push(x)
	m.Close()
	for {
		if _, err := s2.Next(ctx); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
	}
	s2.Close()
	if _, err := m.Transcribe(ctx, x, nil); !errors.Is(err, ErrClosed) {
		t.Errorf("Transcribe after Close: %v", err)
	}
}
