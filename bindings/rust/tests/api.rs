// QUICKASR_TEST_MODEL=<model dir> [QUICKASR_TEST_DEVICE=gpu] cargo test
// Without QUICKASR_TEST_MODEL only the model-free tests run.

use quickasr::{CancelToken, DownloadOptions, Model, ModelOptions, Next, Status, Stream, StreamOptions, TranscribeOptions};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn jfk() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("samples/jfk.wav")
}

fn says_jfk(s: &str) -> bool {
    s.to_lowercase().contains("ask not what your country can do for you")
}

#[test]
fn library() {
    if option_env!("QUICKASR_DIR").is_none() {
        assert_eq!(quickasr::version(), env!("CARGO_PKG_VERSION"));
    }
    let devices = quickasr::devices().unwrap();
    assert_eq!((devices[0].name.as_str(), devices[0].kind.as_str()), ("cpu", "cpu"));
    let x = quickasr::read_wav(jfk()).unwrap();
    assert!(x.len() > 16000 * 10);
    let y = quickasr::decode_wav(&std::fs::read(jfk()).unwrap()).unwrap();
    assert_eq!(x.len(), y.len());
    let copy = std::env::temp_dir().join(format!("语音-{}.wav", std::process::id()));
    std::fs::copy(jfk(), &copy).unwrap();
    assert_eq!(quickasr::read_wav(&copy).unwrap().len(), x.len());
    std::fs::remove_file(&copy).unwrap();
    let err = quickasr::read_wav("no/such.wav").unwrap_err();
    assert_eq!((err.status, err.code()), (Status::Io, "QUICKASR_ERR_IO"));
    assert_eq!(Model::load("no/such/dir", &ModelOptions::default()).err().unwrap().status, Status::Invalid);
}

// Other tests may log meanwhile: look only for the lines of this one's failures.
#[test]
fn log_callback() {
    use std::sync::{Arc, Mutex};
    let bad = || quickasr::read_wav("no/such/log.wav").unwrap_err();
    let mine = |lines: &Mutex<Vec<String>>| lines.lock().unwrap().iter().filter(|l| l.contains("no/such/log.wav")).count();
    let collect = || {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let to = lines.clone();
        quickasr::set_log_callback(Some(Box::new(move |l| to.lock().unwrap().push(l.to_string()))));
        lines
    };
    let first = collect();
    let err = bad();
    let n = mine(&first);
    assert!(n > 0 && first.lock().unwrap().iter().any(|l| err.message.contains(l.as_str())), "{err}: {first:?}");
    let second = collect();
    assert_eq!(Arc::strong_count(&first), 1); // the closure is dropped
    bad();
    quickasr::set_log_callback(None);
    assert_eq!(Arc::strong_count(&second), 1);
    bad(); // on stderr
    assert_eq!((mine(&first), mine(&second)), (n, n));
}

// The only test that touches the environment, and no other reads it.
#[test]
fn find_and_download() {
    let cache = std::env::temp_dir().join(format!("quickasr-测试-{}", std::process::id()));
    std::env::set_var("QUICKASR_CACHE", &cache);
    std::env::set_var("HF_ENDPOINT", "http://127.0.0.1:1"); // refuses
    assert_eq!(quickasr::find_model("samples").unwrap(), PathBuf::from("samples"));
    assert_eq!(quickasr::find_model("no-such-model").unwrap_err().status, Status::Invalid);
    assert_eq!(quickasr::find_model("qwen-0.6b").unwrap_err().status, Status::NotFound);
    // curl waits between its retries: cancel meanwhile
    let token = CancelToken::new();
    let t = std::thread::spawn({
        let token = token.clone();
        move || {
            let mut seen = Vec::new();
            let progress = Some(Box::new(|done: u64, total: u64| seen.push((done, total))) as Box<dyn FnMut(u64, u64)>);
            let r = quickasr::download_model("qwen-0.6b", DownloadOptions { cancel: Some(token), progress });
            (r, seen)
        }
    });
    std::thread::sleep(Duration::from_millis(300));
    token.cancel();
    let (r, seen) = t.join().unwrap();
    let err = r.unwrap_err();
    let models = quickasr::models().unwrap();
    let info = models.iter().find(|m| m.aliases.contains(&"qwen-0.6b".to_string())).unwrap();
    assert!(!info.downloaded && info.path.starts_with(&cache), "{info:?}");
    assert_eq!(models.iter().filter(|m| m.is_default).count(), 1);
    assert_eq!(seen, [(0, info.bytes)]);
    assert!(matches!(err.status, Status::Cancelled | Status::Io), "{err}");
    assert_eq!(quickasr::download_model("qwen-0.6b", DownloadOptions { cancel: Some(token), progress: None }).unwrap_err().status, Status::Cancelled);
    std::fs::remove_dir_all(&cache).unwrap();
}

// The structs match quickasr.h: the C defaults come through field by field.
#[test]
fn option_layouts() {
    let s = StreamOptions::default();
    assert_eq!((s.chunk, s.max_new_tokens, s.skip_silence, s.speech_gate), (Duration::from_secs(2), 32, true, Some(0.5)));
    assert_eq!((s.idle_flush, s.pause_reset, s.past_text), (Some(Duration::from_millis(800)), Some(Duration::from_millis(3000)), true));
    let t = TranscribeOptions::default();
    assert_eq!((t.segment, t.search, t.past_text, t.skip_silence), (None, Duration::from_secs(3), false, false));
    assert_eq!((s.sample_rate, t.sample_rate), (16000, 16000));
    assert_eq!(ModelOptions::default().enc_window, Duration::from_secs(8));
}

fn model() -> Option<(Model, Vec<f32>)> {
    let dir = std::env::var("QUICKASR_TEST_MODEL").ok()?;
    let opts = ModelOptions { device: std::env::var("QUICKASR_TEST_DEVICE").ok(), ..Default::default() };
    let model = Model::load(dir, &opts).unwrap();
    if (cfg!(feature = "gpu") || option_env!("QUICKASR_DIR").is_some()) && opts.device.as_deref() == Some("gpu") {
        assert_eq!(model.device(), "gpu"); // did not fall back to the CPU
    }
    Some((model, quickasr::read_wav(jfk()).unwrap()))
}

// One test with a model: it runs one call at a time.
#[test]
fn with_model() {
    let Some((m, x)) = model() else {
        eprintln!("QUICKASR_TEST_MODEL is not set: skipped");
        return;
    };
    assert!(m.name().contains("qwen") || m.name().contains("cohere"));

    // offline
    let text = m.transcribe(&x, &TranscribeOptions::default()).unwrap();
    assert!(says_jfk(&text), "{text}");
    assert!(m.stats().audio > Duration::from_secs(10));
    let other_rate = TranscribeOptions { sample_rate: 48000, ..Default::default() }; // the file has its own
    assert_eq!(m.transcribe_wav(jfk(), &other_rate).unwrap(), text);
    let pcm: Vec<i16> = x.iter().map(|a| (a * 32768.0).clamp(-32768.0, 32767.0) as i16).collect();
    let text = m.transcribe_i16(&pcm, &TranscribeOptions::default()).unwrap();
    assert!(says_jfk(&text), "{text}");
    assert_eq!(m.transcribe_i16(&[], &TranscribeOptions::default()).unwrap(), "");
    let bad = TranscribeOptions { language: Some("Klingon".into()), ..Default::default() };
    assert_eq!(m.transcribe(&x, &bad).unwrap_err().status, Status::Unsupported);
    let segments = TranscribeOptions { segment: Some(Duration::from_secs(5)), ..Default::default() };
    assert!(!m.transcribe(&x, &segments).unwrap().is_empty());
    let x3: Vec<f32> = x.iter().flat_map(|&v| [v; 3]).collect();
    let text = m.transcribe(&x3, &TranscribeOptions { sample_rate: 48000, ..Default::default() }).unwrap();
    assert!(says_jfk(&text), "{text}");
    let s = m.stream(&StreamOptions { sample_rate: 48000, ..Default::default() }).unwrap();
    for f in x3.chunks(4801) {
        s.push(f).unwrap();
    }
    s.finish().unwrap();
    assert!(s.updates().all(|u| u.is_ok()) && says_jfk(&s.text().unwrap()), "{:?}", s.text());
    drop(s);
    let bad = TranscribeOptions { sample_rate: 100, ..Default::default() };
    assert_eq!(m.transcribe(&x, &bad).unwrap_err().status, Status::Invalid);
    let languages = m.languages();
    assert!(languages.iter().any(|l| l == "en"), "{:?}", languages);
    assert!(languages.iter().all(|l| quickasr::language_name(l).is_some()), "{:?}", languages);
    assert_eq!(quickasr::language_name("en").as_deref(), Some("English"));
    assert_eq!(quickasr::language_code(" english ").as_deref(), Some("en"));
    assert_eq!(quickasr::language_code("xx"), None);

    // stream, pushed from another thread while this one reads
    let s = m.stream(&StreamOptions::default()).unwrap();
    let mut commits = String::new();
    let mut tail = String::new();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for f in x.chunks(1600) {
                let v: Vec<i16> = f.iter().map(|a| (a * 32768.0).clamp(-32768.0, 32767.0) as i16).collect();
                s.push_i16(&v).unwrap();
            }
            s.finish().unwrap();
        });
        for u in s.updates() {
            let u = u.unwrap();
            commits.push_str(&u.commit);
            tail = u.tail;
        }
    });
    let stext = s.text().unwrap();
    assert!(says_jfk(&stext), "{stext}");
    assert_eq!(commits.trim(), stext);
    assert_eq!(tail, "");

    // timeout, Busy, cancel
    drop(s);
    let s = m.stream(&StreamOptions::default()).unwrap();
    assert_eq!(s.next_timeout(Duration::from_millis(50)).unwrap(), Next::Timeout);
    assert_eq!(m.transcribe(&x, &TranscribeOptions::default()).unwrap_err().status, Status::Busy);
    s.push(&x).unwrap();
    assert!(s.next().unwrap().is_some());
    s.cancel().unwrap();
    while s.next().unwrap().is_some() {}
    assert_eq!(s.text(), None);
    assert_eq!(s.push(&x).unwrap_err().status, Status::State);
    drop(s);

    // several at once, on a model loaded for it
    let options = ModelOptions { max_concurrent: 3, device: Some(m.device()), ..Default::default() };
    let three = Model::load(std::env::var("QUICKASR_TEST_MODEL").unwrap(), &options).unwrap();
    let want = m.transcribe(&x, &TranscribeOptions::default()).unwrap();
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| assert_eq!(three.transcribe(&x, &TranscribeOptions::default()).unwrap(), want));
        }
    });
    let streams: Vec<_> = (0..3).map(|_| three.stream(&StreamOptions::default()).unwrap()).collect();
    assert!(three.stream(&StreamOptions::default()).err().unwrap().status == Status::Busy);
    drop(streams);
    drop(three);

    // cancel a transcription from another thread
    let long: Vec<f32> = x.iter().copied().cycle().take(x.len() * 12).collect();
    let t0 = Instant::now();
    let err = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(300));
            m.cancel();
        });
        m.transcribe(&long, &TranscribeOptions::default()).unwrap_err()
    });
    assert_eq!(err.status, Status::Cancelled);
    assert!(t0.elapsed() < Duration::from_secs(4));

    // By token: at any moment around the start
    for i in 0..20 {
        let options = TranscribeOptions { cancel: Some(CancelToken::new()), ..Default::default() };
        let token = options.cancel.clone().unwrap();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_micros(200 * (i % 8)));
            token.cancel();
        });
        assert_eq!(m.transcribe(&long, &options).unwrap_err().status, Status::Cancelled);
        t.join().unwrap();
    }

    // One token for several calls; Model::cancel leaves it alone, and later calls run
    let options = TranscribeOptions { cancel: Some(CancelToken::new()), ..Default::default() };
    for i in 0..10 {
        let t = std::thread::spawn({
            let m = m.clone();
            move || {
                std::thread::sleep(Duration::from_micros(30_000 + 200 * i));
                m.cancel();
            }
        });
        assert_eq!(m.transcribe(&long, &options).unwrap_err().status, Status::Cancelled);
        t.join().unwrap();
    }
    assert!(!options.cancel.as_ref().unwrap().is_cancelled());
    assert!(!m.transcribe(&x[..32000], &options).unwrap().is_empty());

    // A struct may hold both, and the stream outlives the model's other handles
    struct Session {
        model: Option<Model>,
        stream: Stream,
    }
    let mut session = Session { stream: m.stream(&StreamOptions::default()).unwrap(), model: Some(m) };
    session.model = None;
    session.stream.push(&x).unwrap();
    session.stream.finish().unwrap();
    assert!(session.stream.updates().all(|u| u.is_ok()));
    assert!(session.model.is_none() && says_jfk(&session.stream.text().unwrap()));
}
