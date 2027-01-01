"""QUICKASR_TEST_MODEL=<model dir> [QUICKASR_TEST_DEVICE=gpu] python test_quickasr.py
Without QUICKASR_TEST_MODEL only the model-free tests run. The package is the installed one,
else this checkout's, with QUICKASR_LIBRARY=<libquickasr>."""

import _thread
import concurrent.futures
import hashlib
import http.server
import os
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from array import array
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
if "QUICKASR_LIBRARY" in os.environ:
    os.environ["QUICKASR_LIBRARY"] = os.path.abspath(os.environ["QUICKASR_LIBRARY"])
    sys.path.insert(0, str(ROOT / "bindings" / "python"))

import quickasr  # noqa: E402
from quickasr import _lib  # noqa: E402

try:
    import numpy
except ImportError:
    numpy = None

MODEL = os.environ.get("QUICKASR_TEST_MODEL")
DEVICE = os.environ.get("QUICKASR_TEST_DEVICE")
JFK = ROOT / "samples" / "jfk.wav"
SAYS = "ask not what your country can do for you"


def int16(x):
    return array("h", (max(-32768, min(32767, int(v * 32768))) for v in x))


def later(seconds, f):
    t = threading.Timer(seconds, f)
    t.start()
    return t


class Library(unittest.TestCase):
    def test_basics(self):
        self.assertTrue(quickasr.version())
        self.assertEqual(quickasr.devices()[0].name, "cpu")
        x = quickasr.read_wav(JFK)
        self.assertGreater(len(x), 16000 * 10)
        self.assertEqual(quickasr.decode_wav(JFK.read_bytes()), x)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "语音.wav").write_bytes(JFK.read_bytes())
            self.assertEqual(quickasr.read_wav(Path(d) / "语音.wav"), x)
        with self.assertRaises(quickasr.Error) as e:
            quickasr.read_wav("no/such.wav")
        self.assertEqual(e.exception.code, "QUICKASR_ERR_IO")
        with self.assertRaises(quickasr.Error) as e:
            quickasr.Model("no/such/dir")
        self.assertEqual(e.exception.code, "QUICKASR_ERR_INVALID")

    def test_layouts(self):
        """The structs match quickasr.h: the C defaults come through field by field."""

        def fields(p):
            return [getattr(p, n) for n, _ in p._fields_[1:]]

        self.assertEqual(fields(_lib.params(_lib.StreamParams)), [None, None, 2.0, 32, 1, 0.5, 800, 3000, 1, 16000])
        t = fields(_lib.params(_lib.TranscribeParams))
        self.assertEqual(t[:-2] + t[-1:], [None, None, 0.0, 3.0, 0, 0, 16000])
        self.assertFalse(t[-2])
        self.assertEqual(fields(_lib.params(_lib.ModelParams)), [None, 8.0, None, 1])

    def test_samples(self):
        pcm = quickasr._pcm
        self.assertEqual(list(pcm(array("d", [0.5, -1]))[0]), [0.5, -1])
        self.assertEqual(pcm(b"\x01\x00\xff\xff")[1:], (2, True))
        self.assertEqual(pcm(b"")[1], 0)
        self.assertRaises(ValueError, pcm, b"123")
        self.assertRaises(TypeError, pcm, [0.5])
        self.assertRaises(TypeError, pcm, array("i", [1]))
        if numpy:
            self.assertEqual(list(pcm(numpy.array([[0.25], [0.5]], "f4"))[0]), [0.25, 0.5])
            self.assertEqual(list(pcm(numpy.arange(6, dtype="f4")[::2])[0]), [0, 2, 4])
            self.assertRaises(ValueError, pcm, numpy.zeros((4, 2), "f4"))
            self.assertRaises(TypeError, pcm, numpy.zeros(4, "i4"))
            self.assertEqual(numpy.asarray(quickasr.read_wav(JFK)).dtype, "float32")

    def test_log_callback(self):
        """In a process of its own: it is for the whole process, and stderr is looked at."""
        code = f"""if True:
            import sys
            sys.path[:0] = {sys.path!r}
            import quickasr
            def bad():
                try: quickasr.Model({str(ROOT / "samples")!r})
                except quickasr.Error as e: return str(e)
            lines = []
            quickasr.set_log_callback(lines.append)
            message = bad()
            n = len(lines)
            assert n > 0 and lines[-1] in message, (lines, message)
            for _ in range(50):
                quickasr.set_log_callback(lambda line: None)
                bad()
            quickasr.set_log_callback(None)
            bad()                               # n lines on stderr
            assert len(lines) == n
            print(n)
            quickasr.set_log_callback(lines.append)     # still set at the end
        """
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(r.stderr.splitlines()), int(r.stdout), r.stderr)

    def test_download(self):
        """Against a local server that sends part of a file and hangs, then whole ones."""
        started, slow = threading.Event(), True

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                start = int(self.headers.get("Range", "bytes=0-")[6:].split("-")[0])
                body = b"0123456789"[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Range", f"bytes {start}-9/10")
                self.end_headers()
                self.wfile.write(body[:4] if slow else body)
                self.wfile.flush()
                started.set()
                while slow:
                    time.sleep(0.01)

            def log_message(self, *a):
                pass

        # Not ThreadingHTTPServer: it looks up the host's name, which can take half a minute
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory(prefix="测试-") as cache, mock.patch.dict(
            os.environ, QUICKASR_CACHE=cache, HF_ENDPOINT=f"http://127.0.0.1:{server.server_address[1]}",
            QUICKASR_TEST_FILE="10:" + hashlib.sha256(b"0123456789").hexdigest(),
        ):
            self.assertEqual(quickasr.find_model(str(ROOT)), str(ROOT))
            with self.assertRaises(quickasr.Error) as e:
                quickasr.find_model("no-such-model")
            self.assertEqual(e.exception.code, "QUICKASR_ERR_INVALID")
            self.assertRaises(quickasr.NotFoundError, quickasr.find_model, "qwen-0.6b")
            token = quickasr.CancelToken()
            threading.Thread(target=lambda: (started.wait(), token.cancel())).start()
            with self.assertRaises(quickasr.CancelledError):
                quickasr.download_model("qwen-0.6b", cancel=token)
            slow = False
            self.assertFalse(any(m.downloaded for m in quickasr.models()))
            with self.assertRaises(ZeroDivisionError):
                quickasr.download_model("qwen-0.6b", progress=lambda done, total: 1 / 0)
            seen = []
            path = quickasr.download_model("qwen-0.6b", progress=lambda *a: seen.append(a))
            info = next(m for m in quickasr.models() if "qwen-0.6b" in m.aliases)
            self.assertEqual((info.name, info.path, info.downloaded), ("qwen3-asr-0.6b", path, True))
            self.assertEqual(sum(m.default for m in quickasr.models()), 1)
            self.assertEqual(seen[-1], (info.bytes, info.bytes))
            self.assertEqual(quickasr.find_model("qwen-0.6b"), path)
            files = list(Path(path).iterdir())
            self.assertGreater(len(files), 1)
            for f in files:
                self.assertEqual(f.read_bytes(), b"0123456789", f.name)


@unittest.skipUnless(MODEL, "QUICKASR_TEST_MODEL is not set")
class WithModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = quickasr.Model(MODEL, device=DEVICE)
        cls.audio = quickasr.read_wav(JFK)
        cls.long = cls.audio * 12

    @classmethod
    def tearDownClass(cls):
        cls.model.close()

    def test_info(self):
        self.assertRegex(self.model.name, "qwen|cohere")
        self.assertIn("en", self.model.languages)
        self.assertTrue(all(quickasr.language_name(l) for l in self.model.languages), self.model.languages)
        self.assertEqual(quickasr.language_name("en"), "English")
        self.assertEqual(quickasr.language_code(" english "), "en")
        self.assertIsNone(quickasr.language_code("xx"))

    def test_transcribe(self):
        m = self.model
        text = m.transcribe(self.audio)
        self.assertIn(SAYS, text.lower())
        self.assertGreater(m.stats().audio, 10)
        self.assertEqual(m.transcribe(JFK), text)
        self.assertEqual(m.transcribe(str(JFK)), text)
        self.assertEqual(m.transcribe(JFK.read_bytes()), text)
        self.assertIn(SAYS, m.transcribe(int16(self.audio)).lower())
        if numpy:
            self.assertEqual(m.transcribe(numpy.asarray(self.audio)), text)
        self.assertTrue(m.transcribe(self.audio, segment=5))
        self.assertEqual(m.transcribe(array("f")), "")
        for options, code in ({"language": "Klingon"}, "UNSUPPORTED"), ({"segment": -1}, "INVALID"):
            with self.assertRaises(quickasr.Error) as e:
                m.transcribe(self.audio, **options)
            self.assertEqual(e.exception.code, "QUICKASR_ERR_" + code)

    def test_stream(self):
        x = self.audio
        for audio in x, int16(x), int16(x).tobytes():
            step = 1600 * (2 if isinstance(audio, bytes) else 1)
            with self.model.stream(max_new_tokens=32) as s:

                def feed():
                    for i in range(0, len(audio), step):
                        s.push(audio[i : i + step])
                    s.finish()

                t = threading.Thread(target=feed)
                t.start()
                commits, last = "", None
                for u in s:
                    commits += u.commit
                    last = u.tail
                t.join()
                self.assertIn(SAYS, s.text.lower())
                self.assertEqual((commits.strip(), last), (s.text, ""))
                self.assertIsNone(s.next())

    def test_sample_rate(self):
        x = array("f", (v for v in self.audio for _ in range(3)))
        self.assertIn(SAYS, self.model.transcribe(x, sample_rate=48000).lower())
        self.assertAlmostEqual(self.model.stats().audio, len(self.audio) / 16000, 2)
        self.assertIn(SAYS, self.model.transcribe(int16(x), sample_rate=48000).lower())
        self.assertIn(SAYS, self.model.transcribe(JFK, sample_rate=48000).lower())
        with self.model.stream(sample_rate=48000) as s:
            for i in range(0, len(x), 4801):
                s.push(int16(x[i : i + 4801]))
            s.finish()
            for _ in s:
                pass
            self.assertIn(SAYS, s.text.lower())
        self.assertRaises(quickasr.Error, self.model.transcribe, x, sample_rate=100)
        self.assertRaises(quickasr.Error, self.model.stream, sample_rate=100)

    def test_stream_states(self):
        with self.model.stream() as s:
            t0 = time.monotonic()
            self.assertRaises(TimeoutError, s.next, 0.05)
            self.assertRaises(TimeoutError, s.next, 0)
            self.assertLess(time.monotonic() - t0, 1)
            self.assertRaises(quickasr.BusyError, self.model.transcribe, self.audio)
            self.assertRaises(quickasr.BusyError, self.model.stream)
            s.push(self.audio)
            self.assertIsNotNone(s.next())
            s.cancel()
            self.assertEqual(list(s), [])
            self.assertIsNone(s.text)
            with self.assertRaises(quickasr.Error) as e:
                s.push(self.audio)
            self.assertEqual(e.exception.code, "QUICKASR_ERR_STATE")
        self.assertRaisesRegex(quickasr.Error, "closed", s.push, self.audio)
        # Closed while another thread waits in next()
        s = self.model.stream()
        later(0.3, s.close)
        self.assertIsNone(s.next())
        # Dropped without close(): the process is free again
        s = self.model.stream()
        del s
        self.model.stream().close()

    def test_max_concurrent(self):
        with self.assertRaises(quickasr.Error) as e:
            quickasr.Model(MODEL, device=DEVICE, max_concurrent=0)
        self.assertEqual(e.exception.code, "QUICKASR_ERR_INVALID")
        with quickasr.Model(MODEL, device=DEVICE, max_concurrent=3) as m, concurrent.futures.ThreadPoolExecutor(3) as pool:
            want = m.transcribe(self.audio)
            self.assertEqual(list(pool.map(m.transcribe, [self.audio] * 3)), [want] * 3)
            with m.stream() as a, m.stream() as b:
                text = pool.submit(m.transcribe, self.audio)
                for s in (a, b):
                    s.push(self.audio)
                    s.finish()
                for s in (a, b):
                    for _ in s:
                        pass
                    self.assertIn(SAYS, s.text.lower())
                self.assertEqual(text.result(), want)
            streams = [m.stream() for _ in range(3)]
            self.assertRaises(quickasr.BusyError, m.stream)
            for s in streams:
                s.close()

    def test_cancel(self):
        m = self.model
        for i in range(20):  # at any moment around the start
            token = quickasr.CancelToken()
            t = later(i % 8 * 2e-4, token.cancel)
            with self.assertRaises(quickasr.CancelledError):
                m.transcribe(self.long, cancel=token)
            t.join()
        later(0.3, m.cancel)
        self.assertRaises(quickasr.CancelledError, m.transcribe, self.long)
        # Off the main thread
        errors = []

        def work():
            try:
                m.transcribe(self.long, cancel=token)
            except quickasr.CancelledError as e:
                errors.append(e)

        token = quickasr.CancelToken()
        t = threading.Thread(target=work)
        t.start()
        time.sleep(0.2)
        token.cancel()
        t.join()
        self.assertEqual(len(errors), 1)
        self.assertTrue(m.transcribe(self.audio[:32000]))

    def test_ctrl_c(self):
        # Ignored in a background job of a shell
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        t0 = time.monotonic()
        later(0.3, _thread.interrupt_main)
        self.assertRaises(KeyboardInterrupt, self.model.transcribe, self.long)
        with self.model.stream() as s:
            later(0.3, _thread.interrupt_main)
            self.assertRaises(KeyboardInterrupt, s.next)
        self.assertLess(time.monotonic() - t0, 5)
        self.assertTrue(self.model.transcribe(self.audio[:32000]))

    def test_close(self):
        m = quickasr.Model(MODEL)
        s = m.stream()
        s.push(self.audio)
        s.next()
        m.close()
        self.assertEqual(list(s), [])
        s.close()
        self.assertRaisesRegex(quickasr.Error, "closed", m.transcribe, self.audio)
        for delay in 0, 0.001, 0.2:  # under a transcription
            with quickasr.Model(MODEL) as m:
                t = later(delay, m.close)
                self.assertRaises(quickasr.Error, m.transcribe, self.long)
                t.join()

    def test_exit(self):
        """A process that ends with a model loaded and a stream decoding exits normally."""
        code = f"""if True:
            import sys, quickasr
            m = quickasr.Model({MODEL!r}, device={DEVICE!r})
            s = m.stream()
            s.push(quickasr.read_wav({str(JFK)!r}) * 4)
            s.next()
            sys.exit(7)"""
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        r = subprocess.run([sys.executable, "-c", code], env=env, stderr=subprocess.PIPE, timeout=60)
        self.assertEqual(r.returncode, 7, r.stderr)


if __name__ == "__main__":
    unittest.main()
