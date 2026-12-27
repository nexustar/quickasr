'use strict';

// binaryPath(): the prebuilt quickasr binary for this machine, for the
// launcher and programs that run it themselves. Model and Stream: the
// library itself, in-process, through the Node-API addon (quickasr.node,
// next to the binary in the platform package).

const { execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');

// Below the build baseline the binary dies with SIGILL, so check first
// (arm64: LSE atomics as a proxy for ARMv8.2)
const REQUIRED = {
  'linux-x64': { field: 'flags', features: ['avx2', 'fma', 'f16c', 'bmi2'], level: 'x86-64-v3' },
  'linux-arm64': { field: 'Features', features: ['atomics'], level: 'ARMv8.2' },
};

function platformKey() {
  const key = `${process.platform}-${process.arch}`;
  // x64 Node under Rosetta: use the native arm64 binary
  if (key === 'darwin-x64') {
    try {
      const out = execFileSync('/usr/sbin/sysctl', ['-in', 'sysctl.proc_translated'], { encoding: 'utf8' });
      if (out.trim() === '1') return 'darwin-arm64';
    } catch (e) {}
  }
  return key;
}

function unsupported(code, message) {
  const err = new Error(message);
  err.code = code;
  return err;
}

// The binary comes in the @quickasr/<key> package npm installs for this
// platform (an optional dependency); in a repository checkout, from
// bindings/node/platforms/<key>.
function binaryIn(key, exe) {
  let dir = null;
  try {
    dir = path.dirname(require.resolve(`@quickasr/${key}/package.json`));
  } catch (e) {
    dir = path.join(__dirname, 'platforms', key);
  }
  const bin = path.join(dir, exe);
  return fs.existsSync(bin) ? bin : null;
}

// Absolute path of the binary. Throws an Error with code
// QUICKASR_UNSUPPORTED_PLATFORM or QUICKASR_UNSUPPORTED_CPU when none can
// run here.
function binaryPath() {
  let key = platformKey();
  const exe = process.platform === 'win32' ? 'quickasr.exe' : 'quickasr';
  let bin = binaryIn(key, exe);
  // x64 Node under Rosetta gets only the x64 package from npm
  if (!bin && key === 'darwin-arm64' && process.arch === 'x64') {
    key = 'darwin-x64';
    bin = binaryIn(key, exe);
  }
  if (!bin) {
    throw unsupported('QUICKASR_UNSUPPORTED_PLATFORM',
      `no prebuilt binary for ${key} (the optional dependency @quickasr/${key} is not installed)`);
  }
  const required = REQUIRED[key];
  if (required) {
    let have = null;
    try {
      const re = new RegExp(`^${required.field}\\s*:(.*)$`, 'm');
      const m = re.exec(fs.readFileSync('/proc/cpuinfo', 'utf8'));
      if (m) have = new Set(m[1].trim().split(/\s+/));
    } catch (e) {}
    const missing = have ? required.features.filter(f => !have.has(f)) : [];
    if (missing.length) {
      throw unsupported('QUICKASR_UNSUPPORTED_CPU', `this CPU lacks ${missing.join(', ')} (${required.level} required)`);
    }
  }
  return bin;
}

// ---------------------------------------------------------------------------
// Library (Node-API addon)

let addonCache = null;

// QUICKASR_ADDON: a quickasr.node to use instead (a source build).
function addon() {
  if (!addonCache) {
    const file = process.env.QUICKASR_ADDON || path.join(path.dirname(binaryPath()), 'quickasr.node');
    addonCache = require(file);
  }
  return addonCache;
}

// Run start(token) so that `signal` (an AbortSignal, optional) stops it, as does
// what is put into `stops` (optional). An abort rejects with the signal's reason.
async function cancellable(signal, stops, start) {
  if (signal && signal.aborted) throw signal.reason;
  const token = addon().cancelToken();
  const stop = () => addon().cancelSet(token);
  if (signal) signal.addEventListener('abort', stop, { once: true });
  if (stops) stops.add(stop);
  try {
    return await start(token);
  } catch (err) {
    throw signal && signal.aborted && err.code === 'QUICKASR_ERR_CANCELLED' ? signal.reason : err;
  } finally {
    if (signal) signal.removeEventListener('abort', stop);
    if (stops) stops.delete(stop);
  }
}

// Where a named model is (names as the CLI's -m takes them); rejects with
// QUICKASR_ERR_NOT_FOUND when it is not downloaded.
async function findModel(name = '') {
  return addon().findModel(name, false);
}

// The same, downloading it first if it is missing.
async function downloadModel(name = '', options = {}) {
  const { signal, onProgress } = options;
  return cancellable(signal, null, async (token) => {
    let last = -1;
    const report = () => {
      const { done, total } = addon().tokenProgress(token);
      if (!total || done === last) return; // nothing to download, or nothing new
      last = done;
      onProgress(done, total);
    };
    const timer = onProgress && setInterval(report, 100);
    try {
      const dir = await addon().findModel(name, true, token);
      if (onProgress) report();
      return dir;
    } finally {
      clearInterval(timer);
    }
  });
}

class Model {
  constructor(handle) {
    this._h = handle;
    this._stops = new Set(); // of the transcriptions not settled yet
    const info = addon().modelInfo(handle);
    this.name = info.name;
    this.device = info.device;
    this.languages = info.languages.split(',').map((l) => l.trim());
  }

  // path: a model directory or .gguf file; for a model's name, see downloadModel.
  static async load(path, options = {}) {
    return new Model(await addon().modelLoad(path, options));
  }

  // audio: Float32Array or Int16Array (mono, options.sampleRate), a WAV file path, or WAV bytes.
  async transcribe(audio, options = {}) {
    return cancellable(options.signal, this._stops, (token) => addon().transcribe(this._h, audio, options, token));
  }

  stream(options = {}) {
    return new Stream(addon().streamStart(this._h, options));
  }

  cancel() {
    for (const stop of this._stops) stop();
    addon().modelCancel(this._h);
  }

  stats() {
    return addon().modelStats(this._h);
  }

  close() {
    for (const stop of this._stops) stop();
    if (this._h) addon().modelClose(this._h);
    this._h = null;
  }
}

class Stream {
  constructor(handle) {
    this._h = handle;
  }

  // Float32Array, Int16Array, or a Buffer of s16le samples (not of a WAV); mono.
  push(samples) {
    addon().streamPush(this._h, samples);
  }

  finish() {
    addon().streamFinish(this._h);
  }

  cancel() {
    addon().streamCancel(this._h);
  }

  // {commit, tail}: commit is final text to append, tail the provisional rest
  // (it replaces the last one). null: the stream is over. Rejects with
  // QUICKASR_TIMEOUT when none came in time; the stream goes on.
  async next(timeoutMs = -1) {
    return addon().streamNext(this._h, timeoutMs);
  }

  // All committed text, once the stream is over (null before, and after a cancel).
  get text() {
    return addon().streamText(this._h);
  }

  close() {
    if (this._h) addon().streamClose(this._h);
    this._h = null;
  }

  [Symbol.asyncIterator]() {
    return {
      next: async () => {
        const u = await this.next();
        return u ? { value: u, done: false } : { value: undefined, done: true };
      },
      // The loop was left early. close() would block until the step in progress is over:
      // wait for that here instead.
      return: async () => {
        try {
          this.cancel();
          while ((await this.next()) !== null) {}
        } catch {
          // closed in the loop, failed, or a next() is waiting: close() does not block then
        }
        this.close();
        return { value: undefined, done: true };
      },
    };
  }
}

// using model = await Model.load(...)
if (Symbol.dispose) {
  for (const C of [Model, Stream]) C.prototype[Symbol.dispose] = C.prototype.close;
}

exports.binaryPath = binaryPath;
exports.Model = Model;
exports.Stream = Stream;
exports.findModel = findModel;
exports.downloadModel = downloadModel;
exports.version = () => addon().version();
exports.languageName = (language) => addon().languageName(language);
exports.languageCode = (language) => addon().languageCode(language);
exports.setLogLevel = (level) => addon().setLogLevel(level);
exports.setLogCallback = (fn) => addon().setLogCallback(fn);
exports.setThreads = (n) => addon().setThreads(n);
exports.listDevices = () => JSON.parse(addon().listDevices());
exports.listModels = () => JSON.parse(addon().listModels());
exports.readWav = async (file) => addon().readWav(file);
exports.decodeWav = async (bytes) => addon().decodeWav(bytes);
