'use strict';

// Tests of the library API (Model, Stream) through the Node-API addon.
//   QUICKASR_TEST_MODEL=<model dir> [QUICKASR_ADDON=<quickasr.node>] node --test bindings/node/test/
// Without QUICKASR_TEST_MODEL only the model-free tests run.

const test = require('node:test');
const assert = require('node:assert');
const { spawnSync } = require('child_process');
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');
const q = require('..');

const MODEL = process.env.QUICKASR_TEST_MODEL && path.resolve(process.env.QUICKASR_TEST_MODEL);
const DEVICE = process.env.QUICKASR_TEST_DEVICE || 'cpu';
const JFK = path.join(__dirname, '..', '..', '..', 'samples', 'jfk.wav');
const needModel = { skip: !MODEL && 'QUICKASR_TEST_MODEL is not set' };

const rejectsWith = (promise, code) => assert.rejects(promise, (e) => e.code === code || assert.fail(`${e.code}: ${e.message}`));

// What the local servers below send for every file of a model, and the size and SHA-256
// the library is told to expect of it.
const DIGITS = '10:84d89877f0d4041efb6bf91a16f0248f2fd573e6af05c19f96bedb9f882f7882';
const saveEnv = () => Object.fromEntries(['QUICKASR_CACHE', 'HF_ENDPOINT', 'QUICKASR_TEST_FILE'].map((k) => [k, process.env[k]]));

const toInt16 = (x) => Int16Array.from(x, (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32768))));

// Feed audio in 100 ms pieces of the given type, then collect every update.
async function streamAll(model, audio, kind, options) {
  const s = model.stream(options);
  const piece = 1600;
  for (let i = 0; i < audio.length; i += piece) {
    const f = audio.subarray(i, i + piece);
    if (kind === 'float') s.push(f);
    else {
      const x = toInt16(f);
      s.push(kind === 'int16' ? x : Buffer.from(x.buffer));
    }
  }
  s.finish();
  let commits = '';
  let tail = null;
  for await (const u of s) {
    commits += u.commit;
    tail = u.tail;
  }
  const text = s.text;
  s.close();
  return { commits, tail, text };
}

test('library basics', async () => {
  assert.match(q.version(), /\S/);
  assert.ok(q.listDevices().some((d) => d.name === 'cpu'));
  const x = await q.readWav(JFK);
  assert.ok(x instanceof Float32Array && x.length > 16000 * 10);
  const y = await q.decodeWav(fs.readFileSync(JFK));
  assert.strictEqual(y.length, x.length);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'quickasr-测试-'));
  fs.copyFileSync(JFK, path.join(dir, '语音.wav'));
  assert.strictEqual((await q.readWav(path.join(dir, '语音.wav'))).length, x.length);
  fs.rmSync(dir, { recursive: true });
  await rejectsWith(q.readWav('no/such.wav'), 'QUICKASR_ERR_IO');
  await rejectsWith(q.decodeWav(Buffer.from('not a WAV')), 'QUICKASR_ERR_IO');
  await rejectsWith(q.decodeWav('x'), 'QUICKASR_ERR_INVALID');
});

test('load errors', async () => {
  await rejectsWith(q.Model.load('no/such/dir'), 'QUICKASR_ERR_INVALID');
});

// Against a local server: a made-up model, an abort that leaves a partial file, a
// resume.
test('find and download a model', async (t) => {
  const cache = fs.mkdtempSync(path.join(os.tmpdir(), 'quickasr-测试-'));
  const saved = saveEnv();
  let slow = true;
  let started;
  const firstByte = new Promise((r) => (started = r));
  const server = http.createServer((req, res) => {
    const body = Buffer.from('0123456789');
    const from = Number((/bytes=(\d+)-/.exec(req.headers.range || '') || [0, 0])[1]);
    res.writeHead(from ? 206 : 200, {
      'content-length': body.length - from,
      'content-range': `bytes ${from}-${body.length - 1}/${body.length}`,
    });
    if (!slow) return res.end(body.subarray(from));
    res.write(body.subarray(from, from + 4));
    started();
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  process.env.QUICKASR_CACHE = cache;
  process.env.QUICKASR_TEST_FILE = DIGITS;
  process.env.HF_ENDPOINT = `http://127.0.0.1:${server.address().port}`;
  t.after(() => {
    for (const k in saved) if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k];
    server.closeAllConnections();
    server.close();
    fs.rmSync(cache, { recursive: true });
  });

  assert.strictEqual(await q.findModel(__dirname), __dirname);
  await rejectsWith(q.findModel('no-such-model'), 'QUICKASR_ERR_INVALID');
  await rejectsWith(q.findModel('qwen-0.6b'), 'QUICKASR_ERR_NOT_FOUND');
  assert.strictEqual(q.listModels().filter((m) => m.default).length, 1);
  assert.ok(q.listModels().every((m) => !m.downloaded && m.path.startsWith(cache) && m.bytes > 1e8));
  const ac = new AbortController();
  const p = q.downloadModel('qwen-0.6b', { signal: ac.signal });
  await firstByte;
  const t0 = Date.now();
  ac.abort(new Error('enough'));
  await assert.rejects(p, /enough/);
  assert.ok(Date.now() - t0 < 2000);
  slow = false;
  const seen = [];
  const dir = await q.downloadModel('qwen-0.6b', { onProgress: (done, total) => seen.push([done, total]) });
  const info = q.listModels().find((m) => m.aliases.includes('qwen-0.6b'));
  assert.ok(info.downloaded && info.path === dir, JSON.stringify(info));
  assert.deepStrictEqual(seen.at(-1), [info.bytes, info.bytes]);
  assert.ok(seen.every(([d], i) => i === 0 || d > seen[i - 1][0]), String(seen));
  await q.downloadModel('qwen-0.6b', { onProgress: () => assert.fail('nothing to download') });
  assert.strictEqual(await q.findModel('qwen-0.6b'), dir);
  const files = fs.readdirSync(dir);
  assert.ok(files.length > 1 && files.every((f) => fs.readFileSync(path.join(dir, f), 'latin1') === '0123456789'), String(files));
});

// The connection drops in the middle: gone on from there; a server that never sends the
// rest is an error, not a model.
test('a download that is cut off', async (t) => {
  const cache = fs.mkdtempSync(path.join(os.tmpdir(), 'quickasr-'));
  const saved = saveEnv();
  const body = Buffer.from('0123456789');
  let cuts = 1; // responses still to cut short
  const server = http.createServer((req, res) => {
    const from = Number((/bytes=(\d+)-/.exec(req.headers.range || '') || [0, 0])[1]);
    if (from >= body.length) return res.writeHead(416).end();
    res.writeHead(from ? 206 : 200, {
      'content-length': body.length - from,
      'content-range': `bytes ${from}-${body.length - 1}/${body.length}`,
    });
    if (cuts-- <= 0) return res.end(body.subarray(from));
    res.write(body.subarray(from, from + 1), () => setTimeout(() => res.destroy(), 50));
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  process.env.QUICKASR_CACHE = cache;
  process.env.QUICKASR_TEST_FILE = DIGITS;
  process.env.HF_ENDPOINT = `http://127.0.0.1:${server.address().port}`;
  t.after(() => {
    for (const k in saved) if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k];
    server.closeAllConnections();
    server.close();
    fs.rmSync(cache, { recursive: true });
  });

  const dir = await q.downloadModel('qwen-0.6b');
  const files = fs.readdirSync(dir);
  assert.ok(files.length > 1 && files.every((f) => fs.readFileSync(path.join(dir, f), 'latin1') === '0123456789'), String(files));

  cuts = Infinity;
  await rejectsWith(q.downloadModel('cohere-nano'), 'QUICKASR_ERR_IO');
  await rejectsWith(q.findModel('cohere-nano'), 'QUICKASR_ERR_NOT_FOUND');
});

test('log callback', async () => {
  // In processes of their own: it is for the whole process
  const run = (code) => {
    const r = spawnSync(process.execPath, ['-e', `const q = require(${JSON.stringify(path.join(__dirname, '..'))});
      const bad = () => q.Model.load(${JSON.stringify(__dirname)}).catch((e) => e);
      const tick = () => new Promise((r) => setTimeout(r, 50));
      (async () => { ${code} })();`], { encoding: 'utf8', timeout: 30000 });
    return { code: r.status, out: r.stdout, err: r.stderr };
  };
  // Lines go to the callback and not to stderr; it may call the library; null: stderr again
  let r = run(`const lines = [];
    q.setLogCallback((l) => { lines.push(l); q.setLogLevel(0); });
    const e = await bad(); await tick();
    const n = lines.length;
    q.setLogCallback(null); await bad(); await tick();
    console.log(JSON.stringify([n, lines.length, e.message.includes(lines[n - 1])]));`);
  const [n, after, matches] = JSON.parse(r.out);
  assert.ok(r.code === 0 && n > 0 && after === n && matches, JSON.stringify(r));
  assert.strictEqual(r.err.trim().split('\n').length, n, r.err);
  // One function after another, and the process ends with one set
  r = run(`for (let i = 0; i < 50; i++) { q.setLogCallback(() => {}); bad(); }
    let last = 0; q.setLogCallback(() => last++); await bad(); await tick(); console.log(last > 0);`);
  assert.deepStrictEqual(r, { code: 0, out: 'true\n', err: '' });
  // A worker's ends with the worker
  r = run(`const { Worker } = require('worker_threads');
    const w = new Worker(\`const q = require(${JSON.stringify(path.join(__dirname, '..')).replace(/\\/g, '\\\\')});
      q.setLogCallback((l) => require('worker_threads').parentPort.postMessage(l));
      q.Model.load('.').catch(() => {}); setTimeout(() => {}, 200);\`, { eval: true });
    let got = 0; w.on('message', () => got++);
    await new Promise((r) => w.on('exit', r));
    await bad(); console.log(got > 0);`);
  assert.ok(r.code === 0 && r.out === 'true\n' && /qa_load/.test(r.err), JSON.stringify(r));
  r = run(`process.on('uncaughtException', (e) => { console.log(e.message); process.exit(3); });
    q.setLogCallback(() => { throw new Error('from the callback'); }); await bad(); await tick();`);
  assert.deepStrictEqual(r, { code: 3, out: 'from the callback\n', err: '' });
  assert.throws(() => q.setLogCallback('x'), (e) => e.code === 'QUICKASR_ERR_INVALID');
});

// Only what has the expected size and hash becomes a model file.
test('downloaded files are checked', async (t) => {
  const cache = fs.mkdtempSync(path.join(os.tmpdir(), 'quickasr-'));
  const saved = saveEnv();
  let body = '0123456789';
  const urls = [];
  const server = http.createServer((req, res) => {
    const from = Number((/bytes=(\d+)-/.exec(req.headers.range || '') || [0, 0])[1]);
    urls.push(req.url);
    res.writeHead(from ? 206 : 200, { 'content-range': `bytes ${from}-${body.length - 1}/${body.length}` });
    res.end(body.slice(from));
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  process.env.QUICKASR_CACHE = cache;
  process.env.QUICKASR_TEST_FILE = DIGITS;
  process.env.HF_ENDPOINT = `http://127.0.0.1:${server.address().port}`;
  t.after(() => {
    for (const k in saved) if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k];
    server.closeAllConnections();
    server.close();
    fs.rmSync(cache, { recursive: true });
  });
  const downloaded = () => q.listModels().find((m) => m.aliases.includes('qwen-0.6b')).downloaded;
  const contents = (dir) => fs.readdirSync(dir).map((f) => fs.readFileSync(path.join(dir, f), 'latin1'));

  const dir = await q.downloadModel('qwen-0.6b');
  assert.ok(urls.every((u) => /\/resolve\/[0-9a-f]{40}\//.test(u)), String(urls));
  const file = path.join(dir, fs.readdirSync(dir)[0]);
  // Cut off, as an earlier version could leave it
  fs.writeFileSync(file, '0123');
  assert.ok(!downloaded());
  await rejectsWith(q.findModel('qwen-0.6b'), 'QUICKASR_ERR_NOT_FOUND');
  await q.downloadModel('qwen-0.6b');
  assert.ok(downloaded() && contents(dir).every((c) => c === '0123456789'), String(contents(dir)));
  // A part of something else is not gone on from, and a whole one not fetched again
  fs.rmSync(file);
  fs.writeFileSync(`${file}.part`, 'abcd');
  await q.downloadModel('qwen-0.6b');
  fs.renameSync(file, `${file}.part`);
  urls.length = 0;
  await q.downloadModel('qwen-0.6b');
  assert.deepStrictEqual(urls, []);
  assert.ok(contents(dir).every((c) => c === '0123456789'), String(contents(dir)));
  // The wrong contents, and the wrong size: no model, and nothing left of them
  for (body of ['012345678x', '<html>', '0123456789 and more']) {
    fs.rmSync(file, { force: true });
    await rejectsWith(q.downloadModel('qwen-0.6b'), 'QUICKASR_ERR_IO');
    assert.ok(!downloaded() && !fs.existsSync(file) && !fs.existsSync(`${file}.part`), body);
  }
});

test('model', needModel, async (t) => {
  const model = await q.Model.load(MODEL, { device: DEVICE });
  t.after(() => model.close());
  const audio = await q.readWav(JFK);

  await t.test('info', () => {
    assert.match(model.name, /qwen|cohere/);
    assert.match(model.device, /cpu|gpu/);
    assert.ok(model.languages.includes('en'), String(model.languages));
    assert.ok(model.languages.every((l) => q.languageName(l)), String(model.languages));
    assert.equal(q.languageName('en'), 'English');
    assert.equal(q.languageCode(' english '), 'en');
    assert.equal(q.languageCode('xx'), null);
  });

  await t.test('default device', async () => {
    const m = await q.Model.load(MODEL);
    const d = q.listDevices().find((x) => x.default);
    assert.strictEqual(m.device, d && d.type !== 'cpu' ? 'gpu' : 'cpu');
    m.close();
  });

  let offline;
  await t.test('transcribe: samples, file, WAV bytes', async () => {
    offline = await model.transcribe(audio);
    assert.match(offline, /ask not what your country can do for you/i);
    assert.strictEqual(await model.transcribe(JFK), offline);
    assert.strictEqual(await model.transcribe(JFK, { sampleRate: 48000 }), offline); // a WAV has its own
    assert.strictEqual(await model.transcribe(fs.readFileSync(JFK)), offline);
    assert.strictEqual(await model.transcribe(toInt16(audio)), offline);
    assert.ok(model.stats().audioMs > 10000);
  });

  await t.test('transcribe: bad options', async () => {
    await rejectsWith(model.transcribe(audio, { language: 'Klingon' }), 'QUICKASR_ERR_UNSUPPORTED');
    await rejectsWith(model.transcribe(audio, { segmentSec: -1 }), 'QUICKASR_ERR_INVALID');
    await rejectsWith(model.transcribe('no/such.wav'), 'QUICKASR_ERR_IO');
    await rejectsWith(model.transcribe(Buffer.alloc(0)), 'QUICKASR_ERR_IO');
    await rejectsWith(model.transcribe([1, 2]), 'QUICKASR_ERR_INVALID');
    assert.throws(() => model.stream({ chunkSec: 0.5 }), (e) => e.code === 'QUICKASR_ERR_INVALID');
  });

  await t.test('stream: int16, Buffer and float input', async () => {
    const a = await streamAll(model, audio, 'int16');
    assert.match(a.text, /ask not what your country can do for you/i);
    assert.strictEqual(a.commits.trim(), a.text);
    assert.strictEqual(a.tail, '');
    const b = await streamAll(model, audio, 'buffer');
    assert.strictEqual(b.text, a.text);
    const c = await streamAll(model, audio, 'float');
    assert.match(c.text, /ask not/i);
  });

  await t.test('stream: timeout, BUSY while it runs', async () => {
    const s = model.stream();
    await rejectsWith(s.next(50), 'QUICKASR_TIMEOUT');
    await rejectsWith(s.next(0.5), 'QUICKASR_TIMEOUT');
    await rejectsWith(model.transcribe(audio), 'QUICKASR_ERR_BUSY');
    assert.throws(() => model.stream(), (e) => e.code === 'QUICKASR_ERR_BUSY');
    s.finish();
    while ((await s.next()) !== null) {}
    s.close();
    assert.match(await model.transcribe(audio.subarray(0, 32000)), /\S/);
  });

  await t.test('maxConcurrent', async () => {
    await rejectsWith(q.Model.load(MODEL, { maxConcurrent: 0 }), 'QUICKASR_ERR_INVALID');
    const held = model.stream();                       // a stream on another model
    const m = await q.Model.load(MODEL, { maxConcurrent: 5 });
    const want = await model.transcribe(audio).catch((e) => e.code);
    assert.strictEqual(want, 'QUICKASR_ERR_BUSY');     // this one takes 1
    held.close();
    const one = await m.transcribe(audio);
    assert.deepStrictEqual(await Promise.all([1, 2, 3].map(() => m.transcribe(audio))), [one, one, one]);
    // As many streams waiting as libuv has threads, and a file to read before they get audio
    const streams = [1, 2, 3, 4, 5].map(() => m.stream());
    assert.throws(() => m.stream(), (e) => e.code === 'QUICKASR_ERR_BUSY');
    const texts = Promise.all(streams.map(async (s) => {
      for await (const u of s) assert.ok(u);
      return s.text;
    }));
    await new Promise((r) => setTimeout(r, 50));
    await require('node:fs').promises.readFile(__filename);
    for (const s of streams) {
      s.push(audio);
      s.finish();
    }
    for (const text of await texts) assert.match(text, /ask not what your country can do for you/i);
    m.close();
  });

  await t.test('cancel a transcription', async () => {
    const long = new Float32Array(audio.length * 12);
    for (let r = 0; r < 12; r++) long.set(audio, r * audio.length);
    const p = model.transcribe(long);
    await new Promise((r) => setTimeout(r, 300));
    model.cancel();
    await rejectsWith(p, 'QUICKASR_ERR_CANCELLED');
    // Queued, not started yet
    const q1 = model.transcribe(long);
    await null;
    model.cancel();
    await rejectsWith(q1, 'QUICKASR_ERR_CANCELLED');
    // By signal: before, right after, and while it runs
    await assert.rejects(model.transcribe(long, { signal: AbortSignal.abort(new Error('early')) }), /early/);
    for (const wait of [0, 200]) {
      const ac = new AbortController();
      const p2 = model.transcribe(long, { signal: ac.signal });
      if (wait) await new Promise((r) => setTimeout(r, wait));
      ac.abort();
      await assert.rejects(p2, { name: 'AbortError' });
    }
    assert.match(await model.transcribe(audio.subarray(0, 32000)), /\S/);
  });

  await t.test('cancel a stream, close while next() waits', async () => {
    const s = model.stream();
    s.push(audio);
    await s.next();
    s.cancel();
    while ((await s.next()) !== null) {}
    assert.strictEqual(s.text, null);
    const t0 = performance.now();
    s.close(); // over: nothing to wait for
    assert.ok(performance.now() - t0 < 20);

    const s2 = model.stream();
    const waiting = s2.next();
    s2.close();
    assert.strictEqual(await waiting, null);
    assert.throws(() => s2.push(audio), (e) => e.code === 'QUICKASR_ERR_STATE');
  });

  await t.test('break out of for await', async () => {
    const s = model.stream();
    s.push(audio);
    for await (const u of s) {
      assert.ok(typeof u.commit === 'string');
      break;
    }
    assert.throws(() => s.push(audio), (e) => e.code === 'QUICKASR_ERR_STATE');
    // Left while it decodes: over by the end of the loop, so the next one can start
    const s2 = model.stream();
    s2.push(audio);
    for await (const u of s2) {
      s2.push(audio);
      await new Promise((r) => setTimeout(r, 50));
      break;
    }
    const s3 = model.stream();
    s3.push(audio);
    for await (const u of s3) {
      s3.close();
      break;
    }
  });

  await t.test('closed model', async () => {
    const m2 = await q.Model.load(MODEL);
    const pending = m2.transcribe(audio);
    await null;
    m2.close();
    await rejectsWith(pending, 'QUICKASR_ERR_CANCELLED');
    assert.throws(() => m2.stream(), (e) => e.code === 'QUICKASR_ERR_STATE');
    assert.throws(() => m2.stats(), (e) => e.code === 'QUICKASR_ERR_STATE');
  });
});

test('sampleRate', needModel, async (t) => {
  const model = await q.Model.load(MODEL, { device: DEVICE });
  t.after(() => model.close());
  const audio = await q.readWav(JFK);
  const x = Float32Array.from({ length: audio.length * 3 }, (_, i) => audio[Math.floor(i / 3)]);
  assert.match(await model.transcribe(x, { sampleRate: 48000 }), /ask not what your country can do for you/i);
  assert.ok(Math.abs(model.stats().audioMs - audio.length / 16) < 1);
  assert.match((await streamAll(model, x, 'int16', { sampleRate: 48000 })).text, /ask not what your country can do for you/i);
  await rejectsWith(model.transcribe(x, { sampleRate: 0 }), 'QUICKASR_ERR_INVALID');
  assert.throws(() => model.stream({ sampleRate: 1e6 }), (e) => e.code === 'QUICKASR_ERR_INVALID');
});

// A process that ends with a model loaded and a stream decoding exits normally
test('exit while a stream runs', needModel, () => {
  const code = `const q = require(${JSON.stringify(path.join(__dirname, '..'))});
    q.Model.load(${JSON.stringify(MODEL || '')}, { device: ${JSON.stringify(DEVICE)} }).then(async (m) => {
      const audio = await q.readWav(${JSON.stringify(JFK)});
      const s = m.stream();
      for (let i = 0; i < 4; i++) s.push(audio);
      s.next().then(() => process.exit(7));
    });`;
  const r = spawnSync(process.execPath, ['-e', code], { encoding: 'utf8' });
  assert.strictEqual(r.status, 7, r.stderr);
});
