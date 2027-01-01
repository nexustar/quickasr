/**
 * Absolute path of the prebuilt quickasr binary for this machine.
 *
 * Throws an Error with `code` QUICKASR_UNSUPPORTED_PLATFORM (no binary for
 * this OS / CPU architecture) or QUICKASR_UNSUPPORTED_CPU (the CPU is below
 * the build baseline) when none can run here.
 */
export function binaryPath(): string;

/**
 * Errors from the library carry `code` (e.g. "QUICKASR_ERR_BUSY") and
 * `status` (the C status, e.g. -4).
 */
export interface QuickasrError extends Error {
  code: string;
  status: number;
}

export interface ModelOptions {
  /**
   * "cpu", "gpu" (falls back to the CPU without one), or a name from listDevices().
   * Default: the GPU on Apple silicon, else the CPU.
   */
  device?: string;
  /** Qwen encoder attention window, 1..8 s (default 8). */
  encWindowSec?: number;
  /** GGUF models: the mmproj file, when it is not the one beside the model. */
  mmproj?: string;
  /**
   * Transcriptions and streams that may run on the model at the same time, 1..64 (default 1).
   * Each beyond the first takes some memory of its own; they share the weights.
   */
  maxConcurrent?: number;
}

export interface TranscribeOptions {
  /** Force the language: a code ("zh") or name ("Chinese") of Model.languages; detected if omitted. */
  language?: string;
  /** Context that biases spelling (Qwen only). */
  prompt?: string;
  /** Segments of about this many seconds; 0 (default) = 30 for audio over a minute, shorter at once. */
  segmentSec?: number;
  /** Segment cut search window, +- seconds (default 3). */
  searchSec?: number;
  /** Segments: condition on the previous text (default false). */
  pastText?: boolean;
  /** Drop long silent spans first (default false). */
  skipSilence?: boolean;
  /** Of the samples, 4000..384000 Hz (default 16000). */
  sampleRate?: number;
  /** Aborting stops this transcription, which rejects with the signal's reason. */
  signal?: AbortSignal;
}

export interface StreamOptions {
  language?: string;
  /** Qwen only. */
  prompt?: string;
  /** Decode step, 1..8 s (default 2). */
  chunkSec?: number;
  /** Tokens per step (default 32). */
  maxNewTokens?: number;
  /** Skip chunks without speech (default true). */
  skipSilence?: boolean;
  /** With a language: skip steps the model reads as no speech with at least this probability; 0 = off (default 0.5). */
  speechGate?: number;
  /** Decode what is buffered after this long without audio; 0 = off (default 800). */
  idleFlushMs?: number;
  /** Drop the text context after a pause this long; 0 = off (default 3000). */
  pauseResetMs?: number;
  /** Feed committed text back as context (default true). */
  pastText?: boolean;
  /** Of the audio pushed, 4000..384000 Hz (default 16000). */
  sampleRate?: number;
}

export interface StreamUpdate {
  /** New final text: append it; never revised. */
  commit: string;
  /** Provisional text after all committed text; replaces the previous tail. */
  tail: string;
}

export interface Stats {
  audioMs: number;
  totalMs: number;
  encodeMs: number;
  decodeMs: number;
  textTokens: number;
}

/**
 * A loaded model. It runs options.maxConcurrent transcriptions and streams at a time (default
 * 1); another one fails with code QUICKASR_ERR_BUSY.
 */
export class Model {
  /** Load a model directory or .gguf file; downloadModel() gives a named model's. */
  static load(path: string, options?: ModelOptions): Promise<Model>;
  readonly name: string;
  /** "cpu" or "gpu": where it actually runs. */
  readonly device: string;
  /** Codes of the languages the language options accept ("zh", "en", ...); languageName() names one. */
  readonly languages: string[];
  /** audio: mono samples (16 kHz, or options.sampleRate), a WAV file path, or WAV bytes. */
  transcribe(audio: Float32Array | Int16Array | string | Uint8Array, options?: TranscribeOptions): Promise<string>;
  /** Start a stream; push audio, read updates with next() or for await. */
  stream(options?: StreamOptions): Stream;
  /** Stop its transcriptions (they reject with QUICKASR_ERR_CANCELLED) and its streams. */
  cancel(): void;
  stats(): Stats;
  /**
   * Free it, cancelling what runs; with a stream running it blocks as Stream.close() does.
   * Also Symbol.dispose, where there is one.
   */
  close(): void;
}

export class Stream implements AsyncIterable<StreamUpdate> {
  /**
   * Mono, 16 kHz or the stream's sampleRate: Float32Array, Int16Array, or a Buffer of s16le
   * samples (a WAV is not recognized here: its header would be taken for samples). Never blocks.
   */
  push(samples: Float32Array | Int16Array | Uint8Array): void;
  /** No more audio: the rest is decoded and committed, then next() gives null. */
  finish(): void;
  /** Stop after the step in progress, dropping text not committed yet. */
  cancel(): void;
  /**
   * The next update; null once the stream is over. Rejects with code QUICKASR_TIMEOUT when
   * none comes within timeoutMs (the stream goes on); < 0 (default) waits.
   */
  next(timeoutMs?: number): Promise<StreamUpdate | null>;
  /** All committed text once the stream is over; null before and after a cancel. */
  readonly text: string | null;
  /**
   * Free it. While it is decoding this blocks the event loop until the step in progress is
   * over; to avoid that, cancel() (or finish()) and call next() until it gives null first.
   */
  close(): void;
  [Symbol.asyncIterator](): AsyncIterator<StreamUpdate>;
}

/**
 * Where a model named as for the CLI's -m ("qwen-0.6b", "cohere-nano", ...; default:
 * the CLI's default model) is on this machine, for Model.load. Rejects with code
 * QUICKASR_ERR_NOT_FOUND when it is not downloaded.
 */
export function findModel(name?: string): Promise<string>;
/**
 * findModel, downloading the model first if it is missing (gigabytes, with curl, into
 * the CLI's cache). An aborted download resumes the next time.
 */
export function downloadModel(name?: string, options?: DownloadOptions): Promise<string>;

export interface DownloadOptions {
  signal?: AbortSignal;
  /** Bytes so far and in all, a few times a second; never called when nothing is downloaded. */
  onProgress?: (done: number, total: number) => void;
}

/** A model findModel and downloadModel know by name. */
export interface ModelInfo {
  name: string;
  /** Other names for it, the shortest first. */
  aliases: string[];
  description: string;
  /** Download size. */
  bytes: number;
  downloaded: boolean;
  /** Where it is, or would be. */
  path: string;
  /** The one meant when no name is given. */
  default: boolean;
}
export function listModels(): ModelInfo[];
export function version(): string;
/** English name ("Chinese") of a language given by code or name, in any case; null if it is none. */
export function languageName(language: string): string | null;
/** Code ("zh") of a language given by code or name, in any case; null if it is none. */
export function languageCode(language: string): string | null;
/** What the library reports: 0 errors only (default), 1 info, 2 debug; to stderr, or setLogCallback's function. */
export function setLogLevel(level: number): void;
/**
 * Get the library's messages, a line at a time, instead of having them on stderr; null: stderr
 * again. For the whole process. A line comes a moment after it was logged, so perhaps after
 * the call it is about has settled; waiting for lines does not keep the process running.
 */
export function setLogCallback(fn: ((line: string) => void) | null): void;
/** Inference threads for the process; 0 = one per performance core. */
export function setThreads(n: number): void;
export function listDevices(): Array<{ name: string; description: string; type: string; [k: string]: unknown }>;
/** A WAV file (any rate and channels) as 16 kHz mono samples. */
export function readWav(file: string): Promise<Float32Array>;
export function decodeWav(bytes: Uint8Array): Promise<Float32Array>;
