---
name: quickasr
description: Transcribe speech in audio or video files (wav, mp3, m4a, mp4, ogg, flac, ...) to text on this machine with quickasr. Use whenever you need what is said in a recording, voice memo, meeting, call, podcast or video, e.g. to transcribe, summarize, quote or search it; you cannot listen to audio yourself.
---

# Transcribing audio with quickasr

Run it on the file; the transcript is printed to stdout:

```bash
quickasr recording.m4a --silent              # if installed (command -v quickasr)
npx -y quickasr recording.m4a --silent       # otherwise (needs Node.js)
```

For long recordings, write it to a file (`> transcript.txt`) and read what you need,
rather than taking all of it into context.

- **First use downloads the model** (Qwen3-ASR 0.6B, 1.2 GB; on Apple Silicon 1.7B, 2.8 GB) into the cache and can take a few
  minutes: run with a long timeout or in the background, and do not interrupt it.
  Later runs start in about a second. `quickasr download` fetches it ahead of time.
- **Formats**: WAV, MP3 and FLAC are read directly; anything else needs ffmpeg (macOS
  `brew install ffmpeg`, Debian/Ubuntu `apt install ffmpeg`, Windows
  `winget install ffmpeg`). The error message says so when it is missing.
- **Options**:
  - `--language zh` (`en`, `ja`, `ko`, `de`, ...): when you know the language; the
    default detects it.
  - `-m qwen` (Qwen3-ASR 1.7B): more accurate than 0.6B (2.8 GB download, about half as fast); already the
    default on Apple Silicon. Use it for noisy or accented audio, or when the 0.6B
    transcript looks wrong.
  - `-m cohere-nano` (0.5 GB): much better on Japanese, several times faster, and splits
    long recordings by itself; only ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi,
    zh, and no `--prompt`.
  - `-S 30`: for recordings over about 10 minutes, which are otherwise slow and
    memory hungry.
  - `--device gpu`: faster with a Vulkan GPU (Linux, Windows). On Apple Silicon it is the
    default.
  - `--prompt "Names: Tanaka, PostgreSQL"`: biases the spelling of names and terms
    you already know.
- **Output**: plain text, no speaker labels; `-m cohere-nano --format srt` gives
  subtitles with times (not with the Qwen models). Errors go to stderr, with
  exit status 1.
- Names, products and rare terms are often misheard ("Vox Troll" for Voxtral). Flag
  doubtful ones to the user; with the right spelling, `--prompt` fixes them.
- `quickasr -h` shows the common options, `quickasr models` the models.
