/*
 * quickasr_subtitle.h - timed subtitle cues from an offline transcription
 *
 * With qwen_ctx_t.cue_cb set, qwen_transcribe_audio() gives each decoded segment to
 * qa_segment_cues(), which times its characters, cuts it into cues and calls cue_cb.
 */
#ifndef QUICKASR_SUBTITLE_H
#define QUICKASR_SUBTITLE_H

#include "qwen_asr.h"

/* The cues of one segment. samples: its audio (16 kHz); first: where it starts in the whole
 * audio, in samples. ends: when each code point of text ends (s
 * from the segment's start), or NULL if that is not known: spread evenly. */
void qa_segment_cues(qwen_ctx_t *ctx, const float *samples, int n_samples, int first,
                     const char *text, const float *ends, int n_ends);

/* "HH:MM:SS,mmm", as SRT writes times; out holds 32 bytes. */
void qa_srt_time(double sec, char *out);

#endif
