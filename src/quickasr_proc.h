/*
 * quickasr_proc.h - running helper programs (ffmpeg, curl) for the CLI
 *
 * No shell is involved: arguments go to the program as they are.
 */
#ifndef QUICKASR_PROC_H
#define QUICKASR_PROC_H

#include <stddef.h>

#define QA_RUN_NOT_FOUND (-2)   /* the program is not installed (not in PATH) */

/* Run argv[0], searched in PATH, with stdin from the null device. With out,
 * its stdout is collected into *out (malloc'd, *out_len bytes); else it is
 * ours. Its stderr is ours, or discarded with quiet_stderr. Returns its exit
 * status, QA_RUN_NOT_FOUND, or -1 when it could not be run. */
int qa_run(const char *const argv[], unsigned char **out, size_t *out_len, int quiet_stderr);

/* Audio of any file as 16 kHz mono float: WAV directly, anything else (mp3,
 * m4a, mp4, ...) through ffmpeg. NULL on failure, with the reason logged. */
float *qa_load_audio(const char *path, int *out_n_samples);

#endif
