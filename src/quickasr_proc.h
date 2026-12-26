/*
 * quickasr_proc.h - running helper programs (curl here, ffmpeg in the CLI)
 *
 * No shell is involved: arguments go to the program as they are.
 */
#ifndef QUICKASR_PROC_H
#define QUICKASR_PROC_H

#include <stddef.h>

#define QA_RUN_NOT_FOUND (-2)   /* the program is not installed (not in PATH) */
#define QA_RUN_CANCELLED (-3)   /* tick() stopped the program */

/* Run argv[0], searched in PATH, with stdin from the null device. With out,
 * its stdout is collected into *out (malloc'd, *out_len bytes); else it is
 * ours. Its stderr is ours, or discarded with quiet_stderr. tick (or NULL) is
 * called some 20 times a second while it runs, but not while collecting out:
 * nonzero stops the program. Returns its exit status, QA_RUN_*, or -1 when it
 * could not be run. */
int qa_run(const char *const argv[], unsigned char **out, size_t *out_len, int quiet_stderr,
           int (*tick)(void *), void *userdata);

#endif
