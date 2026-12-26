/*
 * quickasr_log.h - diagnostics output of the runtime
 *
 * Everything the library reports (errors, and with qwen_verbose info and
 * debug detail) goes through qa_log(): to stderr as before, or, once a
 * callback is set (quickasr_set_log_callback), to it one line at a time.
 */
#ifndef QUICKASR_LOG_H
#define QUICKASR_LOG_H

#include <stdio.h>

/* Checked like fprintf: on MinGW that is its own printf (%zu and all). */
#if defined(__MINGW32__) && defined(__MINGW_PRINTF_FORMAT)
#define QA_PRINTF(a, b) __attribute__((format(__MINGW_PRINTF_FORMAT, a, b)))
#elif defined(__GNUC__) || defined(__clang__)
#define QA_PRINTF(a, b) __attribute__((format(printf, a, b)))
#else
#define QA_PRINTF(a, b)
#endif

/* printf-style; text may hold several lines or part of one. */
void qa_log(const char *fmt, ...) QA_PRINTF(1, 2);
void qa_log_text(const char *text);

/* Receives each complete line, without its newline. Calls are serialized
 * (never two at once) and come from any thread. NULL: stderr again. */
typedef void (*qa_log_cb)(const char *line, void *userdata);
void qa_set_log_callback(qa_log_cb cb, void *userdata);
int qa_log_has_callback(void);

/* Last complete line logged on the calling thread ("" if none since clear). */
const char *qa_log_last_line(void);
void qa_log_clear_last(void);

#endif
