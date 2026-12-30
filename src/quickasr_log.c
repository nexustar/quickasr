//go:build !quickasr_system

/*
 * quickasr_log.c - diagnostics output (see quickasr_log.h)
 */

#include "quickasr_cpu.h"
QA_ANY_CPU_BEGIN

#include "quickasr_log.h"
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t log_mu = PTHREAD_MUTEX_INITIALIZER;
static qa_log_cb log_cb;
static void *log_ud;

/* Per thread: the line being written (for the callback) and the last one. */
static _Thread_local char line_buf[1024];
static _Thread_local size_t line_len;
static _Thread_local char last_line[512];

void qa_set_log_callback(qa_log_cb cb, void *userdata) {
    pthread_mutex_lock(&log_mu);
    log_cb = cb;
    log_ud = userdata;
    pthread_mutex_unlock(&log_mu);
}

int qa_log_has_callback(void) {
    pthread_mutex_lock(&log_mu);
    int has = log_cb != NULL;
    pthread_mutex_unlock(&log_mu);
    return has;
}

const char *qa_log_last_line(void) { return last_line; }

void qa_log_clear_last(void) { last_line[0] = '\0'; }

static void end_line(void) {
    line_buf[line_len] = '\0';
    if (line_len > 0) {
        snprintf(last_line, sizeof(last_line), "%s", line_buf);
        pthread_mutex_lock(&log_mu);
        if (log_cb) log_cb(line_buf, log_ud);
        pthread_mutex_unlock(&log_mu);
    }
    line_len = 0;
}

void qa_log_text(const char *text) {
    if (!text || !text[0]) return;
    int to_stderr = !qa_log_has_callback();
    if (to_stderr) fputs(text, stderr);

    /* Split into lines: for the callback, and to remember the last one. */
    for (const char *p = text; *p; p++) {
        if (*p == '\n') {
            if (to_stderr) {
                line_buf[line_len] = '\0';
                if (line_len > 0) snprintf(last_line, sizeof(last_line), "%s", line_buf);
                line_len = 0;
            } else {
                end_line();
            }
        } else if (*p != '\r') {
            if (line_len + 1 >= sizeof(line_buf)) {
                if (to_stderr) line_len = 0;
                else end_line();
            }
            line_buf[line_len++] = *p;
        }
    }
}

void qa_log(const char *fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n < sizeof(buf)) {
        qa_log_text(buf);
        return;
    }
    char *big = (char *)malloc((size_t)n + 1);
    if (!big) {
        qa_log_text(buf);
        return;
    }
    va_start(ap, fmt);
    vsnprintf(big, (size_t)n + 1, fmt, ap);
    va_end(ap);
    qa_log_text(big);
    free(big);
}

QA_ANY_CPU_END
