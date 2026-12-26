//go:build !quickasr_system

/*
 * quickasr_proc.c - running helper programs (see quickasr_proc.h)
 */

#include "quickasr_proc.h"
#include "quickasr_fs.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
extern char **environ;
#endif

typedef struct {
    unsigned char *p;
    size_t n, cap;
} buf_t;

static int buf_add(buf_t *b, const void *data, size_t n) {
    if (b->n + n > b->cap) {
        size_t cap = b->cap ? b->cap : 1 << 16;
        while (cap < b->n + n) cap *= 2;
        unsigned char *p = (unsigned char *)realloc(b->p, cap);
        if (!p) return -1;
        b->p = p;
        b->cap = cap;
    }
    memcpy(b->p + b->n, data, n);
    b->n += n;
    return 0;
}

#ifdef _WIN32

/* One argument as CommandLineToArgvW reads it back. */
static void quote_arg(buf_t *b, const char *a) {
    if (a[0] && !strpbrk(a, " \t\n\v\"")) {
        buf_add(b, a, strlen(a));
        return;
    }
    buf_add(b, "\"", 1);
    for (const char *p = a;; p++) {
        size_t bs = 0;
        while (*p == '\\') { p++; bs++; }
        if (!*p) {
            for (size_t i = 0; i < bs * 2; i++) buf_add(b, "\\", 1);
            break;
        }
        if (*p == '"') {
            for (size_t i = 0; i < bs * 2 + 1; i++) buf_add(b, "\\", 1);
        } else {
            for (size_t i = 0; i < bs; i++) buf_add(b, "\\", 1);
        }
        buf_add(b, p, 1);
    }
    buf_add(b, "\"", 1);
}

int qa_run(const char *const argv[], unsigned char **out, size_t *out_len, int quiet_stderr,
           int (*tick)(void *), void *userdata) {
    buf_t cmd = {0};
    for (int i = 0; argv[i]; i++) {
        if (i) buf_add(&cmd, " ", 1);
        quote_arg(&cmd, argv[i]);
    }
    buf_add(&cmd, "", 1);
    if (!cmd.p) return -1;

    SECURITY_ATTRIBUTES sa = {sizeof(sa), NULL, TRUE};
    HANDLE nul_in = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                OPEN_EXISTING, 0, NULL);
    HANDLE nul_out = quiet_stderr ? CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                                &sa, OPEN_EXISTING, 0, NULL) : NULL;
    HANDLE rd = NULL, wr = NULL;
    if (out && !CreatePipe(&rd, &wr, &sa, 0)) {
        free(cmd.p);
        return -1;
    }
    if (rd) SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si;
    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul_in;
    si.hStdOutput = out ? wr : GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = quiet_stderr ? nul_out : GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi;
    wchar_t *wcmd = qa_wide((char *)cmd.p);
    BOOL ok = wcmd && CreateProcessW(NULL, wcmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
    DWORD err = ok ? 0 : GetLastError();
    free(wcmd);
    free(cmd.p);
    if (wr) CloseHandle(wr);
    if (nul_in != INVALID_HANDLE_VALUE) CloseHandle(nul_in);
    if (nul_out && nul_out != INVALID_HANDLE_VALUE) CloseHandle(nul_out);
    if (!ok) {
        if (rd) CloseHandle(rd);
        return err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND ? QA_RUN_NOT_FOUND : -1;
    }

    int rc = 0;
    if (out) {
        buf_t b = {0};
        unsigned char tmp[1 << 16];
        DWORD got;
        while (ReadFile(rd, tmp, sizeof(tmp), &got, NULL) && got > 0)
            if (buf_add(&b, tmp, got) != 0) { rc = -1; break; }
        CloseHandle(rd);
        *out = b.p;
        *out_len = b.n;
    }
    while (WaitForSingleObject(pi.hProcess, tick ? 50 : INFINITE) == WAIT_TIMEOUT) {
        if (!tick(userdata)) continue;
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, INFINITE);
        rc = QA_RUN_CANCELLED;
        break;
    }
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return rc ? rc : (int)code;
}

#else

int qa_run(const char *const argv[], unsigned char **out, size_t *out_len, int quiet_stderr,
           int (*tick)(void *), void *userdata) {
    int pfd[2] = {-1, -1};
    if (out && pipe(pfd) != 0) return -1;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    if (out) {
        posix_spawn_file_actions_addclose(&fa, pfd[0]);
        posix_spawn_file_actions_adddup2(&fa, pfd[1], 1);
        posix_spawn_file_actions_addclose(&fa, pfd[1]);
    }
    if (quiet_stderr) posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    pid_t pid;
    int err = posix_spawnp(&pid, argv[0], &fa, NULL, (char *const *)argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    if (out) close(pfd[1]);
    if (err != 0) {
        if (out) close(pfd[0]);
        return err == ENOENT ? QA_RUN_NOT_FOUND : -1;
    }

    int rc = 0;
    if (out) {
        buf_t b = {0};
        unsigned char tmp[1 << 16];
        for (;;) {
            ssize_t got = read(pfd[0], tmp, sizeof(tmp));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) break;
            if (buf_add(&b, tmp, (size_t)got) != 0) { rc = -1; break; }
        }
        close(pfd[0]);
        *out = b.p;
        *out_len = b.n;
    }
    int st = 0;
    for (;;) {
        pid_t w = waitpid(pid, &st, tick ? WNOHANG : 0);
        if (w < 0 && errno == EINTR) continue;
        if (w != 0) break;
        if (tick(userdata)) {
            kill(pid, SIGTERM);
            tick = NULL;   /* wait for it to go */
            rc = QA_RUN_CANCELLED;
            continue;
        }
        struct timespec ts = {0, 50 * 1000000L};
        nanosleep(&ts, NULL);
    }
    if (rc) return rc;
    if (WIFEXITED(st)) return WEXITSTATUS(st);
    /* glibc posix_spawnp reports a missing program as exit status 127 */
    return 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
}

#endif
