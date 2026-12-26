//go:build !quickasr_system

/*
 * quickasr_fs.c - the Windows side of quickasr_fs.h
 */

#include "quickasr_fs.h"

#ifdef _WIN32

#include <dirent.h>
#include <direct.h>
#include <errno.h>
#include <io.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

wchar_t *qa_wide(const char *s) {
    UINT cp = CP_UTF8;
    int n = MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    if (n <= 0) n = MultiByteToWideChar(cp = CP_ACP, 0, s, -1, NULL, 0);
    wchar_t *w = n > 0 ? (wchar_t *)malloc((size_t)n * sizeof(wchar_t)) : NULL;
    if (w) MultiByteToWideChar(cp, 0, s, -1, w, n);
    else errno = ENOMEM;
    return w;
}

FILE *qa_fopen(const char *path, const char *mode) {
    wchar_t *w = qa_wide(path), *m = qa_wide(mode);
    FILE *f = w && m ? _wfopen(w, m) : NULL;
    int e = errno;
    free(w);
    free(m);
    errno = e;
    return f;
}

/* f(the wide path), keeping errno over the free */
#define WITH_WIDE(type, path, call)     \
    wchar_t *w = qa_wide(path);         \
    if (!w) return (type)-1;            \
    type rc = (call);                   \
    int e = errno;                      \
    free(w);                            \
    errno = e;                          \
    return rc

int qa_open(const char *path, int flags, int mode) { WITH_WIDE(int, path, _wopen(w, flags, mode)); }
int qa_mkdir(const char *path) { WITH_WIDE(int, path, _wmkdir(w)); }
int qa_remove(const char *path) { WITH_WIDE(int, path, _wremove(w)); }

static int wide_stat(wchar_t *w, qa_stat_t *st) {
    /* "dir/" is not found, "C:/" is needed */
    for (size_t n = wcslen(w); n > 1 && (w[n - 1] == L'/' || w[n - 1] == L'\\') && w[n - 2] != L':'; n--)
        w[n - 1] = L'\0';
    return _wstat64(w, st);
}

int qa_stat(const char *path, qa_stat_t *st) { WITH_WIDE(int, path, wide_stat(w, st)); }

int qa_rename(const char *from, const char *to) {
    wchar_t *t = qa_wide(to), *f = qa_wide(from);
    int rc = t && f ? _wrename(f, t) : -1;
    int e = errno;
    free(t);
    free(f);
    errno = e;
    return rc;
}

struct qa_dir {
    _WDIR *d;
    char name[4 * 260];
};

qa_dir_t *qa_opendir(const char *path) {
    wchar_t *w = qa_wide(path);
    qa_dir_t *d = (qa_dir_t *)calloc(1, sizeof(*d));
    if (w && d) d->d = _wopendir(w);
    free(w);
    if (d && !d->d) {
        free(d);
        d = NULL;
    }
    return d;
}

const char *qa_readdir(qa_dir_t *d) {
    struct _wdirent *e = _wreaddir(d->d);
    if (!e) return NULL;
    if (WideCharToMultiByte(CP_UTF8, 0, e->d_name, -1, d->name, sizeof(d->name), NULL, NULL) <= 0) d->name[0] = '\0';
    return d->name;
}

void qa_closedir(qa_dir_t *d) {
    _wclosedir(d->d);
    free(d);
}

const char *qa_getenv(const char *name) {
    static _Thread_local char bufs[4][4096];
    static _Thread_local unsigned turn;
    wchar_t wname[128], value[4096];
    if (MultiByteToWideChar(CP_UTF8, 0, name, -1, wname, 128) <= 0) return NULL;
    SetLastError(0);
    DWORD n = GetEnvironmentVariableW(wname, value, 4096);
    if (n >= 4096 || (n == 0 && GetLastError() != 0)) return NULL;
    if (n == 0) value[0] = L'\0';
    char *b = bufs[turn++ % 4];
    return WideCharToMultiByte(CP_UTF8, 0, value, -1, b, sizeof(bufs[0]), NULL, NULL) > 0 ? b : NULL;
}

#endif
