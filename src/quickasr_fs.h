/*
 * quickasr_fs.h - files and environment variables, with UTF-8 names everywhere
 *
 * On Windows the C runtime takes narrow paths in the ANSI code page and keeps its
 * own copy of the environment, which a host's changes (Node, Go, Rust) do not
 * reach: these use the wide calls there, and the process's environment.
 */
#ifndef QUICKASR_FS_H
#define QUICKASR_FS_H

#include <stdio.h>
#include <sys/stat.h>

#ifdef _WIN32

#include <wchar.h>

typedef struct __stat64 qa_stat_t;
typedef struct qa_dir qa_dir_t;

/* malloc'd UTF-16 copy; text that is not UTF-8 is taken as ANSI. NULL: no memory. */
wchar_t *qa_wide(const char *s);
FILE *qa_fopen(const char *path, const char *mode);
int qa_open(const char *path, int flags, int mode);
int qa_stat(const char *path, qa_stat_t *st);
int qa_mkdir(const char *path);
int qa_rename(const char *from, const char *to);
int qa_remove(const char *path);
qa_dir_t *qa_opendir(const char *path);
const char *qa_readdir(qa_dir_t *d);     /* the next name, valid until the next call; NULL: no more */
void qa_closedir(qa_dir_t *d);
/* Valid until the thread's 4th next call. */
const char *qa_getenv(const char *name);

#else

#include <dirent.h>
#include <stdlib.h>

typedef struct stat qa_stat_t;
typedef DIR qa_dir_t;
#define qa_fopen fopen
#define qa_open open
#define qa_stat stat
#define qa_mkdir(path) mkdir((path), 0755)
#define qa_rename rename
#define qa_remove remove
#define qa_opendir opendir
#define qa_closedir closedir
#define qa_getenv getenv
static inline const char *qa_readdir(DIR *d) {
    struct dirent *e = readdir(d);
    return e ? e->d_name : NULL;
}

#endif
#endif
