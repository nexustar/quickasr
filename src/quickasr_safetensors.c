//go:build !quickasr_system

/*
 * quickasr_safetensors.c - Safetensors reader with multi-shard support
 * Adapted from voxtral-realtime project.
 */

#include "quickasr_safetensors.h"
#include "quickasr_fs.h"
#include "quickasr_gguf.h"
#include "quickasr_log.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

/* ========================================================================
 * Read-only file mapping
 *
 * The file is read through once before it is mapped: from a cold disk, a
 * sequential read is several times faster than faulting the mapping's pages
 * in, and from the page cache it is cheap.
 * ======================================================================== */

#define PREREAD_CHUNK ((size_t)8 << 20)

#ifdef _WIN32
static void *map_file(const char *path, size_t *out_size) {
    wchar_t *w = qa_wide(path);
    if (!w) return NULL;
    HANDLE f = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(w);
    if (f == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER size;
    if (!GetFileSizeEx(f, &size) || size.QuadPart < 8) { CloseHandle(f); return NULL; }
    char *buf = malloc(PREREAD_CHUNK);
    if (buf) {
        DWORD got;
        while (ReadFile(f, buf, (DWORD)PREREAD_CHUNK, &got, NULL) && got > 0) {}
        free(buf);
    }
    HANDLE m = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(f);
    if (!m) return NULL;
    /* The view keeps the mapping alive after its handle is closed */
    void *data = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);
    if (!data) return NULL;
    *out_size = (size_t)size.QuadPart;
    return data;
}

static void unmap_file(void *data, size_t size) {
    (void)size;
    UnmapViewOfFile(data);
}

static void drop_range(void *base, size_t off, size_t n) {
    /* Unlocking pages that are not locked takes them out of the working set */
    VirtualUnlock((char *)base + off, n);
}

static size_t page_size(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
}
#else
#if !defined(__linux__)
#include <pthread.h>
/* madvise does not take clean file pages out of a process here (macOS), but
 * mapping a range of the file afresh over itself does; for that, a mapping
 * keeps its file open. */
#define KEPT_FDS 64
static struct { void *data; int fd; } kept_fd[KEPT_FDS];
static pthread_mutex_t kept_lock = PTHREAD_MUTEX_INITIALIZER;

static void keep_fd(void *data, int fd) {
    pthread_mutex_lock(&kept_lock);
    for (int i = 0; i < KEPT_FDS && fd >= 0; i++)
        if (!kept_fd[i].data) { kept_fd[i].data = data; kept_fd[i].fd = fd; fd = -1; }
    pthread_mutex_unlock(&kept_lock);
    if (fd >= 0) close(fd);
}

static void forget_fd(void *data) {
    pthread_mutex_lock(&kept_lock);
    for (int i = 0; i < KEPT_FDS; i++)
        if (kept_fd[i].data == data) { close(kept_fd[i].fd); kept_fd[i].data = NULL; }
    pthread_mutex_unlock(&kept_lock);
}
#endif

static void *map_file(const char *path, size_t *out_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 8) { close(fd); return NULL; }
    size_t size = (size_t)st.st_size;
    char *buf = malloc(PREREAD_CHUNK);
    if (buf) {
        while (read(fd, buf, PREREAD_CHUNK) > 0) {}
        free(buf);
    }
    void *data = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data == MAP_FAILED) { close(fd); return NULL; }
#ifdef __linux__
    close(fd);
#else
    keep_fd(data, fd);
#endif
    *out_size = size;
    return data;
}

static void unmap_file(void *data, size_t size) {
#ifndef __linux__
    forget_fd(data);
#endif
    munmap(data, size);
}

static void drop_range(void *base, size_t off, size_t n) {
#ifdef __linux__
    madvise((char *)base + off, n, MADV_DONTNEED);
#else
    pthread_mutex_lock(&kept_lock);
    for (int i = 0; i < KEPT_FDS; i++) {
        struct stat st;
        if (kept_fd[i].data != base || fstat(kept_fd[i].fd, &st) != 0 || (size_t)st.st_size < off + n) continue;
        mmap((char *)base + off, n, PROT_READ, MAP_PRIVATE | MAP_FIXED, kept_fd[i].fd, (off_t)off);
        break;
    }
    pthread_mutex_unlock(&kept_lock);
#endif
}

static size_t page_size(void) { return (size_t)sysconf(_SC_PAGESIZE); }
#endif

size_t multi_safetensors_page_size(void) { return page_size(); }

void multi_safetensors_drop(multi_safetensors_t *ms, const void *p, size_t n) {
    for (int i = 0; ms && p && i < ms->num_shards; i++) {
        safetensors_file_t *sf = ms->shards[i];
        const char *base = (const char *)sf->data;
        if (!base || (const char *)p < base) continue;
        size_t off = (size_t)((const char *)p - base);
        if (off > sf->file_size || n > sf->file_size - off) continue;
        size_t pg = page_size(), a = (off + pg - 1) / pg * pg, b = (off + n) / pg * pg;
        if (b > a) drop_range(sf->data, a, b - a);
        return;
    }
}

/* ========================================================================
 * Minimal JSON parser for safetensors header
 * ======================================================================== */

static void skip_whitespace(const char **p) {
    while (**p == ' ' || **p == '\n' || **p == '\r' || **p == '\t') (*p)++;
}

static int parse_string(const char **p, char *out, size_t max_len) {
    skip_whitespace(p);
    if (**p != '"') return -1;
    (*p)++;
    size_t i = 0;
    while (**p && **p != '"' && i < max_len - 1) {
        if (**p == '\\') {
            (*p)++;
            if (**p == 'n') out[i++] = '\n';
            else if (**p == 't') out[i++] = '\t';
            else if (**p == '"') out[i++] = '"';
            else if (**p == '\\') out[i++] = '\\';
            else out[i++] = **p;
        } else {
            out[i++] = **p;
        }
        (*p)++;
    }
    out[i] = '\0';
    if (**p != '"') return -1;
    (*p)++;
    return 0;
}

static int64_t parse_int(const char **p) {
    skip_whitespace(p);
    int64_t val = 0;
    int neg = 0;
    if (**p == '-') { neg = 1; (*p)++; }
    while (**p >= '0' && **p <= '9') {
        val = val * 10 + (**p - '0');
        (*p)++;
    }
    return neg ? -val : val;
}

static safetensor_dtype_t parse_dtype(const char *s) {
    if (strcmp(s, "F32") == 0) return DTYPE_F32;
    if (strcmp(s, "F16") == 0) return DTYPE_F16;
    if (strcmp(s, "BF16") == 0) return DTYPE_BF16;
    if (strcmp(s, "I32") == 0) return DTYPE_I32;
    if (strcmp(s, "I64") == 0) return DTYPE_I64;
    if (strcmp(s, "BOOL") == 0) return DTYPE_BOOL;
    if (strcmp(s, "I8") == 0) return DTYPE_I8;
    return DTYPE_UNKNOWN;
}

static int parse_tensor_entry(const char **p, safetensor_t *t) {
    skip_whitespace(p);
    if (**p != '{') return -1;
    (*p)++;

    t->dtype = DTYPE_UNKNOWN;
    t->ndim = 0;
    t->data_offset = 0;
    t->data_size = 0;

    while (**p && **p != '}') {
        skip_whitespace(p);
        if (**p == ',') { (*p)++; continue; }

        char key[64];
        if (parse_string(p, key, sizeof(key)) != 0) return -1;
        skip_whitespace(p);
        if (**p != ':') return -1;
        (*p)++;
        skip_whitespace(p);

        if (strcmp(key, "dtype") == 0) {
            char dtype_str[32];
            if (parse_string(p, dtype_str, sizeof(dtype_str)) != 0) return -1;
            t->dtype = parse_dtype(dtype_str);
        } else if (strcmp(key, "shape") == 0) {
            if (**p != '[') return -1;
            (*p)++;
            t->ndim = 0;
            while (**p && **p != ']' && t->ndim < 8) {
                skip_whitespace(p);
                if (**p == ',') { (*p)++; continue; }
                t->shape[t->ndim++] = parse_int(p);
            }
            if (**p == ']') (*p)++;
        } else if (strcmp(key, "data_offsets") == 0) {
            if (**p != '[') return -1;
            (*p)++;
            skip_whitespace(p);
            size_t start = (size_t)parse_int(p);
            skip_whitespace(p);
            if (**p == ',') (*p)++;
            skip_whitespace(p);
            size_t end = (size_t)parse_int(p);
            t->data_offset = start;
            t->data_size = end - start;
            skip_whitespace(p);
            if (**p == ']') (*p)++;
        } else {
            /* Skip unknown value */
            if (**p == '"') {
                (*p)++;
                while (**p && **p != '"') {
                    if (**p == '\\') (*p)++;
                    if (**p) (*p)++;
                }
                if (**p == '"') (*p)++;
            } else if (**p == '[') {
                int depth = 1; (*p)++;
                while (**p && depth > 0) {
                    if (**p == '[') depth++;
                    else if (**p == ']') depth--;
                    (*p)++;
                }
            } else if (**p == '{') {
                int depth = 1; (*p)++;
                while (**p && depth > 0) {
                    if (**p == '{') depth++;
                    else if (**p == '}') depth--;
                    (*p)++;
                }
            } else {
                while (**p && **p != ',' && **p != '}') (*p)++;
            }
        }
    }
    if (**p == '}') (*p)++;
    return 0;
}

static int parse_header(safetensors_file_t *sf) {
    const char *p = sf->header_json;
    skip_whitespace(&p);
    if (*p != '{') return -1;
    p++;

    sf->num_tensors = 0;

    while (*p && *p != '}' && sf->num_tensors < SAFETENSORS_MAX_TENSORS) {
        skip_whitespace(&p);
        if (*p == ',') { p++; continue; }
        if (*p == '}') break;

        char name[256];
        if (parse_string(&p, name, sizeof(name)) != 0) return -1;
        skip_whitespace(&p);
        if (*p != ':') return -1;
        p++;

        if (strcmp(name, "__metadata__") == 0) {
            skip_whitespace(&p);
            if (*p == '{') {
                int depth = 1; p++;
                while (*p && depth > 0) {
                    if (*p == '{') depth++;
                    else if (*p == '}') depth--;
                    p++;
                }
            }
            continue;
        }

        safetensor_t *t = &sf->tensors[sf->num_tensors];
        snprintf(t->name, sizeof(t->name), "%s", name);
        if (parse_tensor_entry(&p, t) != 0) return -1;
        sf->num_tensors++;
    }
    return 0;
}

/* ========================================================================
 * Single file operations
 * ======================================================================== */

safetensors_file_t *safetensors_open(const char *path) {
    size_t file_size = 0;
    void *data = map_file(path, &file_size);
    if (!data) return NULL;

    uint64_t header_size = 0;
    memcpy(&header_size, data, 8);
    if (header_size > file_size - 8) { unmap_file(data, file_size); return NULL; }

    safetensors_file_t *sf = calloc(1, sizeof(safetensors_file_t));
    if (!sf) { unmap_file(data, file_size); return NULL; }

    sf->path = strdup(path);
    sf->data = data;
    sf->file_size = file_size;
    sf->header_size = (size_t)header_size;

    sf->header_json = malloc(header_size + 1);
    if (!sf->header_json) { safetensors_close(sf); return NULL; }
    memcpy(sf->header_json, (char *)data + 8, header_size);
    sf->header_json[header_size] = '\0';

    if (parse_header(sf) != 0) { safetensors_close(sf); return NULL; }

    return sf;
}

void safetensors_close(safetensors_file_t *sf) {
    if (!sf) return;
    if (sf->data) unmap_file(sf->data, sf->file_size);
    free(sf->path);
    free(sf->header_json);
    free(sf);
}

void *qa_map_file(const char *path, size_t *out_size) { return map_file(path, out_size); }
void qa_unmap_file(void *data, size_t size) { unmap_file(data, size); }

const void *safetensors_data(const safetensors_file_t *sf, const safetensor_t *t) {
    if (t->ptr) return t->ptr;
    return (const char *)sf->data + 8 + sf->header_size + t->data_offset;
}

int64_t safetensor_numel(const safetensor_t *t) {
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->shape[i];
    return n;
}

static float bf16_to_f32(uint16_t bf16) {
    uint32_t f32 = ((uint32_t)bf16) << 16;
    float result;
    memcpy(&result, &f32, sizeof(float));
    return result;
}

float *safetensors_get_f32(const safetensors_file_t *sf, const safetensor_t *t) {
    int64_t n = safetensor_numel(t);
    if (n <= 0) return NULL;

    float *out = malloc(n * sizeof(float));
    if (!out) return NULL;

    const void *data = safetensors_data(sf, t);

    switch (t->dtype) {
        case DTYPE_F32:
            memcpy(out, data, n * sizeof(float));
            break;
        case DTYPE_BF16: {
            const uint16_t *src = (const uint16_t *)data;
            for (int64_t i = 0; i < n; i++) out[i] = bf16_to_f32(src[i]);
            break;
        }
        case DTYPE_F16: {
            const uint16_t *src = (const uint16_t *)data;
            for (int64_t i = 0; i < n; i++) out[i] = qa_f16_to_f32(src[i]);
            break;
        }
        case DTYPE_Q8_0: {
            const uint8_t *b = (const uint8_t *)data;
            for (int64_t i = 0; i < n; i += 32, b += 34) {
                uint16_t d16; memcpy(&d16, b, 2);
                float d = qa_f16_to_f32(d16);
                for (int j = 0; j < 32 && i + j < n; j++) out[i + j] = d * (float)(int8_t)b[2 + j];
            }
            break;
        }
        default:
            free(out);
            return NULL;
    }
    return out;
}

int safetensor_is_bf16(const safetensor_t *t) {
    return t && t->dtype == DTYPE_BF16;
}

uint16_t *safetensors_get_bf16_direct(const safetensors_file_t *sf, const safetensor_t *t) {
    if (!sf || !t) return NULL;
    if (t->dtype == DTYPE_BF16) return (uint16_t *)safetensors_data(sf, t);
    /* GGUF: a loader that wants bf16 gets the tensor converted once; the
     * converted copy replaces the tensor's data from then on */
    if (!sf->owner || (t->dtype != DTYPE_F32 && t->dtype != DTYPE_F16 && t->dtype != DTYPE_Q8_0))
        return NULL;
    float *f = safetensors_get_f32(sf, t);
    if (!f) return NULL;
    size_t n = (size_t)safetensor_numel(t);
    uint16_t *b = (uint16_t *)qa_gguf_alloc(sf->owner, n * 2);
    if (b) {
        for (size_t i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, &f[i], 4);
            b[i] = (u & 0x7fffffff) > 0x7f800000 ? (uint16_t)((u >> 16) | 0x40)
                                                  : (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
        }
        safetensor_t *m = (safetensor_t *)t;
        m->dtype = DTYPE_BF16;
        m->ptr = b;
        m->data_size = n * 2;
    }
    free(f);
    return b;
}

int qa_load_w(multi_safetensors_t *ms, const char *name, int out, int in, qwen_w_t *w,
              const char *what) {
    memset(w, 0, sizeof(*w));
    w->out = out;
    w->in = in;
    safetensors_file_t *sf = NULL;
    const safetensor_t *t = multi_safetensors_find(ms, name, &sf);
    if (!t) {
        qa_log("%s: weight not found: %s\n", what, name);
        return -1;
    }
    if (safetensor_numel(t) != (int64_t)out * in) {
        qa_log("%s: %s has the wrong size\n", what, name);
        return -1;
    }
    if (t->dtype == DTYPE_Q8_0) {
        w->q.blk = (const uint8_t *)safetensors_data(sf, t);
        w->q.rows = out;
        w->q.cols = in;
        return 0;
    }
    w->h = safetensors_get_bf16_direct(sf, t);
    if (!w->h) {
        qa_log("%s: %s is not bf16\n", what, name);
        return -1;
    }
    return 0;
}

void safetensor_print(const safetensor_t *t) {
    const char *dtype_names[] = {"F32", "F16", "BF16", "I32", "I64", "BOOL", "I8"};
    const char *dtype_name = t->dtype >= 0 && t->dtype <= 6 ?
                             dtype_names[t->dtype] : "UNKNOWN";
    printf("%s: dtype=%s, shape=[", t->name, dtype_name);
    for (int i = 0; i < t->ndim; i++) {
        printf("%ld%s", (long)t->shape[i], i < t->ndim - 1 ? ", " : "");
    }
    printf("]\n");
}

void safetensors_print_all(const safetensors_file_t *sf) {
    printf("File: %s (%d tensors)\n", sf->path, sf->num_tensors);
    for (int i = 0; i < sf->num_tensors; i++) safetensor_print(&sf->tensors[i]);
}

/* ========================================================================
 * Multi-shard operations
 * ======================================================================== */

multi_safetensors_t *multi_safetensors_open(const char *model_dir) {
    multi_safetensors_t *ms = calloc(1, sizeof(multi_safetensors_t));
    if (!ms) return NULL;

    /* a GGUF model (llama.cpp layout): its tensors under the original names */
    int g = qa_gguf_open(model_dir, ms);
    if (g == 0) return ms;
    if (g < 0) { multi_safetensors_close(ms); return NULL; }

    char path[4096];

    /* Try single file first */
    snprintf(path, sizeof(path), "%s/model.safetensors", model_dir);
    safetensors_file_t *sf = safetensors_open(path);
    if (sf) {
        ms->shards[0] = sf;
        ms->num_shards = 1;
        return ms;
    }

    /* Try multi-shard: model-00001-of-NNNNN.safetensors */
    for (int i = 1; i <= SAFETENSORS_MAX_SHARDS; i++) {
        snprintf(path, sizeof(path), "%s/model-%05d-of-%05d.safetensors",
                 model_dir, i, i); /* placeholder - need to detect count */
        /* We don't know the total count yet, try common patterns */
        break;
    }

    /* Scan directory for shard files */
    qa_dir_t *dir = qa_opendir(model_dir);
    if (!dir) { free(ms); return NULL; }

    const char *entry;
    char shard_names[SAFETENSORS_MAX_SHARDS][256];
    int n_shards = 0;

    while ((entry = qa_readdir(dir)) != NULL && n_shards < SAFETENSORS_MAX_SHARDS) {
        if (strncmp(entry, "model-", 6) == 0 &&
            strstr(entry, ".safetensors") != NULL) {
            snprintf(shard_names[n_shards], sizeof(shard_names[n_shards]),
                     "%s", entry);
            n_shards++;
        }
    }
    qa_closedir(dir);

    if (n_shards == 0) {
        qa_log("multi_safetensors_open: no safetensors files in %s\n", model_dir);
        free(ms);
        return NULL;
    }

    /* Sort shard names to ensure consistent ordering */
    qsort(shard_names, n_shards, 256, (int(*)(const void*,const void*))strcmp);

    /* Open each shard */
    for (int i = 0; i < n_shards; i++) {
        snprintf(path, sizeof(path), "%s/%s", model_dir, shard_names[i]);
        ms->shards[i] = safetensors_open(path);
        if (!ms->shards[i]) {
            qa_log("multi_safetensors_open: failed to open %s\n", path);
            multi_safetensors_close(ms);
            return NULL;
        }
    }
    ms->num_shards = n_shards;
    return ms;
}

void multi_safetensors_close(multi_safetensors_t *ms) {
    if (!ms) return;
    for (int i = 0; i < ms->num_shards; i++) {
        safetensors_close(ms->shards[i]);
    }
    qa_gguf_free(ms->gguf);
    free(ms);
}

const safetensor_t *multi_safetensors_find(const multi_safetensors_t *ms,
                                            const char *name,
                                            safetensors_file_t **out_sf) {
    for (int s = 0; s < ms->num_shards; s++) {
        safetensors_file_t *sf = ms->shards[s];
        for (int i = 0; i < sf->num_tensors; i++) {
            if (strcmp(sf->tensors[i].name, name) == 0) {
                if (out_sf) *out_sf = sf;
                return &sf->tensors[i];
            }
        }
    }
    return NULL;
}
