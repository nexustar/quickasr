/*
 * qwen_asr_safetensors.h - Safetensors file format reader (multi-shard support)
 * Adapted from voxtral-realtime project.
 */

#ifndef QWEN_ASR_SAFETENSORS_H
#define QWEN_ASR_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>
#include "qwen_asr_kernels.h"

#define SAFETENSORS_MAX_TENSORS 4096
#define SAFETENSORS_MAX_SHARDS 8

typedef enum {
    DTYPE_F32 = 0,
    DTYPE_F16 = 1,
    DTYPE_BF16 = 2,
    DTYPE_I32 = 3,
    DTYPE_I64 = 4,
    DTYPE_BOOL = 5,
    DTYPE_I8 = 6,
    DTYPE_Q8_0 = 7,      /* ggml Q8_0 blocks (GGUF): per 32 weights an f16 scale and 32 int8 */
    DTYPE_UNKNOWN = -1
} safetensor_dtype_t;

typedef struct {
    char name[256];
    safetensor_dtype_t dtype;
    int ndim;
    int64_t shape[8];
    size_t data_offset;
    size_t data_size;
    const void *ptr;     /* the data itself when set (GGUF), else at data_offset */
} safetensor_t;

typedef struct {
    char *path;
    void *data;
    size_t file_size;
    size_t header_size;
    char *header_json;
    void *owner;         /* GGUF: owns the buffers of tensors converted on demand */
    int num_tensors;
    safetensor_t tensors[SAFETENSORS_MAX_TENSORS];
} safetensors_file_t;

/* Multi-shard wrapper: opens all shard files and provides unified tensor lookup */
typedef struct {
    safetensors_file_t *shards[SAFETENSORS_MAX_SHARDS];
    int num_shards;
    void *gguf;          /* buffers a GGUF model needs besides its mapped files */
} multi_safetensors_t;

/* A weight matrix [out, in] for the qwen_w_* kernels: Q8_0 (GGUF) as it is,
 * anything else as bf16. 0 on success; logs as "<what>: ..." otherwise. */
int qa_load_w(multi_safetensors_t *ms, const char *name, int out, int in, qwen_w_t *w,
              const char *what);

/* Map a whole file read-only; NULL on failure */
void *qa_map_file(const char *path, size_t *out_size);
void qa_unmap_file(void *data, size_t size);

/* Open a single safetensors file (memory-mapped) */
safetensors_file_t *safetensors_open(const char *path);
void safetensors_close(safetensors_file_t *sf);

/* Open model from directory (auto-detects single file or multi-shard) */
multi_safetensors_t *multi_safetensors_open(const char *model_dir);
void multi_safetensors_close(multi_safetensors_t *ms);

/* Bytes [p, p + n) of a mapped model file are no longer needed in memory (the
 * GPU has its own copy): let the OS take the whole pages among them out of the
 * process. They are read from the file again if touched. Anything outside the
 * mapped files is left alone. */
void multi_safetensors_drop(multi_safetensors_t *ms, const void *p, size_t n);
size_t multi_safetensors_page_size(void);

/* Find a tensor by name across all shards */
const safetensor_t *multi_safetensors_find(const multi_safetensors_t *ms,
                                            const char *name,
                                            safetensors_file_t **out_sf);

/* Get raw pointer to tensor data (within mmap'd region) */
const void *safetensors_data(const safetensors_file_t *sf, const safetensor_t *t);

/* Get tensor data as float32 (allocates, caller must free) */
float *safetensors_get_f32(const safetensors_file_t *sf, const safetensor_t *t);

/* Get direct pointer to bf16 data in mmap'd region (no copy) */
uint16_t *safetensors_get_bf16_direct(const safetensors_file_t *sf, const safetensor_t *t);

int safetensor_is_bf16(const safetensor_t *t);
int64_t safetensor_numel(const safetensor_t *t);
void safetensor_print(const safetensor_t *t);
void safetensors_print_all(const safetensors_file_t *sf);

#endif /* QWEN_ASR_SAFETENSORS_H */
