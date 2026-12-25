/*
 * quickasr_gguf.h - GGUF models in the llama.cpp layout (a model and an mmproj file)
 *
 * The tensors are shown to the loaders under the names of the original
 * safetensors, and the files they read (config.json, the tokenizers) are rebuilt
 * from the GGUF metadata. Layout notes in MODEL.md.
 */
#ifndef QUICKASR_GGUF_H
#define QUICKASR_GGUF_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "qwen_asr_safetensors.h"
#include "qwen_asr_kernels.h"

/* Open the model and the mmproj of model_dir as the shards of ms. model_dir is a
 * directory, where the largest files quickasr can use are taken, or the .gguf
 * file of the model. 1: no .gguf there, 0: opened, -1: error (logged). */
int qa_gguf_open(const char *model_dir, multi_safetensors_t *ms);
/* The mmproj file to use (NULL: $QUICKASR_MMPROJ, else the one beside the model). */
void qa_gguf_set_mmproj(const char *path);
void qa_gguf_free(void *owner);
/* a zeroed buffer freed with the owner; NULL on failure */
void *qa_gguf_alloc(void *owner, size_t bytes);

/* model_dir/rel read whole, or for a GGUF model the file rebuilt from its
 * metadata; NULL if neither. NUL-terminated, the caller frees. */
char *qa_model_text(const char *model_dir, const char *rel, size_t *len);

#define qa_f16_to_f32 qwen_f16_to_f32

#endif
