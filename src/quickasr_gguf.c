//go:build !quickasr_system

/*
 * quickasr_gguf.c - GGUF models in the llama.cpp layout
 *
 * A model is two files, as llama.cpp converts them: the text model (the
 * decoder) and the mmproj (the audio encoder). Their tensors become shards of
 * a multi_safetensors_t under the original names, so the loaders do not
 * change; F32, F16, BF16 and Q8_0 tensors are supported. The files the
 * loaders read besides the weights (config.json, tokenizers) are rebuilt from
 * the metadata by qa_model_text().
 *
 * A directory may hold several of each (a whole repository with every
 * precision): the largest usable model is taken, with the largest mmproj that
 * fits it. A .gguf path names the model itself, and qa_gguf_set_mmproj() or
 * QUICKASR_MMPROJ the mmproj.
 */

#include "quickasr_gguf.h"
#include "quickasr_fs.h"
#include "quickasr_log.h"
#include "qwen_asr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* ======================================================================== *
 * GGUF reader
 * ======================================================================== */

enum { G_U8, G_I8, G_U16, G_I16, G_U32, G_I32, G_F32, G_BOOL, G_STR, G_ARR, G_U64, G_I64, G_F64 };
enum { GT_F32 = 0, GT_F16 = 1, GT_Q8_0 = 8, GT_BF16 = 30 };

typedef struct {
    const char *key;
    uint64_t klen;
    uint32_t type;
    const uint8_t *val;
} gkv_t;

typedef struct {
    const char *name;
    uint64_t nlen;
    uint32_t ndim;
    uint64_t ne[4];
    uint32_t type;
    uint64_t off;
} gti_t;

typedef struct {
    char *path;
    uint8_t *base;
    size_t size;
    uint64_t nkv, nt;
    gkv_t *kv;
    gti_t *ti;
    size_t data;          /* start of the tensor data */
    int mmproj;
} gfile_t;

static const int g_size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

/* the end of a value of type t at p, or NULL if it runs past end */
static const uint8_t *g_skip(uint32_t t, const uint8_t *p, const uint8_t *end) {
    if (!p || t > G_F64) return NULL;
    if (t == G_STR) {
        uint64_t n;
        if (end - p < 8) return NULL;
        memcpy(&n, p, 8);
        p += 8;
        return (uint64_t)(end - p) < n ? NULL : p + n;
    }
    if (t == G_ARR) {
        uint32_t at;
        uint64_t n;
        if (end - p < 12) return NULL;
        memcpy(&at, p, 4);
        memcpy(&n, p + 4, 8);
        p += 12;
        if (at == G_STR || at == G_ARR) {
            for (uint64_t i = 0; i < n && p; i++) p = g_skip(at, p, end);
            return p;
        }
        if (at > G_F64 || (uint64_t)(end - p) / (uint64_t)g_size[at] < n) return NULL;
        return p + n * (uint64_t)g_size[at];
    }
    return end - p < g_size[t] ? NULL : p + g_size[t];
}

static void g_close(gfile_t *g) {
    if (!g) return;
    if (g->base) qa_unmap_file(g->base, g->size);
    free(g->path);
    free(g->kv);
    free(g->ti);
    free(g);
}

static const gkv_t *g_find(const gfile_t *g, const char *key) {
    size_t n = strlen(key);
    for (uint64_t i = 0; i < g->nkv; i++)
        if (g->kv[i].klen == n && memcmp(g->kv[i].key, key, n) == 0) return &g->kv[i];
    return NULL;
}

/* a string value (not NUL-terminated); 0 if found */
static int g_str(const gfile_t *g, const char *key, const char **s, size_t *len) {
    const gkv_t *kv = g_find(g, key);
    if (!kv || kv->type != G_STR) return -1;
    uint64_t n;
    memcpy(&n, kv->val, 8);
    *s = (const char *)kv->val + 8;
    *len = (size_t)n;
    return 0;
}

static int g_str_is(const gfile_t *g, const char *key, const char *want) {
    const char *s;
    size_t n;
    return g_str(g, key, &s, &n) == 0 && n == strlen(want) && memcmp(s, want, n) == 0;
}

static double g_scalar(uint32_t t, const uint8_t *p) {
    switch (t) {
    case G_U8: return *p;
    case G_I8: return (int8_t)*p;
    case G_BOOL: return *p != 0;
    case G_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
    case G_I16: { int16_t v; memcpy(&v, p, 2); return v; }
    case G_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
    case G_I32: { int32_t v; memcpy(&v, p, 4); return v; }
    case G_F32: { float v; memcpy(&v, p, 4); return v; }
    case G_U64: { uint64_t v; memcpy(&v, p, 8); return (double)v; }
    case G_I64: { int64_t v; memcpy(&v, p, 8); return (double)v; }
    case G_F64: { double v; memcpy(&v, p, 8); return v; }
    }
    return 0;
}

static double g_num(const gfile_t *g, const char *key, double def) {
    const gkv_t *kv = g_find(g, key);
    if (!kv || kv->type == G_STR || kv->type == G_ARR) return def;
    return g_scalar(kv->type, kv->val);
}

/* an array value: element type, count and the first element; 0 if found */
static int g_arr(const gfile_t *g, const char *key, uint32_t *at, uint64_t *n, const uint8_t **p) {
    const gkv_t *kv = g_find(g, key);
    if (!kv || kv->type != G_ARR) return -1;
    memcpy(at, kv->val, 4);
    memcpy(n, kv->val + 4, 8);
    *p = kv->val + 12;
    return 0;
}

/* the next string of a string array */
static const char *g_next_str(const uint8_t **p, size_t *len) {
    uint64_t n;
    memcpy(&n, *p, 8);
    const char *s = (const char *)*p + 8;
    *p += 8 + n;
    *len = (size_t)n;
    return s;
}

static const gti_t *g_tensor(const gfile_t *g, const char *name) {
    size_t n = strlen(name);
    for (uint64_t i = 0; i < g->nt; i++)
        if (g->ti[i].nlen == n && memcmp(g->ti[i].name, name, n) == 0) return &g->ti[i];
    return NULL;
}

static gfile_t *g_open(const char *path) {
    gfile_t *g = (gfile_t *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->path = strdup(path);
    g->base = (uint8_t *)qa_map_file(path, &g->size);
    if (!g->base || g->size < 24 || memcmp(g->base, "GGUF", 4) != 0) goto bad;
    uint32_t ver;
    memcpy(&ver, g->base + 4, 4);
    if (ver < 2 || ver > 3) goto bad;
    memcpy(&g->nt, g->base + 8, 8);
    memcpy(&g->nkv, g->base + 16, 8);
    const uint8_t *p = g->base + 24, *end = g->base + g->size;
    if (g->nkv > 1u << 20 || g->nt > 1u << 20) goto bad;
    g->kv = (gkv_t *)calloc(g->nkv ? g->nkv : 1, sizeof(gkv_t));
    g->ti = (gti_t *)calloc(g->nt ? g->nt : 1, sizeof(gti_t));
    if (!g->kv || !g->ti) goto bad;
    for (uint64_t i = 0; i < g->nkv; i++) {
        gkv_t *kv = &g->kv[i];
        const uint8_t *q = g_skip(G_STR, p, end);
        if (!q || end - q < 4) goto bad;
        memcpy(&kv->klen, p, 8);
        kv->key = (const char *)p + 8;
        memcpy(&kv->type, q, 4);
        kv->val = q + 4;
        p = g_skip(kv->type, kv->val, end);
        if (!p) goto bad;
    }
    for (uint64_t i = 0; i < g->nt; i++) {
        gti_t *t = &g->ti[i];
        const uint8_t *q = g_skip(G_STR, p, end);
        if (!q || end - q < 4) goto bad;
        memcpy(&t->nlen, p, 8);
        t->name = (const char *)p + 8;
        memcpy(&t->ndim, q, 4);
        q += 4;
        if (t->ndim < 1 || t->ndim > 4 || (size_t)(end - q) < t->ndim * 8 + 12) goto bad;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->ndim; d++, q += 8) {
            memcpy(&t->ne[d], q, 8);
            if (t->ne[d] < 1 || t->ne[d] > (1u << 30)) goto bad;
        }
        memcpy(&t->type, q, 4);
        memcpy(&t->off, q + 4, 8);
        p = q + 12;
    }
    size_t align = (size_t)g_num(g, "general.alignment", 32);
    if (align == 0) align = 32;
    g->data = ((size_t)(p - g->base) + align - 1) / align * align;
    if (g->data > g->size) goto bad;
    g->mmproj = g_str_is(g, "general.type", "mmproj") || g_str_is(g, "general.architecture", "clip");
    return g;
bad:
    qa_log("gguf: cannot read %s\n", path);
    g_close(g);
    return NULL;
}

/* ======================================================================== *
 * The model pair in a directory
 * ======================================================================== */

enum { FAM_NONE, FAM_QWEN, FAM_COHERE };

typedef struct {
    gfile_t *text, *mm;
    int fam;
} gpair_t;

static void pair_close(gpair_t *gp) {
    g_close(gp->text);
    g_close(gp->mm);
    gp->text = gp->mm = NULL;
}

static char g_mmproj[4096];

void qa_gguf_set_mmproj(const char *path) {
    snprintf(g_mmproj, sizeof(g_mmproj), "%s", path ? path : "");
}

static int is_gguf_file(const char *p) {
    size_t n = strlen(p);
    qa_stat_t st;
    return n > 5 && strcmp(p + n - 5, ".gguf") == 0 && qa_stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static int g_family(const gfile_t *g) {
    if (g_str_is(g, "general.architecture", "qwen3vl")) return FAM_QWEN;
    if (g_str_is(g, "general.architecture", "cohere_asr_v2")) return FAM_COHERE;
    return FAM_NONE;
}

/* Why quickasr cannot use the file as a model or an mmproj, NULL if it can. */
static const char *g_unusable(const gfile_t *g, char *buf, size_t cap) {
    static const struct { uint32_t t; const char *name; } names[] = {
        {2, "Q4_0"}, {3, "Q4_1"}, {6, "Q5_0"}, {7, "Q5_1"}, {9, "Q8_1"}, {10, "Q2_K"},
        {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"}, {15, "Q8_K"}};
    const char *type;
    size_t len;
    if (g_num(g, "split.count", 0) > 1) return "is one part of a split model";
    if (!g->mmproj && g_str(g, "general.type", &type, &len) == 0 &&
        !(len == 5 && memcmp(type, "model", 5) == 0)) {
        snprintf(buf, cap, "is not a model (general.type %.*s)", (int)len, type);
        return buf;
    }
    if (g->nt == 0) return "has no weights";
    for (uint64_t i = 0; i < g->nt; i++) {
        uint32_t t = g->ti[i].type;
        if (t == GT_F32 || t == GT_F16 || t == GT_BF16 || t == GT_Q8_0) continue;
        const char *name = NULL;
        for (size_t k = 0; k < sizeof(names) / sizeof(names[0]); k++)
            if (names[k].t == t) name = names[k].name;
        if (name) snprintf(buf, cap, "has %s weights (F32, F16, BF16 and Q8_0 are read)", name);
        else snprintf(buf, cap, "has weights of type %u (F32, F16, BF16 and Q8_0 are read)", t);
        return buf;
    }
    if (!g->mmproj && g_family(g) == FAM_NONE) return "is not a Qwen3-ASR or Cohere Transcribe model";
    return NULL;
}

/* Whether mm is the audio encoder of the model text. */
static int g_fits(const gfile_t *text, const gfile_t *mm) {
    int fam = g_family(text);
    double dim = g_num(text, fam == FAM_QWEN ? "qwen3vl.embedding_length" : "cohere_asr_v2.embedding_length", 0);
    double proj = g_num(mm, "clip.audio.projection_dim", 0);
    if (dim > 0 && proj > 0 && dim != proj) return 0;
    const char *other = fam == FAM_QWEN ? "cohere_asr_v2" : "qwen3a";
    return !g_str_is(mm, "clip.projector_type", other) && !g_str_is(mm, "clip.audio.projector_type", other);
}

#define PAIR_MAX_FILES 64

typedef struct {
    gfile_t *g;
    char path[4096];
    char why[96];       /* "": usable */
} gcand_t;

static int cand_order(const void *a, const void *b) {
    const gcand_t *x = (const gcand_t *)a, *y = (const gcand_t *)b;
    size_t sx = x->g ? x->g->size : 0, sy = y->g ? y->g->size : 0;
    if (sx != sy) return sx > sy ? -1 : 1;      /* the largest first */
    return strcmp(x->path, y->path);
}

static void cand_open(gcand_t *c, const char *path) {
    memset(c, 0, sizeof(*c));
    snprintf(c->path, sizeof(c->path), "%s", path);
    c->g = g_open(path);
    char buf[96];
    const char *why = c->g ? g_unusable(c->g, buf, sizeof(buf)) : "cannot be read";
    if (why) snprintf(c->why, sizeof(c->why), "%s", why);
}

/* The model and its mmproj for spec, a directory or a .gguf model file.
 * 1: no GGUF model there, 0: opened, -1: error (logged). With notes, the
 * files passed over are logged too. */
static int pair_open(const char *spec, gpair_t *gp, int notes) {
    memset(gp, 0, sizeof(*gp));
    char dir[4096];
    const char *model = NULL;   /* the file name of a model given by path */
    if (is_gguf_file(spec)) {
        snprintf(dir, sizeof(dir), "%s", spec);
        char *cut = strrchr(dir, '/');
#ifdef _WIN32
        char *cut2 = strrchr(dir, '\\');
        if (cut2 && (!cut || cut2 > cut)) cut = cut2;
#endif
        if (cut) { model = spec + (cut - dir) + 1; *cut = '\0'; }
        else { model = spec; snprintf(dir, sizeof(dir), "."); }
    } else {
        snprintf(dir, sizeof(dir), "%s", spec);
    }
    const char *mm_path = g_mmproj[0] ? g_mmproj : qa_getenv("QUICKASR_MMPROJ");
    if (mm_path && !*mm_path) mm_path = NULL;

    qa_dir_t *d = qa_opendir(dir);
    if (!d) return 1;
    gcand_t *c = (gcand_t *)calloc(PAIR_MAX_FILES + 1, sizeof(gcand_t));
    if (!c) { qa_closedir(d); return -1; }
    int n = 0;
    const char *e;
    while ((e = qa_readdir(d)) != NULL && n < PAIR_MAX_FILES) {
        size_t len = strlen(e);
        if (e[0] == '.' || len < 6 || strcmp(e + len - 5, ".gguf") != 0) continue;
        if (model && strcmp(e, model) != 0 && mm_path) continue;   /* both are given */
        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", dir, e);
        cand_open(&c[n], path);
        if (mm_path && c[n].g && c[n].g->mmproj) { g_close(c[n].g); continue; }   /* that one alone */
        if (model && strcmp(e, model) == 0) {
            if (c[n].g && c[n].g->mmproj && !c[n].why[0])
                snprintf(c[n].why, sizeof(c[n].why), "is an mmproj file, not the model");
        } else if (model && c[n].g && !c[n].g->mmproj && !c[n].why[0]) {
            snprintf(c[n].why, sizeof(c[n].why), "is not the model asked for");
        }
        n++;
    }
    qa_closedir(d);
    if (n == 0) { free(c); return 1; }
    qsort(c, (size_t)n, sizeof(gcand_t), cand_order);
    if (mm_path) {
        cand_open(&c[n], mm_path);
        if (c[n].g && !c[n].g->mmproj && !c[n].why[0])
            snprintf(c[n].why, sizeof(c[n].why), "is not an mmproj file");
        n++;
    }

    /* the largest usable model that has an mmproj, with its largest one */
    int ti = -1, mi = -1, models = 0;
    for (int i = 0; i < n && ti < 0; i++) {
        if (!c[i].g || c[i].g->mmproj || c[i].why[0]) continue;
        models++;
        for (int j = 0; j < n; j++) {
            if (!c[j].g || !c[j].g->mmproj || c[j].why[0] || !g_fits(c[i].g, c[j].g)) continue;
            ti = i;
            mi = j;
            break;
        }
    }
    int err = ti < 0;
    if (err) {
        if (models) qa_log("gguf: %s has no mmproj file that fits its model\n", dir);
        else qa_log("gguf: %s has no model file quickasr can use\n", dir);
    }
    for (int i = 0; i < n; i++) {
        if (i == ti || i == mi || !(err || notes)) continue;
        const char *why = c[i].why[0] ? c[i].why : !err ? "is not used"
                        : !c[i].g->mmproj ? "has no mmproj that fits"
                        : models ? "does not fit the model" : NULL;
        if (why) qa_log("gguf: %s %s\n", c[i].path, why);
    }
    for (int i = 0; i < n; i++) {
        if (!err && i == ti) gp->text = c[i].g;
        else if (!err && i == mi) gp->mm = c[i].g;
        else g_close(c[i].g);
    }
    free(c);
    if (err) return -1;
    gp->fam = g_family(gp->text);
    return 0;
}

/* ======================================================================== *
 * Tensor names: llama.cpp -> original. "#" is the block number.
 * ======================================================================== */

typedef struct { const char *g, *o; } name_map_t;

static const name_map_t QWEN_TEXT[] = {
    {"token_embd", "thinker.model.embed_tokens"},
    {"output", "thinker.lm_head"},
    {"output_norm", "thinker.model.norm"},
    {"blk.#.attn_norm", "thinker.model.layers.#.input_layernorm"},
    {"blk.#.ffn_norm", "thinker.model.layers.#.post_attention_layernorm"},
    {"blk.#.attn_q", "thinker.model.layers.#.self_attn.q_proj"},
    {"blk.#.attn_k", "thinker.model.layers.#.self_attn.k_proj"},
    {"blk.#.attn_v", "thinker.model.layers.#.self_attn.v_proj"},
    {"blk.#.attn_output", "thinker.model.layers.#.self_attn.o_proj"},
    {"blk.#.attn_q_norm", "thinker.model.layers.#.self_attn.q_norm"},
    {"blk.#.attn_k_norm", "thinker.model.layers.#.self_attn.k_norm"},
    {"blk.#.ffn_gate", "thinker.model.layers.#.mlp.gate_proj"},
    {"blk.#.ffn_up", "thinker.model.layers.#.mlp.up_proj"},
    {"blk.#.ffn_down", "thinker.model.layers.#.mlp.down_proj"},
    {NULL, NULL}};

static const name_map_t QWEN_MM[] = {
    {"a.conv2d.#", "thinker.audio_tower.conv2d#"},
    {"a.conv_out", "thinker.audio_tower.conv_out"},
    {"a.blk.#.attn_q", "thinker.audio_tower.layers.#.self_attn.q_proj"},
    {"a.blk.#.attn_k", "thinker.audio_tower.layers.#.self_attn.k_proj"},
    {"a.blk.#.attn_v", "thinker.audio_tower.layers.#.self_attn.v_proj"},
    {"a.blk.#.attn_out", "thinker.audio_tower.layers.#.self_attn.out_proj"},
    {"a.blk.#.ln1", "thinker.audio_tower.layers.#.self_attn_layer_norm"},
    {"a.blk.#.ln2", "thinker.audio_tower.layers.#.final_layer_norm"},
    {"a.blk.#.ffn_up", "thinker.audio_tower.layers.#.fc1"},
    {"a.blk.#.ffn_down", "thinker.audio_tower.layers.#.fc2"},
    {"a.post_ln", "thinker.audio_tower.ln_post"},
    {"mm.a.mlp.#", "thinker.audio_tower.proj#"},
    {NULL, NULL}};

#define CO_D "transf_decoder._decoder"
static const name_map_t COHERE_TEXT[] = {
    {"token_embd", CO_D ".embedding.token_embedding"},
    {"output_norm", CO_D ".final_norm"},
    {"blk.#.attn_norm", CO_D ".layers.#.self_norm"},
    {"blk.#.attn_q", CO_D ".layers.#.self_attention.q_proj"},
    {"blk.#.attn_k", CO_D ".layers.#.self_attention.k_proj"},
    {"blk.#.attn_v", CO_D ".layers.#.self_attention.v_proj"},
    {"blk.#.attn_output", CO_D ".layers.#.self_attention.o_proj"},
    {"blk.#.attn_q_norm", CO_D ".layers.#.self_attention.q_norm"},
    {"blk.#.attn_k_norm", CO_D ".layers.#.self_attention.k_norm"},
    {"dec.blk.#.cross_attn_norm", CO_D ".layers.#.cross_norm"},
    {"dec.blk.#.cross_attn_q", CO_D ".layers.#.cross_attention.q_proj"},
    {"dec.blk.#.cross_attn_k", CO_D ".layers.#.cross_attention.k_proj"},
    {"dec.blk.#.cross_attn_v", CO_D ".layers.#.cross_attention.v_proj"},
    {"dec.blk.#.cross_attn_o", CO_D ".layers.#.cross_attention.o_proj"},
    {"dec.blk.#.cross_attn_q_norm", CO_D ".layers.#.cross_attention.q_norm"},
    {"dec.blk.#.cross_attn_k_norm", CO_D ".layers.#.cross_attention.k_norm"},
    {"blk.#.ffn_norm", CO_D ".layers.#.ffn_norm"},
    {"blk.#.ffn_gate", CO_D ".layers.#.ffn.gate_proj"},
    {"blk.#.ffn_up", CO_D ".layers.#.ffn.up_proj"},
    {"blk.#.ffn_down", CO_D ".layers.#.ffn.down_proj"},
    {NULL, NULL}};

static const name_map_t COHERE_MM[] = {
    {"mm.a.fc", CO_D ".encoder_bridge"},
    {"a.conv1d.#", "encoder.pre_encode.conv.#"},
    {"a.pre_encode.out", "encoder.pre_encode.out"},
    {"a.post_ln", "encoder.final_norm"},
    {"a.blk.#.ffn_norm", "encoder.layers.#.norm_feed_forward1"},
    {"a.blk.#.ffn_norm_1", "encoder.layers.#.norm_feed_forward2"},
    {"a.blk.#.ln1", "encoder.layers.#.norm_self_att"},
    {"a.blk.#.norm_conv", "encoder.layers.#.norm_conv"},
    {"a.blk.#.ffn_gate", "encoder.layers.#.feed_forward1.gate_proj"},
    {"a.blk.#.ffn_up", "encoder.layers.#.feed_forward1.up_proj"},
    {"a.blk.#.ffn_down", "encoder.layers.#.feed_forward1.down_proj"},
    {"a.blk.#.ffn_gate_1", "encoder.layers.#.feed_forward2.gate_proj"},
    {"a.blk.#.ffn_up_1", "encoder.layers.#.feed_forward2.up_proj"},
    {"a.blk.#.ffn_down_1", "encoder.layers.#.feed_forward2.down_proj"},
    {"a.blk.#.attn_q", "encoder.layers.#.self_attn.linear_q"},
    {"a.blk.#.attn_k", "encoder.layers.#.self_attn.linear_k"},
    {"a.blk.#.attn_v", "encoder.layers.#.self_attn.linear_v"},
    {"a.blk.#.attn_out", "encoder.layers.#.self_attn.linear_out"},
    {"a.blk.#.attn_q_norm", "encoder.layers.#.self_attn.q_norm"},
    {"a.blk.#.attn_k_norm", "encoder.layers.#.self_attn.k_norm"},
    {"a.blk.#.conv_pw1", "encoder.layers.#.conv.pointwise_conv1"},
    {"a.blk.#.conv_pw2", "encoder.layers.#.conv.pointwise_conv2"},
    {"a.blk.#.conv_dw", "encoder.layers.#.conv.depthwise_conv"},
    {"a.blk.#.conv_norm", "encoder.layers.#.conv.batch_norm"},   /* folded: see below */
    {"a.ctc.out", "aux_ctc.heads.@.net.1"},                      /* @: the CTC layer */
    {NULL, NULL}};

/* The original name of a GGUF tensor (out, size n), and its stem pattern
 * (pat: the stem with the block number as "#"); 0 if known. */
static int map_name(const gpair_t *gp, const gfile_t *g, const char *name, size_t nlen,
                    char *out, size_t n, char *pat, size_t npat) {
    char stem[256], num[32] = "";
    if (nlen >= sizeof(stem)) return -1;
    memcpy(stem, name, nlen);
    stem[nlen] = '\0';
    const char *suffix = "";
    size_t sl = strlen(stem);
    if (sl > 7 && strcmp(stem + sl - 7, ".weight") == 0) { stem[sl - 7] = '\0'; suffix = ".weight"; }
    else if (sl > 5 && strcmp(stem + sl - 5, ".bias") == 0) { stem[sl - 5] = '\0'; suffix = ".bias"; }
    /* the first all-digit component is the block number */
    char p[256];
    size_t o = 0;
    const char *c = stem;
    while (*c && o + 2 < sizeof(p)) {
        const char *dot = strchr(c, '.');
        size_t len = dot ? (size_t)(dot - c) : strlen(c);
        int digits = len > 0 && !num[0];
        for (size_t i = 0; i < len && digits; i++) digits = c[i] >= '0' && c[i] <= '9';
        if (digits && len < sizeof(num)) { memcpy(num, c, len); num[len] = '\0'; p[o++] = '#'; }
        else { if (o + len + 2 >= sizeof(p)) return -1; memcpy(p + o, c, len); o += len; }
        c += len;
        if (*c == '.') { p[o++] = '.'; c++; }
    }
    p[o] = '\0';
    snprintf(pat, npat, "%s", p);
    if (gp->fam == FAM_COHERE && g->mmproj && strncmp(stem, "a.ctc.boundary.", 15) == 0) {
        snprintf(out, n, "aux_ctc.boundary_head.%s%s", stem + 15, suffix);
        return 0;
    }
    const name_map_t *tab = gp->fam == FAM_QWEN ? (g->mmproj ? QWEN_MM : QWEN_TEXT)
                                                : (g->mmproj ? COHERE_MM : COHERE_TEXT);
    for (; tab->g; tab++) {
        if (strcmp(tab->g, p) != 0) continue;
        size_t w = 0;
        for (const char *s = tab->o; *s && w + 16 < n; s++) {
            if (*s == '#') w += (size_t)snprintf(out + w, n - w, "%s", num);
            else if (*s == '@') w += (size_t)snprintf(out + w, n - w, "%d",
                                                      (int)g_num(g, "clip.audio.ctc.layer", 8));
            else out[w++] = *s;
        }
        out[w] = '\0';
        if (w + strlen(suffix) + 1 > n) return -1;
        strcat(out, suffix);
        return 0;
    }
    return -1;
}

/* ======================================================================== *
 * Opening a model as safetensors shards
 * ======================================================================== */

typedef struct {
    void **buf;
    int n, cap;
} owner_t;

static void *own(owner_t *ow, size_t bytes) {
    void *p = calloc(1, bytes ? bytes : 1);
    if (!p) return NULL;
    if (ow->n == ow->cap) {
        int cap = ow->cap ? ow->cap * 2 : 64;
        void **b = (void **)realloc(ow->buf, (size_t)cap * sizeof(void *));
        if (!b) { free(p); return NULL; }
        ow->buf = b;
        ow->cap = cap;
    }
    ow->buf[ow->n++] = p;
    return p;
}

void *qa_gguf_alloc(void *owner, size_t bytes) {
    return owner ? own((owner_t *)owner, bytes) : NULL;
}

void qa_gguf_free(void *owner) {
    owner_t *ow = (owner_t *)owner;
    if (!ow) return;
    for (int i = 0; i < ow->n; i++) free(ow->buf[i]);
    free(ow->buf);
    free(ow);
}

static safetensor_t *add_tensor(safetensors_file_t *sf, const char *name) {
    if (sf->num_tensors >= SAFETENSORS_MAX_TENSORS) return NULL;
    safetensor_t *t = &sf->tensors[sf->num_tensors++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    return t;
}

/* the tensors of one file as a shard; the file's mapping moves to the shard */
static safetensors_file_t *make_shard(const gpair_t *gp, gfile_t *g, owner_t *ow) {
    safetensors_file_t *sf = (safetensors_file_t *)calloc(1, sizeof(*sf));
    if (!sf) return NULL;
    sf->path = strdup(g->path);
    sf->owner = ow;
    for (uint64_t i = 0; i < g->nt; i++) {
        const gti_t *ti = &g->ti[i];
        char name[256], pat[256];
        if (map_name(gp, g, ti->name, ti->nlen, name, sizeof(name), pat, sizeof(pat)) != 0) {
            if (qwen_verbose >= 2) qa_log("gguf: skipping %.*s\n", (int)ti->nlen, ti->name);
            continue;
        }
        safetensor_dtype_t dt;
        switch (ti->type) {
        case GT_F32: dt = DTYPE_F32; break;
        case GT_F16: dt = DTYPE_F16; break;
        case GT_BF16: dt = DTYPE_BF16; break;
        case GT_Q8_0: dt = DTYPE_Q8_0; break;
        default:
            qa_log("gguf: %.*s has a type quickasr does not read (%u); F32, F16, BF16 and Q8_0 are\n",
                   (int)ti->nlen, ti->name, ti->type);
            goto bad;
        }
        safetensor_t *t = add_tensor(sf, name);
        if (!t) goto bad;
        t->dtype = dt;
        /* ggml lists the innermost dimension first */
        t->ndim = (int)ti->ndim;           /* llama-quantize writes all 4 */
        while (t->ndim > 1 && ti->ne[t->ndim - 1] == 1) t->ndim--;
        for (int d = 0; d < t->ndim; d++) t->shape[d] = (int64_t)ti->ne[t->ndim - 1 - d];
        uint64_t ne = 1;
        for (uint32_t d = 0; d < ti->ndim; d++) {
            ne *= ti->ne[d];
            if (ne > (uint64_t)g->size * 2) goto bad;   /* more values than the file holds */
        }
        int64_t numel = (int64_t)ne;
        if (dt == DTYPE_Q8_0 && (ti->ne[0] % 32) != 0) goto bad;  /* rows of whole blocks */
        int is_bias = strstr(name, ".bias") && strcmp(name + strlen(name) - 5, ".bias") == 0;
        /* back to the original shapes where llama.cpp reshaped */
        if (is_bias) { t->ndim = 1; t->shape[0] = numel; }
        else if (strcmp(pat, "a.blk.#.conv_dw") == 0 && t->ndim == 2) {
            t->ndim = 3; t->shape[2] = t->shape[1]; t->shape[1] = 1;
        } else if ((strcmp(pat, "a.blk.#.conv_pw1") == 0 || strcmp(pat, "a.blk.#.conv_pw2") == 0 ||
                    strcmp(pat, "a.ctc.out") == 0) && t->ndim == 2) {
            t->ndim = 3; t->shape[2] = 1;
        }

        t->data_size = dt == DTYPE_Q8_0 ? (size_t)(numel / 32) * 34
                     : (size_t)numel * (dt == DTYPE_F32 ? 4 : 2);
        if (ti->off > g->size - g->data || t->data_size > g->size - g->data - ti->off) goto bad;
        t->ptr = g->base + g->data + ti->off;
        if (gp->fam == FAM_COHERE && strcmp(pat, "a.blk.#.conv_norm") == 0 && !is_bias) {
            /* llama.cpp folds the batch norm into its weight and bias: the
             * running statistics become 0 and 1 (minus the 1e-5 eps added back) */
            char base[256];
            snprintf(base, sizeof(base), "%.*s", (int)(strlen(name) - 7), name);
            float *mean = (float *)own(ow, (size_t)numel * 4), *var = (float *)own(ow, (size_t)numel * 4);
            if (!mean || !var) goto bad;
            for (int64_t j = 0; j < numel; j++) var[j] = 1.0f - 1e-5f;
            const char *nm[2] = {"running_mean", "running_var"};
            float *src[2] = {mean, var};
            for (int k = 0; k < 2; k++) {
                char full[300];
                snprintf(full, sizeof(full), "%s.%s", base, nm[k]);
                safetensor_t *s = add_tensor(sf, full);
                if (!s) goto bad;
                s->dtype = DTYPE_F32;
                s->ndim = 1;
                s->shape[0] = numel;
                s->data_size = (size_t)numel * 4;
                s->ptr = src[k];
            }
        }
    }
    sf->data = g->base;
    sf->file_size = g->size;
    g->base = NULL;
    return sf;
bad:
    qa_log("gguf: cannot use %s\n", g->path);
    free(sf->path);
    free(sf);
    return NULL;
}

int qa_gguf_open(const char *model_dir, multi_safetensors_t *ms) {
    gpair_t gp;
    int r = pair_open(model_dir, &gp, qwen_verbose >= 1);
    if (r != 0) return r;
    owner_t *ow = (owner_t *)calloc(1, sizeof(*ow));
    ms->gguf = ow;
    gfile_t *files[2] = {gp.text, gp.mm};
    for (int i = 0; i < 2; i++) {
        safetensors_file_t *sf = ow ? make_shard(&gp, files[i], ow) : NULL;
        if (!sf) { pair_close(&gp); return -1; }
        ms->shards[ms->num_shards++] = sf;
    }
    if (qwen_verbose >= 1)
        qa_log("GGUF: %s + %s\n", gp.text->path, gp.mm->path);
    pair_close(&gp);
    return 0;
}

/* ======================================================================== *
 * Files rebuilt from the metadata
 * ======================================================================== */

typedef struct {
    char *s;
    size_t n, cap;
    int oom;
} sbuf_t;

static void sb_put(sbuf_t *b, const char *s, size_t n) {
    if (b->oom) return;
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 4096;
        while (cap < b->n + n + 1) cap *= 2;
        char *p = (char *)realloc(b->s, cap);
        if (!p) { b->oom = 1; return; }
        b->s = p;
        b->cap = cap;
    }
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = '\0';
}

static void sb_str(sbuf_t *b, const char *s) { sb_put(b, s, strlen(s)); }

static void sb_fmt(sbuf_t *b, const char *fmt, double v) {
    char t[64];
    snprintf(t, sizeof(t), fmt, v);
    sb_str(b, t);
}

static void sb_json(sbuf_t *b, const char *s, size_t n) {
    sb_put(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') { char e[2] = {'\\', (char)c}; sb_put(b, e, 2); }
        else if (c < 0x20) { char e[8]; snprintf(e, sizeof(e), "\\u%04x", c); sb_put(b, e, 6); }
        else sb_put(b, s + i, 1);
    }
    sb_put(b, "\"", 1);
}

/* {"piece": id, ...} of a string array, keeping only ids whose type (if
 * given) is normal (1); empty pieces are left out */
static int vocab_json(sbuf_t *b, const gfile_t *g, const char *key, const char *type_key) {
    uint32_t at, tt = 0;
    uint64_t n, nt = 0;
    const uint8_t *p, *tp = NULL;
    if (g_arr(g, key, &at, &n, &p) != 0 || at != G_STR) return -1;
    if (type_key && (g_arr(g, type_key, &tt, &nt, &tp) != 0 || nt != n || g_size[tt] == 0)) return -1;
    sb_str(b, "{");
    int first = 1;
    for (uint64_t i = 0; i < n; i++) {
        size_t len;
        const char *s = g_next_str(&p, &len);
        if (tp && g_scalar(tt, tp + i * (uint64_t)g_size[tt]) != 1) continue;
        if (!len) continue;
        if (!first) sb_str(b, ",");
        first = 0;
        sb_json(b, s, len);
        sb_fmt(b, ":%.0f", (double)i);
    }
    sb_str(b, "}");
    return 0;
}

static int merges_json(sbuf_t *b, const gfile_t *g, const char *key) {
    uint32_t at;
    uint64_t n;
    const uint8_t *p;
    if (g_arr(g, key, &at, &n, &p) != 0 || at != G_STR) return -1;
    sb_str(b, "[");
    for (uint64_t i = 0; i < n; i++) {
        size_t len;
        const char *s = g_next_str(&p, &len);
        if (i) sb_str(b, ",");
        sb_json(b, s, len);
    }
    sb_str(b, "]");
    return 0;
}

static int qwen_file(sbuf_t *b, const gpair_t *gp, const char *rel) {
    const gfile_t *t = gp->text;
    if (strcmp(rel, "vocab.json") == 0)
        return vocab_json(b, t, "tokenizer.ggml.tokens", "tokenizer.ggml.token_type");
    if (strcmp(rel, "merges.txt") == 0) {
        uint32_t at;
        uint64_t n;
        const uint8_t *p;
        if (g_arr(t, "tokenizer.ggml.merges", &at, &n, &p) != 0 || at != G_STR) return -1;
        sb_str(b, "#version: 0.2\n");
        for (uint64_t i = 0; i < n; i++) {
            size_t len;
            const char *s = g_next_str(&p, &len);
            sb_put(b, s, len);
            sb_str(b, "\n");
        }
        return 0;
    }
    return -1;
}

static int cohere_file(sbuf_t *b, const gpair_t *gp, const char *rel) {
    const gfile_t *t = gp->text, *a = gp->mm;
    if (strcmp(rel, "config.json") == 0) {
        uint32_t at;
        uint64_t nv = 0;
        const uint8_t *p;
        if (g_arr(t, "tokenizer.ggml.tokens", &at, &nv, &p) != 0) return -1;
        const gti_t *c0 = g_tensor(a, "a.conv1d.0.weight");
        double sub_ch = c0 ? (double)c0->ne[c0->ndim - 1] : 256;
        sb_str(b, "{\"model_type\":\"cohere_asr_v2\",\"encoder_config\":{");
        sb_fmt(b, "\"hidden_size\":%.0f,", g_num(a, "clip.audio.embedding_length", 0));
        sb_fmt(b, "\"num_hidden_layers\":%.0f,", g_num(a, "clip.audio.block_count", 0));
        sb_fmt(b, "\"num_attention_heads\":%.0f,", g_num(a, "clip.audio.attention.head_count", 0));
        sb_fmt(b, "\"intermediate_size\":%.0f,", g_num(a, "clip.audio.feed_forward_length", 0));
        sb_fmt(b, "\"conv_kernel_size\":%.0f,", g_num(a, "clip.audio.conv_kernel_size", 9));
        sb_fmt(b, "\"subsampling_conv_channels\":%.0f,", sub_ch);
        sb_fmt(b, "\"rms_norm_eps\":%.9g,", g_num(a, "clip.audio.attention.layer_norm_epsilon", 1e-6));
        sb_str(b, "\"rope_parameters\":{\"rope_theta\":10000.0}},\"decoder_config\":{");
        sb_fmt(b, "\"hidden_size\":%.0f,", g_num(t, "cohere_asr_v2.embedding_length", 0));
        sb_fmt(b, "\"num_hidden_layers\":%.0f,", g_num(t, "cohere_asr_v2.block_count", 0));
        sb_fmt(b, "\"num_attention_heads\":%.0f,", g_num(t, "cohere_asr_v2.attention.head_count", 0));
        sb_fmt(b, "\"num_key_value_heads\":%.0f,", g_num(t, "cohere_asr_v2.attention.head_count_kv", 0));
        sb_fmt(b, "\"head_dim\":%.0f,", g_num(t, "cohere_asr_v2.attention.key_length", 0));
        sb_fmt(b, "\"intermediate_size\":%.0f,", g_num(t, "cohere_asr_v2.feed_forward_length", 0));
        sb_fmt(b, "\"vocab_size\":%.0f,", (double)nv);
        sb_fmt(b, "\"rope_parameters\":{\"rope_theta\":%.9g}}", g_num(t, "cohere_asr_v2.rope.freq_base", 10000));
        if (g_find(a, "clip.audio.ctc.layer"))
            sb_fmt(b, ",\"alignment_head_config\":{\"word_timestamp_layer\":%.0f}",
                   g_num(a, "clip.audio.ctc.layer", 8));
        sb_str(b, "}");
        return 0;
    }
    if (strcmp(rel, "tokenizer.json") == 0) {
        sb_str(b, "{\"model\":{\"vocab\":");
        if (vocab_json(b, t, "tokenizer.ggml.tokens", NULL) != 0) return -1;
        sb_str(b, "}}");
        return 0;
    }
    if (strcmp(rel, "alignment_tokenizer/tokenizer.json") == 0) {
        sb_str(b, "{\"model\":{\"vocab\":");
        if (vocab_json(b, a, "clip.audio.ctc.tokens", NULL) != 0) return -1;
        sb_str(b, ",\"merges\":");
        if (merges_json(b, a, "clip.audio.ctc.merges") != 0) return -1;
        sb_str(b, "}}");
        return 0;
    }
    return -1;
}

char *qa_model_text(const char *model_dir, const char *rel, size_t *len) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", model_dir, rel);
    FILE *f = qa_fopen(path, "rb");
    if (f) {
        char *s = NULL;
        long n = -1;
        if (fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0 &&
            (s = (char *)malloc((size_t)n + 1)) != NULL) {
            if (fread(s, 1, (size_t)n, f) != (size_t)n) { free(s); s = NULL; }
            else s[n] = '\0';
        }
        fclose(f);
        if (s && len) *len = (size_t)n;
        return s;
    }
    gpair_t gp;
    if (pair_open(model_dir, &gp, 0) != 0) return NULL;
    sbuf_t b = {0};
    int r = gp.fam == FAM_QWEN ? qwen_file(&b, &gp, rel) : cohere_file(&b, &gp, rel);
    pair_close(&gp);
    if (r != 0 || b.oom || !b.s) { free(b.s); return NULL; }
    if (len) *len = b.n;
    return b.s;
}
