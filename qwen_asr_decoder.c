/*
 * qwen_asr_decoder.c - Qwen3 LLM decoder
 *
 * Architecture (per layer):
 *   RMSNorm -> QKV (no bias) -> per-head Q/K RMSNorm -> NeoX RoPE
 *   -> Causal GQA attention -> Output proj -> residual
 *   RMSNorm -> SwiGLU MLP (gate/up/down, no bias) -> residual
 *
 * Features: Q/K per-head RMSNorm, NeoX split-half RoPE, GQA 2:1,
 * tied embeddings (tok_embeddings == lm_head).
 */

#include "qwen_asr.h"
#include "qwen_asr_kernels.h"
#include "qwen_asr_safetensors.h"
#include "qwen_asr_ggml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ========================================================================
 * Weight Loading
 * ======================================================================== */

static float *load_f32(multi_safetensors_t *ms, const char *name) {
    safetensors_file_t *sf = NULL;
    const safetensor_t *t = multi_safetensors_find(ms, name, &sf);
    if (!t) {
        qa_log("decoder: weight not found: %s\n", name);
        return NULL;
    }
    return safetensors_get_f32(sf, t);
}

static uint16_t *load_bf16_direct(multi_safetensors_t *ms, const char *name) {
    safetensors_file_t *sf = NULL;
    const safetensor_t *t = multi_safetensors_find(ms, name, &sf);
    if (!t) {
        qa_log("decoder: weight not found: %s\n", name);
        return NULL;
    }
    return safetensors_get_bf16_direct(sf, t);
}

/* A `quickasr quantize` weight: "<base>.q8" (I8) + "<base>.q8d" (F32 block scales). */
static int load_q8(multi_safetensors_t *ms, const char *base, int rows, int cols, qwen_q8_t *w) {
    char name[512];
    safetensors_file_t *sf = NULL;
    if (snprintf(name, sizeof(name), "%s.q8", base) >= (int)sizeof(name)) {
        qa_log("decoder: weight name too long: %s\n", base);
        return -1;
    }
    const safetensor_t *qs = multi_safetensors_find(ms, name, &sf);
    if (!qs || qs->dtype != DTYPE_I8 || qs->ndim != 2 ||
        qs->shape[0] != rows || qs->shape[1] != cols) {
        qa_log("decoder: bad int8 weight %s\n", name);
        return -1;
    }
    w->qs = (const int8_t *)safetensors_data(sf, qs);
    if (snprintf(name, sizeof(name), "%s.q8d", base) >= (int)sizeof(name)) {
        qa_log("decoder: weight name too long: %s\n", base);
        return -1;
    }
    const safetensor_t *d = multi_safetensors_find(ms, name, &sf);
    if (!d || d->dtype != DTYPE_F32 || d->ndim != 2 || d->shape[0] != rows ||
        d->shape[1] != cols / QWEN_Q8_BLOCK) {
        qa_log("decoder: bad int8 scales %s\n", name);
        return -1;
    }
    w->d = (const float *)safetensors_data(sf, d);
    if ((uintptr_t)w->d % sizeof(float)) {
        qa_log("decoder: unaligned int8 scales %s\n", name);
        return -1;
    }
    w->rows = rows;
    w->cols = cols;
    return 0;
}

/* Use the int8 weight of a `quickasr quantize` model when there is one. */
static void dec_linear(float *y, const float *x, const uint16_t *w_bf16, const qwen_q8_t *w_q8,
                       int seq_len, int in_dim, int out_dim) {
    if (w_q8->qs) qwen_linear_nobias_q8(y, x, w_q8, seq_len, in_dim, out_dim);
    else qwen_linear_nobias_bf16(y, x, w_bf16, seq_len, in_dim, out_dim);
}

static void dec_matvec_multi(float *y, int ldy, const float *x, int ldx, const uint16_t *w_bf16,
                             const qwen_q8_t *w_q8, int in_dim, int out_dim, int nx) {
    if (w_q8->qs) qwen_matvec_q8_multi(y, ldy, x, ldx, w_q8, in_dim, out_dim, nx);
    else qwen_matvec_bf16_multi(y, ldy, x, ldx, w_bf16, in_dim, out_dim, nx);
}

int qwen_decoder_load(qwen_decoder_t *dec, multi_safetensors_t *ms,
                       const qwen_config_t *cfg) {
    char name[512];
    const char *pfx = cfg->hf_layout ? "model.language_model." : "thinker.model.";

    /* Token embeddings (large, bf16 mmap direct) */
    snprintf(name, sizeof(name), "%sembed_tokens.weight", pfx);
    dec->tok_embeddings_bf16 = load_bf16_direct(ms, name);
    if (!dec->tok_embeddings_bf16) return -1;

    int dim = cfg->dec_hidden;
    int q_dim = cfg->dec_heads * cfg->dec_head_dim;
    int kv_dim = cfg->dec_kv_heads * cfg->dec_head_dim;
    int inter = cfg->dec_intermediate;

    /* Models from `quickasr quantize` hold int8 weights instead of the bf16 ones */
    safetensors_file_t *q8_sf = NULL;
    snprintf(name, sizeof(name), "%slayers.0.self_attn.q_proj.q8", pfx);
    int q8 = multi_safetensors_find(ms, name, &q8_sf) != NULL;
    if (q8) {
        if (!strstr(q8_sf->header_json, "\"quickasr_format\":\"" QWEN_Q8_FORMAT "\"")) {
            qa_log("decoder: unsupported int8 model format, need %s\n", QWEN_Q8_FORMAT);
            return -1;
        }
    }

    /* Transformer layers */
    for (int i = 0; i < cfg->dec_layers; i++) {
        qwen_dec_layer_t *l = &dec->layers[i];

        if (q8) {
            static const char *const parts[] = { "self_attn.q_proj", "self_attn.k_proj",
                "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_up", "mlp.down_proj" };
            qwen_q8_t *w[] = { &l->wq_q8, &l->wk_q8, &l->wv_q8, &l->wo_q8,
                               &l->gate_up_q8, &l->down_q8 };
            int rows[] = { q_dim, kv_dim, kv_dim, dim, 2 * inter, dim };
            int cols[] = { dim, dim, dim, q_dim, dim, inter };
            for (int p = 0; p < 6; p++) {
                snprintf(name, sizeof(name), "%slayers.%d.%s", pfx, i, parts[p]);
                if (load_q8(ms, name, rows[p], cols[p], w[p]) != 0) return -1;
            }
        } else {
            /* Attention weights (bf16, no bias) */
            snprintf(name, sizeof(name), "%slayers.%d.self_attn.q_proj.weight", pfx, i);
            l->wq_weight_bf16 = load_bf16_direct(ms, name);
            snprintf(name, sizeof(name), "%slayers.%d.self_attn.k_proj.weight", pfx, i);
            l->wk_weight_bf16 = load_bf16_direct(ms, name);
            snprintf(name, sizeof(name), "%slayers.%d.self_attn.v_proj.weight", pfx, i);
            l->wv_weight_bf16 = load_bf16_direct(ms, name);
            snprintf(name, sizeof(name), "%slayers.%d.self_attn.o_proj.weight", pfx, i);
            l->wo_weight_bf16 = load_bf16_direct(ms, name);
        }

        /* Per-head Q/K RMSNorm weights */
        snprintf(name, sizeof(name), "%slayers.%d.self_attn.q_norm.weight", pfx, i);
        l->q_norm_weight = load_f32(ms, name);
        snprintf(name, sizeof(name), "%slayers.%d.self_attn.k_norm.weight", pfx, i);
        l->k_norm_weight = load_f32(ms, name);

        /* RMSNorm weights */
        snprintf(name, sizeof(name), "%slayers.%d.input_layernorm.weight", pfx, i);
        l->input_norm = load_f32(ms, name);
        snprintf(name, sizeof(name), "%slayers.%d.post_attention_layernorm.weight", pfx, i);
        l->post_attn_norm = load_f32(ms, name);

        if (q8) continue;

        /* SwiGLU MLP weights (bf16, no bias) */
        snprintf(name, sizeof(name), "%slayers.%d.mlp.gate_proj.weight", pfx, i);
        l->gate_weight_bf16 = load_bf16_direct(ms, name);
        snprintf(name, sizeof(name), "%slayers.%d.mlp.up_proj.weight", pfx, i);
        l->up_weight_bf16 = load_bf16_direct(ms, name);
        snprintf(name, sizeof(name), "%slayers.%d.mlp.down_proj.weight", pfx, i);
        l->down_weight_bf16 = load_bf16_direct(ms, name);

        if (!l->wq_weight_bf16 || !l->wk_weight_bf16 ||
            !l->wv_weight_bf16 || !l->wo_weight_bf16 ||
            !l->gate_weight_bf16 || !l->up_weight_bf16 || !l->down_weight_bf16) {
            qa_log("decoder: failed to load layer %d\n", i);
            return -1;
        }
    }

    /* Final RMSNorm */
    snprintf(name, sizeof(name), "%snorm.weight", pfx);
    dec->norm = load_f32(ms, name);
    if (!dec->norm) return -1;

    return 0;
}

int qa_decoder_fuse_gate_up(qwen_decoder_t *dec, const qwen_config_t *cfg) {
    size_t hidden = cfg->dec_hidden, row_bytes = hidden * sizeof(uint16_t);
    int inter = cfg->dec_intermediate;
    for (int i = 0; i < cfg->dec_layers; i++) {
        qwen_dec_layer_t *l = &dec->layers[i];
        if (l->gate_up_q8.qs) continue;   /* fused in the file */
        uint16_t *w = (uint16_t *)malloc(2 * (size_t)inter * row_bytes);
        if (!w) return -1;
        for (int r = 0; r < inter; r++) {
            memcpy(w + (size_t)(2 * r) * hidden, l->gate_weight_bf16 + (size_t)r * hidden, row_bytes);
            memcpy(w + (size_t)(2 * r + 1) * hidden, l->up_weight_bf16 + (size_t)r * hidden, row_bytes);
        }
        l->gate_up_fused_bf16 = w;
    }
    return 0;
}

/* ========================================================================
 * KV Cache Management
 * ======================================================================== */

static int kv_cache_init(qwen_ctx_t *ctx, int max_seq) {
    int kv_dim = ctx->config.dec_kv_heads * ctx->config.dec_head_dim;
    size_t cache_size = (size_t)ctx->config.dec_layers * max_seq * kv_dim * sizeof(float);
    ctx->kv_cache_k = (float *)calloc(1, cache_size);
    ctx->kv_cache_v = (float *)calloc(1, cache_size);
    ctx->kv_cache_len = 0;
    ctx->kv_cache_max = max_seq;
    if (!ctx->kv_cache_k || !ctx->kv_cache_v) return -1;
    return 0;
}

static int kv_cache_grow(qwen_ctx_t *ctx, int required) {
    if (required <= ctx->kv_cache_max) return 0;

    int kv_dim = ctx->config.dec_kv_heads * ctx->config.dec_head_dim;
    int new_max = ctx->kv_cache_max;
    while (new_max < required) new_max *= 2;

    size_t new_stride = (size_t)new_max * kv_dim;
    size_t old_stride = (size_t)ctx->kv_cache_max * kv_dim;
    size_t total = (size_t)ctx->config.dec_layers * new_stride * sizeof(float);

    float *new_k = (float *)calloc(1, total);
    float *new_v = (float *)calloc(1, total);
    if (!new_k || !new_v) { free(new_k); free(new_v); return -1; }

    size_t copy = (size_t)ctx->kv_cache_len * kv_dim * sizeof(float);
    for (int l = 0; l < ctx->config.dec_layers; l++) {
        memcpy(new_k + l * new_stride, ctx->kv_cache_k + l * old_stride, copy);
        memcpy(new_v + l * new_stride, ctx->kv_cache_v + l * old_stride, copy);
    }

    free(ctx->kv_cache_k);
    free(ctx->kv_cache_v);
    ctx->kv_cache_k = new_k;
    ctx->kv_cache_v = new_v;
    ctx->kv_cache_max = new_max;
    return 0;
}

static float *kv_cache_k_at(qwen_ctx_t *ctx, int layer, int pos) {
    int kv_dim = ctx->config.dec_kv_heads * ctx->config.dec_head_dim;
    return ctx->kv_cache_k + ((size_t)layer * ctx->kv_cache_max + pos) * kv_dim;
}

static float *kv_cache_v_at(qwen_ctx_t *ctx, int layer, int pos) {
    int kv_dim = ctx->config.dec_kv_heads * ctx->config.dec_head_dim;
    return ctx->kv_cache_v + ((size_t)layer * ctx->kv_cache_max + pos) * kv_dim;
}

static int ensure_prefill_buffers(qwen_ctx_t *ctx, int seq_len) {
    const qwen_config_t *cfg = &ctx->config;
    int dim = cfg->dec_hidden;
    int q_dim = cfg->dec_heads * cfg->dec_head_dim;
    int kv_dim = cfg->dec_kv_heads * cfg->dec_head_dim;
    int intermediate = cfg->dec_intermediate;

    if (seq_len <= ctx->pref_seq_cap) return 0;

    int new_cap = ctx->pref_seq_cap > 0 ? ctx->pref_seq_cap : 64;
    while (new_cap < seq_len) new_cap *= 2;

#define REALLOC_PREF(ptr, count) do {                                          \
    void *tmp__ = realloc((ptr), (size_t)(count) * sizeof(float));             \
    if (!tmp__) return -1;                                                      \
    (ptr) = (float *)tmp__;                                                     \
} while (0)

    REALLOC_PREF(ctx->pref_x, new_cap * dim);
    REALLOC_PREF(ctx->pref_x_norm, new_cap * dim);
    REALLOC_PREF(ctx->pref_q, new_cap * q_dim);
    REALLOC_PREF(ctx->pref_k, new_cap * kv_dim);
    REALLOC_PREF(ctx->pref_v, new_cap * kv_dim);
    REALLOC_PREF(ctx->pref_attn_out, new_cap * q_dim);
    REALLOC_PREF(ctx->pref_proj_out, new_cap * dim);
    REALLOC_PREF(ctx->pref_ffn_out, new_cap * dim);
    REALLOC_PREF(ctx->pref_gate, new_cap * intermediate);
    REALLOC_PREF(ctx->pref_gate_up, new_cap * 2 * intermediate);

#undef REALLOC_PREF

    ctx->pref_seq_cap = new_cap;
    return 0;
}

static int ensure_rope_inv_freq(qwen_ctx_t *ctx, int head_dim, float theta) {
    int half = head_dim / 2;
    if (ctx->rope_inv_freq && ctx->rope_inv_freq_half == half) return 0;

    float *inv = (float *)realloc(ctx->rope_inv_freq, (size_t)half * sizeof(float));
    if (!inv) return -1;
    ctx->rope_inv_freq = inv;

    for (int d = 0; d < half; d++) {
        ctx->rope_inv_freq[d] = 1.0f / powf(theta, (float)(2 * d) / (float)head_dim);
    }
    ctx->rope_inv_freq_half = half;
    return 0;
}

static int ensure_rope_cache(qwen_ctx_t *ctx, int required_pos, int head_dim, float theta) {
    if (required_pos <= ctx->rope_cache_cap) return 0;
    if (ensure_rope_inv_freq(ctx, head_dim, theta) != 0) return -1;

    int new_cap = ctx->rope_cache_cap > 0 ? ctx->rope_cache_cap : 1024;
    while (new_cap < required_pos) new_cap *= 2;

    size_t n = (size_t)new_cap * head_dim;
    float *new_cos = (float *)realloc(ctx->rope_cache_cos, n * sizeof(float));
    if (!new_cos) return -1;
    ctx->rope_cache_cos = new_cos;

    float *new_sin = (float *)realloc(ctx->rope_cache_sin, n * sizeof(float));
    if (!new_sin) return -1;
    ctx->rope_cache_sin = new_sin;

    int half = head_dim / 2;
    for (int pos = ctx->rope_cache_cap; pos < new_cap; pos++) {
        float p = (float)pos;
        float *cos_row = ctx->rope_cache_cos + (size_t)pos * head_dim;
        float *sin_row = ctx->rope_cache_sin + (size_t)pos * head_dim;
        for (int d = 0; d < half; d++) {
            float angle = p * ctx->rope_inv_freq[d];
            float c = cosf(angle);
            float s = sinf(angle);
            cos_row[d] = c;
            cos_row[half + d] = c;
            sin_row[d] = s;
            sin_row[half + d] = s;
        }
    }

    ctx->rope_cache_cap = new_cap;
    return 0;
}

/* ========================================================================
 * Decoder Prefill (Multiple Tokens)
 * ======================================================================== */

#ifdef USE_GGML
/* Row of the last ggml logits that qwen_decoder_next_excluding refers to. */
static int ggml_row = 0;

static int argmax_excl(const float *v, int n, int excl) {
    int best = -1;
    float bv = -1e30f;
    for (int i = 0; i < n; i++)
        if (i != excl && v[i] > bv) { bv = v[i]; best = i; }
    return best;
}
#endif

void qwen_decoder_prefill(qwen_ctx_t *ctx, const float *input_embeds, int seq_len) {
#ifdef USE_GGML
    if (ctx->ggml_dec) {
        if (qwen_ggml_decode(ctx, input_embeds, seq_len, 0) == 0) ctx->kv_cache_len += seq_len;
        return;
    }
#endif
    qwen_decoder_t *dec = &ctx->decoder;
    const qwen_config_t *cfg = &ctx->config;
    int dim = cfg->dec_hidden;
    int n_heads = cfg->dec_heads;
    int n_kv_heads = cfg->dec_kv_heads;
    int head_dim = cfg->dec_head_dim;
    int intermediate = cfg->dec_intermediate;
    float eps = cfg->dec_rms_norm_eps;
    float theta = cfg->dec_rope_theta;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

    /* Ensure KV cache */
    if (!ctx->kv_cache_k) {
        if (kv_cache_init(ctx, seq_len + 1024) != 0) return;
    } else if (ctx->kv_cache_len + seq_len > ctx->kv_cache_max) {
        if (kv_cache_grow(ctx, ctx->kv_cache_len + seq_len + 1024) != 0) return;
    }

    if (ensure_prefill_buffers(ctx, seq_len) != 0) return;

    float *x = ctx->pref_x;
    float *x_norm = ctx->pref_x_norm;
    float *q = ctx->pref_q;
    float *k = ctx->pref_k;
    float *v = ctx->pref_v;
    float *attn_out = ctx->pref_attn_out;
    float *proj_out = ctx->pref_proj_out;
    float *ffn_out = ctx->pref_ffn_out;
    float *gate = ctx->pref_gate;
    float *gate_up = ctx->pref_gate_up;

    memcpy(x, input_embeds, (size_t)seq_len * dim * sizeof(float));

    int start_pos = ctx->kv_cache_len;
    if (ensure_rope_cache(ctx, start_pos + seq_len, head_dim, theta) != 0) return;
    const float *rope_cos = ctx->rope_cache_cos + (size_t)start_pos * head_dim;
    const float *rope_sin = ctx->rope_cache_sin + (size_t)start_pos * head_dim;

    float scale = 1.0f / sqrtf((float)head_dim);

    for (int layer = 0; layer < cfg->dec_layers; layer++) {
        /* A long prefill takes seconds: give up between layers on a cancel
         * (the cache length stays as it was; the caller stops too) */
        if (qa_cancelled(ctx)) return;
        qwen_dec_layer_t *l = &dec->layers[layer];

        /* Input RMSNorm */
        qwen_rms_norm(x_norm, x, l->input_norm, seq_len, dim, eps);

        /* QKV projections (no bias) */
        dec_linear(q, x_norm, l->wq_weight_bf16, &l->wq_q8, seq_len, dim, q_dim);
        dec_linear(k, x_norm, l->wk_weight_bf16, &l->wk_q8, seq_len, dim, kv_dim);
        dec_linear(v, x_norm, l->wv_weight_bf16, &l->wv_q8, seq_len, dim, kv_dim);

        /* Per-head Q/K RMSNorm */
        qwen_rms_norm_per_head(q, l->q_norm_weight, seq_len, n_heads, head_dim, eps);
        qwen_rms_norm_per_head(k, l->k_norm_weight, seq_len, n_kv_heads, head_dim, eps);

        /* Apply NeoX RoPE */
        qwen_apply_rope_neox(q, rope_cos, rope_sin, seq_len, n_heads, head_dim);
        qwen_apply_rope_neox(k, rope_cos, rope_sin, seq_len, n_kv_heads, head_dim);

        /* Store K, V in cache */
        for (int s = 0; s < seq_len; s++) {
            memcpy(kv_cache_k_at(ctx, layer, start_pos + s),
                   k + s * kv_dim, kv_dim * sizeof(float));
            memcpy(kv_cache_v_at(ctx, layer, start_pos + s),
                   v + s * kv_dim, kv_dim * sizeof(float));
        }

        /* Causal attention */
        int total_seq = start_pos + seq_len;
        float *full_k = kv_cache_k_at(ctx, layer, 0);
        float *full_v = kv_cache_v_at(ctx, layer, 0);
        qwen_causal_attention(attn_out, q, full_k, full_v,
                               seq_len, total_seq, n_heads, n_kv_heads,
                               head_dim, scale, start_pos);

        /* Output projection + residual */
        dec_linear(proj_out, attn_out, l->wo_weight_bf16, &l->wo_q8,
                   seq_len, q_dim, dim);
        qwen_add_inplace(x, proj_out, seq_len * dim);

        /* Post-attention RMSNorm */
        qwen_rms_norm(x_norm, x, l->post_attn_norm, seq_len, dim, eps);

        /* SwiGLU MLP */
        dec_linear(gate_up, x_norm, l->gate_up_fused_bf16, &l->gate_up_q8,
                   seq_len, dim, 2 * intermediate);
        qwen_swiglu_multiply(gate, gate_up, seq_len, intermediate);
        dec_linear(ffn_out, gate, l->down_weight_bf16, &l->down_q8,
                   seq_len, intermediate, dim);

        qwen_add_inplace(x, ffn_out, seq_len * dim);

    }

    ctx->kv_cache_len = start_pos + seq_len;
}

int qwen_decoder_prefill_row_probs(qwen_ctx_t *ctx, int row, const int *ids, int n,
                                   float *probs, int *top) {
    const qwen_config_t *cfg = &ctx->config;
    int dim = cfg->dec_hidden, vocab = cfg->vocab_size;
    float *xn = NULL;
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    if (!logits) return -1;
#ifdef USE_GGML
    if (ctx->ggml_dec) {
        /* the prefill was asked for this row (ctx->probe_row) */
        if (!ctx->probe_ready) { free(logits); return -1; }
        memcpy(logits, qwen_ggml_logits(ctx, 0), (size_t)vocab * sizeof(float));
        ctx->probe_ready = 0;
    } else
#endif
    {
        xn = (float *)malloc((size_t)dim * sizeof(float));
        if (!xn) { free(logits); return -1; }
        qwen_rms_norm(xn, ctx->pref_x + (size_t)row * dim, ctx->decoder.norm, 1, dim, cfg->dec_rms_norm_eps);
        qwen_linear_nobias_bf16(logits, xn, ctx->decoder.tok_embeddings_bf16, 1, dim, vocab);
    }
    float mx = logits[0];
    int best = 0;
    for (int i = 1; i < vocab; i++) if (logits[i] > mx) { mx = logits[i]; best = i; }
    double sum = 0;
    for (int i = 0; i < vocab; i++) sum += exp((double)(logits[i] - mx));
    for (int j = 0; j < n; j++)
        probs[j] = (ids[j] >= 0 && ids[j] < vocab) ? (float)(exp((double)(logits[ids[j]] - mx)) / sum) : 0.0f;
    *top = best;
    free(xn); free(logits);
    return 0;
}

/* ========================================================================
 * Decoder Forward (Single Token Generation)
 * ======================================================================== */

static void ensure_dec_buffers(qwen_ctx_t *ctx) {
    if (ctx->dec_x) return;
    const qwen_config_t *cfg = &ctx->config;
    int dim = cfg->dec_hidden;
    int q_dim = cfg->dec_heads * cfg->dec_head_dim;
    int kv_dim = cfg->dec_kv_heads * cfg->dec_head_dim;
    int intermediate = cfg->dec_intermediate;
    int head_dim = cfg->dec_head_dim;

    ctx->dec_x        = (float *)malloc(dim * sizeof(float));
    ctx->dec_x_norm   = (float *)malloc(dim * sizeof(float));
    ctx->dec_q        = (float *)malloc(q_dim * sizeof(float));
    ctx->dec_k        = (float *)malloc(kv_dim * sizeof(float));
    ctx->dec_v        = (float *)malloc(kv_dim * sizeof(float));
    ctx->dec_attn_out = (float *)malloc(q_dim * sizeof(float));
    ctx->dec_proj_out = (float *)malloc(dim * sizeof(float));
    ctx->dec_gate     = (float *)malloc(2 * intermediate * sizeof(float));
    ctx->dec_up       = NULL; /* unused: gate buffer holds fused gate+up */
    ctx->dec_ffn_out  = (float *)malloc(dim * sizeof(float));
    ctx->dec_rope_cos = (float *)malloc(head_dim * sizeof(float));
    ctx->dec_rope_sin = (float *)malloc(head_dim * sizeof(float));
}

/* Final hidden state of the last decoder step, for qwen_decoder_next_excluding. */
static const float *decoder_last_x = NULL;

int qwen_decoder_forward(qwen_ctx_t *ctx, const float *input_embed) {
#ifdef USE_GGML
    if (ctx->ggml_dec) {
        if (qwen_ggml_decode(ctx, input_embed, 1, 1) != 0) return QWEN_TOKEN_IM_END;
        ctx->kv_cache_len++;
        ggml_row = 0;
        return argmax_excl(qwen_ggml_logits(ctx, 0), ctx->config.vocab_size, -1);
    }
#endif
    qwen_decoder_t *dec = &ctx->decoder;
    const qwen_config_t *cfg = &ctx->config;
    int dim = cfg->dec_hidden;
    int n_heads = cfg->dec_heads;
    int n_kv_heads = cfg->dec_kv_heads;
    int head_dim = cfg->dec_head_dim;
    int intermediate = cfg->dec_intermediate;
    float eps = cfg->dec_rms_norm_eps;
    float theta = cfg->dec_rope_theta;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

    ensure_dec_buffers(ctx);
    float *x = ctx->dec_x;
    float *x_norm = ctx->dec_x_norm;
    float *q = ctx->dec_q;
    float *k = ctx->dec_k;
    float *v = ctx->dec_v;
    float *attn_out = ctx->dec_attn_out;
    float *proj_out = ctx->dec_proj_out;
    float *gate_buf = ctx->dec_gate;
    float *ffn_out = ctx->dec_ffn_out;
    memcpy(x, input_embed, dim * sizeof(float));

    int pos = ctx->kv_cache_len;

    /* Grow KV cache if needed */
    if (pos >= ctx->kv_cache_max) {
        if (kv_cache_grow(ctx, pos + 1024) != 0) return QWEN_TOKEN_IM_END;
    }

    if (ensure_rope_cache(ctx, pos + 1, head_dim, theta) != 0) {
        return QWEN_TOKEN_IM_END;
    }
    const float *rope_cos = ctx->rope_cache_cos + (size_t)pos * head_dim;
    const float *rope_sin = ctx->rope_cache_sin + (size_t)pos * head_dim;

    float scale = 1.0f / sqrtf((float)head_dim);

    for (int layer = 0; layer < cfg->dec_layers; layer++) {
        qwen_dec_layer_t *l = &dec->layers[layer];

        qwen_rms_norm(x_norm, x, l->input_norm, 1, dim, eps);
        if (l->wq_q8.qs)
            qwen_linear_nobias_q8_qkv(q, k, v, x_norm, &l->wq_q8, &l->wk_q8, &l->wv_q8,
                                      dim, q_dim, kv_dim);
        else
            qwen_linear_nobias_bf16_qkv(q, k, v, x_norm,
                                    l->wq_weight_bf16,
                                    l->wk_weight_bf16,
                                    l->wv_weight_bf16,
                                    dim, q_dim, kv_dim);

        /* Per-head Q/K RMSNorm */
        qwen_rms_norm_per_head(q, l->q_norm_weight, 1, n_heads, head_dim, eps);
        qwen_rms_norm_per_head(k, l->k_norm_weight, 1, n_kv_heads, head_dim, eps);

        /* Apply NeoX RoPE */
        qwen_apply_rope_neox(q, rope_cos, rope_sin, 1, n_heads, head_dim);
        qwen_apply_rope_neox(k, rope_cos, rope_sin, 1, n_kv_heads, head_dim);

        memcpy(kv_cache_k_at(ctx, layer, pos), k, kv_dim * sizeof(float));
        memcpy(kv_cache_v_at(ctx, layer, pos), v, kv_dim * sizeof(float));

        int total_seq = pos + 1;
        float *full_k = kv_cache_k_at(ctx, layer, 0);
        float *full_v = kv_cache_v_at(ctx, layer, 0);

        qwen_causal_attention(attn_out, q, full_k, full_v,
                               1, total_seq, n_heads, n_kv_heads,
                               head_dim, scale, pos);

        dec_linear(proj_out, attn_out, l->wo_weight_bf16, &l->wo_q8, 1, q_dim, dim);
        qwen_add_inplace(x, proj_out, dim);

        qwen_rms_norm(x_norm, x, l->post_attn_norm, 1, dim, eps);

        /* Fused gate+up matvec: one pass over x_norm, output interleaved [g0,u0,g1,u1,...] */
        dec_linear(gate_buf, x_norm, l->gate_up_fused_bf16, &l->gate_up_q8,
                   1, dim, 2 * intermediate);
        /* In-place for seq=1: gate_buf[0:inter] receives SwiGLU output. */
        qwen_swiglu_multiply(gate_buf, gate_buf, 1, intermediate);
        dec_linear(ffn_out, gate_buf, l->down_weight_bf16, &l->down_q8, 1, intermediate, dim);
        qwen_add_inplace(x, ffn_out, dim);
    }

    ctx->kv_cache_len = pos + 1;

    /* Final norm + streaming argmax (no logits buffer needed) */
    qwen_rms_norm(x, x, dec->norm, 1, dim, eps);
    decoder_last_x = x;
    return qwen_argmax_matvec_bf16(x, dec->tok_embeddings_bf16, dim, cfg->vocab_size);
}

/* Row buffers for qwen_decoder_forward_batch, grown on demand. */
static float *bx, *bx_norm, *bq, *bk, *bv, *battn, *bproj, *bgate, *bffn;
static int b_cap = 0, b_dim = 0;

static int ensure_batch_buffers(const qwen_config_t *cfg, int n) {
    if (n <= b_cap) return 0;
    int dim = cfg->dec_hidden;
    int q_dim = cfg->dec_heads * cfg->dec_head_dim;
    int kv_dim = cfg->dec_kv_heads * cfg->dec_head_dim;
    int inter = cfg->dec_intermediate;
#define GROW(p, cnt) do { void *t_ = realloc((p), (size_t)(cnt) * n * sizeof(float)); \
                          if (!t_) return -1; \
                          (p) = (float *)t_; } while (0)
    GROW(bx, dim); GROW(bx_norm, dim); GROW(bq, q_dim); GROW(bk, kv_dim); GROW(bv, kv_dim);
    GROW(battn, q_dim); GROW(bproj, dim); GROW(bgate, 2 * inter); GROW(bffn, dim);
#undef GROW
    b_cap = n;
    return 0;
}

int qwen_decoder_forward_batch(qwen_ctx_t *ctx, const float *embeds, int n, int *pred) {
#ifdef USE_GGML
    if (ctx->ggml_dec) {
        if (n < 1 || qwen_ggml_decode(ctx, embeds, n, 1) != 0) return -1;
        ctx->kv_cache_len += n;
        for (int i = 0; i < n; i++)
            pred[i] = argmax_excl(qwen_ggml_logits(ctx, i), ctx->config.vocab_size, -1);
        ggml_row = n - 1;
        return 0;
    }
#endif
    qwen_decoder_t *dec = &ctx->decoder;
    const qwen_config_t *cfg = &ctx->config;
    int dim = cfg->dec_hidden;
    int n_heads = cfg->dec_heads;
    int n_kv_heads = cfg->dec_kv_heads;
    int head_dim = cfg->dec_head_dim;
    int inter = cfg->dec_intermediate;
    float eps = cfg->dec_rms_norm_eps;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

    if (n < 1 || n > QWEN_MULTI_MAX_X || ensure_batch_buffers(cfg, n) != 0) return -1;
    int pos = ctx->kv_cache_len;
    if (pos + n > ctx->kv_cache_max && kv_cache_grow(ctx, pos + n + 1024) != 0) return -1;
    if (ensure_rope_cache(ctx, pos + n, head_dim, cfg->dec_rope_theta) != 0) return -1;
    const float *rope_cos = ctx->rope_cache_cos + (size_t)pos * head_dim;
    const float *rope_sin = ctx->rope_cache_sin + (size_t)pos * head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);

    b_dim = dim;
    memcpy(bx, embeds, (size_t)n * dim * sizeof(float));

    /* Same operations as qwen_decoder_forward, row by row where that path
     * would differ (attention, in-place SwiGLU). */
    for (int layer = 0; layer < cfg->dec_layers; layer++) {
        qwen_dec_layer_t *l = &dec->layers[layer];

        qwen_rms_norm(bx_norm, bx, l->input_norm, n, dim, eps);
        if (l->wq_q8.qs)
            qwen_matvec_q8_qkv_multi(bq, bk, bv, bx_norm, dim, &l->wq_q8, &l->wk_q8, &l->wv_q8,
                                     dim, q_dim, kv_dim, n);
        else
            qwen_matvec_bf16_qkv_multi(bq, bk, bv, bx_norm, dim,
                                       l->wq_weight_bf16, l->wk_weight_bf16, l->wv_weight_bf16,
                                       dim, q_dim, kv_dim, n);
        qwen_rms_norm_per_head(bq, l->q_norm_weight, n, n_heads, head_dim, eps);
        qwen_rms_norm_per_head(bk, l->k_norm_weight, n, n_kv_heads, head_dim, eps);
        qwen_apply_rope_neox(bq, rope_cos, rope_sin, n, n_heads, head_dim);
        qwen_apply_rope_neox(bk, rope_cos, rope_sin, n, n_kv_heads, head_dim);

        for (int r = 0; r < n; r++) {
            memcpy(kv_cache_k_at(ctx, layer, pos + r), bk + (size_t)r * kv_dim, kv_dim * sizeof(float));
            memcpy(kv_cache_v_at(ctx, layer, pos + r), bv + (size_t)r * kv_dim, kv_dim * sizeof(float));
        }
        float *full_k = kv_cache_k_at(ctx, layer, 0);
        float *full_v = kv_cache_v_at(ctx, layer, 0);
        for (int r = 0; r < n; r++)
            qwen_causal_attention(battn + (size_t)r * q_dim, bq + (size_t)r * q_dim,
                                  full_k, full_v, 1, pos + r + 1, n_heads, n_kv_heads,
                                  head_dim, scale, pos + r);

        dec_matvec_multi(bproj, dim, battn, q_dim, l->wo_weight_bf16, &l->wo_q8, q_dim, dim, n);
        qwen_add_inplace(bx, bproj, n * dim);

        qwen_rms_norm(bx_norm, bx, l->post_attn_norm, n, dim, eps);
        dec_matvec_multi(bgate, 2 * inter, bx_norm, dim, l->gate_up_fused_bf16, &l->gate_up_q8,
                         dim, 2 * inter, n);
        for (int r = 0; r < n; r++)
            qwen_swiglu_multiply(bgate + (size_t)r * 2 * inter, bgate + (size_t)r * 2 * inter,
                                 1, inter);
        dec_matvec_multi(bffn, dim, bgate, 2 * inter, l->down_weight_bf16, &l->down_q8, inter, dim, n);
        qwen_add_inplace(bx, bffn, n * dim);
    }

    ctx->kv_cache_len = pos + n;
    qwen_rms_norm(bx, bx, dec->norm, n, dim, eps);
    qwen_argmax_matvec_bf16_multi(bx, dim, dec->tok_embeddings_bf16, dim, cfg->vocab_size, n, pred);
    decoder_last_x = bx + (size_t)(n - 1) * dim;
    return 0;
}

void qwen_decoder_select_batch_row(int i) {
#ifdef USE_GGML
    ggml_row = i;
#endif
    decoder_last_x = bx + (size_t)i * b_dim;
}

/* The most likely next token other than `excl`, for the step just run. */
int qwen_decoder_next_excluding(qwen_ctx_t *ctx, int excl) {
#ifdef USE_GGML
    if (ctx->ggml_dec) {
        if (ctx->gpu_failed) return QWEN_TOKEN_IM_END;
        return argmax_excl(qwen_ggml_logits(ctx, ggml_row), ctx->config.vocab_size, excl);
    }
#endif
    if (!decoder_last_x) return excl;
    return qwen_argmax_matvec_bf16_excl(decoder_last_x, ctx->decoder.tok_embeddings_bf16,
                                        ctx->config.dec_hidden, ctx->config.vocab_size, excl);
}
