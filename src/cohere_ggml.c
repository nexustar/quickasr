//go:build !quickasr_system

/*
 * cohere_ggml.c - Cohere Transcribe 2 on a ggml GPU (--device gpu)
 *
 * One graph per clip/window: encoder, decoder bridge and every decoder layer's
 * cross-attention K/V (kept on the device; only the CTC hidden state comes back).
 * One graph per decoder batch, returning each row's greedy token. Matrices f16.
 */

#ifdef USE_GGML

#include "cohere_asr.h"
#include "cohere_asr_impl.h"
#include "qwen_asr.h"
#include "quickasr_kernels.h"
#include "qwen_ggml.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define G_GRAPH_MAX 16384
#define G_S_MAX 640               /* encoder frames: 35 s is 438, streaming windows are shorter */

typedef struct {
    struct ggml_tensor *n_ff1, *n_att, *n_conv, *n_ff2;
    struct ggml_tensor *ff_gate[2], *ff_up[2], *ff_down[2];
    struct ggml_tensor *ff_gate_b[2], *ff_up_b[2], *ff_down_b[2];
    struct ggml_tensor *wq, *wk, *wv, *wo, *wo_b, *q_norm, *k_norm;
    struct ggml_tensor *pw1, *pw1_b, *pw2, *pw2_b, *dw_wt, *dw_b;
} genc_layer_t;

typedef struct {
    struct ggml_tensor *self_norm, *cross_norm, *ffn_norm;
    struct ggml_tensor *sq, *sk, *sv, *so, *sq_norm, *sk_norm;
    struct ggml_tensor *cq, *ck, *cv, *co, *cq_norm, *ck_norm;
    struct ggml_tensor *gate, *up, *down;
} gdec_layer_t;

typedef struct {
    /* the weights */
    qa_ggml_files_t *files;
    struct ggml_context *wctx;
    ggml_backend_buffer_t wbuf;
    struct ggml_tensor *c0w, *c0b, *c2w, *c2b, *c3w, *c3b, *c5w, *c5b, *c6w, *c6b;
    struct ggml_tensor *pre_out, *pre_out_b, *final_norm;
    genc_layer_t L[CO_MAX_ENC_LAYERS];
    struct ggml_tensor *emb, *bridge, *dec_norm;
    gdec_layer_t DL[CO_MAX_DEC_LAYERS];

    /* ---- From here on a gco_t's own: co_gpu_share() copies what is above ---- */
    int shares;                   /* made by co_gpu_share(): the above is another's */
    ggml_backend_t dev, cpu;
    ggml_backend_sched_t sched;
    struct ggml_context *probe_ctx;
    struct ggml_cgraph *probe;

    /* state: self-attention cache [kvd, CO_MAX_LEN], cross K/V [cd, G_S_MAX] per layer */
    struct ggml_context *sctx;
    ggml_backend_buffer_t sbuf;
    struct ggml_tensor *kc[CO_MAX_DEC_LAYERS], *vc[CO_MAX_DEC_LAYERS];
    struct ggml_tensor *xk[CO_MAX_DEC_LAYERS], *xv[CO_MAX_DEC_LAYERS];
    int S;
    struct ggml_tensor *logits;   /* of the last co_gpu_decode, readable until the next graph */
    int no_subsample;             /* warmup: the encoder graph starts after the convolutions */

    void *meta;
    size_t meta_size;
    ggml_fp16_t *mask;
    size_t mask_cap;
} gco_t;

/* ---- upload ---- */

static int up_f16_from_f32(struct ggml_tensor *t, const float *src) {
    size_t n = (size_t)ggml_nelements(t);
    const size_t chunk = 1 << 20;
    ggml_fp16_t *h = (ggml_fp16_t *)malloc(chunk * sizeof(ggml_fp16_t));
    if (!h || !src) { free(h); return -1; }
    for (size_t off = 0; off < n; off += chunk) {
        size_t k = n - off < chunk ? n - off : chunk;
        ggml_fp32_to_fp16_row(src + off, h, (int64_t)k);
        ggml_backend_tensor_set(t, h, off * sizeof(ggml_fp16_t), k * sizeof(ggml_fp16_t));
    }
    free(h);
    return 0;
}

static int up_f16_from_bf16(struct ggml_tensor *t, const uint16_t *src) {
    size_t n = (size_t)ggml_nelements(t);
    const size_t chunk = 1 << 20;
    float *f = (float *)malloc(chunk * sizeof(float));
    ggml_fp16_t *h = (ggml_fp16_t *)malloc(chunk * sizeof(ggml_fp16_t));
    if (!f || !h || !src) { free(f); free(h); return -1; }
    for (size_t off = 0; off < n; off += chunk) {
        size_t k = n - off < chunk ? n - off : chunk;
        ggml_bf16_to_fp32_row((const ggml_bf16_t *)src + off, f, (int64_t)k);
        ggml_fp32_to_fp16_row(f, h, (int64_t)k);
        ggml_backend_tensor_set(t, h, off * sizeof(ggml_fp16_t), k * sizeof(ggml_fp16_t));
    }
    free(f); free(h);
    return 0;
}


static int up_f32(struct ggml_tensor *t, const float *src) {
    if (!src) return -1;
    ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t));
    return 0;
}

/* ---- device ---- */

static void g_threads(ggml_backend_t b) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
    ggml_backend_set_n_threads_t fn =
        (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn) fn(b, qwen_get_threads());
}

static int g_compute(gco_t *g, struct ggml_cgraph *gf) {
    if (qa_ggml_fail_test()) return 0;
    return ggml_backend_sched_graph_compute(g->sched, gf) == GGML_STATUS_SUCCESS &&
           ggml_backend_graph_compute(g->dev, g->probe) == GGML_STATUS_SUCCESS;
}

/* As qwen_ggml_lost: report once, then every GPU call fails at once. */
static void g_lost(co_model_t *m) {
    if (!m->gpu_failed)
        qa_log("GPU computation failed (out of GPU memory?); use the CPU\n");
    m->gpu_failed = 1;
}

static void g_report(gco_t *g, struct ggml_cgraph *gf, const char *what) {
    static int seen[2];
    int k = what[0] == 'e' ? 0 : 1;
    if (qwen_verbose < 2 || seen[k]++) return;
    int n_dev = 0, n_cpu = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        struct ggml_tensor *t = ggml_graph_node(gf, i);
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(g->sched, t);
        if (b == g->dev) n_dev++;
        else if (b == g->cpu) { n_cpu++; qa_log("  on CPU: %s (%s)\n", ggml_op_desc(t), t->name); }
    }
    qa_log("cohere ggml %s: %d nodes, %d splits, %s: %d, CPU: %d\n", what, ggml_graph_n_nodes(gf),
           ggml_backend_sched_get_n_splits(g->sched), ggml_backend_name(g->dev), n_dev, n_cpu);
}

/* What running graphs needs besides the weights: the backends, scheduler and caches */
static void g_state_free(gco_t *g) {
    if (g->sched) ggml_backend_sched_free(g->sched);
    if (g->probe_ctx) ggml_free(g->probe_ctx);
    if (g->sbuf) ggml_backend_buffer_free(g->sbuf);
    if (g->sctx) ggml_free(g->sctx);
    free(g->meta);
    free(g->mask);
}

static int g_backends_new(gco_t *g, ggml_backend_dev_t dev) {
    g->dev = ggml_backend_dev_init(dev, NULL);
    g->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!g->dev || !g->cpu) return -1;
    g_threads(g->dev);
    g_threads(g->cpu);
    return 0;
}

static int g_state_new(gco_t *g, const co_model_t *m) {
    int kvd = m->dkv * m->dhd, cd = m->dh * m->dhd;
    struct ggml_init_params sp = {(size_t)4 * m->n_dec * ggml_tensor_overhead(), NULL, true};
    g->sctx = ggml_init(sp);
    for (int i = 0; i < m->n_dec; i++) {
        g->kc[i] = ggml_new_tensor_2d(g->sctx, GGML_TYPE_F16, kvd, CO_MAX_LEN);
        g->vc[i] = ggml_new_tensor_2d(g->sctx, GGML_TYPE_F16, kvd, CO_MAX_LEN);
        g->xk[i] = ggml_new_tensor_2d(g->sctx, GGML_TYPE_F16, cd, G_S_MAX);
        g->xv[i] = ggml_new_tensor_2d(g->sctx, GGML_TYPE_F16, cd, G_S_MAX);
    }
    g->sbuf = ggml_backend_alloc_ctx_tensors(g->sctx, g->dev);
    if (!g->sbuf) return -1;

    ggml_backend_t backends[2] = {g->dev, g->cpu};
    g->sched = ggml_backend_sched_new(backends, NULL, 2, G_GRAPH_MAX, false, true);
    struct ggml_init_params pp = {ggml_graph_overhead(), NULL, true};
    g->probe_ctx = ggml_init(pp);
    g->probe = ggml_new_graph(g->probe_ctx);
    g->meta_size = ggml_tensor_overhead() * G_GRAPH_MAX + ggml_graph_overhead_custom(G_GRAPH_MAX, false);
    g->meta = malloc(g->meta_size);
    return g->sched && g->meta ? 0 : -1;
}

void co_gpu_free(co_model_t *m) {
    gco_t *g = (gco_t *)m->gpu;
    if (!g) return;
    g_state_free(g);
    if (!g->shares) {
        if (g->wbuf) ggml_backend_buffer_free(g->wbuf);
        if (g->wctx) ggml_free(g->wctx);
        qa_ggml_files_free(g->files);
    }
    if (g->cpu) ggml_backend_free(g->cpu);
    if (g->dev) ggml_backend_free(g->dev);
    free(g);
    m->gpu = NULL;
}

int co_gpu_share(co_model_t *m, const co_model_t *of) {
    const gco_t *g0 = (const gco_t *)of->gpu;
    gco_t *g = (gco_t *)calloc(1, sizeof(*g));
    if (!g) return -1;
    memcpy(g, g0, offsetof(gco_t, shares));
    g->shares = 1;
    m->gpu = g;                   /* cohere_free() frees it, whole or not */
    if (g_backends_new(g, ggml_backend_get_device(g0->dev)) == 0 && g_state_new(g, m) == 0) return 0;
    qa_log("ggml: no GPU memory for another transcription\n");
    return -1;
}

int co_gpu_init(co_model_t *m, void *safetensors) {
    qa_ggml_setup();
    ggml_backend_dev_t dev;
    if (strcasecmp(qwen_device, "gpu") == 0) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (!dev) return -1;
    } else {
        dev = ggml_backend_dev_by_name(qwen_device);
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            qa_log("qa_load: no device named %s\n", qwen_device);
            qa_no_device = 1;
            return -2;
        }
    }
    gco_t *g = (gco_t *)calloc(1, sizeof(*g));
    if (!g) return -1;
    m->gpu = g;
    if (g_backends_new(g, dev) != 0) { co_gpu_free(m); return -1; }
    if (qwen_verbose >= 1) qa_log("GPU: %s\n", ggml_backend_name(g->dev));

    g->files = qa_ggml_files_new(g->dev, safetensors);
    if (!g->files) { co_gpu_free(m); return -1; }
    int D = m->D, C = m->sub_ch, I = m->inter, K = m->ksize, hd = m->hd;
    int Hd = m->Hd;
    size_t n_t = 32 + (size_t)m->n_layers * 40 + (size_t)m->n_dec * 24;
    struct ggml_init_params p = {n_t * ggml_tensor_overhead(), NULL, true};
    g->wctx = ggml_init(p);
    struct ggml_context *c = g->wctx;
    enum ggml_type F16 = GGML_TYPE_F16, F32 = GGML_TYPE_F32;
    g->c0w = ggml_new_tensor_4d(c, F16, 3, 3, 1, C);
    g->c0b = ggml_new_tensor_4d(c, F32, 1, 1, C, 1);
    g->c2w = ggml_new_tensor_4d(c, F32, 3, 3, 1, C);
    g->c2b = ggml_new_tensor_4d(c, F32, 1, 1, C, 1);
    g->c5w = ggml_new_tensor_4d(c, F32, 3, 3, 1, C);
    g->c5b = ggml_new_tensor_4d(c, F32, 1, 1, C, 1);
    g->c3w = qa_ggml_new_w(g->files, c, &m->c3);
    g->c3b = ggml_new_tensor_1d(c, F32, C);
    g->c6w = qa_ggml_new_w(g->files, c, &m->c6);
    g->c6b = ggml_new_tensor_1d(c, F32, C);
    g->pre_out = qa_ggml_new_w(g->files, c, &m->pre_out);
    g->pre_out_b = ggml_new_tensor_1d(c, F32, D);
    g->final_norm = ggml_new_tensor_1d(c, F32, D);
    for (int i = 0; i < m->n_layers; i++) {
        genc_layer_t *G = &g->L[i];
        const co_enc_layer_t *l = &m->L[i];
        G->n_ff1 = ggml_new_tensor_1d(c, F32, D);
        G->n_att = ggml_new_tensor_1d(c, F32, D);
        G->n_conv = ggml_new_tensor_1d(c, F32, D);
        G->n_ff2 = ggml_new_tensor_1d(c, F32, D);
        for (int f = 0; f < 2; f++) {
            G->ff_gate[f] = qa_ggml_new_w(g->files, c, f ? &l->ff2_gate : &l->ff1_gate);
            G->ff_up[f] = qa_ggml_new_w(g->files, c, f ? &l->ff2_up : &l->ff1_up);
            G->ff_gate_b[f] = ggml_new_tensor_1d(c, F32, I);
            G->ff_up_b[f] = ggml_new_tensor_1d(c, F32, I);
            G->ff_down[f] = qa_ggml_new_w(g->files, c, f ? &l->ff2_down : &l->ff1_down);
            G->ff_down_b[f] = ggml_new_tensor_1d(c, F32, D);
        }
        G->wq = qa_ggml_new_w(g->files, c, &l->wq);
        G->wk = qa_ggml_new_w(g->files, c, &l->wk);
        G->wv = qa_ggml_new_w(g->files, c, &l->wv);
        G->wo = qa_ggml_new_w(g->files, c, &l->wo);
        G->wo_b = ggml_new_tensor_1d(c, F32, D);
        G->q_norm = ggml_new_tensor_1d(c, F32, hd);
        G->k_norm = ggml_new_tensor_1d(c, F32, hd);
        G->pw1 = qa_ggml_new_w(g->files, c, &l->pw1);
        G->pw1_b = ggml_new_tensor_1d(c, F32, 2 * D);
        G->pw2 = qa_ggml_new_w(g->files, c, &l->pw2);
        G->pw2_b = ggml_new_tensor_1d(c, F32, D);
        G->dw_wt = ggml_new_tensor_2d(c, F32, K, D);        /* [K, D]: ggml_ssm_conv's layout */
        G->dw_b = ggml_new_tensor_1d(c, F32, D);
    }
    g->emb = ggml_new_tensor_2d(c, F16, Hd, m->vocab);
    g->bridge = qa_ggml_new_w(g->files, c, &m->bridge);
    g->dec_norm = ggml_new_tensor_1d(c, F32, Hd);
    for (int i = 0; i < m->n_dec; i++) {
        gdec_layer_t *G = &g->DL[i];
        const co_dec_layer_t *dl = &m->DL[i];
        G->self_norm = ggml_new_tensor_1d(c, F32, Hd);
        G->cross_norm = ggml_new_tensor_1d(c, F32, Hd);
        G->ffn_norm = ggml_new_tensor_1d(c, F32, Hd);
        G->sq = qa_ggml_new_w(g->files, c, &dl->sq);
        G->sk = qa_ggml_new_w(g->files, c, &dl->sk);
        G->sv = qa_ggml_new_w(g->files, c, &dl->sv);
        G->so = qa_ggml_new_w(g->files, c, &dl->so);
        G->sq_norm = ggml_new_tensor_1d(c, F32, m->dhd);
        G->sk_norm = ggml_new_tensor_1d(c, F32, m->dhd);
        G->cq = qa_ggml_new_w(g->files, c, &dl->cq);
        G->ck = qa_ggml_new_w(g->files, c, &dl->ck);
        G->cv = qa_ggml_new_w(g->files, c, &dl->cv);
        G->co = qa_ggml_new_w(g->files, c, &dl->co);
        G->cq_norm = ggml_new_tensor_1d(c, F32, m->dhd);
        G->ck_norm = ggml_new_tensor_1d(c, F32, m->dhd);
        G->gate = qa_ggml_new_w(g->files, c, &dl->gate);
        G->up = qa_ggml_new_w(g->files, c, &dl->up);
        G->down = qa_ggml_new_w(g->files, c, &dl->down);
    }
    g->wbuf = ggml_backend_alloc_ctx_tensors(c, g->dev);
    if (!g->wbuf) { qa_log("ggml: weight allocation failed\n"); co_gpu_free(m); return -1; }

    int bad = up_f16_from_f32(g->c0w, m->c0_w) | up_f32(g->c0b, m->c0_b) | up_f32(g->c2w, m->c2_w) |
              up_f32(g->c2b, m->c2_b) | up_f32(g->c5w, m->c5_w) | up_f32(g->c5b, m->c5_b) |
              qa_ggml_upload_w(g->files, g->c3w, &m->c3) | up_f32(g->c3b, m->c3_b) | qa_ggml_upload_w(g->files, g->c6w, &m->c6) | up_f32(g->c6b, m->c6_b) |
              qa_ggml_upload_w(g->files, g->pre_out, &m->pre_out) | up_f32(g->pre_out_b, m->pre_out_b) |
              up_f32(g->final_norm, m->final_norm);
    for (int i = 0; i < m->n_layers && !bad; i++) {
        co_enc_layer_t *l = &m->L[i];
        genc_layer_t *G = &g->L[i];
        bad |= up_f32(G->n_ff1, l->n_ff1) | up_f32(G->n_att, l->n_att) | up_f32(G->n_conv, l->n_conv) |
               up_f32(G->n_ff2, l->n_ff2);
        for (int f = 0; f < 2; f++) {
            bad |= qa_ggml_upload_w(g->files, G->ff_gate[f], f ? &l->ff2_gate : &l->ff1_gate) |
                   qa_ggml_upload_w(g->files, G->ff_up[f], f ? &l->ff2_up : &l->ff1_up) |
                   up_f32(G->ff_gate_b[f], f ? l->ff2_gate_b : l->ff1_gate_b) |
                   up_f32(G->ff_up_b[f], f ? l->ff2_up_b : l->ff1_up_b);
            bad |= qa_ggml_upload_w(g->files, G->ff_down[f], f ? &l->ff2_down : &l->ff1_down) |
                   up_f32(G->ff_down_b[f], f ? l->ff2_down_b : l->ff1_down_b);
        }
        bad |= qa_ggml_upload_w(g->files, G->wq, &l->wq) | qa_ggml_upload_w(g->files, G->wk, &l->wk) | qa_ggml_upload_w(g->files, G->wv, &l->wv) | qa_ggml_upload_w(g->files, G->wo, &l->wo) |
               up_f32(G->wo_b, l->wo_b) | up_f32(G->q_norm, l->q_norm) | up_f32(G->k_norm, l->k_norm) |
               qa_ggml_upload_w(g->files, G->pw1, &l->pw1) | up_f32(G->pw1_b, l->pw1_b) | qa_ggml_upload_w(g->files, G->pw2, &l->pw2) |
               up_f32(G->pw2_b, l->pw2_b) | up_f32(G->dw_wt, l->dw_w) | up_f32(G->dw_b, l->dw_b);
    }
    bad |= up_f16_from_bf16(g->emb, m->emb) | qa_ggml_upload_w(g->files, g->bridge, &m->bridge) | up_f32(g->dec_norm, m->dec_norm);
    for (int i = 0; i < m->n_dec && !bad; i++) {
        co_dec_layer_t *l = &m->DL[i];
        gdec_layer_t *G = &g->DL[i];
        bad |= up_f32(G->self_norm, l->self_norm) | up_f32(G->cross_norm, l->cross_norm) |
               up_f32(G->ffn_norm, l->ffn_norm) | qa_ggml_upload_w(g->files, G->sq, &l->sq) | qa_ggml_upload_w(g->files, G->sk, &l->sk) |
               qa_ggml_upload_w(g->files, G->sv, &l->sv) | qa_ggml_upload_w(g->files, G->so, &l->so) | up_f32(G->sq_norm, l->sq_norm) |
               up_f32(G->sk_norm, l->sk_norm) | qa_ggml_upload_w(g->files, G->cq, &l->cq) | qa_ggml_upload_w(g->files, G->ck, &l->ck) |
               qa_ggml_upload_w(g->files, G->cv, &l->cv) | qa_ggml_upload_w(g->files, G->co, &l->co) | up_f32(G->cq_norm, l->cq_norm) |
               up_f32(G->ck_norm, l->ck_norm) | qa_ggml_upload_w(g->files, G->gate, &l->gate) |
               qa_ggml_upload_w(g->files, G->up, &l->up) | qa_ggml_upload_w(g->files, G->down, &l->down);
    }
    if (bad) { qa_log("ggml: weight upload failed\n"); co_gpu_free(m); return -1; }

    if (g_state_new(g, m) != 0) { co_gpu_free(m); return -1; }
    return 0;
}

/* ---- graphs ---- */

static struct ggml_tensor *rms(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static struct ggml_tensor *lin(struct ggml_context *c, struct ggml_tensor *w, struct ggml_tensor *b,
                               struct ggml_tensor *x) {
    struct ggml_tensor *y = ggml_mul_mat(c, w, x);
    return b ? ggml_add(c, y, b) : y;
}

/* [W, H, C] channels as rows -> pointwise conv (mul_mat) + bias + SiLU -> back to [W, H, C] */
static struct ggml_tensor *pointwise(struct ggml_context *c, struct ggml_tensor *x, struct ggml_tensor *w,
                                     struct ggml_tensor *b) {
    int W = (int)x->ne[0], H = (int)x->ne[1], C = (int)x->ne[2];
    struct ggml_tensor *t = ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));       /* [C, W, H] */
    t = ggml_silu(c, lin(c, w, b, ggml_reshape_2d(c, t, C, W * H)));
    t = ggml_reshape_3d(c, t, C, W, H);
    return ggml_cont(c, ggml_permute(c, t, 2, 0, 1, 3));                        /* [W, H, C] */
}

#include <sys/time.h>
static double g_ms(void) { struct timeval tv; gettimeofday(&tv, NULL); return tv.tv_sec * 1e3 + tv.tv_usec / 1e3; }
static double g_t_build, g_t_alloc, g_t_comp, g_t_get; static int g_n_enc;
static double d_t_build, d_t_alloc, d_t_set, d_t_comp, d_t_get; static int d_n;
static int g_prof = -1;   /* QUICKASR_COHERE_PROF=1, for one transcription at a time */
static void g_print(void) {
    qa_log("  gpu encoder: %d calls, build %.0f ms, alloc %.0f ms, compute %.0f ms, read %.0f ms\n", g_n_enc,
           g_t_build, g_t_alloc, g_t_comp, g_t_get);
    qa_log("  gpu decoder: %d calls, build %.0f ms, alloc %.0f ms, inputs %.0f ms, compute %.0f ms, read %.0f ms\n",
           d_n, d_t_build, d_t_alloc, d_t_set, d_t_comp, d_t_get);
}

int co_gpu_encode(co_model_t *m, const float *mel, int T, float **hid) {
    gco_t *g = (gco_t *)m->gpu;
    if (g_prof < 0) { const char *e = getenv("QUICKASR_COHERE_PROF"); g_prof = e && e[0] == '1'; if (g_prof) atexit(g_print); }
    if (m->gpu_failed) return -1;
    double tb = g_ms();
    int D = m->D, H = m->n_heads, hd = m->hd, K = m->ksize, pad = (K - 1) / 2;
    int S = (((T - 1) / 2 + 1 - 1) / 2 + 1 - 1) / 2 + 1;
    if (S > G_S_MAX) { qa_log("cohere gpu: %d frames is too long\n", S); return -1; }
    float eps = m->eps;

    struct ggml_init_params p = {g->meta_size, g->meta, true};
    struct ggml_context *c = ggml_init(p);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, G_GRAPH_MAX, false);

    struct ggml_tensor *in = g->no_subsample ? ggml_new_tensor_2d(c, GGML_TYPE_F32, D, S)
                                             : ggml_new_tensor_4d(c, GGML_TYPE_F32, CO_MEL, T, 1, 1);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, S);
    ggml_set_input(in);
    ggml_set_input(pos);

    struct ggml_tensor *x = in;
    if (!g->no_subsample) {
        /* subsampling: [128, T, 1] -> [64, T1, C] -> [32, T2, C] -> [16, S, C] */
        x = ggml_silu(c, ggml_add(c, ggml_conv_2d(c, g->c0w, in, 2, 2, 1, 1, 1, 1), g->c0b));
        x = ggml_add(c, ggml_conv_2d_dw_direct(c, g->c2w, x, 2, 2, 1, 1, 1, 1), g->c2b);
        x = pointwise(c, x, g->c3w, g->c3b);
        x = ggml_add(c, ggml_conv_2d_dw_direct(c, g->c5w, x, 2, 2, 1, 1, 1, 1), g->c5b);
        x = pointwise(c, x, g->c6w, g->c6b);
        /* [16, S, C] -> [16, C, S] -> [16 * C, S] (feature c * 16 + f) */
        x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
        x = ggml_reshape_2d(c, x, x->ne[0] * x->ne[1], S);
        x = lin(c, g->pre_out, g->pre_out_b, x);                                     /* [D, S] */
    }

    float scale = 1.0f / sqrtf((float)hd);
    struct ggml_tensor *hid_t = NULL;
    for (int li = 0; li < m->n_layers; li++) {
        genc_layer_t *G = &g->L[li];
        for (int half = 0; half < 2; half++) {
            if (half == 1) {
                /* self-attention */
                struct ggml_tensor *h = rms(c, x, G->n_att, eps);
                struct ggml_tensor *q = ggml_reshape_3d(c, ggml_mul_mat(c, G->wq, h), hd, H, S);
                struct ggml_tensor *k = ggml_reshape_3d(c, ggml_mul_mat(c, G->wk, h), hd, H, S);
                struct ggml_tensor *v = ggml_reshape_3d(c, ggml_mul_mat(c, G->wv, h), hd, H, S);
                q = rms(c, q, G->q_norm, eps);
                k = rms(c, k, G->k_norm, eps);
                q = ggml_rope_ext(c, q, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, m->enc_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(c, k, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, m->enc_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                struct ggml_tensor *a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3),
                                                            ggml_permute(c, k, 0, 2, 1, 3),
                                                            ggml_permute(c, v, 0, 2, 1, 3), NULL, scale, 0.0f, 0.0f);
                ggml_prec_set_acc(a, GGML_PREC_F32);
                x = ggml_add(c, x, lin(c, G->wo, G->wo_b, ggml_reshape_2d(c, a, D, S)));
                /* convolution module: pointwise + GLU, depthwise over time (taps), SiLU, pointwise */
                h = lin(c, G->pw1, G->pw1_b, rms(c, x, G->n_conv, eps));               /* [2D, S] */
                struct ggml_tensor *ga = ggml_cont(c, ggml_view_2d(c, h, D, S, h->nb[1], 0));
                struct ggml_tensor *gg = ggml_cont(c, ggml_view_2d(c, h, D, S, h->nb[1], (size_t)D * sizeof(float)));
                struct ggml_tensor *u = ggml_mul(c, ga, ggml_sigmoid(c, gg));
                /* depthwise over time: ggml_ssm_conv on the zero-padded [S + K - 1, D] sequence */
                struct ggml_tensor *up = ggml_pad_ext(c, u, 0, 0, pad, pad, 0, 0, 0, 0);  /* [D, S + K - 1] */
                struct ggml_tensor *sx = ggml_cont(c, ggml_transpose(c, up));            /* [S + K - 1, D] */
                sx = ggml_reshape_3d(c, sx, S + K - 1, D, 1);
                struct ggml_tensor *acc = ggml_reshape_2d(c, ggml_ssm_conv(c, sx, G->dw_wt), D, S);
                acc = ggml_silu(c, ggml_add(c, acc, G->dw_b));
                x = ggml_add(c, x, lin(c, G->pw2, G->pw2_b, acc));
            }
            /* feed-forward, half residual */
            struct ggml_tensor *h = rms(c, x, half ? G->n_ff2 : G->n_ff1, eps), *f;
            f = ggml_swiglu_split(c, lin(c, G->ff_gate[half], G->ff_gate_b[half], h),
                                  lin(c, G->ff_up[half], G->ff_up_b[half], h));
            f = lin(c, G->ff_down[half], G->ff_down_b[half], f);
            x = ggml_add(c, x, ggml_scale(c, f, 0.5f));
        }
        if (hid && li == m->ctc_layer) {
            hid_t = x;
            ggml_set_output(hid_t);
            ggml_build_forward_expand(gf, hid_t);
        }
    }
    x = rms(c, x, g->final_norm, eps);
    /* decoder bridge and every layer's cross-attention K (QK-normed) and V, kept on the device */
    struct ggml_tensor *br = ggml_mul_mat(c, g->bridge, x);                        /* [Hd, S] */
    int dh = m->dh, dhd = m->dhd, cd = dh * dhd;
    for (int i = 0; i < m->n_dec; i++) {
        gdec_layer_t *G = &g->DL[i];
        struct ggml_tensor *kk = rms(c, ggml_reshape_3d(c, ggml_mul_mat(c, G->ck, br), dhd, dh, S), G->ck_norm, eps);
        struct ggml_tensor *vv = ggml_mul_mat(c, G->cv, br);
        size_t row = g->xk[i]->nb[1];
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_reshape_2d(c, kk, cd, S), ggml_view_2d(c, g->xk[i], cd, S, row, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(c, vv, ggml_view_2d(c, g->xv[i], cd, S, row, 0)));
    }

    double ta = g_ms();
    ggml_backend_sched_reset(g->sched);
    if (!ggml_backend_sched_alloc_graph(g->sched, gf)) { ggml_free(c); g_lost(m); return -1; }
    double tc = g_ms();
    if (!g->no_subsample) ggml_backend_tensor_set(in, mel, 0, (size_t)T * CO_MEL * sizeof(float));
    int32_t *pv = (int32_t *)malloc((size_t)S * sizeof(int32_t));
    for (int i = 0; i < S; i++) pv[i] = i;
    ggml_backend_tensor_set(pos, pv, 0, (size_t)S * sizeof(int32_t));
    free(pv);
    if (!g_compute(g, gf)) { ggml_free(c); g_lost(m); return -1; }
    double td = g_ms();
    g_report(g, gf, "encoder");
    if (hid) {
        *hid = NULL;
        if (hid_t) {
            *hid = (float *)malloc((size_t)S * D * sizeof(float));
            ggml_backend_tensor_get(hid_t, *hid, 0, (size_t)S * D * sizeof(float));
        }
    }
    ggml_free(c);
    if (g_prof > 0) { double te = g_ms(); g_t_build += ta - tb; g_t_alloc += tc - ta; g_t_comp += td - tc; g_t_get += te - td; g_n_enc++; }
    g->S = S;
    m->S = S;
    return S;
}

void co_gpu_logits_row(co_model_t *m, int r, float *out) {
    ggml_backend_tensor_get(((gco_t *)m->gpu)->logits, out, (size_t)r * m->vocab * sizeof(float), (size_t)m->vocab * sizeof(float));
}

int co_gpu_decode(co_model_t *m, const int *toks, int n, int pos0, int *best) {
    gco_t *g = (gco_t *)m->gpu;
    int dh = m->dh, dkv = m->dkv, hd = m->dhd, qd = dh * hd, kvd = dkv * hd, cd = dh * hd;
    int kv_len = pos0 + n, S = g->S;
    float eps = m->eps;
    if (m->gpu_failed) return -1;
    double tb = g_ms();
    struct ggml_init_params p = {g->meta_size, g->meta, true};
    struct ggml_context *c = ggml_init(p);
    struct ggml_cgraph *gf = ggml_new_graph_custom(c, G_GRAPH_MAX, false);

    struct ggml_tensor *ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    struct ggml_tensor *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    struct ggml_tensor *mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, kv_len, n);
    ggml_set_input(ids);
    ggml_set_input(pos);
    ggml_set_input(mask);
    struct ggml_tensor *x = ggml_get_rows(c, g->emb, ids);                           /* [Hd, n] */
    float scale = 1.0f / sqrtf((float)hd);
    for (int li = 0; li < m->n_dec; li++) {
        gdec_layer_t *G = &g->DL[li];
        struct ggml_tensor *h = rms(c, x, G->self_norm, eps);
        struct ggml_tensor *q = rms(c, ggml_reshape_3d(c, ggml_mul_mat(c, G->sq, h), hd, dh, n), G->sq_norm, eps);
        struct ggml_tensor *k = rms(c, ggml_reshape_3d(c, ggml_mul_mat(c, G->sk, h), hd, dkv, n), G->sk_norm, eps);
        struct ggml_tensor *v = ggml_mul_mat(c, G->sv, h);
        q = ggml_rope_ext(c, q, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, m->dec_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(c, k, pos, NULL, hd, GGML_ROPE_TYPE_NEOX, 0, m->dec_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        size_t row = g->kc[li]->nb[1];
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_reshape_2d(c, k, kvd, n),
                                              ggml_view_2d(c, g->kc[li], kvd, n, row, (size_t)pos0 * row)));
        ggml_build_forward_expand(gf, ggml_cpy(c, v, ggml_view_2d(c, g->vc[li], kvd, n, row, (size_t)pos0 * row)));
        struct ggml_tensor *kk = ggml_permute(c, ggml_view_3d(c, g->kc[li], hd, dkv, kv_len,
                                                              (size_t)hd * sizeof(ggml_fp16_t), row, 0), 0, 2, 1, 3);
        struct ggml_tensor *vv = ggml_permute(c, ggml_view_3d(c, g->vc[li], hd, dkv, kv_len,
                                                              (size_t)hd * sizeof(ggml_fp16_t), row, 0), 0, 2, 1, 3);
        struct ggml_tensor *a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kk, vv, mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        x = ggml_add(c, x, ggml_mul_mat(c, G->so, ggml_reshape_2d(c, a, qd, n)));
        /* cross-attention over the S encoder frames */
        h = rms(c, x, G->cross_norm, eps);
        q = rms(c, ggml_reshape_3d(c, ggml_mul_mat(c, G->cq, h), hd, dh, n), G->cq_norm, eps);
        size_t xrow = g->xk[li]->nb[1];
        kk = ggml_permute(c, ggml_view_3d(c, g->xk[li], hd, dh, S, (size_t)hd * sizeof(ggml_fp16_t), xrow, 0), 0, 2, 1, 3);
        vv = ggml_permute(c, ggml_view_3d(c, g->xv[li], hd, dh, S, (size_t)hd * sizeof(ggml_fp16_t), xrow, 0), 0, 2, 1, 3);
        a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kk, vv, NULL, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        x = ggml_add(c, x, ggml_mul_mat(c, G->co, ggml_reshape_2d(c, a, cd, n)));
        /* SwiGLU */
        h = rms(c, x, G->ffn_norm, eps);
        x = ggml_add(c, x, ggml_mul_mat(c, G->down, ggml_swiglu_split(c, ggml_mul_mat(c, G->gate, h),
                                                                      ggml_mul_mat(c, G->up, h))));
    }
    struct ggml_tensor *lg = ggml_mul_mat(c, g->emb, rms(c, x, g->dec_norm, eps));   /* [vocab, n] */
    struct ggml_tensor *am = ggml_argmax(c, lg);                                     /* [n] i32 */
    ggml_set_output(lg);
    ggml_set_output(am);
    ggml_build_forward_expand(gf, am);

    double ta = g_ms();
    ggml_backend_sched_reset(g->sched);
    if (!ggml_backend_sched_alloc_graph(g->sched, gf)) { ggml_free(c); g_lost(m); return -1; }
    double ts = g_ms();
    ggml_backend_tensor_set(ids, toks, 0, (size_t)n * sizeof(int32_t));
    int32_t pv[64];
    for (int i = 0; i < n; i++) pv[i] = pos0 + i;
    ggml_backend_tensor_set(pos, pv, 0, (size_t)n * sizeof(int32_t));
    size_t mn = (size_t)n * kv_len;
    if (mn > g->mask_cap) {
        free(g->mask);
        g->mask = (ggml_fp16_t *)malloc(mn * sizeof(ggml_fp16_t));
        g->mask_cap = g->mask ? mn : 0;
        if (!g->mask) { ggml_free(c); g_lost(m); return -1; }
    }
    const uint16_t neg_inf = 0xFC00, zero = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < kv_len; j++) memcpy(&g->mask[(size_t)i * kv_len + j], j <= pos0 + i ? &zero : &neg_inf, 2);
    ggml_backend_tensor_set(mask, g->mask, 0, mn * sizeof(ggml_fp16_t));
    double tc = g_ms();
    if (!g_compute(g, gf)) { ggml_free(c); g_lost(m); return -1; }
    double td = g_ms();
    g_report(g, gf, "decoder");
    ggml_backend_tensor_get(am, best, 0, (size_t)n * sizeof(int32_t));
    double te = g_ms();
    if (g_prof > 0) { d_t_build += ta - tb; d_t_alloc += ts - ta; d_t_set += tc - ts; d_t_comp += td - tc; d_t_get += te - td; d_n++; }
    g->logits = lg;
    ggml_free(c);
    return 0;
}

/* ---- warmup ---- */

/* As for Qwen3-ASR (qwen_ggml.c, "Warmup"): run a model cut to two layers (the first
 * with the CTC output, the second without) densely over the shapes that pick Vulkan
 * pipelines: tokens per batch, cache length, encoder frames. */

#define G_WARM_SUBSAMPLE 64       /* frames up to which the convolutions run too: they need much
                                   * memory on long windows, where their pipelines are the same */
typedef struct { int S, n, len; } g_shape_t;   /* n = 0: encoder over S frames */

typedef struct {
    const co_model_t *m;
    const g_shape_t *shapes;
    qa_warm_t run;                /* shared by the threads */
} g_warm_t;

static void *g_warm_worker(void *arg) {
    g_warm_t *w = (g_warm_t *)arg;
    co_model_t *m = (co_model_t *)cohere_share(w->m);
    float *mel = (float *)calloc((size_t)G_WARM_SUBSAMPLE * 8 * CO_MEL, sizeof(float)), *hid;
    int toks[64] = {0}, best[64], ok = m && mel;
    for (int k; ok && (k = qa_warm_next(&w->run)) >= 0; ) {
        gco_t *g = (gco_t *)m->gpu;
        const g_shape_t *s = &w->shapes[k];
        if (s->n > 0) {
            g->S = s->S;
            ok = co_gpu_decode(m, toks, s->n, s->len - s->n, best) == 0;
            continue;
        }
        g->no_subsample = s->S > G_WARM_SUBSAMPLE;
        ok = co_gpu_encode(m, mel, s->S * 8, NULL) > 0 && co_gpu_encode(m, mel, s->S * 8, &hid) > 0;
        if (ok) free(hid);
    }
    if (!ok) __atomic_store_n(&w->run.failed, 1, __ATOMIC_RELAXED);
    free(mel);
    cohere_free(m);
    return NULL;
}

int co_gpu_warmup(co_model_t *m, int max_batch) {
    static const int frames[] = {1, 2, 3, 4, 5, 6, 7, 8, 13, 16, 25, 32, 50, 64, 100, 128, 175, 256, 438};
    static const int cache[] = {1, 16, 24, 32, 50, 64, 100, 128, 200, 256, 384, 511};
    static const int cross[] = {13, 32, 100, 256, 438};
#define N_OF(a) (int)(sizeof(a) / sizeof(*(a)))
    if (max_batch > 64) return -1;
    g_shape_t *shapes = (g_shape_t *)malloc((N_OF(frames) + (size_t)N_OF(cross) * N_OF(cache) * max_batch) * sizeof(*shapes));
    if (!shapes) return -1;
    int n = 0;
    for (int i = 0; i < N_OF(frames); i++) shapes[n++] = (g_shape_t){frames[i], 0, 0};
    for (int s = 0; s < N_OF(cross); s++)
        for (int k = 0; k < N_OF(cache); k++)
            for (int b = 1; b <= max_batch; b++)
                shapes[n++] = (g_shape_t){cross[s], b, cache[k] > b ? cache[k] : b};
    g_warm_t w = {m, shapes, {.n = n}};
    int rc = qa_warm_run(&w.run, g_warm_worker, &w);
    free(shapes);
    return rc;
}

#endif /* USE_GGML */
