//go:build !quickasr_system

/*
 * cohere_asr.c - Cohere Transcribe 2 (cohere-transcribe-2.0, -nano)
 *
 * Front end (NeMo style, as transformers' CohereAsrFeatureExtractor):
 *   dither 1e-5 -> preemphasis 0.97 -> STFT (n_fft 512, Hann 400 centered, hop 160, zero pad)
 *   -> power -> 128 Slaney mel -> ln(x + 2^-24) -> per-bin mean/std over the clip
 * Encoder (FastConformer):
 *   Conv2D 3x3/2 (1->C) SiLU, 2x [depthwise 3x3/2 + pointwise 1x1, SiLU] (time/8, mel/8)
 *   -> Linear(C*16 -> D); N macaron blocks, pre-RMSNorm:
 *   x += FF1/2; x += MHSA (QK RMSNorm per head, RoPE, full attention); x += Conv; x += FF2/2
 *   Conv module: pointwise(D->2D) GLU, depthwise k (BatchNorm folded in), SiLU, pointwise.
 *   Final RMSNorm.
 * Decoder: Linear bridge (D -> Hd), L layers of pre-RMSNorm
 *   causal GQA self-attention (QK norm, RoPE) / cross-attention (QK norm) / SwiGLU,
 *   final RMSNorm, logits tied to the token embedding.
 * Prompt: ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|lang|>
 */

#include "quickasr_gguf.h"
#include "cohere_asr.h"
#include "cohere_asr_impl.h"
#include "quickasr_subtitle.h"
#include "qwen_asr.h"
#include "quickasr_kernels.h"
#include "quickasr_safetensors.h"
#include "quickasr_draft.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/time.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>


/* ========================================================================
 * Small JSON helpers (config.json, tokenizer.json)
 * ======================================================================== */

static const char *js_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    return p;
}

/* p at the opening quote; returns the char after the closing quote. */
static const char *js_skip_string(const char *p, const char *end) {
    p++;
    while (p < end && *p != '"') p += (*p == '\\') ? 2 : 1;
    return p < end ? p + 1 : end;
}

static const char *js_skip_value(const char *p, const char *end) {
    p = js_ws(p, end);
    if (p >= end) return end;
    if (*p == '"') return js_skip_string(p, end);
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (p < end) {
            if (*p == '"') { p = js_skip_string(p, end); continue; }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') { depth--; if (depth == 0) return p + 1; }
            p++;
        }
        return end;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']') p++;
    return p;
}

static void utf8_put(char **o, unsigned cp) {
    char *s = *o;
    if (cp < 0x80) *s++ = (char)cp;
    else if (cp < 0x800) { *s++ = (char)(0xC0 | (cp >> 6)); *s++ = (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        *s++ = (char)(0xE0 | (cp >> 12)); *s++ = (char)(0x80 | ((cp >> 6) & 0x3F));
        *s++ = (char)(0x80 | (cp & 0x3F));
    } else {
        *s++ = (char)(0xF0 | (cp >> 18)); *s++ = (char)(0x80 | ((cp >> 12) & 0x3F));
        *s++ = (char)(0x80 | ((cp >> 6) & 0x3F)); *s++ = (char)(0x80 | (cp & 0x3F));
    }
    *o = s;
}

static unsigned hex4(const char *p) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v = v * 16 + (unsigned)(c >= '0' && c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
    }
    return v;
}

/* Decode the JSON string at p (opening quote) into a malloc'd UTF-8 string. */
static char *js_string(const char *p, const char *end, const char **after) {
    const char *q = js_skip_string(p, end);
    if (after) *after = q;
    char *out = (char *)malloc((size_t)(q - p) * 2 + 4);
    if (!out) return NULL;
    char *o = out;
    for (p++; p < q - 1; p++) {
        if (*p != '\\') { *o++ = *p; continue; }
        p++;
        switch (*p) {
        case 'n': *o++ = '\n'; break;
        case 't': *o++ = '\t'; break;
        case 'r': *o++ = '\r'; break;
        case 'b': *o++ = '\b'; break;
        case 'f': *o++ = '\f'; break;
        case 'u': {
            unsigned cp = hex4(p + 1);
            p += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && p + 6 < q && p[1] == '\\' && p[2] == 'u') {
                unsigned lo = hex4(p + 3);
                if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; }
            }
            utf8_put(&o, cp);
            break;
        }
        default: *o++ = *p; break;
        }
    }
    *o = '\0';
    return out;
}

/* Value of `key` among the direct members of the object starting at obj ('{'). */
static const char *js_get(const char *obj, const char *end, const char *key) {
    if (!obj) return NULL;
    const char *p = js_ws(obj, end);
    if (p >= end || *p != '{') return NULL;
    const char *oend = js_skip_value(p, end);
    p++;
    size_t klen = strlen(key);
    while (p < oend) {
        p = js_ws(p, oend);
        if (*p == '}') break;
        if (*p != '"') { p++; continue; }
        const char *ks = p + 1;
        const char *ke = js_skip_string(p, oend) - 1;
        p = js_ws(ke + 1, oend);
        if (*p != ':') return NULL;
        p = js_ws(p + 1, oend);
        if ((size_t)(ke - ks) == klen && memcmp(ks, key, klen) == 0) return p;
        p = js_skip_value(p, oend);
        p = js_ws(p, oend);
        if (*p == ',') p++;
    }
    return NULL;
}

static double js_num(const char *obj, const char *end, const char *key, double dflt) {
    const char *v = js_get(obj, end, key);
    if (!v || !(*v == '-' || (*v >= '0' && *v <= '9'))) return dflt;
    return strtod(v, NULL);
}

/* ========================================================================
 * Model
 * ======================================================================== */


/* Codes of quickasr_lang.h; their <|code|> token is the last of the prompt */
static const char *const CO_LANGS[] = {
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
};
#define CO_N_LANGS ((int)(sizeof(CO_LANGS) / sizeof(CO_LANGS[0])))

static double now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

int cohere_is_model_dir(const char *model_dir) {
    size_t n = 0;
    char *js = qa_model_text(model_dir, "config.json", &n);
    if (!js) return 0;
    const char *v = js_get(js, js + n, "model_type");
    int yes = v && strncmp(v, "\"cohere_asr_v2\"", 15) == 0;
    free(js);
    return yes;
}

/* ---- weight loading ---- */

static const safetensor_t *co_find(multi_safetensors_t *ms, const char *name, safetensors_file_t **sf) {
    const safetensor_t *t = multi_safetensors_find(ms, name, sf);
    if (!t) qa_log("cohere: weight not found: %s\n", name);
    return t;
}

static float *co_bf16_to_f32(const uint16_t *b, size_t n) {
    float *f = (float *)malloc(n * sizeof(float));
    if (!f || !b) { free(f); return NULL; }
    uint32_t *d = (uint32_t *)(void *)f;
    for (size_t i = 0; i < n; i++) d[i] = (uint32_t)b[i] << 16;
    return f;
}

static float *co_f32(multi_safetensors_t *ms, const char *name) {
    safetensors_file_t *sf = NULL;
    const safetensor_t *t = co_find(ms, name, &sf);
    if (!t) return NULL;
    if (!safetensor_is_bf16(t)) return safetensors_get_f32(sf, t);
    return co_bf16_to_f32(safetensors_get_bf16_direct(sf, t), (size_t)safetensor_numel(t));
}

static uint16_t *co_bf16(multi_safetensors_t *ms, const char *name) {
    safetensors_file_t *sf = NULL;
    const safetensor_t *t = co_find(ms, name, &sf);
    if (!t) return NULL;
    uint16_t *h = safetensors_get_bf16_direct(sf, t);
    if (!h) qa_log("cohere: %s is not bf16\n", name);
    return h;
}

static int co_weight(multi_safetensors_t *ms, qwen_w_t *w, const char *name, int out, int in) {
    return qa_load_w(ms, name, out, in, w, "cohere");
}

/* QUICKASR_ENC_F32: f32 copies of the encoder's matrices, for an encoder on the CPU.
 * Without them every call converts the bf16 ones. Gate and up become one [2I, D] matrix. 0 on success; cohere_free() frees them either way. */
static int co_encoder_expand_f32(co_model_t *m) {
    if (qwen_q8_set(&m->L[0].wq.q)) return 0;   /* int8 weights stay int8 */
    m->enc_f32 = 1;
    qwen_w_t *top[] = {&m->c3, &m->c6, &m->pre_out, &m->ctc_w};
    for (int k = 0; k < 4; k++)
        if (top[k]->h && !(top[k]->f = co_bf16_to_f32(top[k]->h, (size_t)top[k]->out * top[k]->in))) return -1;
    size_t I = (size_t)m->inter, D = (size_t)m->D;
    for (int i = 0; i < m->n_layers; i++) {
        co_enc_layer_t *l = &m->L[i];
        qwen_w_t *ws[] = {&l->ff1_down, &l->ff2_down, &l->wq, &l->wk, &l->wv, &l->wo, &l->pw1, &l->pw2};
        for (size_t j = 0; j < sizeof(ws) / sizeof(ws[0]); j++)
            if (!(ws[j]->f = co_bf16_to_f32(ws[j]->h, (size_t)ws[j]->out * ws[j]->in))) return -1;
        for (int f = 0; f < 2; f++) {
            const uint16_t *src[2] = {f ? l->ff2_gate.h : l->ff1_gate.h, f ? l->ff2_up.h : l->ff1_up.h};
            const float *b[2] = {f ? l->ff2_gate_b : l->ff1_gate_b, f ? l->ff2_up_b : l->ff1_up_b};
            float *w = (float *)malloc(2 * I * D * sizeof(float)), *wb = (float *)malloc(2 * I * sizeof(float));
            qwen_w_t *gu = f ? &l->ff2_gu : &l->ff1_gu;
            gu->f = w; gu->out = 2 * m->inter; gu->in = m->D;
            *(f ? &l->ff2_gu_b : &l->ff1_gu_b) = wb;
            if (!w || !wb) return -1;
            for (int k = 0; k < 2; k++) {
                uint32_t *d = (uint32_t *)(void *)(w + (size_t)k * I * D);
                for (size_t j = 0; j < I * D; j++) d[j] = (uint32_t)src[k][j] << 16;
                memcpy(wb + (size_t)k * I, b[k], I * sizeof(float));
            }
        }
    }
    return 0;
}


static int parse_config(co_model_t *m, const char *model_dir) {
    size_t n = 0;
    char *js = qa_model_text(model_dir, "config.json", &n);
    if (!js) return -1;
    const char *end = js + n;
    const char *e = js_get(js, end, "encoder_config");
    const char *d = js_get(js, end, "decoder_config");
    const char *a = js_get(js, end, "alignment_head_config");
    if (!e || !d) { free(js); return -1; }
    m->D = (int)js_num(e, end, "hidden_size", 0);
    m->n_layers = (int)js_num(e, end, "num_hidden_layers", 0);
    m->n_heads = (int)js_num(e, end, "num_attention_heads", 0);
    m->inter = (int)js_num(e, end, "intermediate_size", 0);
    m->ksize = (int)js_num(e, end, "conv_kernel_size", 9);
    m->sub_ch = (int)js_num(e, end, "subsampling_conv_channels", 256);
    m->eps = (float)js_num(e, end, "rms_norm_eps", 1e-6);
    m->enc_theta = (float)js_num(js_get(e, end, "rope_parameters"), end, "rope_theta", 10000.0);
    m->hd = m->n_heads ? m->D / m->n_heads : 0;
    m->Hd = (int)js_num(d, end, "hidden_size", 0);
    m->n_dec = (int)js_num(d, end, "num_hidden_layers", 0);
    m->dh = (int)js_num(d, end, "num_attention_heads", 0);
    m->dkv = (int)js_num(d, end, "num_key_value_heads", m->dh);
    m->dhd = (int)js_num(d, end, "head_dim", m->dh ? m->Hd / m->dh : 0);
    m->dinter = (int)js_num(d, end, "intermediate_size", 0);
    m->vocab = (int)js_num(d, end, "vocab_size", 0);
    m->dec_theta = (float)js_num(js_get(d, end, "rope_parameters"), end, "rope_theta", 10000.0);
    m->ctc_layer = a ? (int)js_num(a, end, "word_timestamp_layer", 8) : 8;
    free(js);
    if (m->D <= 0 || m->n_layers <= 0 || m->n_layers > CO_MAX_ENC_LAYERS || m->Hd <= 0 ||
        m->n_dec <= 0 || m->n_dec > CO_MAX_DEC_LAYERS || m->vocab <= 0 || m->hd * m->n_heads != m->D) {
        qa_log("cohere: unexpected config.json\n");
        return -1;
    }
    return 0;
}

static int load_tokenizer(co_model_t *m, const char *model_dir) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/tokenizer.json", model_dir);
    size_t n = 0;
    char *js = qa_model_text(model_dir, "tokenizer.json", &n);
    if (!js) { qa_log("cohere: cannot read %s\n", path); return -1; }
    const char *end = js + n;
    const char *model = js_get(js, end, "model");
    const char *vocab = js_get(model, end, "vocab");
    if (!vocab || *vocab != '{') { free(js); return -1; }
    m->pieces = (char **)calloc((size_t)m->vocab, sizeof(char *));
    m->byte_of = (short *)malloc((size_t)m->vocab * sizeof(short));
    for (int i = 0; i < m->vocab; i++) m->byte_of[i] = -1;
    char **raw = (char **)calloc((size_t)m->vocab, sizeof(char *));
    const char *vend = js_skip_value(vocab, end);
    const char *p = vocab + 1;
    while (p < vend) {
        p = js_ws(p, vend);
        if (*p != '"') { p++; continue; }
        const char *after;
        char *key = js_string(p, vend, &after);
        p = js_ws(after, vend);
        if (*p == ':') p++;
        long id = strtol(p, (char **)&p, 10);
        if (id >= 0 && id < m->vocab && !raw[id]) raw[id] = key;
        else free(key);
        p = js_ws(p, vend);
        if (*p == ',') p++;
    }
    free(js);

    m->tok_eos = m->tok_space = m->tok_ctx = m->tok_sot = m->tok_pnc = -1;
    m->tok_verbatim = m->tok_clean = m->tok_unklang = -1;
    m->n_special = 0;
    for (int i = 0; i < m->vocab; i++) {
        const char *s = raw[i];
        if (!s) continue;
        size_t l = strlen(s);
        int special = (s[0] == '<' && l > 2 && s[l - 1] == '>' &&
                       !(l == 6 && s[1] == '0' && s[2] == 'x'));
        if (special && i + 1 > m->n_special) m->n_special = i + 1;
        if (!strcmp(s, "<|endoftext|>")) m->tok_eos = i;
        else if (!strcmp(s, "\xE2\x96\x81")) m->tok_space = i;
        else if (!strcmp(s, "<|startofcontext|>")) m->tok_ctx = i;
        else if (!strcmp(s, "<|startoftranscript|>")) m->tok_sot = i;
        else if (!strcmp(s, "<|pnc|>")) m->tok_pnc = i;
        else if (!strcmp(s, "<|verbatim|>")) m->tok_verbatim = i;
        else if (!strcmp(s, "<|clean|>")) m->tok_clean = i;
        else if (!strcmp(s, "<|unklang|>")) m->tok_unklang = i;
        if (special) continue;
        if (l == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            m->byte_of[i] = (short)(hex4((char[]){'0', '0', s[3], s[4]}) & 0xFF);
            continue;
        }
        /* replace ▁ (E2 96 81) with ' ' */
        char *o = (char *)malloc(l + 1), *q = o;
        for (size_t k = 0; k < l;) {
            if (k + 2 < l + 0 && (unsigned char)s[k] == 0xE2 && (unsigned char)s[k + 1] == 0x96 &&
                (unsigned char)s[k + 2] == 0x81) { *q++ = ' '; k += 3; }
            else *q++ = s[k++];
        }
        *q = '\0';
        m->pieces[i] = o;
    }
    m->special = (char **)calloc((size_t)(m->n_special + 1), sizeof(char *));
    for (int i = 0; i < m->n_special; i++) { m->special[i] = raw[i]; raw[i] = NULL; }
    for (int i = 0; i < m->vocab; i++) free(raw[i]);
    free(raw);
    if (m->tok_eos < 0 || m->tok_space < 0 || m->tok_ctx < 0 || m->tok_sot < 0 || m->tok_pnc < 0 ||
        m->tok_verbatim < 0 || m->tok_unklang < 0) {
        qa_log("cohere: tokenizer.json lacks the prompt tokens\n");
        return -1;
    }
    return 0;
}

static int lang_token(const co_model_t *m, const char *code) {
    char want[16];
    snprintf(want, sizeof(want), "<|%s|>", code);
    for (int i = 0; i < m->n_special; i++)
        if (m->special[i] && !strcmp(m->special[i], want)) return i;
    return -1;
}

/* ---- mel filters (transformers' mel_filter_bank, slaney scale and norm) ---- */

static double hz_to_mel(double f) {
    double m = 3.0 * f / 200.0;
    if (f >= 1000.0) m = 15.0 + log(f / 1000.0) * (27.0 / log(6.4));
    return m;
}

static double mel_to_hz(double m) {
    double f = 200.0 * m / 3.0;
    if (m >= 15.0) f = 1000.0 * exp(log(6.4) / 27.0 * (m - 15.0));
    return f;
}

static void build_mel(co_model_t *m) {
    double ff[CO_MEL + 2];
    double mmax = hz_to_mel(8000.0);
    for (int i = 0; i < CO_MEL + 2; i++) ff[i] = mel_to_hz(mmax * i / (CO_MEL + 1));
    m->mel_fb = (float *)calloc((size_t)CO_MEL * CO_NFREQ, sizeof(float));
    for (int k = 0; k < CO_NFREQ; k++) {
        double f = 8000.0 * k / (CO_NFREQ - 1);
        for (int j = 0; j < CO_MEL; j++) {
            double down = -(ff[j] - f) / (ff[j + 1] - ff[j]);
            double up = (ff[j + 2] - f) / (ff[j + 2] - ff[j + 1]);
            double v = down < up ? down : up;
            if (v < 0) v = 0;
            v *= 2.0 / (ff[j + 2] - ff[j]);
            m->mel_fb[(size_t)j * CO_NFREQ + k] = (float)v;
        }
    }
    memset(m->hann, 0, sizeof(m->hann));
    int off = (CO_NFFT - CO_WIN) / 2;
    for (int i = 0; i < CO_WIN; i++)
        m->hann[off + i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * i / (CO_WIN - 1)));
    for (int i = 0; i < CO_NFFT / 2; i++) {
        m->tw_re[i] = (float)cos(-2.0 * M_PI * i / CO_NFFT);
        m->tw_im[i] = (float)sin(-2.0 * M_PI * i / CO_NFFT);
    }
}

static void fft512(const co_model_t *m, float *re, float *im) {
    int n = CO_NFFT;
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; k++) {
                float wr = m->tw_re[k * step], wi = m->tw_im[k * step];
                float xr = re[i + k + half], xi = im[i + k + half];
                float tr = xr * wr - xi * wi, ti = xr * wi + xi * wr;
                re[i + k + half] = re[i + k] - tr; im[i + k + half] = im[i + k] - ti;
                re[i + k] += tr; im[i + k] += ti;
            }
        }
    }
}

/* ---- threading: split [0, n) over the kernel pool ---- */
typedef void (*co_range_fn)(void *arg, int start, int end);
typedef struct { co_range_fn f; void *arg; int n; } co_par_t;
static void co_par_worker(int tid, int nt, void *arg) {
    co_par_t *p = (co_par_t *)arg;
    int s = (int)((long long)p->n * tid / nt), e = (int)((long long)p->n * (tid + 1) / nt);
    if (e > s) p->f(p->arg, s, e);
}
static void co_par(co_range_fn f, void *arg, int n) {
    co_par_t p = {f, arg, n};
    if (n < 2) { if (n > 0) f(arg, 0, n); return; }
    qwen_parallel_for(co_par_worker, &p);
}

typedef struct { const co_model_t *m; const float *x; int n; float *mel; } co_melf_t;
static void mel_frames(void *arg, int t0, int t1) {
    co_melf_t *a = (co_melf_t *)arg;
    const co_model_t *m = a->m;
    const float *x = a->x;
    int n = a->n;
    float *mel = a->mel;
    float re[CO_NFFT], im[CO_NFFT], pw[CO_NFREQ];
    for (int t = t0; t < t1; t++) {
        int start = t * CO_HOP - CO_NFFT / 2;
        for (int i = 0; i < CO_NFFT; i++) {
            int s = start + i;
            float v = 0.0f;
            if (s >= 0 && s < n) v = s == 0 ? x[0] : x[s] - 0.97f * x[s - 1];
            re[i] = v * m->hann[i];
            im[i] = 0.0f;
        }
        fft512(m, re, im);
        for (int k = 0; k < CO_NFREQ; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
        for (int j = 0; j < CO_MEL; j++) {
            const float *fb = m->mel_fb + (size_t)j * CO_NFREQ;
            float s = 0.0f;
            for (int k = 0; k < CO_NFREQ; k++) s += fb[k] * pw[k];
            mel[(size_t)t * CO_MEL + j] = logf(s + 5.9604645e-08f);
        }
    }
}

/* The noise the reference adds to the audio (1e-5, below a 16-bit step). Without it the
 * features of digital silence are all zero, which the model has never seen: it writes
 * text for them. Fixed by the position in the clip, so that a stream window that only
 * grew keeps its features. */
static const float *co_dither(co_model_t *m) {
    if (m->dither) return m->dither;
    float *d = (float *)malloc(CO_DITHER_N * sizeof(float));
    if (!d) return NULL;
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < CO_DITHER_N; i += 2) {
        double u[2];
        for (int k = 0; k < 2; k++) {   /* xorshift64* */
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            u[k] = (double)((s * 0x2545F4914F6CDD1Dull) >> 11) / 9007199254740992.0;
        }
        double r = 1e-5 * sqrt(-2.0 * log(1.0 - u[0]));
        d[i] = (float)(r * cos(2.0 * M_PI * u[1]));
        d[i + 1] = (float)(r * sin(2.0 * M_PI * u[1]));
    }
    return m->dither = d;
}

/* [T, 128] normalized log-mel, T = n / 160 (the frames the HF extractor marks valid). */
static float *co_mel(co_model_t *m, const float *x, int n, int *out_T) {
    int T = n / CO_HOP;
    *out_T = T;
    if (T < 2) return NULL;
    const float *dither = co_dither(m);
    float *mel = (float *)malloc((size_t)T * CO_MEL * sizeof(float)), *xd = (float *)malloc((size_t)n * sizeof(float));
    if (!dither || !mel || !xd) { free(mel); free(xd); return NULL; }
    for (int i = 0; i < n; i++) xd[i] = x[i] + dither[i % CO_DITHER_N];
    co_melf_t mf = {m, xd, n, mel};
    co_par(mel_frames, &mf, T);
    free(xd);
    for (int j = 0; j < CO_MEL; j++) {
        double mean = 0.0, var = 0.0;
        for (int t = 0; t < T; t++) mean += mel[(size_t)t * CO_MEL + j];
        mean /= T;
        for (int t = 0; t < T; t++) {
            double d = mel[(size_t)t * CO_MEL + j] - mean;
            var += d * d;
        }
        float sd = (float)sqrt(var / (T - 1)) + 1e-5f;
        for (int t = 0; t < T; t++) {
            float *v = &mel[(size_t)t * CO_MEL + j];
            *v = (float)((*v - mean) / sd);
        }
    }
    return mel;
}

/* ---- encoder ---- */


typedef struct { float *y; const float *a, *b; int width; } co_silu_t;
static void silu_rows(void *arg, int s, int e) {
    co_silu_t *t = (co_silu_t *)arg;
    size_t o = (size_t)s * t->width;
    qwen_silu_mul_range(t->y + o, t->a + o, t->b ? t->b + o : NULL, (e - s) * t->width);
}
/* y = SiLU(a) * b over rows x width (b may be NULL; y may alias a) */
static void par_silu_mul(float *y, const float *a, const float *b, int rows, int width) {
    co_silu_t t = {y, a, b, width};
    co_par(silu_rows, &t, rows);
}
static void silu_n(float *x, size_t n) {
    int w = 1024;
    par_silu_mul(x, x, NULL, (int)(n / w), w);
    if (n % w) qwen_silu_mul_range(x + n - n % w, x + n - n % w, NULL, (int)(n % w));
}

/* conv0: 3x3 stride 2 pad 1, 1 -> C channels, mel [T][128] -> channels-last [H1][64][C], SiLU */
typedef struct { float *out; const float *in, *wt, *b; int T, H1, C; } co_conv0_t;
static void conv0_rows(void *arg, int s, int e) {
    co_conv0_t *t = (co_conv0_t *)arg;
    int C = t->C, W = CO_MEL, W1 = CO_MEL / 2;
    for (int oh = s; oh < e; oh++) {
        for (int ow = 0; ow < W1; ow++) {
            float *o = t->out + ((size_t)oh * W1 + ow) * C;
            memcpy(o, t->b, (size_t)C * sizeof(float));
            for (int kh = 0; kh < 3; kh++) {
                int ih = 2 * oh - 1 + kh;
                if (ih < 0 || ih >= t->T) continue;
                for (int kw = 0; kw < 3; kw++) {
                    int iw = 2 * ow - 1 + kw;
                    if (iw < 0 || iw >= W) continue;
                    float v = t->in[(size_t)ih * W + iw];
                    const float *w = t->wt + (kh * 3 + kw) * C;
                    for (int c = 0; c < C; c++) o[c] += v * w[c];
                }
            }
        }
        size_t base = (size_t)oh * W1 * C;
        qwen_silu_mul_range(t->out + base, t->out + base, NULL, W1 * C);
    }
}

/* depthwise 3x3, stride 2, pad 1, channels-last: in [H][W][C] -> out [H2][W2][C]; wt is [9][C] */
typedef struct { float *out; const float *in, *wt, *b; int H, W, C; } co_dw_t;
static void dw_rows(void *arg, int s, int e) {
    co_dw_t *t = (co_dw_t *)arg;
    int C = t->C, W2 = (t->W - 1) / 2 + 1;
    for (int oh = s; oh < e; oh++) {
        for (int ow = 0; ow < W2; ow++) {
            float *o = t->out + ((size_t)oh * W2 + ow) * C;
            memcpy(o, t->b, (size_t)C * sizeof(float));
            for (int kh = 0; kh < 3; kh++) {
                int ih = 2 * oh - 1 + kh;
                if (ih < 0 || ih >= t->H) continue;
                for (int kw = 0; kw < 3; kw++) {
                    int iw = 2 * ow - 1 + kw;
                    if (iw < 0 || iw >= t->W) continue;
                    const float *src = t->in + ((size_t)ih * t->W + iw) * C;
                    const float *w = t->wt + (kh * 3 + kw) * C;
                    for (int c = 0; c < C; c++) o[c] += w[c] * src[c];
                }
            }
        }
    }
}
static void dw3x3s2(float *out, const float *in, const float *wt, const float *b, int H, int W, int C) {
    co_dw_t t = {out, in, wt, b, H, W, C};
    co_par(dw_rows, &t, (H - 1) / 2 + 1);
}

/* g[r] = SiLU(gu[r][0:I]) * gu[r][I:2I] */
typedef struct { float *g; const float *gu; int I; } co_gu_t;
static void gu_rows(void *arg, int s0, int e0) {
    co_gu_t *t = (co_gu_t *)arg;
    for (int r = s0; r < e0; r++)
        qwen_silu_mul_range(t->g + (size_t)r * t->I, t->gu + (size_t)r * 2 * t->I, t->gu + (size_t)r * 2 * t->I + t->I, t->I);
}

/* conv module middle: GLU over [S, 2D] -> [S, D], then depthwise conv over time (k, pad (k-1)/2) */
typedef struct { const float *in; float *out; int D; } co_glu_t;
static void glu_rows(void *arg, int s, int e) {
    co_glu_t *t = (co_glu_t *)arg;
    int D = t->D;
    for (int r = s; r < e; r++) {
        const float *a = t->in + (size_t)r * 2 * D;
        float *o = t->out + (size_t)r * D;
        /* a * sigmoid(g) = a * SiLU(g) / g, so compute sigmoid directly */
        qwen_silu_mul_range(o, a + D, NULL, D);            /* o = g * sigmoid(g) */
        for (int c = 0; c < D; c++) {
            float g = a[D + c];
            float sg = g != 0.0f ? o[c] / g : 0.5f;
            o[c] = a[c] * sg;
        }
    }
}
typedef struct { float *out; const float *in, *w, *b; int S, D, K; } co_dwt_t;
static void dwt_rows(void *arg, int s, int e) {
    co_dwt_t *t = (co_dwt_t *)arg;
    int D = t->D, K = t->K, pad = (K - 1) / 2;
    for (int r = s; r < e; r++) {
        float *dst = t->out + (size_t)r * D;
        memcpy(dst, t->b, (size_t)D * sizeof(float));
        for (int j = 0; j < K; j++) {
            int src_t = r + j - pad;
            if (src_t < 0 || src_t >= t->S) continue;
            const float *src = t->in + (size_t)src_t * D, *w = t->w + (size_t)j * D;
            for (int c = 0; c < D; c++) dst[c] += w[c] * src[c];
        }
        qwen_silu_mul_range(dst, dst, NULL, D);
    }
}

/* Encoder output [S, D] (after the final norm); with ctc_out, also the
 * hidden state after block ctc_layer (before the final norm). */
/* QUICKASR_COHERE_PROF=1: per-stage times, printed at exit */
enum { P_MEL, P_SUB, P_FFLIN, P_FFACT, P_ATTLIN, P_ATTCORE, P_CONVLIN, P_CONVDW, P_NORM, P_DEC, P_DSETUP, P_DPASS1, P_DPASSN, P_N };
static double co_prof[P_N];
static long co_stat_pass, co_stat_rows, co_stat_tok, co_stat_draftless;
static int co_prof_on = -1;
static const char *co_prof_name[P_N] = {"mel", "subsample", "ffn linear", "ffn act", "attn linear",
                                        "attn core", "conv linear", "conv dw+glu", "norm/rope/add", "decoder",
                                        " (dec setup)", " (1-row pass)", " (multi pass)"};
static void co_prof_print(void) {
    double tot = 0;
    for (int i = 0; i < P_DSETUP; i++) tot += co_prof[i];
    for (int i = 0; i < P_N; i++)
        qa_log("  %-14s %8.1f ms  %5.1f%%\n", co_prof_name[i], co_prof[i], tot > 0 ? 100 * co_prof[i] / tot : 0);
    qa_log("  decoder passes %ld (%ld without draft), rows %ld, tokens %ld\n", co_stat_pass,
           co_stat_draftless, co_stat_rows, co_stat_tok);
}
static double prof_t;
#define PROF_START() do { if (co_prof_on) prof_t = now_ms(); } while (0)
#define PROF(cat) do { if (co_prof_on) { double _n = now_ms(); co_prof[cat] += _n - prof_t; prof_t = _n; } } while (0)

static void co_prof_init(void) {
    if (co_prof_on < 0) {
        const char *e = getenv("QUICKASR_COHERE_PROF");
        co_prof_on = e && e[0] == '1';
        if (co_prof_on) atexit(co_prof_print);
    }
}

static float *co_scratch(co_model_t *m, int i, size_t n) {
    if (n > m->scr_cap[i]) {
        size_t cap = n + n / 4;
        free(m->scr[i]);
        m->scr[i] = (float *)malloc(cap * sizeof(float));
        m->scr_cap[i] = m->scr[i] ? cap : 0;
    }
    return m->scr[i];
}

static float *co_encode(co_model_t *m, const float *mel, int T, int *out_S, float **ctc_out) {
    co_prof_init();
    PROF_START();
    int C = m->sub_ch, D = m->D;
    int H1 = (T - 1) / 2 + 1, W1 = CO_MEL / 2;
    float *a = co_scratch(m, 0, (size_t)C * H1 * W1);
    float *b = co_scratch(m, 1, (size_t)C * H1 * W1);
    co_conv0_t c0 = {b, mel, m->c0_wt, m->c0_b, T, H1, C};
    co_par(conv0_rows, &c0, H1);
    int H = H1, W = W1;
    for (int stage = 0; stage < 2; stage++) {
        int H2 = (H - 1) / 2 + 1, W2 = (W - 1) / 2 + 1;
        dw3x3s2(a, b, stage ? m->c5_wt : m->c2_wt, stage ? m->c5_b : m->c2_b, H, W, C);
        qwen_w_linear(b, a, stage ? &m->c6 : &m->c3, stage ? m->c6_b : m->c3_b, H2 * W2);
        silu_n(b, (size_t)H2 * W2 * C);
        H = H2; W = W2;
    }
    int S = H, F = W;  /* F = 16 */
    float *flat = a;   /* [S][C*F], index c*F + f */
    for (int t = 0; t < S; t++)
        for (int f = 0; f < F; f++)
            for (int c = 0; c < C; c++)
                flat[(size_t)t * C * F + (size_t)c * F + f] = b[((size_t)t * F + f) * C + c];
    float *x = (float *)malloc((size_t)S * D * sizeof(float));
    qwen_w_linear(x, flat, &m->pre_out, m->pre_out_b, S);
    PROF(P_SUB);

    int hd = m->hd, I = m->inter, K = m->ksize;
    int *pos = (int *)malloc((size_t)S * sizeof(int));
    for (int i = 0; i < S; i++) pos[i] = i;
    float *cosv = (float *)malloc((size_t)S * hd * sizeof(float));
    float *sinv = (float *)malloc((size_t)S * hd * sizeof(float));
    qwen_compute_rope_neox(cosv, sinv, pos, S, hd, m->enc_theta);
    free(pos);

    size_t big = (size_t)S * (2 * I > 2 * D ? 2 * I : 2 * D);
    float *xn = (float *)malloc((size_t)S * D * sizeof(float));
    float *g = (float *)malloc(big * sizeof(float));
    float *u = (float *)malloc(big * sizeof(float));
    float *q = (float *)malloc((size_t)S * D * sizeof(float));
    float *k = (float *)malloc((size_t)S * D * sizeof(float));
    float *v = (float *)malloc((size_t)S * D * sizeof(float));
    float *o = (float *)malloc((size_t)S * D * sizeof(float));
    int ws[2] = {0, S};
    float scale = 1.0f / sqrtf((float)hd);
    if (ctc_out) *ctc_out = NULL;
    PROF(P_NORM);

    for (int li = 0; li < m->n_layers; li++) {
        co_enc_layer_t *l = &m->L[li];
        for (int half = 0; half < 2; half++) {
            if (half == 1) {
                /* attention */
                qwen_rms_norm(xn, x, l->n_att, S, D, m->eps);
                PROF(P_NORM);
                qwen_w_linear(q, xn, &l->wq, NULL, S);
                qwen_w_linear(k, xn, &l->wk, NULL, S);
                qwen_w_linear(v, xn, &l->wv, NULL, S);
                PROF(P_ATTLIN);
                qwen_rms_norm_per_head(q, l->q_norm, S, m->n_heads, hd, m->eps);
                qwen_rms_norm_per_head(k, l->k_norm, S, m->n_heads, hd, m->eps);
                qwen_apply_rope_neox(q, cosv, sinv, S, m->n_heads, hd);
                qwen_apply_rope_neox(k, cosv, sinv, S, m->n_heads, hd);
                PROF(P_NORM);
                qwen_bidirectional_attention(o, q, k, v, S, m->n_heads, hd, scale, ws, 1);
                PROF(P_ATTCORE);
                qwen_w_linear(q, o, &l->wo, l->wo_b, S);
                PROF(P_ATTLIN);
                qwen_add_inplace(x, q, S * D);
                /* convolution module */
                qwen_rms_norm(xn, x, l->n_conv, S, D, m->eps);
                PROF(P_NORM);
                qwen_w_linear(g, xn, &l->pw1, l->pw1_b, S);          /* [S, 2D] */
                PROF(P_CONVLIN);
                co_glu_t gl = {g, u, D};
                co_par(glu_rows, &gl, S);
                co_dwt_t dt = {o, u, l->dw_wt, l->dw_b, S, D, K};
                co_par(dwt_rows, &dt, S);
                PROF(P_CONVDW);
                qwen_w_linear(q, o, &l->pw2, l->pw2_b, S);
                PROF(P_CONVLIN);
                qwen_add_inplace(x, q, S * D);
            }
            /* feed-forward (half 0: FF1, half 1: FF2), residual * 0.5 */
            qwen_rms_norm(xn, x, half ? l->n_ff2 : l->n_ff1, S, D, m->eps);
            PROF(P_NORM);
            const qwen_w_t *guw = half ? &l->ff2_gu : &l->ff1_gu;
            if (guw->f) {
                /* one GEMM into u [S, 2I] (gate | up), then g = SiLU(gate) * up */
                qwen_w_linear(u, xn, guw, half ? l->ff2_gu_b : l->ff1_gu_b, S);
                PROF(P_FFLIN);
                co_gu_t gt = {g, u, I};
                co_par(gu_rows, &gt, S);
            } else {
                qwen_w_linear(g, xn, half ? &l->ff2_gate : &l->ff1_gate, half ? l->ff2_gate_b : l->ff1_gate_b, S);
                qwen_w_linear(u, xn, half ? &l->ff2_up : &l->ff1_up, half ? l->ff2_up_b : l->ff1_up_b, S);
                PROF(P_FFLIN);
                par_silu_mul(g, g, u, S, I);
            }
            PROF(P_FFACT);
            qwen_w_linear(o, g, half ? &l->ff2_down : &l->ff1_down, half ? l->ff2_down_b : l->ff1_down_b, S);
            PROF(P_FFLIN);
            for (size_t i = 0; i < (size_t)S * D; i++) x[i] += 0.5f * o[i];
            PROF(P_NORM);
        }
        if (ctc_out && li == m->ctc_layer) {
            *ctc_out = (float *)malloc((size_t)S * D * sizeof(float));
            memcpy(*ctc_out, x, (size_t)S * D * sizeof(float));
        }
    }
    qwen_rms_norm(xn, x, m->final_norm, S, D, m->eps);
    PROF(P_NORM);
    free(x); free(g); free(u); free(q); free(k); free(v); free(o); free(cosv); free(sinv);
    *out_S = S;
    return xn;
}

/* ---- decoder ---- */

static void co_dec_setup(co_model_t *m, const float *enc, int S) {
    if (S > m->s_cap) {
        free(m->ck); free(m->cv);
        m->s_cap = S + 64;
        m->ck = (float *)malloc((size_t)m->n_dec * m->s_cap * m->dh * m->dhd * sizeof(float));
        m->cv = (float *)malloc((size_t)m->n_dec * m->s_cap * m->dh * m->dhd * sizeof(float));
    }
    m->S = S;
    int Hd = m->Hd, cd = m->dh * m->dhd;
    float *br = (float *)malloc((size_t)S * Hd * sizeof(float));
    qwen_w_linear(br, enc, &m->bridge, NULL, S);
    for (int li = 0; li < m->n_dec; li++) {
        co_dec_layer_t *l = &m->DL[li];
        float *K = m->ck + (size_t)li * m->s_cap * cd;
        float *V = m->cv + (size_t)li * m->s_cap * cd;
        qwen_w_linear(K, br, &l->ck, NULL, S);
        qwen_w_linear(V, br, &l->cv, NULL, S);
        qwen_rms_norm_per_head(K, l->ck_norm, S, m->dh, m->dhd, m->eps);
    }
    free(br);
}

#define CO_MULTI QWEN_MULTI_MAX_X


/* Decoder over n <= CO_MULTI tokens at positions pos0..pos0+n-1 (one pass over
 * the weights); xo receives the final-normed hidden states [n, Hd]. */
static void co_dec_multi(co_model_t *m, const int *toks, int n, int pos0, float *xo) {
    int Hd = m->Hd, hd = m->dhd, qd = m->dh * hd, kvd = m->dkv * hd, I = m->dinter, cd = m->dh * hd;
    float *x = (float *)malloc((size_t)n * Hd * sizeof(float));
    float *xn = (float *)malloc((size_t)n * Hd * sizeof(float));
    float *q = (float *)malloc((size_t)n * qd * sizeof(float));
    float *k = (float *)malloc((size_t)n * kvd * sizeof(float));
    float *v = (float *)malloc((size_t)n * kvd * sizeof(float));
    float *att = (float *)malloc((size_t)n * qd * sizeof(float));
    float *o = (float *)malloc((size_t)n * Hd * sizeof(float));
    size_t gun = (size_t)n * 2 * I > (size_t)n * (qd + 2 * kvd) ? (size_t)n * 2 * I : (size_t)n * (qd + 2 * kvd);
    float *gu = (float *)malloc(gun * sizeof(float));
    float *cs = (float *)malloc((size_t)n * hd * sizeof(float));
    float *sn = (float *)malloc((size_t)n * hd * sizeof(float));
    int pos[CO_MULTI];
    for (int r = 0; r < n; r++) {
        pos[r] = pos0 + r;
        const uint16_t *e = m->emb + (size_t)toks[r] * Hd;
        uint32_t *xi = (uint32_t *)(void *)(x + (size_t)r * Hd);
        for (int i = 0; i < Hd; i++) xi[i] = (uint32_t)e[i] << 16;
    }
    qwen_compute_rope_neox(cs, sn, pos, n, hd, m->dec_theta);
    float scale = 1.0f / sqrtf((float)hd);
    for (int li = 0; li < m->n_dec; li++) {
        co_dec_layer_t *l = &m->DL[li];
        /* self-attention */
        qwen_rms_norm(xn, x, l->self_norm, n, Hd, m->eps);
        qwen_w_qkv_multi(q, k, v, xn, Hd, &l->sq, &l->sk, &l->sv, n);
        qwen_rms_norm_per_head(q, l->sq_norm, n, m->dh, hd, m->eps);
        qwen_rms_norm_per_head(k, l->sk_norm, n, m->dkv, hd, m->eps);
        qwen_apply_rope_neox(q, cs, sn, n, m->dh, hd);
        qwen_apply_rope_neox(k, cs, sn, n, m->dkv, hd);
        float *Kc = m->kv_k + (size_t)li * CO_MAX_LEN * kvd;
        float *Vc = m->kv_v + (size_t)li * CO_MAX_LEN * kvd;
        memcpy(Kc + (size_t)pos0 * kvd, k, (size_t)n * kvd * sizeof(float));
        memcpy(Vc + (size_t)pos0 * kvd, v, (size_t)n * kvd * sizeof(float));
        qwen_causal_attention(att, q, Kc, Vc, n, pos0 + n, m->dh, m->dkv, hd, scale, pos0);
        qwen_w_matvec_multi(o, Hd, att, qd, &l->so, n);
        qwen_add_inplace(x, o, n * Hd);
        /* cross-attention (every query sees all S frames) */
        qwen_rms_norm(xn, x, l->cross_norm, n, Hd, m->eps);
        qwen_w_matvec_multi(q, qd, xn, Hd, &l->cq, n);
        qwen_rms_norm_per_head(q, l->cq_norm, n, m->dh, hd, m->eps);
        qwen_causal_attention(att, q, m->ck + (size_t)li * m->s_cap * cd, m->cv + (size_t)li * m->s_cap * cd,
                              n, m->S, m->dh, m->dh, hd, scale, m->S - 1);
        qwen_w_matvec_multi(o, Hd, att, qd, &l->co, n);
        qwen_add_inplace(x, o, n * Hd);
        /* SwiGLU */
        qwen_rms_norm(xn, x, l->ffn_norm, n, Hd, m->eps);
        qwen_w_matvec_multi(gu, I, xn, Hd, &l->gate, n);
        qwen_w_matvec_multi(gu + (size_t)n * I, I, xn, Hd, &l->up, n);
        qwen_silu_mul_range(gu, gu, gu + (size_t)n * I, n * I);
        qwen_w_matvec_multi(o, Hd, gu, I, &l->down, n);
        qwen_add_inplace(x, o, n * Hd);
    }
    qwen_rms_norm(xo, x, m->dec_norm, n, Hd, m->eps);
    free(x); free(xn); free(q); free(k); free(v); free(att); free(o); free(gu); free(cs); free(sn);
}

/* ---- CTC head: character times for a transcript ---- */

static unsigned utf8_next(const char **ps) {
    const unsigned char *p = (const unsigned char *)*ps;
    unsigned c = p[0];
    int l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
    if (l == 2) c = ((c & 0x1F) << 6) | (p[1] & 0x3F);
    else if (l == 3) c = ((c & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    else if (l == 4) c = ((c & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
    for (int i = 1; i < l; i++) if (!p[i]) { l = i; break; }
    *ps += l;
    return c;
}

/* Normalized code point for matching, 0 for punctuation and spaces. */
static unsigned norm_cp(unsigned c) {
    if (c >= 0xFF01 && c <= 0xFF5E) c -= 0xFEE0;                 /* fullwidth ASCII */
    if (c < 0x80) {
        if (isalnum((int)c)) return (unsigned)tolower((int)c);
        return 0;
    }
    if (c <= 0xBF || (c >= 0x2000 && c <= 0x206F) || (c >= 0x3000 && c <= 0x303F) ||
        (c >= 0xFF00 && c <= 0xFF65 && !(c >= 0xFF66))) return 0;
    if (c == 0x30FB || c == 0x30FC) return c == 0x30FC ? c : 0;   /* keep ー, drop ・ */
    return c;
}

typedef struct { char *s; int id; } co_piece_t;
static int piece_cmp(const void *a, const void *b) {
    return strcmp(((const co_piece_t *)a)->s, ((const co_piece_t *)b)->s);
}
static int piece_id(const co_piece_t *v, int n, const char *s) {
    co_piece_t k = {(char *)s, 0};
    const co_piece_t *f = (const co_piece_t *)bsearch(&k, v, (size_t)n, sizeof(*v), piece_cmp);
    return f ? f->id : -1;
}
typedef struct { unsigned cp; int id; } co_cpid_t;
static int cpid_cmp(const void *a, const void *b) {
    unsigned x = ((const co_cpid_t *)a)->cp, y = ((const co_cpid_t *)b)->cp;
    return x < y ? -1 : x > y;
}

static unsigned merge_slot(int a, int b) {
    return (((unsigned)a * 2654435761u) ^ ((unsigned)b * 40503u * 65537u)) >> 16;
}
static const co_merge_t *merge_find(const co_model_t *m, int a, int b) {
    for (unsigned h = merge_slot(a, b);; h = (h + 1) % CO_MERGE_SLOTS) {
        const co_merge_t *e = &m->amerge[h];
        if (!e->id) return NULL;
        if (e->a == a && e->b == b) return e;
    }
}

/* The vocabulary of the CTC head (alignment_tokenizer/): BPE pieces with byte fallback,
 * the word-start marker alone being the blank. */
static int load_align_vocab(co_model_t *m, const char *model_dir) {
    char path[1024];
    (void)path;
    size_t n = 0;
    char *js = qa_model_text(model_dir, "alignment_tokenizer/tokenizer.json", &n);
    if (!js) return -1;
    const char *end = js + n, *model = js_get(js, end, "model");
    const char *vocab = js_get(model, end, "vocab"), *merges = js_get(model, end, "merges");
    if (!vocab || *vocab != '{' || !merges || *merges != '[') { free(js); return -1; }
    m->ablank = -1;
    for (int i = 0; i < 256; i++) m->abyte[i] = -1;
    co_piece_t *v = (co_piece_t *)calloc((size_t)m->ctc_V, sizeof(*v));
    co_cpid_t *cs = (co_cpid_t *)malloc((size_t)m->ctc_V * sizeof(*cs));
    int nv = 0, nc = 0;
    const char *vend = js_skip_value(vocab, end), *p = vocab + 1;
    while (p < vend) {
        p = js_ws(p, vend);
        if (*p != '"') { p++; continue; }
        const char *after;
        char *key = js_string(p, vend, &after);
        p = js_ws(after, vend);
        if (*p == ':') p++;
        long id = strtol(p, (char **)&p, 10);
        if (id < 0 || id >= m->ctc_V || nv >= m->ctc_V) { free(key); continue; }
        if (!strcmp(key, "\xE2\x96\x81")) m->ablank = (int)id;
        unsigned b;
        if (strlen(key) == 6 && sscanf(key, "<0x%2X>", &b) == 1) m->abyte[b] = (int)id;
        const char *q = key;
        unsigned c = *q ? utf8_next(&q) : 0;
        if (c && !*q) { cs[nc].cp = c; cs[nc].id = (int)id; nc++; }
        v[nv].s = key; v[nv].id = (int)id; nv++;
    }
    qsort(v, (size_t)nv, sizeof(*v), piece_cmp);
    qsort(cs, (size_t)nc, sizeof(*cs), cpid_cmp);
    m->achar_cp = (unsigned *)malloc((size_t)(nc + 1) * sizeof(unsigned));
    m->achar_id = (int *)malloc((size_t)(nc + 1) * sizeof(int));
    m->n_achar = nc;
    for (int i = 0; i < nc; i++) { m->achar_cp[i] = cs[i].cp; m->achar_id[i] = cs[i].id; }
    free(cs);
    /* merges: ["a", "b"] pairs, or "a b" */
    m->amerge = (co_merge_t *)calloc(CO_MERGE_SLOTS, sizeof(co_merge_t));
    const char *mend = js_skip_value(merges, end);
    int rank = 0, bad = 0;
    for (p = merges + 1; p < mend && rank < CO_MERGE_SLOTS / 2;) {
        p = js_ws(p, mend);
        if (*p != '[' && *p != '"') { p++; continue; }
        const char *next = js_skip_value(p, mend);
        char *a, *b;
        if (*p == '[') {
            a = js_string(js_ws(p + 1, next), next, &p);
            while (p < next && *p != '"') p++;
            b = p < next ? js_string(p, next, NULL) : strdup("");
        } else {
            a = js_string(p, next, NULL);
            char *sp = strchr(a, ' ');
            b = strdup(sp ? sp + 1 : "");
            if (sp) *sp = '\0';
        }
        p = next;
        char *ab = (char *)malloc(strlen(a) + strlen(b) + 1);
        strcpy(ab, a); strcat(ab, b);
        int ia = piece_id(v, nv, a), ib = piece_id(v, nv, b), id = piece_id(v, nv, ab);
        if (ia >= 0 && ib >= 0 && id > 0) {
            if (!merge_find(m, ia, ib)) {
                unsigned h = merge_slot(ia, ib);
                while (m->amerge[h].id) h = (h + 1) % CO_MERGE_SLOTS;
                m->amerge[h] = (co_merge_t){ia, ib, id, rank};
            }
        } else bad++;
        rank++;
        free(a); free(b); free(ab);
    }
    for (int i = 0; i < nv; i++) free(v[i].s);
    free(v);
    free(js);
    return m->ablank >= 0 && rank > 0 && bad == 0 ? 0 : -1;
}

/* log-sum-exp of rows of a [rows, V] matrix */
typedef struct { const float *x; float *out; int V; } co_lse_t;
static void lse_rows(void *arg, int s0, int e0) {
    co_lse_t *t = (co_lse_t *)arg;
    float *buf = (float *)malloc((size_t)t->V * sizeof(float));
    for (int r = s0; r < e0; r++) {
        const float *x = t->x + (size_t)r * t->V;
        float mx = x[0];
        for (int i = 1; i < t->V; i++) if (x[i] > mx) mx = x[i];
        /* exp(x - mx) = SiLU-free path: reuse the vectorized SiLU helper on -(x - mx)?
         * simpler: exp via expf, the compiler vectorizes this loop with -ffast-math */
        double z = 0;
        for (int i = 0; i < t->V; i++) { buf[i] = expf(x[i] - mx); }
        for (int i = 0; i < t->V; i++) z += buf[i];
        t->out[r] = mx + (float)log(z);
    }
    free(buf);
}

/* Label of a single-character piece, -1 if none. */
static int co_char_label(const co_model_t *m, unsigned c) {
    int lo = 0, hi = m->n_achar - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (m->achar_cp[mid] == c) return m->achar_id[mid];
        if (m->achar_cp[mid] < c) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

static int is_digit_cp(unsigned c) {
    return (c >= '0' && c <= '9') || (c >= 0x660 && c <= 0x669) || (c >= 0xFF10 && c <= 0xFF19);
}

/* A character as the alignment vocabulary writes it: NFKC and case folding, for the
 * scripts of the model's languages, without punctuation and symbols. Returns how many
 * characters it gives (0 to 2), in out. */
static int align_cp(unsigned c, unsigned *out) {
    if (c >= 0xFF01 && c <= 0xFF5E) c -= 0xFEE0;                       /* fullwidth ASCII */
    out[0] = c;
    if (c < 0x80) { out[0] = (unsigned)tolower((int)c); return isalnum((int)c) != 0; }
    if (c < 0xC0) {
        static const struct { unsigned short c; char to; } sup[] = {
            {0xAA, 'a'}, {0xBA, 'o'}, {0xB2, '2'}, {0xB3, '3'}, {0xB9, '1'}};
        if (c == 0xB5) { out[0] = 0x3BC; return 1; }
        for (int i = 0; i < 5; i++) if (sup[i].c == c) { out[0] = (unsigned)sup[i].to; return 1; }
        if (c >= 0xBC && c <= 0xBE) { out[0] = c == 0xBE ? '3' : '1'; out[1] = c == 0xBD ? '2' : '4'; return 2; }
        return 0;
    }
    if (c == 0xD7 || c == 0xF7) return 0;
    if (c <= 0xDE) { out[0] = c + 0x20; return 1; }
    if (c == 0xDF || c == 0x1E9E) { out[0] = out[1] = 's'; return 2; }
    if (c >= 0x100 && c <= 0x17F) {
        if (c == 0x130) out[0] = 'i';
        else if (c == 0x178) out[0] = 0xFF;
        else if (c == 0x17F) out[0] = 's';
        else if ((c >= 0x139 && c <= 0x148) || c >= 0x179) out[0] = c + (c & 1);
        else if (c != 0x131 && c != 0x138 && c != 0x149) out[0] = c | 1;
        return 1;
    }
    if (c == 0x1A0 || c == 0x1AF) { out[0] = c + 1; return 1; }        /* O and U with horn */
    if (c >= 0x384 && c <= 0x3CE) {                                    /* Greek */
        if (c <= 0x385 || c == 0x387) return 0;
        if (c == 0x386) out[0] = 0x3AC;
        else if (c >= 0x388 && c <= 0x38A) out[0] = c + 37;
        else if (c == 0x38C) out[0] = 0x3CC;
        else if (c == 0x38E || c == 0x38F) out[0] = c + 63;
        else if (c >= 0x391 && c <= 0x3AB) out[0] = c + 32;
        else if (c == 0x3C2) out[0] = 0x3C3;
        return 1;
    }
    if (c >= 0x400 && c <= 0x42F) { out[0] = c + (c < 0x410 ? 80 : 32); return 1; }
    if (c == 0x60C || c == 0x61B || c == 0x61F || (c >= 0x66A && c <= 0x66D) || c == 0x6D4) return 0;
    if (c >= 0x1E00 && c <= 0x1EFF) { if (c < 0x1E96 || c > 0x1E9F) out[0] = c | 1; return 1; }
    if (c >= 0x2000 && c <= 0x2BFF) return 0;                          /* punctuation, symbols */
    if (c >= 0x3000 && c <= 0x303F) return c >= 0x3005 && c <= 0x3007;
    if (c == 0x30A0 || c == 0x30FB) return 0;
    if ((c >= 0xFE30 && c <= 0xFE6F) || (c >= 0xFF5F && c <= 0xFF65) || (c >= 0xFFE0 && c <= 0xFFFF)) return 0;
    if ((c >= 0xD800 && c <= 0xF8FF) || (c >= 0x1F000 && c <= 0x1FFFF)) return 0;
    return 1;
}

/* A CTC label and the characters of the text it stands for (code point indices). */
typedef struct { int id, from, to; } co_label_t;

/* Labels of one word: cp[0..n) are its characters, the first at index i0 of the text.
 * lab holds 4 * n + 1 more. Returns how many. */
static int co_word_labels(const co_model_t *m, const unsigned *cp, int n, int i0, co_label_t *lab) {
    int k = 0;
    lab[k++] = (co_label_t){m->ablank, -1, -1};     /* the word-start marker */
    for (int i = 0; i < n; i++) {
        unsigned out[2];
        int no = align_cp(cp[i], out);
        if ((cp[i] == '.' || cp[i] == 0x66B) && i > 0 && i + 1 < n && is_digit_cp(cp[i - 1]) && is_digit_cp(cp[i + 1])) {
            out[0] = '.';                           /* a decimal point */
            no = 1;
        }
        for (int j = 0; j < no; j++) {
            int id = co_char_label(m, out[j]);
            if (id >= 0) { lab[k++] = (co_label_t){id, i0 + i, i0 + i}; continue; }
            char b[5], *e = b;                      /* no piece of its own: its UTF-8 bytes */
            utf8_put(&e, out[j]);
            for (char *q = b; q < e; q++)
                if (m->abyte[(unsigned char)*q] >= 0) lab[k++] = (co_label_t){m->abyte[(unsigned char)*q], i0 + i, i0 + i};
        }
    }
    for (;;) {
        int at = -1;
        const co_merge_t *best = NULL;
        for (int i = 0; i + 1 < k; i++) {
            const co_merge_t *e = merge_find(m, lab[i].id, lab[i + 1].id);
            if (e && (!best || e->rank < best->rank)) { best = e; at = i; }
        }
        if (!best) break;
        lab[at].id = best->id;
        if (lab[at].from < 0) lab[at].from = lab[at + 1].from;
        lab[at].to = lab[at + 1].to;
        memmove(lab + at + 1, lab + at + 2, (size_t)(k - at - 2) * sizeof(*lab));
        k--;
    }
    if (lab[0].id == m->ablank) { k--; memmove(lab, lab + 1, (size_t)k * sizeof(*lab)); }
    return k;
}

static int co_no_space_lang(const co_model_t *m, const char *joined);

/* CTC labels of text, as the reference aligns it: word by word, or, for Chinese and
 * Japanese, token by token (off[0..n_tok]: where the tokens end, from tok_offsets).
 * lab holds 5 * strlen(text) + 1. *n_cp: the code points of text. */
static int co_labels(const co_model_t *m, const char *text, const long *off, int n_tok, co_label_t *lab, int *n_cp) {
    int by_token = co_no_space_lang(m, text), L = 0, nw = 0, i = 0, j = 0;
    unsigned *w = (unsigned *)malloc((strlen(text) + 1) * sizeof(unsigned));
    for (const char *q = text; *q; i++) {
        long at = (long)(q - text);
        int split = 0;
        while (by_token && j <= n_tok && off[j] <= at) split |= off[j++] == at;
        unsigned c = utf8_next(&q);
        int space = c == 0x3000 || c == 0xA0 || (c >= 0x2000 && c <= 0x200A) || c == 0x202F || c == 0x205F ||
                    (c < 0x80 && isspace((int)c));
        if ((split || space) && nw > 0) { L += co_word_labels(m, w, nw, i - nw, lab + L); nw = 0; }
        if (!space) w[nw++] = c;
    }
    if (nw > 0) L += co_word_labels(m, w, nw, i - nw, lab + L);
    free(w);
    *n_cp = i;
    return L;
}

#define CO_NO_SCORE (-1e30f)

/* The output of the CTC head, [S][ctc_V], in scratch memory. */
static float *co_ctc_logits(co_model_t *m, const float *hid, int S) {
    float *lg = co_scratch(m, 2, (size_t)S * m->ctc_V);
    if (lg) qwen_w_linear(lg, hid, &m->ctc_w, m->ctc_b, S);
    return lg;
}

/* End time (s from the window start) of each code point of text, by Viterbi forced
 * alignment of its labels on the CTC head; returns the code point count. off[0..n_tok]:
 * tok_offsets of text. A character without a label gets the time of the one before.
 * lg: co_ctc_logits of hid, NULL if not computed yet.
 * *score: the log-probability of the best path (CO_NO_SCORE: not aligned), comparable
 * between texts aligned to the same states. */
static int co_ctc_times(co_model_t *m, const float *hid, const float *lg, int S, const char *text, const long *off, int n_tok,
                        float *times, float *score) {
    int nh = 0;
    co_label_t *lab = (co_label_t *)malloc((5 * strlen(text) + 1) * sizeof(*lab));
    int L = co_labels(m, text, off, n_tok, lab, &nh);
    for (int i = 0; i < nh; i++) times[i] = -1.0f;
    int reps = 0;
    for (int i = 1; i < L; i++) reps += lab[i].id == lab[i - 1].id;
    int split = S >= L + reps ? 1 : 2 * S >= L + reps ? 2 : 0;
    if (score) *score = CO_NO_SCORE;
    if (L == 0 || split == 0) { free(lab); return nh; }

    /* log-softmax over the vocabulary, kept only for the labels used and the blank */
    int V = m->ctc_V;
    if (!lg) lg = co_ctc_logits(m, hid, S);
    if (!lg) { free(lab); return nh; }
    int T = S * split, NS = 2 * L + 1;
    float *lp = (float *)malloc((size_t)S * (L + 1) * sizeof(float));  /* [S][L labels + blank] */
    float *lse = (float *)malloc((size_t)S * sizeof(float));
    co_lse_t lt = {lg, lse, V};
    co_par(lse_rows, &lt, S);
    for (int t = 0; t < S; t++) {
        const float *r = lg + (size_t)t * V;
        for (int i = 0; i < L; i++) lp[(size_t)t * (L + 1) + i] = r[lab[i].id] - lse[t];
        lp[(size_t)t * (L + 1) + L] = r[m->ablank] - lse[t];
    }
    free(lse);
    /* Viterbi over the CTC states blank, l0, blank, l1, ..., blank */
    float *dp = (float *)malloc((size_t)NS * sizeof(float)), *nd = (float *)malloc((size_t)NS * sizeof(float));
    unsigned char *bp = (unsigned char *)malloc((size_t)T * NS);
    const float NEG = -1e30f;
    for (int s2 = 0; s2 < NS; s2++) dp[s2] = NEG;
    for (int t = 0; t < T; t++) {
        const float *row = lp + (size_t)(t / split) * (L + 1);
        for (int s2 = 0; s2 < NS; s2++) {
            float e = (s2 & 1) ? row[s2 / 2] : row[L];
            float best;
            unsigned char from;
            if (t == 0) {
                best = s2 <= 1 ? 0.0f : NEG;
                from = 0;
            } else {
                best = dp[s2]; from = 0;
                if (s2 >= 1 && dp[s2 - 1] > best) { best = dp[s2 - 1]; from = 1; }
                if (s2 >= 2 && (s2 & 1) && lab[s2 / 2].id != lab[s2 / 2 - 1].id && dp[s2 - 2] > best) { best = dp[s2 - 2]; from = 2; }
            }
            nd[s2] = best <= NEG / 2 ? NEG : best + e;
            bp[(size_t)t * NS + s2] = from;
        }
        float *tmp = dp; dp = nd; nd = tmp;
    }
    int s2 = NS - 1;
    if (NS >= 2 && dp[NS - 2] > dp[NS - 1]) s2 = NS - 2;
    if (dp[s2] > NEG / 2) {
        if (score) *score = dp[s2] / split;
        /* walk back; a label's characters share the frames of its state */
        for (int t = T - 1, last = T - 1; t >= 0; t--) {
            int to = s2 - bp[(size_t)t * NS + s2];
            if ((s2 & 1) && (to != s2 || t == 0)) {
                const co_label_t *l = &lab[s2 / 2];
                for (int i = l->from, k = l->to - l->from + 1; i <= l->to; i++)
                    if (times[i] < 0)
                        times[i] = (t + (float)(last + 1 - t) * (i - l->from + 1) / k) * 0.08f / split;
            }
            if (to != s2) last = t - 1;
            s2 = to;
        }
    }
    free(dp); free(nd); free(bp); free(lp); free(lab);
    float last = -1.0f;
    for (int i = 0; i < nh; i++) {
        if (times[i] >= 0) last = times[i];
        else times[i] = last;
    }
    /* characters before the first aligned one (punctuation, a character without a
     * label) end no later than it does; left at -1 they would stop the time filter */
    int f = 0;
    while (f < nh && times[f] < 0) f++;
    if (f < nh) for (int i = 0; i < f; i++) times[i] = times[f];
    return nh;
}

typedef struct { const float *lg; const int *frame; int *lab; int V, blank, skip; } co_best_t;

/* The best label of each frame but skip. */
static void best_label_rows(void *arg, int s0, int e0) {
    co_best_t *b = (co_best_t *)arg;
    for (int i = s0; i < e0; i++) {
        const float *r = b->lg + (size_t)b->frame[i] * b->V;
        int best = b->blank;
        for (int v = 0; v < b->V; v++) if (r[v] > r[best] && v != b->skip) best = v;
        b->lab[i] = best;
    }
}

/* How many labels the CTC head hears (greedily) where text has nothing: in the gaps of
 * over CO_UNWRITTEN_SEC between its characters' end times (co_ctc_times), before the first and
 * after the last. Loud noise counts too. lg: the output of the head, [S][V]. */
#define CO_UNWRITTEN_SEC 1.5f
static int co_ctc_unwritten(co_model_t *m, const float *lg, int S, const float *times, int n) {
    int *frame = (int *)malloc((size_t)(S + 1) * 2 * sizeof(int)), *lab = frame + S + 1;
    int nf = 0;
    for (int t = 0, i = 0; t < S; t++) {
        float at = (t + 1) * 0.08f;
        while (i < n && times[i] < at) i++;       /* the first character that ends here or later */
        float a = i > 0 ? times[i - 1] : 0.0f, b = i < n ? times[i] : S * 0.08f;
        if (b - a > CO_UNWRITTEN_SEC && at > a + 0.2f && at < b - 0.4f) frame[nf++] = t;
    }
    /* In Nano one label that means nothing is far above all others in every frame: a
     * label that wins most frames is left out. */
    co_best_t b = {lg, frame, lab, m->ctc_V, m->ablank, -1};
    for (int again = 0; again < 2 && nf > 0; again++) {
        int major = -1, votes = 0;
        co_par(best_label_rows, &b, nf);
        for (int i = 0; i < nf; i++) {
            if (votes == 0) major = lab[i];
            votes += lab[i] == major ? 1 : -1;
        }
        votes = 0;
        for (int i = 0; i < nf; i++) votes += lab[i] == major;
        if (major == m->ablank || 2 * votes <= nf) break;
        b.skip = major;
    }
    int heard = 0;
    for (int i = 0; i < nf; i++)
        heard += lab[i] != m->ablank && (i == 0 || frame[i - 1] != frame[i] - 1 || lab[i] != lab[i - 1]);
    free(frame);
    return heard;
}

/* ---- load ---- */

/* max_layers > 0 (warmup): only the first layers of the encoder and decoder, no CTC head */
/* What a co_model_t needs of its own from the start */
static int co_state_new(co_model_t *m) {
    m->kv_k = (float *)malloc((size_t)m->n_dec * CO_MAX_LEN * m->dkv * m->dhd * sizeof(float));
    m->kv_v = (float *)malloc((size_t)m->n_dec * CO_MAX_LEN * m->dkv * m->dhd * sizeof(float));
    m->lang_tok = m->tok_unklang;
    return m->kv_k && m->kv_v ? 0 : -1;
}

static co_model_t *co_load(const char *model_dir, void *safetensors, int max_layers) {
    multi_safetensors_t *ms = (multi_safetensors_t *)safetensors;
    co_model_t *m = (co_model_t *)calloc(1, sizeof(co_model_t));
    if (!m) return NULL;
    if (parse_config(m, model_dir) != 0) { qa_log("cohere: bad config.json\n"); cohere_free(m); return NULL; }
    if (load_tokenizer(m, model_dir) != 0) { qa_log("cohere: bad tokenizer.json\n"); cohere_free(m); return NULL; }
    if (max_layers > 0) {
        if (m->n_layers > max_layers) m->n_layers = max_layers;
        if (m->n_dec > max_layers) m->n_dec = max_layers;
        m->ctc_layer = 0;
    }

    char n[256];
    int C = m->sub_ch, D = m->D, I = m->inter, K = m->ksize, ok = 1;
#define FAIL() do { if (ok) qa_log("cohere: cannot load %s\n", n); ok = 0; } while (0)
#define F32(dst, ...) do { snprintf(n, sizeof(n), __VA_ARGS__); if (!((dst) = co_f32(ms, n))) FAIL(); } while (0)
#define W(dst, o, i, ...) do { snprintf(n, sizeof(n), __VA_ARGS__); if (co_weight(ms, &(dst), n, o, i)) FAIL(); } while (0)
#define BF(dst, ...) do { snprintf(n, sizeof(n), __VA_ARGS__); if (!((dst) = co_bf16(ms, n))) FAIL(); } while (0)
    F32(m->c0_w, "encoder.pre_encode.conv.0.weight"); F32(m->c0_b, "encoder.pre_encode.conv.0.bias");
    F32(m->c2_w, "encoder.pre_encode.conv.2.weight"); F32(m->c2_b, "encoder.pre_encode.conv.2.bias");
    F32(m->c5_w, "encoder.pre_encode.conv.5.weight"); F32(m->c5_b, "encoder.pre_encode.conv.5.bias");
    W(m->c3, C, C, "encoder.pre_encode.conv.3.weight"); F32(m->c3_b, "encoder.pre_encode.conv.3.bias");
    W(m->c6, C, C, "encoder.pre_encode.conv.6.weight"); F32(m->c6_b, "encoder.pre_encode.conv.6.bias");
    W(m->pre_out, D, C * (CO_MEL / 8), "encoder.pre_encode.out.weight");
    F32(m->pre_out_b, "encoder.pre_encode.out.bias");
    F32(m->final_norm, "encoder.final_norm.weight");
    for (int i = 0; ok && i < m->n_layers; i++) {
        co_enc_layer_t *l = &m->L[i];
        const char *p = "encoder.layers";
        F32(l->n_ff1, "%s.%d.norm_feed_forward1.weight", p, i);
        F32(l->n_att, "%s.%d.norm_self_att.weight", p, i);
        F32(l->n_conv, "%s.%d.norm_conv.weight", p, i);
        F32(l->n_ff2, "%s.%d.norm_feed_forward2.weight", p, i);
        for (int f = 1; f <= 2; f++) {
            qwen_w_t *gw = f == 1 ? &l->ff1_gate : &l->ff2_gate, *uw = f == 1 ? &l->ff1_up : &l->ff2_up,
                   *dw = f == 1 ? &l->ff1_down : &l->ff2_down;
            float **gb = f == 1 ? &l->ff1_gate_b : &l->ff2_gate_b, **ub = f == 1 ? &l->ff1_up_b : &l->ff2_up_b,
                  **db = f == 1 ? &l->ff1_down_b : &l->ff2_down_b;
            W(*gw, I, D, "%s.%d.feed_forward%d.gate_proj.weight", p, i, f);
            F32(*gb, "%s.%d.feed_forward%d.gate_proj.bias", p, i, f);
            W(*uw, I, D, "%s.%d.feed_forward%d.up_proj.weight", p, i, f);
            F32(*ub, "%s.%d.feed_forward%d.up_proj.bias", p, i, f);
            W(*dw, D, I, "%s.%d.feed_forward%d.down_proj.weight", p, i, f);
            F32(*db, "%s.%d.feed_forward%d.down_proj.bias", p, i, f);
        }
        W(l->wq, D, D, "%s.%d.self_attn.linear_q.weight", p, i);
        W(l->wk, D, D, "%s.%d.self_attn.linear_k.weight", p, i);
        W(l->wv, D, D, "%s.%d.self_attn.linear_v.weight", p, i);
        W(l->wo, D, D, "%s.%d.self_attn.linear_out.weight", p, i);
        F32(l->wo_b, "%s.%d.self_attn.linear_out.bias", p, i);
        F32(l->q_norm, "%s.%d.self_attn.q_norm.weight", p, i);
        F32(l->k_norm, "%s.%d.self_attn.k_norm.weight", p, i);
        W(l->pw1, 2 * D, D, "%s.%d.conv.pointwise_conv1.weight", p, i);
        F32(l->pw1_b, "%s.%d.conv.pointwise_conv1.bias", p, i);
        W(l->pw2, D, D, "%s.%d.conv.pointwise_conv2.weight", p, i);
        F32(l->pw2_b, "%s.%d.conv.pointwise_conv2.bias", p, i);
        float *bnw, *bnb, *rm, *rv;
        F32(l->dw_w, "%s.%d.conv.depthwise_conv.weight", p, i);
        F32(l->dw_b, "%s.%d.conv.depthwise_conv.bias", p, i);
        F32(bnw, "%s.%d.conv.batch_norm.weight", p, i);
        F32(bnb, "%s.%d.conv.batch_norm.bias", p, i);
        F32(rm, "%s.%d.conv.batch_norm.running_mean", p, i);
        F32(rv, "%s.%d.conv.batch_norm.running_var", p, i);
        if (ok) {
            for (int c = 0; c < D; c++) {
                float s = bnw[c] / sqrtf(rv[c] + 1e-5f);
                for (int j = 0; j < K; j++) l->dw_w[c * K + j] *= s;
                l->dw_b[c] = (l->dw_b[c] - rm[c]) * s + bnb[c];
            }
        }
        free(bnw); free(bnb); free(rm); free(rv);
        if (ok) {
            l->dw_wt = (float *)malloc((size_t)K * D * sizeof(float));
            for (int c = 0; c < D; c++)
                for (int j = 0; j < K; j++) l->dw_wt[(size_t)j * D + c] = l->dw_w[c * K + j];
        }
    }
    const char *dp = "transf_decoder._decoder";
    BF(m->emb, "%s.embedding.token_embedding.weight", dp);
    W(m->bridge, m->Hd, D, "%s.encoder_bridge.weight", dp);
    F32(m->dec_norm, "%s.final_norm.weight", dp);
    int Hd = m->Hd, qd = m->dh * m->dhd, kvd = m->dkv * m->dhd, DI = m->dinter;
    for (int i = 0; ok && i < m->n_dec; i++) {
        co_dec_layer_t *l = &m->DL[i];
        F32(l->self_norm, "%s.layers.%d.self_norm.weight", dp, i);
        F32(l->cross_norm, "%s.layers.%d.cross_norm.weight", dp, i);
        F32(l->ffn_norm, "%s.layers.%d.ffn_norm.weight", dp, i);
        W(l->sq, qd, Hd, "%s.layers.%d.self_attention.q_proj.weight", dp, i);
        W(l->sk, kvd, Hd, "%s.layers.%d.self_attention.k_proj.weight", dp, i);
        W(l->sv, kvd, Hd, "%s.layers.%d.self_attention.v_proj.weight", dp, i);
        W(l->so, Hd, qd, "%s.layers.%d.self_attention.o_proj.weight", dp, i);
        F32(l->sq_norm, "%s.layers.%d.self_attention.q_norm.weight", dp, i);
        F32(l->sk_norm, "%s.layers.%d.self_attention.k_norm.weight", dp, i);
        W(l->cq, qd, Hd, "%s.layers.%d.cross_attention.q_proj.weight", dp, i);
        W(l->ck, qd, Hd, "%s.layers.%d.cross_attention.k_proj.weight", dp, i);
        W(l->cv, qd, Hd, "%s.layers.%d.cross_attention.v_proj.weight", dp, i);
        W(l->co, Hd, qd, "%s.layers.%d.cross_attention.o_proj.weight", dp, i);
        F32(l->cq_norm, "%s.layers.%d.cross_attention.q_norm.weight", dp, i);
        F32(l->ck_norm, "%s.layers.%d.cross_attention.k_norm.weight", dp, i);
        W(l->gate, DI, Hd, "%s.layers.%d.ffn.gate_proj.weight", dp, i);
        W(l->up, DI, Hd, "%s.layers.%d.ffn.up_proj.weight", dp, i);
        W(l->down, Hd, DI, "%s.layers.%d.ffn.down_proj.weight", dp, i);
    }
#undef FAIL
#undef F32
#undef W
#undef BF
    if (!ok) { cohere_free(m); return NULL; }
    if (max_layers <= 0) {
        /* optional: the CTC head times text for streaming (window trimming) */
        safetensors_file_t *sf = NULL;
        snprintf(n, sizeof(n), "aux_ctc.heads.%d.net.1.weight", m->ctc_layer);
        const safetensor_t *t = multi_safetensors_find(ms, n, &sf);
        if (t && t->ndim >= 2) {
            m->ctc_V = (int)t->shape[0];
            if (co_weight(ms, &m->ctc_w, n, m->ctc_V, D) == 0) {
                snprintf(n, sizeof(n), "aux_ctc.heads.%d.net.1.bias", m->ctc_layer);
                m->ctc_b = co_f32(ms, n);
                m->has_ctc = m->ctc_b && load_align_vocab(m, model_dir) == 0;
            }
        }
        if (!m->has_ctc && qwen_verbose >= 1) qa_log("cohere: no CTC head, streaming trims at quiet points\n");
    }
    float **srcs[3] = {&m->c0_w, &m->c2_w, &m->c5_w}, **dsts[3] = {&m->c0_wt, &m->c2_wt, &m->c5_wt};
    for (int k = 0; k < 3; k++) {
        *dsts[k] = (float *)malloc((size_t)9 * C * sizeof(float));
        for (int c = 0; c < C; c++)
            for (int j = 0; j < 9; j++) (*dsts[k])[(size_t)j * C + c] = (*srcs[k])[c * 9 + j];
    }

    build_mel(m);
    if (co_state_new(m) != 0) { qa_log("cohere: out of memory\n"); cohere_free(m); return NULL; }
    const char *cm = getenv("QUICKASR_COHERE_CLEAN");
    m->clean_mode = cm && cm[0] == '1' && m->tok_clean >= 0;
    const char *nr = getenv("QUICKASR_COHERE_NO_REPEAT_NGRAM");
    m->no_repeat_ngram = nr && *nr ? atoi(nr) : 6;
    if (qwen_device && strcasecmp(qwen_device, "cpu") != 0) {
#ifdef USE_GGML
        int rc = co_gpu_init(m, ms);
        if (rc == -2) { cohere_free(m); return NULL; }
        if (rc != 0) qa_log("qa_load: no usable GPU, running on the CPU\n");
#else
        qa_log("qa_load: built without GPU support (make gpu), running on the CPU\n");
#endif
    }
    if (!m->gpu && qa_enc_f32() && co_encoder_expand_f32(m) != 0) {
        qa_log("cohere: out of memory\n");
        cohere_free(m);
        return NULL;
    }
    if (qwen_verbose >= 1 && max_layers <= 0)
        qa_log("Cohere Transcribe: encoder %d x %d (%s weights), decoder %d x %d, vocab %d\n",
               m->n_layers, m->D, m->enc_f32 ? "f32" : qwen_q8_set(&m->L[0].wq.q) ? "8-bit" : "bf16",
               m->n_dec, m->Hd, m->vocab);
    return m;
}

void *cohere_load(const char *model_dir, void *safetensors) {
    return co_load(model_dir, safetensors, 0);
}

void *cohere_share(const void *cv) {
    const co_model_t *of = (const co_model_t *)cv;
    co_model_t *m = (co_model_t *)calloc(1, sizeof(co_model_t));
    if (!m) return NULL;
    memcpy(m, of, offsetof(co_model_t, shares));
    m->shares = 1;
    int ok = co_state_new(m) == 0;
#ifdef USE_GGML
    if (ok && of->gpu) ok = co_gpu_share(m, of) == 0;
#endif
    if (ok) return m;
    cohere_free(m);
    return NULL;
}

int cohere_warmup(const char *model_dir, void *safetensors) {
    co_model_t *m = co_load(model_dir, safetensors, 2);
    if (!m) return -1;
    int rc = 0;
#ifdef USE_GGML
    if (m->gpu) rc = co_gpu_warmup(m, CO_MULTI);
#endif
    cohere_free(m);
    return rc;
}

void cohere_free(void *cv) {
    co_model_t *m = (co_model_t *)cv;
    if (!m) return;
#ifdef USE_GGML
    co_gpu_free(m);
#endif
    for (int i = 0; i < 3; i++) free(m->scr[i]);
    free(m->kv_k); free(m->kv_v); free(m->ck); free(m->cv);
    free(m->dither);
    if (m->shares) { free(m); return; }
    free(m->c0_wt); free(m->c2_wt); free(m->c5_wt);
    free(m->c0_w); free(m->c0_b); free(m->c2_w); free(m->c2_b); free(m->c5_w); free(m->c5_b);
    free(m->c3_b); free(m->c6_b); free(m->pre_out_b); free(m->final_norm);
    if (m->enc_f32) { free((void *)m->c3.f); free((void *)m->c6.f); free((void *)m->pre_out.f); }
    for (int i = 0; i < m->n_layers; i++) {
        co_enc_layer_t *l = &m->L[i];
        float *fs[] = {l->n_ff1, l->n_att, l->n_conv, l->n_ff2, l->ff1_gate_b, l->ff1_up_b, l->ff1_down_b,
                       l->ff2_gate_b, l->ff2_up_b, l->ff2_down_b, l->wo_b, l->q_norm, l->k_norm,
                       l->pw1_b, l->pw2_b, l->dw_w, l->dw_b, l->dw_wt, l->ff1_gu_b, l->ff2_gu_b};
        for (size_t j = 0; j < sizeof(fs) / sizeof(fs[0]); j++) free(fs[j]);
        if (m->enc_f32) {
            qwen_w_t *ws[] = {&l->ff1_gate, &l->ff1_up, &l->ff1_down, &l->ff2_gate, &l->ff2_up, &l->ff2_down, &l->ff1_gu, &l->ff2_gu,
                            &l->wq, &l->wk, &l->wv, &l->wo, &l->pw1, &l->pw2};
            for (size_t j = 0; j < sizeof(ws) / sizeof(ws[0]); j++) free((void *)ws[j]->f);
        }
    }
    for (int i = 0; i < m->n_dec; i++) {
        co_dec_layer_t *l = &m->DL[i];
        free(l->self_norm); free(l->cross_norm); free(l->ffn_norm);
        free(l->sq_norm); free(l->sk_norm); free(l->cq_norm); free(l->ck_norm);
    }
    free(m->dec_norm);
    if (m->pieces) for (int i = 0; i < m->vocab; i++) free(m->pieces[i]);
    if (m->special) for (int i = 0; i < m->n_special; i++) free(m->special[i]);
    free(m->pieces); free(m->byte_of); free(m->special); free(m->mel_fb);
    if (m->enc_f32) free((void *)m->ctc_w.f);
    free(m->ctc_b);
    free(m->achar_cp); free(m->achar_id); free(m->amerge);
    free(m);
}

/* ---- language ---- */

int cohere_on_gpu(void *co) {
    return co && ((co_model_t *)co)->gpu != NULL;
}

int cohere_has_times(void *co) {
    return ((co_model_t *)co)->has_ctc;
}

int cohere_gpu_failed(void *co) {
    return co && ((co_model_t *)co)->gpu_failed;
}

int cohere_has_language(const char *code) {
    for (int i = 0; i < CO_N_LANGS; i++)
        if (!strcmp(code, CO_LANGS[i])) return 1;
    return 0;
}

int cohere_set_language(void *cv, const char *code) {
    co_model_t *m = (co_model_t *)cv;
    if (!code || !*code) {
        m->lang_tok = m->tok_unklang;
        m->lang_code[0] = '\0';
        return 0;
    }
    if (!cohere_has_language(code)) return -1;
    int id = lang_token(m, code);
    if (id < 0) return -1;
    m->lang_tok = id;
    snprintf(m->lang_code, sizeof(m->lang_code), "%s", code);
    return 0;
}

/* ========================================================================
 * Transcription
 * ======================================================================== */

/* Drop bytes that don't form valid UTF-8 (byte-fallback tokens the model emits out of
 * order), in place; returns the new length. */
static size_t utf8_clean(char *s, size_t n) {
    size_t o = 0;
    for (size_t i = 0; i < n;) {
        unsigned char c = (unsigned char)s[i];
        size_t l = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3
                 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
        int ok = l > 0 && i + l <= n;
        for (size_t k = 1; ok && k < l; k++) ok = ((unsigned char)s[i + k] & 0xC0) == 0x80;
        if (ok && l >= 3) {
            unsigned char d = (unsigned char)s[i + 1];
            if ((c == 0xE0 && d < 0xA0) || (c == 0xED && d > 0x9F) || (c == 0xF0 && d < 0x90) || (c == 0xF4 && d > 0x8F))
                ok = 0;   /* overlong, surrogate or past U+10FFFF */
        }
        if (!ok) { i++; continue; }
        memmove(s + o, s + i, l);
        o += l;
        i += l;
    }
    s[o] = '\0';
    return o;
}

/* Text of generated ids (prompt excluded), surrounding whitespace stripped. */
static char *co_text(const co_model_t *m, const int *ids, int n) {
    size_t cap = 64, len = 0;
    for (int i = 0; i < n; i++)
        if (ids[i] >= 0 && ids[i] < m->vocab && m->pieces[ids[i]]) cap += strlen(m->pieces[ids[i]]);
    cap += (size_t)n;
    char *s = (char *)malloc(cap);
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= m->vocab) continue;
        if (m->byte_of[id] >= 0) { s[len++] = (char)m->byte_of[id]; continue; }
        const char *p = m->pieces[id];
        if (!p) continue;
        size_t l = strlen(p);
        memcpy(s + len, p, l);
        len += l;
    }
    s[len] = '\0';
    len = utf8_clean(s, len);
    size_t a = 0;
    while (a < len && isspace((unsigned char)s[a])) a++;
    while (len > a && isspace((unsigned char)s[len - 1])) len--;
    memmove(s, s + a, len - a);
    s[len - a] = '\0';
    return s;
}

/* Length of the longest prefix of s[0..n) that ends on a UTF-8 boundary. */
static size_t utf8_whole(const char *s, size_t n) {
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) { i--; back++; }
    if (i == 0) return 0;
    unsigned char c = (unsigned char)s[i - 1];
    int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    return (back + 1 >= need) ? n : i - 1;
}

typedef struct {
    qwen_ctx_t *ctx;
    size_t emitted;      /* bytes of this segment's text already sent to token_cb */
    int space;           /* a space goes before it */
} co_emit_t;

static void co_emit_progress(const co_model_t *m, co_emit_t *em, const int *ids, int n, int final) {
    if (!em || !em->ctx->token_cb) return;
    char *t = co_text(m, ids, n);
    size_t l = strlen(t);
    if (!final) l = utf8_whole(t, l);
    if (l > em->emitted) {
        char save = t[l];
        t[l] = '\0';
        if (em->space) { em->space = 0; em->ctx->token_cb(" ", em->ctx->token_cb_userdata); }
        em->ctx->token_cb(t + em->emitted, em->ctx->token_cb_userdata);
        t[l] = save;
        em->emitted = l;
    }
    free(t);
}

/* Greedy token of each of n final hidden rows. */
static void co_argmax_rows(co_model_t *m, const float *xo, int n, int *best) {
    qwen_argmax_matvec_bf16_multi(xo, m->Hd, m->emb, m->Hd, m->vocab, n, best);
}

/* A loop goes round many times; people repeat a few words once ("de la meilleure ...,
 * de la meilleure ..."), so an n-gram is let through twice. */
#define CO_NGRAM_TIMES 2

/* 1 for a token that is a later byte of a character written as byte tokens. */
static int tok_continues(const co_model_t *m, int id) {
    return id >= 0 && id < m->vocab && m->byte_of[id] >= 0x80 && m->byte_of[id] <= 0xBF;
}

/* Tokens in the n-gram that ends with the next token (cont: it continues a character),
 * 0 if seq is too short. As transformers' NoRepeatNGram, but a character written as
 * several byte tokens counts once: two rare characters in a row are not an n-gram. */
static int co_ngram_len(const co_model_t *m, const int *seq, int len, int cont) {
    int ng = m->no_repeat_ngram, units = !cont, i = len;
    if (ng <= 0) return 0;
    while (i > 0 && units < ng) units += !tok_continues(m, seq[--i]);
    return units < ng ? 0 : len - i + 1;
}

/* 1 if cand would end an n-gram that seq[0..len) holds CO_NGRAM_TIMES times already. */
static int co_banned(const co_model_t *m, const int *seq, int len, int cand) {
    int g = co_ngram_len(m, seq, len, tok_continues(m, cand)), times = 0;
    for (int j = 0; g > 0 && j + g <= len; j++)
        times += seq[j + g - 1] == cand && memcmp(seq + j, seq + len - g + 1, (size_t)(g - 1) * sizeof(int)) == 0;
    return times >= CO_NGRAM_TIMES;
}

/* Rule out every token co_banned is 1 for. */
static void co_ban(const co_model_t *m, const int *seq, int len, float *logits) {
    for (int cont = 0; cont < 2; cont++) {
        int g = co_ngram_len(m, seq, len, cont);
        for (int j = 0; g > 0 && j + g <= len; j++)
            if (tok_continues(m, seq[j + g - 1]) == cont &&
                memcmp(seq + j, seq + len - g + 1, (size_t)(g - 1) * sizeof(int)) == 0 &&
                co_banned(m, seq, len, seq[j + g - 1])) logits[seq[j + g - 1]] = -1e30f;
    }
}

/* Greedy next token from a final hidden state, given the sequence so far. */
static int co_pick(co_model_t *m, const float *xrow, int grow, int best, const int *seq, int len,
                   float *logits) {
    if (m->gpu_failed) return m->tok_eos;
    if (!co_banned(m, seq, len, best)) return best;
#ifdef USE_GGML
    if (m->gpu) co_gpu_logits_row(m, grow, logits);
    else
#endif
    qwen_linear_nobias_bf16(logits, xrow, m->emb, 1, m->Hd, m->vocab);
    (void)grow;
    co_ban(m, seq, len, logits);
    int b = 0;
    for (int i = 1; i < m->vocab; i++) if (logits[i] > logits[b]) b = i;
    return b;
}

/* Decoder over n tokens at pos0..: each row's greedy token in best (CPU: the rows'
 * hidden states also in xo). */
static void co_batch(co_model_t *m, const int *toks, int n, int pos0, float *xo, int *best) {
#ifdef USE_GGML
    if (m->gpu) {
        if (co_gpu_decode(m, toks, n, pos0, best) != 0)
            for (int i = 0; i < n; i++) best[i] = m->tok_eos;   /* GPU failed: stop */
        return;
    }
#endif
    co_dec_multi(m, toks, n, pos0, xo);
    co_argmax_rows(m, xo, n, best);
}

/* Greedy decode; ids gets the tokens (no prompt, no EOS), returns their count. A
 * draft (e.g. the previous stream step's tokens) is checked up to CO_MULTI tokens
 * per pass; the result is the same as decoding token by token. The output starts
 * with the draft's first n_force tokens whatever the model would pick there. */
/* 1 if token id writes a letter or a digit (or a byte of a character). */
static int tok_writes(const co_model_t *m, int id) {
    if (id < 0 || id >= m->vocab) return 0;
    if (m->byte_of[id] >= 0) return 1;
    const char *p = m->pieces[id];
    if (!p) return 0;
    while (*p) if (norm_cp(utf8_next(&p))) return 1;
    return 0;
}

/* co_pick among the tokens that write something: the text has to go on here. */
static int co_pick_writing(co_model_t *m, const float *xrow, int grow, const int *seq, int len, float *logits) {
    if (m->gpu_failed) return m->tok_eos;
#ifdef USE_GGML
    if (m->gpu) co_gpu_logits_row(m, grow, logits);
    else
#endif
    qwen_linear_nobias_bf16(logits, xrow, m->emb, 1, m->Hd, m->vocab);
    (void)grow;
    co_ban(m, seq, len, logits);
    int b = -1;
    for (int i = 0; i < m->vocab; i++)
        if (logits[i] > -1e29f && (b < 0 || logits[i] > logits[b]) && tok_writes(m, i)) b = i;
    return b < 0 ? m->tok_eos : b;
}

/* co_pick without the token no: the next best way on from here. */
static int co_pick_not(co_model_t *m, const float *xrow, int grow, const int *seq, int len, float *logits, int no) {
    if (m->gpu_failed) return m->tok_eos;
#ifdef USE_GGML
    if (m->gpu) co_gpu_logits_row(m, grow, logits);
    else
#endif
    qwen_linear_nobias_bf16(logits, xrow, m->emb, 1, m->Hd, m->vocab);
    (void)grow;
    co_ban(m, seq, len, logits);
    if (no >= 0 && no < m->vocab) logits[no] = -1e30f;
    int b = 0;
    for (int i = 1; i < m->vocab; i++) if (logits[i] > logits[b]) b = i;
    return b;
}

static int gen_loop(const co_model_t *m, const int *ids, int n, int nf, int *from, int *to);
#define CO_LOOP_EVERY 8          /* tokens between two looks for a loop while decoding */

/* Greedy decoding for the audio the decoder is set up with. draft: tokens expected
 * (verified in batches); its first n_force are forced. go_on: the token after the
 * forced ones writes something (the decoder may not end or only punctuate there). */
static int co_generate(co_model_t *m, int *ids, int max_new, co_emit_t *em, const int *draft, int n_draft,
                       int n_force, int go_on) {
    int seq[CO_MAX_LEN + CO_MULTI];
    int nrow = CO_MULTI > CO_PROMPT_LEN ? CO_MULTI : CO_PROMPT_LEN;
    float *xo = (float *)malloc((size_t)nrow * m->Hd * sizeof(float));
    float *logits = (float *)malloc((size_t)m->vocab * sizeof(float));
    int toks[CO_MULTI], best[CO_MULTI > CO_PROMPT_LEN ? CO_MULTI : CO_PROMPT_LEN];
    int prompt[CO_PROMPT_LEN] = {m->tok_space, m->tok_ctx, m->tok_sot, m->tok_pnc,
                                 m->clean_mode ? m->tok_clean : m->tok_verbatim, m->lang_tok};
    memcpy(seq, prompt, sizeof(prompt));
    co_batch(m, prompt, CO_PROMPT_LEN, 0, xo, best);
    int lr = CO_PROMPT_LEN - 1;
    int len = CO_PROMPT_LEN;                    /* tokens in the KV cache */
    int pending = co_pick(m, xo + (size_t)lr * m->Hd, lr, best[lr], seq, len, logits);
    if (n_force > n_draft) n_force = n_draft;
    if (n_force > 0) pending = draft[0];
    int n_out = 0, dp = 0;                      /* dp: draft index expected next */
    m->loop_met = 0;
    int checked = n_force, looped = 0;          /* tokens at the last look for a loop; one was met */
    int nb_max = CO_MULTI;                      /* adapts to how much of the draft holds */
    while (pending != m->tok_eos && n_out < max_new && len < CO_MAX_LEN) {
        if (m->call && qa_cancelled(m->call)) break;
        /* accept the pending token */
        ids[n_out++] = pending;
        seq[len] = pending;
        int next = draft ? qa_draft_follow(draft, n_draft, dp, n_out >= 2 ? ids[n_out - 2] : -1, pending, 1)
                         : -1;
        if (next >= 0) dp = next;
        if (em) co_emit_progress(m, em, ids, n_out, 0);
        /* batch: the pending token, then draft tokens that would follow it */
        int nb = 1;
        toks[0] = pending;
        if (next >= 0)
            while (nb < nb_max && dp + nb - 1 < n_draft && len + nb < CO_MAX_LEN) { toks[nb] = draft[dp + nb - 1]; nb++; }
        double tp0 = co_prof_on > 0 ? now_ms() : 0;
        co_batch(m, toks, nb, len, xo, best);
        if (co_prof_on > 0) co_prof[nb == 1 ? P_DPASS1 : P_DPASSN] += now_ms() - tp0;
        co_stat_pass++; co_stat_rows += nb; co_stat_draftless += nb == 1;
        int r = 0;
        for (;;) {
            /* row r predicts the token after toks[r]; context is seq[0..len+r] */
            seq[len + r] = toks[r];
            int pred = n_out < n_force ? draft[n_out]
                       : go_on && n_force > 0 && n_out == n_force
                             ? co_pick_writing(m, xo + (size_t)r * m->Hd, r, seq, len + r + 1, logits)
                             : co_pick(m, xo + (size_t)r * m->Hd, r, best[r], seq, len + r + 1, logits);
            if (r + 1 < nb && pred == toks[r + 1] && pred != m->tok_eos && n_out < max_new) {
                ids[n_out++] = pred;
                dp++;
                r++;
                if (em) co_emit_progress(m, em, ids, n_out, 0);
                continue;
            }
            pending = pred;
            break;
        }
        len += r + 1;
        if (nb > 1) nb_max = qa_draft_batch_size(nb, r + 1, CO_MULTI);
        /* A loop is stopped as it starts: the decoder goes back to the end of
         * its first round and on with the best token that does not go round again (what
         * follows the loop then comes from a clean context); a second loop ends the text. */
        if (m->loop_guard && n_out - checked >= CO_LOOP_EVERY) {
            checked = n_out;
            int from = 0, to = 0;
            if (gen_loop(m, ids, n_out, n_force, &from, &to)) {
                int was = ids[from];
                if (qwen_verbose >= 2)
                    qa_log("cohere: loop met at token %d of %d: %s\n", from, n_out,
                           looped ? "the text ends there" : "another way is taken");
                m->loop_met = 1;
                n_out = from;
                len = CO_PROMPT_LEN + from;
                checked = n_out;
                if (looped) { pending = m->tok_eos; break; }
                looped = 1;
                co_batch(m, seq + len - 1, 1, len - 1, xo, best);
                pending = co_pick_not(m, xo, 0, seq, len, logits, was);
            }
        }
    }
    if (em) co_emit_progress(m, em, ids, n_out, 1);
    co_stat_tok += n_out;
    free(xo); free(logits);
    return n_out;
}

/* Transcribe one clip (<= 35 s). Returns text; perf in *enc_ms, *dec_ms, *ntok. */
static char *co_clip(co_model_t *m, const float *x, int n, co_emit_t *em,
                     const int *draft, int n_draft, int n_force, int *out_ids, int *out_n,
                     float **ctc_hid, int *ctc_S,
                     double *enc_ms, double *dec_ms, int *ntok) {
    co_prof_init();
    double t0 = now_ms();
    int T = 0, S = 0;
    float *mel = co_mel(m, x, n, &T);
    if (co_prof_on > 0) co_prof[P_MEL] += now_ms() - t0;
    if (ctc_hid) *ctc_hid = NULL;
    if (ctc_S) *ctc_S = 0;
    if (!mel) { if (out_n) *out_n = 0; return strdup(""); }
    const char *dump = getenv("QUICKASR_COHERE_DUMP");  /* debug: write mel.f32, enc.f32, ctc8.f32 there */
    float *hid = NULL;
#ifdef USE_GGML
    if (m->gpu) {
        S = co_gpu_encode(m, mel, T, ctc_hid ? &hid : NULL);
        free(mel);
        double t1g = now_ms();
        if (ctc_hid) { *ctc_hid = hid; *ctc_S = S; }
        else free(hid);
        int ids[CO_MAX_LEN];
        int k = S > 0 ? co_generate(m, ids, CO_MAX_LEN, em, draft, n_draft, n_force, 0) : 0;
        if (out_ids) memcpy(out_ids, ids, (size_t)k * sizeof(int));
        if (out_n) *out_n = k;
        double t2g = now_ms();
        if (co_prof_on > 0) { co_prof[P_SUB] += t1g - t0; co_prof[P_DEC] += t2g - t1g; }
        if (enc_ms) *enc_ms += t1g - t0;
        if (dec_ms) *dec_ms += t2g - t1g;
        if (ntok) *ntok += k;
        return co_text(m, ids, k);
    }
#endif
    float *enc = co_encode(m, mel, T, &S, (ctc_hid || (dump && *dump)) ? &hid : NULL);
    if (dump && *dump && hid) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/ctc8.f32", dump);
        FILE *f = fopen(p, "wb");
        if (f) { fwrite(hid, sizeof(float), (size_t)S * m->D, f); fclose(f); }
    }
    if (ctc_hid) { *ctc_hid = hid; *ctc_S = S; hid = NULL; }
    free(hid);
    if (dump && *dump) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/mel.f32", dump);
        FILE *f = fopen(p, "wb");
        if (f) { fwrite(mel, sizeof(float), (size_t)T * CO_MEL, f); fclose(f); }
        snprintf(p, sizeof(p), "%s/enc.f32", dump);
        f = fopen(p, "wb");
        if (f) { fwrite(enc, sizeof(float), (size_t)S * m->D, f); fclose(f); }
    }
    free(mel);
    double t1 = now_ms();
    co_dec_setup(m, enc, S);
    if (co_prof_on > 0) co_prof[P_DSETUP] += now_ms() - t1;
    free(enc);
    int ids[CO_MAX_LEN];
    int k = co_generate(m, ids, CO_MAX_LEN, em, draft, n_draft, n_force, 0);
    if (out_ids) memcpy(out_ids, ids, (size_t)k * sizeof(int));
    if (out_n) *out_n = k;
    double t2 = now_ms();
    if (co_prof_on > 0) co_prof[P_DEC] += t2 - t1;
    if (enc_ms) *enc_ms += t1 - t0;
    if (dec_ms) *dec_ms += t2 - t1;
    if (ntok) *ntok += k;
    return co_text(m, ids, k);
}

typedef struct { char *s; size_t n, cap; } co_str_t;

static void cs_append(co_str_t *b, const char *p, size_t n) {
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2 + 64;
        b->s = (char *)realloc(b->s, b->cap);
    }
    memcpy(b->s + b->n, p, n);
    b->n += n;
    b->s[b->n] = '\0';
}

static void cs_set(co_str_t *b, const char *p, size_t n) { b->n = 0; cs_append(b, p ? p : "", p ? n : 0); }

static long *tok_offsets(const co_model_t *m, const int *ids, int n, const char *text);
static int quiet_point(const float *x, int lo, int hi);

/* transformers' CohereAsrFeatureExtractor._split_audio_chunks_energy */
static int co_split(const float *x, int n, int *starts, int max_chunks) {
    int chunk = (int)lroundf(CO_CLIP_SEC * QWEN_SAMPLE_RATE);
    int ctxs = (int)lroundf(CO_SPLIT_SEARCH_SEC * QWEN_SAMPLE_RATE);
    int win = 1600, k = 0, idx = 0;
    if ((float)n / QWEN_SAMPLE_RATE <= CO_CLIP_SEC - CO_SPLIT_SEARCH_SEC || n <= chunk) {
        starts[k++] = 0;
        starts[k] = n;
        return k;
    }
    while (idx < n && k < max_chunks) {
        starts[k++] = idx;
        if (idx + chunk >= n) break;
        int s0 = idx + chunk - ctxs > idx ? idx + chunk - ctxs : idx;
        int s1 = idx + chunk < n ? idx + chunk : n;
        int split;
        if (s1 <= s0) split = idx + chunk;
        else if (s1 - s0 <= win) split = (s0 + s1) / 2;
        else {
            double best = 1e300;
            split = s0;
            for (int i = 0; i < s1 - s0 - win; i += win) {
                double e = 0.0;
                for (int j = 0; j < win; j++) e += (double)x[s0 + i + j] * x[s0 + i + j];
                e = sqrt(e / win);
                if (e < best) { best = e; split = s0 + i; }
            }
        }
        if (split < idx + 1) split = idx + 1;
        if (split > n) split = n;
        idx = split;
    }
    starts[k] = n;
    return k;
}

/* Text written without spaces between words: Chinese and Japanese; with the language
 * detected, when most letters are Chinese characters or kana (as the reference has it). */
static int co_no_space_lang(const co_model_t *m, const char *joined) {
    if (!strcmp(m->lang_code, "ja") || !strcmp(m->lang_code, "zh")) return 1;
    if (m->lang_code[0]) return 0;
    int cj = 0, letters = 0;
    for (const char *q = joined; *q;) {
        unsigned c = utf8_next(&q);
        if (!norm_cp(c) || is_digit_cp(c)) continue;
        letters++;
        cj += (c >= 0x3040 && c <= 0x30FF) || (c >= 0x31F0 && c <= 0x31FF) || (c >= 0x3400 && c <= 0x4DBF) ||
              (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFF66 && c <= 0xFF9F) ||
              (c >= 0x20000 && c <= 0x2FA1F);
    }
    return 2 * cj > letters;
}

/* A stretch of the audio with its text. */
typedef struct {
    int start, end;      /* samples */
    char *text;
    float *ends;         /* CTC end time of each character, s from start; NULL: none */
    int n_ends;
    int unwritten;       /* co_ctc_unwritten */
    int n_tok;
} co_part_t;

static void co_part_free(co_part_t *p, int n) {
    for (int i = 0; i < n; i++) { free(p[i].text); free(p[i].ends); }
    free(p);
}

/* The decoder at times ends a clip early, or leaves out a stretch, though people go on
 * talking. From this many unwritten labels on (about 6 s of speech) a clip is decoded
 * again in two halves, which are taken if they leave much less unwritten; and so on with
 * each half, while it is longer than CO_RETRY_SEC. */
#define CO_UNWRITTEN_MAX 50
#define CO_RETRY_SEC 12

/* The text (tokens ids) was turned away from a loop, or lost its repeats. Words said over
 * and over look the same, and what follows them may be missing now: the text as the decoder
 * writes it freely after the first nf tokens is taken if the CTC head finds that one better
 * for the audio, which the decoder still has. Returns 1 if so. */
static int co_real_repeats(co_model_t *m, const float *hid, int S, int *ids, int *n_ids, int nf, char **text) {
    int free_ids[CO_MAX_LEN], guard = m->loop_guard;
    m->loop_guard = 0;
    int n = co_generate(m, free_ids, CO_MAX_LEN, NULL, ids, *n_ids, nf, 0);
    m->loop_guard = guard;
    char *free_text = co_text(m, free_ids, n);
    float *lg = co_ctc_logits(m, hid, S), sc = CO_NO_SCORE, free_sc = CO_NO_SCORE;
    size_t len = strlen(free_text) > strlen(*text) ? strlen(free_text) : strlen(*text);
    float *times = (float *)malloc((len + 1) * sizeof(float));
    long *off = tok_offsets(m, ids, *n_ids, *text), *free_off = tok_offsets(m, free_ids, n, free_text);
    co_ctc_times(m, hid, lg, S, *text, off, *n_ids, times, &sc);
    co_ctc_times(m, hid, lg, S, free_text, free_off, n, times, &free_sc);
    free(times); free(off); free(free_off);
    int real = free_sc > sc;
    if (qwen_verbose >= 2)
        qa_log("cohere: with the repeats CTC score %.1f, without %.1f: %s\n", free_sc, sc, real ? "kept" : "dropped");
    if (real) {
        char *t = *text;
        *text = free_text;
        free_text = t;
        memcpy(ids, free_ids, (size_t)n * sizeof(int));
        *n_ids = n;
    }
    free(free_text);
    return real;
}

/* Decode samples [start, end): one part, or more if some speech was left out. */
static co_part_t *co_decode_parts(co_model_t *m, qwen_ctx_t *ctx, const float *samples, int start, int end,
                                  co_emit_t *em, int *n_parts) {
    co_part_t *p = (co_part_t *)calloc(1, sizeof(*p));
    *p = (co_part_t){.start = start, .end = end};
    *n_parts = 1;
    int ids[CO_MAX_LEN], n_ids = 0, S = 0;
    float *hid = NULL;
    m->loop_guard = em == NULL;   /* what went out already cannot be taken back */
    p->text = co_clip(m, samples + start, end - start, em, NULL, 0, 0, ids, &n_ids,
                      m->has_ctc ? &hid : NULL, m->has_ctc ? &S : NULL,
                      &ctx->perf_encode_ms, &ctx->perf_decode_ms, &p->n_tok);
    m->loop_guard = 0;
    if (!hid) return p;
    double t0 = now_ms();
    if (m->loop_met) {
        p->n_tok -= n_ids;
        co_real_repeats(m, hid, S, ids, &n_ids, 0, &p->text);
        p->n_tok += n_ids;
    }
    p->ends = (float *)malloc((strlen(p->text) + 1) * sizeof(float));
    long *off = tok_offsets(m, ids, n_ids, p->text);
    float *lg = co_ctc_logits(m, hid, S);
    p->n_ends = co_ctc_times(m, hid, lg, S, p->text, off, n_ids, p->ends, NULL);
    free(off);
    if (lg) p->unwritten = co_ctc_unwritten(m, lg, S, p->ends, p->n_ends);
    free(hid);
    ctx->perf_decode_ms += now_ms() - t0;
    if (p->unwritten < CO_UNWRITTEN_MAX || end - start < CO_RETRY_SEC * QWEN_SAMPLE_RATE || qa_should_stop(ctx))
        return p;

    int n = end - start, cut = start + quiet_point(samples + start, n / 3, n - n / 3), na = 0, nb = 0;
    co_part_t *a = co_decode_parts(m, ctx, samples, start, cut, NULL, &na);
    co_part_t *b = co_decode_parts(m, ctx, samples, cut, end, NULL, &nb);
    int left = 0;
    for (int i = 0; i < na; i++) left += a[i].unwritten;
    for (int i = 0; i < nb; i++) left += b[i].unwritten;
    int better = 3 * left <= 2 * p->unwritten;
    if (qwen_verbose >= 2)
        qa_log("cohere: %.1f-%.1f s left speech out (%d), in two halves %d: %s\n", (double)start / QWEN_SAMPLE_RATE,
               (double)end / QWEN_SAMPLE_RATE, p->unwritten, left, better ? "taken" : "not taken");
    if (!better || qa_should_stop(ctx)) { co_part_free(a, na); co_part_free(b, nb); return p; }
    co_part_free(p, 1);
    a = (co_part_t *)realloc(a, (size_t)(na + nb) * sizeof(*a));
    memcpy(a + na, b, (size_t)nb * sizeof(*b));
    free(b);
    *n_parts = na + nb;
    return a;
}

char *cohere_transcribe_audio(qwen_ctx_t *ctx, const float *samples, int n_samples) {
    co_model_t *m = (co_model_t *)ctx->cohere;
    m->call = ctx;
    double t0 = now_ms();
    ctx->perf_encode_ms = ctx->perf_decode_ms = 0;
    ctx->perf_text_tokens = 0;
    int max_chunks = n_samples / (QWEN_SAMPLE_RATE) + 4;
    int *starts = (int *)malloc((size_t)(max_chunks + 1) * sizeof(int));
    int nc = co_split(samples, n_samples, starts, max_chunks);
    co_str_t spaced = {0}, tight = {0};
    cs_set(&spaced, NULL, 0);
    cs_set(&tight, NULL, 0);
    for (int c = 0; c < nc && !qa_should_stop(ctx); c++) {
        /* The text goes out with a space before it, if it needs one: as it is decoded
         * without a CTC head, else when nothing is left out. */
        co_emit_t em = {ctx, 0, tight.n > 0 && !co_no_space_lang(m, tight.s)};
        int np = 0;
        co_part_t *p = co_decode_parts(m, ctx, samples, starts[c], starts[c + 1], m->has_ctc ? NULL : &em, &np);
        for (int i = 0; i < np; i++) {
            ctx->perf_text_tokens += p[i].n_tok;
            if (getenv("QUICKASR_COHERE_TIMES") && p[i].ends) {
                const char *q = p[i].text;
                for (int k = 0; k < p[i].n_ends; k++) {
                    const char *s0 = q;
                    utf8_next(&q);
                    qa_log("%.*s@%.2f ", (int)(q - s0), s0, p[i].ends[k]);
                }
                qa_log("\n");
            }
            if (qa_should_stop(ctx)) continue;
            qa_segment_cues(ctx, samples + p[i].start, p[i].end - p[i].start, p[i].start, p[i].text, p[i].ends, p[i].n_ends);
            if (!p[i].text[0]) continue;
            if (m->has_ctc && ctx->token_cb) {
                if (tight.n > 0 && !co_no_space_lang(m, tight.s)) ctx->token_cb(" ", ctx->token_cb_userdata);
                ctx->token_cb(p[i].text, ctx->token_cb_userdata);
            }
            if (spaced.n > 0) cs_append(&spaced, " ", 1);
            cs_append(&spaced, p[i].text, strlen(p[i].text));
            cs_append(&tight, p[i].text, strlen(p[i].text));
        }
        co_part_free(p, np);
    }
    free(starts);
    char *out;
    if (co_no_space_lang(m, tight.s)) { out = tight.s; free(spaced.s); }
    else { out = spaced.s; free(tight.s); }
    ctx->perf_audio_ms = 1000.0 * n_samples / QWEN_SAMPLE_RATE;
    ctx->perf_total_ms = now_ms() - t0;
    return out;
}

/* ========================================================================
 * Streaming: sliding window decoded again every chunk, LocalAgreement-2
 *
 * The committed tokens inside the window are forced on the decoder, which
 * goes on after them, so committed text is never decoded a second time and
 * nothing has to be matched against it. What follows is compared with the
 * previous steps' and the common prefix is committed, in whole tokens; text
 * CO_HOLD_SEC old that two steps agree on but for a word here and there is
 * committed too, or a stretch of crosstalk stalls the window until it is
 * dropped. A decoder loop is stopped as it starts (the decoder takes another
 * way on from its first round); one that gets through is taken out. CTC
 * forced alignment times the characters: past CO_TRIM_SEC the window starts
 * again where a committed token ends, CO_OVERLAP_SEC before the end of the
 * committed text, and the tokens before the cut leave the forced prefix
 * (without a CTC head: at a quiet point, checked by decoding the head). Past
 * CO_FORCE_SEC without a cut, everything is committed and the window restarts.
 * docs/streaming.md describes the details.
 * ======================================================================== */

static double CO_TRIM_SEC = 15.0;   /* QUICKASR_COHERE_TRIM */
static double CO_OVERLAP_SEC = 3.0; /* QUICKASR_COHERE_OVERLAP */
#define CO_KEEP_SEC 4.0
#define CO_FORCE_SEC 25.0
#define CO_RESUME_TOKENS 4       /* context tokens forced when decoding resumes inside a window */
#define CO_GAP_SEC 3.0           /* time without text, with speech in it, that is decoded again */
#define CO_GAP_MARGIN 2.0        /* CTC score the new text may lose for each character it adds */
#define CO_HIST 4                /* earlier steps' continuations the new one is compared with */
#define CO_HOLD_SEC 6.0          /* text this old and still uncommitted: loose agreement commits it */
#define CO_GO_MIN 3              /* characters the decoder has to add when it is made to go on */
#define CO_LOOSE_RUN 3           /* characters in a row that count as agreeing */
#define CO_LOOSE_MAX 400         /* characters compared */
#define CO_LOOP_WIN 64           /* a loop: this many characters, half of them the same as */
#define CO_LOOP_LAG 20           /* the one a fixed distance, up to this, before */
#define CO_LOOP_TAIL 24          /* characters that tell whether the loop goes on */

typedef struct {
    qwen_ctx_t *ctx;
    co_model_t *m;
    co_str_t total;      /* all committed text */
    co_str_t prev;       /* previous step's uncommitted continuation */
    co_str_t old[CO_HIST - 1]; /* other continuations seen since the last commit, newest first */
    double last_t;       /* stream time (s) where the last committed character ends, -1: unknown */
    int hyp[CO_MAX_LEN]; /* previous step's tokens for the window: the next step's draft */
    int n_hyp;
    int nf;              /* the first nf of them are committed: the next step starts with them */
    int open_punct;      /* a flush committed the punctuation after them; the decoder may write it again */
    int spaced;          /* language writes spaces between words (-1: undecided) */
} co_stream_t;

static int st_spaced(co_stream_t *st, const char *sample) {
    if (st->m->lang_code[0]) return !co_no_space_lang(st->m, "");
    if (st->spaced < 0 && strlen(sample) >= 12) st->spaced = !co_no_space_lang(st->m, sample);
    return st->spaced != 0;
}

/* Commit text (append to total, adding a seam space when needed) and report the tail. */
static void st_emit(co_stream_t *st, const char *commit, size_t n, const char *tail) {
    co_str_t c = {0};
    if (n > 0) {
        int spaced = st_spaced(st, commit);
        unsigned char first = (unsigned char)commit[0];
        if (spaced && st->total.n > 0 && !isspace((unsigned char)st->total.s[st->total.n - 1]) &&
            !isspace(first) && !(first < 0x80 && ispunct(first)))
            cs_append(&c, " ", 1);
        size_t a = 0;
        if (st->total.n == 0) while (a < n && isspace((unsigned char)commit[a])) a++;
        cs_append(&c, commit + a, n - a);
        cs_append(&st->total, c.s, c.n);
    }
    qwen_ctx_t *ctx = st->ctx;
    const char *cm = c.s ? c.s : "";
    if (ctx->stream_update_cb) ctx->stream_update_cb(cm, tail ? tail : "", ctx->stream_update_cb_userdata);
    else if (ctx->token_cb && c.n > 0) ctx->token_cb(cm, ctx->token_cb_userdata);
    free(c.s);
}

/* Longest common prefix of a and b on content characters (punctuation and
 * spaces ignored): byte offset in a just after the last matching content char. */
static size_t lcp_content(const char *a, const char *b) {
    const char *pa = a, *pb = b;
    size_t best = 0;
    for (;;) {
        unsigned ca = 0, cb = 0;
        while (*pa) { const char *q = pa; ca = norm_cp(utf8_next(&q)); if (ca) break; pa = q; }
        while (*pb) { const char *q = pb; cb = norm_cp(utf8_next(&q)); if (cb) break; pb = q; }
        if (!*pa || !*pb || ca != cb) return best;
        utf8_next(&pa); utf8_next(&pb);
        best = (size_t)(pa - a);
    }
}

/* Content characters (letters and digits) in s[0..n). */
static int content_count(const char *s, size_t n) {
    int c = 0;
    for (const char *q = s; *q && (size_t)(q - s) < n;) if (norm_cp(utf8_next(&q))) c++;
    return c;
}

/* Content characters of s[0..n) into cp (and where each ends, as byte offsets), at most cap. */
static int content_chars(const char *s, size_t n, unsigned *cp, size_t *end, int cap) {
    int c = 0;
    for (const char *q = s; *q && (size_t)(q - s) < n && c < cap;) {
        unsigned u = norm_cp(utf8_next(&q));
        if (u) { cp[c] = u; end[c] = (size_t)(q - s); c++; }
    }
    return c;
}

/* Loose agreement of a[0..lim) with b, an earlier continuation: the longest prefix of a
 * that ends in CO_LOOSE_RUN or more characters b has in a row too, and of which, like
 * of b up to there, three fifths are such runs in the same order. Two steps that differ
 * in a word and meet again agree on what surrounds it. Returns the prefix's bytes. */
static size_t agree_loose(const char *a, size_t lim, const char *b) {
    unsigned *ca = (unsigned *)malloc(CO_LOOSE_MAX * sizeof(unsigned)), *cb = (unsigned *)malloc(CO_LOOSE_MAX * sizeof(unsigned));
    size_t *ea = (size_t *)malloc(CO_LOOSE_MAX * sizeof(size_t)), *eb = (size_t *)malloc(CO_LOOSE_MAX * sizeof(size_t));
    int na = content_chars(a, lim, ca, ea, CO_LOOSE_MAX), nb = content_chars(b, strlen(b), cb, eb, CO_LOOSE_MAX);
    size_t best = 0;
    if (na >= 2 * CO_LOOSE_RUN && nb >= CO_LOOSE_RUN) {
        /* longest common subsequence, then its pairs from the start */
        int W = nb + 1;
        unsigned short *d = (unsigned short *)calloc((size_t)(na + 1) * W, sizeof(unsigned short));
        for (int i = na - 1; i >= 0; i--)
            for (int j = nb - 1; j >= 0; j--) {
                unsigned short v = ca[i] == cb[j] ? (unsigned short)(d[(i + 1) * W + j + 1] + 1) : d[(i + 1) * W + j];
                if (d[i * W + j + 1] > v) v = d[i * W + j + 1];
                d[i * W + j] = v;
            }
        int *mt = (int *)malloc((size_t)na * sizeof(int));
        for (int i = 0; i < na; i++) mt[i] = -1;
        for (int i = 0, j = 0; i < na && j < nb;) {
            if (ca[i] == cb[j] && d[i * W + j] == d[(i + 1) * W + j + 1] + 1) { mt[i] = j; i++; j++; }
            else if (d[(i + 1) * W + j] >= d[i * W + j + 1]) i++;
            else j++;
        }
        free(d);
        int in_run = 0;   /* characters of a so far that are in runs */
        for (int i = 0; i < na;) {
            if (mt[i] < 0) { i++; continue; }
            int e = i + 1;
            while (e < na && mt[e] == mt[e - 1] + 1) e++;
            if (e - i >= CO_LOOSE_RUN) {
                in_run += e - i;
                if (e >= 2 * CO_LOOSE_RUN && 5 * in_run >= 3 * e && 5 * in_run >= 3 * (mt[e - 1] + 1)) best = ea[e - 1];
            }
            i = e;
        }
        free(mt);
    }
    free(ca); free(cb); free(ea); free(eb);
    return best;
}

/* Quietest 100 ms of x[lo, hi) (RMS over 1600 samples, step 400); -1 if none. */
static int quiet_point(const float *x, int lo, int hi) {
    int best = -1;
    double be = 1e300;
    for (int i = lo; i + 1600 <= hi; i += 400) {
        double e = 0;
        for (int j = 0; j < 1600; j++) e += (double)x[i + j] * x[i + j];
        if (e < be) { be = e; best = i + 800; }
    }
    return best;
}

/* off[j], j = 0..n: bytes of text (that of ids[0..n)) which the first j tokens give,
 * -1 where they end inside a character (one written as several byte tokens) or their
 * text is not a prefix of it: the tokens can only be split where off is not -1. */
static long *tok_offsets(const co_model_t *m, const int *ids, int n, const char *text) {
    long *off = (long *)malloc((size_t)(n + 1) * sizeof(long));
    long last = 0;
    off[0] = 0;
    for (int j = 1; j <= n; j++) {
        char *t = co_text(m, ids, j);
        long l = (long)strlen(t);
        int id = ids[j - 1];
        int byte = id >= 0 && id < m->vocab && m->byte_of[id] >= 0;
        if (strncmp(t, text, (size_t)l) != 0 || (byte && l == last)) off[j] = -1;
        else off[j] = last = l;
        free(t);
    }
    return off;
}

/* The decoder can fall into a loop ("you talk to people, you talk about it, you talk ...")
 * that the n-gram ban does not stop when a word in it varies. A loop is CO_LOOP_WIN
 * characters of which half repeat the one a fixed distance before (digits aside:
 * counting repeats them). Finds the first in the text after the first nf of the tokens
 * ids[0..n) and returns the tokens [*from, *to) that hold its repeats, the first round
 * left in place; 0 if there is none. */
static int loop_find(int n, int nf, const char *text, const long *off, int *from, int *to) {
    enum { CAP = 1024 };
    unsigned *c = (unsigned *)malloc(CAP * sizeof(unsigned));
    size_t *e = (size_t *)malloc(CAP * sizeof(size_t));
    int nc = content_chars(text, strlen(text), c, e, CAP);
    int c0 = 0;   /* characters of the first nf tokens */
    while (c0 < nc && e[c0] <= (size_t)off[nf]) c0++;
    int cut = -1, end = -1;
    for (int p = 1; p <= CO_LOOP_LAG && nc >= CO_LOOP_WIN; p++) {
        int run = 0;   /* repeats in the window that ends at i */
        for (int i = 0; i < nc; i++) {
            run += i >= p && c[i] == c[i - p] && !(c[i] >= '0' && c[i] <= '9');
            if (i >= CO_LOOP_WIN) { int j = i - CO_LOOP_WIN; run -= j >= p && c[j] == c[j - p] && !(c[j] >= '0' && c[j] <= '9'); }
            if (i + 1 < CO_LOOP_WIN || 2 * run < CO_LOOP_WIN || i < c0) continue;
            /* where in the window the repeats set in: three quarters of the next 2p characters */
            int w = i + 1 - CO_LOOP_WIN, at = -1;
            for (int a = w > p ? w : p; a + 2 * p <= i + 1 && at < 0; a++) {
                int k = 0;
                for (int b = a; b < a + 2 * p; b++) k += c[b] == c[b - p];
                if (c[a] == c[a - p] && 4 * k >= 6 * p) at = a;
            }
            if (at < 0) at = w + CO_LOOP_WIN / 2;
            if (at < c0) at = c0;
            if (cut < 0 || at < cut) {
                /* and where they stop. The period of a loop drifts as its words vary, so
                 * it goes on for as long as half of the last CO_LOOP_TAIL characters
                 * repeat at some distance; it ends with the last one that does. */
                cut = at; end = i + 1;
                for (int b = i + 2, q0 = p; b <= nc; b++) {
                    int bq = 0, bk = 0;
                    for (int q = 1; q <= CO_LOOP_LAG; q++) {
                        int k = 0;
                        for (int x = b - CO_LOOP_TAIL; x < b; x++) k += x >= q && c[x] == c[x - q];
                        if (k > bk) { bk = k; bq = q; }
                    }
                    if (2 * bk < CO_LOOP_TAIL) break;
                    q0 = bq;
                    for (int x = b - 1; x >= end; x--) if (x >= q0 && c[x] == c[x - q0]) { end = x + 1; break; }
                }
            }
            break;
        }
    }
    int found = 0;
    if (cut >= 0 && end > cut) {
        size_t lo = cut > 0 ? e[cut - 1] : 0, hi = e[end - 1];
        int j1 = n, j2 = n;
        while (j1 > nf && (off[j1] < 0 || (size_t)off[j1] > lo)) j1--;
        while (j2 > j1 && (off[j2] < 0 || (size_t)off[j2] > hi)) j2--;
        if (j2 > j1) { *from = j1; *to = j2; found = 1; }
    }
    free(c); free(e);
    return found;
}

/* loop_find on the tokens ids[0..n) while they are being decoded. */
static int gen_loop(const co_model_t *m, const int *ids, int n, int nf, int *from, int *to) {
    if (nf < 0) nf = 0;
    if (n <= nf) return 0;
    char *text = co_text(m, ids, n);
    long *off = tok_offsets(m, ids, n, text);
    int f = off[nf] >= 0 && loop_find(n, nf, text, off, from, to);
    free(off); free(text);
    return f;
}

/* Take the loops out of ids[0..n) after its first nf tokens; returns the tokens left. */
static int loop_cut(const co_model_t *m, int *ids, int n, int nf) {
    for (int round = 0; round < 6; round++) {
        char *text = co_text(m, ids, n);
        long *off = tok_offsets(m, ids, n, text);
        int from = 0, to = 0, f = off[nf] >= 0 && loop_find(n, nf, text, off, &from, &to);
        if (f && qwen_verbose >= 2)
            qa_log("[cohere stream] loop: tokens %d-%d of %d taken out of \"%s\"\n", from, to, n, text + off[nf]);
        free(off); free(text);
        if (!f) break;
        memmove(ids + from, ids + to, (size_t)(n - to) * sizeof(int));
        n -= to - from;
    }
    return n;
}

/* The tokens of hyp[0..n) up to the last one with a content character: text committed
 * at a flush is forced up to there, and its final punctuation, which the decoder puts
 * at the end of any audio, is left for it to write again or not. */
static int content_tokens(const char *text, const long *off, int n, int floor) {
    int j = n;
    while (j > floor && off[j - 1] >= 0 && off[j] >= 0 &&
           content_count(text + off[j - 1], (size_t)(off[j] - off[j - 1])) == 0)
        j--;
    return j;
}

/* Drop the first j tokens of the window (its start moved past their audio). */
static void st_shift(co_stream_t *st, int j) {
    memmove(st->hyp, st->hyp + j, (size_t)(st->n_hyp - j) * sizeof(int));
    st->n_hyp -= j;
    st->nf -= j;
}

/* No continuation is left to compare the next step's with. */
static void st_forget(co_stream_t *st) {
    cs_set(&st->prev, "", 0);
    for (int i = 0; i < CO_HIST - 1; i++) cs_set(&st->old[i], "", 0);
}

/* The uncommitted tail is final (a flush with no new audio): all tokens are committed. */
static void st_commit_tail(co_stream_t *st) {
    if (st->prev.n > 0) st_emit(st, st->prev.s, st->prev.n, "");
    st_forget(st);
    char *text = co_text(st->m, st->hyp, st->n_hyp);
    long *off = tok_offsets(st->m, st->hyp, st->n_hyp, text);
    st->nf = content_tokens(text, off, st->n_hyp, st->nf);
    st->open_punct = st->nf < st->n_hyp;
    free(off);
    free(text);
}

/* Decode the window [b_sec, b_sec + n) and commit what two steps agree on (all of
 * it when final). Returns where to move the window start (samples, 0: keep). */
static int st_step_guarded(co_stream_t *st, const float *x, int n, double b_sec, int final) {
    qwen_ctx_t *ctx = st->ctx;
    co_model_t *m = st->m;
    int use_ctc = m->has_ctc;
    float *hid = NULL;
    int hS = 0;
    char *hyp = co_clip(m, x, n, NULL, st->hyp, st->n_hyp, st->nf, st->hyp, &st->n_hyp,
                        use_ctc ? &hid : NULL, use_ctc ? &hS : NULL,
                        &ctx->perf_encode_ms, &ctx->perf_decode_ms, &ctx->perf_text_tokens);
    double t0 = co_prof_on > 0 ? now_ms() : 0;
    if (st->nf > st->n_hyp) st->nf = st->n_hyp;   /* decoding was cut short */
    int looped = m->loop_met, keep = loop_cut(m, st->hyp, st->n_hyp, st->nf);
    if (keep < st->n_hyp) {
        st->n_hyp = keep;
        free(hyp);
        hyp = co_text(m, st->hyp, keep);
        looped = 1;
    }
    if (looped && hid) co_real_repeats(m, hid, hS, st->hyp, &st->n_hyp, st->nf, &hyp);
    int cap = (int)strlen(hyp) + 1, ncp = 0;
    float *tm = NULL;
    float sc = CO_NO_SCORE;   /* CTC score of hyp */
    long *off = tok_offsets(m, st->hyp, st->n_hyp, hyp);
    if (hid) {
        tm = (float *)malloc((size_t)cap * sizeof(float));
        ncp = co_ctc_times(m, hid, NULL, hS, hyp, off, st->n_hyp, tm, &sc);
    }
    while (st->nf > 0 && off[st->nf] < 0) st->nf--;
    /* code point index of a byte offset of hyp */
    #define CP_AT(o) ({ int _c = 0; for (const char *_q = hyp; *_q && (size_t)(_q - hyp) < (size_t)(o); ) { utf8_next(&_q); _c++; } _c; })
    double nsec = (double)n / QWEN_SAMPLE_RATE;
    /* The decoder sometimes leaves speech out of a long window: it ends early, or
     * jumps ahead. The aligned times show it as CO_GAP_SEC or more between two
     * characters (or after the last) with speech in between. Where the text ends
     * early the decoder goes on from it, made to write at least a word; where it
     * jumps, the audio from a few tokens before the gap is decoded again with those
     * forced. What comes of it replaces the rest when it holds more and the CTC head
     * finds it the better text for this audio (up to twice). Only after the
     * committed tokens: those stay. */
    int same_enc = 1;   /* the decoder is still set up with this window's audio */
    double ce = st->last_t >= 0 ? st->last_t - b_sec : -1;   /* where the committed text ended */
    for (int round = 0; round < 2 && tm && st->n_hyp > 0 && sc > CO_NO_SCORE; round++) {
        double peak = 0;
        for (int i = 0; i + 1600 <= n; i += 1600) {
            double e = 0;
            for (int j = 0; j < 1600; j++) e += (double)x[i + j] * x[i + j];
            e = sqrt(e / 1600);
            if (e > peak) peak = e;
        }
        int cf = CP_AT(off[st->nf]), gi = -1;
        double g0 = 0;
        for (int i = cf; i <= ncp && gi < 0; i++) {
            double a = i > 0 ? tm[i - 1] : 0.0, z = i < ncp ? tm[i] - 0.2 : nsec;
            if (i == cf && ce >= 0 && ce < a) a = ce;   /* alignment moved it onto later speech */
            if (a < 0 || z - a < CO_GAP_SEC) continue;
            /* speech in the gap: 100 ms frames louder than a tenth of the window's loudest */
            double spoken = 0;
            for (int f = (int)(a * QWEN_SAMPLE_RATE) + 8000; f + 1600 <= (int)(z * QWEN_SAMPLE_RATE) && f + 1600 <= n; f += 1600) {
                double e = 0;
                for (int j = 0; j < 1600; j++) e += (double)x[f + j] * x[f + j];
                if (sqrt(e / 1600) > 0.1 * peak && sqrt(e / 1600) > 0.003) spoken += 0.1;
            }
            if (spoken >= 1.0) { gi = i; g0 = a; }
        }
        if (gi < 0) break;
        /* jg: the tokens before the gap; the last CO_RESUME_TOKENS of them are the context
         * (at the end of the text without its final punctuation, left to the decoder) */
        int jg = st->n_hyp;
        while (jg > st->nf && (off[jg] < 0 || CP_AT(off[jg]) > gi)) jg--;
        /* nothing but punctuation after the gap: the text ends early */
        int ends = gi == ncp || (off[jg] >= 0 && content_count(hyp + off[jg], strlen(hyp + off[jg])) == 0);
        if (ends) { int je = content_tokens(hyp, off, st->n_hyp, st->nf); if (je < jg) jg = je; }
        int tail = ends && same_enc && jg > 0;
        int jc = tail ? 0 : jg > CO_RESUME_TOKENS ? jg - CO_RESUME_TOKENS : 0;
        while (jc > 0 && off[jc] < 0) jc--;
        int cc = CP_AT(off[jc]);
        double ts = jc > 0 && cc > 0 && cc <= ncp && tm[cc - 1] >= 0 ? tm[cc - 1] : 0.0;
        if (ts > g0) ts = g0;
        int s0 = (int)(ts * QWEN_SAMPLE_RATE);
        int ids2[CO_MAX_LEN], k2 = 0, nc = jg - jc;
        char *t2;
        if (tail) {
            /* the text ends early: the decoder goes on from it, on the same audio */
            double td = now_ms();
            k2 = co_generate(m, ids2, CO_MAX_LEN, NULL, st->hyp, jg, jg, 1);
            ctx->perf_decode_ms += now_ms() - td;
            ctx->perf_text_tokens += k2;
            t2 = co_text(m, ids2, k2);
        } else {
            if (jc == 0 || s0 <= 0 || s0 >= n) break;   /* the same audio again would give the same text */
            t2 = co_clip(m, x + s0, n - s0, NULL, st->hyp + jc, nc, nc, ids2, &k2, NULL, NULL,
                         &ctx->perf_encode_ms, &ctx->perf_decode_ms, &ctx->perf_text_tokens);
            same_enc = 0;
        }
        int add = k2 - nc;
        if (add < 0) add = 0;
        if (jg + add > CO_MAX_LEN - CO_PROMPT_LEN) add = 0;
        if (add > 0) {
            /* a loop in the new text ends it */
            int *cl = (int *)malloc((size_t)(jg + add) * sizeof(int));
            memcpy(cl, st->hyp, (size_t)jg * sizeof(int));
            memcpy(cl + jg, ids2 + nc, (size_t)add * sizeof(int));
            add = loop_cut(m, cl, jg + add, jg) - jg;
            memcpy(ids2 + nc, cl + jg, (size_t)add * sizeof(int));
            free(cl);
        }
        int old_c = off[jg] >= 0 ? content_count(hyp + off[jg], strlen(hyp + off[jg])) : 0;
        char *tail_s = co_text(m, ids2 + nc, add);
        int new_c = content_count(tail_s, strlen(tail_s));
        int more = add > 0 && new_c > old_c + (jg < st->n_hyp && old_c > 0 ? 2 : 0) && (!tail || new_c >= CO_GO_MIN);
        /* the window's text with the new end, aligned to the same encoder states */
        int *cand = (int *)malloc((size_t)(jg + add + 1) * sizeof(int));
        memcpy(cand, st->hyp, (size_t)jg * sizeof(int));
        memcpy(cand + jg, ids2 + nc, (size_t)add * sizeof(int));
        char *ch = co_text(m, cand, jg + add);
        int ccap = (int)strlen(ch) + 1, cn = 0;
        float *ctm = (float *)malloc((size_t)ccap * sizeof(float)), sc2 = CO_NO_SCORE;
        long *coff = tok_offsets(m, cand, jg + add, ch);
        if (more) cn = co_ctc_times(m, hid, NULL, hS, ch, coff, jg + add, ctm, &sc2);
        free(coff);
        int take = more && sc2 > sc - CO_GAP_MARGIN * (new_c - old_c);
        if (qwen_verbose >= 2)
            qa_log("[cohere stream] gap %.2f-%.2fs of %.2fs at %.1fs: %s %.2fs \"%s\" for \"%s\" (%d chars for %d, score %.1f for %.1f) -> %s\n",
                   g0, gi < ncp ? tm[gi] : nsec, nsec, b_sec, tail ? "on" : "from", ts, tail_s, off[jg] >= 0 ? hyp + off[jg] : "?", new_c, old_c,
                   sc2, sc, take ? "taken" : "kept");
        free(tail_s);
        free(t2);
        if (!take) { free(cand); free(ch); free(ctm); break; }
        memcpy(st->hyp, cand, (size_t)(jg + add) * sizeof(int));
        st->n_hyp = jg + add;
        free(cand); free(hyp); free(off); free(tm);
        hyp = ch; tm = ctm; ncp = cn; sc = sc2;
        off = tok_offsets(m, st->hyp, st->n_hyp, hyp);
    }
    const char *rest = hyp + off[st->nf];
    if (st->open_punct)
        while (*rest) { const char *q = rest; if (norm_cp(utf8_next(&q))) break; rest = q; }
    size_t r0 = (size_t)(rest - hyp);
    size_t k = final ? strlen(rest) : lcp_content(rest, st->prev.s);
    if (!final) {
        /* a prefix an earlier step since the last commit had too; and of the text that
         * ends CO_HOLD_SEC or more before the window does, what one loosely agrees on */
        size_t lim = 0;
        if (tm) {
            int i = CP_AT(r0);
            for (const char *q = rest; *q && i < ncp && tm[i] >= 0 && tm[i] <= nsec - CO_HOLD_SEC; i++) {
                utf8_next(&q);
                lim = (size_t)(q - rest);
            }
        }
        for (int h = -1; h < CO_HIST - 1; h++) {
            const char *b = h < 0 ? st->prev.s : st->old[h].s;
            if (!b || !*b) continue;
            size_t kk = h < 0 ? 0 : lcp_content(rest, b);
            if (kk > k) k = kk;
            if (lim > k && (kk = agree_loose(rest, lim, b)) > k) k = kk;
        }
    }
    if (!final && k > 0 && k < strlen(rest) && st_spaced(st, rest)) {
        /* commit whole words only */
        while (k > 0 && !isspace((unsigned char)rest[k - 1])) k--;
    }
    if (final) {
        st->nf = content_tokens(hyp, off, st->n_hyp, st->nf);
        st->open_punct = st->nf < st->n_hyp;
    } else {
        /* commit whole tokens */
        int j = st->n_hyp;
        while (j > st->nf && (off[j] < 0 || (size_t)off[j] > r0 + k)) j--;
        if (j > st->nf && (size_t)off[j] > r0) {
            k = (size_t)off[j] - r0;
            st->nf = j;
            st->open_punct = 0;
        } else {
            k = 0;
        }
    }
    st_emit(st, rest, k, rest + k);
    if (k > 0 || final) {
        st_forget(st);
    } else if (st->prev.n > 0 && strcmp(st->prev.s, rest) != 0) {
        /* keep the previous continuation, unless an older one is the same */
        int h = 0;
        while (h < CO_HIST - 1 && strcmp(st->old[h].s, st->prev.s) != 0) h++;
        if (h == CO_HIST - 1) h--;
        co_str_t keep = st->old[h];
        memmove(st->old + 1, st->old, (size_t)h * sizeof(co_str_t));
        st->old[0] = keep;
        cs_set(&st->old[0], st->prev.s, st->prev.n);
    }
    cs_set(&st->prev, rest + k, strlen(rest + k));
    size_t cend = r0 + k;
    int ci = tm ? CP_AT(cend) : 0;
    /* Text committed by agreement was in the previous step's hypothesis too, so it
     * ends before that step's window did: cap the aligned time there (forced
     * alignment can pull the last characters onto later, untranscribed speech). */
    double cap_t = nsec - (final ? 0.0 : ctx->stream_chunk_sec);
    if (tm) for (int i = 0; i < ci && i < ncp; i++) if (tm[i] > cap_t) tm[i] = (float)cap_t;
    if (k > 0 && tm && ci > 0 && ci <= ncp && tm[ci - 1] >= 0) st->last_t = b_sec + tm[ci - 1];
    if (qwen_verbose >= 2)
        qa_log("[cohere stream] b=%.1fs n=%.1fs forced=%d/%d hyp=\"%s\" commit=%zu last_t=%.2f\n", b_sec, nsec,
               st->nf, st->n_hyp, hyp, k, st->last_t);
    int cut = 0;
    if (!final && tm && nsec > CO_TRIM_SEC && st->nf > 0) {
        int cf = CP_AT(off[st->nf]);
        double e = cf > 0 && cf <= ncp ? tm[cf - 1] : -1.0;
        if (st->last_t >= 0 && st->last_t - b_sec < e) e = st->last_t - b_sec;
        double nb = e - CO_OVERLAP_SEC;
        if (nb >= 1.0 && e <= nsec - 0.3) {
            /* the last committed token that ends by nb: the window starts after it */
            int j = st->nf;
            double te = 0;
            for (; j > 0; j--) {
                if (off[j] < 0) continue;
                int c = CP_AT(off[j]);
                if (c > 0 && c <= ncp && tm[c - 1] >= 0 && tm[c - 1] <= nb) { te = tm[c - 1]; break; }
            }
            if (j > 0 && te >= 1.0) {
                cut = (int)(te * QWEN_SAMPLE_RATE);
                st_shift(st, j);
            }
        }
        if (qwen_verbose >= 2)
            qa_log("[cohere stream] trim: committed ends %.2fs -> cut %.2fs, %d tokens kept forced\n", e,
                   cut / 16000.0, cut ? st->nf : 0);
    }
    #undef CP_AT
    if (co_prof_on > 0) co_prof[P_NORM] += now_ms() - t0;
    free(off);
    free(tm);
    free(hid);
    free(hyp);
    return cut;
}

/* 1 if a and b[0..bn) hold the same content characters. */
static int content_same(const char *a, const char *b, size_t bn) {
    const char *pa = a, *pb = b, *be = b + bn;
    for (;;) {
        unsigned ca = 0, cb = 0;
        while (*pa && !(ca = norm_cp(utf8_next(&pa)))) {}
        while (pb < be && *pb && !(cb = norm_cp(utf8_next(&pb)))) {}
        if (pb > be) cb = 0;
        if (!ca || !cb) return !ca && !cb;
        if (ca != cb) return 0;
    }
}

/* st_step_guarded with the decoder stopping loops as they start. */
static int st_step(co_stream_t *st, const float *x, int n, double b_sec, int final) {
    st->m->loop_guard = 1;
    int r = st_step_guarded(st, x, n, b_sec, final);
    st->m->loop_guard = 0;
    return r;
}

/* Without a CTC head: try to move the window start to a quiet point. The head up to
 * it is decoded on its own, and the cut is taken when its text (punctuation aside)
 * is that of the window's first committed tokens, which then leave the forced prefix.
 * x is the window [b, t]; returns the new start offset within it (0: no trim). */
static int st_trim(co_stream_t *st, const float *x, int n) {
    int lo = (int)(2.0 * QWEN_SAMPLE_RATE), hi = n - (int)(CO_KEEP_SEC * QWEN_SAMPLE_RATE);
    if (hi - lo < QWEN_SAMPLE_RATE || st->nf == 0) return 0;
    int c = quiet_point(x, lo, hi);
    if (c <= 0) return 0;
    qwen_ctx_t *ctx = st->ctx;
    char *head = co_clip(st->m, x, c, NULL, st->hyp, st->n_hyp, 0, NULL, NULL, NULL, NULL,
                         &ctx->perf_encode_ms, &ctx->perf_decode_ms, &ctx->perf_text_tokens);
    char *text = co_text(st->m, st->hyp, st->nf);
    long *off = tok_offsets(st->m, st->hyp, st->nf, text);
    int j = 0;
    if (content_count(head, strlen(head)) > 0)
        for (j = st->nf; j > 0; j--)
            if (off[j] >= 0 && content_same(head, text, (size_t)off[j])) break;
    if (qwen_verbose >= 2)
        qa_log("[cohere stream] trim at %.1fs head=\"%s\" -> %s\n", c / 16000.0, head, j > 0 ? "cut" : "keep");
    free(off);
    free(text);
    free(head);
    if (j <= 0) return 0;
    st_shift(st, j);
    return c;
}

char *cohere_transcribe_stream(qwen_ctx_t *ctx, const float *samples, int n_samples,
                               qwen_live_audio_t *live) {
    co_model_t *m = (co_model_t *)ctx->cohere;
    m->call = ctx;
    const char *ev;
    if ((ev = getenv("QUICKASR_COHERE_TRIM")) && *ev) CO_TRIM_SEC = atof(ev);
    if ((ev = getenv("QUICKASR_COHERE_OVERLAP")) && *ev) CO_OVERLAP_SEC = atof(ev);
    co_stream_t st;
    memset(&st, 0, sizeof(st));
    st.ctx = ctx; st.m = m; st.spaced = -1; st.last_t = -1;
    cs_set(&st.total, "", 0); st_forget(&st);
    double t_start = now_ms(), busy_ms = 0;
    ctx->perf_encode_ms = ctx->perf_decode_ms = 0;
    ctx->perf_text_tokens = 0;
    int chunk = (int)(ctx->stream_chunk_sec * QWEN_SAMPLE_RATE);
    if (chunk < QWEN_SAMPLE_RATE / 4) chunk = QWEN_SAMPLE_RATE / 4;

    /* audio[0..have) holds samples [base, base + have) of the stream */
    float *buf = NULL;
    int64_t base = 0, have = 0, cap = 0;
    if (!live) { buf = (float *)samples; have = n_samples; }
    int64_t b = 0, t = 0;          /* window start, decoded end (stream samples) */
    int eof = live ? 0 : 1, flushed = 0, paused = 0;
    double idle_since = now_ms();
    int64_t idle_seen = -1;
    int guess = live ? qa_first_guess_samples(ctx) : 0;   /* 0 once it is done */

    for (;;) {
        if (qa_should_stop(ctx)) break;
        int flush = 0;
        if (live) {
            pthread_mutex_lock(&live->mutex);
            for (;;) {
                int64_t avail = live->sample_offset + live->n_samples;
                if (avail >= t + (guess > 0 ? guess : chunk) || live->eof) break;
                double now = now_ms();
                if (avail != idle_seen) {
                    idle_seen = avail; idle_since = now;
                    if (avail > t) flushed = 0;   /* new audio since the flush: flush again when it stops */
                }
                int pending = avail > t || st.prev.n > 0;
                double deadline = -1;
                if (ctx->stream_idle_flush_ms > 0 && pending && !flushed) deadline = idle_since + ctx->stream_idle_flush_ms;
                else if (ctx->stream_pause_reset_ms > 0 && !paused && b < avail)
                    deadline = idle_since + ctx->stream_pause_reset_ms;
                if (deadline < 0) { pthread_cond_wait(&live->cond, &live->mutex); continue; }
                if (deadline <= now) {
                    if (ctx->stream_idle_flush_ms > 0 && pending && !flushed) flush = 1;
                    else { paused = 1; flush = 2; }
                    break;
                }
                struct timeval tv;
                gettimeofday(&tv, NULL);
                int64_t us = (int64_t)tv.tv_sec * 1000000 + tv.tv_usec + (int64_t)((deadline - now) * 1000.0) + 1000;
                struct timespec ts = {(time_t)(us / 1000000), (long)(us % 1000000) * 1000};
                pthread_cond_timedwait(&live->cond, &live->mutex, &ts);
            }
            if (live->abort) { pthread_mutex_unlock(&live->mutex); break; }
            /* mirror new samples */
            int64_t ls = live->sample_offset, ln = live->n_samples;
            if (ls + ln > base + have) {
                int64_t from = base + have > ls ? base + have : ls;
                int64_t add = ls + ln - from;
                if (have + add > cap) {
                    cap = (have + add) * 2 + QWEN_SAMPLE_RATE;
                    buf = (float *)realloc(buf, (size_t)cap * sizeof(float));
                }
                memcpy(buf + have, live->samples + (from - ls), (size_t)add * sizeof(float));
                have += add;
            }
            live->sample_offset = ls + ln;
            live->n_samples = 0;
            eof = live->eof;
            pthread_mutex_unlock(&live->mutex);
            if (base + have > t + chunk - 1 || eof) { flushed = 0; paused = 0; }
            ctx->perf_audio_ms = 1000.0 * (double)(base + have) / QWEN_SAMPLE_RATE;
        }
        int64_t end = base + have;
        if (guess > 0) {
            /* First guess: the start of the stream decoded once before the first chunk is
             * full, for its tail only. The first chunk then starts as if it had not been. */
            int early = !flush && !eof && end < chunk;
            guess = 0;
            if (early) {
                if (qa_first_guess_audible(buf, (int)end, chunk)) {
                    double g0 = now_ms();
                    st_step(&st, buf, (int)end, 0, 0);
                    st_forget(&st);
                    st.n_hyp = 0;
                    busy_ms += now_ms() - g0;
                }
                continue;
            }
        }
        if (flush == 1 && end <= t) {
            /* idle flush with nothing new to decode: the tail is final */
            st_commit_tail(&st);
            st.last_t = (double)t / QWEN_SAMPLE_RATE;
            flushed = 1;
            continue;
        }
        if (flush == 2 && end > t) {
            /* pause reset with audio no step has decoded yet: decode it first */
            st_step(&st, buf + (b - base), (int)(end - b), (double)b / QWEN_SAMPLE_RATE, 1);
            st_forget(&st);
            t = end;
        }
        if (flush == 2) {
            /* pause reset: the next speech starts a fresh window */
            if (st.prev.n > 0) st_emit(&st, st.prev.s, st.prev.n, "");
            st_forget(&st);
            b = t = end;
            st.n_hyp = st.nf = st.open_punct = 0;
            continue;
        }
        int final = eof && end <= t + chunk;
        int64_t nt = flush || final ? end : t + chunk;
        if (nt > end) nt = end;
        if (nt <= t && !final) { if (eof) break; continue; }
        t = nt;
        double step_t0 = now_ms();
        int ccut = st_step(&st, buf + (b - base), (int)(t - b), (double)b / QWEN_SAMPLE_RATE, final || flush);
        if (flush) { flushed = 1; st_forget(&st); }
        if (final) break;
        double win = (double)(t - b) / QWEN_SAMPLE_RATE;
        if (ccut > 0) {
            b += ccut;
        } else if (win > CO_TRIM_SEC) {
            int cut = m->has_ctc ? 0 : st_trim(&st, buf + (b - base), (int)(t - b));
            if (cut > 0) {
                b += cut;
            } else if (win > CO_FORCE_SEC) {
                if (st.prev.n > 0) st_emit(&st, st.prev.s, st.prev.n, "");
                st_forget(&st);
                b = t;
                st.n_hyp = st.nf = st.open_punct = 0;
            }
        }
        busy_ms += now_ms() - step_t0;
        /* live: drop audio before the window */
        if (live && b - base > 60 * QWEN_SAMPLE_RATE) {
            int64_t drop = b - base;
            memmove(buf, buf + drop, (size_t)(have - drop) * sizeof(float));
            have -= drop;
            base = b;
        }
    }
    if (live) free(buf);
    if (ctx->stream_update_cb) ctx->stream_update_cb("", "", ctx->stream_update_cb_userdata);
    /* compute time only (live, the rest is waiting for audio) */
    ctx->perf_total_ms = live ? busy_ms : now_ms() - t_start;
    if (!live) ctx->perf_audio_ms = 1000.0 * n_samples / QWEN_SAMPLE_RATE;
    free(st.prev.s);
    for (int i = 0; i < CO_HIST - 1; i++) free(st.old[i].s);
    return st.total.s;
}
