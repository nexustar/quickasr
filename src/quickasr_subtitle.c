//go:build !quickasr_system

/*
 * quickasr_subtitle.c - timed subtitle cues from an offline transcription
 *
 * The model times the end of each character (Cohere Transcribe 2: its CTC head). Here the
 * text is cut into cues at sentence ends, long pauses and by length.
 */

#include "quickasr_subtitle.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FRAME 160            /* samples of a 10 ms frame */
#define FRAME_SEC ((double)FRAME / QWEN_SAMPLE_RATE)

#define CUE_MAX_SEC 7.0
#define CUE_MIN_SEC 1.0      /* shorter ones stay on screen this long, if nothing follows */
#define CUE_LINGER_SEC 0.3   /* and every one this long after its last word */
#define CUE_GAP_SEC 0.7      /* a pause this long at punctuation ends a cue */
#define CUE_WORD_GAP_SEC 1.2 /* and this long between two words */
#define STRAY_SEC 2.0        /* a first word this long before the rest of its sentence is misplaced */
#define CUE_JOIN_SEC 0.5     /* short sentences closer than this share one */
#define ONSET_MAX_SEC 0.5    /* the first character after a pause takes no longer */
#define PAUSE_FRAMES 12      /* shorter dips are part of a word */

typedef struct {
    unsigned cp;
    int off;               /* byte offset in the text */
    int said;              /* not a space or punctuation */
    float start, end;      /* s from the segment's start */
} cue_char_t;

typedef struct { int lo, hi; } cue_range_t;     /* characters [lo, hi) */

/* ---- Characters ---- */

static unsigned next_cp(const char **ps) {
    const unsigned char *p = (const unsigned char *)*ps;
    int n = p[0] < 0x80 ? 1 : (p[0] >> 5) == 6 ? 2 : (p[0] >> 4) == 14 ? 3 : (p[0] >> 3) == 30 ? 4 : 1;
    unsigned c = n == 1 ? p[0] : p[0] & (0xFFu >> (n + 1));
    for (int i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80) { n = i; break; }
        c = (c << 6) | (p[i] & 0x3Fu);
    }
    *ps += n;
    return c;
}

static int in_set(unsigned c, const char *set) {
    while (*set) if (next_cp(&set) == c) return 1;
    return 0;
}

static int is_space(unsigned c) { return c == ' ' || (c >= 9 && c <= 13) || c == 0xA0 || c == 0x3000; }
static int is_digit(unsigned c) { return c >= '0' && c <= '9'; }
static int is_hangul(unsigned c) { return c >= 0xAC00 && c <= 0xD7A3; }
static int is_hiragana(unsigned c) { return c >= 0x3041 && c <= 0x309F; }
static int is_katakana(unsigned c) { return (c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC; }
static int is_ideograph(unsigned c) {
    return c == 0x3005 || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x20000 && c <= 0x3FFFF);
}
/* Written without spaces between words */
static int is_cjk(unsigned c) { return is_ideograph(c) || is_hiragana(c) || is_katakana(c); }

static int is_combining(unsigned c) {
    return (c >= 0x300 && c <= 0x36F) || (c >= 0x64B && c <= 0x65F) || (c >= 0x93A && c <= 0x94F && c != 0x93D) ||
           c == 0xE31 || (c >= 0xE34 && c <= 0xE3A) || (c >= 0xE47 && c <= 0xE4E) || c == 0x200D || c == 0xFE0F;
}

static int is_sentence_end(unsigned c) { return in_set(c, ".!?…。！？．؟।"); }
static int is_clause_end(unsigned c) { return in_set(c, ",;:，、；：،؛—"); }
static int is_opening(unsigned c) { return in_set(c, "([{“‘«¿¡「『（【《〈"); }
/* What may not start a line or cue */
static int is_trailing(unsigned c) {
    return is_sentence_end(c) || is_clause_end(c) || is_combining(c) ||
           in_set(c, ")]}\"'”’»%」』）】》〉・ーぁぃぅぇぉっゃゅょァィゥェォッャュョ々");
}

/* A letter, digit or the like, not a space or punctuation */
static int cp_said(unsigned c) {
    if (c < 0x80) return is_digit(c) || ((c | 32) >= 'a' && (c | 32) <= 'z') || in_set(c, "%$&+=@");
    if (is_space(c) || is_combining(c) || c < 0xAA || in_set(c, "؟।،؛«»¿¡·")) return 0;
    if ((c >= 0x2000 && c <= 0x2BFF) || (c >= 0x3000 && c <= 0x303F && c != 0x3005) || c == 0x30FB) return 0;
    if (c >= 0xFF00 && c <= 0xFF65) return (c >= 0xFF10 && c <= 0xFF19) || (c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A);
    return c < 0x1F000 || c >= 0x20000;
}

/* Columns on screen */
static int cp_width(unsigned c) {
    if (is_combining(c)) return 0;
    return (c >= 0x2E80 && c <= 0xA4CF) || is_hangul(c) || (c >= 0xF900 && c <= 0xFAFF) ||
           (c >= 0xFE30 && c <= 0xFE6F) || (c >= 0xFF00 && c <= 0xFF60) || c >= 0x1F000 ? 2 : 1;
}

/* May a line or cue end after character i? */
static int can_break(const cue_char_t *ch, int n, int i) {
    if (i < 0 || i + 1 >= n) return 0;
    unsigned a = ch[i].cp, b = ch[i + 1].cp;
    if (is_space(b) || is_trailing(b) || is_opening(a)) return 0;
    if (is_space(a)) return 1;
    if (!is_cjk(a) && !is_cjk(b)) return cp_width(a) == 2 && !is_hangul(a) && !ch[i].said;   /* 。 and the like */
    if (is_katakana(a) && is_katakana(b)) return 0;
    return 1;
}

/* Is the punctuation at i (closing quotes included) the end of a sentence? */
static int ends_sentence(const cue_char_t *ch, int n, int i) {
    if (i + 1 < n && !is_space(ch[i + 1].cp) && ch[i].cp < 0x80) return 0;    /* 3.5, a.m. */
    if (i + 1 < n && is_trailing(ch[i + 1].cp)) return 0;
    while (i > 0 && in_set(ch[i].cp, ")\"'”’»」』）")) i--;
    if (!is_sentence_end(ch[i].cp)) return 0;
    if (ch[i].cp != '.') return 1;
    char w[5];                                    /* an initial or a title is no sentence */
    int k = i, len = 0;
    while (k > 0 && !is_space(ch[k - 1].cp)) k--;
    if (i - k > 3) return 1;
    for (; k < i; k++) w[len++] = ch[k].cp < 0x80 ? (char)ch[k].cp : '?';
    w[len] = '\0';
    if (len == 1 && w[0] >= 'A' && w[0] <= 'Z' && w[0] != 'I') return 0;
    static const char *titles[] = {"Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "vs", "No"};
    for (size_t t = 0; t < sizeof(titles) / sizeof(titles[0]); t++)
        if (!strcmp(w, titles[t])) return !strcmp(w, "No") && !(i + 2 < n && is_digit(ch[i + 2].cp));
    return 1;
}

/* ---- Times ---- */

/* 1 for each 10 ms frame with speech in it (or music: anything well above the quiet parts). */
static unsigned char *find_voice(const float *x, int n, int *out_frames) {
    int nf = (n + FRAME - 1) / FRAME;
    unsigned char *voice = (unsigned char *)malloc((size_t)nf + 1);
    float *db = (float *)malloc((size_t)(nf + 1) * sizeof(float));
    if (!voice || !db) { free(voice); free(db); return NULL; }
    int hist[121] = {0};                          /* of -120..0 dB */
    for (int f = 0; f < nf; f++) {                /* 30 ms around the frame */
        int a = (f - 1) * FRAME, b = (f + 2) * FRAME;
        if (a < 0) a = 0;
        if (b > n) b = n;
        double e = 1e-12;
        for (int i = a; i < b; i++) e += (double)x[i] * x[i];
        db[f] = (float)(10.0 * log10(e / (b - a)));
        int h = (int)(db[f] + 120.0f);
        hist[h < 0 ? 0 : h > 120 ? 120 : h]++;
    }
    int lo = 0, hi = 120;
    for (int c = hist[0]; c < nf / 10 && lo < 120; ) c += hist[++lo];
    for (int c = hist[120]; c < nf / 20 && hi > 0; ) c += hist[--hi];
    if (lo < hi - 45) lo = hi - 45;
    float thresh = hi - lo < 10 ? -200.0f : (float)(lo - 120) + 0.35f * (float)(hi - lo);
    for (int f = 0; f < nf; f++) voice[f] = db[f] > thresh;
    free(db);
    for (int pass = 0; pass < 2; pass++) {        /* clicks, then dips inside words */
        for (int f = 0; f < nf; ) {
            int g = f;
            while (g < nf && voice[g] == voice[f]) g++;
            if (pass == 0 && voice[f] && g - f < 5) memset(voice + f, 0, (size_t)(g - f));
            if (pass == 1 && !voice[f] && f > 0 && g < nf && g - f < PAUSE_FRAMES) memset(voice + f, 1, (size_t)(g - f));
            f = g;
        }
    }
    *out_frames = nf;
    return voice;
}

/* A character starts where the one before ended, or with the speech after that. */
static void set_starts(cue_char_t *ch, int n, const unsigned char *voice, int nf) {
    float prev = 0;
    for (int i = 0; i < n; i++) {
        if (ch[i].end < prev) ch[i].end = prev;
        int f = (int)(prev / FRAME_SEC + 0.5), e = (int)(ch[i].end / FRAME_SEC);
        while (f < e && f < nf && !voice[f]) f++;
        float start = (float)(f * FRAME_SEC);
        if (start < ch[i].end - ONSET_MAX_SEC) start = ch[i].end - (float)ONSET_MAX_SEC;
        if (start < prev) start = prev;
        ch[i].start = start < ch[i].end ? start : ch[i].end;
        prev = ch[i].end;
    }
}

/* The alignment can put the first word of a sentence, or a part of it, on a sound long
 * before the rest: it goes to the rest. */
static void move_stray_words(cue_char_t *ch, int n) {
    int first = 1, lo = 0, said = 0;              /* in the first word of a sentence, which starts at lo */
    for (int i = 0; i < n; i++) {
        if (ends_sentence(ch, n, i)) { first = 1; lo = i + 1; said = 0; continue; }
        if (!first || !ch[i].said) { if (said > 0 && !is_space(ch[i].cp)) first = 0; continue; }
        int next = i + 1;
        while (next < n && is_space(ch[next].cp)) next++;
        if (next == n || !ch[next].said) { first = 0; continue; }     /* "Well, ..." is a pause */
        said++;
        if (ch[next].start - ch[i].end >= STRAY_SEC)
            for (int k = lo; k < next; k++) ch[k].start = ch[k].end = ch[next].start;
        if (next > i + 1 || (is_cjk(ch[i].cp) && said == 2)) first = 0;
    }
}

/* ---- Cues ---- */

typedef struct {
    const cue_char_t *ch;
    int n;
    int line;       /* columns of a line */
    int max;        /* columns of a cue */
} cue_text_t;

/* Without spaces and punctuation at the ends */
static int first_said(const cue_text_t *t, cue_range_t r) {
    for (int i = r.lo; i < r.hi; i++) if (t->ch[i].said) return i;
    return -1;
}
static int last_said(const cue_text_t *t, cue_range_t r) {
    for (int i = r.hi - 1; i >= r.lo; i--) if (t->ch[i].said) return i;
    return -1;
}

static int columns(const cue_text_t *t, int lo, int hi) {
    while (lo < hi && is_space(t->ch[lo].cp)) lo++;
    while (hi > lo && is_space(t->ch[hi - 1].cp)) hi--;
    int w = 0;
    for (int i = lo; i < hi; i++) w += cp_width(t->ch[i].cp);
    return w;
}

/* Silence between the last word up to character i and the next one */
static double gap_after(const cue_text_t *t, int i) {
    int a = last_said(t, (cue_range_t){0, i + 1}), b = first_said(t, (cue_range_t){i + 1, t->n});
    return a < 0 || b < 0 ? 0 : t->ch[b].start - t->ch[a].end;
}

/* Where to cut r in two: near the middle, at a pause or punctuation if there is one.
 * Returns the first character of the second part, or -1. */
static int best_cut(const cue_text_t *t, cue_range_t r, int line_break) {
    int total = columns(t, r.lo, r.hi), at = -1;
    double best = 1e30;
    for (int i = r.lo; i + 1 < r.hi; i++) {
        if (!can_break(t->ch, t->n, i)) continue;
        int left = columns(t, r.lo, i + 1), right = columns(t, i + 1, r.hi), k = i;
        if (left == 0 || right == 0) continue;
        while (k > r.lo && is_space(t->ch[k].cp)) k--;
        unsigned a = t->ch[k].cp, b = t->ch[i + 1].cp;
        double cost = 1.5 * fabs((double)left / total - 0.5);
        if (left * 6 < total || right * 6 < total) cost += 0.5;
        if (!t->ch[k].said) cost -= 0.4;
        else if (is_hiragana(a) && !is_hiragana(b)) cost -= 0.2;      /* after a particle or ending */
        if (line_break) cost += 0.1 * ((left > t->line ? left - t->line : 0) + (right > t->line ? right - t->line : 0));
        else {
            double gap = gap_after(t, i);
            cost -= gap < 0.5 ? gap : 0.5;
        }
        if (cost < best) { best = cost; at = i + 1; }
    }
    if (at < 0 && total > 2 * t->line) {          /* Thai, or no language at all */
        for (int i = (r.lo + r.hi) / 2; i < r.hi; i++) {
            unsigned a = t->ch[i - 1].cp;
            if (i > r.lo && !is_trailing(t->ch[i].cp) && !(a >= 0xE40 && a <= 0xE44)) return i;
        }
    }
    return at;
}

static int cut_long(const cue_text_t *t, cue_range_t r, cue_range_t *out, int n_out) {
    int a = first_said(t, r), b = last_said(t, r);
    if (a < 0) {                                  /* only punctuation: to the cue before */
        if (n_out > 0) out[n_out - 1].hi = r.hi;
        return n_out;
    }
    if (columns(t, r.lo, r.hi) > t->max || t->ch[b].end - t->ch[a].start > CUE_MAX_SEC) {
        int at = best_cut(t, r, 0);
        if (at > r.lo && at < r.hi) {
            n_out = cut_long(t, (cue_range_t){r.lo, at}, out, n_out);
            return cut_long(t, (cue_range_t){at, r.hi}, out, n_out);
        }
    }
    out[n_out++] = r;
    return n_out;
}

/* Sentences, cut at long pauses and to length; short ones close together are joined. */
static int make_cues(const cue_text_t *t, cue_range_t *out) {
    int n = 0, lo = 0;
    for (int i = 0; i < t->n; i++) {
        int stop = i + 1 == t->n || ends_sentence(t->ch, t->n, i);
        /* a long pause also ends one inside a run of katakana */
        int run = !stop && is_katakana(t->ch[i].cp) && is_katakana(t->ch[i + 1].cp) && !is_trailing(t->ch[i + 1].cp);
        if (!stop && (run || can_break(t->ch, t->n, i))) {
            int k = i;
            while (k > lo && is_space(t->ch[k].cp)) k--;
            stop = gap_after(t, i) >= (t->ch[k].said ? CUE_WORD_GAP_SEC : CUE_GAP_SEC);
        }
        if (!stop) continue;
        n = cut_long(t, (cue_range_t){lo, i + 1}, out, n);
        lo = i + 1;
    }
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (m > 0) {
            cue_range_t both = {out[m - 1].lo, out[i].hi};
            double sec = t->ch[last_said(t, both)].end - t->ch[first_said(t, both)].start;
            if (columns(t, both.lo, both.hi) <= t->line && sec <= CUE_MAX_SEC &&
                gap_after(t, out[m - 1].hi - 1) < CUE_JOIN_SEC) {
                out[m - 1] = both;
                continue;
            }
        }
        out[m++] = out[i];
    }
    return m;
}

static char *put_text(char *o, const cue_text_t *t, const char *text, int lo, int hi) {
    while (lo < hi && is_space(t->ch[lo].cp)) lo++;
    while (hi > lo && is_space(t->ch[hi - 1].cp)) hi--;
    for (int i = lo; i < hi; i++) {
        int a = t->ch[i].off, b = i + 1 < t->n ? t->ch[i + 1].off : (int)strlen(text);
        if (is_space(t->ch[i].cp)) { *o++ = ' '; continue; }   /* a line break would end the cue */
        memcpy(o, text + a, (size_t)(b - a));
        o += b - a;
    }
    *o = '\0';
    return o;
}

void qa_segment_cues(qwen_ctx_t *ctx, const float *samples, int n_samples, int first,
                     const char *text, const float *ends, int n_ends) {
    if (!ctx->cue_cb || !text || !*text || n_samples <= 0) return;
    size_t len = strlen(text);
    int nf = 0, n = 0, cjk = 0, hangul = 0, said = 0;
    cue_char_t *ch = (cue_char_t *)calloc(len + 1, sizeof(*ch));
    cue_range_t *cues = (cue_range_t *)malloc((len + 1) * sizeof(*cues));
    char *line = (char *)malloc(len + 2);
    unsigned char *voice = find_voice(samples, n_samples, &nf);
    if (!ch || !cues || !line || !voice) goto done;

    for (const char *p = text; *p; n++) {
        ch[n].off = (int)(p - text);
        ch[n].cp = next_cp(&p);
        ch[n].said = cp_said(ch[n].cp);
        said += ch[n].said;
        cjk += is_cjk(ch[n].cp);
        hangul += is_hangul(ch[n].cp);
    }
    if (said == 0) goto done;
    double seg_end = (double)n_samples / QWEN_SAMPLE_RATE, shown = 0;
    int timed = ends && n_ends == n && ends[n - 1] > 0;
    for (int i = 0, k = 0; i < n; i++) {          /* not aligned (a loop, say): spread evenly */
        k += ch[i].said;
        ch[i].end = timed ? ends[i] : (float)(seg_end * k / said);
    }
    set_starts(ch, n, voice, nf);
    move_stray_words(ch, n);

    cue_text_t t = {ch, n, 42, 84};
    if (2 * cjk > said) t.line = t.max = 40;               /* one line of 20 characters */
    else if (2 * hangul > said) { t.line = 32; t.max = 64; }
    int nc = make_cues(&t, cues);
    for (int c = 0; c < nc; c++) {
        double start = ch[first_said(&t, cues[c])].start, end = ch[last_said(&t, cues[c])].end;
        double next = c + 1 < nc ? ch[first_said(&t, cues[c + 1])].start : seg_end;
        if (start < shown) start = shown;         /* more text than fits in the audio */
        end += CUE_LINGER_SEC;
        if (end < start + CUE_MIN_SEC) end = start + CUE_MIN_SEC;
        if (end > next) end = next;
        if (end <= start) end = start + 0.01;
        shown = end;
        int cut = columns(&t, cues[c].lo, cues[c].hi) > t.line ? best_cut(&t, cues[c], 1) : -1;
        char *o = put_text(line, &t, text, cues[c].lo, cut > 0 ? cut : cues[c].hi);
        if (cut > 0) { *o++ = '\n'; put_text(o, &t, text, cut, cues[c].hi); }
        double from = (double)first / QWEN_SAMPLE_RATE;
        ctx->cue_cb(from + start, from + end, line, ctx->cue_cb_userdata);
    }
done:
    free(ch); free(cues); free(line); free(voice);
}

void qa_srt_time(double sec, char *out) {
    long long ms = sec > 0 ? (long long)(sec * 1000.0 + 0.5) : 0;
    snprintf(out, 32, "%02lld:%02lld:%02lld,%03lld", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, ms % 1000);
}
