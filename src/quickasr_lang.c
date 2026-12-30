//go:build !quickasr_system

/*
 * quickasr_lang.c - the languages of the supported models
 */

#include "quickasr_cpu.h"
/* The API calls it without a model, so without a CPU check */
QA_ANY_CPU_BEGIN

#include "quickasr_lang.h"
#include <ctype.h>
#include <string.h>

const qa_lang_t QA_LANGS[QA_N_LANGS] = {
    {"zh", "Chinese"}, {"en", "English"}, {"yue", "Cantonese"}, {"ar", "Arabic"},
    {"de", "German"}, {"fr", "French"}, {"es", "Spanish"}, {"pt", "Portuguese"},
    {"id", "Indonesian"}, {"it", "Italian"}, {"ko", "Korean"}, {"ru", "Russian"},
    {"th", "Thai"}, {"vi", "Vietnamese"}, {"ja", "Japanese"}, {"tr", "Turkish"},
    {"hi", "Hindi"}, {"ms", "Malay"}, {"nl", "Dutch"}, {"sv", "Swedish"},
    {"da", "Danish"}, {"fi", "Finnish"}, {"pl", "Polish"}, {"cs", "Czech"},
    {"fil", "Filipino"}, {"fa", "Persian"}, {"el", "Greek"}, {"ro", "Romanian"},
    {"hu", "Hungarian"}, {"mk", "Macedonian"},
};

/* Other codes in use for one of them */
static const char *const ALIASES[][2] = {
    {"tl", "fil"},
};

static int same(const char *s, size_t len, const char *word) {
    if (strlen(word) != len) return 0;
    for (size_t i = 0; i < len; i++)
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)word[i])) return 0;
    return 1;
}

static const qa_lang_t *by_code(const char *s, size_t len) {
    for (size_t i = 0; i < sizeof(ALIASES) / sizeof(ALIASES[0]); i++)
        if (same(s, len, ALIASES[i][0])) {
            s = ALIASES[i][1];
            len = strlen(s);
            break;
        }
    for (int i = 0; i < QA_N_LANGS; i++)
        if (same(s, len, QA_LANGS[i].code)) return &QA_LANGS[i];
    return NULL;
}

/* s without the spaces around it */
static const char *trim(const char *s, size_t *len) {
    while (*s && isspace((unsigned char)*s)) s++;
    *len = strlen(s);
    while (*len > 0 && isspace((unsigned char)s[*len - 1])) (*len)--;
    return s;
}

int qa_lang_is_auto(const char *s) {
    if (!s) return 1;
    size_t len;
    s = trim(s, &len);
    return len == 0 || same(s, len, "auto");
}

const qa_lang_t *qa_lang_find(const char *s) {
    if (!s) return NULL;
    size_t len;
    s = trim(s, &len);
    if (len == 0) return NULL;

    const qa_lang_t *l = by_code(s, len);
    if (l) return l;
    for (int i = 0; i < QA_N_LANGS; i++)
        if (same(s, len, QA_LANGS[i].name)) return &QA_LANGS[i];

    /* A locale: the language is its first part ("zh-CN", "en_US", "zh-Hant-TW") */
    size_t n = 0;
    while (n < len && isalpha((unsigned char)s[n])) n++;
    if (n == 0 || n == len || (s[n] != '-' && s[n] != '_')) return NULL;
    for (size_t i = n; i < len; i++)
        if (!isalnum((unsigned char)s[i]) && s[i] != '-' && s[i] != '_') return NULL;
    return by_code(s, n);
}

QA_ANY_CPU_END
