/*
 * quickasr_lang.h - the languages of the supported models
 *
 * One table for every model: a `language` option takes a code ("zh") or the
 * English name ("Chinese"), and each model family says which of them it has.
 */
#ifndef QUICKASR_LANG_H
#define QUICKASR_LANG_H

typedef struct {
    const char *code;   /* ISO 639: "zh", "yue" */
    const char *name;   /* English name: "Chinese" (what Qwen's prompt takes) */
} qa_lang_t;

#define QA_N_LANGS 30
extern const qa_lang_t QA_LANGS[QA_N_LANGS];

/* The language of a code, a locale that starts with one ("zh-CN", "en_US") or an
 * English name, in any case and with spaces around it ignored; NULL if it is
 * none of them. */
const qa_lang_t *qa_lang_find(const char *s);

/* A `language` option that asks for detection: NULL, "" or "auto" (any case). */
int qa_lang_is_auto(const char *s);

#endif
