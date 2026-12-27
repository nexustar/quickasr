/*
 * quickasr_sha256.h - SHA-256, to check downloaded files
 */
#ifndef QUICKASR_SHA256_H
#define QUICKASR_SHA256_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t h[8];
    uint64_t len;               /* bytes so far */
    unsigned char buf[64];      /* the last len % 64 of them */
} qa_sha256_t;

void qa_sha256_init(qa_sha256_t *s);
void qa_sha256_update(qa_sha256_t *s, const void *data, size_t n);
/* The digest in lowercase hex. */
void qa_sha256_final(qa_sha256_t *s, char hex[65]);

#endif
