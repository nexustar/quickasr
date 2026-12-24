/*
 * quickasr_draft.h - following a draft (tokens expected, e.g. those of the
 * previous stream step) in greedy decoding
 */
#ifndef QUICKASR_DRAFT_H
#define QUICKASR_DRAFT_H

/* Where the draft goes on after `token`: the index of the draft token expected
 * next, or -1 when the draft has nothing for it. dp: the index expected so far;
 * prev: the token before `token`, -1 at the start. When draft[dp] is another
 * token, the nearest match after the same previous token is taken; with loose,
 * else the nearest one up to 16 tokens away (more hits, more wrong guesses). */
static inline int qa_draft_follow(const int *draft, int n_draft, int dp, int prev, int token, int loose) {
    if (dp < n_draft && draft[dp] == token) return dp + 1;
    for (int with_prev = 1; with_prev >= !loose; with_prev--) {
        int found = -1, fd = 1 << 30;
        for (int k = 0; k < n_draft; k++) {
            if (draft[k] != token) continue;
            int d = k > dp ? k - dp : dp - k;
            if (with_prev ? !(prev >= 0 && k > 0 && draft[k - 1] == prev) : d > 16 && prev >= 0) continue;
            if (d < fd) { fd = d; found = k; }
        }
        if (found >= 0) return found + 1;
    }
    return -1;
}

#define QA_DRAFT_BATCH_MIN 4

/* Tokens to run in the next batch, after one of nb tokens whose first `held` were
 * right: a bit more than that, up to max. */
static inline int qa_draft_batch_size(int nb, int held, int max) {
    int n = held == nb ? nb * 2 : 2 * held + 2;
    return n > max ? max : n < QA_DRAFT_BATCH_MIN ? QA_DRAFT_BATCH_MIN : n;
}

#endif
