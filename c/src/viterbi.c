#include "pycomm.h"

#include <math.h>
#include <stdlib.h>

static int parity8(int x) {
    int p = 0;
    while (x) {
        p ^= (x & 1);
        x >>= 1;
    }
    return p;
}

void pc_viterbi_init(pc_viterbi *v) {
    static const int gens[PC_VITERBI_N_OUT] = {07, 05};

    for (int s = 0; s < PC_VITERBI_STATES; s++) {
        for (int b = 0; b < 2; b++) {
            int reg = ((s << 1) | b) & 07;
            for (int o = 0; o < PC_VITERBI_N_OUT; o++) {
                v->out[s][b][o] = (uint8_t)parity8(reg & gens[o]);
            }
            v->next[s][b] = reg & (PC_VITERBI_STATES - 1);
        }
    }
}

size_t pc_conv_encode(const pc_viterbi *v, const uint8_t *bits, size_t nbits,
                      uint8_t *coded) {
    int state = 0;
    size_t n = nbits + PC_VITERBI_MEM;

    for (size_t t = 0; t < n; t++) {
        int b = (t < nbits) ? (bits[t] & 1) : 0;
        coded[2 * t] = v->out[state][b][0];
        coded[2 * t + 1] = v->out[state][b][1];
        state = v->next[state][b];
    }
    return n * PC_VITERBI_N_OUT;
}

/* Shared traceback: `prev_state` and `prev_bit` are (n_symbols * states) */
static size_t traceback(const pc_viterbi *v, const uint8_t *prev_state,
                        const uint8_t *prev_bit, size_t n_symbols, uint8_t *bits) {
    (void)v;
    size_t out_len = n_symbols - PC_VITERBI_MEM;
    int state = 0; /* the encoder terminated in the all-zero state */

    for (size_t t = n_symbols; t-- > 0;) {
        int b = prev_bit[t * PC_VITERBI_STATES + (size_t)state];
        if (t < out_len) bits[t] = (uint8_t)b;
        state = prev_state[t * PC_VITERBI_STATES + (size_t)state];
    }
    return out_len;
}

size_t pc_viterbi_decode_hard(const pc_viterbi *v, const uint8_t *coded,
                              size_t ncoded, uint8_t *bits) {
    size_t n = ncoded / PC_VITERBI_N_OUT;
    if (n <= PC_VITERBI_MEM) return 0;

    float metric[PC_VITERBI_STATES];
    uint8_t *prev_state = (uint8_t *)malloc(n * PC_VITERBI_STATES);
    uint8_t *prev_bit = (uint8_t *)malloc(n * PC_VITERBI_STATES);
    if (!prev_state || !prev_bit) {
        free(prev_state);
        free(prev_bit);
        return 0;
    }

    for (int s = 0; s < PC_VITERBI_STATES; s++) metric[s] = INFINITY;
    metric[0] = 0.0f;

    for (size_t t = 0; t < n; t++) {
        float next_metric[PC_VITERBI_STATES];
        for (int s = 0; s < PC_VITERBI_STATES; s++) next_metric[s] = INFINITY;

        for (int s = 0; s < PC_VITERBI_STATES; s++) {
            if (metric[s] == INFINITY) continue;
            for (int b = 0; b < 2; b++) {
                int ns = v->next[s][b];
                float bm = (coded[2 * t] != v->out[s][b][0]) ? 1.0f : 0.0f;
                bm += (coded[2 * t + 1] != v->out[s][b][1]) ? 1.0f : 0.0f;
                float cand = metric[s] + bm;
                if (cand < next_metric[ns]) {
                    next_metric[ns] = cand;
                    prev_state[t * PC_VITERBI_STATES + (size_t)ns] = (uint8_t)s;
                    prev_bit[t * PC_VITERBI_STATES + (size_t)ns] = (uint8_t)b;
                }
            }
        }
        for (int s = 0; s < PC_VITERBI_STATES; s++) metric[s] = next_metric[s];
    }

    size_t len = traceback(v, prev_state, prev_bit, n, bits);
    free(prev_state);
    free(prev_bit);
    return len;
}

size_t pc_viterbi_decode_soft(const pc_viterbi *v, const float *llr,
                              size_t nllr, uint8_t *bits) {
    size_t n = nllr / PC_VITERBI_N_OUT;
    if (n <= PC_VITERBI_MEM) return 0;

    float metric[PC_VITERBI_STATES];
    uint8_t *prev_state = (uint8_t *)malloc(n * PC_VITERBI_STATES);
    uint8_t *prev_bit = (uint8_t *)malloc(n * PC_VITERBI_STATES);
    if (!prev_state || !prev_bit) {
        free(prev_state);
        free(prev_bit);
        return 0;
    }

    for (int s = 0; s < PC_VITERBI_STATES; s++) metric[s] = INFINITY;
    metric[0] = 0.0f;

    for (size_t t = 0; t < n; t++) {
        float next_metric[PC_VITERBI_STATES];
        for (int s = 0; s < PC_VITERBI_STATES; s++) next_metric[s] = INFINITY;

        float l0 = llr[2 * t];
        float l1 = llr[2 * t + 1];

        for (int s = 0; s < PC_VITERBI_STATES; s++) {
            if (metric[s] == INFINITY) continue;
            for (int b = 0; b < 2; b++) {
                int ns = v->next[s][b];
                /* LLR positive means bit 1, so metric(c) = -L/2 * (2c-1) */
                float bm = -0.5f * l0 * (float)(2 * v->out[s][b][0] - 1);
                bm += -0.5f * l1 * (float)(2 * v->out[s][b][1] - 1);
                float cand = metric[s] + bm;
                if (cand < next_metric[ns]) {
                    next_metric[ns] = cand;
                    prev_state[t * PC_VITERBI_STATES + (size_t)ns] = (uint8_t)s;
                    prev_bit[t * PC_VITERBI_STATES + (size_t)ns] = (uint8_t)b;
                }
            }
        }
        for (int s = 0; s < PC_VITERBI_STATES; s++) metric[s] = next_metric[s];
    }

    size_t len = traceback(v, prev_state, prev_bit, n, bits);
    free(prev_state);
    free(prev_bit);
    return len;
}
