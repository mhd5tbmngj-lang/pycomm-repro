#ifndef PYCOMM_H
#define PYCOMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Complex sample: the whole library is single precision, which is what a
 * fixed-point or DSP port would use anyway. */
typedef struct {
    float re;
    float im;
} pcx;

/* ------------------------------------------------------------------ modulation */

typedef struct {
    const char *name;
    int k;              /* bits per symbol */
    int order;          /* 2^k constellation points */
    const pcx *points;  /* order entries, unit average energy */
} pc_modulation;

extern const pc_modulation PC_BPSK;
extern const pc_modulation PC_QPSK;
extern const pc_modulation PC_QAM16;

/* Case-insensitive lookup: "BPSK", "QPSK", "16-QAM". NULL if unknown. */
const pc_modulation *pc_get_modulation(const char *name);

/* One uint8 per bit (0 or 1), mirroring the Python API. */
void pc_modulate(const pc_modulation *m, const uint8_t *bits, size_t nbits, pcx *out);
void pc_demodulate(const pc_modulation *m, const pcx *sym, size_t nsym, uint8_t *bits);

/* ------------------------------------------------------------------- channel */

/* xorshift64* plus Box-Muller: small, fast and deterministic per seed. */
typedef struct {
    uint64_t state;
    int have_spare;
    double spare;
} pc_rng;

void pc_rng_seed(pc_rng *r, uint64_t seed);
/* Advance the generator and return 64 fresh bits of output. */
uint64_t pc_rng_u64(pc_rng *r);
double pc_rng_normal(pc_rng *r);
pcx pc_rng_cnormal(pc_rng *r);

/* Noise power N0 for unit-energy symbols carrying `rate` information bits. */
double pc_n0_from_ebn0(double ebn0_db, double rate);

/* Add complex Gaussian noise of power `n0` in place. */
void pc_awgn(pcx *x, size_t n, double n0, pc_rng *rng);

/* --------------------------------------------------------------------- Viterbi */

#define PC_VITERBI_STATES 4
#define PC_VITERBI_MEM 2
#define PC_VITERBI_N_OUT 2

typedef struct {
    int next[PC_VITERBI_STATES][2];
    uint8_t out[PC_VITERBI_STATES][2][PC_VITERBI_N_OUT];
} pc_viterbi;

/* Rate 1/2, K = 3, generators octal 7 and 5. */
void pc_viterbi_init(pc_viterbi *v);

/* Appends PC_VITERBI_MEM zero tail bits; returns the coded length. */
size_t pc_conv_encode(const pc_viterbi *v, const uint8_t *bits, size_t nbits,
                      uint8_t *coded);

/* Decode and strip the tail. Returns the number of information bits.
 * `soft` expects one LLR per coded bit, positive meaning bit 1. */
size_t pc_viterbi_decode_hard(const pc_viterbi *v, const uint8_t *coded,
                              size_t ncoded, uint8_t *bits);
size_t pc_viterbi_decode_soft(const pc_viterbi *v, const float *llr,
                              size_t nllr, uint8_t *bits);

/* ---------------------------------------------------------------------- sync */

/* Decision-directed Costas loop, in place.
 * order: 1 for BPSK, 2 for QPSK. loop_bw in cycles/symbol. */
void pc_costas(pcx *sym, size_t n, int order, double loop_bw, double damping);

/* -------------------------------------------------------------------- misc */

double pc_ber(const uint8_t *a, const uint8_t *b, size_t n);
double pc_evm(const pcx *rx, const pcx *ref, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* PYCOMM_H */
