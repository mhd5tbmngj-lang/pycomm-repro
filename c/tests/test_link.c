#include <math.h>
#include <stdio.h>

#include "pycomm.h"

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                     \
        }                                                                 \
    } while (0)

/* 200k bits keeps the Monte Carlo error around 15% at BER = 1e-2 */
enum { N_BITS = 200000 };

static double measure(const pc_modulation *m, double ebn0_db, uint64_t seed) {
    static uint8_t bits[N_BITS];
    static uint8_t back[N_BITS];
    static pcx sym[N_BITS + 8]; /* one symbol per bit at worst (BPSK) */

    pc_rng rng;
    pc_rng_seed(&rng, seed);
    for (size_t i = 0; i < N_BITS; i++) bits[i] = (uint8_t)(pc_rng_u64(&rng) & 1u);

    size_t nbits = (N_BITS / (size_t)m->k) * (size_t)m->k;
    size_t nsym = nbits / (size_t)m->k;

    pc_modulate(m, bits, nbits, sym);
    /* N0 = 1 / (k * Eb/N0): k information bits ride on each unit-energy symbol */
    pc_awgn(sym, nsym, pc_n0_from_ebn0(ebn0_db, (double)m->k), &rng);
    pc_demodulate(m, sym, nsym, back);

    return pc_ber(bits, back, nbits);
}

static double theory(double ebn0_db) {
    double ebn0 = pow(10.0, ebn0_db / 10.0);
    return 0.5 * erfc(sqrt(ebn0));
}

int main(void) {
    const double ebn0 = 4.0;

    double bpsk = measure(&PC_BPSK, ebn0, 11u);
    double qpsk = measure(&PC_QPSK, ebn0, 12u);
    double expected = theory(ebn0);

    printf("  theory@%.0f dB: %.3e\n", ebn0, expected);
    printf("  BPSK measured : %.3e\n", bpsk);
    printf("  QPSK measured : %.3e\n", qpsk);

    CHECK(bpsk < 1.6 * expected && bpsk > 0.6 * expected);
    CHECK(qpsk < 1.6 * expected && qpsk > 0.6 * expected);

    printf("test_link: ok\n");
    return 0;
}
