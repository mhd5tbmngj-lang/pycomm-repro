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

#define PC_TWO_PI 6.283185307179586476925286766559
#define PC_PI 3.14159265358979323846

enum { N_SYM = 4000 };

static double run_case(int order, double cfo, double phase0, double noise) {
    static uint8_t bits[N_SYM];
    static uint8_t back[N_SYM];
    static pcx sym[N_SYM];

    const pc_modulation *m = (order == 1) ? &PC_BPSK : &PC_QPSK;
    pc_rng rng;
    pc_rng_seed(&rng, 99u);
    for (size_t i = 0; i < N_SYM; i++) bits[i] = (uint8_t)(pc_rng_u64(&rng) & 1u);

    pc_modulate(m, bits, N_SYM * (size_t)m->k, sym);

    /* rotate: constant phase plus a carrier frequency offset */
    for (size_t i = 0; i < N_SYM; i++) {
        double a = PC_TWO_PI * cfo * (double)i + phase0;
        double c = cos(a), s = sin(a);
        double re = (double)sym[i].re * c - (double)sym[i].im * s;
        double im = (double)sym[i].re * s + (double)sym[i].im * c;
        sym[i].re = (float)re;
        sym[i].im = (float)im;
    }

    if (noise > 0.0) {
        pc_rng r2;
        pc_rng_seed(&r2, 1234u);
        pc_awgn(sym, N_SYM, noise, &r2);
    }

    pc_costas(sym, N_SYM, order, 0.02, 0.707);

    size_t skip = N_SYM / 2; /* acquisition transient */
    pc_demodulate(m, sym + skip, N_SYM - skip, back);
    return pc_ber(bits + skip * (size_t)m->k, back, (N_SYM - skip) * (size_t)m->k);
}

int main(void) {
    double ber_bpsk = run_case(1, 0.006, 2.1, 0.002);
    double ber_qpsk = run_case(2, 0.004, 1.0, 0.002);

    /* A decision-directed BPSK loop locks with a 180 degree ambiguity, so the
     * output is either exactly right or exactly inverted.  Real receivers
     * resolve it with differential or pilot-aided coding (see the Python
     * package); here we only assert that the loop locked at all. */
    double bpsk_amb = ber_bpsk < 0.5 ? ber_bpsk : 1.0 - ber_bpsk;

    printf("  BPSK after Costas: %.2e (ambiguity-corrected %.2e)\n", ber_bpsk, bpsk_amb);
    printf("  QPSK after Costas: %.2e\n", ber_qpsk);

    CHECK(bpsk_amb < 0.02);
    CHECK(ber_qpsk < 0.05);

    printf("test_costas: ok\n");
    return 0;
}
