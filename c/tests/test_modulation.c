#include <math.h>
#include <stdio.h>
#include <string.h>

#include "pycomm.h"

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                     \
        }                                                                 \
    } while (0)

static void make_bits(uint8_t *bits, size_t n, uint64_t seed) {
    pc_rng rng;
    pc_rng_seed(&rng, seed);
    for (size_t i = 0; i < n; i++) bits[i] = (uint8_t)(pc_rng_u64(&rng) & 1u);
}

static int roundtrip(const pc_modulation *m) {
    enum { N = 4000 };
    static uint8_t bits[N];
    static uint8_t back[N];
    static pcx sym[N / 8 + 8];

    size_t nbits = (size_t)m->k * 1000;
    make_bits(bits, nbits, 12345u);

    pc_modulate(m, bits, nbits, sym);
    pc_demodulate(m, sym, nbits / (size_t)m->k, back);

    return memcmp(bits, back, nbits) == 0;
}

static int unit_energy(const pc_modulation *m) {
    double sum = 0.0;
    for (int i = 0; i < m->order; i++) {
        sum += (double)m->points[i].re * m->points[i].re +
               (double)m->points[i].im * m->points[i].im;
    }
    double avg = sum / (double)m->order;
    return fabs(avg - 1.0) < 1e-5;
}

int main(void) {
    CHECK(pc_get_modulation("BPSK") == &PC_BPSK);
    CHECK(pc_get_modulation("qpsk") == &PC_QPSK);
    CHECK(pc_get_modulation("16-QAM") == &PC_QAM16);
    CHECK(pc_get_modulation("nope") == NULL);

    const pc_modulation *all[] = {&PC_BPSK, &PC_QPSK, &PC_QAM16};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        CHECK(roundtrip(all[i]));
        CHECK(unit_energy(all[i]));
    }

    /* 16-QAM with unit average energy has d_min = sqrt(2/5) */
    double dmin = 1e9;
    for (int a = 0; a < 16; a++) {
        for (int b = 0; b < 16; b++) {
            if (a == b) continue;
            double dr = (double)PC_QAM16.points[a].re - PC_QAM16.points[b].re;
            double di = (double)PC_QAM16.points[a].im - PC_QAM16.points[b].im;
            double d = sqrt(dr * dr + di * di);
            if (d < dmin) dmin = d;
        }
    }
    CHECK(fabs(dmin - sqrt(2.0 / 5.0)) < 1e-4);

    printf("test_modulation: ok\n");
    return 0;
}
