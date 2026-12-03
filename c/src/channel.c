#include "pycomm.h"

#include <math.h>

double pc_n0_from_ebn0(double ebn0_db, double rate) {
    double ebn0 = pow(10.0, ebn0_db / 10.0);
    return 1.0 / (rate * ebn0);
}

void pc_awgn(pcx *x, size_t n, double n0, pc_rng *rng) {
    /* Complex noise: n0 is the total power, so each dimension carries n0/2 */
    float sigma = (float)sqrt(n0 / 2.0);
    for (size_t i = 0; i < n; i++) {
        x[i].re += sigma * (float)pc_rng_normal(rng);
        x[i].im += sigma * (float)pc_rng_normal(rng);
    }
}

double pc_ber(const uint8_t *a, const uint8_t *b, size_t n) {
    size_t errors = 0;
    for (size_t i = 0; i < n; i++) {
        errors += (a[i] != b[i]);
    }
    return n ? (double)errors / (double)n : 0.0;
}

double pc_evm(const pcx *rx, const pcx *ref, size_t n) {
    double err = 0.0;
    double sig = 0.0;
    for (size_t i = 0; i < n; i++) {
        double dr = (double)rx[i].re - (double)ref[i].re;
        double di = (double)rx[i].im - (double)ref[i].im;
        err += dr * dr + di * di;
        sig += (double)ref[i].re * (double)ref[i].re +
               (double)ref[i].im * (double)ref[i].im;
    }
    if (sig <= 0.0) return 0.0;
    return sqrt(err / sig);
}
