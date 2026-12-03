#include "pycomm.h"

#include <math.h>

#define PC_TWO_PI 6.283185307179586476925286766559

void pc_rng_seed(pc_rng *r, uint64_t seed) {
    /* 0 is a fixed point of xorshift, so substitute a constant */
    r->state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    r->have_spare = 0;
    r->spare = 0.0;
}

static uint64_t next_u64(pc_rng *r) {
    uint64_t x = r->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double uniform01(pc_rng *r) {
    return (double)(next_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

uint64_t pc_rng_u64(pc_rng *r) {
    return next_u64(r);
}

double pc_rng_normal(pc_rng *r) {
    if (r->have_spare) {
        r->have_spare = 0;
        return r->spare;
    }

    double u1 = uniform01(r);
    double u2 = uniform01(r);
    if (u1 < 1e-300) u1 = 1e-300; /* log(0) guard */

    double mag = sqrt(-2.0 * log(u1));
    r->spare = mag * sin(PC_TWO_PI * u2);
    r->have_spare = 1;
    return mag * cos(PC_TWO_PI * u2);
}

pcx pc_rng_cnormal(pc_rng *r) {
    pcx c;
    c.re = (float)pc_rng_normal(r);
    c.im = (float)pc_rng_normal(r);
    return c;
}
