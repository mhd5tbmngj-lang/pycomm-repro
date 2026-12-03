#include "pycomm.h"

#include <math.h>

#define PC_PI 3.14159265358979323846
#define PC_TWO_PI 6.283185307179586476925286766559

void pc_costas(pcx *sym, size_t n, int order, double loop_bw, double damping) {
    double theta = loop_bw / (damping + 0.25 / damping);
    double denom = 1.0 + 2.0 * damping * theta + theta * theta;
    double alpha = 4.0 * damping * theta / denom;
    double beta = 4.0 * theta * theta / denom;

    double phase = 0.0;
    double freq = 0.0;

    for (size_t i = 0; i < n; i++) {
        double c = cos(phase);
        double s = sin(phase);

        /* y * exp(-j phase) */
        double yr = (double)sym[i].re * c + (double)sym[i].im * s;
        double yi = (double)sym[i].im * c - (double)sym[i].re * s;

        double dr = (yr >= 0.0) ? 1.0 : -1.0;
        double di = 0.0;
        if (order == 2) di = (yi >= 0.0) ? 1.0 : -1.0;

        /* Im{ y * conj(d) } */
        double err = yi * dr - yr * di;

        freq += beta * err;
        phase += freq + alpha * err;
        while (phase > PC_PI) phase -= PC_TWO_PI;
        while (phase < -PC_PI) phase += PC_TWO_PI;

        sym[i].re = (float)yr;
        sym[i].im = (float)yi;
    }
}
