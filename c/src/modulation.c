#include "pycomm.h"

#include <math.h>
#include <string.h>

/* Constellation point order follows the Python package: the index is the bit
 * label read as a big-endian integer, and each axis carries a Gray code. */
static const pcx bpsk_points[2] = {
    {-1.0f, 0.0f},
    {1.0f, 0.0f},
};

#define R1 0.7071067811865476f

static const pcx qpsk_points[4] = {
    {-R1, -R1},
    {-R1, R1},
    {R1, -R1},
    {R1, R1},
};

#define A3 (-0.9486832980505138f) /* -3/sqrt(10) */
#define A1 (-0.31622776601683794f) /* -1/sqrt(10) */
#define B1 (0.31622776601683794f)
#define B3 (0.9486832980505138f)

/* Gray label g maps to level 2*inv_gray(g) - 3, so the axis order is
 * 0 -> -3, 1 -> -1, 2 -> +3, 3 -> +1. */
static const pcx qam16_points[16] = {
    {A3, A3}, {A3, A1}, {A3, B3}, {A3, B1},
    {A1, A3}, {A1, A1}, {A1, B3}, {A1, B1},
    {B3, A3}, {B3, A1}, {B3, B3}, {B3, B1},
    {B1, A3}, {B1, A1}, {B1, B3}, {B1, B1},
};

const pc_modulation PC_BPSK = {"BPSK", 1, 2, bpsk_points};
const pc_modulation PC_QPSK = {"QPSK", 2, 4, qpsk_points};
const pc_modulation PC_QAM16 = {"16-QAM", 4, 16, qam16_points};

static int ieq(const char *a, const char *b) {
    while (*a && *b) {
        char ca = *a, cb = *b;
        if (ca >= 'A' && ca <= 'Z') ca = (char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (char)(cb - 'A' + 'a');
        if (ca != cb) return 0;
        a++;
        b++;
    }
    return *a == 0 && *b == 0;
}

const pc_modulation *pc_get_modulation(const char *name) {
    if (!name) return NULL;
    if (ieq(name, "BPSK")) return &PC_BPSK;
    if (ieq(name, "QPSK") || ieq(name, "4-QAM")) return &PC_QPSK;
    if (ieq(name, "16-QAM") || ieq(name, "16QAM")) return &PC_QAM16;
    return NULL;
}

void pc_modulate(const pc_modulation *m, const uint8_t *bits, size_t nbits, pcx *out) {
    size_t i = 0;
    for (; i * (size_t)m->k < nbits; i++) {
        int label = 0;
        for (int b = 0; b < m->k; b++) {
            label = (label << 1) | (bits[i * (size_t)m->k + (size_t)b] & 1);
        }
        out[i] = m->points[label];
    }
}

void pc_demodulate(const pc_modulation *m, const pcx *sym, size_t nsym, uint8_t *bits) {
    for (size_t i = 0; i < nsym; i++) {
        int best = 0;
        float best_d = 1e30f;
        for (int p = 0; p < m->order; p++) {
            float dr = sym[i].re - m->points[p].re;
            float di = sym[i].im - m->points[p].im;
            float d = dr * dr + di * di;
            if (d < best_d) {
                best_d = d;
                best = p;
            }
        }
        for (int b = 0; b < m->k; b++) {
            bits[i * (size_t)m->k + (size_t)b] =
                (uint8_t)((best >> (m->k - 1 - b)) & 1);
        }
    }
}
