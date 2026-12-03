/* Bit error rate and throughput for the C link.
 *
 *   ber_sim <scheme> <ebn0_db> <nbits> [plain|conv-soft|conv-hard]
 *
 * Prints one machine-readable line so the Python package can be compared
 * against it from a script.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pycomm.h"

static double now_seconds(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s <scheme> <ebn0_db> <nbits> [plain|conv-soft|conv-hard]\n"
            "  scheme: BPSK, QPSK, 16-QAM\n",
            prog);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        usage(argv[0]);
        return 2;
    }

    const pc_modulation *m = pc_get_modulation(argv[1]);
    if (!m) {
        fprintf(stderr, "unknown scheme: %s\n", argv[1]);
        return 2;
    }

    double ebn0_db = atof(argv[2]);
    size_t nbits = (size_t)strtoul(argv[3], NULL, 10);
    const char *mode = (argc > 4) ? argv[4] : "plain";
    if (nbits == 0) {
        fprintf(stderr, "nbits must be positive\n");
        return 2;
    }

    uint8_t *bits = (uint8_t *)malloc(nbits);
    uint8_t *back = (uint8_t *)malloc(nbits);
    if (!bits || !back) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    pc_rng rng;
    pc_rng_seed(&rng, 0xC0FFEEu);
    for (size_t i = 0; i < nbits; i++) bits[i] = (uint8_t)(pc_rng_u64(&rng) & 1u);

    double ber = 0.0;
    size_t payload = nbits;
    double t0 = now_seconds();

    if (strcmp(mode, "plain") == 0) {
        size_t aligned = (nbits / (size_t)m->k) * (size_t)m->k;
        size_t nsym = aligned / (size_t)m->k;
        pcx *sym = (pcx *)malloc(nsym * sizeof(pcx));
        if (!sym) return 1;

        pc_modulate(m, bits, aligned, sym);
        pc_awgn(sym, nsym, pc_n0_from_ebn0(ebn0_db, (double)m->k), &rng);
        pc_demodulate(m, sym, nsym, back);

        payload = aligned;
        ber = pc_ber(bits, back, payload);
        free(sym);
    } else if (strcmp(mode, "conv-soft") == 0 || strcmp(mode, "conv-hard") == 0) {
        pc_viterbi v;
        pc_viterbi_init(&v);

        size_t ncoded = 2 * (nbits + PC_VITERBI_MEM);
        uint8_t *coded = (uint8_t *)malloc(ncoded);
        float *llr = (float *)malloc(ncoded * sizeof(float));
        pcx *sym = (pcx *)malloc(ncoded * sizeof(pcx));
        if (!coded || !llr || !sym) return 1;

        pc_conv_encode(&v, bits, nbits, coded);
        pc_modulate(&PC_BPSK, coded, ncoded, sym);

        double n0 = pc_n0_from_ebn0(ebn0_db, 0.5);
        pc_awgn(sym, ncoded, n0, &rng);

        if (strcmp(mode, "conv-soft") == 0) {
            for (size_t i = 0; i < ncoded; i++) {
                llr[i] = (float)(4.0 * (double)sym[i].re / n0);
            }
            pc_viterbi_decode_soft(&v, llr, ncoded, back);
        } else {
            for (size_t i = 0; i < ncoded; i++) {
                coded[i] = (sym[i].re > 0.0f) ? 1 : 0;
            }
            pc_viterbi_decode_hard(&v, coded, ncoded, back);
        }

        payload = nbits;
        ber = pc_ber(bits, back, payload);
        free(coded);
        free(llr);
        free(sym);
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        return 2;
    }

    double elapsed = now_seconds() - t0;
    double mbit = (double)payload / 1e6 / (elapsed > 0.0 ? elapsed : 1e-9);

    printf("scheme=%s ebn0=%.1f mode=%s bits=%zu ber=%.6e time=%.3fs throughput=%.1f Mbit/s\n",
           m->name, ebn0_db, mode, payload, ber, elapsed, mbit);

    free(bits);
    free(back);
    return 0;
}
