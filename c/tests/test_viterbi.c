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

enum { N_BITS = 2000 };

int main(void) {
    pc_viterbi v;
    pc_viterbi_init(&v);

    /* state 0 + bit 1 -> register 001 -> both generators give parity 1 */
    CHECK(v.out[0][0][0] == 0 && v.out[0][0][1] == 0);
    CHECK(v.out[0][1][0] == 1 && v.out[0][1][1] == 1);

    static uint8_t bits[N_BITS];
    static uint8_t coded[2 * (N_BITS + PC_VITERBI_MEM)];
    static uint8_t decoded[N_BITS];
    static float llr[2 * (N_BITS + PC_VITERBI_MEM)];

    pc_rng rng;
    pc_rng_seed(&rng, 7u);
    for (size_t i = 0; i < N_BITS; i++) bits[i] = (uint8_t)(pc_rng_u64(&rng) & 1u);

    size_t ncoded = pc_conv_encode(&v, bits, N_BITS, coded);
    CHECK(ncoded == 2 * (N_BITS + PC_VITERBI_MEM));

    /* noiseless round trip, both decision rules */
    size_t n = pc_viterbi_decode_hard(&v, coded, ncoded, decoded);
    CHECK(n == N_BITS);
    CHECK(memcmp(decoded, bits, N_BITS) == 0);

    for (size_t i = 0; i < ncoded; i++) llr[i] = coded[i] ? 10.0f : -10.0f;
    n = pc_viterbi_decode_soft(&v, llr, ncoded, decoded);
    CHECK(n == N_BITS);
    CHECK(memcmp(decoded, bits, N_BITS) == 0);

    /* a handful of flipped coded bits must still be corrected */
    uint8_t corrupted[2 * (N_BITS + PC_VITERBI_MEM)];
    memcpy(corrupted, coded, ncoded);
    for (size_t i = 0; i < 6; i++) corrupted[97 * i + 3] ^= 1;

    for (size_t i = 0; i < ncoded; i++) llr[i] = corrupted[i] ? 2.0f : -2.0f;
    n = pc_viterbi_decode_soft(&v, llr, ncoded, decoded);
    CHECK(memcmp(decoded, bits, N_BITS) == 0);

    printf("test_viterbi: ok\n");
    return 0;
}
