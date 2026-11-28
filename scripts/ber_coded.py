"""Coded links: LDPC over BPSK, and convolutional-coded 16-QAM (BICM)."""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pycomm import awgn, ber
from pycomm.fec import ConvolutionalCode, LDPC
from pycomm.modulation import BPSK, QAM16

OUT = pathlib.Path(__file__).resolve().parents[1] / "figures"


def ldpc_curve(code, ebn0_values, rng, blocks=60):
    soft, hard = [], []
    for ebn0_db in ebn0_values:
        n0 = 1.0 / (code.rate * 10 ** (ebn0_db / 10))
        soft_errors = hard_errors = total = 0
        for _ in range(blocks):
            message = rng.integers(0, 2, code.k, dtype=np.uint8)
            codeword = code.encode(message)
            received = awgn(BPSK.modulate(codeword), ebn0_db=ebn0_db, k=code.rate, rng=rng)

            llr = 4.0 * received.real / n0
            decoded = code.decode(llr)
            soft_errors += int(np.sum(code.extract_message(decoded) != message))

            decided = (received.real > 0).astype(np.uint8)
            decoded_hard = code.decode_hard(decided)
            hard_errors += int(np.sum(code.extract_message(decoded_hard) != message))
            total += message.size

        soft.append(max(soft_errors / total, 1e-7))
        hard.append(max(hard_errors / total, 1e-7))
    return np.array(soft), np.array(hard)


def bicm_curve(ebn0_values, rng, bits=12_000, repeats=3):
    code = ConvolutionalCode()
    coded, uncoded = [], []
    for ebn0_db in ebn0_values:
        n0 = 1.0 / (QAM16.k * 0.5 * 10 ** (ebn0_db / 10))
        coded_errors = uncoded_errors = total = 0
        for _ in range(repeats):
            message = rng.integers(0, 2, bits, dtype=np.uint8)

            encoded = code.encode(message)
            pad = (-encoded.size) % QAM16.k
            padded = np.concatenate([encoded, np.zeros(pad, dtype=np.uint8)])
            received = awgn(QAM16.modulate(padded), ebn0_db=ebn0_db,
                            k=QAM16.k * 0.5, rng=rng)
            llr = QAM16.soft_demodulate(received, n0=n0)[: encoded.size]
            decoded = code.decode(llr, mode="llr")
            coded_errors += int(np.sum(decoded != message))

            received_plain = awgn(QAM16.modulate(message), ebn0_db=ebn0_db,
                                  k=QAM16.k, rng=rng)
            uncoded_errors += int(np.sum(QAM16.demodulate(received_plain) != message))
            total += message.size

        coded.append(max(coded_errors / total, 1e-7))
        uncoded.append(max(uncoded_errors / total, 1e-7))
    return np.array(coded), np.array(uncoded)


def crossing(x, y, target):
    for i in range(1, len(y)):
        if y[i] <= target <= y[i - 1]:
            return x[i - 1] + (x[i] - x[i - 1]) * (
                math.log10(target) - math.log10(y[i - 1])
            ) / (math.log10(y[i]) - math.log10(y[i - 1]))
    return None


def main() -> None:
    rng = np.random.default_rng(2026)
    OUT.mkdir(exist_ok=True)

    ldpc_ebn0 = np.arange(1, 7, 1)
    code = LDPC.regular(204, dv=3, dc=6, rng=1)
    soft, hard = ldpc_curve(code, ldpc_ebn0, rng)
    uncoded_ldpc = np.array(
        [0.5 * math.erfc(math.sqrt(10 ** (db / 10))) for db in ldpc_ebn0]
    )

    bicm_ebn0 = np.arange(2, 11, 1)
    coded, uncoded = bicm_curve(bicm_ebn0, rng)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.semilogy(ldpc_ebn0, uncoded_ldpc, "k--", label="uncoded BPSK (theory)")
    ax.semilogy(ldpc_ebn0, hard, "s-", label="LDPC(204,102) bit-flipping")
    ax.semilogy(ldpc_ebn0, soft, "o-", label="LDPC(204,102) min-sum")
    ax.set_xlabel("Eb/N0 [dB]")
    ax.set_ylabel("BER")
    ax.set_title("LDPC, rate 1/2, BPSK")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.semilogy(bicm_ebn0, uncoded, "k--", label="uncoded 16-QAM")
    ax.semilogy(bicm_ebn0, coded, "o-", label="conv-coded 16-QAM (BICM)")
    ax.set_xlabel("Eb/N0 [dB]")
    ax.set_ylabel("BER")
    ax.set_title("BICM: rate 1/2 conv. code + 16-QAM")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "ber_coded.png", dpi=160)

    print("LDPC at Eb/N0 = 3 dB:")
    print(f"  soft min-sum : {soft[2]:.2e}")
    print(f"  bit-flipping : {hard[2]:.2e}")
    print(f"  uncoded      : {uncoded_ldpc[2]:.2e}")

    for target in (1e-2, 1e-3):
        reference = crossing(ldpc_ebn0, uncoded_ldpc, target)
        coded_point = crossing(ldpc_ebn0, soft, target)
        if reference is not None and coded_point is not None:
            print(f"  LDPC gain at BER={target:.0e}: {reference - coded_point:.2f} dB")

    print("BICM at Eb/N0 = 6 dB:")
    print(f"  coded   : {coded[4]:.2e}")
    print(f"  uncoded : {uncoded[4]:.2e}")
    point_c = crossing(bicm_ebn0, coded, 1e-2)
    point_u = crossing(bicm_ebn0, uncoded, 1e-2)
    if point_c is not None and point_u is not None:
        print(f"  BICM gain at BER=1e-2: {point_u - point_c:.2f} dB")
    print(f"figure: {OUT / 'ber_coded.png'}")


if __name__ == "__main__":
    main()
