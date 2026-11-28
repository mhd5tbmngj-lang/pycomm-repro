"""Polar codes: SC, SCL and CRC-aided SCL.

Block counts are chosen so each point accumulates a meaningful number of
errors; with 20 blocks a single lucky run can report zero errors and make
SCL look far better than it is.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pycomm import awgn
from pycomm.fec import CRC, PolarCode
from pycomm.modulation import BPSK

OUT = pathlib.Path(__file__).resolve().parents[1] / "figures"
EBN0_DB = np.arange(0, 4, 1)
# polar errors arrive in whole bad blocks, not bits sprinkled at random: with
# 100 blocks a single lucky draw can report zero errors and overstate SCL by
# orders of magnitude.  300 makes the curves stable.
BLOCKS = 300


def main() -> None:
    rng = np.random.default_rng(2026)
    OUT.mkdir(exist_ok=True)

    code = PolarCode(128, 64)
    crc = CRC.crc6()
    k_data = code.k - crc.degree  # 58

    names = ("SC", "SCL-4", "SCL-8", "CA-SCL-8")
    curves = {name: [] for name in names}
    error_counts = {name: [] for name in names}

    uncoded = []
    for ebn0_db in EBN0_DB:
        n0 = 1.0 / (code.rate * 10 ** (ebn0_db / 10))
        errors = {name: 0 for name in names}
        total = 0

        for _ in range(BLOCKS):
            # plain polar codeword, 64 data bits
            message = rng.integers(0, 2, code.k, dtype=np.uint8)
            received = awgn(
                BPSK.modulate(code.encode(message)),
                ebn0_db=ebn0_db, k=code.rate, rng=rng,
            )
            llr = 4.0 * received.real / n0

            errors["SC"] += int(np.sum(code.decode(llr) != message))
            errors["SCL-4"] += int(np.sum(code.decode_scl(llr, 4) != message))
            errors["SCL-8"] += int(np.sum(code.decode_scl(llr, 8) != message))
            total += code.k

            # CRC-aided codeword, 58 data bits + 6 CRC bits
            data = rng.integers(0, 2, k_data, dtype=np.uint8)
            payload = crc.append(data)
            received = awgn(
                BPSK.modulate(code.encode(payload)),
                ebn0_db=ebn0_db, k=code.rate, rng=rng,
            )
            llr = 4.0 * received.real / n0
            decoded = code.decode_ca_scl(llr, crc, list_size=8)
            errors["CA-SCL-8"] += int(np.sum(decoded[:k_data] != data))

        for name in names:
            bits = BLOCKS * (k_data if name.startswith("CA") else code.k)
            error_counts[name].append(errors[name])
            curves[name].append(max(errors[name] / bits, 1e-7))
        uncoded.append(0.5 * math.erfc(math.sqrt(10 ** (ebn0_db / 10))))

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.semilogy(EBN0_DB, uncoded, "k--", label="uncoded BPSK (theory)")
    styles = {"SC": "o-", "SCL-4": "s-", "SCL-8": "^-", "CA-SCL-8": "D-"}
    for name in names:
        ax.semilogy(EBN0_DB, curves[name], styles[name], ms=5, label=name)
    ax.set_xlabel("Eb/N0 [dB]")
    ax.set_ylabel("BER on information bits")
    ax.set_title(f"Polar(128,64), {BLOCKS} blocks per point")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "ber_polar.png", dpi=160)

    print(f"bit errors per point ({BLOCKS} blocks):")
    for i, ebn0_db in enumerate(EBN0_DB):
        line = f"  {ebn0_db} dB: " + "  ".join(
            f"{name}={error_counts[name][i]}" for name in names
        )
        print(line)
    print("  BER = errors / (blocks * 64) for SC/SCL, / (blocks * 58) for CA-SCL")
    print(f"figure: {OUT / 'ber_polar.png'}")


if __name__ == "__main__":
    main()
