"""Bit error rate of the uncoded link: simulation vs theory."""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pycomm import awgn, ber, get_modulation

N_BITS = 400_000
EBN0_DB = np.arange(0, 13, 1)
SCHEMES = ["BPSK", "QPSK", "16-QAM", "64-QAM"]


def theory_ber(scheme, ebn0_linear: float) -> float:
    if scheme.name in ("BPSK", "QPSK"):
        return 0.5 * math.erfc(math.sqrt(ebn0_linear))
    m, k = scheme.order, scheme.k
    q = 0.5 * math.erfc(
        math.sqrt(3.0 * k * ebn0_linear / (2.0 * (m - 1)))
    )
    return (4.0 / k) * (1.0 - 1.0 / math.sqrt(m)) * q


def main() -> None:
    rng = np.random.default_rng(2026)
    out_dir = pathlib.Path(__file__).resolve().parents[1] / "figures"
    out_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    worst = {}

    for name in SCHEMES:
        scheme = get_modulation(name)
        simulated, theoretical = [], []

        for ebn0_db in EBN0_DB:
            n_bits = (N_BITS // scheme.k) * scheme.k
            bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
            symbols = scheme.modulate(bits)
            received = awgn(symbols, ebn0_db=ebn0_db, k=scheme.k, rng=rng)
            simulated.append(max(ber(bits, scheme.demodulate(received)), 1e-8))
            theoretical.append(theory_ber(scheme, 10 ** (ebn0_db / 10)))

        simulated = np.array(simulated)
        theoretical = np.array(theoretical)
        ax.semilogy(EBN0_DB, simulated, "o-", ms=4, label=f"{name} (sim)")
        ax.semilogy(EBN0_DB, theoretical, "--", lw=1, label=f"{name} (theory)")

        mask = (theoretical > 1e-4) & (theoretical < 0.2)
        if mask.any():
            worst[name] = float(
                max(abs(np.log10(simulated[mask] / theoretical[mask])))
            )

    ax.set_xlabel("Eb/N0 per information bit [dB]")
    ax.set_ylabel("BER")
    ax.set_title("Uncoded BER over AWGN")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "ber_awgn.png", dpi=160)

    print("max |log10(sim/theory)| for BER in [1e-4, 0.2]:")
    for name, dev in worst.items():
        print(f"  {name:8s}: {dev:.3f} decades (~{100 * (10 ** dev - 1):.1f}%)")
    print(f"figure: {out_dir / 'ber_awgn.png'}")


if __name__ == "__main__":
    main()
