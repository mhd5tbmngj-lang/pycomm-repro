"""Coded vs uncoded BER: convolutional code (hard/soft) and BCH."""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pycomm import ber
from pycomm.channel import awgn
from pycomm.fec import BCHCode, ConvolutionalCode, UncorrectableError
from pycomm.modulation import BPSK

EBN0_DB = np.arange(0, 9, 1)
N_BITS = 30_000
CODE_RATE = 0.5


def sigma_for(ebn0_db: float, rate: float) -> float:
    """Noise std for BPSK symbols carrying ``rate`` information bits each."""
    es_over_n0 = rate * 10 ** (ebn0_db / 10)
    return math.sqrt(1.0 / (2.0 * es_over_n0))


def simulate_conv(code, ebn0_db, mode, rng):
    sigma = sigma_for(ebn0_db, CODE_RATE)
    errors = total = 0
    for _ in range(4):
        bits = rng.integers(0, 2, N_BITS // 4, dtype=np.uint8)
        coded = code.encode(bits)
        received = BPSK.modulate(coded) + sigma * (
            rng.standard_normal(coded.size) + 1j * rng.standard_normal(coded.size)
        )
        observed = BPSK.demodulate(received) if mode == "hard" else received
        decoded = code.decode(observed, mode=mode)
        errors += int(np.sum(decoded != bits))
        total += bits.size
    return max(errors / total, 1e-8)


def simulate_bch(code, ebn0_db, rng):
    sigma = sigma_for(ebn0_db, code.k / code.n)
    n_blocks = 1200
    errors = total = 0
    for _ in range(n_blocks):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        coded = code.encode(message)
        received = BPSK.modulate(coded) + sigma * (
            rng.standard_normal(coded.size) + 1j * rng.standard_normal(coded.size)
        )
        hard = BPSK.demodulate(received)
        try:
            decoded = code.decode(hard)
        except UncorrectableError:
            decoded = hard[: code.k]  # give up: count the raw errors
        errors += int(np.sum(decoded != message))
        total += message.size
    return max(errors / total, 1e-8)


def main() -> None:
    rng = np.random.default_rng(7)
    out_dir = pathlib.Path(__file__).resolve().parents[1] / "figures"
    out_dir.mkdir(exist_ok=True)

    conv = ConvolutionalCode()
    bch = BCHCode(4, 2)  # (15, 7), corrects two errors

    curves = {
        "uncoded BPSK (theory)": [
            0.5 * math.erfc(math.sqrt(10 ** (db / 10))) for db in EBN0_DB
        ],
        "conv. hard decision": [
            simulate_conv(conv, db, "hard", rng) for db in EBN0_DB
        ],
        "conv. soft decision": [
            simulate_conv(conv, db, "soft", rng) for db in EBN0_DB
        ],
        f"BCH({bch.n},{bch.k}) t={bch.t}": [
            simulate_bch(bch, db, rng) for db in EBN0_DB
        ],
    }

    fig, ax = plt.subplots(figsize=(7, 5))
    styles = ["k--", "s-", "o-", "^-"]
    for (label, values), style in zip(curves.items(), styles):
        ax.semilogy(EBN0_DB, values, style, ms=4, lw=1.4, label=label)

    ax.set_xlabel("Eb/N0 [dB]")
    ax.set_ylabel("BER")
    ax.set_title("Convolutional (K=3, rate 1/2) and BCH(15,7) vs uncoded")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "ber_fec.png", dpi=160)

    uncoded = np.array(curves["uncoded BPSK (theory)"])
    soft = np.array(curves["conv. soft decision"])
    hard = np.array(curves["conv. hard decision"])
    target = 1e-3

    def crossing_dB(values):
        above = np.nonzero(values > target)[0]
        return EBN0_DB[above[-1] + 1] if above.size and above[-1] + 1 < len(EBN0_DB) else None

    print("Eb/N0 needed for BER=1e-3 (1 dB grid):")
    print(f"  uncoded      : {crossing_dB(uncoded)} dB")
    print(f"  conv. hard   : {crossing_dB(hard)} dB")
    print(f"  conv. soft   : {crossing_dB(soft)} dB")
    gap = np.mean(np.log10(hard / soft))
    print(f"  soft vs hard : {gap:.2f} decades lower BER on average")
    print(f"figure: {out_dir / 'ber_fec.png'}")


if __name__ == "__main__":
    main()
