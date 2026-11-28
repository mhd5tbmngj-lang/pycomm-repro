"""Timing + carrier recovery demo: what each synchroniser buys you."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pycomm.filters import rrc, upsample
from pycomm.modulation import QPSK
from pycomm.sync import costas_loop, timing_recovery

# what the channel does to the waveform
TIMING_OFFSET = 0.37   # samples, fractional
CFO = 0.004            # cycles per symbol
PHASE0 = 2.1           # radians


def best_lag_ber(symbols, bits):
    errors = []
    for lag in range(0, 30):
        n = min(symbols.size - lag, bits.size // 2 - 5)
        if n < 300:
            continue
        errors.append((np.mean(QPSK.demodulate(symbols[lag : lag + n]) != bits[: 2 * n]), lag))
    return min(errors)


def main() -> None:
    rng = np.random.default_rng(21)
    sps = 4
    pulse = rrc(0.35, sps, 8)

    bits = rng.integers(0, 2, 2 * 3000, dtype=np.uint8)
    symbols = QPSK.modulate(bits)

    tx = np.convolve(upsample(symbols, sps), pulse)
    n = np.arange(tx.size)
    rx = np.interp(n - TIMING_OFFSET, n, tx.real) + 1j * np.interp(n - TIMING_OFFSET, n, tx.imag)
    rx = np.convolve(rx, pulse)
    rx = rx * np.exp(1j * (2 * np.pi * CFO * np.arange(rx.size) / sps + PHASE0))
    rx = rx + 0.03 * (rng.standard_normal(rx.size) + 1j * rng.standard_normal(rx.size))

    # 1) timing only, still rotated by the carrier offset
    after_timing = timing_recovery(rx, sps=sps)
    # 2) timing + carrier recovery
    after_costas, _ = costas_loop(after_timing, order=2, loop_bw=0.02)

    # BER: the loop leaves a quadrant ambiguity, so try all four rotations
    def ber_with_quadrant(sig):
        best = 1.0
        for k in range(4):
            rotated = sig * np.exp(-1j * k * np.pi / 2)
            value, _ = best_lag_ber(rotated, bits)
            best = min(best, float(value))
        return best

    ber_timing = ber_with_quadrant(after_timing)
    ber_both = ber_with_quadrant(after_costas)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    views = [
        (after_timing[:4000], "after timing recovery\n(CFO still present)"),
        (after_costas[:4000], "after timing + Costas"),
        (symbols[:4000], "reference"),
    ]
    for ax, (data, title) in zip(axes, views):
        ax.plot(data.real, data.imag, ".", ms=1.5)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)

    fig.tight_layout()
    out = pathlib.Path(__file__).resolve().parents[1] / "figures" / "sync_demo.png"
    fig.savefig(out, dpi=160)

    print(f"timing recovery only : BER = {ber_timing:.2e}")
    print(f"timing + Costas      : BER = {ber_both:.2e}")
    print(f"figure: {out}")


if __name__ == "__main__":
    main()
