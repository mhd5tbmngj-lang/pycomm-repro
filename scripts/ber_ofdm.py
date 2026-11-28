"""OFDM over a frequency-selective channel: estimation and equaliser choices."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pycomm import ber
from pycomm.channel import multipath, rayleigh_taps
from pycomm.modulation import QPSK
from pycomm.ofdm import OFDM

SNR_DB = np.arange(0, 21, 2)
FRAMES = 20
TRIALS = 3


def crossing(x, y, target):
    for i in range(1, len(y)):
        if y[i] <= target <= y[i - 1]:
            return x[i - 1] + (x[i] - x[i - 1]) * (
                np.log10(target) - np.log10(y[i - 1])
            ) / (np.log10(y[i]) - np.log10(y[i - 1]))
    return None


def main() -> None:
    rng = np.random.default_rng(11)
    ofdm = OFDM()
    taps = rayleigh_taps(3, decay=0.5, rng=42)
    ideal_csi = ofdm.channel_frequency_response(taps)

    curves = {k: [] for k in ("ideal", "ls", "dft")}
    mse = {k: [] for k in ("zf", "mmse")}

    for snr_db in SNR_DB:
        acc = {k: 0.0 for k in curves}
        acc_mse = {k: 0.0 for k in mse}
        noise_var = ofdm.n_fft / 10 ** (snr_db / 10)

        for _ in range(TRIALS):
            n_symbols = ofdm.n_data * FRAMES
            bits = rng.integers(0, 2, 2 * n_symbols, dtype=np.uint8)
            symbols = QPSK.modulate(bits)
            tx = ofdm.modulate(symbols)
            rx = multipath(tx, taps, snr_db=snr_db, rng=rng)
            rx = rx[: FRAMES * ofdm.frame_len]

            versions = {
                "ideal": ofdm.demodulate(rx, ideal_csi=ideal_csi),
                "ls": ofdm.demodulate(rx),
                "dft": ofdm.demodulate(rx, method="dft"),
            }
            for key, equalised in versions.items():
                acc[key] += ber(bits, QPSK.demodulate(equalised))

            mmse = ofdm.demodulate(rx, method="mmse", noise_var=noise_var)
            acc_mse["zf"] += np.mean(np.abs(versions["ls"] - symbols) ** 2)
            acc_mse["mmse"] += np.mean(np.abs(mmse - symbols) ** 2)

        for key in curves:
            curves[key].append(max(acc[key] / TRIALS, 1e-7))
        for key in mse:
            mse[key].append(acc_mse[key] / TRIALS)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.semilogy(SNR_DB, curves["ideal"], "k--", label="ideal CSI")
    ax.semilogy(SNR_DB, curves["ls"], "o-", label="LS + linear interpolation")
    ax.semilogy(SNR_DB, curves["dft"], "s-", label="LS + DFT denoising")
    ax.set_xlabel("per-subcarrier SNR [dB]")
    ax.set_ylabel("BER")
    ax.set_title("QPSK OFDM, 3-tap multipath")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.semilogy(SNR_DB, mse["zf"], "o-", label="ZF")
    ax.semilogy(SNR_DB, mse["mmse"], "s-", label="MMSE")
    ax.set_xlabel("per-subcarrier SNR [dB]")
    ax.set_ylabel("symbol MSE")
    ax.set_title("ZF vs MMSE equaliser (MMSE needs the noise variance)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        pathlib.Path(__file__).resolve().parents[1] / "figures" / "ber_ofdm.png", dpi=160
    )

    print("BER crossing at 1e-3:")
    for key in ("ideal", "ls", "dft"):
        point = crossing(SNR_DB, np.array(curves[key]), 1e-3)
        print(f"  {key:6s}: {'n/a' if point is None else f'{point:.1f} dB'}")
    print(f"BERT at 16 dB: ideal={curves['ideal'][8]:.1e} "
          f"LS={curves['ls'][8]:.1e} DFT={curves['dft'][8]:.1e}")
    ratio = 10 * np.log10(mse["mmse"][0] / mse["zf"][0])
    print(f"MMSE vs ZF symbol MSE at {SNR_DB[0]} dB: {ratio:+.2f} dB")
    print(f"figure: figures/ber_ofdm.png")


if __name__ == "__main__":
    main()
