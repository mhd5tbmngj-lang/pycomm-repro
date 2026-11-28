"""Symbol timing recovery: Oerder-Meyr acquisition followed by a Gardner loop.

Why two stages?  The Gardner detector's S-curve is proportional to
``sin(2*pi*tau/T)``, so it has an equilibrium at half a symbol as well as at
the correct instant.  Started blind, the loop can (and does) settle on the
wrong one, which samples the eye crossings and produces ~50% bit errors.

Oerder & Meyr's feed-forward estimator removes that risk: for a signal with
``sps`` samples per symbol,

    tau = -arg( sum_k |x_k|^2 * exp(-j*2*pi*k/sps) ) / (2*pi)   (mod sps)

which is a non-data-aided estimate accurate to a few percent of a symbol for a
root-raised-cosine pulse.  The Gardner loop then only has to track residual
drift and jitter, starting from the correct half of the symbol.

A note that matters in an interview: Gardner needs transitions between
symbols, so rectangular NRZ pulses make the error identically zero -- an RRC
pulse (``pycomm.filters.rrc``) is required.
"""

from __future__ import annotations

import numpy as np

from .costas import _loop_constants


def _interp(signal: np.ndarray, position: float) -> complex:
    """Linear interpolation at a fractional sample position (clamped)."""
    n = signal.size
    if position <= 0.0:
        return signal[0]
    if position >= n - 1:
        return signal[-1]
    idx = int(np.floor(position))
    frac = position - idx
    return signal[idx] * (1.0 - frac) + signal[idx + 1] * frac


def coarse_timing(rx, sps: int = 4) -> float:
    """Oerder-Meyr timing phase estimate, in samples, within [0, sps)."""
    rx = np.asarray(rx, dtype=complex).ravel()
    if rx.size < 4 * sps:
        raise ValueError("need at least a few symbols for a timing estimate")

    k = np.arange(rx.size)
    accumulator = np.sum(np.abs(rx) ** 2 * np.exp(-2j * np.pi * k / sps))
    return float((-np.angle(accumulator) / (2.0 * np.pi)) * sps) % sps


def gardner_recovery(rx, sps: int = 4, loop_bw: float = 0.02,
                     damping: float = 0.707, mu0: float | None = None,
                     skip_symbols: int = 4, power_avg: float = 0.02):
    """Track symbol timing and return one complex sample per symbol.

    Parameters
    ----------
    rx : complex array, ``sps`` samples per symbol
    mu0 : initial fractional phase in samples; ``None`` runs the Oerder-Meyr
        acquisition first (recommended)
    skip_symbols : symbols skipped before the first output (filter transient)
    power_avg : forgetting factor of the running power used to normalise the
        error; without it, samples near the eye crossing blow the loop up
    """
    if sps < 2:
        raise ValueError("Gardner recovery needs sps >= 2")

    rx = np.asarray(rx, dtype=complex).ravel()
    alpha, beta = _loop_constants(loop_bw, damping)

    if mu0 is None:
        mu0 = coarse_timing(rx, sps)

    tau = float(sps * skip_symbols) + mu0
    freq = 0.0
    previous = _interp(rx, tau - sps)
    power = max(abs(previous) ** 2, 1e-6)

    out: list[complex] = []
    guard = 0
    while tau < rx.size - 1 and guard < 4 * rx.size:
        current = _interp(rx, tau)
        mid = _interp(rx, tau - 0.5 * sps)

        power = (1.0 - power_avg) * power + power_avg * abs(current) ** 2
        error = np.real((current - previous) * np.conj(mid))
        error = float(np.clip(error / max(power, 1e-6), -2.0, 2.0))

        freq += beta * error
        # a strobe that is late must move earlier, hence the minus sign
        tau += sps - (freq + alpha * error)

        out.append(current)
        previous = current
        guard += 1

    return np.array(out)


def timing_recovery(rx, sps: int = 4, **kwargs) -> np.ndarray:
    """Acquisition + tracking, the entry point used by the demo scripts."""
    return gardner_recovery(rx, sps=sps, **kwargs)
