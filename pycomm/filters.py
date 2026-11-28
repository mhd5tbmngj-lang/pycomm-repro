"""Pulse shaping filters."""

from __future__ import annotations

import numpy as np


def rrc(beta: float, sps: int, span: int) -> np.ndarray:
    """Root-raised-cosine impulse response, normalised to unit energy.

    Parameters
    ----------
    beta : roll-off factor in [0, 1]
    sps : samples per symbol
    span : filter length in symbol periods (uses ``span`` on each side)
    """
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    if sps < 2 or span < 1:
        raise ValueError("need sps >= 2 and span >= 1")

    n = np.arange(-span * sps, span * sps + 1, dtype=float)
    t = n / sps
    h = np.empty_like(t)

    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 - beta + 4.0 * beta / np.pi
        elif beta > 0 and abs(abs(4 * beta * ti) - 1.0) < 1e-9:
            h[idx] = (
                beta
                / np.sqrt(2.0)
                * (
                    (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                    + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
                )
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(
                np.pi * ti * (1.0 + beta)
            )
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[idx] = num / den

    return h / np.sqrt(np.sum(h**2))


def upsample(symbols, sps: int) -> np.ndarray:
    """Insert ``sps - 1`` zeros between consecutive symbols."""
    out = np.zeros(len(symbols) * sps, dtype=complex)
    out[::sps] = symbols
    return out
