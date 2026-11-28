"""Channel models and a small set of measurement helpers."""

from __future__ import annotations

import numpy as np


def db2lin(db):
    return 10.0 ** (np.asarray(db, dtype=float) / 10.0)


def lin2db(x):
    return 10.0 * np.log10(np.asarray(x, dtype=float))


def ber(tx, rx) -> float:
    """Bit error ratio between two equal-length bit sequences."""
    tx = np.asarray(tx).ravel()
    rx = np.asarray(rx).ravel()
    if tx.size != rx.size:
        raise ValueError(f"length mismatch: {tx.size} vs {rx.size}")
    return float(np.mean(tx.astype(np.int64) != rx.astype(np.int64)))


def evm(rx, ref) -> float:
    """Error vector magnitude, RMS, normalised by the reference power."""
    rx = np.asarray(rx, dtype=complex).ravel()
    ref = np.asarray(ref, dtype=complex).ravel()
    return float(np.sqrt(np.mean(np.abs(rx - ref) ** 2) / np.mean(np.abs(ref) ** 2)))
