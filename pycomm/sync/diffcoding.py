"""Differential phase coding.

A carrier recovery loop cannot tell a QPSK constellation apart from the same
constellation rotated by 90 degrees -- the loop has a quadrant ambiguity (180
degrees for BPSK).  That is harmless if the information rides on the *phase
difference* rather than on the absolute phase, which is exactly why pyComm
applies differential coding on top of its Costas loop.

``dpsk_encode`` turns absolute symbols into a running product; ``dpsk_decode``
recovers each symbol as ``y[k] * conj(y[k-1])``.  A constant phase rotation
common to the whole sequence cancels out in the product.
"""

from __future__ import annotations

import numpy as np


def dpsk_encode(symbols, reference: complex = 1.0 + 0j) -> np.ndarray:
    """Cumulative product starting from a known reference symbol."""
    symbols = np.asarray(symbols, dtype=complex).ravel()
    out = np.empty_like(symbols)
    state = complex(reference)
    for k, symbol in enumerate(symbols):
        state = state * symbol
        out[k] = state
    return out


def dpsk_decode(symbols, reference: complex = 1.0 + 0j) -> np.ndarray:
    """Phase differences between consecutive received symbols."""
    symbols = np.asarray(symbols, dtype=complex).ravel()
    if symbols.size == 0:
        return np.array([], dtype=complex)

    previous = np.concatenate([[complex(reference)], symbols[:-1]])
    return symbols * np.conj(previous)


def diff_encode_bits(bits) -> np.ndarray:
    """XOR differential coding for BPSK: t[k] = t[k-1] xor b[k]."""
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    return np.bitwise_xor.accumulate(bits)


def diff_decode_bits(bits) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if bits.size == 0:
        return bits.copy()
    return np.concatenate([[bits[0]], np.bitwise_xor(bits[1:], bits[:-1])])
