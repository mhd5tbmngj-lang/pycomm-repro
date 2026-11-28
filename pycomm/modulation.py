"""Gray-coded, unit-average-energy digital modulation schemes.

The bit order follows IEEE/3GPP convention: the first bit of a symbol is the
most significant one.  I/Q axes use Gray labelling, so the nearest-neighbour
symbols differ in exactly one bit and a symbol error costs one bit on average.
"""

from __future__ import annotations

import numpy as np


def _bin_to_gray(i: int) -> int:
    return i ^ (i >> 1)


def _gray_to_bin(g: int) -> int:
    b = 0
    while g:
        b ^= g
        g >>= 1
    return b


def _bits_of(i: int, n: int) -> np.ndarray:
    return np.array([(i >> (n - 1 - j)) & 1 for j in range(n)], dtype=np.uint8)


class Modulation:
    """A memoryless complex constellation indexed by its bit label.

    ``points[i]`` is the complex symbol carrying the bit pattern ``i`` written
    with ``k`` bits.  The constellation is normalised to unit average energy.
    """

    def __init__(self, name: str, bits_per_symbol: int, points: np.ndarray):
        self.name = name
        self.k = int(bits_per_symbol)
        pts = np.asarray(points, dtype=complex)
        if pts.size != 1 << self.k:
            raise ValueError(
                f"{name}: expected {1 << self.k} points, got {pts.size}"
            )
        self.points = pts / np.sqrt(np.mean(np.abs(pts) ** 2))
        self.order = pts.size
        self.bits_table = np.array(
            [_bits_of(i, self.k) for i in range(self.order)], dtype=np.uint8
        )

    # ---------------------------------------------------------------- helpers
    def _bits_to_index(self, bit_groups: np.ndarray) -> np.ndarray:
        weights = 1 << np.arange(self.k - 1, -1, -1)
        return (bit_groups.astype(np.int64) * weights).sum(axis=1)

    # --------------------------------------------------------------- building
    def modulate(self, bits) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8).ravel()
        if bits.size % self.k:
            raise ValueError(
                f"{self.name}: {bits.size} bits is not a multiple of {self.k}"
            )
        return self.points[self._bits_to_index(bits.reshape(-1, self.k))]

    def demodulate(self, symbols) -> np.ndarray:
        symbols = np.asarray(symbols, dtype=complex).ravel()
        dist = np.abs(symbols[:, None] - self.points[None, :])
        nearest = dist.argmin(axis=1)
        return self.bits_table[nearest].reshape(-1)

    def soft_demodulate(self, symbols, n0: float = 1.0, chunk: int = 8192) -> np.ndarray:
        """Max-log LLRs, positive meaning the bit is 1.

        ``n0`` is the *complex* noise power (both dimensions), so for the AWGN
        models in this package it is the value returned by
        ``1 / (k * 10**(ebn0_db/10))``.  Processing is chunked so a 256-QAM
        frame does not materialise an (N, 256) distance matrix.
        """
        symbols = np.asarray(symbols, dtype=complex).ravel()
        out = np.empty((symbols.size, self.k))
        bits = self.bits_table.astype(bool)

        for start in range(0, symbols.size, chunk):
            block = symbols[start : start + chunk]
            d2 = np.abs(block[:, None] - self.points[None, :]) ** 2
            for j in range(self.k):
                is_one = bits[:, j]
                d_one = d2[:, is_one].min(axis=1)
                d_zero = d2[:, ~is_one].min(axis=1)
                out[start : start + block.size, j] = (d_zero - d_one) / n0

        return out.reshape(-1)

    # ------------------------------------------------------------------ info
    @property
    def avg_energy(self) -> float:
        return float(np.mean(np.abs(self.points) ** 2))

    def min_distance(self) -> float:
        d = np.abs(self.points[:, None] - self.points[None, :])
        np.fill_diagonal(d, np.inf)
        return float(d.min())

    def __repr__(self) -> str:
        return f"<Modulation {self.name}: {self.order}-ary, k={self.k}>"


def _qam(bits_per_axis: int) -> np.ndarray:
    """Square QAM with Gray-labelled axes."""
    levels = 1 << bits_per_axis
    points = np.empty(1 << (2 * bits_per_axis), dtype=complex)

    for label in range(points.size):
        b_i = label >> bits_per_axis
        b_q = label & (levels - 1)
        amp_i = 2 * _gray_to_bin(b_i) - (levels - 1)
        amp_q = 2 * _gray_to_bin(b_q) - (levels - 1)
        points[label] = amp_i + 1j * amp_q

    return points


BPSK = Modulation("BPSK", 1, np.array([-1.0, 1.0]))
QPSK = Modulation("QPSK", 2, _qam(1))
QAM16 = Modulation("16-QAM", 4, _qam(2))
QAM64 = Modulation("64-QAM", 6, _qam(3))
QAM256 = Modulation("256-QAM", 8, _qam(4))

_SCHEMES = {
    m.name.lower(): m
    for m in (BPSK, QPSK, QAM16, QAM64, QAM256)
}
_SCHEMES.update({"4-qam": QPSK, "qam16": QAM16, "qam64": QAM64, "qam256": QAM256})


def get_modulation(name: str) -> Modulation:
    """Look up a scheme by name, case-insensitively."""
    try:
        return _SCHEMES[name.strip().lower()]
    except KeyError:
        valid = ", ".join(sorted(m.name for m in _SCHEMES.values()))
        raise ValueError(f"unknown modulation {name!r}; choose from {valid}") from None
