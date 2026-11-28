"""CRC generation for CRC-aided list decoding.

The two polynomials used here are the ones 3GPP specifies for small blocks
(TS 38.212, section 5.1):

    CRC-6   D^6  + D^5  + 1
    CRC-11  D^11 + D^10 + D^9 + D^5 + 1

The implementation is plain polynomial division over GF(2), which is short
enough to check by hand and avoids the reflected/non-reflected confusion of
table-driven CRC code.
"""

from __future__ import annotations

import numpy as np


def _poly_mod(a: int, b: int) -> int:
    deg_b = b.bit_length() - 1
    while a and a.bit_length() - 1 >= deg_b:
        a ^= b << (a.bit_length() - 1 - deg_b)
    return a


class CRC:
    def __init__(self, polynomial: int, degree: int, name: str = ""):
        if polynomial.bit_length() - 1 != degree:
            raise ValueError("polynomial degree does not match the stated degree")
        self.polynomial = polynomial
        self.degree = degree
        self.name = name or f"CRC-{degree}"

    @classmethod
    def crc6(cls) -> "CRC":
        return cls(0b1100001, 6, "CRC-6")

    @classmethod
    def crc11(cls) -> "CRC":
        return cls(0b111000100001, 11, "CRC-11")

    # ------------------------------------------------------------------ api
    def remainder(self, bits) -> int:
        """Remainder of ``bits * x^degree`` divided by the polynomial."""
        value = 0
        for bit in np.asarray(bits, dtype=np.uint8).ravel():
            value = (value << 1) | int(bit)
        return _poly_mod(value << self.degree, self.polynomial)

    def compute(self, bits) -> np.ndarray:
        """The ``degree`` parity bits, most significant first."""
        remainder = self.remainder(bits)
        return np.array(
            [(remainder >> (self.degree - 1 - j)) & 1 for j in range(self.degree)],
            dtype=np.uint8,
        )

    def append(self, bits) -> np.ndarray:
        """Message with the CRC appended."""
        bits = np.asarray(bits, dtype=np.uint8).ravel()
        return np.concatenate([bits, self.compute(bits)])

    def check(self, bits) -> bool:
        """True when the whole message-plus-CRC block divides exactly."""
        return self.remainder(bits) == 0

    def __repr__(self) -> str:
        return f"<{self.name} poly=0b{self.polynomial:b}>"
