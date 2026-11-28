"""Binary BCH codes over GF(2^m).

Implemented from the definitions rather than from a table:

* build GF(2^m) from a primitive polynomial,
* derive each minimal polynomial as the product over the cyclotomic coset,
* multiply the minimal polynomials of a^1, a^3, ..., a^(2t-1) to get g(x),
* encode systematically by dividing m(x) * x^(n-k) by g(x),
* decode with syndromes -> Berlekamp-Massey -> Chien search.

With t = 3 and m = 4 this reproduces the (15, 5) code, i.e. the same (n, k, t)
points pyComm gets from ``komm.BCHCode``.
"""

from __future__ import annotations

import numpy as np

# primitive polynomials, written with the x^m term as the leading bit
_PRIMITIVE = {
    3: 0b1011,       # x^3 + x + 1
    4: 0b10011,      # x^4 + x + 1
    5: 0b100101,     # x^5 + x^2 + 1
    6: 0b1000011,    # x^6 + x + 1
    8: 0b100011101,  # x^8 + x^4 + x^3 + x^2 + 1
}


class UncorrectableError(ValueError):
    """Raised when the received word is outside the code's correction radius."""


class GF2m:
    """Arithmetic in GF(2^m) via log/antilog tables."""

    def __init__(self, m: int):
        if m not in _PRIMITIVE:
            raise ValueError(f"no primitive polynomial tabulated for m={m}")
        self.m = m
        self.n = (1 << m) - 1
        poly = _PRIMITIVE[m]
        self.exp = [0] * (2 * self.n)
        self.log = [-1] * (self.n + 1)
        x = 1
        for i in range(self.n):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x >> m:
                x ^= poly
        for i in range(self.n, 2 * self.n):
            self.exp[i] = self.exp[i - self.n]

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("inverse of 0 in GF(2^m)")
        return self.exp[self.n - self.log[a]]

    def pow(self, a: int, e: int) -> int:
        if a == 0:
            return 0
        return self.exp[(self.log[a] * e) % self.n]


def _poly_mul(a: int, b: int) -> int:
    """Multiply two polynomials over GF(2), given as int bitmasks."""
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
    return result


def _poly_mod(a: int, b: int) -> int:
    """Remainder of a divided by b, both polynomials over GF(2)."""
    deg_b = b.bit_length() - 1
    while a and a.bit_length() - 1 >= deg_b:
        a ^= b << (a.bit_length() - 1 - deg_b)
    return a


class BCHCode:
    """Systematic binary BCH code of length n = 2^m - 1 correcting t errors."""

    def __init__(self, m: int, t: int):
        self.m = m
        self.t = t
        self.gf = GF2m(m)
        self.n = (1 << m) - 1

        generator = 1
        seen: set[int] = set()
        for i in range(1, 2 * t, 2):
            p = self._minimal_poly(i)
            if p not in seen:
                seen.add(p)
                generator = _poly_mul(generator, p)
        self.generator = generator
        self.redundancy = generator.bit_length() - 1
        self.k = self.n - self.redundancy

    # ------------------------------------------------------------------ build
    def _minimal_poly(self, i: int) -> int:
        """Minimal polynomial of a^i as an int bitmask over GF(2)."""
        gf = self.gf
        coset: list[int] = []
        e = i % gf.n
        while e not in coset:
            coset.append(e)
            e = (2 * e) % gf.n

        poly = [1]  # GF(2^m) coefficients, low degree first
        for c in coset:
            root = gf.exp[c]
            nxt = [0] * (len(poly) + 1)
            for j, coef in enumerate(poly):
                nxt[j] ^= gf.mul(coef, root)
                nxt[j + 1] ^= coef
            poly = nxt

        out = 0
        for j, coef in enumerate(poly):
            if coef not in (0, 1):
                raise RuntimeError(f"minimal polynomial of a^{i} left GF(2)")
            out |= coef << j
        return out

    # ----------------------------------------------------------------- coding
    def encode(self, bits) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8).ravel()
        if bits.size != self.k:
            raise ValueError(f"expected {self.k} message bits, got {bits.size}")
        msg = 0
        for b in bits:
            msg = (msg << 1) | int(b)
        shifted = msg << self.redundancy
        code = shifted ^ _poly_mod(shifted, self.generator)
        return np.array(
            [(code >> (self.n - 1 - j)) & 1 for j in range(self.n)], dtype=np.uint8
        )

    def decode(self, received) -> np.ndarray:
        """Decode and return the k message bits; raise if uncorrectable."""
        r = np.asarray(received, dtype=np.uint8).ravel()
        if r.size != self.n:
            raise ValueError(f"expected {self.n} coded bits, got {r.size}")

        syndromes = self._syndromes(r)
        if not any(syndromes):
            return r[: self.k].copy()

        locator, n_errors = self._berlekamp_massey(syndromes)
        positions = self._chien_search(locator)
        if len(positions) != n_errors or n_errors > self.t:
            raise UncorrectableError(
                f"{len(positions)} roots for a degree-{n_errors} locator"
            )

        corrected = r.copy()
        for degree in positions:
            corrected[self.n - 1 - degree] ^= 1
        return corrected[: self.k]

    # --------------------------------------------------------------- decoding
    def _syndromes(self, r: np.ndarray) -> list[int]:
        gf = self.gf
        out = []
        for j in range(1, 2 * self.t + 1):
            s = 0
            for pos, bit in enumerate(r):
                if bit:
                    degree = self.n - 1 - pos
                    s ^= gf.exp[(j * degree) % gf.n]
            out.append(s)
        return out

    def _berlekamp_massey(self, syndromes: list[int]) -> tuple[list[int], int]:
        gf = self.gf
        c = [1]
        b = [1]
        length = 0
        shift = 1
        prev_disc = 1

        for step, s_n in enumerate(syndromes):
            disc = s_n
            for i in range(1, length + 1):
                if i < len(c) and c[i]:
                    disc ^= gf.mul(c[i], syndromes[step - i])

            if disc == 0:
                shift += 1
                continue

            saved = list(c)
            scale = gf.mul(disc, gf.inv(prev_disc))
            if len(c) < len(b) + shift:
                c = c + [0] * (len(b) + shift - len(c))
            for i, coef in enumerate(b):
                if coef:
                    c[i + shift] ^= gf.mul(scale, coef)

            if 2 * length <= step:
                length = step + 1 - length
                b = saved
                prev_disc = disc
                shift = 1
            else:
                shift += 1

        return c[: length + 1], length

    def _chien_search(self, locator: list[int]) -> list[int]:
        """Error locations, returned as polynomial degrees."""
        gf = self.gf
        positions = []
        for degree in range(self.n):
            value = 0
            for j, coef in enumerate(locator):
                if coef:
                    value ^= gf.mul(coef, gf.exp[(-degree * j) % gf.n])
            if value == 0:
                positions.append(degree)
        return positions

    # ------------------------------------------------------------------ info
    def __repr__(self) -> str:
        return f"<BCH({self.n}, {self.k}), t={self.t}>"
