"""Polar codes: Arikan's transform with SC and SCL decoding.

Structure
---------
* encoding is the fast butterfly transform ``x = u * F^{x n}`` with
  ``F = [[1, 0], [1, 1]]`` over GF(2);
* the frozen set is chosen either by the 3GPP polarisation weights
  ``W_i = sum_j b_j 2^{j/4}`` (default, designed for the AWGN channel) or by
  Arikan's Bhattacharyya recursion for a BEC;
* decoding is successive cancellation (SC), plus successive cancellation list
  (SCL) with ``L`` survivors.

Sign convention: the decoder takes LLRs with **positive meaning bit 1**, which
is what ``Modulation.soft_demodulate`` returns.  Internally it flips the sign,
because polar literature uses ``x = 1 - 2u`` (bit 0 sent as +1).  Getting this
backwards silently inverts every decision, so it is converted in one place.
"""

from __future__ import annotations

import numpy as np


def _f(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Check-node LLR merge."""
    return np.sign(left) * np.sign(right) * np.minimum(np.abs(left), np.abs(right))


def _g(left: np.ndarray, right: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Variable-node LLR merge, conditioned on the frozen/decoded left half."""
    return (1.0 - 2.0 * beta) * left + right


class PolarCode:
    def __init__(self, n: int, k: int, design: str = "pw",
                 design_snr_db: float = 0.0, frozen=None):
        if n <= 0 or n & (n - 1):
            raise ValueError("code length must be a power of two")
        if not 0 <= k <= n:
            raise ValueError("k must be in [0, n]")

        self.n = n
        self.k = k
        self.stages = n.bit_length() - 1

        if frozen is None:
            frozen = self._design(design, design_snr_db)
        self.frozen = np.zeros(n, dtype=bool)
        self.frozen[np.asarray(frozen, dtype=int)] = True
        self.info_idx = np.nonzero(~self.frozen)[0]
        if self.info_idx.size != k:
            raise ValueError("frozen set size does not match k")

    # ---------------------------------------------------------------- design
    @staticmethod
    def polarisation_weights(n: int) -> np.ndarray:
        """3GPP-style weights; larger means more reliable."""
        index = np.arange(n)
        weights = np.zeros(n)
        for j in range(n.bit_length() - 1):
            weights += ((index >> j) & 1) * (2.0 ** (j / 4.0))
        return weights

    @staticmethod
    def bec_reliability(n: int, erasure: float) -> np.ndarray:
        """Arikan's erasure recursion; smaller is more reliable."""
        z = np.array([erasure], dtype=float)
        while z.size < n:
            z = np.concatenate([2 * z - z**2, z**2])
        return z

    def _design(self, design: str, design_snr_db: float) -> np.ndarray:
        if design == "pw":
            weights = self.polarisation_weights(self.n)
            # most reliable first; freeze the rest
            order = np.argsort(weights)[::-1]
            return order[self.k :]
        if design == "bec":
            linear = 10 ** (design_snr_db / 10.0)
            capacity = 0.5 * np.log2(1.0 + linear)
            erasure = float(np.clip(1.0 - capacity, 1e-3, 1.0 - 1e-3))
            z = self.bec_reliability(self.n, erasure)
            order = np.argsort(z)[::-1]  # worst first
            return order[: self.n - self.k]
        raise ValueError("design must be 'pw' or 'bec'")

    # ---------------------------------------------------------------- coding
    def _transform(self, u: np.ndarray, size: int | None = None) -> np.ndarray:
        size = self.n if size is None else size
        x = u.copy()
        step = 1
        while step < size:
            for start in range(0, size, 2 * step):
                x[start : start + step] ^= x[start + step : start + 2 * step]
            step *= 2
        return x

    def encode(self, message) -> np.ndarray:
        message = np.asarray(message, dtype=np.uint8).ravel()
        if message.size != self.k:
            raise ValueError(f"expected {self.k} message bits, got {message.size}")
        u = np.zeros(self.n, dtype=np.uint8)
        u[self.info_idx] = message
        return self._transform(u)

    # -------------------------------------------------------------- decoding
    def decode(self, llr) -> np.ndarray:
        """Successive cancellation."""
        llr = -np.asarray(llr, dtype=float).ravel()  # to polar convention
        if llr.size != self.n:
            raise ValueError(f"expected {self.n} LLRs, got {llr.size}")
        u = np.zeros(self.n, dtype=np.uint8)
        self._sc(llr, 0, u)
        return u[self.info_idx]

    def _sc(self, alpha: np.ndarray, offset: int, u: np.ndarray) -> np.ndarray:
        size = alpha.size
        if size == 1:
            bit = 0 if self.frozen[offset] else int(alpha[0] < 0)
            u[offset] = bit
            return np.array([bit], dtype=np.uint8)

        half = size // 2
        beta_left = self._sc(_f(alpha[:half], alpha[half:]), offset, u)
        beta_right = self._sc(
            _g(alpha[:half], alpha[half:], beta_left), offset + half, u
        )
        return np.concatenate([beta_left ^ beta_right, beta_right])

    def decode_scl(self, llr, list_size: int = 4) -> np.ndarray:
        """Successive cancellation list decoding (no CRC).

        Each hypothesis carries its own decided ``u`` vector.  At an
        information bit the hypothesis branches into 0 and 1, the path metric
        gets the usual ``|alpha|`` penalty for disagreeing with the LLR, and
        only the ``list_size`` best hypotheses survive.
        """
        llr = -np.asarray(llr, dtype=float).ravel()
        self._check_llr(llr)
        if list_size < 1:
            raise ValueError("list_size must be at least 1")

        paths = self._scl_survivors(llr, list_size)
        best_u, _ = min(paths, key=lambda item: item[1])
        return best_u[self.info_idx]

    def decode_ca_scl(self, llr, crc, list_size: int = 8) -> np.ndarray:
        """CRC-aided SCL: prefer survivors whose CRC checks out.

        This is what 5G actually uses.  Without a CRC the decoder can only
        rank paths by their metric, and a wrong path with a slightly better
        metric wins; with a CRC most wrong paths are thrown away outright.
        The returned vector still contains the CRC bits, so the caller strips
        them (``crc.degree`` of them).
        """
        llr = -np.asarray(llr, dtype=float).ravel()
        self._check_llr(llr)
        if list_size < 1:
            raise ValueError("list_size must be at least 1")

        paths = self._scl_survivors(llr, list_size)
        valid = [item for item in paths if crc.check(item[0][self.info_idx])]
        pool = valid if valid else paths
        best_u, _ = min(pool, key=lambda item: item[1])
        return best_u[self.info_idx]

    def _check_llr(self, llr: np.ndarray) -> None:
        if llr.size != self.n:
            raise ValueError(f"expected {self.n} LLRs, got {llr.size}")

    def _scl_survivors(self, llr: np.ndarray, list_size: int):
        """Run the list decoder and return every surviving (u, metric).

        ``llr`` must already be in the polar convention (positive == bit 0).
        """
        u = np.zeros(self.n, dtype=np.uint8)
        paths: list[tuple[np.ndarray, float]] = [(u, 0.0)]

        for i in range(self.n):
            candidates = []
            for hypothesis, metric in paths:
                alpha = self._alpha_at(llr, hypothesis, i)

                if self.frozen[i]:
                    # the bit is forced to 0; if the channel leans the other
                    # way this path takes the |alpha| penalty.  Skipping it
                    # here is what makes the greedy path look perfect and
                    # collapses SCL back to SC.
                    penalty = 0.0 if alpha > 0 else abs(alpha)
                    candidates.append((hypothesis, metric + penalty))
                    continue

                for bit in (0, 1):
                    branch = hypothesis.copy()
                    branch[i] = bit
                    agrees = (alpha > 0) == (bit == 0)
                    candidates.append(
                        (branch, metric + (0.0 if agrees else abs(alpha)))
                    )

            candidates.sort(key=lambda item: item[1])
            paths = candidates[:list_size]

        return paths

    def _alpha_at(self, llr: np.ndarray, u: np.ndarray, target: int) -> float:
        """LLR of bit ``target`` given channel LLRs and the decided prefix."""
        alpha = llr
        offset = 0
        size = self.n

        while size > 1:
            half = size // 2
            if target < offset + half:
                alpha = _f(alpha[:half], alpha[half:])
                size = half
            else:
                # the left subtree is fully decided, so its beta is the polar
                # transform of its u bits
                beta_left = self._transform(u[offset : offset + half], half)
                alpha = _g(alpha[:half], alpha[half:], beta_left)
                offset += half
                size = half

        return float(alpha[0])

    # ------------------------------------------------------------------ info
    @property
    def rate(self) -> float:
        return self.k / self.n

    def __repr__(self) -> str:
        return f"<Polar({self.n}, {self.k}), rate={self.rate:.2f}>"
