"""A small regular LDPC code with sum-product style decoding.

The parity-check matrix is built at random with fixed column weight, then put
into systematic form by Gaussian elimination over GF(2):

    H = [I_m | P]   after a column permutation,   so   parity = P * message

That keeps encoding trivial (one matrix-vector product) without assuming any
particular standard's base graph.  The decoder is a normalised min-sum belief
propagation; a hard-decision bit-flipping decoder is included because it is the
usual first step when explaining LDPC in an interview.

This is deliberately a *small* code (a few hundred bits).  It is not a
substitute for 5G NR's LDPC: random short codes lose several dB to optimised
ones, and no girth/cycle control is applied.  What it does show is the whole
machinery -- sparse H, systematic encoding, iterative message passing.
"""

from __future__ import annotations

import numpy as np


class LDPC:
    def __init__(self, H):
        H = np.asarray(H, dtype=np.uint8) % 2
        if H.ndim != 2 or H.shape[0] >= H.shape[1]:
            raise ValueError("H must be (m, n) with m < n")
        if not H.any(axis=0).all():
            raise ValueError("H has an all-zero column (bit never checked)")

        self.H = H
        self.m, self.n = H.shape
        self.k = self.n - self.m

        rows, cols = np.nonzero(H)
        self.var_of_edge = cols
        self.check_of_edge = rows
        self.edges_of_check = [
            np.nonzero(rows == c)[0] for c in range(self.m)
        ]

        self._to_systematic()

    # ----------------------------------------------------------- construction
    @classmethod
    def regular(cls, n: int, dv: int = 3, dc: int = 6, rng=None,
                max_tries: int = 200) -> "LDPC":
        """Random ``(dv, dc)``-regular code built by degree-constrained wiring.

        Every column gets exactly ``dv`` ones and every row at most ``dc``;
        doing it greedily (rather than throwing ones at random positions)
        keeps the row weights close to ``dc``, which matters because
        near-star-structured checks make belief propagation oscillate.
        """
        if (n * dv) % dc:
            raise ValueError("n*dv must be divisible by dc")
        generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        m = n * dv // dc

        for _ in range(max_tries):
            H = np.zeros((m, n), dtype=np.uint8)
            row_degree = np.zeros(m, dtype=int)
            feasible = True

            for col in generator.permutation(n):
                available = np.nonzero(row_degree < dc)[0]
                if available.size < dv:
                    feasible = False
                    break
                rows = generator.choice(available, dv, replace=False)
                H[rows, col] = 1
                row_degree[rows] += 1

            if not feasible or row_degree.min() < 2:
                continue
            try:
                return cls(H)
            except ValueError:
                continue

        raise RuntimeError("failed to build a full-rank parity-check matrix")

    def _to_systematic(self) -> None:
        """Reduce H to [I | P] using column swaps, recording the permutation."""
        H = self.H.copy()
        perm = np.arange(self.n)
        row = 0

        for col in range(self.n):
            if row >= self.m:
                break
            candidates = np.nonzero(H[row:, col])[0]
            if candidates.size == 0:
                continue

            pivot = row + int(candidates[0])
            if pivot != row:
                H[[row, pivot]] = H[[pivot, row]]

            # clear this column everywhere else (full elimination, not just below)
            mask = H[:, col].astype(bool)
            mask[row] = False
            H[mask] ^= H[row]

            if col != row:
                H[:, [row, col]] = H[:, [col, row]]
                perm[[row, col]] = perm[[col, row]]
            row += 1

        if row < self.m or not np.array_equal(H[:, : self.m], np.eye(self.m, dtype=np.uint8)):
            raise ValueError("H is rank deficient; rebuild the code")

        self.perm = perm
        self.P = H[:, self.m :].copy()

    # ---------------------------------------------------------------- coding
    def encode(self, message) -> np.ndarray:
        message = np.asarray(message, dtype=np.uint8).ravel()
        if message.size != self.k:
            raise ValueError(f"expected {self.k} message bits, got {message.size}")

        parity = (self.P @ message) % 2
        interleaved = np.concatenate([parity.astype(np.uint8), message])
        codeword = np.empty(self.n, dtype=np.uint8)
        codeword[self.perm] = interleaved
        return codeword

    def extract_message(self, codeword) -> np.ndarray:
        codeword = np.asarray(codeword, dtype=np.uint8).ravel()
        return codeword[self.perm][self.m :]

    def syndrome(self, bits) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8).ravel()
        return (self.H.astype(np.int64) @ bits) % 2

    # -------------------------------------------------------------- decoding
    def decode(self, llr, max_iter: int = 60, alpha: float = 0.75,
               damping: float = 0.6) -> np.ndarray:
        """Normalised, damped min-sum decoding.  ``llr`` positive means bit 1.

        Damping mixes the previous check-to-variable message with the new one.
        A pure (undamped) update is provably fine on trees but on a short code
        with many cycles it oscillates between two codewords instead of
        settling -- which is exactly what happens without it here.
        """
        llr = np.asarray(llr, dtype=float).ravel()
        if llr.size != self.n:
            raise ValueError(f"expected {self.n} LLRs, got {llr.size}")

        c2v = np.zeros(self.var_of_edge.size)
        posterior = llr.copy()
        hard = (posterior > 0).astype(np.uint8)

        for _ in range(max_iter):
            v2c = posterior[self.var_of_edge] - c2v
            new_c2v = np.zeros_like(c2v)

            for check in range(self.m):
                idx = self.edges_of_check[check]
                values = v2c[idx]
                signs = np.where(values >= 0, 1.0, -1.0)
                magnitudes = np.abs(values)
                total_sign = float(np.prod(signs))

                if idx.size == 1:
                    new_c2v[idx[0]] = alpha * total_sign * magnitudes[0]
                    continue

                order = np.argsort(magnitudes)
                smallest, second = magnitudes[order[0]], magnitudes[order[1]]
                for local, edge in enumerate(idx):
                    magnitude = second if local == order[0] else smallest
                    new_c2v[edge] = alpha * total_sign * signs[local] * magnitude

            c2v = damping * c2v + (1.0 - damping) * new_c2v

            posterior = llr.copy()
            np.add.at(posterior, self.var_of_edge, c2v)

            hard = (posterior > 0).astype(np.uint8)
            if not self.syndrome(hard).any():
                break

        return hard

    def decode_hard(self, bits, max_iter: int = 50) -> np.ndarray:
        """Bit-flipping decoding: flip the bit in the most failed checks."""
        current = np.asarray(bits, dtype=np.uint8).ravel().copy()
        if current.size != self.n:
            raise ValueError(f"expected {self.n} bits, got {current.size}")

        column_weights = self.H.T.astype(np.int64)

        for _ in range(max_iter):
            syndrome = self.syndrome(current)
            if not syndrome.any():
                break
            failures = column_weights @ syndrome
            worst = int(np.argmax(failures))
            if failures[worst] == 0:
                break
            current[worst] ^= 1

        return current

    # ------------------------------------------------------------------ info
    @property
    def rate(self) -> float:
        return self.k / self.n

    def __repr__(self) -> str:
        return f"<LDPC({self.n}, {self.k}), rate={self.rate:.2f}>"
