"""Rate-1/n convolutional codes with a Viterbi decoder.

The default generators are the textbook octal (7, 5) pair with constraint
length K = 3 -- the same code pyComm configures through ``komm``.  Both hard
and soft decision decoding are supported; the soft metric is the squared
Euclidean distance between the received symbol and the expected BPSK symbol,
which is what makes soft decision worth roughly 2 dB.
"""

from __future__ import annotations

import numpy as np


class ConvolutionalCode:
    def __init__(self, generators=(0o7, 0o5)):
        self.generators = tuple(int(g) for g in generators)
        self.n_out = len(self.generators)
        self.K = max(g.bit_length() for g in self.generators)
        self.mem = self.K - 1
        self.n_states = 1 << self.mem
        self._build_trellis()

    # ------------------------------------------------------------------ build
    def _build_trellis(self) -> None:
        s = self.n_states
        self.next_state = np.zeros((s, 2), dtype=np.int64)
        self.outputs = np.zeros((s, 2, self.n_out), dtype=np.uint8)

        mask = (1 << self.K) - 1
        for state in range(s):
            for bit in (0, 1):
                register = ((state << 1) | bit) & mask
                for out_idx, gen in enumerate(self.generators):
                    # parity of the AND: odd number of taps set -> 1
                    self.outputs[state, bit, out_idx] = bin(register & gen).count("1") & 1
                self.next_state[state, bit] = (register) & (s - 1)

        self.expected_bits = self.outputs.astype(np.float64)
        self.expected_sym = 2.0 * self.expected_bits - 1.0

    # ----------------------------------------------------------------- coding
    def encode(self, bits, terminate: bool = True) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8).ravel()
        if terminate:
            bits = np.concatenate([bits, np.zeros(self.mem, dtype=np.uint8)])

        state = 0
        coded = np.empty(bits.size * self.n_out, dtype=np.uint8)
        for t, bit in enumerate(bits):
            coded[t * self.n_out : (t + 1) * self.n_out] = self.outputs[state, bit]
            state = int(self.next_state[state, bit])
        self._terminated = terminate
        return coded

    # --------------------------------------------------------------- decoding
    def decode(self, observed, mode: str = "soft", terminate: bool = True) -> np.ndarray:
        """Viterbi decoding.

        Parameters
        ----------
        observed : array
            ``mode='hard'``: coded bits (0/1), shape ``n_out * n_symbols``.
            ``mode='soft'``: received complex symbols, one per coded bit.
        mode : {'hard', 'soft'}
        terminate : bool
            Whether the encoder appended ``mem`` zero bits.
        """
        if mode not in ("hard", "soft", "llr"):
            raise ValueError("mode must be 'hard', 'soft' or 'llr'")

        obs = np.asarray(observed)
        n_symbols = obs.size // self.n_out
        if obs.size != n_symbols * self.n_out:
            raise ValueError("observed length is not a multiple of n_out")

        hard_obs = mode == "hard"
        if hard_obs:
            rx = obs.reshape(n_symbols, self.n_out).astype(np.int64)
        elif mode == "llr":
            # LLRs are positive for bit 1; metric(c) = -L/2 for c=1, +L/2 for c=0
            rx_llr = obs.reshape(n_symbols, self.n_out).astype(np.float64)

        inf = np.inf
        metrics = np.full(self.n_states, inf)
        metrics[0] = 0.0
        prev_state = np.zeros((n_symbols, self.n_states), dtype=np.int64)
        prev_bit = np.zeros((n_symbols, self.n_states), dtype=np.uint8)

        for t in range(n_symbols):
            if hard_obs:
                branch = np.zeros((self.n_states, 2), dtype=np.float64)
                for state in range(self.n_states):
                    for bit in (0, 1):
                        branch[state, bit] = np.sum(
                            rx[t] != self.outputs[state, bit]
                        )
            elif mode == "llr":
                branch = -0.5 * np.sum(
                    rx_llr[t][None, None, :]
                    * (2.0 * self.expected_bits - 1.0),
                    axis=2,
                )
            else:
                r = obs[t * self.n_out : (t + 1) * self.n_out]
                diff = r[None, None, :] - self.expected_sym
                branch = np.sum((diff * np.conj(diff)).real, axis=2)

            new_metrics = np.full(self.n_states, inf)
            for state in range(self.n_states):
                base = metrics[state]
                if np.isinf(base):
                    continue
                for bit in (0, 1):
                    nxt = int(self.next_state[state, bit])
                    cand = base + branch[state, bit]
                    if cand < new_metrics[nxt]:
                        new_metrics[nxt] = cand
                        prev_state[t, nxt] = state
                        prev_bit[t, nxt] = bit
            metrics = new_metrics

        state = 0 if terminate else int(np.argmin(metrics))
        decoded = np.zeros(n_symbols, dtype=np.uint8)
        for t in range(n_symbols - 1, -1, -1):
            decoded[t] = prev_bit[t, state]
            state = int(prev_state[t, state])

        return decoded[: n_symbols - self.mem] if terminate else decoded

    # ------------------------------------------------------------------ info
    def __repr__(self) -> str:
        gens = ", ".join(f"0o{g:o}" for g in self.generators)
        return f"<ConvolutionalCode rate 1/{self.n_out}, K={self.K}, g=({gens})>"
