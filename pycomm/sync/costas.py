"""Decision-directed Costas loop for BPSK and QPSK.

The loop is a standard second-order PLL.  For BPSK the phase detector uses the
signed in-phase component as the decision; for QPSK it uses the sign of both
components (the constellation is the pi/4-shifted square used elsewhere in
this package, so the hard decision is simply ``sign(I) + j*sign(Q)``).

The loop filter constants follow the usual critically-damped design
(``damping = 1/sqrt(2)`` gives the fastest settling without overshoot):

    theta = Bn / (zeta + 1/(4 zeta))
    alpha = 4 zeta theta / (1 + 2 zeta theta + theta^2)
    beta  = 4 theta^2   / (1 + 2 zeta theta + theta^2)

where ``Bn`` is the normalised loop bandwidth in cycles per symbol.
"""

from __future__ import annotations

import numpy as np


def _loop_constants(loop_bw: float, damping: float) -> tuple[float, float]:
    theta = loop_bw / (damping + 0.25 / damping)
    denom = 1.0 + 2.0 * damping * theta + theta**2
    alpha = 4.0 * damping * theta / denom
    beta = 4.0 * theta**2 / denom
    return alpha, beta


def costas_loop(symbols, order: int = 2, loop_bw: float = 0.01,
                damping: float = 0.707, phase0: float = 0.0):
    """Remove carrier phase/frequency offset.

    Parameters
    ----------
    symbols : complex array, one sample per symbol
    order : 1 for BPSK, 2 for QPSK
    loop_bw : normalised loop bandwidth (cycles/symbol); 0.01 is a good start
    phase0 : initial NCO phase (radians)

    Returns
    -------
    corrected : complex array
    phase : array of the estimated carrier phase, one entry per symbol
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 (BPSK) or 2 (QPSK)")

    symbols = np.asarray(symbols, dtype=complex).ravel()
    alpha, beta = _loop_constants(loop_bw, damping)

    phase = float(phase0)
    freq = 0.0
    corrected = np.empty_like(symbols)
    phase_trace = np.empty(symbols.size)

    for k, sample in enumerate(symbols):
        rotated = sample * np.exp(-1j * phase)

        if order == 1:
            decision = 1.0 if rotated.real >= 0 else -1.0
        else:
            decision = complex(
                1.0 if rotated.real >= 0 else -1.0,
                1.0 if rotated.imag >= 0 else -1.0,
            )

        error = np.imag(rotated * np.conj(decision))
        freq += beta * error
        phase = (phase + freq + alpha * error) % (2.0 * np.pi)

        corrected[k] = rotated
        phase_trace[k] = phase

    return corrected, phase_trace


def apply_phase(symbols, phase):
    """De-rotate ``symbols`` by a known phase trajectory."""
    return np.asarray(symbols, dtype=complex).ravel() * np.exp(
        -1j * np.asarray(phase, dtype=float).ravel()
    )
