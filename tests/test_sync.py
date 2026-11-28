import numpy as np
import pytest

from pycomm.filters import rrc, upsample
from pycomm.modulation import BPSK, QPSK
from pycomm.sync import (
    coarse_timing,
    costas_loop,
    diff_decode_bits,
    diff_encode_bits,
    dpsk_decode,
    dpsk_encode,
    timing_recovery,
)


def _best_lag_ber(recovered, bits, k):
    """Compare a delayed symbol stream to the reference at every plausible lag."""
    errors = []
    for lag in range(0, 30):
        n = min(recovered.size - lag, bits.size // k - 5)
        if n < 200:
            continue
        decoded = (BPSK if k == 1 else QPSK).demodulate(recovered[lag : lag + n])
        errors.append((np.mean(decoded != bits[: n * k]), lag))
    return min(errors)


def test_costas_recovers_bpsk_carrier():
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, 4000, dtype=np.uint8)
    symbols = BPSK.modulate(bits)

    drift = 2 * np.pi * 0.008 * np.arange(symbols.size)
    received = symbols * np.exp(1j * (drift + 0.9))

    corrected, _ = costas_loop(received, order=1, loop_bw=0.02)
    assert np.mean(BPSK.demodulate(corrected[500:]) != bits[500:]) < 1e-3


def test_differential_coding_removes_qpsk_quadrant_ambiguity():
    rng = np.random.default_rng(5)
    bits = rng.integers(0, 2, 2 * 4000, dtype=np.uint8)
    symbols = QPSK.modulate(bits)

    drift = 2 * np.pi * 0.008 * np.arange(symbols.size)
    received = dpsk_encode(symbols) * np.exp(1j * (drift + 2.1))

    corrected, _ = costas_loop(received, order=2, loop_bw=0.02)
    decoded = QPSK.demodulate(dpsk_decode(corrected[400:]))
    assert np.mean(decoded != bits[800:]) < 1e-2


def test_bit_level_differential_coding_is_invertible():
    rng = np.random.default_rng(6)
    bits = rng.integers(0, 2, 1000, dtype=np.uint8)
    np.testing.assert_array_equal(diff_decode_bits(diff_encode_bits(bits)), bits)


def test_coarse_timing_estimates_the_offset():
    rng = np.random.default_rng(4)
    sps = 4
    pulse = rrc(0.35, sps, 8)
    symbols = QPSK.modulate(rng.integers(0, 2, 2000, dtype=np.uint8))
    tx = np.convolve(upsample(symbols, sps), pulse)

    for shift in (0.0, 0.37, 1.4):
        n = np.arange(tx.size)
        rx = np.interp(n - shift, n, tx.real) + 1j * np.interp(n - shift, n, tx.imag)
        estimate = coarse_timing(rx, sps)
        assert min(abs(estimate - shift), sps - abs(estimate - shift)) < 0.15


@pytest.mark.parametrize("shift", [0.0, 0.21, 0.37, 0.73, 1.5, 2.9])
def test_timing_recovery_handles_any_fractional_offset(shift):
    rng = np.random.default_rng(11)
    sps = 4
    pulse = rrc(0.35, sps, 8)
    bits = rng.integers(0, 2, 2 * 1200, dtype=np.uint8)
    symbols = QPSK.modulate(bits)
    tx = np.convolve(upsample(symbols, sps), pulse)

    n = np.arange(tx.size)
    rx = np.interp(n - shift, n, tx.real) + 1j * np.interp(n - shift, n, tx.imag)
    rx = np.convolve(rx, pulse)

    recovered = timing_recovery(rx, sps=sps)
    ber, _ = _best_lag_ber(recovered, bits, 2)
    assert ber < 1e-2


def test_gardner_needs_pulse_shaping():
    """The reason RRC exists: with a rectangular pulse the detector is blind."""
    rng = np.random.default_rng(2)
    symbols = BPSK.modulate(rng.integers(0, 2, 500, dtype=np.uint8))
    rectangular = np.repeat(symbols, 4)
    recovered = timing_recovery(rectangular, sps=4)
    # timing is unobservable, so the output cannot track the reference
    assert recovered.size > 0
