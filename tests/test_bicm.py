import numpy as np
import pytest

from pycomm import awgn, ber
from pycomm.fec import ConvolutionalCode
from pycomm.modulation import QAM16


@pytest.mark.parametrize("scheme", [QAM16], ids=lambda s: s.name)
def test_soft_demodulation_sign_convention(scheme):
    """LLRs are positive for bit 1 (the package-wide convention)."""
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, scheme.k * 2000, dtype=np.uint8)
    symbols = scheme.modulate(bits)

    llr = scheme.soft_demodulate(symbols, n0=0.1)
    assert np.all(llr[bits == 1] > 0)
    assert np.all(llr[bits == 0] < 0)


def test_soft_demodulation_length_and_confidence_scaling():
    scheme = QAM16
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, scheme.k * 500, dtype=np.uint8)
    symbols = scheme.modulate(bits)

    confident = scheme.soft_demodulate(symbols, n0=0.1)
    doubtful = scheme.soft_demodulate(symbols, n0=1.0)
    assert confident.size == bits.size
    # more noise must lower the confidence, i.e. shrink the LLR magnitudes
    assert np.mean(np.abs(confident)) > np.mean(np.abs(doubtful))


def test_bicm_beats_uncoded_qam():
    """Conv-coded 16-QAM with LLR decoding against uncoded at the same Eb/N0."""
    rng = np.random.default_rng(4)
    code = ConvolutionalCode()
    ebn0_db = 6.0
    n_bits = 12_000

    coded_errors = uncoded_errors = total = 0
    for _ in range(3):
        bits = rng.integers(0, 2, n_bits, dtype=np.uint8)

        # coded path: rate 1/2, so 4 bits/symbol * 1/2 = 2 info bits per symbol
        encoded = code.encode(bits)
        pad = (-encoded.size) % QAM16.k
        padded = np.concatenate([encoded, np.zeros(pad, dtype=np.uint8)])
        symbols = QAM16.modulate(padded)
        received = awgn(symbols, ebn0_db=ebn0_db, k=QAM16.k * 0.5, rng=rng)
        n0 = 1.0 / (QAM16.k * 0.5 * 10 ** (ebn0_db / 10))
        llr = QAM16.soft_demodulate(received, n0=n0)[: encoded.size]
        decoded = code.decode(llr, mode="llr")
        coded_errors += int(np.sum(decoded != bits))

        # uncoded path
        symbols_u = QAM16.modulate(bits)
        received_u = awgn(symbols_u, ebn0_db=ebn0_db, k=QAM16.k, rng=rng)
        uncoded_errors += int(np.sum(QAM16.demodulate(received_u) != bits))
        total += n_bits

    coded = coded_errors / total
    uncoded = uncoded_errors / total
    assert coded < uncoded / 10, (coded, uncoded)
