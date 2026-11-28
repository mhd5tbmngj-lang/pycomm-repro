import numpy as np
import pytest

from pycomm import awgn
from pycomm.fec import ConvolutionalCode
from pycomm.modulation import BPSK


def test_trellis_matches_the_textbook():
    cc = ConvolutionalCode()
    assert cc.n_out == 2 and cc.K == 3
    # state 0 (00) + bit 1 -> register 001 -> both generators produce parity 1
    np.testing.assert_array_equal(cc.outputs[0, 1], [1, 1])
    np.testing.assert_array_equal(cc.outputs[0, 0], [0, 0])


def test_noiseless_roundtrip_both_modes():
    rng = np.random.default_rng(0)
    cc = ConvolutionalCode()
    bits = rng.integers(0, 2, 400, dtype=np.uint8)
    coded = cc.encode(bits)

    np.testing.assert_array_equal(cc.decode(coded, mode="hard"), bits)
    np.testing.assert_array_equal(cc.decode(BPSK.modulate(coded), mode="soft"), bits)


def test_termination_appends_two_tail_bits():
    cc = ConvolutionalCode()
    bits = np.ones(10, dtype=np.uint8)
    assert cc.encode(bits).size == (10 + cc.mem) * cc.n_out


def test_soft_beats_hard():
    """Soft decision should win by roughly 2 dB; check the BER gap directly."""
    cc = ConvolutionalCode()
    rng = np.random.default_rng(7)
    ebn0_db = 4.0
    sigma = np.sqrt(1.0 / (2.0 * 0.5 * 10 ** (ebn0_db / 10)))

    hard_errors = soft_errors = total = 0
    for _ in range(30):
        bits = rng.integers(0, 2, 600, dtype=np.uint8)
        coded = cc.encode(bits)
        received = awgn(BPSK.modulate(coded), ebn0_db=ebn0_db, k=1 / 2, rng=rng)

        hard_errors += int(np.sum(cc.decode(BPSK.demodulate(received), "hard") != bits))
        soft_errors += int(np.sum(cc.decode(received, "soft") != bits))
        total += bits.size

    assert soft_errors < hard_errors, (soft_errors, hard_errors, total)


def test_rejects_unknown_mode():
    cc = ConvolutionalCode()
    with pytest.raises(ValueError):
        cc.decode(np.zeros(4, dtype=np.uint8), mode="turbo")
