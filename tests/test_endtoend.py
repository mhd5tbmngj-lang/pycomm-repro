import math

import numpy as np
import pytest

from pycomm import awgn
from pycomm.metrics import ber
from pycomm.modulation import BPSK, QAM16, QPSK


def _theory(name, ebn0):
    if name in ("BPSK", "QPSK"):
        return 0.5 * math.erfc(math.sqrt(ebn0))
    if name == "16-QAM":
        return 0.375 * math.erfc(math.sqrt(0.4 * ebn0))
    raise AssertionError(name)


@pytest.mark.parametrize("scheme", [BPSK, QPSK, QAM16], ids=lambda s: s.name)
def test_awgn_ber_tracks_theory(scheme):
    rng = np.random.default_rng(20)
    n_bits = 200_000

    for ebn0_db in (2.0, 4.0, 6.0):
        bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
        symbols = scheme.modulate(bits)
        received = awgn(symbols, ebn0_db=ebn0_db, k=scheme.k, rng=rng)
        measured = ber(bits, scheme.demodulate(received))

        expected = _theory(scheme.name, 10 ** (ebn0_db / 10))
        assert measured < 3.0 * expected + 1e-4, (scheme.name, ebn0_db, measured, expected)
        assert measured > 0.3 * expected - 1e-4, (scheme.name, ebn0_db, measured, expected)


def test_ber_helper_rejects_length_mismatch():
    with pytest.raises(ValueError):
        ber(np.zeros(4), np.zeros(5))
