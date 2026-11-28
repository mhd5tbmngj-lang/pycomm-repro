import numpy as np
import pytest

from pycomm.channel import awgn, multipath, rayleigh_flat, rayleigh_taps


def test_awgn_variance_follows_ebn0():
    x = np.ones(200_000, dtype=complex)
    k = 2
    ebn0_db = 6.0
    y = awgn(x, ebn0_db=ebn0_db, k=k, rng=1)

    n0 = 1.0 / (k * 10 ** (ebn0_db / 10))
    measured = np.mean(np.abs(y - x) ** 2)
    assert measured == pytest.approx(n0, rel=0.03)


def test_awgn_requires_exactly_one_noise_measure():
    x = np.ones(4, dtype=complex)
    for kwargs in ({}, {"ebn0_db": 1.0, "snr_db": 1.0}):
        with pytest.raises(ValueError):
            awgn(x, **kwargs)


def test_rayleigh_flat_is_piecewise_constant():
    x = np.ones(1000, dtype=complex)
    y, h = rayleigh_flat(x, ebn0_db=10.0, block=50, rng=2)
    assert y.shape == x.shape == h.shape
    assert np.allclose(h[:50], h[0])


def test_multipath_lengthens_the_signal():
    x = np.ones(20, dtype=complex)
    taps = np.array([1.0, 0.5]) / np.sqrt(1.25)
    y = multipath(x, taps, snr_db=40.0, rng=3)
    assert y.size == x.size + taps.size - 1


def test_rayleigh_taps_have_unit_energy():
    taps = rayleigh_taps(4, rng=4)
    assert taps.size == 4
    assert np.sum(np.abs(taps) ** 2) == pytest.approx(1.0, rel=1e-9)
