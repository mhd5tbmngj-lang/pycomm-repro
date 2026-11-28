import numpy as np
import pytest

from pycomm import get_modulation
from pycomm.modulation import BPSK, QAM16, QAM64, QAM256, QPSK


@pytest.mark.parametrize("scheme", [BPSK, QPSK, QAM16, QAM64, QAM256])
def test_roundtrip_is_lossless(scheme):
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, scheme.k * 2000, dtype=np.uint8)
    symbols = scheme.modulate(bits)
    assert symbols.size == bits.size // scheme.k
    np.testing.assert_array_equal(scheme.demodulate(symbols), bits)


@pytest.mark.parametrize("scheme", [BPSK, QPSK, QAM16, QAM64, QAM256])
def test_unit_average_energy(scheme):
    assert scheme.avg_energy == pytest.approx(1.0)
    assert scheme.order == 1 << scheme.k


@pytest.mark.parametrize("scheme", [QPSK, QAM16, QAM64, QAM256])
def test_gray_labelling(scheme):
    """The nearest neighbour of any point must differ in exactly one bit."""
    points = scheme.points
    dist = np.abs(points[:, None] - points[None, :])
    np.fill_diagonal(dist, np.inf)
    for i in range(scheme.order):
        nearest = int(dist[i].argmin())
        hamming = int(np.sum(scheme.bits_table[i] != scheme.bits_table[nearest]))
        assert hamming == 1, f"{scheme.name}: point {i} -> {nearest} flips {hamming} bits"


def test_min_distance_matches_energy():
    # 16-QAM with unit average energy has d_min = sqrt(2/5)
    assert QAM16.min_distance() == pytest.approx(np.sqrt(2 / 5), rel=1e-6)


def test_lookup_by_name():
    assert get_modulation("BPSK") is BPSK
    assert get_modulation("16-qam") is QAM16
    assert get_modulation("QPSK") is QPSK
    with pytest.raises(ValueError):
        get_modulation("1024-QAM")


def test_rejects_incomplete_symbol():
    with pytest.raises(ValueError):
        QAM16.modulate(np.zeros(5, dtype=np.uint8))
