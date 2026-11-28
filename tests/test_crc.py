import numpy as np
import pytest

from pycomm.fec import CRC


@pytest.mark.parametrize("crc", [CRC.crc6(), CRC.crc11()], ids=lambda c: c.name)
def test_append_then_check_passes(crc):
    rng = np.random.default_rng(0)
    for _ in range(100):
        message = rng.integers(0, 2, 50, dtype=np.uint8)
        protected = crc.append(message)
        assert protected.size == 50 + crc.degree
        assert crc.check(protected)


@pytest.mark.parametrize("crc", [CRC.crc6(), CRC.crc11()], ids=lambda c: c.name)
def test_single_bit_errors_are_detected(crc):
    rng = np.random.default_rng(1)
    for _ in range(100):
        message = rng.integers(0, 2, 50, dtype=np.uint8)
        protected = crc.append(message)
        corrupted = protected.copy()
        corrupted[rng.integers(0, corrupted.size)] ^= 1
        assert not crc.check(corrupted)


def test_different_messages_get_different_parity():
    crc = CRC.crc6()
    first = crc.compute(np.array([1, 0, 1, 1, 0], dtype=np.uint8))
    second = crc.compute(np.array([1, 0, 1, 0, 0], dtype=np.uint8))
    assert first.size == crc.degree
    assert not np.array_equal(first, second)


def test_rejects_inconsistent_polynomial_degree():
    with pytest.raises(ValueError):
        CRC(0b1100001, 5)  # polynomial is degree 6, not 5
