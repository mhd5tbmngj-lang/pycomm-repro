import numpy as np
import pytest

from pycomm import awgn
from pycomm.fec import CRC, PolarCode
from pycomm.modulation import BPSK


@pytest.fixture(scope="module")
def code():
    return PolarCode(128, 64)


def test_frozen_set_size(code):
    assert code.frozen.sum() == 64
    assert code.info_idx.size == 64
    assert code.rate == pytest.approx(0.5)


def test_encoding_respects_the_frozen_set(code):
    rng = np.random.default_rng(0)
    message = rng.integers(0, 2, code.k, dtype=np.uint8)
    codeword = code.encode(message)

    u = np.zeros(code.n, dtype=np.uint8)
    u[code.info_idx] = message
    np.testing.assert_array_equal(code._transform(u), codeword)
    assert codeword.shape == (code.n,)


def test_noiseless_sc_decoding(code):
    rng = np.random.default_rng(1)
    for _ in range(5):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        codeword = code.encode(message)
        llr = np.where(codeword == 1, 10.0, -10.0)
        np.testing.assert_array_equal(code.decode(llr), message)
        np.testing.assert_array_equal(code.decode_scl(llr, 4), message)


def test_scl_with_one_path_matches_sc(code):
    rng = np.random.default_rng(2)
    message = rng.integers(0, 2, code.k, dtype=np.uint8)
    codeword = code.encode(message)
    llr = np.where(codeword == 1, 2.0, -2.0)
    np.testing.assert_array_equal(code.decode_scl(llr, 1), code.decode(llr))


def test_scl_beats_sc_under_noise():
    code = PolarCode(128, 64)
    rng = np.random.default_rng(3)
    ebn0_db = 2.0
    n0 = 1.0 / (code.rate * 10 ** (ebn0_db / 10))

    sc_errors = scl_errors = total = 0
    for _ in range(20):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        codeword = code.encode(message)
        received = awgn(BPSK.modulate(codeword), ebn0_db=ebn0_db, k=code.rate, rng=rng)
        llr = 4.0 * received.real / n0

        sc_errors += int(np.sum(code.decode(llr) != message))
        scl_errors += int(np.sum(code.decode_scl(llr, 4) != message))
        total += message.size

    assert scl_errors < sc_errors, (scl_errors, sc_errors, total)


def test_bec_design_also_works():
    code = PolarCode(64, 32, design="bec", design_snr_db=1.0)
    assert code.frozen.sum() == 32
    rng = np.random.default_rng(4)
    message = rng.integers(0, 2, 32, dtype=np.uint8)
    codeword = code.encode(message)
    llr = np.where(codeword == 1, 10.0, -10.0)
    np.testing.assert_array_equal(code.decode(llr), message)


def test_validation():
    with pytest.raises(ValueError):
        PolarCode(100, 50)  # not a power of two
    with pytest.raises(ValueError):
        PolarCode(64, 65)
    code = PolarCode(64, 32)
    with pytest.raises(ValueError):
        code.encode(np.zeros(31, dtype=np.uint8))
    with pytest.raises(ValueError):
        code.decode(np.zeros(63))
    with pytest.raises(ValueError):
        code.decode_scl(np.zeros(64), list_size=0)


def test_crc_aided_scl_is_exact_without_noise():
    code = PolarCode(128, 64)
    crc = CRC.crc6()
    rng = np.random.default_rng(5)

    for _ in range(5):
        data = rng.integers(0, 2, code.k - crc.degree, dtype=np.uint8)
        payload = crc.append(data)
        codeword = code.encode(payload)
        llr = np.where(codeword == 1, 10.0, -10.0)

        decoded = code.decode_ca_scl(llr, crc, list_size=8)
        np.testing.assert_array_equal(decoded, payload)
        assert crc.check(decoded)


def test_crc_aided_scl_beats_plain_scl():
    """Same list size, same total block length; the CRC spends 6 data bits."""
    code = PolarCode(128, 64)
    crc = CRC.crc6()
    k_data = code.k - crc.degree
    rng = np.random.default_rng(3)
    ebn0_db = 1.0
    n0 = 1.0 / (code.rate * 10 ** (ebn0_db / 10))

    scl_errors = ca_errors = 0
    for _ in range(40):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        received = awgn(BPSK.modulate(code.encode(message)),
                        ebn0_db=ebn0_db, k=code.rate, rng=rng)
        scl_errors += int(np.sum(code.decode_scl(4.0 * received.real / n0, 8) != message))

        data = rng.integers(0, 2, k_data, dtype=np.uint8)
        payload = crc.append(data)
        received = awgn(BPSK.modulate(code.encode(payload)),
                        ebn0_db=ebn0_db, k=code.rate, rng=rng)
        decoded = code.decode_ca_scl(4.0 * received.real / n0, crc, list_size=8)
        ca_errors += int(np.sum(decoded[:k_data] != data))

    assert ca_errors < scl_errors, (ca_errors, scl_errors)
