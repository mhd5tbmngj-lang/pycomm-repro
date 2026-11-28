import numpy as np
import pytest

from pycomm import awgn
from pycomm.fec import LDPC
from pycomm.modulation import BPSK


@pytest.fixture(scope="module")
def code():
    return LDPC.regular(204, dv=3, dc=6, rng=1)


def test_construction_is_regular(code):
    assert code.n == 204 and code.k == 102
    assert code.rate == pytest.approx(0.5)
    np.testing.assert_array_equal(code.H.sum(axis=0), 3)
    np.testing.assert_array_equal(code.H.sum(axis=1), 6)


def test_encoding_satisfies_every_check(code):
    rng = np.random.default_rng(0)
    for _ in range(20):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        codeword = code.encode(message)
        assert not code.syndrome(codeword).any()
        np.testing.assert_array_equal(code.extract_message(codeword), message)


def test_soft_decoding_is_exact_without_noise(code):
    rng = np.random.default_rng(1)
    for _ in range(10):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        codeword = code.encode(message)
        llr = np.where(codeword == 1, 10.0, -10.0)
        decoded = code.decode(llr)
        np.testing.assert_array_equal(code.extract_message(decoded), message)


def test_soft_decoding_corrects_errors(code):
    rng = np.random.default_rng(2)
    ideal = 0.0
    for _ in range(60):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        codeword = code.encode(message)
        received = BPSK.modulate(codeword)
        ebn0_db = 3.0
        n0 = 1.0 / (code.rate * 10 ** (ebn0_db / 10))
        noisy = awgn(received, ebn0_db=ebn0_db, k=code.rate, rng=rng)
        decoded = code.decode(4.0 * noisy.real / n0)
        ideal += np.mean(code.extract_message(decoded) != message)
    assert ideal / 60 < 5e-3


def test_hard_decoder_recovers_a_few_flips(code):
    rng = np.random.default_rng(3)
    recovered = 0
    for _ in range(10):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        codeword = code.encode(message)
        corrupted = codeword.copy()
        positions = rng.choice(code.n, 2, replace=False)
        corrupted[positions] ^= 1
        recovered += int(np.array_equal(code.decode_hard(corrupted), codeword))
    assert recovered >= 7


def test_rejects_bad_dimensions():
    with pytest.raises(ValueError):
        LDPC(np.zeros((4, 4), dtype=np.uint8))
    code = LDPC.regular(204, 3, 6, rng=1)
    with pytest.raises(ValueError):
        code.encode(np.zeros(code.k + 1, dtype=np.uint8))
    with pytest.raises(ValueError):
        code.decode(np.zeros(code.n - 1))
