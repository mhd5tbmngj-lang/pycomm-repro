import numpy as np
import pytest

from pycomm.fec import BCHCode, UncorrectableError


@pytest.mark.parametrize(
    "m,t,n,k",
    [
        (3, 1, 7, 4),
        (4, 2, 15, 7),
        (4, 3, 15, 5),
        (5, 3, 31, 16),
    ],
)
def test_parameters_match_the_textbook(m, t, n, k):
    code = BCHCode(m, t)
    assert (code.n, code.k) == (n, k)


def test_generator_for_the_hamming_code():
    # (7, 4) is the Hamming code with g(x) = x^3 + x + 1
    code = BCHCode(3, 1)
    assert bin(code.generator) == bin(0b1011)


@pytest.mark.parametrize("m,t", [(3, 1), (4, 2), (4, 3), (5, 3), (8, 4)])
def test_corrects_up_to_t_errors(m, t):
    code = BCHCode(m, t)
    rng = np.random.default_rng(m * 10 + t)

    for _ in range(60):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        codeword = code.encode(message)

        n_errors = int(rng.integers(0, t + 1))
        positions = rng.choice(code.n, n_errors, replace=False)
        received = codeword.copy()
        received[positions] ^= 1

        np.testing.assert_array_equal(code.decode(received), message)


def test_uncorrectable_pattern_raises_or_misdecodes():
    """Beyond the correction radius decoding must not silently claim success."""
    code = BCHCode(4, 2)
    rng = np.random.default_rng(99)

    raised = 0
    for _ in range(200):
        message = rng.integers(0, 2, code.k, dtype=np.uint8)
        codeword = code.encode(message)
        positions = rng.choice(code.n, code.t + 2, replace=False)
        received = codeword.copy()
        received[positions] ^= 1
        try:
            code.decode(received)
        except UncorrectableError:
            raised += 1
    assert raised > 0


def test_rejects_wrong_lengths():
    code = BCHCode(4, 2)
    with pytest.raises(ValueError):
        code.encode(np.zeros(code.k + 1, dtype=np.uint8))
    with pytest.raises(ValueError):
        code.decode(np.zeros(code.n - 1, dtype=np.uint8))
