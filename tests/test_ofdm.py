import numpy as np
import pytest

from pycomm.channel import multipath
from pycomm.modulation import QPSK
from pycomm.ofdm import OFDM


def _make_symbols(ofdm, rng, n_frames=6):
    n = ofdm.n_data * n_frames
    return QPSK.modulate(rng.integers(0, 2, 2 * n, dtype=np.uint8))


def test_geometry():
    ofdm = OFDM(n_fft=64, n_cp=16, pilot_spacing=8)
    assert ofdm.frame_len == 80
    assert ofdm.n_data == 64 - 1 - 1 - ofdm.pilot_idx.size
    assert np.all(ofdm.pilot_idx != 0)


def test_noiseless_loopback_with_ideal_csi():
    ofdm = OFDM()
    rng = np.random.default_rng(0)
    symbols = _make_symbols(ofdm, rng)

    tx = ofdm.modulate(symbols)
    rx = ofdm.demodulate(tx, ideal_csi=ofdm.channel_frequency_response([1.0]))

    np.testing.assert_allclose(rx, symbols, atol=1e-10)


def test_multipath_is_equalised_by_pilot_estimation():
    ofdm = OFDM()
    rng = np.random.default_rng(1)
    symbols = _make_symbols(ofdm, rng)

    taps = np.array([1.0, 0.5j, 0.3]) / np.sqrt(1.34)
    tx = ofdm.modulate(symbols)
    received = multipath(tx, taps, snr_db=24.0, rng=rng)

    n_frames = symbols.size // ofdm.n_data
    received = received[: n_frames * ofdm.frame_len]

    equalised = ofdm.demodulate(received)
    decoded = QPSK.demodulate(equalised)

    reference = QPSK.demodulate(symbols)
    assert np.mean(decoded != reference) < 1e-2


def test_pilot_estimation_is_worse_than_ideal_csi():
    ofdm = OFDM()
    rng = np.random.default_rng(2)
    symbols = _make_symbols(ofdm, rng)

    taps = np.array([1.0, 0.7j]) / np.sqrt(1.49)
    tx = ofdm.modulate(symbols)
    received = multipath(tx, taps, snr_db=8.0, rng=rng)
    received = received[: (symbols.size // ofdm.n_data) * ofdm.frame_len]

    reference = QPSK.demodulate(symbols)
    ideal_csi = ofdm.channel_frequency_response(taps)
    ber_ideal = np.mean(
        QPSK.demodulate(ofdm.demodulate(received, ideal_csi=ideal_csi)) != reference
    )
    ber_estimated = np.mean(QPSK.demodulate(ofdm.demodulate(received)) != reference)

    assert ber_estimated >= ber_ideal


def test_rejects_partial_frames():
    ofdm = OFDM()
    with pytest.raises(ValueError):
        ofdm.demodulate(np.zeros(ofdm.frame_len - 1, dtype=complex))


def test_mmse_requires_a_noise_variance():
    ofdm = OFDM()
    with pytest.raises(ValueError):
        ofdm.demodulate(np.zeros(ofdm.frame_len, dtype=complex), method="mmse")


def test_dft_denoising_improves_high_snr_ber():
    """Keeping only CP-length taps of the impulse response removes most noise."""
    ofdm = OFDM()
    rng = np.random.default_rng(7)
    symbols = _make_symbols(ofdm, rng, n_frames=12)

    taps = np.array([1.0, 0.6j, 0.35]) / np.sqrt(1.48)
    tx = ofdm.modulate(symbols)
    received = multipath(tx, taps, snr_db=16.0, rng=rng)
    received = received[: (symbols.size // ofdm.n_data) * ofdm.frame_len]

    reference = QPSK.demodulate(symbols)
    ber_ls = np.mean(QPSK.demodulate(ofdm.demodulate(received)) != reference)
    ber_dft = np.mean(
        QPSK.demodulate(ofdm.demodulate(received, method="dft")) != reference
    )
    assert ber_dft <= ber_ls


def test_mmse_lowers_symbol_mse_but_not_hard_decisions():
    """MMSE shrinks symbols toward zero: lower MSE, same QPSK decisions."""
    ofdm = OFDM()
    rng = np.random.default_rng(8)
    symbols = _make_symbols(ofdm, rng, n_frames=8)

    taps = np.array([1.0, 0.7j]) / np.sqrt(1.49)
    tx = ofdm.modulate(symbols)
    snr_db = 6.0
    received = multipath(tx, taps, snr_db=snr_db, rng=rng)
    received = received[: (symbols.size // ofdm.n_data) * ofdm.frame_len]

    noise_var = ofdm.n_fft / 10 ** (snr_db / 10)
    zf = ofdm.demodulate(received)
    mmse = ofdm.demodulate(received, method="mmse", noise_var=noise_var)

    mse_zf = np.mean(np.abs(zf - symbols) ** 2)
    mse_mmse = np.mean(np.abs(mmse - symbols) ** 2)
    assert mse_mmse < mse_zf

    # a positive real scaling cannot move a QPSK symbol across a quadrant
    np.testing.assert_array_equal(
        QPSK.demodulate(zf), QPSK.demodulate(mmse)
    )
