"""Channel models: AWGN, flat Rayleigh fading, static multipath."""

from __future__ import annotations

import numpy as np


def _as_rng(rng):
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _noise_power(ebn0_db=None, snr_db=None, k: int = 1) -> float:
    """Return N0 for unit-energy symbols (either Eb/N0 or Es/N0 given)."""
    if (ebn0_db is None) == (snr_db is None):
        raise ValueError("give exactly one of ebn0_db or snr_db")
    if snr_db is not None:
        return 1.0 / (10.0 ** (snr_db / 10.0))
    return 1.0 / (k * 10.0 ** (ebn0_db / 10.0))


def awgn(x, ebn0_db=None, snr_db=None, k: int = 1, rng=None) -> np.ndarray:
    """Add white Gaussian noise for unit-energy symbols.

    ``ebn0_db`` refers to energy per information bit; ``k`` is the number of
    bits carried by one symbol.  ``snr_db`` refers to Es/N0 directly.
    """
    x = np.asarray(x)
    n0 = _noise_power(ebn0_db, snr_db, k)
    sigma = np.sqrt(n0 / 2.0)
    generator = _as_rng(rng)

    if np.iscomplexobj(x):
        noise = sigma * (
            generator.standard_normal(x.shape) + 1j * generator.standard_normal(x.shape)
        )
    else:
        noise = sigma * generator.standard_normal(x.shape)
    return x + noise


def rayleigh_flat(
    x, ebn0_db: float, k: int = 1, block: int = 64, rng=None
):
    """Block-flat Rayleigh fading with AWGN.

    The complex gain is constant over ``block`` symbols (a common textbook
    approximation to slow fading).  Returns ``(y, h)`` so the caller can do
    coherent detection with known CSI, or compare against a pilot estimate.
    """
    x = np.asarray(x, dtype=complex).ravel()
    generator = _as_rng(rng)

    n_blocks = int(np.ceil(x.size / block))
    gains = (
        generator.standard_normal(n_blocks) + 1j * generator.standard_normal(n_blocks)
    ) / np.sqrt(2.0)
    h = np.repeat(gains, block)[: x.size]

    y = awgn(h * x, ebn0_db=ebn0_db, k=k, rng=generator)
    return y, h


def rayleigh_taps(n_taps: int = 4, decay: float = 0.6, rng=None) -> np.ndarray:
    """Random multipath power-delay profile with unit total energy."""
    generator = _as_rng(rng)
    if n_taps < 2:
        raise ValueError("need at least two taps for a multipath channel")
    powers = decay ** np.arange(n_taps)
    powers /= powers.sum()

    taps = np.sqrt(powers / 2.0) * (
        generator.standard_normal(n_taps) + 1j * generator.standard_normal(n_taps)
    )
    # normalise the realised profile, not just its expectation, so that every
    # simulated channel has exactly unit energy
    return taps / np.sqrt(np.sum(np.abs(taps) ** 2))


def multipath(x, taps, ebn0_db=None, snr_db=None, k: int = 1, rng=None):
    """Static multipath: linear convolution followed by AWGN."""
    x = np.asarray(x, dtype=complex).ravel()
    taps = np.asarray(taps, dtype=complex).ravel()
    filtered = np.convolve(x, taps)
    return awgn(filtered, ebn0_db=ebn0_db, snr_db=snr_db, k=k, rng=rng)
