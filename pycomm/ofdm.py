"""A minimal OFDM link with comb pilots and LS channel estimation.

This is what makes the "multipath" part of the project honest: a frequency
selective channel turns into a per-subcarrier scalar, the pilots give an LS
estimate of that scalar, and zero-forcing recovers the data.  The receiver can
also be given the true CSI, so the cost of channel estimation can be measured
directly against the ideal case.
"""

from __future__ import annotations

import numpy as np


class OFDM:
    def __init__(self, n_fft: int = 64, n_cp: int = 16, pilot_spacing: int = 4,
                 pilot_symbol: complex = 1.0 + 0j):
        if n_fft % pilot_spacing:
            raise ValueError("pilot_spacing must divide n_fft")
        if n_cp >= n_fft:
            raise ValueError("cyclic prefix must be shorter than the FFT")

        self.n_fft = n_fft
        self.n_cp = n_cp
        self.pilot_symbol = complex(pilot_symbol)

        pilots = np.arange(pilot_spacing // 2, n_fft, pilot_spacing)
        self.pilot_idx = pilots[pilots != n_fft // 2]

        used = np.ones(n_fft, dtype=bool)
        used[0] = False            # DC
        used[n_fft // 2] = False   # Nyquist
        used[self.pilot_idx] = False
        self.data_idx = np.nonzero(used)[0]
        self.n_data = self.data_idx.size

        self.frame_len = n_fft + n_cp
        # numpy's ifft carries a 1/n_fft factor, so a raw IFFT frame has
        # time-domain power 1/n_fft.  Scaling by sqrt(n_fft) gives unit average
        # power, which makes ``snr_db`` in the channel models mean exactly the
        # per-subcarrier SNR (Parseval).
        self.tx_scale = np.sqrt(n_fft)

    # ------------------------------------------------------------ modulation
    def modulate(self, data_symbols) -> np.ndarray:
        data_symbols = np.asarray(data_symbols, dtype=complex).ravel()
        if data_symbols.size % self.n_data:
            raise ValueError(
                f"{data_symbols.size} symbols is not a multiple of "
                f"{self.n_data} data subcarriers"
            )

        n_frames = data_symbols.size // self.n_data
        out = np.empty(n_frames * self.frame_len, dtype=complex)

        for f in range(n_frames):
            freq = np.zeros(self.n_fft, dtype=complex)
            freq[self.data_idx] = data_symbols[f * self.n_data : (f + 1) * self.n_data]
            freq[self.pilot_idx] = self.pilot_symbol
            time = self.tx_scale * np.fft.ifft(freq)
            frame = np.concatenate([time[-self.n_cp :], time])
            out[f * self.frame_len : (f + 1) * self.frame_len] = frame

        return out

    # ---------------------------------------------------------- demodulation
    def channel_frequency_response(self, taps) -> np.ndarray:
        """Per-subcarrier gain for a static multipath channel.

        Includes the transmit scaling, so the result can be handed straight to
        ``demodulate(ideal_csi=...)``.
        """
        return self.tx_scale * np.fft.fft(np.asarray(taps, dtype=complex), self.n_fft)

    def demodulate(self, received, ideal_csi=None, method: str = "ls",
                   noise_var: float | None = None, dft_taps: int | None = None) -> np.ndarray:
        """Equalise and return the data symbols.

        Parameters
        ----------
        ideal_csi : array, optional
            The true ``H[k]``.  Short-circuits estimation and is used as the
            reference when measuring the cost of channel estimation.
        method : {'ls', 'dft', 'mmse'}
            ``ls``   pilots + linear interpolation, zero-forcing equaliser
            ``dft``  same estimate, then transform-domain denoising: keep only
                     the first ``dft_taps`` (default: the cyclic prefix length)
                     taps of the channel impulse response
            ``mmse`` pilots + interpolation, MMSE equaliser; requires
                     ``noise_var`` (per-subcarrier noise power, i.e. the FFT
                     bin variance ``n_fft * N0``)
        """
        if method not in ("ls", "dft", "mmse"):
            raise ValueError("method must be 'ls', 'dft' or 'mmse'")
        if method == "mmse" and noise_var is None:
            raise ValueError("MMSE equalisation needs noise_var")

        received = np.asarray(received, dtype=complex).ravel()
        if received.size % self.frame_len:
            raise ValueError("received signal does not contain whole OFDM frames")

        n_frames = received.size // self.frame_len
        out = np.empty(n_frames * self.n_data, dtype=complex)
        all_idx = np.arange(self.n_fft)
        cutoff = self.n_cp if dft_taps is None else int(dft_taps)

        for f in range(n_frames):
            frame = received[f * self.frame_len : (f + 1) * self.frame_len]
            freq = np.fft.fft(frame[self.n_cp :])

            if ideal_csi is None:
                h_pilots = freq[self.pilot_idx] / self.pilot_symbol
                h_est = np.interp(all_idx, self.pilot_idx, h_pilots.real) + 1j * np.interp(
                    all_idx, self.pilot_idx, h_pilots.imag
                )
                if method == "dft":
                    impulse = np.fft.ifft(h_est)
                    impulse[cutoff:] = 0.0
                    h_est = np.fft.fft(impulse)
            else:
                h_est = np.asarray(ideal_csi, dtype=complex)

            if method == "mmse":
                weights = np.conj(h_est) / (np.abs(h_est) ** 2 + noise_var)
                equalised = freq * weights
            else:
                h_safe = np.where(np.abs(h_est) < 1e-12, 1e-12, h_est)
                equalised = freq / h_safe

            out[f * self.n_data : (f + 1) * self.n_data] = equalised[self.data_idx]

        return out

    def __repr__(self) -> str:
        return (
            f"<OFDM n_fft={self.n_fft}, cp={self.n_cp}, "
            f"data={self.n_data}, pilots={self.pilot_idx.size}>"
        )
