"""pycomm-repro: a from-scratch digital communication physical layer.

Everything here is implemented on numpy alone -- there is deliberately no
dependency on ``komm``, ``scikit-dsp-comm`` or any other communications
library.  Those projects were read for reference and are used only as
external cross-checks, never at runtime.
"""

from .modulation import (
    BPSK,
    QPSK,
    QAM16,
    QAM64,
    QAM256,
    Modulation,
    get_modulation,
)
from .channel import awgn, rayleigh_flat, rayleigh_taps, multipath
from .metrics import ber, evm, db2lin, lin2db
from .ofdm import OFDM

__version__ = "0.1.0"

__all__ = [
    "BPSK",
    "QPSK",
    "QAM16",
    "QAM64",
    "QAM256",
    "Modulation",
    "get_modulation",
    "awgn",
    "rayleigh_flat",
    "rayleigh_taps",
    "multipath",
    "ber",
    "evm",
    "db2lin",
    "lin2db",
]
