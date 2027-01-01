"""Shim : la vraie fabrique de decodeurs HF est radiolab.dsp.hfdigi (source unique).

Tous les decodeurs (PSK/RTTY/CW/PACKET/AIS/ACARS/HFDL/NAVTEX/FAX/SSTV/WSPR/FT8/FT4/
GOLAY/HELL/DCF77/ALS162/FLEX/METEO433 via make_decoder + KINDS) viennent de radiolab.

Seul `Baseband` garde une surcouche de compatibilite pyphantom : l'ancienne signature
(fs, center, lo, hi) et l'attribut `.M` (le vrai Baseband de radiolab expose `.D`).
"""
from radiolab.dsp.hfdigi import *  # noqa: F401,F403
from radiolab.dsp.hfdigi import (KINDS, MORSE, VARICODE, Baseband as _RLBaseband,  # noqa: F401
                                 make_decoder)


class Baseband(_RLBaseband):
    """Compat pyphantom : Baseband(fs, center, lo=40.0, hi=60.0) avec alias .M = .D."""

    def __init__(self, fs, center, lo=40.0, hi=60.0):
        super().__init__(fs, center, lo, hi)      # lo -> cutoff, hi -> transition
        self.M = self.D
