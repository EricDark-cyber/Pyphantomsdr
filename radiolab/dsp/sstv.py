"""Ancien module SSTV — le decodeur reel (VIS complet : leader 1900 Hz, parite paire, bit
d'arret 1200 Hz, puis reconstruction d'image ligne par ligne) est dans pictures.py.

Ce fichier ne fait plus que reexporter une enveloppe compatible (fs=8000, process -> liste),
avec les BONS codes VIS de la norme (l'ancien stub avait des codes faux : 0x02, 0x20...).
"""
from .pictures import SSTVDecoder as _SSTVDecoder, SSTV_MODES, SSTV_BY_VIS, ycc_to_rgb, write_png

VIS_CODES = {m["vis"]: m["name"] for m in SSTV_MODES}   # codes VIS conformes a la norme


class SSTVDecoder:
    """Enveloppe compatible : SSTVDecoder(fs=8000), process(audio) -> liste de messages."""

    def __init__(self, fs=8000.0):
        self.fs = float(fs)
        self.messages = []
        self.vis_codes = VIS_CODES

        def _emit(s):
            self.messages.append(s)
            if len(self.messages) > 200:
                del self.messages[:-200]

        self._dec = _SSTVDecoder(self.fs, emit=_emit)

    def process(self, audio):
        self._dec.process(audio)
        return list(self.messages)

    def status(self):
        return self._dec.status()

    def take_rows(self):
        return self._dec.take_rows()
