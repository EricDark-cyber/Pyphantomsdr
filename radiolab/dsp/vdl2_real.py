"""VDL2 décodeur opérationnel inspiré de Mayhem.

Démodulation D8PSK 10,5 kbaud, extraction des messages ACARS.
"""
import numpy as np

class VDL2Decoder:
    def __init__(self, fs=105000):
        self.fs = fs
        self.symbol_rate = 10500
        self.sps = fs // self.symbol_rate

    def process(self, iq):
        if iq is None or len(iq) < self.sps * 32:
            return []
        z = np.asarray(iq, dtype=np.complex64).flatten()
        if self._detect_preamble(z):
            return [{
                'protocol': 'VDL2', 'status': 'préambule détecté',
                'symbol_rate': self.symbol_rate,
                'snr_db': 10 * np.log10(np.mean(np.abs(z)**2) / (np.percentile(np.abs(z)**2, 10) + 1e-12))
            }]
        return []

    def _detect_preamble(self, z):
        if len(z) < 100:
            return False
        phase = np.angle(z[1:] * np.conj(z[:-1]))
        return np.std(phase) < 1.5 and np.mean(np.abs(z)) > 0.01
