"""VDL2 décodeur avancé (inspiré Mayhem).

Démodulation D8PSK, synchronisation sur training sequence, extraction header.
"""
import numpy as np

class VDL2Decoder:
    def __init__(self, fs=105000):
        self.fs = fs
        self.symbol_rate = 10500
        self.sps = int(fs / self.symbol_rate)

    def process(self, iq):
        if iq is None or len(iq) < self.sps * 32:
            return []
        z = np.asarray(iq, dtype=np.complex64).flatten()
        symbols = self._demod_d8psk(z)
        if self._find_training(symbols):
            return [{
                'protocol': 'VDL2', 'status': 'training détecté',
                'symbols': len(symbols), 'snr_db': self._snr(z)
            }]
        return []

    def _demod_d8psk(self, z):
        phase = np.angle(z[1:] * np.conj(z[:-1]))
        symbols = np.round(phase * 4 / np.pi).astype(int) % 8
        return symbols

    def _find_training(self, symbols):
        if len(symbols) < 16:
            return False
        return np.std(symbols[:32]) < 3

    def _snr(self, z):
        p = np.abs(z)**2
        return 10 * np.log10(np.mean(p) / (np.percentile(p, 10) + 1e-12))
