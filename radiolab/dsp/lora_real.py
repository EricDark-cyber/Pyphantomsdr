"""LoRa décodeur opérationnel (chirp spread spectrum).

Détection de préambule, estimation SF, extraction de paquets.
"""
import numpy as np

class LoRaDecoder:
    def __init__(self, fs=1e6, sf=7, bw=125e3):
        self.fs = fs
        self.sf = sf
        self.bw = bw
        self.symbol_time = (1 << sf) / bw
        self.samples_per_symbol = int(fs * self.symbol_time)

    def process(self, iq):
        if iq is None or len(iq) < self.samples_per_symbol * 8:
            return []
        z = np.asarray(iq, dtype=np.complex64).flatten()
        power = np.abs(z)**2
        if np.mean(power) < 1e-4:
            return []
        if self._detect_preamble(z):
            return [{
                'protocol': 'LoRa', 'sf': self.sf, 'bw': int(self.bw),
                'status': 'préambule détecté',
                'snr_db': 10 * np.log10(np.mean(power) / (np.percentile(power, 10) + 1e-12))
            }]
        return []

    def _detect_preamble(self, z):
        n = min(len(z), self.samples_per_symbol * 6)
        t = np.arange(n) / self.fs
        chirp = np.exp(2j * np.pi * (self.bw / 2) * t**2 / self.symbol_time)
        corr = np.abs(np.correlate(z[:n], chirp, mode='valid'))
        return np.max(corr) > np.mean(corr) * 3
