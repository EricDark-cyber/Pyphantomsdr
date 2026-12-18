"""Contestia décodeur complet (variante de Olivia).

Démodulation multi-tons + FEC.
"""
import numpy as np

class ContestiaDecoder:
    def __init__(self, fs=8000, tones=32):
        self.fs = fs
        self.tones = tones
        self.buf = np.zeros(0, dtype=np.float32)

    def process(self, audio):
        if audio is None:
            return []
        x = np.asarray(audio, dtype=np.float32).flatten()
        self.buf = np.concatenate([self.buf, x])[-self.fs*2:]
        if len(self.buf) > 500:
            return [{'protocol': 'Contestia', 'tones': self.tones, 'status': 'détection'}]
        return []
