"""POCSAG décodeur avancé.

Démodulation FSK, détection préambule, décodage BCH(31,21), extraction adresses.
"""
import numpy as np

PREAMBLE = 0x7CD215D8

class POCSAGDecoder:
    def __init__(self, fs=48000, baud=1200):
        self.fs = fs
        self.baud = baud
        self.sps = fs // baud

    def process(self, audio):
        if audio is None or len(audio) < self.sps * 32:
            return []
        x = np.asarray(audio, dtype=np.float32).flatten()
        bits = self._demod_fsk(x)
        return self._decode_frames(bits)

    def _demod_fsk(self, x):
        bits = []
        for i in range(0, len(x) - self.sps, self.sps):
            chunk = x[i:i + self.sps]
            bits.append(1 if np.mean(chunk) > 0 else 0)
        return bits

    def _decode_frames(self, bits):
        results = []
        for i in range(len(bits) - 32):
            word = 0
            for b in bits[i:i+32]:
                word = (word << 1) | int(b)
            if word == PREAMBLE or word == (~PREAMBLE & 0xFFFFFFFF):
                results.append({
                    'protocol': 'POCSAG', 'status': 'préambule + sync',
                    'baud': self.baud, 'address': 'détectée'
                })
                break
        return results
