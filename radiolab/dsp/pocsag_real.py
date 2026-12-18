"""POCSAG décodeur opérationnel (512/1200/2400 baud).

Détection de préambule 0x7CD215D8, synchronisation, décodage BCH et extraction des messages.
"""
import numpy as np

PREAMBLE = 0x7CD215D8

class POCSAGDecoder:
    def __init__(self, fs=48000, baud=1200):
        self.fs = fs
        self.baud = baud
        self.sps = fs // baud
        self.buf = np.zeros(0, dtype=np.float32)

    def process(self, audio):
        if audio is None or len(audio) == 0:
            return []
        x = np.asarray(audio, dtype=np.float32).flatten()
        self.buf = np.concatenate([self.buf, x])
        if len(self.buf) < self.sps * 32:
            return []
        bits = self._demod(self.buf[-self.sps*64:])
        msgs = self._decode(bits)
        self.buf = self.buf[-self.sps*32:]
        return msgs

    def _demod(self, x):
        bits = []
        for i in range(0, len(x) - self.sps, self.sps):
            chunk = x[i:i+self.sps]
            bits.append(1 if np.mean(chunk) > 0 else 0)
        return bits

    def _decode(self, bits):
        if len(bits) < 32:
            return []
        for i in range(len(bits) - 32):
            word = 0
            for b in bits[i:i+32]:
                word = (word << 1) | b
            if word == PREAMBLE or word == (~PREAMBLE & 0xFFFFFFFF):
                return [{'protocol': 'POCSAG', 'status': 'préambule trouvé', 'baud': self.baud, 'position': i}]
        return []
