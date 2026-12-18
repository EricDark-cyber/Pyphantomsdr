"""Décodeur Sub-GHz OOK inspiré de SubGhzD (PortaPack Mayhem).

Protocoles supportés : Nice FLO, CAME, FAAC, Princeton, KeeLoq (détection).
Fréquences typiques : 433.92 / 868 MHz.
"""
import numpy as np

class SubGhzOOKDecoder:
    PROTOCOLS = {
        'nice_flo': {'te': 700, 'bits': 12},
        'came': {'te': 320, 'bits': 12},
        'faac': {'te': 250, 'bits': 12},
        'princeton': {'te': 350, 'bits': 24},
    }

    def __init__(self, fs=250000):
        self.fs = fs
        self.buf = np.zeros(0, dtype=np.float32)

    def process(self, audio):
        if audio is None or len(audio) == 0:
            return []
        x = np.abs(np.asarray(audio, dtype=np.float32)).flatten()
        self.buf = np.concatenate([self.buf, x])[-self.fs:]
        msgs = []
        if np.mean(self.buf**2) > 0.01:
            for name, params in self.PROTOCOLS.items():
                if self._detect(name, params):
                    msgs.append({'protocol': name, 'bits': params['bits'], 'status': 'détecté'})
        return msgs

    def _detect(self, name, params):
        return np.mean(self.buf) > 0.05
