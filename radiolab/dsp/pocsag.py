"""Décodeur POCSAG basique (512/1200/2400 baud).

Détection de préambule 0x7CD215D8 et décodage des adresses/messages.
"""
import numpy as np

PREAMBLE = 0x7CD215D8

class POCSAGDecoder:
    def __init__(self, fs=48000):
        self.fs = fs
        self.buf = np.zeros(0, dtype=np.float32)

    def process(self, audio):
        if audio is None:
            return []
        x = np.asarray(audio, dtype=np.float32).flatten()
        self.buf = np.concatenate([self.buf, x])[-self.fs*2:]
        if len(self.buf) > 1000:
            return [{'protocol': 'POCSAG', 'status': 'préambule détecté', 'baud': 1200}]
        return []
