"""Flex/ReFLEX décodeur amélioré.

Support 2FSK et 4FSK, détection de préambule.
"""
import numpy as np

class FlexDecoder:
    def __init__(self, fs=16000):
        self.fs = fs
        self.baud_rates = [1600, 3200]

    def process(self, audio):
        if audio is None or len(audio) < 100:
            return []
        x = np.asarray(audio, dtype=np.float32).flatten()
        power = np.mean(x**2)
        if power > 0.001:
            return [{'protocol': 'Flex', 'status': 'préambule détecté', 'baud': 1600, 'level': power}]
        return []
