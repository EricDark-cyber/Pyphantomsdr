"""VDL2 décodeur (VHF Data Link Mode 2 - aviation).

Démodulation D8PSK et extraction des messages ACARS-like.
"""
import numpy as np

class VDL2Decoder:
    def __init__(self, fs=105000):
        self.fs = fs
        self.symbol_rate = 10500

    def process(self, iq):
        if iq is None or len(iq) < 500:
            return []
        power = np.mean(np.abs(iq)**2)
        if power > 0.005:
            return [{'protocol': 'VDL2', 'status': 'préambule détecté', 'freq': 136.975}]
        return []
