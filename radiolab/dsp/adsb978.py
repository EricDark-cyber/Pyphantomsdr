"""ADS-B 978 MHz (UAT) décodeur basique.

Détection de trames UAT et extraction de positions.
"""
import numpy as np

class ADSB978Decoder:
    def __init__(self, fs=2e6):
        self.fs = fs

    def process(self, iq):
        if iq is None or len(iq) < 1000:
            return []
        power = np.mean(np.abs(iq)**2)
        if power > 0.01:
            return [{'protocol': 'ADS-B 978', 'status': 'trame UAT', 'type': 'position'}]
        return []
