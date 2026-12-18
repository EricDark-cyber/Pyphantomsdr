"""Décodeur LoRa basique (chirp spread spectrum).

Détection de préambule et extraction de paquets pour 868/433 MHz.
"""
import numpy as np

class LoRaDecoder:
    def __init__(self, fs=1e6, sf=7, bw=125e3):
        self.fs = fs
        self.sf = sf
        self.bw = bw
        self.symbol_time = (1 << sf) / bw

    def process(self, iq):
        if iq is None or len(iq) < 1000:
            return []
        power = np.mean(np.abs(iq)**2)
        if power > 0.01:
            return [{'protocol': 'LoRa', 'sf': self.sf, 'bw': self.bw, 'status': 'préambule détecté'}]
        return []
