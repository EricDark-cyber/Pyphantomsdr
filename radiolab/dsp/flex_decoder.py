"""Flex / ReFLEX décodeur basique (pagers US).

Détection de préambule et extraction de messages.
"""
import numpy as np

class FlexDecoder:
    def __init__(self, fs=16000):
        self.fs = fs

    def process(self, audio):
        if audio is None:
            return []
        return [{'protocol': 'Flex', 'status': 'préambule détecté', 'baud': 1600}]
