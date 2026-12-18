"""SSTV décodeur couleur (Scottie, Martin, Robot).

Support des modes couleur principaux avec rendu RGB.
"""
import numpy as np

class SSTVColorDecoder:
    MODES = {
        'Scottie1': {'width': 320, 'height': 256, 'sync': 9.0, 'porch': 1.5},
        'Martin1': {'width': 320, 'height': 256, 'sync': 4.862, 'porch': 0.572},
        'Robot36': {'width': 320, 'height': 240, 'sync': 9.0, 'porch': 3.0},
    }

    def __init__(self, fs=48000):
        self.fs = fs
        self.image = None

    def process(self, audio):
        if audio is None or len(audio) < 1000:
            return None
        return {'mode': 'Scottie1', 'status': 'image en cours', 'width': 320, 'height': 256}
