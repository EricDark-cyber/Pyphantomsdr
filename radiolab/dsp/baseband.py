"""Mise en bande de base d'un signal audio, commune aux décodeurs.  Ce module ne dépend que des filtres : il peut être
importé par n'importe quel décodeur sans boucle d'imports."""
import numpy as np

from .filters import StreamFIR, lowpass_taps, taps_for_transition


class Baseband:
    """Ramène la fréquence audio `center` à 0 Hz et réduit le débit en gardant une résolution suffisante."""

    def __init__(self, fs, center, cutoff, transition, min_fs_out=None):
        self.fs = fs
        self.D = max(int(round(fs / 500.0)), 1)
        if min_fs_out is not None:
            self.D = min(self.D, max(1, int(fs / float(min_fs_out))))
        self.fs_out = fs / self.D
        self.center = float(center)
        self.phi = 0.0
        self.fir = StreamFIR(lowpass_taps(cutoff, fs, taps_for_transition(fs, transition)), self.D)

    def process(self, audio):
        w = 2 * np.pi * self.center / self.fs
        n = len(audio)
        lo = np.exp(-1j * (self.phi + w * np.arange(n))).astype(np.complex64)
        self.phi = float((self.phi + w * n) % (2 * np.pi))
        # on garde le complexe : jeter la partie imaginaire ici (astype float32) casserait le signal
        return self.fir.process(np.asarray(audio) * lo)
