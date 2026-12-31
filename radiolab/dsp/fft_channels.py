"""Extraire plusieurs canaux étroits d'une large bande, avec une seule transformée de Fourier.

    canaux = FFTChannels(fs, débit voulu)
    for spec in canaux.feed(iq):                          spectre d'un bloc de toute la bande
        z = canaux.extract(spec, écart, gabarit)          signal du canal, à canaux.rate (x `up` si demandé)

On garde les raies du canal, pesées par un gabarit (le filtre), et on revient au temps.  Un canal de plus ne coûte donc presque
rien.  Les blocs se recouvrent d'un quart, que l'on jette : le raccord est exact.
"""
import numpy as np


class FFTChannels:
    POINTS = 1024                                                 # points d'un canal par bloc, dont un quart recouvert

    def __init__(self, fs, rate):
        self.fs = float(fs)
        self.decim = max(int(round(self.fs / rate)), 1)
        self.rate = self.fs / self.decim
        self.size = self.POINTS * self.decim
        self.hop = self.size * 3 // 4
        self.bin = self.fs / self.size
        self.offsets = (np.arange(self.POINTS) - self.POINTS // 2) * self.bin
        self.block = -1
        self._left = np.zeros(0, np.complex64)

    def feed(self, iq):
        z = np.concatenate([self._left, np.asarray(iq).astype(np.complex64, copy=False)])
        at = 0
        while len(z) - at >= self.size:
            self.block += 1
            yield np.fft.fft(z[at:at + self.size])
            at += self.hop
        self._left = z[at:].copy()

    def nearest(self, offset_hz):
        """Raie la plus proche d'un écart au centre."""
        return int(round(offset_hz / self.bin))

    def extract(self, spec, k0, mask, up=1, block=None):
        """Canal centré sur la raie `k0`.  `up` : débit de sortie multiplié d'autant (interpolation exacte).
        `block` : numéro du bloc, si ce n'est pas le dernier."""
        n = self.POINTS
        part = spec[(k0 + np.arange(n) - n // 2) % self.size] * mask
        if up > 1:
            wide = np.zeros(n * up, np.complex128)
            wide[(np.arange(n) - n // 2) % (n * up)] = part
            z = np.fft.ifft(wide)[n * up // 4:] * up
        else:
            z = np.fft.ifft(np.fft.ifftshift(part))[n // 4:]
        turn = np.exp(-2j * np.pi * ((k0 * ((self.block if block is None else block) * self.hop % self.size)) % self.size) / self.size)
        return (z * turn).astype(np.complex64)
