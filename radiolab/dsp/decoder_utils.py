"""Utilitaires communs inspirés de Mayhem.

Métriques de qualité, anti-doublons, affichage enrichi.
"""
import collections
import time

class DecoderMetrics:
    def __init__(self):
        self.snr = 0.0
        self.confidence = 0.0
        self.count = 0
        self.last_time = 0

    def update(self, snr, conf=1.0):
        self.snr = 0.9 * self.snr + 0.1 * snr
        self.confidence = conf
        self.count += 1
        self.last_time = time.time()

class DuplicateFilter:
    def __init__(self, maxlen=32):
        self.seen = collections.deque(maxlen=maxlen)

    def is_new(self, key):
        if key in self.seen:
            return False
        self.seen.append(key)
        return True
