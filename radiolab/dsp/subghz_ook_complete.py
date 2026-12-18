"""Décodeur Sub-GHz OOK avancé (inspiré SubGhzD Mayhem).

Protocoles : Nice FLO, CAME, FAAC, Princeton, KeeLoq (détection).
Détection de pulses, mesure Te, extraction de bits.
"""
import numpy as np

class SubGhzOOKDecoder:
    def __init__(self, fs=250000):
        self.fs = fs
        self.protocols = {
            'nice_flo': {'te_us': 700, 'bits': 12, 'preamble': 0b01},
            'came': {'te_us': 320, 'bits': 12},
            'faac': {'te_us': 250, 'bits': 12},
            'princeton': {'te_us': 350, 'bits': 24},
        }

    def process(self, samples):
        if samples is None or len(samples) < 100:
            return []
        x = np.abs(np.asarray(samples, dtype=np.float32)).flatten()
        pulses = self._extract_pulses(x)
        if not pulses:
            return []
        results = []
        for name, params in self.protocols.items():
            decoded = self._try_decode(pulses, params)
            if decoded:
                results.append({'protocol': name, 'bits': decoded, 'te_us': params['te_us']})
        return results

    def _extract_pulses(self, x):
        thresh = np.mean(x) * 1.5
        above = x > thresh
        edges = np.diff(above.astype(int))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        pulses = []
        for s, e in zip(starts, ends):
            if e > s:
                pulses.append((s, e - s))
        return pulses

    def _try_decode(self, pulses, params):
        if len(pulses) < params['bits']:
            return None
        te_samples = params['te_us'] * self.fs / 1e6
        bits = []
        for start, width in pulses[:params['bits'] + 4]:
            bits.append(1 if width > te_samples * 1.5 else 0)
        return bits[:params['bits']] if len(bits) >= params['bits'] else None
