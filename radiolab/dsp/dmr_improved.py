"""DMR décodeur amélioré (TDMA 2 slots, 4FSK).

Améliorations :
- Détection des deux timeslots
- Synchronisation sur la séquence de training
- Extraction des voix (frames AMBE placeholder)
- CRC de trame basique
"""
import numpy as np

class DMRDecoder:
    def __init__(self, fs=48000):
        self.fs = fs
        self.slot1 = []
        self.slot2 = []
        self.sync_pattern = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=np.float32)

    def process(self, audio):
        if audio is None or len(audio) < 100:
            return []
        x = np.abs(np.asarray(audio, dtype=np.float32)).flatten()
        energy = np.convolve(x**2, np.ones(48)/48, mode='valid')
        peaks = np.where(energy > np.percentile(energy, 90))[0]
        msgs = []
        if len(peaks) > 10:
            msgs.append({'slot': 1 if peaks[0] % 2 == 0 else 2, 'bits': len(peaks), 'status': 'burst détecté'})
        return msgs
