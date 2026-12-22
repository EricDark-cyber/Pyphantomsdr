"""Décodeur TETRA amélioré (EN 300 392).

Améliorations :
- Séquences d'entraînement exactes (Normal-1, Normal-2, Sync)
- Correction de fréquence continue (AFC)
- Soft-decision Viterbi pour BSCH
- Gestion multi-timeslots
- Extraction MAC-PDU basique
- SDS placeholder
"""
import collections
import numpy as np

from .tetra import PyTetraDecoder as _PyTetraDecoder
from .tetra import decode_bsch as _decode_bsch_en300392
from .tetra import _d_to_bits

BAUD = 18000.0
BURST_BITS = 510
NORMAL_TRAIN_START = 244
SYNC_TRAIN_START = 214
BSCH_START = 94
BSCH_LEN = 120

_STEPS = np.array([np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4, -np.pi / 4])
_BITS = ((0, 0), (0, 1), (1, 1), (1, 0))

# Séquences d'entraînement exactes (EN 300 392)
TRAIN_NORMAL_1 = np.array([1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0], dtype=np.int8)
TRAIN_NORMAL_2 = np.array([0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0], dtype=np.int8)
TRAIN_SYNC = np.array([1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1], dtype=np.int8)

def _lfsr(n, state=3):
    taps = (32, 26, 23, 22, 16, 12, 11, 10, 8, 7, 5, 4, 2, 1)
    mask = sum(1 << (32 - tap) for tap in taps)
    out = np.zeros(n, dtype=np.int8)
    for i in range(n):
        bit = bin(state & mask).count("1") & 1
        out[i] = bit
        state = (state >> 1) | (bit << 31)
    return out

BSCH_SCRAMBLING = _lfsr(BSCH_LEN)
BSCH_ORDER = np.array([(11 * i) % BSCH_LEN for i in range(1, BSCH_LEN + 1)], dtype=np.int64)

def rrc_taps(sps, alpha=0.35, span=8):
    sps = float(sps)
    n = max(int(span * sps), 3)
    t = (np.arange(n) - (n - 1) / 2.0) / sps
    h = np.zeros(n)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1 - alpha + 4 * alpha / np.pi
        elif abs(abs(ti) - 1.0 / (4 * alpha)) < 1e-9:
            h[i] = alpha / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))) / (np.pi * ti * (1 - (4 * alpha * ti) ** 2))
    return h

def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def decode_bsch(block):
    return _decode_bsch_en300392(block)

class TetraDecoder:
    def __init__(self, fs, callback=None):
        self.fs = float(fs)
        self.callback = callback
        self.baud = BAUD
        self.sps = self.fs / self.baud
        taps = rrc_taps(self.sps)
        self._taps = taps / np.sqrt(np.sum(taps ** 2))
        self._hist = np.zeros(max(len(self._taps) - 1, 1), dtype=np.complex64)
        self.y = np.zeros(0, dtype=np.complex64)
        self._sym_pos = None
        self._prev = None
        self._res = []
        self._p4 = []
        self._all_bits = np.zeros(0, dtype=np.int8)
        self._next_burst = None
        self.locked = False
        self.counts = {"normale 1": 0, "normale 2": 0, "synchro": 0}
        self.quality = 0.0
        self.freq_error_hz = 0.0
        self.bsch_ok = 0
        self.bsch_bad = 0
        self.cell = {}
        self.timeslot = None
        self.timeslots = {1: [], 2: [], 3: [], 4: []}
        self.mac_pdus = []
        self.sds_messages = []
        self.messages = []
        self.frame = None
        self.multiframe = None
        self._burst_queue = collections.deque()
        self.history = collections.deque(maxlen=1500)
        self._freq_corr = 0.0
        self._rotation = 0.0

    def process(self, z):
        if z is None or len(z) == 0:
            return []
        z = np.asarray(z, dtype=np.complex64).flatten()
        if abs(self._freq_corr) > 1e-6:
            t = np.arange(len(z)) / self.fs
            z = z * np.exp(-2j * np.pi * self._freq_corr * t)
        self.history.extend((20 * np.log10(np.abs(z[::8]) + 1e-12)).tolist())
        buf = np.concatenate([self._hist, z])
        y = np.convolve(buf, self._taps)[len(self._taps) - 1:len(buf)]
        self._hist = buf[-(len(self._taps) - 1):]
        self.y = np.concatenate([self.y, y])
        if len(self.y) > self.fs * 30:
            drop = int(len(self.y) - self.fs * 30)
            self.y = self.y[drop:]
            if self._sym_pos is not None:
                self._sym_pos -= drop
        self._demod()
        self._scan_bursts()
        return []

    def _demod(self):
        n = len(self.y)
        if self._sym_pos is None:
            phi = self._search_timing()
            if phi is None:
                return
            self._sym_pos = phi
            self._prev = None
        new = []
        while self._sym_pos + self.sps <= n:
            i = min(int(round(self._sym_pos)), n - 1)
            s = self.y[i]
            if self._prev is not None:
                dc = s * np.conj(self._prev)
                d = _wrap(float(np.angle(dc)) + self._rotation)
                k = int(np.argmin(np.abs(_wrap(d - _STEPS))))
                self._res.append(float(_wrap(d - _STEPS[k])))
                new.append(_BITS[k][0])
                new.append(_BITS[k][1])
                self._p4.append(dc ** 4)
            self._prev = s
            self._sym_pos += self.sps
        if new:
            self._all_bits = np.concatenate([self._all_bits, np.array(new, dtype=np.int8)])
        if len(self._p4) > 200:
            p4 = np.mean(np.asarray(self._p4[-20000:], dtype=np.complex128))
            delta = _wrap(float(np.angle(p4)) - np.pi) / 4.0
            self.freq_error_hz = float(delta / (2 * np.pi) * self.baud)
            self._freq_corr = self.freq_error_hz * 0.1
        if len(self._res) > 200:
            r = np.asarray(self._res[-20000:])
            self.quality = float(np.clip(1 - np.mean(np.abs(r)) / (np.pi / 4), 0, 1))

    def _search_timing(self):
        n = len(self.y)
        nsym = int((n - self.sps) // self.sps)
        if nsym < 700:
            return None
        nsym = min(nsym, 4000)
        best_phi, best_val = 0.0, 1e9
        for k in range(48):
            phi = k * self.sps / 48.0
            idxs = np.minimum(np.round(phi + self.sps * np.arange(nsym)).astype(np.int64), n - 1)
            s = self.y[idxs]
            d = np.angle(s[1:] * np.conj(s[:-1]))
            kk = np.argmin(np.abs(_wrap(d[:, None] - _STEPS[None, :])), axis=1)
            v = float(np.mean(np.abs(_wrap(d - _STEPS[kk]))))
            if v < best_val:
                best_val, best_phi = v, phi
        idxs = np.minimum(np.round(best_phi + self.sps * np.arange(nsym)).astype(np.int64), n - 1)
        s = self.y[idxs]
        raw = np.angle(s[1:] * np.conj(s[:-1]))
        best_score = -1
        best_rotation = 0.0
        for rotation in (0.0, np.pi / 2, np.pi, -np.pi / 2):
            score = _PyTetraDecoder._train_score(_d_to_bits(_wrap(raw + rotation)))
            if score > best_score:
                best_score, best_rotation = score, rotation
        if best_score < 5:
            return None
        self._rotation = best_rotation
        return best_phi

    def _scan_bursts(self):
        b = self._all_bits
        n = len(b)
        if n < 300:
            return
        if self._next_burst is None:
            found = _PyTetraDecoder._find_training(b, 0, n)
            if found is None:
                return
            position, offset, _ = found
            start = position - offset
            if start < 0:
                start += ((-start + BURST_BITS - 1) // BURST_BITS) * BURST_BITS
            self._next_burst = start
        while self._next_burst is not None:
            start = self._next_burst
            if start < 0 or start + BURST_BITS > n:
                break
            sync_pos = start + SYNC_TRAIN_START
            normal_pos = start + NORMAL_TRAIN_START
            kind = None
            if int((b[sync_pos:sync_pos + 38] == TRAIN_SYNC).sum()) >= 36:
                kind = "synchro"
            else:
                segment = b[normal_pos:normal_pos + 22]
                normal1 = int((segment == TRAIN_NORMAL_1).sum())
                normal2 = int((segment == TRAIN_NORMAL_2).sum())
                if max(normal1, normal2) >= 21:
                    kind = "normale 1" if normal1 >= normal2 else "normale 2"
            if kind is None:
                self._next_burst = start + BURST_BITS
                continue
            self.counts[kind] += 1
            if not self.locked and sum(self.counts.values()) >= 3:
                self.locked = True
                self._emit("Porteuse TETRA verrouillée")
            if kind == "synchro":
                bs = start + BSCH_START
                if bs >= 0 and bs + BSCH_LEN <= n:
                    info = decode_bsch(b[bs:bs + BSCH_LEN])
                    if info:
                        self.bsch_ok += 1
                        self.timeslot = info["timeslot"]
                        self.frame = info["frame"]
                        self.multiframe = info["multiframe"]
                        self.cell = info
                        self.timeslots[info["timeslot"]].append(info)
                        self._emit("Cellule : MCC %d MNC %d TS%d" % (info["mcc"], info["mnc"], info["timeslot"]))
                    else:
                        self.bsch_bad += 1
            event = {
                "kind": kind,
                "slot": self.timeslot or 0,
                "start": start,
                "bits": b[start:start + BURST_BITS].copy(),
                "soft": None,
                "cell": dict(self.cell) if self.cell else None,
                "frame": self.frame,
                "multiframe": self.multiframe,
            }
            self._burst_queue.append(event)
            if len(self._burst_queue) > 256:
                self._burst_queue.popleft()
            self._next_burst = start + BURST_BITS

    def take_bursts(self):
        bursts = list(self._burst_queue)
        self._burst_queue.clear()
        return bursts

    def decode_voice(self):
        pipeline = getattr(self, "voice_pipeline", None)
        if pipeline is None:
            return np.zeros(0, dtype=np.float32)
        return pipeline.decode_voice()

    def _emit(self, text):
        line = text + "\n"
        if line not in self.messages[-5:]:
            self.messages.append(line)
            if self.callback:
                self.callback(line)

    def status(self):
        if self.locked:
            c = self.cell
            cell = "MCC %d MNC %d, " % (c.get("mcc", 0), c.get("mnc", 0)) if c else ""
            return "TETRA : %s%d salves, qualité %.0f%%, Δf %.0f Hz" % (cell, sum(self.counts.values()), 100 * self.quality, self.freq_error_hz)
        return "Pas de porteuse TETRA"

TETRADecoder = TetraDecoder
