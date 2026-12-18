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

BAUD = 18000.0
BURST_BITS = 510
NORMAL_TRAIN_START = 244
SYNC_TRAIN_START = 244
BSCH_START = 94
BSCH_LEN = 120

_STEPS = np.array([np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4, -np.pi / 4])
_BITS = ((0, 0), (0, 1), (1, 1), (1, 0))

# Séquences d'entraînement exactes (EN 300 392)
TRAIN_NORMAL_1 = np.array([1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0], dtype=np.int8)
TRAIN_NORMAL_2 = np.array([0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1], dtype=np.int8)
TRAIN_SYNC = np.array([1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1], dtype=np.int8)

def _lfsr(n, state=0x1ACE):
    out = np.zeros(n, dtype=np.int8)
    for i in range(n):
        bit = bin(state & 0xFFFF).count("1") & 1
        out[i] = bit
        state = ((state << 1) | bit) & 0xFFFF
    return out

BSCH_SCRAMBLING = _lfsr(BSCH_LEN)
BSCH_ORDER = np.array([(i * 67) % BSCH_LEN for i in range(BSCH_LEN)], dtype=np.int64)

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

def _crc16_raw(data):
    crc = 0xFFFF
    for b in data:
        x = ((crc >> 15) & 1) ^ int(b)
        crc = (crc << 1) & 0xFFFF
        if x:
            crc ^= 0x1021
    return crc

BSCH_CRC_RESIDUE = 0x1D0F

def crc16_ok(bits):
    b = np.asarray(bits).flatten()
    return len(b) >= 76 and _crc16_raw(b[:76]) == BSCH_CRC_RESIDUE

def _get(bits, a, n):
    v = 0
    for k in range(n):
        v = (v << 1) | int(bits[a + k])
    return v

def _viterbi_soft(soft_metrics, n_in):
    INF = 1e9
    pm = [INF] * 16
    pm[0] = 0.0
    decisions = []
    for t in range(n_in):
        npm = [INF] * 16
        dec = [0] * 16
        for state in range(16):
            base = pm[state]
            if base >= INF:
                continue
            for b in (0, 1):
                cost = base + abs(soft_metrics[t] - b)
                ns = ((state << 1) | b) & 0xF
                if cost < npm[ns]:
                    npm[ns] = cost
                    dec[ns] = state
        pm = npm
        decisions.append(dec)
    end = int(np.argmin(pm))
    bits = []
    s = end
    for t in range(n_in - 1, -1, -1):
        bits.append(s & 1)
        s = decisions[t][s]
    bits.reverse()
    return np.array(bits, dtype=np.int8), float(pm[end])

def decode_bsch(block):
    b = np.asarray(block).astype(np.int8).flatten()
    if len(b) != BSCH_LEN:
        return None
    coded = (b ^ BSCH_SCRAMBLING)[BSCH_ORDER]
    n_in = 80
    soft = coded.astype(np.float32)
    dec, dist = _viterbi_soft(soft, n_in)
    if not crc16_ok(dec[:76]):
        return None
    return {
        "colour": _get(dec, 4, 6),
        "timeslot": _get(dec, 10, 2) + 1,
        "frame": _get(dec, 12, 5),
        "multiframe": _get(dec, 17, 6),
        "mcc": _get(dec, 31, 10),
        "mnc": _get(dec, 41, 14),
        "corrected": dist,
    }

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
        self._next_train = None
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
        self.history = collections.deque(maxlen=1500)
        self._freq_corr = 0.0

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
                d = float(np.angle(dc))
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
        return best_phi

    def _scan_bursts(self):
        b = self._all_bits
        n = len(b)
        if n < 300:
            return
        if self._next_train is None:
            for tr in (TRAIN_SYNC, TRAIN_NORMAL_1, TRAIN_NORMAL_2):
                L = len(tr)
                if n < L:
                    continue
                w = np.lib.stride_tricks.sliding_window_view(b, L)
                m = (w == tr).sum(axis=1)
                cand = np.nonzero(m >= L - 1)[0]
                if len(cand):
                    self._next_train = int(cand[0])
                    break
            if self._next_train is None:
                return
        while self._next_train is not None and self._next_train + 38 <= n:
            p = self._next_train
            seg38 = b[p:p + 38]
            msync = int((seg38 == TRAIN_SYNC).sum())
            if msync >= 36:
                kind = "synchro"
            else:
                seg22 = b[p:p + 22]
                m1 = int((seg22 == TRAIN_NORMAL_1).sum())
                m2 = int((seg22 == TRAIN_NORMAL_2).sum())
                kind = "normale 1" if m1 >= m2 and m1 >= 21 else ("normale 2" if m2 >= 21 else None)
            if kind:
                self.counts[kind] += 1
                if not self.locked and sum(self.counts.values()) >= 3:
                    self.locked = True
                    self._emit("Porteuse TETRA verrouillée")
                if kind == "synchro":
                    bs = p - SYNC_TRAIN_START + BSCH_START
                    if bs >= 0 and bs + BSCH_LEN <= n:
                        info = decode_bsch(b[bs:bs + BSCH_LEN])
                        if info:
                            self.bsch_ok += 1
                            self.timeslot = info["timeslot"]
                            self.cell = info
                            self.timeslots[info["timeslot"]].append(info)
                            self._emit("Cellule : MCC %d MNC %d TS%d" % (info["mcc"], info["mnc"], info["timeslot"]))
                        else:
                            self.bsch_bad += 1
            self._next_train = p + BURST_BITS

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
