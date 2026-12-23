"""Décodeur TETRA (EN 300 392) : démodulation pi/4-DQPSK, repérage des salves,
lecture du bloc de synchronisation (BSCH) avec Viterbi et CRC.

Une salve fait BURST_BITS bits (255 symboles de 2 bits).  La séquence
d'apprentissage normale (22 bits) commence au bit NORMAL_TRAIN_START de la
salve, celle de synchronisation (38 bits) au bit SYNC_TRAIN_START ; le bloc
BSCH (120 bits) occupe les bits 94..214 des salves de synchronisation.
"""
import collections

import numpy as np

BAUD = 18000.0
BURST_BITS = 510
MAX_MISSED_BURSTS = 40
NORMAL_TRAIN_START = 244
SYNC_TRAIN_START = 214
BSCH_START = 94
BSCH_LEN = 120

_STEPS = np.array([np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4, -np.pi / 4])   # sauts pi/4-DQPSK
_BITS = ((0, 0), (0, 1), (1, 1), (1, 0))                                      # 00->+45, 01->+135, 11->-135, 10->-45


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
_BSCH_PUNCTURE = (0, 1, 2, 5)
_BSCH_DEPUNCT_INDEX = np.array([
    8 * ((i - 1) // 3) + _BSCH_PUNCTURE[i - 3 * ((i - 1) // 3)] - 1
    for i in range(1, BSCH_LEN + 1)
], dtype=np.int64)


def rrc_taps(sps, alpha=0.35, span=8):
    """Filtre root-raised-cosine (réponse impulsionnelle), `sps` échantillons par symbole."""
    sps = float(sps)
    n = max(int(span * sps), 3)
    t = (np.arange(n) - (n - 1) / 2.0) / sps          # en symboles
    h = np.zeros(n)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1 - alpha + 4 * alpha / np.pi
        elif abs(abs(ti) - 1.0 / (4 * alpha)) < 1e-9:
            h[i] = alpha / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
                                         + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))) \
                / (np.pi * ti * (1 - (4 * alpha * ti) ** 2))
    return h


def bits_to_phase_steps(bits):
    """Bits -> sauts de phase pi/4-DQPSK (2 bits par symbole, voir _BITS)."""
    b = np.asarray(bits).astype(np.int8).flatten()
    n = len(b) // 2
    b0, b1 = b[:2 * n:2], b[1:2 * n:2]
    step = np.where((b0 == 0) & (b1 == 0), np.pi / 4,
           np.where((b0 == 0) & (b1 == 1), 3 * np.pi / 4,
           np.where((b0 == 1) & (b1 == 1), -3 * np.pi / 4, -np.pi / 4)))
    return step.astype(np.float64)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _d_to_bits(d):
    """Sauts de phase -> bits (vectorisé)."""
    d = np.asarray(d, dtype=np.float64)
    w = _wrap(d[:, None] - _STEPS[None, :])
    k = np.argmin(np.abs(w), axis=1)
    out = np.zeros((len(d), 2), dtype=np.int8)
    for j, bm in enumerate(_BITS):
        sel = k == j
        out[sel, 0] = bm[0]
        out[sel, 1] = bm[1]
    return out.reshape(-1)


def _crc16_raw(data):
    crc = 0xFFFF
    for b in data:
        x = ((crc >> 15) & 1) ^ int(b)
        crc = (crc << 1) & 0xFFFF
        if x:
            crc ^= 0x1021
    return crc


BSCH_CRC_RESIDUE = 0x1D0F        # crc16 (init 0xFFFF, poly 0x1021) sur info+CRC complémenté


def crc16_ok(bits):
    """Vrai si les 76 premiers bits (60 info + 16 CRC) forment un bloc BSCH valide."""
    b = np.asarray(bits).flatten()
    return len(b) >= 76 and _crc16_raw(b[:76]) == BSCH_CRC_RESIDUE


def _get(bits, a, n):
    v = 0
    for k in range(n):
        v = (v << 1) | int(bits[a + k])
    return v


def _encode_bsc(bits):
    """Encode les 80 bits type-2 en 120 bits type-3 puncturés."""
    b = np.asarray(bits, dtype=np.int8).flatten()
    if len(b) != 80:
        raise ValueError("BSCH type-2 block must contain 80 bits")
    mother = []
    hist = [0, 0, 0, 0]
    for value in b:
        bit = int(value)
        g1 = bit ^ hist[0] ^ hist[3]
        g2 = bit ^ hist[1] ^ hist[2] ^ hist[3]
        g3 = bit ^ hist[0] ^ hist[1] ^ hist[3]
        g4 = bit ^ hist[0] ^ hist[2] ^ hist[3]
        mother.extend((g1, g2, g3, g4))
        hist = [bit] + hist[:3]
    return np.array([mother[int(index)] for index in _BSCH_DEPUNCT_INDEX], dtype=np.int8)


def _make_trellis():
    output = np.zeros((16, 2, 4), dtype=np.int8)
    for state in range(16):
        h0 = state & 1
        h1 = (state >> 1) & 1
        h2 = (state >> 2) & 1
        h3 = (state >> 3) & 1
        for bit in (0, 1):
            output[state, bit] = (
                bit ^ h0 ^ h3,
                bit ^ h1 ^ h2 ^ h3,
                bit ^ h0 ^ h1 ^ h3,
                bit ^ h0 ^ h2 ^ h3,
            )
    return output


_TRELLIS_OUTPUT = _make_trellis()
_TRELLIS_SIGN = 1 - 2 * _TRELLIS_OUTPUT
_NEXT_LOW = np.arange(16) >> 1
_NEXT_HIGH = _NEXT_LOW + 8
_NEXT_BIT = np.arange(16) & 1


def _bsch_mother(values, soft=False):
    values = np.asarray(values)
    if soft:
        values = values.astype(np.float64).flatten()
        type3 = (values * (1 - 2 * BSCH_SCRAMBLING))[BSCH_ORDER]
        mother = np.zeros(320, dtype=np.float64)
    else:
        values = values.astype(np.int8).flatten()
        type3 = (values ^ BSCH_SCRAMBLING)[BSCH_ORDER]
        mother = np.zeros(320, dtype=np.int8)
    present = np.zeros(320, dtype=bool)
    mother[_BSCH_DEPUNCT_INDEX] = type3
    present[_BSCH_DEPUNCT_INDEX] = True
    return mother, present


def _viterbi(mother, present, soft=False):
    """Viterbi 16 états pour le code mother TETRA rate 1/4, K=5."""
    mother = np.asarray(mother)
    present = np.asarray(present, dtype=bool)
    n_in = len(mother) // 4
    pm = np.full(16, np.inf)
    pm[0] = 0.0
    decisions = np.zeros((n_in, 16), dtype=np.int8)
    for t in range(n_in):
        observed = mother[4 * t:4 * t + 4]
        mask = present[4 * t:4 * t + 4]
        if soft:
            delta = np.clip(observed, -1.0, 1.0)[None, None, :] - _TRELLIS_SIGN
            branch = np.sum(delta * delta * mask[None, None, :], axis=2)
        else:
            branch = np.sum(
                (observed[None, None, :] != _TRELLIS_OUTPUT) & mask[None, None, :],
                axis=2,
            )
        cost_low = pm[_NEXT_LOW] + branch[_NEXT_LOW, _NEXT_BIT]
        cost_high = pm[_NEXT_HIGH] + branch[_NEXT_HIGH, _NEXT_BIT]
        take_low = cost_low <= cost_high
        pm = np.where(take_low, cost_low, cost_high)
        decisions[t] = np.where(take_low, _NEXT_LOW, _NEXT_HIGH)
    end = int(np.argmin(pm))
    bits = np.zeros(n_in, dtype=np.int8)
    state = end
    for t in range(n_in - 1, -1, -1):
        bits[t] = state & 1
        state = int(decisions[t, state])
    distance = float(pm[end])
    return bits, distance if soft else int(round(distance))


def _bsch_fields(dec, corrected):
    return {
        "system_code": _get(dec, 0, 4),
        "colour": _get(dec, 4, 6),
        "timeslot": _get(dec, 10, 2) + 1,
        "frame": _get(dec, 12, 5),
        "multiframe": _get(dec, 17, 6),
        "sharing_mode": _get(dec, 23, 2),
        "ts_reserved_frames": _get(dec, 25, 3),
        "uplane_dtx": _get(dec, 28, 1),
        "frame18_extension": _get(dec, 29, 1),
        "mcc": _get(dec, 31, 10),
        "mnc": _get(dec, 41, 14),
        "neighbour_cell_broadcast": _get(dec, 55, 2),
        "cell_service_level": _get(dec, 57, 2),
        "late_entry_info": _get(dec, 59, 1),
        "corrected": corrected,
    }


def decode_bsch(block):
    """Décode un bloc BSCH de 120 bits ou retourne None si le CRC échoue."""
    b = np.asarray(block).astype(np.int8).flatten()
    if len(b) != BSCH_LEN:
        return None
    mother, present = _bsch_mother(b)
    dec, dist = _viterbi(mother, present)
    if not crc16_ok(dec[:76]):
        return None
    return _bsch_fields(dec, dist)



def decode_bsch_soft(llr):
    """Decode un BSCH avec LLR soft (positif = bit 0) ; meme champs que decode_bsch."""
    llr = np.asarray(llr, dtype=np.float64).flatten()
    if len(llr) != BSCH_LEN:
        return None
    mother, present = _bsch_mother(llr, soft=True)
    dec, dist = _viterbi(mother, present, soft=True)
    if not crc16_ok(dec[:76]):
        return None
    return _bsch_fields(dec, int(round(dist)))


class PyTetraDecoder:
    """Démodulateur pi/4-DQPSK + repérage des salves TETRA sur le flux I/Q décimé (fs1).

    `callback` reçoit les lignes de statut (porteuse, cellule identifiée).
    `self._bits` est appelé avec chaque nouveau paquet de bits démodulés.
    """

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
        self.points = collections.deque(maxlen=1500)
        self._all_bits = np.zeros(0, dtype=np.int8)
        self._bits = self._on_bits
        self._next_burst = None
        self._total_bits_dropped = 0
        self.locked = False
        self.slot_phase = None
        self.counts = {"normale 1": 0, "normale 2": 0, "synchro": 0}
        self.quality = 0.0
        self.freq_error_hz = 0.0
        self._cfo_phase = 0.0
        self._rotation = 0.0
        self._soft_all = np.zeros(0, dtype=np.float32)
        self.slot_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        self.burst_index = 0
        self.current_slot = None
        self.last_pdu = None
        self.bsch_ok = 0
        self.bsch_bad = 0
        self.cell = {}
        self.timeslot = None
        self.frame = None
        self.multiframe = None
        self.timeslot_filter = 0
        self._missed = 0
        self.messages = []
        self._burst_queue = collections.deque()
        self._lock_sent = False
        self._cell_sent = None
        self.history = collections.deque(maxlen=1500)   # niveaux en dB, pour l'affichage
        self.thr_db = None

    # ------------------------------------------------------------- réception
    def _on_bits(self, b):
        b = np.asarray(b, dtype=np.int8)
        self._all_bits = np.concatenate([self._all_bits, b]) if len(self._all_bits) else b
        if len(self._all_bits) > 600000:
            drop = len(self._all_bits) - 600000
            self._total_bits_dropped += drop
            self._all_bits = self._all_bits[drop:]
            if self._next_burst is not None:
                self._next_burst -= drop
                if self._next_burst < 0:
                    self._next_burst += ((-self._next_burst + BURST_BITS - 1) // BURST_BITS) * BURST_BITS
            if len(self._soft_all) > len(self._all_bits):
                self._soft_all = self._soft_all[-len(self._all_bits):]

    def _reset_acquisition(self):
        self._total_bits_dropped += len(self._all_bits)
        self.locked = False
        self._next_burst = None
        self.slot_phase = None
        self._sym_pos = None
        self._prev = None
        self.y = np.zeros(0, dtype=np.complex64)
        self._all_bits = np.zeros(0, dtype=np.int8)
        self._soft_all = np.zeros(0, dtype=np.float32)
        self._res = []
        self._p4 = []
        self.points = collections.deque(maxlen=1500)
        self._cfo_phase = 0.0
        self._rotation = 0.0
        self.freq_error_hz = 0.0
        self.quality = 0.0
        self.counts = {"normale 1": 0, "normale 2": 0, "synchro": 0}
        self.slot_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        self.burst_index = 0
        self.current_slot = None
        self.last_pdu = None
        self.bsch_ok = 0
        self.bsch_bad = 0
        self.cell = {}
        self.timeslot = None
        self.frame = None
        self.multiframe = None
        self._missed = 0
        self._burst_queue.clear()
        self._lock_sent = False
        self._cell_sent = None

    def process(self, z):
        if z is None or len(z) == 0:
            return []
        z = np.asarray(z, dtype=np.complex64).flatten()
        self.history.extend((20 * np.log10(np.abs(z[::8]) + 1e-12)).tolist())
        buf = np.concatenate([self._hist, z])
        y = np.convolve(buf, self._taps)[len(self._taps) - 1:len(buf)]   # len(z) échantillons
        self._hist = buf[-(len(self._taps) - 1):]
        self.y = np.concatenate([self.y, y])
        if len(self.y) > self.fs * 30:
            drop = int(len(self.y) - self.fs * 30)
            self.y = self.y[drop:]
            if self._sym_pos is not None:
                self._sym_pos -= drop
        self._demod()
        if self._sym_pos is not None:
            drop = max(0, int(self._sym_pos - self.sps))
            if drop:
                self.y = self.y[drop:]
                self._sym_pos -= drop
        self._scan_bursts()
        return []

    # ------------------------------------------------------------ démodulation
    def _demod(self):
        n = len(self.y)
        if self._sym_pos is None:
            phi = self._search_timing()
            if phi is None:
                return
            self._sym_pos = phi
            self._prev = None
        new = []
        soft = []
        while self._sym_pos + self.sps <= n:
            i = min(int(round(self._sym_pos)), n - 1)
            smp = self.y[i]
            if self._prev is not None:
                dc = smp * np.conj(self._prev)
                if abs(dc) > 1e-12:
                    self.points.append(dc / abs(dc))
                d_raw = float(np.angle(dc))
                d = _wrap(d_raw + self._rotation - self._cfo_phase)
                k = int(np.argmin(np.abs(_wrap(d - _STEPS))))
                res = float(_wrap(d - _STEPS[k]))
                self._res.append(res)
                new.append(_BITS[k][0])
                new.append(_BITS[k][1])
                conf = max(0.0, 1.0 - abs(res) / (np.pi / 4))
                mag = 4.0 * conf
                soft.append(mag if _BITS[k][0] == 0 else -mag)
                soft.append(mag if _BITS[k][1] == 0 else -mag)
                self._p4.append(dc ** 4)
            self._prev = smp
            self._sym_pos += self.sps
        if new:
            soft = np.asarray(soft, dtype=np.float32)
            self._soft_all = np.concatenate([self._soft_all, soft]) if len(self._soft_all) else soft
            self._bits(np.array(new, dtype=np.int8))
        if len(self._res) > 200:
            target = 0.0
            if len(self._p4) > 200:
                p4 = np.mean(np.asarray(self._p4[-20000:], dtype=np.complex128))
                target = _wrap(float(np.angle(p4)) - np.pi) / 4.0
                delta = _wrap(target - self._cfo_phase)
                delta = (delta + np.pi / 4) % (np.pi / 2) - np.pi / 4
                self._cfo_phase = _wrap(self._cfo_phase + 0.5 * delta)
                self.freq_error_hz = float(self._cfo_phase / (2 * np.pi) * self.baud)
            r = np.asarray(self._res[-20000:])
            self.quality = float(np.clip(1 - np.mean(np.abs(r)) / (np.pi / 4), 0, 1))
        if len(self._res) > 100000:
            self._res = self._res[-50000:]
        if len(self._p4) > 100000:
            self._p4 = self._p4[-50000:]

    def _search_timing(self):
        n = len(self.y)
        nsym = int((n - self.sps) // self.sps)
        if nsym < 700:
            return None
        nsym = min(nsym, 4000)

        def metric(phi):
            """Erreur moyenne de phase après décision : minimale à l'instant symbole."""
            idxs = np.minimum(np.round(phi + self.sps * np.arange(nsym)).astype(np.int64), n - 1)
            s = self.y[idxs]
            d = np.angle(s[1:] * np.conj(s[:-1]))
            kk = np.argmin(np.abs(_wrap(d[:, None] - _STEPS[None, :])), axis=1)
            return float(np.mean(np.abs(_wrap(d - _STEPS[kk]))))

        best_phi, best_val = 0.0, 1e9
        for k in range(48):
            phi = k * self.sps / 48.0
            v = metric(phi)
            if v < best_val:
                best_val, best_phi = v, phi
        for k in range(-6, 7):                   # affinement local
            phi = (best_phi + k * self.sps / 96.0) % self.sps
            v = metric(phi)
            if v < best_val:
                best_val, best_phi = v, phi
        idxs = np.minimum(np.round(best_phi + self.sps * np.arange(nsym)).astype(np.int64), n - 1)
        s = self.y[idxs]
        raw = np.angle(s[1:] * np.conj(s[:-1]))
        best_score = -1
        best_rotation = 0.0
        for rotation in (0.0, np.pi / 2, np.pi, -np.pi / 2):
            score = self._train_score(_d_to_bits(_wrap(raw + rotation)))
            if score > best_score:
                best_score, best_rotation = score, rotation
        if best_score < 5:
            return None
        self._rotation = best_rotation
        return best_phi

    @staticmethod
    def _train_score(bits):
        score = 0
        for tr in (TRAIN_NORMAL_1, TRAIN_NORMAL_2, TRAIN_SYNC):
            L = len(tr)
            if len(bits) < L:
                continue
            w = np.lib.stride_tricks.sliding_window_view(bits, L)
            score += int(((w == tr).sum(axis=1) >= L - 2).sum())
        return score

    # ------------------------------------------------------------- salves
    @staticmethod
    def _find_training(b, start, end):
        start = max(0, int(start))
        end = min(int(end), len(b))
        candidates = []
        for tr, offset, kind in (
            (TRAIN_SYNC, SYNC_TRAIN_START, "synchro"),
            (TRAIN_NORMAL_1, NORMAL_TRAIN_START, "normale 1"),
            (TRAIN_NORMAL_2, NORMAL_TRAIN_START, "normale 2"),
        ):
            length = len(tr)
            if end - start < length:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(b[start:end], length)
            matches = (windows == tr).sum(axis=1)
            found = np.nonzero(matches >= length - 1)[0]
            if len(found):
                candidates.append((start + int(found[0]), offset, kind))
        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])

    def _scan_bursts(self):
        b = self._all_bits
        n = len(b)
        if n < 300:
            return
        if self._next_burst is None:
            found = self._find_training(b, 0, n)
            if found is None:
                return
            position, offset, _ = found
            start = position - offset
            if start < 0:
                start += ((-start + BURST_BITS - 1) // BURST_BITS) * BURST_BITS
            self._next_burst = start
            self.slot_phase = start % BURST_BITS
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
                self._missed += 1
                if self.locked and self._missed >= MAX_MISSED_BURSTS:
                    self._reset_acquisition()
                    self._emit("Perte de porteuse TETRA")
                    return
                self._next_burst = start + BURST_BITS
                continue
            self.counts[kind] += 1
            self.burst_index += 1
            slot = (self.burst_index % 4) + 1
            self.current_slot = slot
            self.slot_counts[slot] = self.slot_counts.get(slot, 0) + 1
            self.last_pdu = {"kind": kind, "slot": slot, "bits": int(BURST_BITS)}
            if not self.locked and sum(self.counts.values()) >= 3:
                self.locked = True
                self._emit("Porteuse TETRA verrouillée (%d salves)" % sum(self.counts.values()))
            bsch_valid = False
            if kind == "synchro":
                bs = start + BSCH_START
                if bs >= 0 and bs + BSCH_LEN <= n:
                    info = None
                    if len(self._soft_all) >= bs + BSCH_LEN:
                        info = decode_bsch_soft(self._soft_all[bs:bs + BSCH_LEN])
                    if info is None:
                        info = decode_bsch(b[bs:bs + BSCH_LEN])
                    if info is None:
                        self.bsch_bad += 1
                    else:
                        self.bsch_ok += 1
                        bsch_valid = True
                        self.timeslot = info["timeslot"]
                        self.frame = info["frame"]
                        self.multiframe = info["multiframe"]
                        self.cell = info
                        key = (info["mcc"], info["mnc"], info["colour"])
                        if key != self._cell_sent:
                            self._cell_sent = key
                            self._emit("Cellule TETRA identifiée : pays %d, réseau %d, code couleur %d"
                                       % (info["mcc"], info["mnc"], info["colour"]))
            event = {
                "kind": kind,
                "slot": slot,
                "start": self._total_bits_dropped + start,
                "bsch_valid": bsch_valid,
                "bits": b[start:start + BURST_BITS].copy(),
                "soft": self._soft_all[start:start + BURST_BITS].copy()
                if len(self._soft_all) >= start + BURST_BITS else None,
                "cell": dict(self.cell) if self.cell else None,
                "frame": self.frame,
                "multiframe": self.multiframe,
            }
            self._burst_queue.append(event)
            if len(self._burst_queue) > 256:
                self._burst_queue.popleft()
            self._missed = 0
            self._next_burst = start + BURST_BITS

    def _emit(self, text):
        line = text + "\n"
        if line not in self.messages[-10:]:
            self.messages.append(line)
            if self.callback:
                self.callback(line)

    # ---------------------------------------------------------------- état
    def set_timeslot(self, ts):
        """Filtre d'affichage du timeslot (0 = auto)."""
        self.timeslot_filter = int(ts or 0)

    def take_bursts(self):
        """Retourne et vide les salves complètes découvertes depuis le dernier appel."""
        bursts = list(self._burst_queue)
        self._burst_queue.clear()
        return bursts

    def decode_voice(self):
        pipeline = getattr(self, "voice_pipeline", None)
        if pipeline is None:
            return np.zeros(0, dtype=np.float32)
        return pipeline.decode_voice()

    def get_ts_bits(self):
        """Derniers bits démodulés (pour l'affichage du panneau TETRA)."""
        return self._all_bits[-BURST_BITS:] if len(self._all_bits) else np.zeros(0, dtype=np.int8)

    def status(self):
        if self.locked:
            c = self.cell
            if c:
                cell = "cellule pays %d, réseau %d, code couleur %d, " % (c.get("mcc", 0), c.get("mnc", 0), c.get("colour", 0))
            else:
                cell = "cellule inconnue, "
            return ("Porteuse TETRA verrouillée : %s%d salves (trame %d bits), qualité %.0f%%, "
                    "erreur de fréquence %.0f Hz" % (cell, sum(self.counts.values()), BURST_BITS,
                                                      100 * self.quality, self.freq_error_hz))
        return "Pas de porteuse TETRA"

    def burst_rates(self):
        total_bits = self._total_bits_dropped + len(self._all_bits)
        sec = max(total_bits / (2 * self.baud), 1e-9)
        return {k: v / sec for k, v in self.counts.items()}


try:
    from sdr_dsp_tetra import TetraDemod as _CppTetraDemod
except ImportError:
    _CppTetraDemod = None


class TetraDecoder(PyTetraDecoder):
    def __init__(self, fs, callback=None):
        self.fs = float(fs)
        self.callback = callback
        self.thr_db = None
        self._bits = lambda bits: None
        self._impl = None
        if _CppTetraDemod is not None:
            self._impl = _CppTetraDemod(self.fs, self._dispatch_bits, self._dispatch_status)
            self.history = collections.deque(maxlen=1500)
        else:
            super().__init__(self.fs, callback)

    @property
    def history(self):
        impl = self.__dict__.get("_impl")
        if impl is not None:
            return collections.deque(impl.history, maxlen=1500)
        return self.__dict__.get("_history")

    @history.setter
    def history(self, value):
        self.__dict__["_history"] = value

    def _dispatch_bits(self, bits):
        self._bits(bits)

    def _dispatch_status(self, line):
        if self.callback is not None:
            self.callback(line)

    def process(self, z):
        if self._impl is None:
            return super().process(z)
        if z is None or len(z) == 0:
            return []
        samples = np.asarray(z, dtype=np.complex64).flatten()
        self._impl.process(samples)
        return []

    def __getattr__(self, name):
        impl = self.__dict__.get("_impl")
        if impl is not None:
            return getattr(impl, name)
        raise AttributeError(name)

    def set_timeslot(self, ts):
        if self._impl is not None:
            self._impl.set_timeslot(ts)
        else:
            super().set_timeslot(ts)

    def take_bursts(self):
        if self._impl is not None:
            return self._impl.take_bursts()
        return super().take_bursts()

    def get_ts_bits(self):
        if self._impl is not None:
            return self._impl.get_last_burst()
        return super().get_ts_bits()

    def status(self):
        if self._impl is not None:
            return self._impl.status()
        return super().status()

    def burst_rates(self):
        if self._impl is not None:
            return self._impl.burst_rates()
        return super().burst_rates()

    def reset(self):
        if self._impl is not None:
            self._impl.reset()
            self.history = collections.deque(maxlen=1500)
        else:
            super().__init__(self.fs, self.callback)


TETRADecoder = TetraDecoder
