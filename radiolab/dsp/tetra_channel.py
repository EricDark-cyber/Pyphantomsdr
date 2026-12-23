"""Décodage des canaux de trafic TETRA et extraction des trames de parole TCH/S.

Les conventions sont celles d'ETSI EN 300 395-2 : un slot complet contient
432 bits de type 4 et deux trames de parole de 137 bits. Les valeurs soft
positives représentent un bit 1 et les valeurs nulles sont des effacements.
"""
from __future__ import annotations

import numpy as np

from .tetra_viterbi import improved_viterbi

try:
    from sdr_dsp_tetra import decode_tch_slot_cpp as _cpp_decode_tch_slot
    from sdr_dsp_tetra import decode_tch_half_cpp as _cpp_decode_tch_half
except ImportError:
    _cpp_decode_tch_slot = None
    _cpp_decode_tch_half = None

SPEECH_BITS = 137
TCH_SLOT_BITS = 432
TCH_HALF_BITS = 216
BURST_BITS = 510
NDB_BLOCK1 = 14
NDB_BLOCK2 = 282
NDB_AACH1 = 230
NDB_AACH2 = 266
SB_AACH = 252

_SPEECH_ORDER = np.asarray([
    35, 36, 37, 38, 39, 40, 41, 42, 43, 47, 48, 56, 61, 62,
    63, 64, 65, 66, 67, 68, 69, 70, 74, 75, 83, 88, 89, 90,
    91, 92, 93, 94, 95, 96, 97, 101, 102, 110, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 128, 129, 137, 58, 85, 112, 54, 81,
    108, 135, 50, 77, 104, 131, 45, 72, 99, 126, 55, 82, 109, 136,
    5, 13, 34, 8, 16, 17, 22, 23, 24, 25, 26, 6, 14, 7,
    15, 60, 87, 114, 46, 73, 100, 127, 44, 71, 98, 125, 33, 49,
    76, 103, 130, 59, 86, 113, 57, 84, 111, 18, 19, 20, 21, 31,
    32, 53, 80, 107, 134, 1, 2, 3, 4, 9, 10, 11, 12, 27,
    28, 29, 30, 52, 79, 106, 133, 51, 78, 105, 132,
], dtype=np.int16) - 1

_P2_3 = (1, 2, 4)
_P8_18 = (1, 2, 3, 4, 5, 7, 8, 10, 11)
_P8_17 = (1, 2, 3, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23)
_GENERATORS = (0x1F, 0x1B, 0x15)
_SCRAMBLER_TAPS = sum(1 << bit for bit in (0, 1, 3, 4, 6, 7, 9, 10, 11, 15, 21, 22, 25, 31))
_RM_ROWS = (
    0x9B60, 0x2DE0, 0xFC20, 0xE03C, 0x983A, 0x5436, 0x2C2E,
    0xFFDF, 0x8339, 0x42B5, 0x21AD, 0x1273, 0x096B, 0x04E7,
)


def _parity(value):
    return bin(int(value)).count("1") & 1


def _punct_index(j, pattern, step, period):
    q = (j - 1) // step
    return period * q + pattern[j - 1 - step * q] - 1


def _output_bits(register):
    return tuple(_parity(register & generator) for generator in _GENERATORS)


_OUTPUTS = tuple(
    tuple(_output_bits((bit << 4) | state) for bit in (0, 1))
    for state in range(16)
)
_NEXT_STATES = tuple(
    tuple(((bit << 3) | (state >> 1)) & 0xF for bit in (0, 1))
    for state in range(16)
)


def _soft_values(values, soft=False):
    array = np.asarray(values, dtype=np.float64).flatten()
    if not soft and np.all((array == 0) | (array == 1)):
        return (array * 2.0 - 1.0) * 64.0
    return array


def _viterbi_speech(mother, k2):
    mother = np.asarray(mother, dtype=np.float64).flatten()
    if len(mother) != 3 * k2:
        raise ValueError("invalid speech mother-code length")
    metrics = [float("-inf")] * 16
    metrics[0] = 0.0
    history = []
    for k in range(k2):
        observed = mother[3 * k:3 * k + 3]
        next_metrics = [float("-inf")] * 16
        decisions = [None] * 16
        for state in range(16):
            previous_metric = metrics[state]
            if previous_metric == float("-inf"):
                continue
            for bit in (0, 1):
                expected = _OUTPUTS[state][bit]
                metric = previous_metric
                for j in range(3):
                    metric += observed[j] if expected[j] else -observed[j]
                next_state = _NEXT_STATES[state][bit]
                if metric > next_metrics[next_state]:
                    next_metrics[next_state] = metric
                    decisions[next_state] = (state, bit)
        metrics = next_metrics
        history.append(decisions)
    state = 0
    output = np.zeros(k2, dtype=np.uint8)
    for k in range(k2 - 1, -1, -1):
        decision = history[k][state]
        if decision is None:
            raise ValueError("no Viterbi path")
        previous, bit = decision
        output[k] = bit
        state = previous
    return output


def _speech_crc(bits, k1, parity, polynomial):
    register = 0
    mask = (1 << parity) - 1
    for i in range(k1 - 1, -1, -1):
        feedback = (int(bits[i]) ^ (register >> (parity - 1))) & 1
        register = (register << 1) & mask
        if feedback:
            register ^= polynomial
    return register


def _check_parity(t2, layout):
    class2_start, class2_bits, parity_bits, polynomial, overall = layout
    crc = _speech_crc(
        t2[class2_start:class2_start + class2_bits],
        class2_bits,
        parity_bits,
        polynomial,
    )
    parity_value = 0
    for i in range(parity_bits):
        expected = (crc >> i) & 1
        if int(t2[class2_start + class2_bits + i]) != expected:
            return False
        parity_value ^= expected
    if overall:
        for i in range(class2_bits):
            parity_value ^= int(t2[class2_start + i])
        if int(t2[class2_start + class2_bits + parity_bits]) != parity_value:
            return False
    return True


def _decode_full_type4(type4, soft=False):
    type4 = _soft_values(type4, soft=soft)
    if len(type4) != TCH_SLOT_BITS:
        raise ValueError("a full TCH/S slot must contain 432 bits")
    type3 = type4.reshape(18, 24).T.reshape(-1)
    class0, class1, k2 = 102, 112, 184
    n_class1, n_class2 = 168, 162
    c1 = type3[class0:class0 + n_class1]
    c2 = type3[class0 + n_class1:class0 + n_class1 + n_class2]
    mother = np.zeros(3 * k2, dtype=np.float64)
    for j in range(1, n_class1 + 1):
        mother[_punct_index(j, _P2_3, 3, 6)] = c1[j - 1]
    offset = 3 * class1
    for j in range(1, n_class2 + 1):
        mother[offset + _punct_index(j, _P8_18, 9, 12)] = c2[j - 1]
    decoded = _viterbi_speech(mother, k2)
    t2 = np.zeros(286, dtype=np.uint8)
    t2[:class0] = (type3[:class0] > 0).astype(np.uint8)
    t2[class0:] = decoded
    frame_a = np.zeros(SPEECH_BITS, dtype=np.uint8)
    frame_b = np.zeros(SPEECH_BITS, dtype=np.uint8)
    for i in range(SPEECH_BITS):
        frame_a[_SPEECH_ORDER[i]] = t2[2 * i]
        frame_b[_SPEECH_ORDER[i]] = t2[2 * i + 1]
    crc_ok = _check_parity(t2, (214, 60, 7, 0x09, True))
    return frame_a, frame_b, crc_ok


def _deinterleave_half(type4):
    output = np.zeros(TCH_HALF_BITS, dtype=np.float64)
    index = 0
    for i in range(TCH_HALF_BITS):
        index = (index + 101) % TCH_HALF_BITS
        output[i] = type4[index]
    return output


def _decode_half_type4(type4, soft=False):
    type4 = _soft_values(type4, soft=soft)
    if len(type4) != TCH_HALF_BITS:
        raise ValueError("a half TCH/S slot must contain 216 bits")
    type3 = _deinterleave_half(type4)
    class0, class1, k2 = 51, 56, 94
    n_class1, n_class2 = 84, 81
    c1 = type3[class0:class0 + n_class1]
    c2 = type3[class0 + n_class1:class0 + n_class1 + n_class2]
    mother = np.zeros(3 * k2, dtype=np.float64)
    for j in range(1, n_class1 + 1):
        mother[_punct_index(j, _P2_3, 3, 6)] = c1[j - 1]
    offset = 3 * class1
    for j in range(1, n_class2 + 1):
        mother[offset + _punct_index(j, _P8_17, 17, 24)] = c2[j - 1]
    decoded = _viterbi_speech(mother, k2)
    t2 = np.zeros(145, dtype=np.uint8)
    t2[:class0] = (type3[:class0] > 0).astype(np.uint8)
    t2[class0:] = decoded
    frame = np.zeros(SPEECH_BITS, dtype=np.uint8)
    for i in range(SPEECH_BITS):
        frame[_SPEECH_ORDER[i]] = t2[i]
    crc_ok = _check_parity(t2, (107, 30, 4, 0x03, False))
    return frame, crc_ok


def decode_tch_slot(type4, soft=False):
    """Retourne les deux trames ``(bits, bfi, crc_ok)`` d'un slot complet."""
    values = np.asarray(type4).flatten()
    if _cpp_decode_tch_slot is not None:
        return _cpp_decode_tch_slot(values, soft=soft)
    frame_a, frame_b, crc_ok = _decode_full_type4(values, soft=soft)
    return [
        {"bits": frame_a, "bfi": not crc_ok, "crc_ok": crc_ok, "index": 0},
        {"bits": frame_b, "bfi": not crc_ok, "crc_ok": crc_ok, "index": 1},
    ]


def decode_tch_half(type4, soft=False):
    """Décode le demi-slot de parole présent dans le second bloc."""
    values = np.asarray(type4).flatten()
    if _cpp_decode_tch_half is not None:
        return _cpp_decode_tch_half(values, soft=soft)
    frame, crc_ok = _decode_half_type4(values, soft=soft)
    return {"bits": frame, "bfi": not crc_ok, "crc_ok": crc_ok, "index": 1}


def decode_tch_block(raw_bits):
    """Compatibilité : retourne la première trame valide d'un slot de 432 bits."""
    values = np.asarray(raw_bits).flatten()
    if len(values) != TCH_SLOT_BITS:
        return None
    is_soft = bool(np.any((values != 0) & (values != 1)))
    frames = decode_tch_slot(values, soft=is_soft)
    for frame in frames:
        if not frame["bfi"]:
            return frame["bits"].tolist()
    return None


def descramble(bits, init=0x3):
    taps = (32, 26, 23, 22, 16, 12, 11, 10, 8, 7, 5, 4, 2, 1)
    state = init & 0xFFFFFFFF
    output = np.zeros(len(bits), dtype=np.int8)
    for i in range(len(bits)):
        bit = 0
        for tap in taps:
            bit ^= (state >> (32 - tap)) & 1
        state = (state >> 1) | (bit << 31)
        output[i] = int(bits[i]) ^ bit
    return output


def deinterleave(bits, k=432, a=103):
    values = np.asarray(bits)
    if len(values) < k:
        return values
    output = np.zeros(len(values), dtype=values.dtype)
    index = 0
    for i in range(k):
        index = (index + a) % k
        output[i] = values[index]
    return output


def viterbi_decode(bits, rate="2/3"):
    return improved_viterbi(bits, rate)


def crc16_tetra(bits):
    crc = 0xFFFF
    for bit in bits:
        feedback = ((crc >> 15) & 1) ^ int(bit)
        crc = (crc << 1) & 0xFFFF
        if feedback:
            crc ^= 0x1021
    return crc


def _cell_values(cell):
    if isinstance(cell, dict):
        return int(cell["mcc"]), int(cell["mnc"]), int(cell["colour"])
    return int(cell[0]), int(cell[1]), int(cell[2])


def scrambler_sequence(mcc, mnc=None, colour=None, n=432):
    if mnc is None:
        mcc, mnc, colour = _cell_values(mcc)
    colour_code = ((int(mcc) & 0x3FF) << 20) | ((int(mnc) & 0x3FFF) << 6) | (int(colour) & 0x3F)
    state = 3 << 30
    for i in range(30):
        if colour_code & (1 << (29 - i)):
            state |= 1 << i
    sequence = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        bit = _parity(state & _SCRAMBLER_TAPS)
        state = ((state << 1) & 0xFFFFFFFF) | bit
        sequence[i] = bit
    return sequence


def _rm_parity(data):
    value = 0
    for i, row in enumerate(_RM_ROWS):
        if data & (1 << (13 - i)):
            value ^= row
    return value


def _rm_encode(data):
    return ((data & 0x3FFF) << 16) | _rm_parity(data)


def _make_rm_tables():
    single = {}
    pairs = {}
    for i in range(30):
        syndrome = _RM_ROWS[i] if i < 14 else 1 << (29 - i)
        single[syndrome] = (i,)
    for i in range(30):
        first = _RM_ROWS[i] if i < 14 else 1 << (29 - i)
        for j in range(i + 1, 30):
            second = _RM_ROWS[j] if j < 14 else 1 << (29 - j)
            pairs[first ^ second] = (i, j)
    return single, pairs


_RM_SINGLE, _RM_PAIRS = _make_rm_tables()


def decode_aach(bits, cell):
    """Décode le mot RM(30,14) de l'AACH, ou retourne ``None``."""
    hard = np.asarray(bits).flatten()
    if len(hard) != 30:
        return None
    sequence = scrambler_sequence(cell, n=30)
    codeword = 0
    for bit, scrambling in zip(hard, sequence):
        codeword = (codeword << 1) | ((int(bit) & 1) ^ int(scrambling))
    data = (codeword >> 16) & 0x3FFF
    syndrome = _rm_parity(data) ^ (codeword & 0xFFFF)
    if syndrome == 0:
        return data
    positions = _RM_SINGLE.get(syndrome) or _RM_PAIRS.get(syndrome)
    if positions is None:
        return None
    for position in positions:
        if position < 14:
            data ^= 1 << (13 - position)
    return data


def aach_usage(data, frame=None):
    if data is None or frame == 18:
        return None
    header = (data >> 12) & 3
    if header == 0:
        return 2
    return (data >> 6) & 0x3F


class TrafficChannelDecoder:
    """Extrait les trames TCH/S des salves normales et suit leur timeslot."""

    def __init__(self):
        self.cell = None
        self.timeslot = None
        self.frame = None
        self.multiframe = None
        self._last_start = None
        self._usage = {1: None, 2: None, 3: None, 4: None}
        self._hold = {1: 0, 2: 0, 3: 0, 4: 0}
        self.aach_ok = 0
        self.aach_bad = 0
        self.crc_ok = 0
        self.crc_bad = 0

    def _set_cell(self, info, sync=False):
        if not info:
            return
        self.cell = dict(info)
        if sync or self.timeslot is None:
            if info.get("timeslot") in (1, 2, 3, 4):
                self.timeslot = int(info["timeslot"])
                self.frame = int(info.get("frame") or 1)
                self.multiframe = int(info.get("multiframe") or 1)

    def _advance(self, count=1):
        for _ in range(max(1, count)):
            if self.timeslot is None:
                return
            self.timeslot = self.timeslot % 4 + 1
            if self.timeslot == 1 and self.frame is not None:
                if self.frame == 18:
                    self.frame = 1
                    self.multiframe = (self.multiframe or 1) % 60 + 1
                else:
                    self.frame += 1

    def _traffic_allowed(self):
        if self.timeslot is None or self.frame == 18:
            return False
        usage = self._usage[self.timeslot]
        if usage is not None and usage < 4:
            self._hold[self.timeslot] = 0
            return False
        if usage is None or self._hold[self.timeslot] >= 3:
            return False
        self._hold[self.timeslot] += 1
        return True

    def _update_aach(self, bits, sync=False):
        if self.cell is None or self.timeslot is None:
            return False
        if bits is None:
            self.aach_bad += 1
            return False if sync else self._traffic_allowed()
        if sync:
            if len(bits) < SB_AACH + 30:
                self.aach_bad += 1
                return False
            raw = bits[SB_AACH:SB_AACH + 30]
        else:
            if len(bits) < BURST_BITS:
                self.aach_bad += 1
                return self._traffic_allowed()
            raw = np.concatenate((bits[NDB_AACH1:NDB_AACH1 + 14], bits[NDB_AACH2:NDB_AACH2 + 16]))
        data = decode_aach(raw, self.cell)
        if data is None:
            self.aach_bad += 1
            return False if sync else self._traffic_allowed()
        self.aach_ok += 1
        usage = aach_usage(data, self.frame)
        self._usage[self.timeslot] = usage
        self._hold[self.timeslot] = 0
        return usage is not None and usage >= 4

    def _payload(self, bits, soft):
        hard = np.concatenate((bits[NDB_BLOCK1:NDB_BLOCK1 + 216], bits[NDB_BLOCK2:NDB_BLOCK2 + 216]))
        if soft is not None and len(soft) == BURST_BITS:
            soft_payload = -np.asarray(soft, dtype=np.float64).flatten()[
                np.concatenate((np.arange(NDB_BLOCK1, NDB_BLOCK1 + 216), np.arange(NDB_BLOCK2, NDB_BLOCK2 + 216)))
            ]
        else:
            soft_payload = (hard.astype(np.float64) * 2.0 - 1.0) * 64.0
        sequence = scrambler_sequence(self.cell, n=TCH_SLOT_BITS)
        hard = hard ^ sequence
        soft_payload = soft_payload * (1.0 - 2.0 * sequence)
        return hard, soft_payload

    def _half_payload(self, bits, soft):
        hard = bits[NDB_BLOCK2:NDB_BLOCK2 + 216]
        if soft is not None and len(soft) == BURST_BITS:
            soft_payload = -np.asarray(soft, dtype=np.float64).flatten()[NDB_BLOCK2:NDB_BLOCK2 + 216]
        else:
            soft_payload = (hard.astype(np.float64) * 2.0 - 1.0) * 64.0
        sequence = scrambler_sequence(self.cell, n=TCH_HALF_BITS)
        return hard ^ sequence, soft_payload * (1.0 - 2.0 * sequence)

    def feed_burst(self, burst, kind=None, start=None, cell=None, soft=None):
        """Consomme un événement de salve et retourne les trames de parole."""
        frame = None
        multiframe = None
        bsch_valid = True
        if isinstance(burst, dict):
            bits = np.asarray(burst.get("bits", []), dtype=np.int8).flatten()
            kind = burst.get("kind", kind)
            start = burst.get("start", start)
            cell = burst.get("cell", burst.get("cell_info", cell))
            soft = burst.get("soft", soft)
            frame = burst.get("frame")
            multiframe = burst.get("multiframe")
            bsch_valid = bool(burst.get("bsch_valid", True))
        else:
            bits = np.asarray(burst, dtype=np.int8).flatten()
        sync = kind == "synchro"
        had_timeslot = self.timeslot is not None
        if cell and not isinstance(cell, dict):
            cell = {"mcc": cell[0], "mnc": cell[1], "colour": cell[2]}
        if cell and (not sync or bsch_valid):
            self._set_cell(cell, sync=sync)
        if start is None:
            start = self._last_start + BURST_BITS if self._last_start is not None else None
        if sync:
            if bsch_valid and cell and cell.get("timeslot") in (1, 2, 3, 4):
                self._set_cell(cell, sync=True)
                if frame is not None:
                    self.frame = int(frame)
                if multiframe is not None:
                    self.multiframe = int(multiframe)
                self._update_aach(bits, sync=True)
            else:
                self._advance()
            self._last_start = start
            return []
        if self._last_start is not None and start is not None:
            delta = max(1, int(round((start - self._last_start) / float(BURST_BITS))))
        else:
            delta = 1
        if had_timeslot or self._last_start is not None:
            self._advance(delta)
        self._last_start = start
        if self.cell is None or self.timeslot is None or len(bits) < BURST_BITS:
            return []
        if not self._update_aach(bits):
            return []
        hard, soft_payload = self._payload(bits, soft)
        try:
            frames = None
            valid = False
            if kind != "normale 2":
                frames = decode_tch_slot(soft_payload, soft=True)
                valid = not frames[0]["bfi"]
            if not valid and kind != "normale 1":
                _, half_soft = self._half_payload(bits, soft)
                half = decode_tch_half(half_soft, soft=True)
                if not half["bfi"]:
                    empty = np.zeros(SPEECH_BITS, dtype=np.uint8)
                    frames = [
                        {"bits": empty, "bfi": True, "crc_ok": False, "index": 0},
                        half,
                    ]
                    valid = True
            if frames is None:
                frames = [
                    {"bits": np.zeros(SPEECH_BITS, dtype=np.uint8), "bfi": True, "crc_ok": False, "index": i}
                    for i in (0, 1)
                ]
            if valid:
                self.crc_ok += 1
            else:
                self.crc_bad += 1
        except (ValueError, IndexError):
            self.crc_bad += 1
            frames = [
                {"bits": np.zeros(SPEECH_BITS, dtype=np.uint8), "bfi": True, "crc_ok": False, "index": i}
                for i in (0, 1)
            ]
        for frame in frames:
            frame["timeslot"] = self.timeslot
            frame["frame"] = self.frame
            frame["usage"] = self._usage[self.timeslot]
        return frames

    def feed(self, ts, bits, soft=None):
        """Ancien point d'entrée pour un slot déjà désembrouillé de 432 bits."""
        values = np.asarray(bits if soft is None else soft).flatten()
        if len(values) != TCH_SLOT_BITS:
            return None
        frames = decode_tch_slot(values, soft=soft is not None)
        valid = [frame["bits"].tolist() for frame in frames if not frame["bfi"]]
        return valid or None

    def reset(self):
        self.cell = None
        self.timeslot = None
        self.frame = None
        self.multiframe = None
        self._last_start = None
        self._usage = {1: None, 2: None, 3: None, 4: None}
        self._hold = {1: 0, 2: 0, 3: 0, 4: 0}
        self.aach_ok = 0
        self.aach_bad = 0
        self.crc_ok = 0
        self.crc_bad = 0
