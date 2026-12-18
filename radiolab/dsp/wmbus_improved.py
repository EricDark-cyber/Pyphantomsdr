"""wireless M-Bus (EN 13757-4) amélioré — modes T1 et C1.

Améliorations :
- Décision souple (soft) 3-out-of-6 pour T1
- Correction de fréquence fine
- Suppression des doublons
- Interprétation basique DIF/VIF
- Métriques de qualité
"""
import collections
import queue
import threading
import time
import numpy as np

from .filters import PolyDDC

F_TC = 868.95e6
CHIP_RATE = 100e3
DEVIATION = 50e3
SYNC = (0, 0, 0, 0, 1, 1, 1, 1, 0, 1)
C1_A, C1_B = 0x54CD, 0x543D
CODE_3OF6 = (0x16, 0x0D, 0x0E, 0x0B, 0x1C, 0x19, 0x1A, 0x13,
             0x2C, 0x25, 0x26, 0x23, 0x34, 0x31, 0x32, 0x29)

_CODE_BITS = np.array([[(c >> (5 - k)) & 1 for k in range(6)] for c in CODE_3OF6], dtype=np.uint8)
_CODE_SIGNS = (2.0 * _CODE_BITS - 1.0).astype(np.float32)

def _make_crc_table():
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x3D65) if crc & 0x8000 else (crc << 1)
        table.append(crc & 0xFFFF)
    return table

_CRC_TABLE = _make_crc_table()

def crc16(data):
    crc = 0
    for b in data:
        crc = ((crc << 8) ^ _CRC_TABLE[((crc >> 8) ^ b) & 0xFF]) & 0xFFFF
    return (~crc) & 0xFFFF

def strip_crc_a(raw):
    if len(raw) < 12:
        return raw, False
    ok = True
    out = bytearray()
    i = 0
    while i < len(raw):
        block = 16 if i > 0 else 10
        end = min(i + block, len(raw) - 2)
        if end <= i:
            break
        chunk = raw[i:end]
        crc_got = (raw[end] << 8) | raw[end + 1]
        if crc_got != crc16(chunk):
            ok = False
        out.extend(chunk)
        i = end + 2
    return bytes(out), ok

def soft_3of6(chips):
    if len(chips) < 6:
        return 0, 0.0
    best_score = -1e9
    best_nibble = 0
    for nibble, signs in enumerate(_CODE_SIGNS):
        score = float(np.dot(chips[:6], signs))
        if score > best_score:
            best_score = score
            best_nibble = nibble
    return best_nibble, best_score / 6.0

def parse_simple_payload(data):
    result = {}
    i = 0
    while i + 1 < len(data):
        dif = data[i]
        vif = data[i + 1]
        i += 2
        length = {1: 1, 2: 2, 4: 4, 7: 8}.get(dif & 0x0F, 4)
        if i + length > len(data):
            break
        value = int.from_bytes(data[i:i + length], 'little')
        i += length
        if 0x10 <= vif <= 0x17:
            scale = 10 ** (vif - 0x13)
            result['volume_m3'] = value * scale
    return result

class WMBusDecoder:
    def __init__(self, fs, center_hz, accept, emit=None, confirm=None, channel_hz=F_TC):
        self.fs = fs
        self.center_hz = center_hz
        self.accept = accept
        self.emit = emit
        self.confirm = confirm
        self.ddc = PolyDDC(fs, 500e3, center_hz - channel_hz, 150e3)
        self._seen = collections.deque(maxlen=64)

    def process(self, iq):
        z = self.ddc.process(iq)
        if len(z) < 100:
            return []
        power = np.abs(z) ** 2
        noise = np.percentile(power, 20)
        thresh = noise * 4.0
        bursts = self._find_bursts(z, power, thresh)
        msgs = []
        for b in bursts:
            msg = self._decode_burst(b)
            if msg and self._is_new(msg):
                msgs.append(msg)
        return msgs

    def _find_bursts(self, z, power, thresh):
        above = power > thresh
        starts = np.where(np.diff(above.astype(int)) == 1)[0]
        ends = np.where(np.diff(above.astype(int)) == -1)[0]
        return [z[s:e] for s, e in zip(starts, ends) if e - s > 50]

    def _decode_burst(self, z):
        disc = np.angle(z[1:] * np.conj(z[:-1]))
        win = max(1, int(500e3 / CHIP_RATE))
        soft = np.convolve(disc, np.ones(win) / win, mode='valid')
        soft = soft - np.mean(soft[:40]) if len(soft) > 40 else soft
        pos, pol = self._find_sync(soft)
        if pos < 0:
            return None
        chips = soft[pos:] * pol
        for mode in ('T1', 'C1'):
            frame, ok, info = self._try_mode(chips, mode)
            if ok and frame and (not self.accept or self.accept(frame[:10])):
                if self.confirm and not self.confirm(frame):
                    continue
                payload = parse_simple_payload(frame[11:]) if len(frame) > 11 else {}
                return {
                    'mode': mode, 'frame': frame, 'crc_ok': True,
                    'level_db': 20 * np.log10(np.mean(np.abs(z)) + 1e-12),
                    'payload': payload, 'time_s': time.time(), **info
                }
        return None

    def _find_sync(self, soft):
        pattern = np.array(SYNC, dtype=np.float32) * 2 - 1
        best, best_pos, best_pol = -1, -1, 1
        for pol in (1, -1):
            corr = np.correlate(soft * pol, pattern, mode='valid')
            if len(corr):
                idx = int(np.argmax(corr))
                if corr[idx] > best:
                    best, best_pos, best_pol = corr[idx], idx + len(pattern), pol
        return (best_pos, best_pol) if best > 4 else (-1, 1)

    def _try_mode(self, chips, mode):
        if mode == 'T1':
            return self._read_t1_soft(chips)
        return self._read_c1(chips)

    def _read_t1_soft(self, chips):
        nibbles, confs = [], []
        i = 0
        while i + 6 <= len(chips) and len(nibbles) < 40:
            n, c = soft_3of6(chips[i:i+6])
            nibbles.append(n)
            confs.append(c)
            i += 6
        if len(nibbles) < 20:
            return None, False, {}
        data = bytearray()
        for k in range(0, len(nibbles)-1, 2):
            data.append((nibbles[k] << 4) | nibbles[k+1])
        cleaned, ok = strip_crc_a(bytes(data))
        return cleaned, ok, {'avg_conf': float(np.mean(confs)) if confs else 0}

    def _read_c1(self, chips):
        bits = (chips > 0).astype(np.uint8)
        if len(bits) < 80:
            return None, False, {}
        data = np.packbits(bits[: (len(bits)//8)*8 ])
        cleaned, ok = strip_crc_a(bytes(data))
        return cleaned, ok, {}

    def _is_new(self, msg):
        key = msg['frame'][:12].hex() if len(msg.get('frame', b'')) >= 12 else ''
        if key in self._seen:
            return False
        self._seen.append(key)
        return True
