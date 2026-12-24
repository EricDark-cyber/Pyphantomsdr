"""M17 4-FSK packet and link-setup decoder.

The input of :class:`M17Decoder` is an FM discriminator signal in Hz for real
samples, or complex baseband I/Q samples.  The protocol functions also accept
one normalized symbol per call, which is useful for deterministic tests.
"""
from __future__ import annotations

import collections
import math

import numpy as np

SYMBOL_RATE = 4800
SYMBOLS_PER_FRAME = 192
PAYLOAD_SYMBOLS = 184
SYNC_PATTERNS = {
    "LSF": np.array([3, 3, 3, 3, -3, -3, 3, -3], dtype=np.float64),
    "STR": np.array([-3, -3, -3, -3, 3, 3, -3, 3], dtype=np.float64),
    "PKT": np.array([3, -3, 3, 3, -3, -3, -3, -3], dtype=np.float64),
    "BERT": np.array([-3, 3, -3, -3, 3, 3, 3, 3], dtype=np.float64),
}
PUNCTURE = {
    "LSF": np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
                     1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
                     1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
                     1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1], dtype=np.uint8),
    "PKT": np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.uint8),
    "STR": np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=np.uint8),
}
RANDOMIZER = np.array([
    0xD6, 0xB5, 0xE2, 0x30, 0x82, 0xFF, 0x84, 0x62, 0xBA, 0x4E, 0x96,
    0x90, 0xD8, 0x98, 0xDD, 0x5D, 0x0C, 0xC8, 0x52, 0x43, 0x91, 0x1D,
    0xF8, 0x6E, 0x68, 0x2F, 0x35, 0xDA, 0x14, 0xEA, 0xCD, 0x76, 0x19,
    0x8D, 0xD5, 0x80, 0xD1, 0x33, 0x87, 0x13, 0x57, 0x18, 0x2D, 0x29,
    0x78, 0xC3,
], dtype=np.uint8)
_interleaver_index = np.arange(PAYLOAD_SYMBOLS * 2, dtype=np.int64)
INTERLEAVER = (45 * _interleaver_index + 92 * _interleaver_index ** 2) % (PAYLOAD_SYMBOLS * 2)
CALL_ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-/."
U40_9 = 40 ** 9
U40_9_8 = U40_9 + 40 ** 8


def crc_m17(data) -> int:
    crc = 0xFFFF
    for value in bytes(data):
        crc ^= value << 8
        for _ in range(8):
            crc <<= 1
            if crc & 0x10000:
                crc = (crc ^ 0x5935) & 0xFFFF
    return crc & 0xFFFF


def encode_callsign(text: str) -> bytes:
    text = text.upper()
    if text == "@ALL":
        value = 0xFFFFFFFFFFFF
    else:
        if not text or len(text) > 9 or (text.startswith("#") and len(text) > 9):
            raise ValueError("invalid M17 address")
        start = 1 if text.startswith("#") else 0
        value = 0
        for char in reversed(text[start:]):
            try:
                digit = CALL_ALPHABET.index(char)
            except ValueError as exc:
                raise ValueError("invalid M17 address character") from exc
            value = value * 40 + digit
        if value == 0:
            raise ValueError("empty M17 address")
        if start:
            value += U40_9
    return value.to_bytes(6, "big")


def decode_callsign(data) -> str:
    raw = bytes(data)
    if len(raw) != 6:
        raise ValueError("an M17 address contains six bytes")
    value = int.from_bytes(raw, "big")
    if value == 0xFFFFFFFFFFFF:
        return "@ALL"
    start = ""
    if value >= U40_9:
        if value > U40_9 and value < U40_9_8:
            start = "#"
            value -= U40_9
        else:
            return ""
    chars = []
    while value:
        value, digit = divmod(value, 40)
        chars.append(CALL_ALPHABET[digit])
    return start + "".join(chars)


def _bits_from_bytes(data) -> np.ndarray:
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    return ((raw[:, None] >> np.arange(7, -1, -1)) & 1).astype(np.uint8).ravel()


def _bytes_from_bits(bits) -> bytes:
    values = np.asarray(bits, dtype=np.uint8).ravel()
    if len(values) % 8:
        values = np.pad(values, (0, 8 - len(values) % 8))
    values = values.reshape(-1, 8)
    weights = (1 << np.arange(7, -1, -1, dtype=np.uint16))
    return (values * weights).sum(axis=1).astype(np.uint8).tobytes()


def _encode_convolutional(data: bytes, kind: str) -> np.ndarray:
    source = _bits_from_bytes(data)
    steps = len(source) + 4
    pattern = PUNCTURE[kind]
    output = []
    puncture_index = 0
    state = 0
    for step in range(steps):
        bit = int(source[step]) if step < len(source) else 0
        g1 = bit ^ ((state >> 2) & 1) ^ ((state >> 3) & 1)
        g2 = bit ^ (state & 1) ^ ((state >> 1) & 1) ^ ((state >> 3) & 1)
        state = ((state << 1) | bit) & 0xF
        for value in (g1, g2):
            if pattern[puncture_index]:
                output.append(value)
            puncture_index = (puncture_index + 1) % len(pattern)
    return np.asarray(output, dtype=np.uint8)


def _symbols_from_encoded(encoded: np.ndarray) -> np.ndarray:
    randomized = np.empty(PAYLOAD_SYMBOLS * 2, dtype=np.uint8)
    for index in range(PAYLOAD_SYMBOLS):
        byte = int(RANDOMIZER[index // 4]) << (2 * (index % 4))
        randomized[2 * index] = encoded[INTERLEAVER[2 * index]] ^ ((byte >> 7) & 1)
        randomized[2 * index + 1] = encoded[INTERLEAVER[2 * index + 1]] ^ ((byte >> 6) & 1)
    constellation = np.array([1, 3, -1, -3], dtype=np.float64)
    return constellation[(randomized[0::2] * 2 + randomized[1::2]).astype(np.int64)]


def encode_lsf_symbols(lsf: bytes) -> np.ndarray:
    if len(lsf) != 30:
        raise ValueError("an M17 LSF contains 30 bytes")
    return _symbols_from_encoded(_encode_convolutional(lsf, "LSF"))


def encode_packet_symbols(frame: bytes) -> np.ndarray:
    if len(frame) != 26:
        raise ValueError("an M17 packet frame contains 26 bytes")
    return _symbols_from_encoded(_encode_convolutional(frame, "PKT"))


def _soft_bits(symbols: np.ndarray) -> np.ndarray:
    x = np.asarray(symbols, dtype=np.float64).ravel()
    if len(x) != PAYLOAD_SYMBOLS:
        raise ValueError("an M17 payload contains 184 symbols")
    b1 = np.clip(0.5 - x / 2.0, 0.0, 1.0)
    b0 = np.zeros(PAYLOAD_SYMBOLS, dtype=np.float64)
    high = x >= 1.0
    low = x <= -1.0
    b0[high] = np.clip((x[high] - 1.0) / 2.0, 0.0, 1.0)
    b0[low] = np.clip((-1.0 - x[low]) / 2.0, 0.0, 1.0)
    for index in range(PAYLOAD_SYMBOLS):
        byte = (int(RANDOMIZER[index // 4]) << (2 * (index % 4))) & 0xFF
        if byte & 0x80:
            b1[index] = 1.0 - b1[index]
        if byte & 0x40:
            b0[index] = 1.0 - b0[index]
    result = np.empty(PAYLOAD_SYMBOLS * 2, dtype=np.float64)
    result[INTERLEAVER[0::2]] = b1
    result[INTERLEAVER[1::2]] = b0
    return result


def _depuncture(soft: np.ndarray, steps: int, kind: str) -> np.ndarray:
    pattern = PUNCTURE[kind]
    result = np.full(steps * 2, 0.5, dtype=np.float64)
    source = 0
    for index in range(steps * 2):
        if pattern[index % len(pattern)]:
            if source < len(soft):
                result[index] = soft[source]
                source += 1
    return result


def _viterbi(soft: np.ndarray, kind: str, input_bits: int) -> tuple[bytes, float]:
    steps = input_bits + 4
    full = _depuncture(soft, steps, kind)
    states = np.arange(16, dtype=np.int64)
    bits = np.array([0, 1], dtype=np.int64)
    next_states = ((states[:, None] << 1) | bits[None, :]) & 0xF
    g1 = bits[None, :] ^ ((states[:, None] >> 2) & 1) ^ ((states[:, None] >> 3) & 1)
    g2 = bits[None, :] ^ (states[:, None] & 1) ^ ((states[:, None] >> 1) & 1) ^ ((states[:, None] >> 3) & 1)
    metrics = np.full(16, np.inf, dtype=np.float64)
    metrics[0] = 0.0
    previous = np.zeros((steps, 16), dtype=np.int64)
    decisions = np.zeros((steps, 16), dtype=np.int64)
    previous_states = np.arange(16, dtype=np.int64) >> 1
    for step in range(steps):
        p0, p1 = full[2 * step], full[2 * step + 1]
        branch = np.where(g1, 1.0 - p0, p0) + np.where(g2, 1.0 - p1, p1)
        current = np.empty(16, dtype=np.float64)
        for state in range(16):
            bit = state & 1
            base = state >> 1
            candidates = (metrics[base] + branch[base, bit], metrics[base + 8] + branch[base + 8, bit])
            if candidates[0] <= candidates[1]:
                current[state] = candidates[0]
                previous[step, state] = base
            else:
                current[state] = candidates[1]
                previous[step, state] = base + 8
            decisions[step, state] = bit
        metrics = current
    decoded = np.zeros(steps, dtype=np.uint8)
    state = 0
    for step in range(steps - 1, -1, -1):
        decoded[step] = decisions[step, state]
        state = previous[step, state]
    return _bytes_from_bits(decoded[:input_bits]), float(metrics[0] / max(steps, 1))


def decode_lsf_symbols(symbols: np.ndarray) -> dict | None:
    raw, cost = _viterbi(_soft_bits(symbols), "LSF", 240)
    if len(raw) != 30 or crc_m17(raw) != 0:
        return None
    return {
        "kind": "LSF",
        "dst": decode_callsign(raw[:6]),
        "src": decode_callsign(raw[6:12]),
        "type": int.from_bytes(raw[12:14], "big"),
        "meta": raw[14:28],
        "crc": int.from_bytes(raw[28:30], "big"),
        "raw": raw,
        "cost": cost,
    }


def decode_packet_symbols(symbols: np.ndarray) -> dict | None:
    raw, cost = _viterbi(_soft_bits(symbols), "PKT", 206)
    if len(raw) != 26:
        return None
    metadata = raw[25]
    return {
        "kind": "PKT",
        "data": raw[:25],
        "eof": bool(metadata & 0x80),
        "counter": (metadata >> 2) & 0x1F,
        "raw": raw,
        "cost": cost,
    }


def _sync_matches(values: np.ndarray, pattern: np.ndarray) -> list[dict]:
    if len(values) < 8:
        return []
    centered = pattern - pattern.mean()
    denominator = float(np.dot(centered, centered))
    dots = np.correlate(values, centered, mode="valid")
    sums = np.convolve(values, np.ones(8), mode="valid")
    squares = np.convolve(values * values, np.ones(8), mode="valid")
    variance = np.maximum(squares - sums * sums / 8.0, 1e-12)
    correlation = dots / np.sqrt(variance * denominator)
    scale = dots / denominator
    offset = (sums - scale * pattern.sum()) / 8.0
    indexes = np.flatnonzero((correlation > 0.90) & (scale > 0.20) & (scale < 4.0) & (variance > 1e-8))
    return [{"index": int(index), "score": float(correlation[index]),
             "scale": float(scale[index]), "offset": float(offset[index])}
            for index in indexes]


class M17Decoder:
    def __init__(self, fs=48000, center=None, emit=None, buffer_seconds=4.0, input_scale=None):
        self.fs = float(fs)
        self.center = center
        self.emit = emit
        self.input_scale = input_scale
        self.baud = SYMBOL_RATE
        self.sps = self.fs / self.baud
        if self.sps < 1.0:
            raise ValueError("M17 requires at least 4800 samples/s")
        self.messages = []
        self.events = []
        self.buf = np.zeros(0, dtype=np.float64)
        self._total = 0
        self._buf_start = 0
        self._previous_iq = None
        self._seen = collections.deque(maxlen=4096)
        self._seen_set = set()
        self._packet_frames = {}
        self._packet_owner = None
        self._buffer_samples = max(int(self.fs * buffer_seconds), int(self.fs * 0.2))
        self.history = collections.deque(maxlen=1500)
        self.thr_db = None
        self.q = 0.0
        self.draft = False

    def status(self):
        return "M17 : décodage 4-FSK, paquets et LSF"

    def process(self, audio):
        if audio is None:
            return []
        values = np.asarray(audio)
        if values.size == 0:
            return []
        values = values.ravel()
        if np.iscomplexobj(values):
            z = values.astype(np.complex128)
            if self._previous_iq is None:
                previous = np.concatenate([z[:1], z[:-1]])
            else:
                previous = np.concatenate([self._previous_iq, z[:-1]])
            self._previous_iq = z[-1:]
            frequency = np.angle(z * np.conj(previous)) * self.fs / (2 * np.pi)
            frequency[0] = 0.0
        else:
            frequency = values.astype(np.float64)
            self._previous_iq = None
        if self.input_scale is not None:
            frequency = frequency / float(self.input_scale)
        elif np.max(np.abs(frequency), initial=0.0) > 20.0:
            self.input_scale = 800.0
            frequency = frequency / 800.0
        self._total += len(frequency)
        self.buf = np.concatenate([self.buf, frequency])
        if len(self.buf) > self._buffer_samples:
            drop = len(self.buf) - self._buffer_samples
            self.buf = self.buf[drop:].copy()
            self._buf_start = self._total - len(self.buf)
        self.history.extend((20 * np.log10(np.abs(frequency[::16]) + 1e-12)).tolist())
        result = self._scan()
        if self.emit is not None:
            for message in result:
                self.emit(message)
        return result

    def _remember(self, key):
        if key in self._seen_set:
            return False
        self._seen_set.add(key)
        self._seen.append(key)
        if len(self._seen_set) > 4096:
            self._seen_set = set(self._seen)
        return True

    def _scan(self):
        if len(self.buf) < self.sps * 192:
            return []
        phase_count = max(4, int(math.ceil(self.sps * 4)))
        phases = np.arange(phase_count, dtype=np.float64) * self.sps / phase_count
        sample_axis = np.arange(len(self.buf), dtype=np.float64)
        width = max(3, int(round(self.sps * 0.6)))
        if width % 2 == 0:
            width += 1
        filtered = np.convolve(self.buf, np.ones(width) / width, mode="same")
        candidates = []
        for phase in phases:
            symbol_count = int((len(self.buf) - 1 - phase) / self.sps) + 1
            if symbol_count < 192:
                continue
            positions = phase + np.arange(symbol_count) * self.sps
            values = np.interp(positions, sample_axis, filtered)
            for polarity in (1.0, -1.0):
                normalized = polarity * values
                for kind, pattern in SYNC_PATTERNS.items():
                    for match in _sync_matches(normalized, pattern):
                        start = match["index"]
                        if start + 192 > symbol_count:
                            continue
                        candidates.append({
                            "kind": kind,
                            "polarity": polarity,
                            "values": normalized,
                            "start": start,
                            "position": phase + start * self.sps,
                            "score": match["score"],
                            "scale": match["scale"],
                            "offset": match["offset"],
                        })
        if not candidates:
            return []
        candidates.sort(key=lambda item: item["score"], reverse=True)
        selected = []
        for candidate in candidates:
            if any(candidate["polarity"] == other["polarity"] and
                   abs(candidate["position"] - other["position"]) < self.sps * 1.5 for other in selected):
                continue
            selected.append(candidate)
        selected = selected[:128]
        selected.sort(key=lambda item: item["position"])
        output = []
        for candidate in selected:
            message = self._decode_candidate(candidate)
            if message:
                output.extend(message)
        return output

    def _decode_candidate(self, candidate):
        if candidate["score"] < 0.94:
            return []
        kind = candidate["kind"]
        values = candidate["values"]
        start = candidate["start"]
        payload = values[start + 8:start + 192]
        scale = candidate["scale"]
        offset = candidate["offset"]
        if scale > 0:
            payload = (payload - offset) / scale
        position = self._buf_start + candidate["position"]
        frame_key = int(round(position / self.fs * SYMBOL_RATE / SYMBOLS_PER_FRAME))
        if kind == "LSF":
            key = ("LSF", frame_key)
            decoded = decode_lsf_symbols(payload)
            if decoded is None or not self._remember(key):
                return []
            decoded["time"] = position / self.fs
            self.events.append(decoded)
            packet_mode = (decoded["type"] & 1) == 0 and (decoded["type"] & 0x18) == 0
            self._packet_owner = (decoded["dst"], decoded["src"], frame_key) if packet_mode else None
            self._packet_frames = {}
            message = "[M17] LSF %s -> %s\n" % (decoded["src"], decoded["dst"])
            self.messages.append(message)
            return [message]
        if kind != "PKT":
            return []
        decoded = decode_packet_symbols(payload)
        if decoded is None or decoded["cost"] > 0.35:
            return []
        key = ("PKT", frame_key)
        if not self._remember(key):
            return []
        return self._assemble_packet(decoded, position / self.fs)

    def _assemble_packet(self, frame, time):
        if self._packet_owner is None:
            return []
        dst, src, owner_key = self._packet_owner
        state = self._packet_frames.get(owner_key)
        if state is None:
            state = {"next": 0, "chunks": [], "src": src, "dst": dst}
            self._packet_frames[owner_key] = state
        if not frame["eof"]:
            if frame["counter"] != state["next"]:
                return []
            state["chunks"].append(frame["data"])
            state["next"] += 1
            if state["next"] > 32:
                self._packet_frames.pop(owner_key, None)
            return []
        count = frame["counter"]
        if not 1 <= count <= 25:
            return []
        packet = b"".join(state["chunks"] + [frame["data"][:count]])
        if len(packet) < 3 or crc_m17(packet) != 0:
            return []
        self._packet_frames.pop(owner_key, None)
        self._packet_owner = None
        key = ("PACKET", src, dst, packet)
        if not self._remember(key):
            return []
        if packet[0] == 0x05:
            text = packet[1:-2].split(b"\x00", 1)[0].decode("utf-8", "replace")
            message = "[M17] %s -> %s : %s\n" % (src, dst, text)
        else:
            message = "[M17] %s -> %s : %s\n" % (src, dst, packet.hex(" "))
        event = {"kind": "PACKET", "src": src, "dst": dst, "data": packet,
                 "text": text if packet[0] == 0x05 else None, "time": time}
        self.events.append(event)
        self.messages.append(message)
        return [message]

    def process_symbols(self, symbols, start_time=0.0):
        values = np.asarray(symbols, dtype=np.float64).ravel()
        if len(values) < 192:
            return []
        candidate = {"kind": "LSF", "values": values, "start": 0, "position": 0.0,
                     "score": 1.0, "scale": 1.0, "offset": 0.0}
        sync = values[:8]
        for kind, pattern in SYNC_PATTERNS.items():
            if np.mean(np.abs(sync - pattern)) < 0.5:
                candidate["kind"] = kind
                break
        else:
            return []
        old_buf, old_start, old_total = self.buf, self._buf_start, self._total
        self.buf = values
        self._buf_start = 0
        self._total = len(values)
        try:
            payload = values[8:192]
            if candidate["kind"] == "LSF":
                decoded = decode_lsf_symbols(payload)
                if decoded is None:
                    return []
                key = ("SYMBOL-LSF", float(start_time))
                if not self._remember(key):
                    return []
                self.events.append(decoded)
                self._packet_owner = (decoded["dst"], decoded["src"], int(start_time * 25))
                self._packet_frames = {}
                message = "[M17] LSF %s -> %s\n" % (decoded["src"], decoded["dst"])
                self.messages.append(message)
                return [message]
            if candidate["kind"] != "PKT":
                return []
            decoded = decode_packet_symbols(payload)
            if decoded is None:
                return []
            return self._assemble_packet(decoded, start_time)
        finally:
            self.buf, self._buf_start, self._total = old_buf, old_start, old_total
