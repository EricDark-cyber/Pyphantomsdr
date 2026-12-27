"""LoRa physical-layer decoder for complex I/Q samples.

Explicit headers, SF7 to SF12, bandwidth configuration and coding rates 4/5
to 4/8 are supported.  SF6 requires an implicit header, which is not supported.
LoRaWAN and voice are deliberately outside this module.
"""
from __future__ import annotations

import collections
import math
from functools import lru_cache

import numpy as np

try:
    import sdr_dsp_lora as _cpp_lora
except ImportError:
    _cpp_lora = None

_SHUFFLE = (5, 0, 1, 2, 4, 3, 6, 7)
_MASK = {1: 0x3E, 2: 0x3F, 3: 0x7F, 4: 0xFF}


def _coding_rate_index(cr):
    if cr in (5, 6, 7, 8):
        return cr - 4
    if cr in (1, 2, 3, 4):
        return cr
    raise ValueError("LoRa coding rate must be 4/5 to 4/8")


_PRNG56 = bytes.fromhex(
    "ffff2dff78ff302e002e123c14280a3036001e122e143c0a2836301e122e063c0c283a3024121806300c003a0024001800301200140018003000121206141e183c3028123006121e143c1828223014120a1436181e223c14280a3036001e003c0028123006000c00280022121406180c222814221814221806220c143a1836221e063c0c283a2236141e183c302800220014121814300a0024000a1236140c0a3a24360a0c363a0c243a0a36360c0c3a2824220a14360a0c36280c222814300a0036120c06281e302e002e123c063a1e362e0c2e3a3c363a1e362e0c3c3a3a36241e0a2e363c1e3a3c243a0a2436181e303c123a1424181830300012121406180c303a0036120c06280c303a1236060c1e282e303c122806221e062e1e3c3c2828222206061e0c3c282830221206140c0a2836300c123a14240a1836220c143a18243018122214140a18243018122214140a0a2424180a222414180a2224060a1e243c183a2236061e1e3c3c3a3a36360c1e283c223a06361e0c2e283c223a06361e1e2e2e3c2e3a2e363c1e3a2e242e182e223c063a0c242818222206060c0c3a2824220a06240c183a3024120a06240c18283030120006000c122806301e003c003a1224060a1e243c0a3a24240a0a36241e0a2e242e0a3c36281e222e142e0a3c242818223014000a122414181830220006121e142e182e222e062e1e000000002406"
)
_PRNG78 = bytes.fromhex(
    "ffff2dff78ffe1ff00ffd22d55784be166001ed2ff552d4b7866e11ed2ff872dcc78aae1b4d29987e1cc00aa00b4009900e1d20055009900e100d2d287551e992de178d2e187d21e552d997833e155d24b5566991e332d55784be166001e002d0078d2e18700cc00780033d2558799cc33785533995533998733cc55aa9966331e872dcc78aa3366551e992de17800330055d29955e14b00b4004bd26655cc4baab4664bcc66aaccb4aa4b6666ccccaa78b4334b55664bcc6678cc337855e14b0066d2cc87781ee1ff00ffd22d87aa1e66ffccffaa2d66aa1e66ffcc2daaaa66b41e4bff662d1eaa2db4aa4bb466991ee12dd2aa55b49999e1e100d2d2558799cce1aa0066d2cc8778cce1aad26687cc1e78ffe12dd27887331e87ff1e2d2d7878333387871ecc2d7878e133d28755cc4b7866e1ccd2aa55b44b996633cc55aa99b4e199d23355554b99b4e199d23355554b4bb4b4994b33b455994b33b4874b1eb42d99aa3366c71e1e2d2daaaa6666cc1e782d33aa87661eccff782d33aa87661e1effff2dffaaff662d1eaaffb4ff99ff332d87aaccb4789933338787ccccaa78b4334b87b4cc99aae1b4d24b87b4cc9978e1e1d2008700ccd27887e11e002d00aad2b4874b1eb42d4baab4b44b4b66b41e4bffb4ff4b2d66781e33ff55ff4b2db4789933e155004bd2b4559999e1330087d21e55ff99ff33ff87ff1e0000000087e1aacc"
)


def _gray_decode(word):
    result = 0
    while word:
        result ^= word
        word >>= 1
    return result


def _rotl(value, count, size):
    mask = (1 << size) - 1
    count %= size
    value &= mask
    if not count:
        return value
    return ((value << count) & mask) | (value >> (size - count))


def _deinterleave(words, ppm):
    result = [0] * ppm
    for index, word in enumerate(words):
        rotated = _rotl(word, index, ppm)
        for bit in range(ppm):
            result[bit] |= ((rotated >> bit) & 1) << index
    return result


def _interleave_block(data, block, ppm):
    if len(data) != ppm:
        raise ValueError("invalid LoRa interleaver block")
    words = [0] * block
    for index in range(block):
        word = 0
        for bit in range(ppm):
            source = (bit + index) % ppm
            word |= ((data[source] >> index) & 1) << bit
        words[index] = word
    return words


def _deshuffle_byte(value):
    result = 0
    for output, source in enumerate(_SHUFFLE):
        result |= ((value >> source) & 1) << output
    return result


def _shuffle_byte(value):
    result = 0
    for output, source in enumerate(_SHUFFLE):
        result |= ((value >> output) & 1) << source
    return result


def _hamming8(value):
    bit = lambda index: (value >> index) & 1
    p0 = bit(1) ^ bit(2) ^ bit(3)
    p2 = bit(0) ^ bit(1) ^ bit(2)
    p3 = bit(0) ^ bit(1) ^ bit(3)
    p4 = bit(0) ^ bit(2) ^ bit(3)
    return p0 | (bit(0) << 1) | (bit(1) << 2) | (bit(2) << 3) | (p2 << 4) | (bit(3) << 5) | (p3 << 6) | (p4 << 7)


@lru_cache(maxsize=64)
def _codeword(value, cr):
    return _hamming8(value) & _MASK[cr]


@lru_cache(maxsize=1024)
def _decode_codeword(value, cr):
    mask = _MASK[cr]
    distances = [((value ^ _codeword(candidate, cr)) & mask).bit_count()
                 for candidate in range(16)]
    best = min(distances)
    if best <= 1 and distances.count(best) == 1:
        return distances.index(best), best
    data = ((value >> 1) & 1) | (((value >> 2) & 1) << 1) | (((value >> 3) & 1) << 2) | (((value >> 5) & 1) << 3)
    return data, best


def _decode_pairs(raw, cr, header=False):
    values = list(raw)
    if len(values) % 2:
        values.append(0)
    output = []
    errors = []
    for index in range(0, len(values), 2):
        first, error1 = _decode_codeword(values[index], cr)
        second, error2 = _decode_codeword(values[index + 1], cr)
        output.append((first << 4) | second if header else (second << 4) | first)
        errors.extend((error1, error2))
    return bytes(output), errors


def _encode_pairs(data, cr, header=False):
    output = []
    for value in data:
        if header:
            output.extend((_codeword(value >> 4, 4), _codeword(value & 15, 4)))
        else:
            output.extend((_codeword(value & 15, cr), _codeword(value >> 4, cr)))
    return output


def crc16_lora(data):
    crc = 0
    for value in bytes(data):
        crc ^= value << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


@lru_cache(maxsize=32)
def _downchirp(size, bandwidth):
    time = np.arange(size, dtype=np.float64) / bandwidth
    phase = 2 * np.pi * (bandwidth / 2 * time - bandwidth ** 2 / (2 * size) * time ** 2)
    return np.exp(1j * phase)


def _resample_symbol(buffer, start, fs, sf, bandwidth, axis=None):
    size = 1 << sf
    duration = fs * size / bandwidth
    step = duration / size
    if float(start).is_integer() and abs(step - round(step)) <= 1e-9 * max(1.0, step):
        start = int(start)
        step = int(round(step))
        if start >= 0 and step >= 1 and start + size * step <= len(buffer):
            return buffer[start:start + size * step:step]
    positions = start + np.arange(size) * step
    if axis is None:
        axis = np.arange(len(buffer))
    real = np.interp(positions, axis, buffer.real)
    imag = np.interp(positions, axis, buffer.imag)
    return real + 1j * imag


def _demodulate_symbol(symbol, sf, bandwidth):
    size = 1 << sf
    spectrum = np.fft.fft(symbol * _downchirp(size, bandwidth))
    magnitude = np.abs(spectrum)
    index = int(np.argmax(magnitude))
    total = float(magnitude.sum()) + 1e-30
    return index, float(magnitude[index] / total)


def _downchirp_correlation(symbol, sf, bandwidth):
    reference = _downchirp(1 << sf, bandwidth)
    energy = float(np.vdot(symbol, symbol).real * np.vdot(reference, reference).real)
    return float(abs(np.vdot(symbol, reference)) / math.sqrt(max(energy, 1e-30)))


def _modulate_bin(bin_index, sf, bandwidth, size=None):
    if size is None:
        size = 1 << sf
    upchirp = np.conj(_downchirp(size, bandwidth))
    return upchirp * np.exp(2j * np.pi * bin_index * np.arange(size) / size)


def _native_symbol(bin_index, sf, bandwidth, fs):
    size = 1 << sf
    count = max(1, int(round(fs * size / bandwidth)))
    time = np.arange(count, dtype=np.float64) / fs
    phase = 2 * np.pi * (bandwidth / 2 * time - bandwidth ** 2 / (2 * size) * time ** 2)
    if bin_index is None:
        return np.exp(1j * phase)
    return np.exp(-1j * phase) * np.exp(2j * np.pi * bin_index * bandwidth / size * time)


def encode_lora_packet(payload, fs=125000, bandwidth=125000, spreading_factor=7, cr=4,
                       has_crc=False, preamble=8):
    """Modulate one explicit-header packet for loopback and known-answer tests."""
    payload = bytes(payload)
    cr = _coding_rate_index(cr)
    if not 7 <= spreading_factor <= 12:
        raise ValueError("invalid LoRa configuration")
    if not 1 <= len(payload) <= 255:
        raise ValueError("LoRa payload length must be between 1 and 255 bytes")
    sf = spreading_factor
    body = payload + (crc16_lora(payload).to_bytes(2, "big") if has_crc else b"")
    header = bytes((len(payload), (cr << 5) | (int(has_crc) << 4), 0))
    header_code = _encode_pairs(header, 4, True)
    header_code = [_shuffle_byte(value) for value in header_code[:sf - 2]]
    header_code += [0] * ((sf - 2) - len(header_code))
    header_words = _interleave_block(header_code, 8, sf - 2)
    header_bins = [4 * _gray_decode(word) for word in header_words]
    while (2 * len(body)) % sf:
        body += b"\x00"
    payload_code = _encode_pairs(body, cr)
    prng = _PRNG56 if cr <= 2 else _PRNG78
    payload_code = [value ^ prng[index % len(prng)] for index, value in enumerate(payload_code)]
    payload_code = [_shuffle_byte(value) for value in payload_code]
    block = 4 + cr
    payload_bins = []
    for position in range(0, len(payload_code), sf):
        words = _interleave_block(payload_code[position:position + sf], block, sf)
        payload_bins.extend(_gray_decode(word) for word in words)
    symbols = [0] * preamble + [None, None] + header_bins + payload_bins
    wave = []
    for bin_index in symbols:
        wave.append(_native_symbol(bin_index, sf, bandwidth, fs))
    return np.concatenate(wave).astype(np.complex64)


def _preamble_score(buffer, start, count):
    if start + 3 * count > len(buffer):
        return -1.0
    first = buffer[start:start + count]
    second = buffer[start + count:start + 2 * count]
    third = buffer[start + 2 * count:start + 3 * count]
    energy1 = float(np.vdot(first, first).real)
    energy2 = float(np.vdot(second, second).real)
    energy3 = float(np.vdot(third, third).real)
    if min(energy1, energy2, energy3) <= 1e-20:
        return -1.0
    correlation1 = abs(np.vdot(first, second)) / math.sqrt(energy1 * energy2)
    correlation2 = abs(np.vdot(second, third)) / math.sqrt(energy2 * energy3)
    return float(min(correlation1, correlation2))


def _python_find_preamble(buffer, fs, sf, bandwidth):
    count = int(round(fs * (1 << sf) / bandwidth))
    if count < 16 or len(buffer) < 3 * count:
        return None
    step = max(1, count // 4)
    best_score = -1.0
    best_start = 0
    for start in range(0, len(buffer) - 3 * count + 1, step):
        score = _preamble_score(buffer, start, count)
        if score > best_score:
            best_score, best_start = score, start
    if best_score < 0.72:
        return None
    fine_step = max(1, count // 32)
    for start in range(max(0, best_start - step), min(len(buffer) - 3 * count, best_start + step) + 1, fine_step):
        score = _preamble_score(buffer, start, count)
        if score > best_score:
            best_score, best_start = score, start
    return best_start, best_score


def _find_preamble(buffer, fs, sf, bandwidth):
    if _cpp_lora is not None:
        match = _cpp_lora.screen_preamble(
            np.ascontiguousarray(buffer, dtype=np.complex64), float(fs), int(sf), float(bandwidth))
        if match is None:
            return None
    return _python_find_preamble(buffer, fs, sf, bandwidth)


def _refine_symbol_start(buffer, start, duration, fs, sf, bandwidth):
    center = float(start)
    span = duration / 2.0
    step = max(1, int(duration // 64))
    best = None
    size = 1 << sf
    axis = np.arange(len(buffer))
    for _ in range(6):
        candidates = []
        low = max(0, int(center - span))
        high = min(len(buffer) - int(duration), int(center + span))
        for position in range(low, high + 1, step):
            symbol = _resample_symbol(buffer, position, fs, sf, bandwidth, axis)
            bin_index, quality = _demodulate_symbol(symbol, sf, bandwidth)
            distance = min(bin_index, size - bin_index)
            candidates.append((quality - 0.01 * distance, quality, -distance, position))
        if not candidates:
            return None
        best = max(candidates)
        center = best[3]
        span = step
        step = max(1, step // 4)
    return int(best[3]) if best is not None else None


def _parse_header(raw):
    if len(raw) < 3:
        return None
    length = raw[0]
    cr = (raw[1] >> 5) & 7
    has_crc = (raw[1] >> 4) & 1
    reserved = raw[2] >> 4
    if not 1 <= length <= 255 or cr not in (1, 2, 3, 4) or reserved:
        return None
    return {"length": length, "cr": cr, "has_crc": bool(has_crc), "raw": raw}


def _decode_payload(words, sf, cr, total):
    block = 4 + cr
    if len(words) < block:
        return None
    raw = []
    for position in range(0, len(words), block):
        chunk = words[position:position + block]
        if len(chunk) != block:
            return None
        raw.extend(_deinterleave(chunk, sf))
    raw = [_deshuffle_byte(value) for value in raw]
    prng = _PRNG56 if cr <= 2 else _PRNG78
    raw = [value ^ prng[index % len(prng)] for index, value in enumerate(raw)]
    decoded, errors = _decode_pairs(raw, cr)
    if any(error > 1 for error in errors):
        return None
    return decoded[:total], errors


class LoRaDecoder:
    def __init__(self, fs, bandwidth=125000, spreading_factor=7, cr=4, emit=None,
                 sf=None, bw=None, preamble=8, buffer_seconds=4.0, implicit=False, meshcore=False):
        if sf is not None:
            spreading_factor = sf
        if bw is not None:
            bandwidth = bw
        if not 7 <= spreading_factor <= 12:
            raise ValueError("LoRa explicit headers require SF7 to SF12")
        cr = _coding_rate_index(cr)
        if implicit:
            raise ValueError("LoRa implicit headers are not supported")
        if fs < bandwidth:
            raise ValueError("LoRa input rate must be at least the channel bandwidth")
        self.fs = float(fs)
        self.bw = int(bandwidth)
        self.sf = int(spreading_factor)
        self.cr = int(cr)
        self.emit = emit
        self.meshcore = bool(meshcore)
        if isinstance(preamble, str):
            if preamble != "auto":
                raise ValueError("invalid LoRa preamble")
            self.preamble = "auto"
            self._preamble_choices = (8, 16, 32)
        elif isinstance(preamble, (tuple, list)):
            self._preamble_choices = tuple(int(value) for value in preamble)
            if not self._preamble_choices or any(value < 0 for value in self._preamble_choices):
                raise ValueError("invalid LoRa preamble")
            self.preamble = self._preamble_choices[0]
        else:
            self.preamble = int(preamble)
            if self.preamble < 0:
                raise ValueError("invalid LoRa preamble")
            self._preamble_choices = (self.preamble,)
        self.messages = []
        self.events = []
        self.buf = np.zeros(0, dtype=np.complex64)
        self._total = 0
        self._buf_start = 0
        self._buffer_samples = max(int(self.fs * buffer_seconds), int(self.fs * 0.2))
        self._seen = collections.deque(maxlen=128)
        self._seen_set = set()
        self._retry_after = {}
        self._preamble_cache = None
        self.history = collections.deque(maxlen=1500)
        self.thr_db = None
        self.q = 0.0
        self.draft = False

    def status(self):
        suffix = ", MeshCore" if self.meshcore else ""
        return "LoRa PHY : SF%d, BW %d Hz, en-tête explicite%s" % (self.sf, self.bw, suffix)

    def process(self, samples):
        if samples is None:
            return []
        values = np.asarray(samples)
        if values.size == 0:
            return []
        values = values.astype(np.complex64).ravel()
        self._total += len(values)
        self.buf = np.concatenate([self.buf, values])
        if len(self.buf) > self._buffer_samples:
            drop = len(self.buf) - self._buffer_samples
            self.buf = self.buf[drop:].copy()
            self._buf_start = self._total - len(self.buf)
        self.history.extend((20 * np.log10(np.abs(values[::16]) + 1e-12)).tolist())
        result = self._scan()
        if self.emit is not None:
            for message in result:
                self.emit(message)
        return result

    def _scan(self):
        duration = self.fs * (1 << self.sf) / self.bw
        buffer_end = self._buf_start + len(self.buf)
        found = None
        cache = self._preamble_cache
        if cache is not None:
            scanned_end, absolute_start, score = cache
            if buffer_end - scanned_end < duration and (
                    absolute_start is None or self._buf_start <= absolute_start < buffer_end):
                if absolute_start is None:
                    return []
                found = (absolute_start - self._buf_start, score)
            else:
                self._preamble_cache = None
        if self._preamble_cache is None:
            found = _find_preamble(self.buf, self.fs, self.sf, self.bw)
            self._preamble_cache = (
                buffer_end,
                self._buf_start + found[0] if found is not None else None,
                found[1] if found is not None else None,
            )
            if found is None:
                return []
        start, preamble_score = found
        absolute_start = self._buf_start + start
        if buffer_end < self._retry_after.get(absolute_start, -1):
            return []
        offsets = [0.0]
        for index in range(1, 65):
            offsets.extend((-index * duration / 64.0, index * duration / 64.0))
        def try_start(candidate_start):
            for preamble in self._preamble_choices:
                decoded = self._decode_from_start(candidate_start, preamble_score, preamble)
                if decoded is not None:
                    return decoded
            return None

        if len(self.buf) - start < (min(self._preamble_choices) + 2 + 8) * duration:
            self._retry_after[absolute_start] = self._buf_start + start + (min(self._preamble_choices) + 2 + 8) * duration
            if len(self._retry_after) > 128:
                self._retry_after.pop(next(iter(self._retry_after)))
            return []
        decoded = try_start(start)
        refined = None
        if decoded is None:
            refined = _refine_symbol_start(self.buf, start, duration, self.fs, self.sf, self.bw)
            if refined is not None:
                for candidate_start in (refined, refined - 1, refined + 1):
                    if candidate_start < 0:
                        continue
                    decoded = try_start(candidate_start)
                    if decoded is not None:
                        start = candidate_start
                        break
        wide_margin = (min(self._preamble_choices) + 2 + 8 + 16) * duration
        if decoded is None and (refined is None or (not self.meshcore and len(self.buf) - start >= wide_margin)):
            for offset in offsets[1:]:
                candidate_start = start + offset
                if candidate_start < 0:
                    continue
                decoded = try_start(candidate_start)
                if decoded is not None:
                    start = candidate_start
                    break
        if decoded is None:
            self._retry_after[absolute_start] = buffer_end + 4 * duration
            if len(self._retry_after) > 128:
                self._retry_after.pop(next(iter(self._retry_after)))
            return []
        self._retry_after.pop(absolute_start, None)
        self._preamble_cache = None
        event, end_offset = decoded
        absolute_start = self._buf_start + start
        key = (absolute_start, event["payload"])
        is_new = key not in self._seen_set
        if is_new:
            self._seen_set.add(key)
            self._seen.append(key)
            self.events.append(event)
            self.messages.append(event["message"])
        end_index = min(len(self.buf), int(start + end_offset))
        if end_index > 0:
            self.buf = self.buf[end_index:].copy()
            self._buf_start += end_index
        if key in self._seen_set and len(self._seen_set) > 128:
            self._seen_set = set(self._seen)
        return [event["message"]] if is_new else []

    def _decode_from_start(self, start, preamble_score, preamble=None):
        if preamble is None:
            preamble = self._preamble_choices[0]
        size = 1 << self.sf
        duration = self.fs * size / self.bw
        available = int((len(self.buf) - start) / duration)
        required = preamble + 2 + 8
        if available < required:
            return None
        available = min(available, 4096)
        axis = np.arange(len(self.buf))
        bins = []
        qualities = []
        for index in range(preamble):
            position = start + index * duration
            symbol = _resample_symbol(self.buf, position, self.fs, self.sf, self.bw, axis)
            bin_index, quality = _demodulate_symbol(symbol, self.sf, self.bw)
            bins.append(bin_index)
            qualities.append(quality)
        if sum(value == 0 for value in bins) < math.ceil(preamble * 0.75):
            return None
        for index in range(2):
            position = start + (preamble + index) * duration
            symbol = _resample_symbol(self.buf, position, self.fs, self.sf, self.bw, axis)
            if _downchirp_correlation(symbol, self.sf, self.bw) < 0.65:
                return None
            bin_index, quality = _demodulate_symbol(symbol, self.sf, self.bw)
            bins.append(bin_index)
            qualities.append(quality)

        def demodulate(index):
            while len(bins) <= index:
                position = start + len(bins) * duration
                symbol = _resample_symbol(self.buf, position, self.fs, self.sf, self.bw, axis)
                bin_index, quality = _demodulate_symbol(symbol, self.sf, self.bw)
                bins.append(bin_index)
                qualities.append(quality)

        center = preamble + 2
        header_stop = min(available, center + 12)
        for index in range(preamble + 2, header_stop):
            demodulate(index)
        candidates = []
        for header_index in range(max(0, center - 4), min(center + 4, header_stop - 8) + 1):
            header_bins = bins[header_index:header_index + 8]
            reduced = [int(math.floor(value / 4.0 + 0.5)) % (1 << (self.sf - 2)) for value in header_bins]
            words = [value ^ (value >> 1) for value in reduced]
            raw = _deinterleave(words, self.sf - 2)
            if len(raw) < 5:
                continue
            raw = [_deshuffle_byte(value) for value in raw[:5]] + [0]
            header_raw, header_errors = _decode_pairs(raw, 4, True)
            if any(error > 1 for error in header_errors):
                continue
            header = _parse_header(header_raw)
            if header is None:
                continue
            total = header["length"] + 2 * int(header["has_crc"])
            blocks = (2 * total + self.sf - 1) // self.sf
            payload_symbols = blocks * (4 + header["cr"])
            payload_start = header_index + 8
            if payload_start + payload_symbols > available:
                continue
            for index in range(len(bins), payload_start + payload_symbols):
                demodulate(index)
            payload_words = [value ^ (value >> 1) for value in bins[payload_start:payload_start + payload_symbols]]
            payload_result = _decode_payload(payload_words, self.sf, header["cr"], total)
            if payload_result is None:
                continue
            decoded, payload_errors = payload_result
            body = decoded[:total]
            payload = body[:header["length"]]
            crc_ok = None
            if header["has_crc"]:
                expected = int.from_bytes(body[-2:], "big")
                crc_ok = crc16_lora(payload) == expected
                if not crc_ok:
                    continue
            quality = float(np.mean(qualities[header_index:payload_start + payload_symbols]))
            candidates.append((abs(header_index - center), sum(header_errors) + sum(payload_errors), -quality,
                               header_index, header, payload, body, crc_ok, payload_start + payload_symbols, quality))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[:3])
        _, _, _, header_index, header, payload, body, crc_ok, end_symbol, quality = candidates[0]
        cr = header["cr"]
        if payload and all(32 <= value < 127 or value in (9, 10, 13) for value in payload):
            content = payload.decode("ascii", "replace")
        else:
            content = payload.hex(" ")
        message = "[LoRa] SF%d BW%d CR4/%d : %s\n" % (self.sf, self.bw, 4 + cr, content)
        event = {"kind": "LORA", "sf": self.sf, "bw": self.bw, "cr": cr,
                 "payload": payload, "raw": body, "crc_ok": crc_ok, "header": header,
                 "quality": quality, "time": (self._buf_start + start) / self.fs,
                 "meshcore": None, "message": message}
        if self.meshcore:
            from .meshcore import format_packet, parse_packet
            packet = parse_packet(payload)
            event["meshcore"] = packet
            if packet:
                event["message"] += format_packet(packet)
        return event, end_symbol * duration
