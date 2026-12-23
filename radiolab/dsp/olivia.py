"""Décodage Olivia et Contestia MFSK.

La chaîne suit le protocole : une tonalité active par symbole, conversion Gray,
entrelacement, brouillage puis transformée de Walsh-Hadamard. Olivia utilise
des blocs de 64 symboles et de l'ASCII 7 bits ; Contestia utilise des blocs de
32 symboles et son alphabet 6 bits.

``tones/bandwidth`` décrit le mode. Le format 16/1500 est paramétrique : il ne
fait pas partie des combinaisons normalisées du menu fldigi, mais la même
chaîne de modulation le permet.
"""
import collections

import numpy as np


_OLIVIA_SCRAMBLING = 0xE257E6D0291574EC
_CONTESTIA_SCRAMBLING = 0xEDB88320


def _binary_code(value):
    result = 0
    while value:
        result ^= value
        value >>= 1
    return result


def _scrambling_signs(freq_bit, size, contestia):
    code = _CONTESTIA_SCRAMBLING if contestia else _OLIVIA_SCRAMBLING
    shift = 5 if contestia else 13
    wrap = size - 1
    bit = (freq_bit * shift) & wrap
    signs = np.ones(size, dtype=np.float64)
    for i in range(size):
        if (code >> bit) & 1:
            signs[i] = -1.0
        bit = (bit + 1) & wrap
    return signs


def _valid_char(value):
    return (32 <= value < 127) or value in (9, 10, 13)


def _chars_text(chars):
    return "".join(chr(int(c)) for c in chars if _valid_char(int(c)))


def _decode_blocks(soft, contestia=False):
    """Décode chaque position de bloc possible d'une suite de symboles souples."""
    soft = np.asarray(soft, dtype=np.float64)
    size = 32 if contestia else 64
    if soft.ndim != 2 or len(soft) < size:
        bits = soft.shape[1] if soft.ndim == 2 else 0
        return (np.zeros((0, bits), dtype=np.int32), np.zeros(0), np.zeros(0),
                np.zeros(0), np.zeros(0, dtype=bool))
    bits = soft.shape[1]
    count = len(soft) - size + 1
    starts = np.arange(count)
    time = np.arange(size)
    chars = np.empty((count, bits), dtype=np.int32)
    signal_sum = np.zeros(count, dtype=np.float64)
    noise_sum = np.zeros(count, dtype=np.float64)
    for freq_bit in range(bits):
        indices = starts[:, None] + time[None, :]
        bit_indices = (freq_bit + time) % bits
        values = soft[indices, bit_indices[None, :]].copy()
        values *= _scrambling_signs(freq_bit, size, contestia)[None, :]
        step = 1
        while step < size:
            for start in range(0, size, 2 * step):
                left = values[:, start:start + step].copy()
                right = values[:, start + step:start + 2 * step].copy()
                values[:, start:start + step] = left + right
                values[:, start + step:start + 2 * step] = right - left
            step *= 2
        peak_pos = np.argmax(np.abs(values), axis=1)
        peak = values[np.arange(count), peak_pos]
        raw = peak_pos + (peak < 0) * size
        if contestia:
            mapped = raw.copy()
            positive = raw > 0
            mapped[positive & (raw == 59)] = 32
            mapped[positive & (raw == 60)] = 13
            mapped[positive & (raw == 61)] = 8
            other = positive & (raw != 59) & (raw != 60) & (raw != 61)
            mapped[other] = raw[other] + 32
            raw = mapped
        chars[:, freq_bit] = raw
        signal_sum += np.abs(peak)
        noise_sum += (np.sum(values * values, axis=1) - peak * peak) / (size - 1)
    signals = signal_sum / bits
    noises = noise_sum / bits
    scores = signals / (np.sqrt(np.maximum(noises, 0.0)) + 1e-12)
    valid = np.array([
        np.mean([_valid_char(int(c)) for c in row]) >= 0.5 for row in chars
    ], dtype=bool)
    return chars, signals, noises, scores, valid


class _Resampler:
    """Rééchantillonnage linéaire avec positions absolues, invariant au découpage."""

    def __init__(self, fs_in, fs_out):
        self.ratio = float(fs_out) / float(fs_in)
        self.buf = np.zeros(0, dtype=np.float32)
        self.base = 0
        self.next_output = 0
        self.input_total = 0

    def process(self, audio):
        x = np.asarray(audio, dtype=np.float32).ravel()
        if not len(x):
            return np.zeros(0, dtype=np.float32)
        if not len(self.buf):
            self.base = self.input_total
        self.buf = np.concatenate((self.buf, x))
        self.input_total += len(x)
        end = self.base + len(self.buf) - 1
        last = int(np.floor(end * self.ratio))
        if last < self.next_output:
            return np.zeros(0, dtype=np.float32)
        indices = np.arange(self.next_output, last + 1, dtype=np.float64)
        times = np.clip(indices / self.ratio - self.base, 0.0, len(self.buf) - 1.0)
        out = np.interp(times, np.arange(len(self.buf)), self.buf).astype(np.float32)
        self.next_output = last + 1
        keep = max(self.base, int(np.floor(self.next_output / self.ratio)) - 1)
        cut = keep - self.base
        if cut > 0:
            self.buf = self.buf[cut:]
            self.base = keep
        return out


class OliviaDecoder:
    """Décodeur Olivia en flux audio.

    Sans callback, ``process()`` retourne les blocs de texte décodés. Avec
    ``emit``, le texte est envoyé au callback et la valeur de retour est vide.
    """

    contestia = False

    def __init__(self, fs=8000, center=1500.0, emit=None, tones=16, bandwidth=1500):
        if tones < 2 or tones > 256 or tones & (tones - 1):
            raise ValueError("tones must be a power of two between 2 and 256")
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("fs must be positive")
        self.fs = float(fs)
        self.center = float(center)
        self.emit = emit
        self.tones = int(tones)
        self.bandwidth = float(bandwidth)
        self.bits = int(np.log2(self.tones))
        self.baud = self.bandwidth / self.tones
        self.freq_step = self.baud
        self.freq_base = self.center - (self.bandwidth - self.baud) / 2.0
        ratio = 8000.0 / self.baud
        self.N = max(16, 2 ** int(round(np.log2(ratio))))
        self.internal_fs = self.baud * self.N
        self.window = 2 * self.N
        self.first_bin = int(round(self.freq_base / (self.internal_fs / self.window)))
        self.shape = (1.0 - np.cos(2.0 * np.pi * np.arange(self.window) / self.window)).astype(np.float64)
        self._resampler = _Resampler(self.fs, self.internal_fs)
        self._x = np.zeros(0, dtype=np.float32)
        self._base = 0
        self._target = self._acquisition_length()
        self._pos = 0
        self._symbols = []
        self._locked = False
        self._offset = 0
        self._bad_blocks = 0
        self.messages = []
        self.history = collections.deque(maxlen=1500)
        self.thr_db = None
        self.q = 0.0
        self._new = []

    def _acquisition_length(self):
        return (2 * self.symbols_per_block + 8) * self.N + self.window

    @property
    def symbols_per_block(self):
        return 32 if self.contestia else 64

    @property
    def samples_per_symbol(self):
        return self.N

    @property
    def sps(self):
        return self.fs / self.baud

    def status(self):
        state = "accroché" if self._locked else "recherche"
        name = "Contestia" if self.contestia else "Olivia"
        return "%s %d/%d : %s, qualité %.0f %%" % (
            name, self.tones, int(self.bandwidth), state, 100 * self.q)

    def reset(self):
        self._resampler = _Resampler(self.fs, self.internal_fs)
        self._x = np.zeros(0, dtype=np.float32)
        self._base = 0
        self._target = self._acquisition_length()
        self._pos = 0
        self._symbols = []
        self._locked = False
        self._offset = 0
        self._bad_blocks = 0
        self.q = 0.0

    def process(self, audio):
        self._new = []
        if audio is None or len(audio) == 0:
            return [] if self.emit is not None else list(self._new)
        x = np.asarray(audio, dtype=np.float32).ravel()
        self.history.extend((20 * np.log10(np.abs(x[::16]) + 1e-12)).tolist())
        converted = self._resampler.process(x)
        if not len(converted):
            return [] if self.emit is not None else list(self._new)
        self._x = np.concatenate((self._x, converted))
        if self._locked:
            self._decode_locked()
        else:
            self._acquire()
        return [] if self.emit is not None else list(self._new)

    def flush(self):
        return [] if self.emit is not None else list(self._new)

    def _demod(self, starts, offset=0, x=None):
        x = self._x if x is None else x
        starts = np.asarray(starts, dtype=np.int64)
        starts = starts[(starts >= 0) & (starts + self.window <= len(x))]
        if not len(starts):
            return np.zeros((0, self.bits)), np.zeros(0)
        indices = starts[:, None] + np.arange(self.window)[None, :]
        spectrum = np.fft.rfft(x[indices] * self.shape, axis=1)
        bins = self.first_bin + offset + 2 * np.arange(self.tones)
        if bins[0] < 0 or bins[-1] >= spectrum.shape[1]:
            return np.zeros((0, self.bits)), np.zeros(0)
        power = np.abs(spectrum[:, bins]) ** 2
        total = np.sum(power, axis=1) + 1e-30
        quality = np.max(power, axis=1) / total
        weighted = power * power
        weighted /= np.sum(weighted, axis=1, keepdims=True) + 1e-30
        soft = np.zeros((len(starts), self.bits), dtype=np.float64)
        for tone in range(self.tones):
            value = _binary_code(tone)
            for bit in range(self.bits):
                soft[:, bit] += weighted[:, tone] * (-1.0 if (value >> bit) & 1 else 1.0)
        return soft, quality

    def _acquire(self):
        size = self.symbols_per_block
        required = self._acquisition_length()
        while not self._locked and self._base + len(self._x) >= self._target:
            end_target = self._target
            start_target = end_target - required
            segment = self._x[start_target - self._base:end_target - self._base]
            best = None
            for phase in range(0, self.N, max(1, self.N // 16)):
                starts = phase + np.arange(0, len(segment) - phase - self.window + 1, self.N)
                for offset in range(-4, 5):
                    soft, _ = self._demod(starts, offset, segment)
                    if len(soft) < 2 * size:
                        continue
                    chars, _, _, scores, valid = _decode_blocks(soft, self.contestia)
                    for i in range(len(scores) - size):
                        if not valid[i] or scores[i] < 10.0:
                            continue
                        following = i + size
                        if following < len(scores) and valid[following] and scores[following] >= 6.0:
                            candidate = (float(min(scores[i], scores[following])), float(scores[i]), i, offset, phase)
                        elif scores[i] >= 30.0:
                            candidate = (float(scores[i]), float(scores[i]), i, offset, phase)
                        else:
                            continue
                        if best is None or candidate[0] > best[0]:
                            best = candidate
            if best is not None:
                _, _, block_index, offset, phase = best
                local_start = phase + block_index * self.N
                soft, _ = self._demod(
                    np.arange(local_start, local_start + size * self.N, self.N), offset, segment)
                chars, _, _, scores, valid = _decode_blocks(soft, self.contestia)
                if len(scores) and valid[0]:
                    absolute_end = start_target + local_start + size * self.N
                    self._locked = True
                    self._offset = offset
                    self._bad_blocks = 0
                    self._symbols = []
                    self._emit(chars[0], scores[0])
                    self._x = self._x[absolute_end - self._base:]
                    self._base = absolute_end
                    self._pos = 0
                    self._decode_locked()
                    return
            self._target += size * self.N
            next_start = self._target - required
            if next_start > self._base:
                cut = next_start - self._base
                self._x = self._x[cut:]
                self._base = next_start

    def _decode_locked(self):
        size = self.symbols_per_block
        while self._pos + self.window <= len(self._x):
            soft, _ = self._demod(np.array([self._pos]), self._offset)
            if not len(soft):
                break
            self._symbols.append(soft[0])
            self._pos += self.N
            if len(self._symbols) < size:
                continue
            block = np.asarray(self._symbols[:size])
            del self._symbols[:size]
            chars, _, _, scores, valid = _decode_blocks(block, self.contestia)
            if valid[0] and scores[0] >= 6.0:
                self._bad_blocks = 0
                self._emit(chars[0], scores[0])
            else:
                self._bad_blocks += 1
                self.q *= 0.8
                if self._bad_blocks >= 4:
                    self._locked = False
                    self._symbols = []
                    self._base += self._pos
                    self._x = self._x[self._pos:]
                    self._pos = 0
                    self._target = self._base + self._acquisition_length()
                    return
        if self._pos > 4 * self.N and len(self._x) > 8 * self.N:
            cut = self._pos - 2 * self.N
            self._x = self._x[cut:]
            self._base += cut
            self._pos -= cut

    def _emit(self, chars, score):
        text = _chars_text(chars)
        if not text:
            return
        self.q = 0.85 * self.q + 0.15 * min(1.0, float(score) / 30.0)
        self.messages.append(text)
        if len(self.messages) > 100:
            self.messages = self.messages[-50:]
        self._new.append(text)
        if self.emit is not None:
            self.emit(text)


class ContestiaDecoder(OliviaDecoder):
    """Variante Contestia : blocs de 32 symboles et alphabet 6 bits."""

    contestia = True
