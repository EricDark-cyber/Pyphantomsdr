"""JT65A audio decoder with synchronization and Reed-Solomon validation."""

import collections

import numpy as np

from .filters import StreamFIR, lowpass_taps
from .jt65_codec import decode_channel_symbols, unpack_message

SYMBOL_S = 0.372
SYNC_HZ = 1270.5
TONE_STEP_HZ = 2.6917
SYNC_PATTERN = (
    1, -1, -1, 1, 1, -1, -1, -1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, -1,
    1, 1, 1, -1, -1, 1, 1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1,
    -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1, 1, 1, -1, 1, -1, -1, 1,
    -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, 1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1,
)


def _tone_powers(segment, fs, frequencies, nfft=16384):
    if len(segment) == 0:
        return np.zeros(len(frequencies), dtype=np.float64)
    window = np.hanning(len(segment))
    spectrum = np.abs(np.fft.rfft(segment * window, n=nfft))
    bin_hz = fs / nfft
    result = []
    for frequency in frequencies:
        center = int(round(frequency / bin_hz))
        lo = max(0, center - 1)
        hi = min(len(spectrum), center + 2)
        result.append(float(np.max(spectrum[lo:hi])) if hi > lo else 0.0)
    return np.asarray(result)


def _make_spectra(audio, fs, max_hz=3200.0):
    n_symbol = max(1, int(round(SYMBOL_S * fs)))
    if len(audio) < n_symbol:
        return None
    hop = max(1, n_symbol // 16)
    starts = np.arange(0, len(audio) - n_symbol + 1, hop, dtype=np.int64)
    nfft = 1 << int(np.ceil(np.log2(max(1024, 2 * n_symbol))))
    nfft = min(nfft, 32768)
    bin_hz = fs / nfft
    max_bin = min(nfft // 2 + 1, int(max_hz / bin_hz) + 2)
    window = np.hanning(n_symbol)
    spectra = []
    for begin in range(0, len(starts), 256):
        indices = starts[begin:begin + 256]
        frames = np.asarray([audio[i:i + n_symbol] for i in indices])
        transform = np.fft.rfft(frames * window, n=nfft, axis=1)
        spectra.append(np.abs(transform[:, :max_bin]).astype(np.float32))
    if not spectra:
        return starts, np.zeros((0, max_bin), dtype=np.float32), bin_hz, hop
    return starts, np.concatenate(spectra, axis=0), bin_hz, hop


def _candidate_frequencies(spectra, bin_hz, count=12):
    if spectra.shape[0] == 0:
        return []
    average = np.mean(spectra, axis=0)
    order = np.argsort(average)[::-1]
    selected = []
    for index in order:
        frequency = float(index * bin_hz)
        if frequency < 100.0 or frequency > 3000.0:
            continue
        if all(abs(frequency - old) > 20.0 for old in selected):
            selected.append(frequency)
        if len(selected) >= count:
            break
    if all(abs(SYNC_HZ - old) > 20.0 for old in selected):
        selected.append(SYNC_HZ)
    return selected


def _sync_candidates(starts, spectra, bin_hz, frequencies, n_symbol, hop):
    pattern = np.asarray(SYNC_PATTERN)
    stride = max(1, int(round(n_symbol / hop)))
    length = 125 * stride + 1
    mask = pattern == 1
    results = []
    for frequency in frequencies:
        index = int(round(frequency / bin_hz))
        if index >= spectra.shape[1]:
            continue
        power = spectra[:, index]
        if len(power) < length:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(power, length)[:, ::stride]
        if windows.shape[0] == 0 or windows.shape[1] != 126:
            continue
        on = windows[:, mask].mean(axis=1)
        off = windows[:, ~mask].mean(axis=1)
        score = (on - off) / (on + off + 1e-12)
        best = int(np.argmax(score))
        results.append((float(score[best]), int(starts[best]), float(frequency), float(on[best]), float(off[best])))
    return sorted(results, reverse=True)


def _boundaries(fs):
    return [int(round(i * SYMBOL_S * fs)) for i in range(127)]


def _estimate_sync_frequency(audio, start, boundaries, fs, approximate):
    points = []
    nfft = 32768
    bin_hz = fs / nfft
    for i, bit in enumerate(SYNC_PATTERN):
        if bit != 1:
            continue
        segment = audio[start + boundaries[i]:start + boundaries[i + 1]]
        if len(segment) < 100:
            continue
        spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment)), n=nfft))
        center = int(round(approximate / bin_hz))
        radius = max(2, int(round(5.0 / bin_hz)))
        lo = max(1, center - radius)
        hi = min(len(spectrum) - 1, center + radius + 1)
        if hi <= lo:
            continue
        peak = lo + int(np.argmax(spectrum[lo:hi]))
        delta = 0.0
        if 0 < peak < len(spectrum) - 1:
            left, middle, right = np.log(spectrum[peak - 1:peak + 2] + 1e-20)
            denominator = left - 2 * middle + right
            if abs(denominator) > 1e-12:
                delta = float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
        points.append((i, (peak + delta) * bin_hz))
    if not points:
        return float(approximate), 0.0
    frequencies = [point[1] for point in points]
    median = float(np.median(frequencies))
    if len(points) < 4:
        return median, 0.0
    indices = np.asarray([point[0] for point in points], dtype=np.float64)
    slope, intercept = np.polyfit(indices, frequencies, 1)
    if abs(slope * 125.0) > 5.0:
        return median, 0.0
    return float(intercept), float(slope)


def _decode_candidate(audio, start, sync, fs, step):
    boundaries = _boundaries(fs)
    if start < 0 or start + boundaries[-1] > len(audio):
        return None
    base, drift = sync
    symbols = []
    for i, bit in enumerate(SYNC_PATTERN):
        if bit == 1:
            continue
        segment = audio[start + boundaries[i]:start + boundaries[i + 1]]
        current_sync = base + drift * i
        frequencies = current_sync + (np.arange(64) + 2) * step
        powers = _tone_powers(segment, fs, frequencies)
        symbols.append(int(np.argmax(powers)))
    if len(set(symbols)) < 6:
        return None
    try:
        decoded, errors = decode_channel_symbols(symbols)
        text = unpack_message(decoded)
        return (text, symbols, errors) if text else None
    except (ValueError, IndexError, ZeroDivisionError):
        return None


def decode_jt65(audio, fs=12000.0, submode=1, all_matches=False, exclude=None):
    audio = np.asarray(audio, dtype=np.float32).ravel()
    n_symbol = max(1, int(round(SYMBOL_S * fs)))
    if len(audio) < 2 * n_symbol:
        return []
    made = _make_spectra(audio, fs)
    if made is None:
        return []
    starts, spectra, bin_hz, hop = made
    frequencies = _candidate_frequencies(spectra, bin_hz)
    candidates = _sync_candidates(starts, spectra, bin_hz, frequencies, n_symbol, hop)
    boundaries = _boundaries(fs)
    results = []
    seen = set() if exclude is None else set(exclude)
    for score, start, approximate, _on, _off in candidates:
        if score < 0.12:
            break
        sync = _estimate_sync_frequency(audio, start, boundaries, fs, approximate)
        decoded = _decode_candidate(audio, start, sync, fs, TONE_STEP_HZ * submode)
        if decoded and decoded[0] not in seen:
            text = decoded[0]
            seen.add(text)
            results.append((text, score, start, sync))
            if not all_matches:
                break
        if len(results) >= 8:
            break
    return results


class JT65Decoder:
    def __init__(self, fs=12000.0, center=1500.0, emit=None, submode=1):
        self.fs_in = float(fs)
        self._decim = max(1, int(round(self.fs_in / 12000.0)))
        self.fs = self.fs_in / self._decim
        if self._decim > 1:
            cut = min(4500.0, 0.49 * self.fs)
            ntaps = int(min(511, max(63, np.ceil(6 * self.fs_in / 1200.0)))) | 1
            self._decim_fir = StreamFIR(lowpass_taps(cut, self.fs_in, ntaps))
        else:
            self._decim_fir = None
        self.center = float(center)
        self.emit = emit
        self.submode = int(submode)
        self._buf = np.zeros(0, dtype=np.float32)
        self._since_attempt = 0
        self._last_timer_length = -1
        self._known = set()
        self.messages = []
        self.history = collections.deque(maxlen=1500)
        self.q = 0.0
        self.thr_db = None
        self.draft = False

    def _reduce(self, audio):
        y = np.asarray(audio, dtype=np.float32).ravel()
        if self._decim_fir is not None:
            y = self._decim_fir.process(y)[::self._decim]
        return y

    def _decode(self, all_matches=False):
        results = decode_jt65(self._buf, self.fs, self.submode, all_matches=all_matches, exclude=self._known)
        new = []
        for text, score, _start, _sync in results:
            self.q = max(self.q, float(score))
            if text in self._known:
                continue
            self._known.add(text)
            self.messages.append(text)
            new.append(text)
        if self.emit is not None:
            for text in new:
                self.emit(text + "\n")
            return []
        return new

    def process(self, audio):
        if audio is None or len(audio) == 0:
            return []
        y = self._reduce(audio)
        if len(y) == 0:
            return []
        self.history.append(20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12))
        self._buf = np.concatenate([self._buf, y])
        self._since_attempt += len(y)
        maximum = int(60 * self.fs)
        if len(self._buf) > maximum:
            self._buf = self._buf[-maximum:]
        if len(self._buf) >= int(48 * self.fs) and self._since_attempt >= int(5 * self.fs):
            self._since_attempt = 0
            return self._decode()
        return []

    def flush(self):
        if len(self._buf) < int(47 * self.fs):
            return []
        self._since_attempt = 0
        return self._decode(all_matches=True)

    def on_timer(self):
        unchanged = len(self._buf) == self._last_timer_length
        self._last_timer_length = len(self._buf)
        if len(self._buf) < int(48 * self.fs) or self._since_attempt <= 0:
            return []
        if self._since_attempt < int(0.5 * self.fs) and not unchanged:
            return []
        self._since_attempt = 0
        return self._decode()

    def status(self):
        return "JT65 : %d message(s), synchronisation %.0f %%" % (len(self.messages), 100 * self.q)
