"""Décodeurs JS8Call Normal, Fast, Turbo, Slow et Ultra.

Les modes partagent LDPC(174,87), le CRC-12 et la couche Varicode/JSC, mais
ont des durées de symbole, des Costas et des taux de sous-échantillonnage
propres.
"""
import numpy as np

from .ft8 import FT8Decoder
from .js8_codec import decode_codeword, decode_frame, decode_message, encode_codeword_for_frame
from .js8_ldpc import JS8LDPC, encode_codeword

JS8_COSTAS = [4, 2, 5, 6, 1, 3, 0]
JS8_COSTAS_ALT = [
    [0, 6, 2, 3, 5, 4, 1],
    [1, 5, 0, 2, 3, 6, 4],
    [2, 5, 0, 6, 4, 1, 3],
]

JS8_MODES = {
    "Normal": {"nsps": 1920, "slot": 15.0, "downsps": 32, "start": 0.5, "costas": 1, "window": 18.0},
    "Fast": {"nsps": 1200, "slot": 10.0, "downsps": 20, "start": 0.2, "costas": 2},
    "Turbo": {"nsps": 600, "slot": 6.0, "downsps": 12, "start": 0.1, "costas": 2},
    "Slow": {"nsps": 3840, "slot": 30.0, "downsps": 32, "start": 0.5, "costas": 2},
    "Ultra": {"nsps": 384, "slot": 4.0, "downsps": 12, "start": 0.1, "costas": 2},
}


def _params(submode="Normal", alternate=False):
    if submode not in JS8_MODES:
        raise ValueError("Unknown JS8 submode: %s" % submode)
    mode = JS8_MODES[submode]
    modified = mode["costas"] == 2 or alternate
    patterns = JS8_COSTAS_ALT if modified else [JS8_COSTAS] * 3
    tsym = mode["nsps"] / 12000.0
    window = mode.get("window", 79 * tsym + 0.5 + mode["start"])
    return {
        "name": "JS8 " + submode, "nsym": 79, "tsym": tsym, "ntones": 8, "bps": 3,
        "gray": list(range(8)),
        "sync": {0: patterns[0], 36: patterns[1], 72: patterns[2]},
        "slot": mode["slot"], "window": window, "min_sync": 7, "rvec": None, "bt": 0.0,
        "downsps": mode["downsps"], "start": mode["start"], "nsps": mode["nsps"],
        "modified": modified,
    }


def format_mode_info(submode="Normal", center=None, active=None):
    """Décrit les paramètres utiles à l’affichage d’un mode JS8 dans une GUI."""
    p = _params(submode)
    baud = 1.0 / p["tsym"]

    def number(value):
        return ("%g" % value).replace(".", ",")

    parts = [
        "JS8 %s" % submode,
        "%s ms/symbole (%s baud)" % (number(p["tsym"] * 1000), number(baud)),
        "cycle %s s" % number(p["slot"]),
        "Costas %s" % ("modifié" if p["modified"] else "original"),
    ]
    if center is not None:
        parts.append("centre audio %d Hz" % int(round(center)))
    if active is not None:
        parts.append("actif" if active else "inactif")
    return " | ".join(parts)


def _tone_layout(patterns):
    tones = np.zeros(79, dtype=np.int64)
    sync_positions = set()
    for start, pattern in ((0, patterns[0]), (36, patterns[1]), (72, patterns[2])):
        tones[start:start + 7] = pattern
        sync_positions.update(range(start, start + 7))
    return tones, [k for k in range(79) if k not in sync_positions]


def encode_tones(message, transmission_type=0, alternate=False, submode="Normal"):
    """Encode une trame texte ou 87 bits utiles en 79 tonalités JS8."""
    if isinstance(message, str):
        codeword = encode_codeword_for_frame(message, transmission_type)
    else:
        codeword = encode_codeword(message)
    values = np.asarray(codeword, dtype=np.int64).reshape(58, 3) @ np.array([4, 2, 1])
    patterns = JS8_COSTAS_ALT if _params(submode, alternate)["modified"] else [JS8_COSTAS] * 3
    tones, data_positions = _tone_layout(patterns)
    tones[data_positions] = values.reshape(-1)
    return tones


def synth(tones, fs=12000, f0=1500.0, alternate=False, submode="Normal"):
    """Syntétise des tonalités JS8 pour les tests hors ligne."""
    from .ft8 import _phase
    tsym = _params(submode, alternate)["tsym"]
    return np.sin(_phase(np.asarray(tones), fs, f0, tsym, 0.0))


class JS8Decoder(FT8Decoder):
    """Décodeur JS8Call avec la même interface de flux que FT8Decoder."""

    AP_MAX = 0

    def __init__(self, fs=12000, emit=None, center=1500.0, threaded=None, alternate=False, submode="Normal"):
        p = _params(submode, alternate)
        super().__init__(fs, emit, mode="FT8", center=center, threaded=threaded,
                         params=p, downsps=p["downsps"])
        self.submode = submode
        self.mode = "JS8" if submode == "Normal" else "JS8 " + submode
        self.sync_min = 1.2
        self.max_candidates = 300
        self.alternate = bool(alternate)
        self.costas = JS8_COSTAS_ALT if p["modified"] else JS8_COSTAS
        self._set_js8_layout()
        self.ldpc = JS8LDPC()
        self._cpp_demo = None
        self._cq_pos = np.zeros(0, dtype=np.int64)
        self._cq_val = np.zeros(0, dtype=np.uint8)
        overlap = max(0.5, self.window_s - self.period)
        self.hop = max(1, min(self.hop, int(round(overlap * self.fs))))

    def _set_js8_layout(self):
        pos, tones = [], []
        for start, pattern in sorted(self.p["sync"].items()):
            pos.extend(range(start, start + len(pattern)))
            tones.extend(pattern)
        self.sync_pos = np.asarray(pos, dtype=np.int64)
        self.sync_tone = np.asarray(tones, dtype=np.int64)
        sync_set = set(pos)
        self.data_pos = np.asarray([k for k in range(self.nsym) if k not in sync_set], dtype=np.int64)
        n = self._n
        self.sync_ref = np.exp(-2j * np.pi * self.sync_tone[:, None] * n[None, :] / self.sps)
        self.gray = np.arange(8, dtype=np.int64)
        values = np.arange(8)
        self.bit_sets = [((values >> (2 - bit)) & 1).astype(bool) for bit in range(3)]

    @staticmethod
    def _metrics_from_powers(powers):
        high = np.max(powers[:, 4:8], axis=1) - np.max(powers[:, 0:4], axis=1)
        middle = np.max(powers[:, [2, 3, 6, 7]], axis=1) - np.max(powers[:, [0, 1, 4, 5]], axis=1)
        low = np.max(powers[:, [1, 3, 5, 7]], axis=1) - np.max(powers[:, [0, 2, 4, 6]], axis=1)
        return np.stack([high, middle, low], axis=1).reshape(-1)

    @staticmethod
    def _normalize_js8(metrics):
        mean = float(np.mean(metrics))
        variance = float(np.mean((metrics - mean) ** 2))
        scale = np.sqrt(variance if variance > 0 else np.mean(metrics * metrics))
        if scale <= 0:
            return None
        return 2.83 * metrics / scale

    def _bit_metrics(self, cs):
        powers = np.abs(cs[self.data_pos])
        amplitude = self._normalize_js8(self._metrics_from_powers(powers))
        logarithmic = self._normalize_js8(self._metrics_from_powers(np.log(powers + 1e-32)))
        return [metric for metric in (amplitude, logarithmic) if metric is not None]

    def _tones_of(self, bits):
        values = np.asarray(bits, dtype=np.int64).reshape(-1, 3) @ np.array([4, 2, 1])
        tones = np.zeros(self.nsym, dtype=np.int64)
        tones[self.sync_pos] = self.sync_tone
        tones[self.data_pos] = values
        return tones

    def _guess_cq(self, metrics, info, ok, bits):
        return np.zeros(len(ok), dtype=bool)

    def _one_pass(self, x, seen):
        """Les passes 0–3 suivent JS8Call ; 4–5 sont des retries logarithmiques."""
        candidates = self._candidates(x)
        self.last_candidates += len(candidates)
        if not candidates:
            return []
        spectrum = np.fft.rfft(x)
        band = np.abs(spectrum[int(300 / self.df):int(min(2700.0, self.fs / 2 - 100) / self.df)]) ** 2
        noise_x = np.percentile(band, 25) / 0.2877 + 1e-30
        rows, info = [], []
        for candidate, (frequency, start) in enumerate(candidates):
            demodulated = self._demodulate(spectrum, frequency, start)
            if demodulated is None:
                continue
            cs, fine_frequency, fine_start = demodulated
            metrics = self._bit_metrics(cs)
            for metric_index, metric in enumerate(metrics):
                pass_indices = (0, 2, 3) if metric_index == 0 else (1, 4, 5)
                for pass_index in pass_indices:
                    row = metric.copy()
                    if pass_index in (2, 4):
                        row[:24] = 0.0
                    elif pass_index in (3, 5):
                        row[:48] = 0.0
                    rows.append(row)
                    info.append((candidate, metric_index, pass_index, cs, fine_frequency, fine_start))
        if not rows:
            return []
        rows = np.asarray(rows)
        output = []
        for pass_index in range(6):
            indices = [i for i, item in enumerate(info) if item[2] == pass_index]
            if not indices:
                continue
            ok, decoded = self.ldpc.decode(rows[indices], iters=30)
            for local_index, index in enumerate(indices):
                if not ok[local_index]:
                    continue
                bits = decoded[local_index]
                if not np.any(bits):
                    continue
                metric = rows[index]
                hard_errors = int(np.count_nonzero((bits > 0) != (metric > 0)))
                if hard_errors >= 60:
                    continue
                decoded_frame = decode_codeword(bits)
                if decoded_frame is None:
                    continue
                frame, transmission_type = decoded_frame
                text = decode_frame(frame, transmission_type)
                if not text or text in seen:
                    continue
                candidate, _, _, cs, frequency, start = info[index]
                if any(abs(item[2] - frequency) < 3.0 and abs(item[3] - start) < 0.5 for item in output):
                    continue
                tones = self._tones_of(bits)
                snr = self._snr(cs, tones, self.sps * noise_x / self.n_d)
                output.append((text, snr, frequency, start, tones))
                seen.add(text)
        return output

    def decode_text(self, bits):
        values = [int(bit) for bit in bits]
        if len(values) >= 174:
            decoded = decode_codeword(values[:174])
        elif len(values) >= 87:
            decoded = decode_message(values[:87])
        else:
            return None
        if decoded is None:
            return None
        frame, transmission_type = decoded
        return decode_frame(frame, transmission_type) or frame
