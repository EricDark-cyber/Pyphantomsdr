"""Réduction de bruit par réseau de neurones : RNNoise, récrit en NumPy.

Algorithme, réseau entraîné et poids (rnnoise_v01.npz) : RNNoise v0.1 de Jean-Marc Valin, Mozilla et Xiph.Org, licence BSD à trois
clauses, texte dans RNNOISE-COPYING.txt.  Article : « A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech
Enhancement », 2018.

Toutes les 10 ms, 42 nombres décrivent le son : niveau de 22 bandes et son évolution, hauteur de la voix, régularité.  Un petit
réseau à mémoire (88 000 poids) en déduit le gain de chaque bande.  Il a appris ce qu'est une VOIX sur des milliers
d'enregistrements ; les autres méthodes ne connaissent que le bruit.  Contrepartie : tout ce qui n'est pas de la parole (morse,
musique) est du bruit pour lui.
"""
import os

import numpy as np

FS = 48000                                                        # le réseau a été entraîné à ce débit
HOP, FRAME, BANDS = 480, 960, 22
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rnnoise_v01.npz")

_EDGES = 4 * np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100])      # points de 50 Hz
_LONGEST, _SHORTEST = 768, 60                                     # périodes de voix cherchées : 62 à 800 Hz
_SECOND = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2]


def _triangles():
    """Bandes triangulaires qui se recouvrent : une ligne par bande, une colonne par point de la FFT."""
    m = np.zeros((BANDS, HOP + 1))
    for i in range(BANDS - 1):
        j = np.arange(_EDGES[i + 1] - _EDGES[i])
        m[i, _EDGES[i] + j] += 1 - j / len(j)
        m[i + 1, _EDGES[i] + j] += j / len(j)
    return m


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NeuralNR:
    """Réduction de bruit neuronale d'une voix à 48 kHz ; garde son état d'un bloc à l'autre, retarde le son de 20 ms."""
    LEVEL = 1800.0                                                # niveau d'une voix attendu par le réseau (échelle 16 bits)
    _weights = None

    def __init__(self, reduction_db=18.0):
        if NeuralNR._weights is None:
            with np.load(WEIGHTS) as z:
                NeuralNR._weights = {k: z[k].astype(np.float32) / 256.0 for k in z.files}
        self.reduction_db = float(reduction_db)
        half = np.sin(0.5 * np.pi * np.sin(0.5 * np.pi * (np.arange(HOP) + 0.5) / HOP) ** 2)
        self.win = np.concatenate([half, half[::-1]])
        self.bands = _triangles()
        self.ends = np.ones(BANDS)
        self.ends[[0, -1]] = 2.0                                  # demi-triangles des deux bouts
        k = np.arange(BANDS)
        self.dct = np.cos((k[:, None] + 0.5) * k[None, :] * np.pi / BANDS) * np.sqrt(2.0 / BANDS)
        self.dct[:, 0] *= np.sqrt(0.5)
        self.reset()

    def reset(self):
        self.pending = np.zeros(0)
        self.before = np.zeros(HOP)
        self.ola = np.zeros(HOP)
        self.history = np.zeros(_LONGEST + FRAME)
        self.cepstra, self.at = np.zeros((8, BANDS)), 0
        self.period, self.strength = 0, 0.0
        self.state = {"vad_gru": np.zeros(24, np.float32), "noise_gru": np.zeros(48, np.float32), "denoise_gru": np.zeros(96, np.float32)}
        self.voice = 0.0                                          # probabilité qu'il y ait de la voix, de 0 à 1
        self.peak = 0.0

    # ------------------------------------------------------------------ réseau
    def _gru(self, name, x):
        w, h = self._weights, self.state[name]
        n = len(h)
        a, R = x @ w[name + "_w"] + w[name + "_b"], w[name + "_r"]
        gates = _sigmoid(a[:2 * n] + h @ R[:, :2 * n])
        keep, reset = gates[:n], gates[n:]
        new = np.maximum(a[2 * n:] + (h * reset) @ R[:, 2 * n:], 0.0)
        self.state[name] = h = keep * h + (1.0 - keep) * new
        return h

    def _network(self, f):
        w = self._weights
        d = np.tanh(f @ w["input_dense_w"] + w["input_dense_b"])
        v = self._gru("vad_gru", d)
        self.voice = float(_sigmoid(v @ w["vad_output_w"] + w["vad_output_b"])[0])
        n = self._gru("noise_gru", np.concatenate([d, v, f]))
        h = self._gru("denoise_gru", np.concatenate([v, n, f]))
        return _sigmoid(h @ w["denoise_output_w"] + w["denoise_output_b"]).astype(np.float64)

    # --------------------------------------------------------- hauteur de la voix
    @staticmethod
    def _two_best(xc, y, size):
        energy = np.concatenate([[0.0], np.cumsum(y[:size + len(xc)] ** 2)])
        score = np.where(xc > 0, xc ** 2 / np.maximum(1.0 + energy[size:size + len(xc)] - energy[:len(xc)], 1.0), -1.0)
        return np.argsort(-score, kind="stable")[:2]

    @staticmethod
    def _nudge(a, b, c):
        """Décalage d'un point si le sommet penche d'un côté."""
        return 1 if c - a > 0.7 * (b - a) else -1 if a - c > 0.7 * (b - c) else 0

    def _pitch(self):
        """Période de la voix en échantillons à 48 kHz (recherche du codec Opus)."""
        b = self.history
        x = 0.25 * np.concatenate([[0.0], b[1:-2:2]]) + 0.25 * b[1::2] + 0.5 * b[::2]           # à 24 kHz
        ac = np.array([x[:len(x) - k] @ x[k:] for k in range(5)])
        ac[0] *= 1.0001
        ac[1:] -= ac[1:] * (0.008 * np.arange(1, 5)) ** 2
        lpc, err = np.zeros(4), ac[0]
        for i in range(4 if ac[0] > 0 else 0):                    # blanchiment : le timbre ne doit pas masquer la hauteur
            r = -(lpc[:i] @ ac[i:0:-1] + ac[i + 1]) / err
            lpc[:i] = lpc[:i] + r * lpc[:i][::-1]
            lpc[i] = r
            err -= r * r * err
            if err < 0.001 * ac[0]:
                break
        lpc *= 0.9 ** np.arange(1, 5)
        x = np.convolve(x, np.concatenate([[1.0, lpc[0] + 0.8], lpc[1:] + 0.8 * lpc[:-1], [0.8 * lpc[3]]]))[:len(x)]
        size, span, far, near = FRAME // 2, (_LONGEST - 3 * _SHORTEST) // 2, _LONGEST // 2, _SHORTEST // 2
        now = x[far:far + size]
        coarse = np.correlate(x[:size + span:2][:size // 2 + span // 2 - 1], now[::2], "valid")
        xc = np.zeros(span)
        for c in self._two_best(coarse, x[::2], size // 2):
            for i in range(max(2 * c - 2, 0), min(2 * c + 3, span)):
                xc[i] = max(-1.0, now @ x[i:i + size])
        k = int(self._two_best(xc, x, size)[0])
        lag = _LONGEST - (2 * k - (self._nudge(*xc[k - 1:k + 2]) if 0 < k < span - 1 else 0))
        # La vraie période peut être une fraction de celle trouvée
        T0, old = min(lag // 2, far - 1), self.period // 2
        past = lambda t: now @ x[far - t:far - t + size]
        own = now @ now
        energy = np.maximum(own + np.concatenate([[0.0], np.cumsum(x[far - 1::-1][:far] ** 2 - x[far + size - 1:size - 1:-1] ** 2)]), 0.0)
        gain = lambda xy, yy: xy / np.sqrt(1.0 + own * yy)
        xy, yy, T = past(T0), energy[T0], T0
        g = g0 = gain(xy, yy)
        for k in range(2, 16):
            T1 = (2 * T0 + k) // (2 * k)
            if T1 < near:
                break
            T2 = (T0 if T1 + T0 > far else T0 + T1) if k == 2 else (2 * _SECOND[k] * T0 + k) // (2 * k)
            xy1, yy1 = 0.5 * (past(T1) + past(T2)), 0.5 * (energy[T1] + energy[T2])
            g1 = gain(xy1, yy1)
            bonus = self.strength if abs(T1 - old) <= 1 else 0.5 * self.strength if abs(T1 - old) <= 2 and 5 * k * k < T0 else 0.0
            if g1 > (max(0.4, 0.85 * g0 - bonus) if T1 < 3 * near else max(0.3, 0.7 * g0 - bonus)):
                xy, yy, T, g = xy1, yy1, T1, g1
        xy = max(0.0, xy)
        self.strength = float(min(1.0 if yy <= xy else xy / (yy + 1.0), g))
        side = self._nudge(past(T - 1), past(T), past(T + 1)) if T < far else 0
        self.period = max(2 * T + side, _SHORTEST)
        return self.period

    # --------------------------------------------------------------- une trame
    def _energy(self, P):
        return (self.bands @ P) * self.ends

    def _frame(self, x):
        X = np.fft.rfft(np.concatenate([self.before, x]) * self.win) / FRAME
        self.before = x
        self.history = np.concatenate([self.history[HOP:], x])
        ex = self._energy(X.real ** 2 + X.imag ** 2)
        if ex.sum() >= 0.04:                                      # sinon silence : ne pas troubler la mémoire du réseau
            T = self._pitch()
            P = np.fft.rfft(self.history[_LONGEST - T:_LONGEST - T + FRAME] * self.win) / FRAME              # une période plus tôt
            ep = self._energy(P.real ** 2 + P.imag ** 2)
            same = self._energy(X.real * P.real + X.imag * P.imag) / np.sqrt(0.001 + ex * ep)
            gains = self._network(self._features(ex, same, T))
            # Entre les harmoniques de la voix : on ajoute la période précédente, qui renforce la voix et non le bruit
            r = np.where(same > gains, 1.0, np.sqrt(np.clip(np.maximum(same, 0.0) ** 2 * (1 - gains ** 2) / (
                0.001 + gains ** 2 * np.maximum(1 - same ** 2, 0.0)), 0.0, 1.0)))
            X = X + ((r * np.sqrt(ex / (1e-8 + ep))) @ self.bands) * P
            X *= np.sqrt(ex / (1e-8 + self._energy(X.real ** 2 + X.imag ** 2))) @ self.bands
            X *= np.maximum(gains, 10.0 ** (-self.reduction_db / 20.0)) @ self.bands
        y = np.fft.irfft(X, FRAME) * FRAME * self.win
        out = y[:HOP] + self.ola
        self.ola = y[HOP:]
        return out

    def _features(self, ex, same, period):
        ly, top, follow = np.log10(1e-2 + ex), -2.0, -2.0
        for i in range(BANDS):
            ly[i] = max(top - 7.0, follow - 1.5, ly[i])
            top, follow = max(top, ly[i]), max(follow - 1.5, ly[i])
        c = ly @ self.dct
        c[0] -= 12.0
        c[1] -= 4.0
        self.cepstra[self.at] = c
        c1, c2 = self.cepstra[self.at - 1], self.cepstra[self.at - 2]
        self.at = (self.at + 1) % 8
        f = np.empty(42, np.float32)
        f[:BANDS] = c
        f[:6] = (c + c1 + c2)[:6]
        f[22:28] = (c - c2)[:6]
        f[28:34] = (c - 2 * c1 + c2)[:6]
        f[34:40] = (same @ self.dct)[:6]
        f[34] -= 1.3
        f[35] -= 0.9
        f[40] = 0.01 * (period - 300)
        apart = np.sum((self.cepstra[:, None] - self.cepstra[None]) ** 2, axis=2) + np.diag(np.full(8, 1e15))
        f[41] = apart.min(axis=1).sum() / 8.0 - 2.1               # une voix varie, un bruit se ressemble
        return f

    def process(self, x, level=None):
        """x : son à 48 kHz.  `level` : niveau (efficace) d'une voix dans ce son ; None pour le suivre ici."""
        data = np.concatenate([self.pending, np.asarray(x, dtype=np.float64)])
        count = len(data) // HOP
        out = np.zeros(count * HOP)
        if level is None and self.peak == 0.0 and count:          # au départ : le niveau de tout ce premier bloc
            self.peak = float(np.sqrt(np.max(np.mean(data[:count * HOP].reshape(count, HOP) ** 2, axis=1))))
        for i in range(count):
            x = data[i * HOP:(i + 1) * HOP]
            if level is None:                                     # les passages les plus forts des dernières secondes
                self.peak = max(float(np.sqrt(np.mean(x ** 2))), 0.997 * self.peak)
            scale = self.LEVEL / max(0.7 * self.peak if level is None else level, 1e-9)
            out[i * HOP:(i + 1) * HOP] = self._frame(x * scale) / scale
        self.pending = data[count * HOP:]
        return out.astype(np.float32)


__all__ = ["NeuralNR", "FS"]
