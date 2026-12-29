"""Morse (CW) : trouve la suite de points, de traits et de silences la plus vraisemblable.

Comparer l'enveloppe à un seuil demande un signal très au-dessus du bruit : un creux au milieu d'un trait suffit à en
faire deux points.  Ici rien n'est décidé sur un instant isolé.

  1. La note est ramenée à 0 Hz et suivie (elle peut être à ± 50 Hz de la fréquence réglée).
  2. Pour chaque vitesse possible (5 à 60 mots par minute, 15 valeurs), le signal est cumulé sur la durée d'un point,
     ce que la phase stable d'un manipulateur permet : c'est le filtre le mieux adapté.  On en tire, tous les sixièmes de
     point, le degré de confiance dans « touche enfoncée » contre « touche levée ».
  3. Une recherche du meilleur chemin (Viterbi, avec les durées) assemble des signaux de 1 ou 3 points et des silences de
     1, 3 ou 7 points, avec la tolérance qu'il faut pour une manipulation à la main.
  4. La vitesse retenue est celle dont le chemin explique le mieux les dernières secondes.  Tous les chemins sont alors
     notés sur une même mesure du signal (cumul de 25 ms) : chaque vitesse ayant son filtre, leurs propres notes ne se
     comparent pas.
  5. Rien n'est écrit tant que le chemin n'est pas nettement plus vraisemblable que « du bruit seul » ; le début de
     l'émission, gardé en attente, est alors écrit aussi.  Une suite sans signe qui mêle points et traits, ou aux
     durées désordonnées, n'est pas du morse (voix, coupures) : l'écriture s'arrête.

Le texte sort avec une à deux secondes de retard : c'est le prix à payer pour juger chaque signe avec ce qui le suit.
"""
import collections

import numpy as np

from .baseband import Baseband

MORSE = {".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H",
         "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P",
         "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
         "-.--": "Y", "--..": "Z", "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
         ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9", ".-.-.-": ".", "--..--": ",",
         "..--..": "?", "-..-.": "/", "-...-": "=", ".-.-.": "+", "-....-": "-", ".--.-.": "@", "---...": ":",
         ".----.": "'", "-.--.": "(", "-.--.-": ")", "...-.-": "<SK>", "-.-.-": "<KA>", ".-...": "<AS>"}

STEPS = 6                                                    # pas de temps par point
RATIO = 1.19                                                 # écart entre deux vitesses essayées
SHORTEST = 3                                                 # durée minimale d'un signal ou d'un silence, en pas
LONGEST_ON, LONGEST_OFF = 30, 72
COVER = 0.85                                                 # durée cumulée, en points
CEILING = 5.0                                                # amplitude (en écarts de bruit) au-delà de laquelle rien ne change
FLOOR = 2.4                                                  # signal le plus faible envisagé
OPEN = 20.0                                                  # avance sur « du bruit seul » (en nats) pour commencer à écrire
LEAK = 8.0                                                   # ... et ce qu'elle perd par seconde de silence avant cela
FADE_DB = 8.0                                                # évanouissement le plus rapide suivi (dB par seconde)
BESIDE_HZ = 110.0                                            # largeur de bande du bruit mesuré à côté de la note
JUDGE_COVER, JUDGE_CEILING, JUDGE_S = 0.025, 3.0, (5.0, 10.0)      # choix de la vitesse : cumul (s), amplitude maximale, durée jugée (s)
UNEVEN = 0.08                                                # irrégularité des durées au-delà de laquelle ce n'est pas un manipulateur (0,002 à 0,06 ; voix : 0,16)
TRACE_S = 0.012                                              # cumul de l'enveloppe affichée, et du seuil imposé (s)
WAIT = 0.8                                                   # avance du suivi de fréquence sur la lecture (s)


def _duration(d, center, spread):
    """Vraisemblance (log) d'une durée de `d` pas quand on en attend `center`."""
    return -0.5 * (np.log(d / center) / spread) ** 2 - np.log(d * spread * np.sqrt(2 * np.pi))


_ON = np.arange(SHORTEST, LONGEST_ON + 1)
_OFF = np.arange(SHORTEST, LONGEST_OFF + 1)
_DOT, _DASH = np.log(0.5) + _duration(_ON, STEPS, 0.24), np.log(0.5) + _duration(_ON, 3.2 * STEPS, 0.26)
_GAPS = np.array([np.log(0.58) + _duration(_OFF, STEPS, 0.28), np.log(0.32) + _duration(_OFF, 3 * STEPS, 0.30),
                  np.log(0.10) + _duration(_OFF, 7 * STEPS, 0.40)])
_P_ON, _P_OFF = np.logaddexp(_DOT, _DASH).astype(np.float32), np.logaddexp.reduce(_GAPS).astype(np.float32)
_IS_DASH = _DASH > _DOT
_GAP_KIND = _GAPS.argmax(axis=0)                             # 0 : dans le signe, 1 : entre signes, 2 : entre mots
_BACK_ON = np.arange(SHORTEST)[:, None] - _ON[None, :]
_BACK_OFF = np.arange(SHORTEST)[:, None] - _OFF[None, :]
_ROW = np.arange(SHORTEST)


class _Speed:
    """Meilleur chemin pour une durée de point donnée.  Les instants sont comptés en pas depuis le début."""
    def __init__(self, dot_ms):
        self.dot = float(dot_ms)
        self.step = self.dot / STEPS                          # ms
        self.cost = np.float32(-np.log(self.step / 10.0))     # rend comparables des durées comptées en pas différents
        self.keep = int((JUDGE_S[1] + 1.0) * 1000.0 / self.step)      # pas gardés : de quoi revenir sur la durée jugée
        size = 2 * self.keep + 2000
        self.first = -LONGEST_OFF - 1                         # instant de la case 0
        self.sum = np.zeros(size, dtype=np.float64)           # confiance cumulée dans « touche enfoncée »
        self.on = np.full(size, -1e9)                         # meilleur chemin dont un signal finit ici
        self.off = np.full(size, -1e9)                        # ... dont un silence finit ici
        self.from_on = np.zeros(size, dtype=np.int64)         # instant où ce signal, ce silence, a commencé
        self.from_off = np.zeros(size, dtype=np.int64)
        self.n = -self.first                                  # prochaine case à remplir
        self.idle, self.idle_from = 0.0, None                 # silence plus long que tous les autres
        self.rest = np.zeros(0, dtype=np.float32)
        self.off[self.n - 1] = 0.0

    def time(self):
        return self.n + self.first                            # instant du prochain pas

    def add(self, trust):
        """Ajoute des pas de temps ; ils sont traités par trois, durée minimale d'un signal ou d'un silence."""
        trust = np.concatenate([self.rest, trust])
        blocks = len(trust) // SHORTEST
        self.rest = trust[blocks * SHORTEST:]
        if self.n + blocks * SHORTEST + 4 >= len(self.sum):
            self._forget()
        s, on, off, a, b = self.sum, self.on, self.off, self.from_on, self.from_off
        n = self.n
        p_on, p_off = _P_ON + self.cost, _P_OFF + self.cost
        s[n:n + blocks * SHORTEST] = s[n - 1] + np.cumsum(trust[:blocks * SHORTEST], dtype=np.float64)
        for _ in range(blocks):
            # la case i vaut pour la fin du pas i : un signal de d pas finissant en i a commencé après la case i - d
            i = _BACK_ON + n
            v = off[i] - s[i] + p_on
            k = v.argmax(axis=1)
            on[n:n + SHORTEST] = v[_ROW, k] + s[n:n + SHORTEST]
            a[n:n + SHORTEST] = _ON[k]
            v = on[_BACK_OFF + n] + p_off
            k = v.argmax(axis=1)
            top = v[_ROW, k]
            for j in range(SHORTEST):
                old = on[n + j - LONGEST_OFF - 1] - 6.0
                if old > self.idle:
                    self.idle, self.idle_from = old, n + j - LONGEST_OFF - 1 + self.first
                if self.idle >= top[j]:
                    off[n + j] = self.idle
                    b[n + j] = 0 if self.idle_from is None else n + j + self.first - self.idle_from
                else:
                    off[n + j] = top[j]
                    b[n + j] = _OFF[k[j]]
            n += SHORTEST
        self.n = n

    def _forget(self):
        """Libère de la place : les anciens pas ne servent plus."""
        cut = self.n - self.keep
        for name in ("sum", "on", "off", "from_on", "from_off"):
            array = getattr(self, name)
            array[:self.keep] = array[cut:self.n].copy()
        base = self.sum[0]
        self.sum[:self.keep] -= base
        self.first += cut
        self.n = self.keep

    def best(self):
        """(note, case, touche enfoncée) du meilleur chemin en cours."""
        n = self.n
        lo = max(n - LONGEST_OFF - 1, 1)
        k = lo + int(np.argmax(self.on[lo:n]))
        up, where = self.on[k], k
        if self.idle > up:
            up, where = self.idle, None
        lo = max(n - LONGEST_ON, 1)
        running = self.off[lo:n] - self.sum[lo:n]
        k = lo + int(np.argmax(running))
        down = running[k - lo] + self.sum[n - 1]
        return (down, k, True) if down > up else (up, where, False)

    def path(self, since):
        """Signaux et silences du meilleur chemin, à partir de l'instant `since` (en pas) : liste, dans l'ordre, de
        (début, fin, durée ou None si en cours, enfoncée, confiance)."""
        _, k, down = self.best()
        out, end = [], self.n - 1
        if k is None:
            if self.idle_from is None:
                return out
            k = self.idle_from - self.first
        out.append((k + self.first, end + self.first, None, down, self.sum[end] - self.sum[k] if down else 0.0))
        while k > LONGEST_OFF + 1 and k + self.first > since:
            down = not down
            d = int(self.from_on[k] if down else self.from_off[k])
            if d <= 0:
                break
            j = k - d
            if j < 0:
                break
            out.append((j + self.first, k + self.first, d, down, self.sum[k] - self.sum[j] if down else 0.0))
            k = j
        out.reverse()
        return out


class CWDecoder:
    """Lit le morse dans l'audio, autour de `center`.  `emit` reçoit le texte."""

    def __init__(self, fs, center, emit):
        self.emit = emit
        self.bb = Baseband(fs, center, 75.0, 110.0)
        self.fs = self.bb.fs_out
        self.auto_speed = True
        self.manual_thr = None                                # seuil imposé (amplitude), ou None = automatique
        self.history = collections.deque(maxlen=1500)         # enveloppe en dB (100 points par seconde)
        self.thr_db = None                                    # seuil en vigueur, pour l'affichage
        self.dot = 60.0                                       # durée d'un point (60 ms = 20 mots/min)
        self.tone = 0.0                                       # écart de la note à la fréquence réglée (Hz)
        self.noise, self.level = None, 0.0                    # bruit (puissance par Hz) et force du signal (idem)
        self._audio, self._audio_n = [], 0                    # son en attente de calcul
        self._raw = np.zeros(0, dtype=np.complex64)           # note ramenée près de 0 Hz, pas encore lue
        self._recent = np.zeros(0, dtype=np.complex64)        # 4 dernières secondes, pour le suivi
        self._before = np.zeros(0, dtype=np.complex64)        # note suivie, juste avant _raw
        self._phase = 0.0
        self._clear(0)
        self._since_look, self._quiet = 0, 0                  # échantillons depuis la dernière mesure, mesures depuis la dernière relecture
        self._emitted = 0.0                                   # fin du dernier signe écrit (ms)
        self._decim = 0
        self._reset([1200.0 / 60.0 * RATIO ** k for k in range(15)])

    # ------------------------------------------------------------ réglages
    def _reset(self, dots):
        now = (self._sum_at + len(self._sum) - 1) / self.fs * 1000.0
        self.speeds = [_Speed(d) for d in dots]
        self._t0 = now                                        # instant 0 des chemins (ms)
        self._done = [0] * len(dots)                          # pas déjà donnés à chaque vitesse
        self._at = min(range(len(dots)), key=lambda i: abs(np.log(dots[i] / self.dot)))
        self._written = 0.0                                   # tout ce qui commence avant (ms) est écrit ou jeté
        self._pending, self._run, self._marks = [], 0.0, 0
        self._codes, self._odd = collections.deque(maxlen=10), collections.deque(maxlen=10)     # derniers signes, irrégularité
        self._open = False
        self._leaked = 0.0                                    # silence en cours déjà décompté (ms)
        self._space = True

    def set_speed(self, wpm):
        """Vitesse imposée en mots par minute, ou None pour l'estimation automatique."""
        auto = wpm is None
        if not auto:
            dot = 1200.0 / float(wpm)
            if self.auto_speed or dot != self.dot:
                self.dot = dot
                self._reset([dot])
        elif not self.auto_speed:
            self._reset([1200.0 / 60.0 * RATIO ** k for k in range(15)])
        self.auto_speed = auto

    def set_threshold_db(self, db):
        """Seuil imposé (dB, même échelle que le tracé), ou None pour le seuil automatique."""
        self.manual_thr = None if db is None else 10.0 ** (db / 20.0)

    def wpm(self):
        return 1200.0 / self.dot

    # ------------------------------------------------------------ signal
    def process(self, audio):
        self._audio.append(np.asarray(audio, dtype=np.float32))
        self._audio_n += len(audio)
        if self._audio_n < 0.1 * self.bb.fs:                  # par dixièmes de seconde : trois fois moins de calcul
            return
        z = self.bb.process(np.concatenate(self._audio))
        self._audio, self._audio_n = [], 0
        if len(z) == 0:
            return
        self._raw = np.concatenate([self._raw, z])
        self._recent = np.concatenate([self._recent, z])[-int(4.0 * self.fs):]
        self._since_look += len(z)
        if self._since_look >= 0.25 * self.fs or self.noise is None:
            self._since_look = 0
            before = self.tone
            self._look()
            self._quiet += 1
            if not self._open and abs(self.tone - before) > 4.0 and self._quiet >= 6:
                self._replay()
        ready = len(self._raw) - int(WAIT * self.fs)
        if ready <= 0 or self.noise is None:
            return
        turn = 2 * np.pi * self.tone / self.fs
        ahead = self._raw * np.exp(-1j * (self._phase + turn * np.arange(len(self._raw))))
        self._raw = self._raw[ready:]
        x = ahead[:ready]
        self._phase = (self._phase + turn * ready) % (2 * np.pi)
        self._around(ahead, ready)
        self._sum = np.concatenate([self._sum, self._sum[-1] + np.cumsum(x)])
        self._measure(len(x))
        self._trace(len(x))
        for i, speed in enumerate(self.speeds):
            self._feed(i, speed)
        keep = int((JUDGE_S[1] + 1.5) * self.fs)
        if len(self._sum) > 2 * keep:
            cut = len(self._sum) - keep
            self._sum = self._sum[cut:]; self._common = self._common[cut:]; self._sum_at += cut
            self._floor = self._floor[cut:]; self._power = self._power[cut:]
            self._sum -= self._sum[0]; self._common -= self._common[0]
        if len(self.speeds) > 1 and self._since_look == 0:
            self._choose()
        self._read()

    def _now(self):
        """Rang du dernier échantillon reçu."""
        return self._sum_at + len(self._sum) - 1 + len(self._raw)

    def _replay(self):
        """Une note vient d'être trouvée ailleurs et rien n'est écrit : on relit ce qui précède avec cette fréquence."""
        keep = int(np.clip(self._now() - self._emitted / 1000.0 * self.fs, len(self._raw), len(self._recent)))
        now = self._now()
        self._raw, self._before = self._recent[len(self._recent) - keep:], np.zeros(0, dtype=np.complex64)
        self._clear(now - keep)
        self._reset([speed.dot for speed in self.speeds])
        self._quiet = 0

    def _clear(self, at):
        """Cumuls remis à zéro ; le prochain échantillon lu aura le rang `at` + 1."""
        self._sum, self._sum_at = np.zeros(1, dtype=np.complex128), at      # cumul du signal suivi, rang du premier élément
        self._common = np.zeros(1)                            # confiance cumulée, mesure commune à toutes les vitesses
        self._floor = np.full(1, 1e-30)                       # bruit à cet instant, à côté de la note (puissance par Hz)
        self._power = np.zeros(1)                             # force de la note autour de cet instant

    def _look(self):
        """Fréquence de la note, bruit autour d'elle, force du signal, d'après les dernières secondes."""
        x = self._recent
        if not self._open:                                    # la station précédente ne compte plus
            x = x[-int(max(self._now() - self._emitted / 1000.0 * self.fs, 0.8 * self.fs)):]
        n = len(x)
        if n < 0.5 * self.fs:
            return
        power = np.abs(np.fft.fft(x * np.hanning(n), 4096)) ** 2 / (0.375 * n * self.fs)      # puissance par Hz
        freq = np.fft.fftfreq(4096, 1.0 / self.fs)
        near = np.abs(freq) <= 55.0
        f, p = freq[near], power[near]
        order = np.argsort(f); f, p = f[order], p[order]
        self.noise = max(float(np.median(p)) / np.log(2.0), 1e-30)
        k = int(np.argmax(p))
        if p[k] > 14.0 * self.noise:                          # une raie nette : la porteuse découpée
            here = p[np.abs(f - self.tone) < 1.5]
            if len(here) == 0 or p[k] > 2.0 * here.max():     # on ne quitte la note suivie que pour une nettement plus forte
                self.tone = float(f[k])
            else:
                close = np.abs(f - self.tone) < 1.5
                self.tone = float(f[close][np.argmax(p[close])])
        # force du signal : puissance dans ± 12 Hz autour de la note, touche enfoncée un peu moins de la moitié du temps
        strongest = 0.0
        for seconds in (1.0, 2.0, 4.0):
            m = int(seconds * self.fs)
            if n >= m:
                y = x[-m:] * np.exp(-2j * np.pi * self.tone / self.fs * np.arange(m))
                w = max(int(0.04 * self.fs), 1)
                c = np.concatenate([[0], np.cumsum(y)])
                blocks = np.abs(c[w:] - c[:-w]) ** 2 / (w * w)
                strongest = max(strongest, float(np.mean(blocks)) - self.noise / 0.04)
        self.level = max(strongest / 0.45, 0.0)               # A², amplitude au carré

    def _around(self, ahead, count):
        """Bruit et force de la note, instant par instant, pour les `count` échantillons qui vont être lus.

        Le bruit est pris à côté de la note AU MÊME MOMENT : un claquement, une voix, un souffle qui monte sont aussi
        forts à côté que sur la note, et ne passent pas pour des points.  La force de la note est son maximum alentour,
        compté d'autant moins qu'il est loin (FADE_DB par seconde) : elle suit les évanouissements."""
        past = int(0.8 * self.fs)
        x = np.concatenate([self._before, ahead])
        n = len(x)

        def mean(values, w):                                  # moyenne glissante centrée
            c = np.concatenate([[0], np.cumsum(values)])
            lo, hi = np.clip(np.arange(n) - w // 2, 0, n), np.clip(np.arange(n) - w // 2 + w, 0, n)
            return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)

        w = max(int(0.04 * self.fs), 2)
        note = mean(x, w)
        beside = mean(np.abs(x - note) ** 2, 2 * w) / BESIDE_HZ
        b = max(int(0.02 * self.fs), 1)                       # maximum glissant, par blocs de 20 ms
        m = max(n // b, 1)
        tops = np.abs(note[:m * b]).reshape(m, -1).max(axis=1) ** 2
        reach = int(0.8 * self.fs / b)
        padded = np.concatenate([np.zeros(reach), tops, np.zeros(reach)])
        weight = 10 ** (-0.1 * FADE_DB * np.abs(np.arange(-reach, reach + 1)) * b / self.fs)
        tops = (np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1) * weight).max(axis=1)
        k = len(self._before) + np.arange(count)
        self._floor = np.concatenate([self._floor, np.maximum(beside[k], 0.7 * self.noise)])
        self._power = np.concatenate([self._power, tops[np.minimum(k // b, m - 1)]])
        self._before = x[:len(self._before) + count][-past:]

    def _trace(self, count):
        """Enveloppe affichée, et seuil en vigueur."""
        w = max(int(TRACE_S * self.fs), 2)
        ends = np.arange(len(self._sum) - count + self._decim, len(self._sum), 5)
        self._decim = int((self._decim - count) % 5)
        ends = ends[ends >= w]
        if len(ends):
            self.history.extend((20 * np.log10(np.abs(self._sum[ends] - self._sum[ends - w]) / w + 1e-12)).tolist())
        if self.manual_thr is not None:
            self.thr_db = 20 * np.log10(self.manual_thr + 1e-12)
        else:
            cover = COVER * self.dot / 1000.0
            a = max(np.sqrt(self.level * cover / self.noise), FLOOR)
            self.thr_db = 20 * np.log10(np.sqrt(self.noise / cover) * (0.5 * a + 0.6) + 1e-12)

    def _trust(self, size, width, cover, ceiling, at):
        """Logarithme du rapport de vraisemblance « touche enfoncée » / « touche levée » pour un cumul de `width`
        échantillons : le bruit seul suit une loi de Rayleigh, la note dans le bruit une loi de Rice."""
        noise = self._floor[at]
        level = np.clip(self._power[at] - 2.0 * self.noise / 0.04, 0.01 * self.level, self.level)
        y = size / np.sqrt(noise * width * self.fs)
        a = np.maximum(np.sqrt(level * cover / noise), FLOOR)
        y, a = y * np.minimum(ceiling / a, 1.0), np.minimum(a, ceiling)      # signal fort : seule la forme compte
        v = 2.0 * a * y
        return v - 0.5 * np.log1p(2 * np.pi * v * v / (1.0 + v)) - a * a                         # log I0(v) - a²

    def _measure(self, count):
        """Prolonge la mesure commune de `count` échantillons."""
        w = max(int((JUDGE_COVER if self.manual_thr is None else TRACE_S) * self.fs), 2)
        last = len(self._sum) - 1
        at = np.arange(last - count + 1, last + 1) - w // 2   # centre du cumul : la mesure s'arrête un peu avant la fin
        lo, hi = np.clip(at - w // 2, 0, last), np.clip(at - w // 2 + w, 0, last)
        if self.manual_thr is not None:
            trust = 14.0 * np.log(np.abs(self._sum[hi] - self._sum[lo]) / w / self.manual_thr + 1e-9)
        else:
            trust = self._trust(np.abs(self._sum[hi] - self._sum[lo]), w, JUDGE_COVER, JUDGE_CEILING, np.clip(at, 0, last))
        self._common = np.concatenate([self._common, self._common[-1] + np.cumsum(np.clip(trust, -8.0, 9.0) / w)])
        self._lag = w // 2                                    # l'élément n de la mesure vaut pour l'échantillon n - _lag

    def _choose(self):
        """Vitesse dont le chemin explique le mieux les dernières secondes."""
        # tous jugés sur le même intervalle : il s'arrête où en est la vitesse la plus lente, dont le filtre est le plus long
        late = max(0.5 * COVER * speed.dot + (SHORTEST + 1) * speed.step for speed in self.speeds) / 1000.0
        stop = self._sum_at + len(self._common) - 1 - late * self.fs
        start = max(stop - float(np.clip(0.07 * self.speeds[self._at].dot, *JUDGE_S)) * self.fs, self._sum_at)      # 70 points
        if not self._open:                                    # après un long silence : une autre station, jugée seule
            start = max(start, self._emitted / 1000.0 * self.fs)
        if stop <= start:
            return
        begin = self._t0 / 1000.0 * self.fs
        notes = []
        for speed in self.speeds:
            step = speed.step / 1000.0 * self.fs
            path = speed.path((start - begin) / step - 1)
            note = 0.0
            down = [(a, b) for a, b, _, on, _ in path if on]
            if down:
                t = np.clip(begin + (np.array(down, dtype=np.float64) + 1.0) * step, start, stop)
                k = np.clip(np.rint(t).astype(np.int64) - self._sum_at + self._lag, 0, len(self._common) - 1)
                note = float(np.sum(self._common[k[:, 1]] - self._common[k[:, 0]]))
            for a, b, d, on, _ in path:
                if d is not None and start < begin + (b + 1) * step <= stop:
                    note += float(speed.cost) + (float(_P_ON[d - SHORTEST]) if on else float(_P_OFF[d - SHORTEST]) if d <= LONGEST_OFF else -6.0)
            notes.append(note)
        k = int(np.argmax(notes))
        if k != self._at and notes[k] > notes[self._at] + (4.0 if self._open else 0.0):
            self._at = k
            if not self._open:                                # rien n'est encore écrit : on relit l'attente à cette vitesse
                self._written = max(self._emitted, (stop / self.fs - JUDGE_S[1] + 1.0) * 1000.0)
                self._forget_pending()

    def _feed(self, i, speed):
        """Confiance dans « touche enfoncée » à chaque pas de cette vitesse, donnée à la recherche du chemin."""
        cover = COVER * speed.dot / 1000.0                    # s
        half = 0.5 * cover * self.fs
        end = self._sum_at + len(self._sum) - 1 - half
        step = speed.step / 1000.0 * self.fs
        begin = self._t0 / 1000.0 * self.fs
        last = int(np.floor((end - begin) / step - 0.5))
        if last < self._done[i]:
            return
        at = begin + (np.arange(self._done[i], last + 1) + 0.5) * step
        self._done[i] = last + 1
        hi = np.rint(at + half).astype(np.int64) - self._sum_at
        lo = np.rint(at - half).astype(np.int64) - self._sum_at
        top = len(self._sum) - 1
        hi, lo = np.clip(hi, 0, top), np.clip(lo, 0, top)
        if self.manual_thr is not None:                       # seuil imposé : on compte le temps passé au-dessus
            lo = np.rint(at - 0.5 * step).astype(np.int64) - self._sum_at + self._lag
            hi = np.rint(at + 0.5 * step).astype(np.int64) - self._sum_at + self._lag
            trust = self._common[np.clip(hi, 0, top)] - self._common[np.clip(lo, 0, top)]
        else:
            trust = self._trust(np.abs(self._sum[hi] - self._sum[lo]), np.maximum(hi - lo, 1), cover, CEILING,
                                np.clip((lo + hi) // 2, 0, top)) / (COVER * STEPS)
        speed.add(np.clip(trust, -3.0, 3.0).astype(np.float32))

    # ------------------------------------------------------------ texte
    def _read(self):
        now = (self._sum_at + len(self._sum) - 1) / self.fs * 1000.0
        speed = self.speeds[self._at]
        path = speed.path((self._written - self._t0) / speed.step - 4 * LONGEST_OFF)
        code, trust, begin, sizes = "", 0.0, None, []
        for start, end, d, down, value in path:
            if d is None and (down or end - start < 5 * STEPS):
                break                                         # en cours : rien de sûr
            t = self._t0 + start * speed.step
            if down:
                if t < self._written - 0.5 * speed.dot:       # déjà écrit, à cette vitesse ou à une autre
                    code, begin = "", None
                    continue
                if begin is None:
                    begin = t
                dash = bool(_IS_DASH[min(d, LONGEST_ON) - SHORTEST])
                code += "-" if dash else "."
                trust += value
                sizes.append(d * speed.step / (3.0 if dash else 1.0))
                continue
            kind = 2 if d is None or d > LONGEST_OFF else int(_GAP_KIND[d - SHORTEST])
            if kind == 0:
                trust -= 6.0
                continue
            stop = self._t0 + end * speed.step
            # un signe est écrit quand la suite ne peut plus le changer
            if d is not None and now - stop < 6 * speed.dot:
                break
            if code:
                self._written = self._t0 + start * speed.step
                self._sign(code, trust - 4.0, sizes)
            if kind == 2 and start * speed.step + self._t0 >= self._written - 1e-6:
                self._gap((now if d is None else stop) - (self._t0 + start * speed.step), speed.dot)
            code, trust, begin, sizes = "", 0.0, None, []

    def _sign(self, code, trust, sizes):
        if self._space and len(code) == 1 and trust < 6.0:    # un point isolé, à peine plus fort que le bruit
            return
        self._run = max(self._run + trust, 0.0)
        if self._run <= 0.0 and not self._open:               # pas mieux que du bruit : rien à garder en attente
            self._forget_pending()
            return
        self._marks += len(code)
        self._leaked = 0.0
        self._pending.append(MORSE.get(code, "?"))
        self._space = False
        if self.auto_speed:
            for size in sizes:
                self.dot = float(np.clip(self.dot + 0.12 * (size - self.dot) if self._open else size if self._marks <= 1 else self.dot + 0.3 * (size - self.dot), 20.0, 240.0))
        dot = self.speeds[self._at].dot
        self._codes.append(code)
        self._odd.append(float(np.mean(np.log(np.array(sizes) / dot) ** 2)))
        if len(self._codes) == 10 and (not self._mixed() or np.mean(self._odd) > UNEVEN):
            self._open = False                                # la suite reste en attente, et sera écrite si cela redevient du morse
        elif self._marks >= 6:                                # assez pour connaître la vitesse
            self._decide()
        if self._open:
            self._flush()
        del self._pending[:-20]

    def _mixed(self):
        """Les derniers signes sont-ils variés, comme dans un texte ?  Une voix ou une porteuse découpée ne donne que des
        E, des T, des M ou des I."""
        n = len(self._codes)
        text = "".join(self._codes)
        few = min(text.count("."), text.count("-"))           # le moins fréquent des deux, point ou trait
        both = sum("." in c and "-" in c and c in MORSE for c in self._codes)
        return few >= 1 and (both >= (1 if n < 7 else 2) or (few >= 3 and len(text) >= 1.6 * n)) and len(text) >= 1.3 * n

    def _decide(self):
        """Commence à écrire si c'est bien du morse."""
        if self._run >= OPEN and self._marks >= 3 and self._mixed() and np.mean(self._odd) < 0.8 * UNEVEN:
            self._open = True

    def _forget_pending(self):
        self._pending, self._run, self._marks = [], 0.0, 0
        self._codes.clear(); self._odd.clear()

    def _gap(self, length, dot):
        """Silence entre deux mots ; s'il dure, une autre station va peut-être répondre, à une autre vitesse : il faudra de
        nouveau être convaincu, et son premier mot attendra que sa vitesse soit connue."""
        if not self._space:
            self._pending.append(" ")
            self._space = True
            if not self._open:
                self._decide()
            if self._open:
                self._flush()
        if not self._open:                                    # la conviction s'use pendant les silences
            self._run -= LEAK * max(length - self._leaked, 0.0) / 1000.0
            self._leaked = length
        if length > max(1200.0, 14 * dot) or (self._run <= 0.0 and not self._open):
            self._open = False
            self._forget_pending()

    def _flush(self):
        for text in self._pending:
            self.emit(text)
        self._pending = []
        self._emitted = self._written
