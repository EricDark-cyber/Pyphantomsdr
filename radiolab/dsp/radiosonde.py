"""Radiosondes : recherche automatique dans la bande reçue (400 à 406 MHz), démodulation, lecture.

    signal I/Q --> spectre de toute la bande --> émissions trouvées --> un canal étroit chacune --> fréquence instantanée
               --> recherche de la tête de trame (RS41, M10, M20, DFM à la fois) --> bits --> sonde_frames.py

Le spectre sert deux fois : à trouver les sondes, et à en extraire les canaux (il suffit de garder les raies voulues et de
revenir au temps).  Écouter quatre sondes ne coûte donc guère plus qu'une.

    listener = RadiosondeListener(fs, centre_hz, emit)       même usage que ChannelBank (channels.py)
    listener.sondes                                          numéro de série -> dernière mesure
"""
import collections
import math
import time

import numpy as np

from .channels import ChannelBank
from .sonde_frames import DFM, RS41, RS41_HEAD, RS41_LONG, RS41_SHORT, read_modem

BAND = (400.0e6, 406.1e6)
CHANNEL_RATE = 50e3


def _signs(text):
    return np.array([1.0 if c == "1" else -1.0 for c in text])


# genre -> (débit en symboles/s, tête, symboles de la trame après la tête, demi-largeur du filtre en Hz)
FORMATS = {
    "RS41": (4800.0, _signs("".join(format(v, "08b")[::-1] for v in RS41_HEAD)), 8 * RS41_LONG - 64, 5200.0),
    "MODEM": (9608.0, _signs("1100110011001100" "1010011001001100"), 16 * 119, 14000.0),
    "DFM": (2500.0, _signs("10011010100110010101101001010101"), 528, 4200.0),
}
SHORTEST = {"RS41": 8 * RS41_SHORT - 64, "MODEM": 16 * 70, "DFM": 528}
LIKENESS = {"RS41": 0.5, "MODEM": 0.58, "DFM": 0.68}             # ressemblance demandée à la tête (1 = parfaite)


class _Reader:
    """Cherche les trames d'un genre dans la fréquence instantanée d'un canal."""

    def __init__(self, kind, fs):
        self.kind, self.fs = kind, float(fs)
        self.baud, self.head, self.length, _ = FORMATS[kind]
        self.step = self.fs / self.baud
        n = int(round(len(self.head) * self.step))
        self.template = self.head[np.minimum((np.arange(n) / self.step).astype(int), len(self.head) - 1)]
        self.template = self.template - self.template.mean()
        self.need = int((len(self.head) + self.length + 4) * self.step)
        self.short = int((len(self.head) + SHORTEST[kind] + 4) * self.step)
        self.x = np.zeros(0, dtype=np.float32)                    # fréquence instantanée (radians par point)
        self.z = np.zeros(0, dtype=np.complex64)                  # et le signal lui-même
        self.last = np.zeros(1, dtype=np.complex64)
        self.skip = 0                                             # points déjà lus dans une trame juste
        self.rs41, self.dfm = RS41(), DFM()

    def feed(self, z):
        """Ajoute des points du signal ; rend [(message, écart de fréquence en Hz)]."""
        joined = np.concatenate([self.last, z])
        self.last = joined[-1:]
        self.x = np.concatenate([self.x, np.angle(joined[1:] * np.conj(joined[:-1])).astype(np.float32)])
        self.z = np.concatenate([self.z, z])
        out = []
        if len(self.x) < self.need + int(0.25 * self.fs):
            return out
        usable = len(self.x) - self.need                          # têtes dont la trame entière est arrivée
        for at in self._heads(self.x[: usable + len(self.template)]):
            if at < self.skip:
                continue
            m, end, shift = self._frame(at)
            if m is not None:
                out.append((m, shift))
            if end:
                self.skip = end
        self.x, self.z = self.x[usable:].copy(), self.z[usable:].copy()
        self.skip = max(self.skip - usable, 0)
        return out

    def _heads(self, x):
        n = len(self.template)
        if len(x) <= n:
            return []
        size = 1 << int(math.ceil(math.log2(len(x) + n)))
        c = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(self.template, size)), size)[: len(x) - n]
        s = np.cumsum(np.concatenate([[0.0], x.astype(np.float64)]))
        q = np.cumsum(np.concatenate([[0.0], x.astype(np.float64) ** 2]))
        power = (q[n:] - q[:-n])[: len(c)] - (s[n:] - s[:-n])[: len(c)] ** 2 / n
        like = np.abs(c) / np.sqrt(np.maximum(power, 1e-9) * float(self.template @ self.template))
        good = np.flatnonzero(like > LIKENESS[self.kind])
        if not len(good):
            return []
        groups = np.split(good, np.flatnonzero(np.diff(good) > 2 * self.step) + 1)
        best = [g[np.argmax(like[g])] for g in groups]
        return sorted(best, key=int)

    def _symbols(self, at, step, count):
        """Moyenne de la fréquence pendant chaque symbole, bords fractionnaires compris."""
        edges = at + step * np.arange(count + 1)
        return np.diff(np.interp(edges, np.arange(len(self.total)), self.total)) / step

    def _frame(self, at):
        lo = max(at - 4, 0)
        count = len(self.head) + min(self.length, int((len(self.x) - at - 4) / self.step) - len(self.head))
        self.total = np.concatenate([[0.0], np.cumsum(self.x[lo:at + int((count + 8) * self.step)], dtype=np.float64)])
        at0 = at - lo
        # horloge : instant de départ au quart de symbole, puis cadence, là où les symboles sont les plus nets
        first = min(count, len(self.head) + SHORTEST[self.kind])
        sharp = lambda start, step, n: (lambda v: np.mean(np.abs(v - np.median(v))))(self._symbols(start, step, n))
        starts = [at0 + d * self.step for d in np.arange(-0.4, 0.41, 0.1)]
        begin = max(starts, key=lambda s: abs(float(self._symbols(s, self.step, len(self.head)) @ (self.head - self.head.mean()))))
        steps = [self.step * (1 + e) for e in ((-1e-3, -5e-4, 0, 5e-4, 1e-3) if self.kind == "MODEM" else (-1e-4, 0, 1e-4))]
        step = max(steps, key=lambda s: sharp(begin, s, first))
        y = self._symbols(begin, step, count)
        n = len(self.head)
        high, low = y[:n][self.head > 0].mean(), y[:n][self.head < 0].mean()
        middle, swing = 0.5 * (high + low), 0.5 * (high - low)
        if not swing:
            return None, 0, 0.0
        read = getattr(self, "_" + self.kind.lower())
        m, used = read(self._tones(lo, begin, step, count, middle, abs(swing))[n:] * np.sign(swing))
        if m is None and self.kind != "DFM":                      # deuxième chance : la fréquence instantanée elle-même
            m, used = read(((y - middle) / swing)[n:])
        return m, (at + int((n + used) * step) if used else 0), middle * self.fs / (2 * math.pi)

    def _tones(self, lo, begin, step, count, middle, swing):
        """Quelle fréquence, la haute ou la basse, contient le plus d'énergie pendant chaque symbole ?  Bien plus sûr que la
        fréquence instantanée quand le signal est faible."""
        z = self.z[lo:lo + int(begin + (count + 1) * step * 1.002) + 2]
        t = np.arange(len(z))
        places = np.arange(len(z) + 1)
        totals = [np.concatenate([[0.0], np.cumsum(z * np.exp(-1j * w * t))]) for w in (middle + swing, middle - swing)]

        def measure(start, pace, n):
            edges = start + pace * np.arange(n + 1)
            high, low = (np.abs(np.diff(np.interp(edges, places, total))) for total in totals)
            return high - low

        # horloge affinée sur la trame entière : là où les deux énergies se distinguent le mieux
        sure = min(count, len(self.head) + SHORTEST[self.kind])
        spread = 6e-4 if self.kind == "MODEM" else 1e-4
        tries = [(begin + d * step, step * (1 + e)) for d in np.arange(-0.35, 0.36, 0.1) for e in (-spread, 0.0, spread)]
        start, pace = max(tries, key=lambda t: np.mean(np.abs(measure(t[0], t[1], sure))))
        start = max((start + d * step for d in (-0.05, 0.0, 0.05)), key=lambda s: np.mean(np.abs(measure(s, pace, sure))))
        y = measure(start, pace, count)
        return y / (np.mean(np.abs(y)) + 1e-30)

    # ------------------------------------------------------------------ genres
    def _rs41(self, y):
        bits = np.packbits((y > 0)[: len(y) // 8 * 8].reshape(-1, 8), axis=1, bitorder="little")[:, 0]
        m = self.rs41.read(RS41_HEAD + bits.tobytes())
        return m, (8 * RS41_SHORT - 64 if m else 0)

    def _modem(self, y):
        """Un bit dure deux symboles : la fréquence change toujours au début d'un bit, et aussi au milieu pour un « 1 »."""
        y = np.clip(y[: len(y) // 2 * 2], -1.6, 1.6).reshape(-1, 2)
        # meilleur chemin entre deux états (le dernier symbole reçu) : une erreur isolée est rattrapée par ses voisins
        score, back = [0.0, 0.0], []
        for a, b in y.tolist():
            # état 0 : dernier symbole -1 ; état 1 : +1.  Le bit commence donc par le symbole opposé.
            zero = (score[1] - a - b, score[0] + a + b)           # bit 0 : deux symboles égaux
            one = (score[0] + a - b, score[1] - a + b)            # bit 1 : deux symboles opposés
            pick = (one[0] > zero[0], one[1] > zero[1])
            back.append(pick)
            score = [max(zero[0], one[0]), max(zero[1], one[1])]
        state, bits = int(score[1] > score[0]), []
        for pick in reversed(back):
            bit = pick[state]
            bits.append(int(bit))
            state = state if bit else 1 - state
        frame = np.packbits(np.array(bits[::-1][: len(bits) // 8 * 8], dtype=np.uint8)).tobytes()
        m = read_modem(frame)
        return m, (16 * (frame[0] + 1) if m else 0)

    def _dfm(self, y):
        y = y[:528].reshape(-1, 2)
        m = self.dfm.read((y[:, 1] > y[:, 0]).astype(int))
        return m, 0


class _Channel:
    def __init__(self, freq, rate):
        self.freq = float(freq)
        self.readers = {kind: _Reader(kind, rate) for kind in FORMATS}
        self.seen = 0.0                                           # dernière fois que le spectre l'a montrée
        self.read = None                                          # dernière trame juste
        self.kind = self.serial = None
        self.level = 0.0


class RadiosondeListener(ChannelBank):
    """Toutes les sondes de la bande reçue, sans avoir à s'accorder sur l'une d'elles."""
    POINTS = 1024                                                 # points d'un canal par bloc, dont un quart recouvert
    GROUP_HZ = 1500.0
    LOOK_S = 2.2                                                  # une sonde parle au moins une fois par seconde
    MOST = 5
    KEEP_S = 25.0
    EVERY_S = 10.0                                                # une ligne par sonde toutes les dix secondes

    def __init__(self, fs, center_hz, emit=None):
        self.kind, self.fs, self.center_hz, self.emit = "SONDE", float(fs), float(center_hz), emit
        self.outside, self.skipped, self.dropped, self.count = [], 0, 0, 0
        self.sondes = {}
        self.here = None                                          # « Ma position », donnée par l'interface
        self.messages = collections.deque(maxlen=400)
        self.history = collections.deque(maxlen=400)
        self.thr_db = None
        self._queue = self._thread = None
        self.now = 0.0
        self.active = []
        low, high = max(BAND[0], self.center_hz - 0.46 * self.fs), min(BAND[1], self.center_hz + 0.46 * self.fs)
        self.channels = [(low, high)] if high - low > 10e3 else []
        if not self.channels:
            return
        self.decim = max(int(round(self.fs / CHANNEL_RATE)), 1)
        self.rate = self.fs / self.decim
        self.size = self.POINTS * self.decim
        self.hop = self.size * 3 // 4
        self.bin = self.fs / self.size
        self.masks = {}
        offsets = (np.arange(self.POINTS) - self.POINTS // 2) * self.bin
        for kind, (_, _, _, half) in FORMATS.items():
            edge = 1500.0
            self.masks[kind] = np.clip((half + edge - np.abs(offsets)) / edge, 0.0, 1.0).astype(np.float32)
            self.masks[kind] = (0.5 - 0.5 * np.cos(np.pi * self.masks[kind])).astype(np.float32)
        first = int(math.ceil((low - self.center_hz) / self.bin))
        self.group = max(int(round(self.GROUP_HZ / self.bin)), 1)
        self.groups = int((high - low) / self.bin) // self.group
        self.first = first
        self.places = self.center_hz + (first + (np.arange(self.groups) + 0.5) * self.group) * self.bin
        self.levels = collections.deque(maxlen=max(int(self.LOOK_S * self.fs / self.hop), 8))
        self.left = np.zeros(0, np.complex64)
        self.block = 0

    # ---------------------------------------------------------------- traitement
    def process_iq(self, iq):
        if not self.channels or iq is None or len(iq) == 0:
            return
        z = np.concatenate([self.left, np.asarray(iq).astype(np.complex64, copy=False)])
        at = 0
        while len(z) - at >= self.size:
            self._block(z[at:at + self.size])
            at += self.hop
        self.left = z[at:].copy()

    def _block(self, z):
        spec = np.fft.fft(z)
        self.now += self.hop / self.fs
        k = np.arange(self.first, self.first + self.groups * self.group)
        band = spec[k]                                            # indices négatifs : fin du tableau, c'est voulu
        self.levels.append((band.real ** 2 + band.imag ** 2).reshape(self.groups, self.group).sum(axis=1).astype(np.float32))
        if len(self.levels) == self.levels.maxlen and self.block % 32 == 0:
            self._look()
        for ch in list(self.active):
            self._listen(ch, spec)
        self.block += 1

    def _look(self):
        """Émissions qui dépassent du bruit, mesurées sur deux secondes."""
        loud = np.percentile(np.array(self.levels), 94, axis=0)   # une M20 ne parle que 12 % du temps
        near = max(int(100e3 / (self.group * self.bin)), 8)
        pad = np.pad(loud, near, mode="reflect") if len(loud) > near else np.pad(loud, near, mode="edge")
        view = np.lib.stride_tricks.sliding_window_view(pad, 2 * near + 1)[:: max(near // 4, 1)]
        floor = np.interp(np.arange(len(loud)), np.arange(len(view)) * max(near // 4, 1), np.percentile(view, 30, axis=1))
        ratio = loud / (floor + 1e-30)
        self.history.append(10 * np.log10(float(ratio.max()) + 1e-20))
        found, rest = [], ratio.copy()
        guard = max(int(18e3 / (self.group * self.bin)), 1)       # les flancs d'une émission forte ne sont pas d'autres émissions
        for _ in range(3 * self.MOST):
            top = int(np.argmax(rest))
            peak = float(rest[top])
            if peak < 1.8:
                break
            a = b = top
            while a > 0 and rest[a - 1] > max(1.4, 0.03 * peak):
                a -= 1
            while b < len(rest) - 1 and rest[b + 1] > max(1.4, 0.03 * peak):
                b += 1
            weight = rest[a:b + 1] - 1.0
            if (b - a) * self.group * self.bin < 40e3:
                found.append((float(weight.sum()), float(np.sum(self.places[a:b + 1] * weight) / weight.sum()), peak))
            rest[max(a - guard, 0):b + guard + 1] = 0.0
            around = slice(max(a - 4 * guard, 0), b + 4 * guard + 1)
            rest[around] = np.where(rest[around] < 0.003 * peak, 0.0, rest[around])
        for strength, freq, top in sorted(found, reverse=True)[: 3 * self.MOST]:
            old = [ch for ch in self.active if abs(ch.freq - freq) < (16e3 if ch.kind == "MODEM" else 9e3)]
            if old:
                old[0].seen, old[0].level = self.now, 10 * math.log10(top)
            elif len(self.active) < self.MOST or self._drop_silent():
                ch = _Channel(round((freq - self.center_hz) / self.bin) * self.bin + self.center_hz, self.rate)
                ch.seen, ch.born, ch.level = self.now, self.now, 10 * math.log10(top)
                self.active.append(ch)
        self.active = [ch for ch in self.active if self.now - max(ch.seen, ch.read or 0.0) < self.KEEP_S]

    def _drop_silent(self):
        """Tous les canaux sont pris : libère celui qui n'a rien donné depuis longtemps."""
        idle = [ch for ch in self.active if self.now - max(ch.born, ch.read or 0.0) > self.KEEP_S]
        if not idle:
            return False
        self.active.remove(min(idle, key=lambda ch: ch.level))
        return True

    def _listen(self, ch, spec):
        k0 = int(round((ch.freq - self.center_hz) / self.bin))
        k = (k0 + np.arange(self.POINTS) - self.POINTS // 2) % self.size
        part = spec[k]
        turn = np.exp(-2j * np.pi * ((k0 * (self.block * self.hop % self.size)) % self.size) / self.size)
        for kind, reader in ch.readers.items():
            if ch.kind is not None and kind != ch.kind:           # genre connu : inutile de chercher les autres
                continue
            z = np.fft.ifft(np.fft.ifftshift(part * self.masks[kind]))[self.POINTS // 4:] * turn
            for m, shift in reader.feed(z.astype(np.complex64)):
                self._found(ch, kind, m, shift)

    def _found(self, ch, kind, m, shift):
        key = "%s %s" % (m["type"], m["serial"])
        other = [c for c in self.active if c is not ch and c.serial == key]
        if other:                                                 # même sonde entendue sur deux canaux voisins : le plus fort reste
            if other[0].level >= ch.level:
                ch.level, ch.seen, ch.read = -99.0, -1e9, None
                self.active = [c for c in self.active if c is not ch]
                return
            self.active = [c for c in self.active if c is not other[0]]
        ch.kind, ch.read, ch.serial = kind, self.now, key
        freq = float(ch.freq + shift)
        if abs(shift) > 1200.0:                                   # dérive : le canal suit
            ch.freq = round((freq - self.center_hz) / self.bin) * self.bin + self.center_hz
        old = self.sondes.get(key)
        m = dict(m, freq=freq, level_db=ch.level, time=self.now, received=(old["received"] if old else 0) + 1)
        if old and "lat" not in m and "lat" in old:
            m["lost"] = True                                      # trame sans position : garder la dernière connue
            m.update({k: old[k] for k in ("lat", "lon", "alt") if k in old})
        m["highest"] = max((old or {}).get("highest", -1e9), m.get("alt", -1e9))
        m["written"] = old["written"] if old else -1e9
        self.sondes[key] = m
        self.count += 1
        self.messages.append(m)
        if self.now - m["written"] >= self.EVERY_S:
            m["written"] = self.now
            if self.emit is not None:
                self.emit("%s  %s\n" % (time.strftime("%H:%M:%S"), format_sonde(m, self.here)))

    # -------------------------------------------------------------------- état
    def describe(self):
        low, high = self.channels[0]
        return "Radiosondes, de %.1f à %.1f MHz" % (low / 1e6, high / 1e6)

    def status(self):
        if not self.channels:
            return "Radiosondes : la bande 400 - 406 MHz n'est pas reçue (accorder vers 403 MHz)"
        text = self.describe().replace(".", ",") + ". %d sonde(s), %d trame(s)" % (len(self.sondes), self.count)
        waiting = [ch for ch in self.active if ch.kind is None]
        if waiting:
            text += " ; %d émission(s) à l'étude : %s MHz" % (len(waiting), ", ".join(("%.3f" % (ch.freq / 1e6)).replace(".", ",") for ch in waiting))
        if self.dropped:
            text += " ; %d bloc(s) perdu(s) (ordinateur trop lent)" % self.dropped
        return text


def sight(m, here):
    """Distance au sol (km), azimut et hauteur (degrés) d'une sonde vue de `here`."""
    r = 6371.0
    a, b, d = math.radians(here["lat"]), math.radians(m["lat"]), math.radians(m["lon"] - here["lon"])
    angle = 2 * math.asin(math.sqrt(math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(d / 2) ** 2))
    azimuth = math.degrees(math.atan2(math.sin(d) * math.cos(b), math.cos(a) * math.sin(b) - math.sin(a) * math.cos(b) * math.cos(d))) % 360
    height = math.degrees(math.atan2(math.cos(angle) - r / (r + m["alt"] / 1000.0), math.sin(angle))) if angle > 1e-9 else 90.0
    return angle * r, azimuth, height


def format_sonde(m, here=None):
    """Mesure -> une ligne de texte."""
    number = lambda form, v: (form % v).replace(".", ",")
    text = "%s n° %s : " % (m["type"], m["serial"])
    if m.get("encrypted"):
        return text + "mesures chiffrées (sonde militaire), non lues  [%s MHz]" % number("%.3f", m["freq"] / 1e6)
    if "lat" not in m:
        text += "position GPS pas encore connue"
    else:
        text += "%s° %s° ; altitude %s m" % (number("%.4f", m["lat"]), number("%.4f", m["lon"]), "{:,.0f}".format(m["alt"]).replace(",", " "))
        if m.get("lost"):
            text += " (dernière position connue)"
        elif "climb" in m:
            v = m["climb"]
            text += ", %s" % ("monte à %s m/s" % number("%.1f", v) if v > 0.5 else "DESCEND à %s m/s" % number("%.1f", -v) if v < -0.5 else "stable")
            text += ", dérive de %.0f km/h vers %.0f°" % (m["speed"] * 3.6, m["heading"])
    for key, form in (("temperature", "%.1f °C"), ("humidity", "%d %% d'humidité"), ("pressure", "%.1f hPa")):
        if m.get(key) is not None:
            text += ", " + number(form, m[key])
    if here is not None and "lat" in m:
        text += " ; à %.0f km, azimut %.0f°, hauteur %.0f°" % sight(m, here)
    return text + "  [%s MHz]" % number("%.3f", m["freq"] / 1e6)
