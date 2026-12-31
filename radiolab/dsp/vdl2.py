"""VDL mode 2 : la liaison de données des avions, vers 136,975 MHz (successeur de l'ACARS).

Une salve : 5 symboles de mise en route, 16 symboles connus, la longueur, puis les données, à 10 500 symboles de 3 bits par
seconde.  La phase tourne d'un multiple de 45° à chaque symbole.  Données brouillées, entrelacées et protégées par un code de
Reed-Solomon ; dedans, des trames avec adresse de l'avion, adresse de la station au sol et contrôle sur 16 bits.

CE QUI EST MONTRÉ, ET RIEN D'AUTRE :
  - l'identité de l'avion (adresse, immatriculation, numéro de vol) et la position qu'il donne en se signalant aux stations ;
  - les stations au sol, qui annoncent leur position et leur aéroport ;
  - les METAR, SIGMET et AIRMET reçus par les avions.
Le texte des autres messages, destinés à quelqu'un d'autre, n'est ni affiché, ni gardé.

    listener = Vdl2Listener(fs, centre_hz, emit)         tous les canaux de la bande reçue (même usage que ChannelBank)
    listener.aircraft, listener.stations                 dernières nouvelles de chacun
"""
import collections
import math
import time

import numpy as np

from .acars import crc_block
from .aviation_text import MessageFinder
from .channels import ChannelBank
from .fft_channels import FFTChannels
from .metar import scan_metar
from .reed_solomon import ReedSolomon
from .sigmet import scan_sigmet

BAUD = 10500.0
CHANNELS = tuple(136.600e6 + 25e3 * k for k in range(16))         # 136,600 à 136,975 MHz : la partie de la bande avion laissée aux données
# les 16 symboles connus : rotation de chacun par rapport au précédent, en huitièmes de tour
TURNS = np.array([0, 3, 2, 4, 0, 1, 6, 4, 1, 7, 2, 5, 6, 5, 7, 3])
KNOWN = np.exp(1j * np.pi / 4 * np.cumsum(TURNS))
GRAY = np.array([0, 1, 3, 2, 6, 7, 5, 4])                         # rotation -> trois bits
CHECKS = (0b0000000011111111111110000, 0b0011111100001111111101000, 0b1100011100110000111100100, 0b1101101101010011001100010, 0b0110100111100101010100001)
CODE = ReedSolomon(0x187, 120, 6)
LONGEST = 16383                                                   # bits de données d'une salve, au plus


def _noise_bits(n):
    """Suite de brouillage : x^15 + x + 1."""
    out, r = np.zeros(n, dtype=np.uint8), 0x6959
    for i in range(n):
        bit = (r ^ r >> 14) & 1
        r = r >> 1 | bit << 14
        out[i] = bit
    return out


SCRAMBLE = _noise_bits(LONGEST + 9 * 8 * 70 + 64)


def _spare(count):
    """Octets de contrôle émis pour un bloc de `count` octets."""
    return 0 if count < 3 else 2 if count < 31 else 4 if count < 68 else 6


def header_length(bits):
    """25 bits d'en-tête -> longueur des données en bits, ou None."""
    word = int("".join("1" if b else "0" for b in bits), 2) & 0x3FFFFF
    parity = lambda w: [bin(w & row).count("1") & 1 for row in CHECKS]
    wrong = parity(word)
    if any(wrong):                                                # un bit faux : celui dont la colonne donne ce défaut
        for k in range(22):
            if parity(1 << k) == wrong:
                word ^= 1 << k
                break
        else:
            return None
    length = int(format(word >> 5, "017b")[::-1], 2)
    return length if 88 <= length <= LONGEST else None


def layout(length):
    """(octets de données, tailles des blocs, octets de contrôle de chaque bloc)."""
    octets = (length + 7) // 8
    rows = [249] * (octets // 249) + ([octets % 249] if octets % 249 else [])
    return octets, rows, [_spare(n) for n in rows]


def unpack(bits, length, doubt=None):
    """Données débrouillées -> liste de trames justes.  `doubt` : doute sur chaque bit, pour écarter les octets les moins sûrs."""
    octets, rows, spare = layout(length)
    raw = np.packbits(np.asarray(bits[: 8 * (octets + sum(spare))], dtype=np.uint8).reshape(-1, 8), axis=1, bitorder="little")[:, 0]
    unsure = None if doubt is None else doubt[: 8 * len(raw)].reshape(-1, 8).max(axis=1)
    table = np.zeros((len(rows), 255), dtype=np.int64)
    worry = np.zeros((len(rows), 255))
    # entrelacement : les octets sont émis colonne par colonne, d'abord les données, puis les contrôles
    for sizes, start, base in ((rows, 0, 0), (spare, octets, 249)):
        at = start
        for col in range(max(sizes)):
            for r, n in enumerate(sizes):
                if col < n:
                    table[r, base + col] = raw[at]
                    if unsure is not None:
                        worry[r, base + col] = unsure[at]
                    at += 1
    for give_up in (0, 2, 4) if unsure is not None else (0,):
        out, fine = [], True
        for r, n in enumerate(rows):
            word, missing = table[r], [254 - c for c in range(249 + spare[r], 255)]
            if spare[r] == 0:
                out.append(word[:n])
                continue
            if give_up:
                extra = min(give_up, spare[r])
                missing += [254 - int(c) for c in np.argsort(-worry[r])[:extra]]
            fixed, _ = CODE.correct(word[::-1], missing)
            if fixed is None:
                fine = False
                break
            out.append(fixed[::-1][:n])
        if fine:
            line = np.unpackbits(np.concatenate(out).astype(np.uint8), bitorder="little")[:length]
            frames = split(line)
            if frames:
                return frames
    return []


def check(data):
    r = 0xFFFF
    for v in data:
        r ^= v
        for _ in range(8):
            r = r >> 1 ^ 0x8408 if r & 1 else r >> 1
    return r


def split(line):
    """Bits -> trames entre deux drapeaux, zéros de bourrage retirés, contrôle juste (deux derniers octets enlevés)."""
    text = "".join("1" if b else "0" for b in line)
    out = []
    for part in text.split("01111110"):
        if len(part) < 88 or "1111111" in part:
            continue
        part = part.replace("111110", "11111")
        if len(part) % 8:
            continue
        data = np.packbits(np.frombuffer(part.encode(), np.uint8).reshape(-1, 8) - 48, axis=1, bitorder="little").tobytes()
        if len(data) >= 11 and check(data) == 0xF0B8:
            out.append(data[:-2])
    return out


# ------------------------------------------------------------------------------------------------ contenu des trames
def address(data):
    """Quatre octets -> (genre, adresse sur 24 bits, drapeau)."""
    v = data[0] >> 1 | data[1] << 6 | data[2] << 13 | (data[3] & 0xFE) << 20
    v = int(format(v & 0xFFFFFFF, "028b")[::-1], 2)
    return {1: "avion", 4: "sol", 5: "sol", 7: "tous"}.get(v >> 24 & 7, "?"), v & 0xFFFFFF, v >> 27


def place(data):
    """Latitude et longitude au dixième de degré, sur deux fois 12 bits."""
    v = int.from_bytes(data[:3], "big")
    lat, lon = v >> 12, v & 0xFFF
    lat, lon = (lat - 4096 if lat & 0x800 else lat) / 10.0, (lon - 4096 if lon & 0x800 else lon) / 10.0
    return (lat, lon) if abs(lat) <= 90 and abs(lon) <= 180 and (lat or lon) else None


def read_frame(data):
    """Trame -> dictionnaire {source, target, kind...}, ou None.  Le texte des messages reste dans « text » : à ne pas montrer."""
    if len(data) < 9:
        return None
    (to, to_id, ground), (by, by_id, _) = address(data[:4]), address(data[4:8])
    if "?" in (to, by) or by == "tous":
        return None
    out = {"source": (by, by_id), "target": (to, to_id), "kind": "liaison"}
    if by == "avion":
        out["on_ground"] = bool(ground)
    control, body = data[8], data[9:]
    if control & 3 == 3 and control >> 2 & 0x3B == 0x2B and body[:1] == b"\x82":
        out["kind"] = "signalement"
        at = 1
        while at + 3 <= len(body):
            group, size = body[at], int.from_bytes(body[at + 1:at + 3], "big")
            part, at = body[at + 3:at + 3 + size], at + 3 + size
            k = 0
            while group == 0xF0 and k + 2 <= len(part):
                tag, n = part[k], part[k + 1]
                value, k = part[k + 2:k + 2 + n], k + 2 + n
                if tag == 0x84 and by == "avion" and len(value) >= 4:
                    out["place"] = place(value)
                    out["altitude_ft"] = value[3] * 1000
                elif tag == 0xC8 and by == "sol" and len(value) >= 3:
                    out["place"] = place(value)
                elif tag in (0xC3, 0xC1) and by == "sol" and value[:4].isalpha() and len(value) >= 4:
                    out.setdefault("airport", value[:4].decode("ascii", "replace"))
    elif not control & 1 and body[:3] == b"\xff\xff\x01":
        out.update(_acars(body[3:]))
    return out


def _acars(body):
    if len(body) < 16 or body[-1] & 0x7F != 0x7F or crc_block(body[:-3]) != body[-3] | body[-2] << 8:
        return {}
    text = "".join(chr(v & 0x7F) for v in body[:-3])
    out = {"kind": "message", "registration": text[1:8].strip(". "), "block": text[11]}
    words = text[13:-1] if text[12] == "\x02" else ""
    out["text"] = "".join(c if " " <= c <= "~" else " " for c in words)
    if text[11].isdigit() and len(words) >= 10:                   # vers le sol : numéro de message, puis numéro de vol
        flight = words[4:10].strip()
        if flight[:2].isalnum() and flight[2:].isalnum() and flight[2:].strip("0"):      # « AF0000 » : pas de vol en cours
            out["flight"] = flight[:2] + flight[2:].lstrip("0")
    return out


# ------------------------------------------------------------------------------------------------ salves
class BurstReader:
    """Trouve et démodule les salves d'un canal.  `rate` : points par seconde (une vingtaine par symbole)."""

    def __init__(self, rate):
        self.rate, self.step = float(rate), rate / BAUD
        self.x = np.zeros(0, np.complex64)
        self.at = 0                                               # début de ce qui reste à examiner
        self.found = 0                                            # salves lues
        self.lag = [int(round(k * self.step)) for k in range(17)]
        self.span = int(18 * self.step) + 8
        self.floor = 0.0                                          # puissance du bruit, donnée par l'écoute
        self.shifts = np.arange(-0.6, 0.61, 0.05) * self.step     # instants essayés autour d'un début de salve

    def feed(self, z):
        """Ajoute des points ; rend [(trames, niveau, écart de fréquence en Hz)]."""
        self.x = np.concatenate([self.x, z])
        return self._work(False)

    def rest(self):
        """Le canal s'est tu : ce qui attendait encore une suite n'en aura pas.  Rend les dernières salves."""
        out = self._work(True) if len(self.x) else []
        self.x, self.at = self.x[:0], 0
        return out

    def _work(self, final):
        out = []
        while len(self.x) - self.at > self.span + 8 * self.lag[1]:
            peak = self._search()
            if peak is None:
                self.at = max(len(self.x) - self.span - 4 * self.lag[1], self.at)
                break
            got = self._burst(peak)
            if got == "attendre" and not final:
                self.at = max(peak - 3 * self.lag[1], 0)
                break
            if got is None or got == "attendre":
                self.at = peak + self.lag[1]
                continue
            frames, end, level, shift = got
            self.at = end
            out.append((frames, level, shift))
        drop = max(self.at - self.span, 0)
        self.x, self.at = self.x[drop:].copy(), self.at - drop
        return out

    def _search(self):
        """Premier endroit où les rotations ressemblent à celles des symboles connus."""
        x = self.x[self.at:]
        d = x[self.lag[1]:] * np.conj(x[: -self.lag[1]])
        n = (len(d) - self.lag[15]) // 4
        if n <= 4:
            return None
        total, power = np.zeros(n, np.complex64), np.zeros(n, np.float32)
        for k in range(1, 16):
            part = d[self.lag[k - 1]:][: 4 * n: 4]
            total += part * np.complex64(np.exp(-1j * np.pi / 4 * TURNS[k]))
            power += np.abs(part)
        like = np.abs(total) / (power + 1e-20)
        good = np.flatnonzero((like > 0.6) & (power > 15 * 4.0 * self.floor))
        if not len(good):
            return None
        near = good[good < good[0] + 2 * self.step / 4]
        return self.at + 4 * int(near[np.argmax(like[near])])

    def _sample(self, start, count):
        t = start + self.step * np.arange(count)
        i = t.astype(int)
        f = t - i
        return self.x[i] * (1 - f) + self.x[i + 1] * f

    def _burst(self, peak):
        # instant exact et écart de fréquence : là où les 16 symboles connus s'additionnent le mieux
        starts = np.maximum(peak + self.shifts, 0.0)
        t = starts[:, None] + self.step * np.arange(16)
        i = t.astype(int)
        y = (self.x[i] * (1 - (t - i)) + self.x[i + 1] * (t - i)) * np.conj(KNOWN)
        s = np.abs(np.fft.fft(y, 128, axis=1)) ** 2
        k = np.argmax(s, axis=1)
        scores = s[np.arange(len(s)), k] / (16 * np.sum(np.abs(y) ** 2, axis=1) + 1e-30)
        n = int(np.argmax(scores))
        start, turn = float(starts[n]), (int(k[n]) - 128 if k[n] > 64 else int(k[n])) / 128.0
        if scores[n] < 0.5 or abs(turn) > 0.14:
            return None
        # l'en-tête dit la longueur ; sous un signal déformé, l'instant exact reste à trouver à un ou deux dixièmes de symbole près
        tries = []
        for d in (0.0, 0.1, -0.1, 0.2, -0.2):
            at = max(start + d * self.step, 0.0)
            head = self._read(at, turn, 9)
            if head is None:
                return "attendre"
            length = header_length(head[0][:25] ^ SCRAMBLE[:25])
            if length is not None:
                tries.append((float(np.mean(head[1])), at, length))
        tries.sort()
        for k, (_, at, length) in enumerate(tries[:3]):
            octets, rows, spare = layout(length)
            bits = 25 + 8 * (octets + sum(spare))
            count = -(-bits // 3)
            if len(self.x) < at + (17 + count) * self.step + 2:
                if k == 0:
                    return "attendre"
                continue
            got, doubt, level, shift, path = self._read(at, turn, count)
            frames = unpack((got[:bits] ^ SCRAMBLE[:bits])[25:], length, doubt[25:bits])
            for _ in range(3):                                    # échec : corriger la déformation du signal, apprise sur la salve
                if frames:
                    break
                got, doubt, path = self._straighten(at, path)
                frames = unpack((got[:bits] ^ SCRAMBLE[:bits])[25:], length, doubt[25:bits])
            if frames:
                self.found += 1
                return frames, int(at + (16 + count) * self.step), level, shift * BAUD
        return None

    def _read(self, start, turn, count):
        """`count` symboles après les 16 connus : (bits, doute de chaque bit, puissance, écart affiné)."""
        if len(self.x) < start + (17 + count) * self.step + 2:
            return None
        y = self._sample(start, 16 + count)
        # référence de phase : droite ajustée sur les symboles connus, puis suivie de symbole en symbole
        first = y[:16] * np.conj(KNOWN) * np.exp(-2j * np.pi * turn * np.arange(16))
        phase = np.unwrap(np.angle(first * np.conj(first.sum())))
        weight = np.abs(first)
        k = np.arange(16) - np.sum(weight * np.arange(16)) / weight.sum()
        slope = float(np.sum(weight * k * phase) / np.sum(weight * k * k))
        middle = float(np.angle(first.sum()) + np.sum(weight * phase) / weight.sum())
        pace = 2 * math.pi * turn + slope
        now = middle + 2 * math.pi * turn * 15 + slope * k[-1]
        angles = np.angle(y[16:]).tolist()
        eighth, out, doubt, carrier = math.pi / 4, [], [], []
        for a in angles:
            now += pace
            e = (a - now) / eighth
            n = round(e)
            e = (e - n) * eighth
            now += 0.22 * e
            pace += 0.012 * e
            out.append(n % 8)
            doubt.append(abs(e))
            carrier.append(now)
        bits, doubt = self._bits(np.array(out), np.array(doubt))
        path = (np.array(out), np.concatenate([middle + slope * k + 2 * math.pi * turn * np.arange(16), carrier]))
        return bits, doubt, float(np.mean(np.abs(y) ** 2)), pace / (2 * math.pi), path

    @staticmethod
    def _bits(eighths, doubt):
        """Phases absolues en huitièmes de tour -> bits, et doute de chacun."""
        last = int(np.sum(TURNS)) % 8
        codes = GRAY[np.diff(np.concatenate([[last], eighths])) % 8]
        doubt = np.maximum(doubt, np.concatenate([[0.0], doubt[:-1]]))        # une rotation dépend de deux symboles
        return np.stack([codes >> 2 & 1, codes >> 1 & 1, codes & 1], axis=1).reshape(-1).astype(np.uint8), np.repeat(doubt, 3)

    def _straighten(self, start, path):
        """Filtre de sept points, un demi-symbole d'écart, calculé pour que la salve ressemble au mieux à ce qu'on en a lu."""
        eighths, carrier = path
        count = len(carrier)
        t = np.clip(start + self.step * (np.arange(count)[:, None] + np.arange(-3, 4) / 2.0), 0, len(self.x) - 2)
        i = t.astype(int)
        seen = (self.x[i] * (1 - (t - i)) + self.x[i + 1] * (t - i)) * np.exp(-1j * carrier)[:, None]
        ideal = np.concatenate([KNOWN, np.exp(1j * np.pi / 4 * eighths)])
        weight = np.concatenate([np.full(16, 3.0), np.ones(count - 16)])[:, None]
        taps = np.linalg.lstsq(seen * weight, ideal * weight[:, 0], rcond=1e-3)[0]
        angle = np.angle(seen @ taps)[16:] / (np.pi / 4)
        new = np.round(angle)
        bits, doubt = self._bits(new.astype(int) % 8, np.abs(angle - new) * np.pi / 4)
        return bits, doubt, (new.astype(int) % 8, carrier)


# ------------------------------------------------------------------------------------------------ écoute
class Vdl2Listener(ChannelBank):
    KEEP_S = 1800.0

    def __init__(self, fs, center_hz, emit=None):
        self.kind, self.fs, self.center_hz, self.emit = "VDL2", float(fs), float(center_hz), emit
        self.outside, self.skipped, self.dropped = [], 0, 0
        self.here = None
        self.aircraft, self.stations = {}, {}
        self.count = self.bursts = 0                              # trames justes, salves lues
        self.heard = collections.Counter()                        # canal -> trames
        self.messages = collections.deque(maxlen=300)             # ce qui a été montré
        self.history = collections.deque(maxlen=400)
        self.thr_db = None
        self._queue = self._thread = None
        self.now = 0.0
        self.weather = [MessageFinder(scan_metar), MessageFinder(scan_sigmet)]
        self._recent = collections.deque(maxlen=60)
        self.channels = [f for f in CHANNELS if abs(f - self.center_hz) <= 0.46 * self.fs - 9e3] if self.fs > 20e3 else []
        if not self.channels:
            return
        self.fft = FFTChannels(self.fs, 52.5e3)
        # l'émetteur met déjà l'impulsion en forme : ici, un filtre plat, juste assez large
        edge = np.clip((8000.0 - np.abs(self.fft.offsets)) / 3000.0, 0.0, 1.0)
        self.mask = (0.5 - 0.5 * np.cos(np.pi * edge)).astype(np.float32)
        self.readers = {f: BurstReader(self.fft.rate * 4) for f in self.channels}
        half = self.fft.POINTS // 2
        self.lines = np.array([(self.fft.nearest(f - self.center_hz) + np.arange(-half, half)) % self.fft.size for f in self.channels])
        self.quiet = collections.deque(maxlen=120)                # puissance de chaque canal, bloc par bloc : le plus calme donne le bruit
        self.floor = np.zeros(len(self.channels))
        self.past = None                                          # spectre précédent, et canaux qui parlaient
        self.awake = np.zeros(len(self.channels), dtype=bool)

    def process_iq(self, iq):
        if not self.channels or iq is None or len(iq) == 0:
            return
        for spec in self.fft.feed(iq):
            self.now += self.fft.hop / self.fs
            part = spec[self.lines] * self.mask
            power = np.sum(part.real ** 2 + part.imag ** 2, axis=1) / self.fft.POINTS ** 2
            self.quiet.append(power)
            if self.fft.block % 4 == 0 or len(self.quiet) < 8:
                self.floor = np.percentile(np.array(self.quiet), 8, axis=0)
            self.history.append(10 * math.log10(float(power.max()) + 1e-20))
            # presque toujours, les canaux sont muets : on ne calcule que ceux où il se passe quelque chose
            awake = power > 1.35 * self.floor
            for i in np.flatnonzero(awake | self.awake):
                f = self.channels[i]
                reader, k0 = self.readers[f], self.fft.nearest(f - self.center_hz)
                reader.floor = float(self.floor[i])
                z = self.fft.extract(spec, k0, self.mask, 4)
                if not self.awake[i] and self.past is not None:   # la salve a pu commencer à la fin du bloc précédent
                    z = np.concatenate([self.fft.extract(self.past, k0, self.mask, 4, self.fft.block - 1), z])
                for frames, level, shift in reader.feed(z) + ([] if awake[i] else reader.rest()):
                    self.bursts += 1
                    for data in frames:
                        self._frame(f, data)
            self.past, self.awake = spec, awake
        self._poll()

    # ------------------------------------------------------------------ contenu
    def _say(self, text, **more):
        self.messages.append(dict(more, line=text, time=self.now))
        if self.emit is not None:
            self.emit("%s  %s\n" % (time.strftime("%H:%M:%S"), text))

    def _frame(self, freq, data):
        m = read_frame(data)
        if m is None:
            return
        self.count += 1
        self.heard[freq] += 1
        if (freq, data) in self._recent:                          # répétition
            return
        self._recent.append((freq, data))
        if m["source"][0] == "sol":
            if m.get("place"):
                self._station(m)
            craft = m["target"] if m["target"][0] == "avion" else None
        else:
            craft = m["source"]
        if craft is not None and craft[1] != 0xFFFFFF:            # FFFFFF : « à tous les avions »
            self._craft(craft[1], m, freq, m["source"][0] == "avion")
        if m.get("text"):                                         # cherche la météo, puis oublie le texte
            name = m["registration"] or "%06X" % (craft[1] if craft else 0)
            line = "ACARS  %s  étiquette --  bloc %s  %s" % (name.replace(" ", ""), m["block"].replace(" ", "-"), m["text"].strip())
            for finder in self.weather:
                self._weather(finder.feed(line, self.now))

    def _craft(self, ident, m, freq, spoke):
        old = self.aircraft.get(ident, {})
        new = dict(old, id=ident, freq=freq, time=self.now, frames=old.get("frames", 0) + 1)
        for key in ("registration", "flight"):
            if m.get(key):
                new[key] = m[key]
        if spoke:
            new["on_ground"] = m["on_ground"]
            if m.get("place"):
                new["lat"], new["lon"] = m["place"]
                new["altitude_ft"] = m["altitude_ft"]
        self.aircraft[ident] = new
        if any(new.get(k) != old.get(k) for k in ("registration", "flight", "lat", "lon", "altitude_ft")) or not old:
            self._say(format_aircraft(new), aircraft=ident)
        for k in [k for k, a in self.aircraft.items() if self.now - a["time"] > self.KEEP_S]:
            del self.aircraft[k]

    def _station(self, m):
        ident = m["source"][1]
        new = {"id": ident, "lat": m["place"][0], "lon": m["place"][1], "airport": m.get("airport")}
        if self.stations.get(ident) != new:
            self.stations[ident] = new
            self._say("Station au sol %06X%s : %s" % (ident, " (%s)" % new["airport"] if new["airport"] else "", _place_text(new)), station=ident)

    def _weather(self, hits):
        for source, m in hits:
            if "icao" in m:
                text = " ".join(v for v in (m["kind"], "COR" if m["cor"] else "", m["icao"], m["time"], m["main"], m["trend"], m["remarks"]) if v)
            else:
                area, kind, number, start, stop, office = m["head"]
                text = " ".join(str(v) for v in (area, kind, number, "VALID", "%s/%s" % (start, stop), office) if v) + " " + m["body"]
            self._say("VDL2 météo  %s  %s=" % (source, text), weather=text)

    def _poll(self):
        for finder in self.weather:
            self._weather(finder.poll(self.now))

    # -------------------------------------------------------------------- état
    def describe(self):
        low, high = min(self.channels) / 1e6, max(self.channels) / 1e6
        return ("VDL2 sur %d canaux, de %.3f à %.3f MHz" % (len(self.channels), low, high)).replace(".", ",")

    def status(self):
        if not self.channels:
            return "VDL2 : la bande 136,600 - 136,975 MHz n'est pas reçue (accorder vers 136,690 MHz)"
        text = "%s. %d trame(s), %d avion(s), %d station(s) au sol" % (self.describe(), self.count, len(self.aircraft), len(self.stations))
        if self.heard:
            text += " ; actifs : " + ", ".join(("%.3f (%d)" % (f / 1e6, n)).replace(".", ",") for f, n in self.heard.most_common(4))
        if self.dropped:
            text += " ; %d bloc(s) perdu(s) (ordinateur trop lent)" % self.dropped
        return text


def _place_text(m):
    return ("%.1f° %.1f°" % (m["lat"], m["lon"])).replace(".", ",")


def format_aircraft(a):
    text = "Avion %s" % (a.get("registration") or "%06X" % a["id"])
    if a.get("registration"):
        text += " (%06X)" % a["id"]
    if a.get("flight"):
        text += ", vol %s" % a["flight"]
    if "lat" in a:
        text += " : %s à %s pieds" % (_place_text(a), "{:,d}".format(a["altitude_ft"]).replace(",", " "))
    elif a.get("on_ground"):
        text += " : au sol"
    return text + ("  [%.3f MHz]" % (a["freq"] / 1e6)).replace(".", ",")
