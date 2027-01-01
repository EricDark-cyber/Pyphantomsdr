"""PSK31, PSK63 et PSK125 : texte tapé au clavier, dans un signal à peine plus large que sa vitesse (31, 63 ou 125 Hz).

Un signal aussi étroit demande un calage à quelques hertz près.  Le décodeur le fait seul :

1. le signal élevé au carré perd sa modulation (+1 et -1 donnent tous deux 1) : il reste une raie au double de la
   fréquence, et deux autres à une vitesse de part et d'autre.  Une porteuse n'a que la première, le bruit n'en a aucune ;
2. chaque fréquence trouvée est essayée sur les dernières secondes reçues : le début du texte n'est donc pas perdu ;
3. le signal qu'auraient donné les lettres lues est comparé au signal reçu, et ces lettres à un vrai texte : sans cette double
   ressemblance, rien n'est écrit (un morse ou deux porteuses voisines donnent aussi des bits) ;
4. une fois un signal lu, le décodeur reste sur sa fréquence un moment après la fin de l'émission : la réponse vient
   d'habitude au même endroit, et il ne faut pas sauter sur le signal d'à côté entre deux passages.
"""
import collections

import numpy as np

from .baseband import Baseband
from .filters import StreamFIR

# Varicode du PSK31 (spécification de G3PLX), caractères ASCII 0 à 127
VARICODE = """1010101011 1011011011 1011101101 1101110111 1011101011 1101011111 1011101111 1011111101
1011111111 11101111 11101 1101101111 1011011101 11111 1101110101 1110101011 1011110111 1011110101 1110101101
1110101111 1101011011 1101101011 1101101101 1101010111 1101111011 1101111101 1110110111 1101010101 1101011101
1110111011 1011111011 1101111111 1 111111111 101011111 111110101 111011011 1011010101 1010111011 101111111
11111011 11110111 101101111 111011111 1110101 110101 1010111 110101111 10110111 10111101 11101101 11111111
101110111 101011011 101101011 110101101 110101011 110110111 11110101 110111101 111101101 1010101 111010111
1010101111 1010111101 1111101 11101011 10101101 10110101 1110111 11011011 11111101 101010101 1111111
111111101 101111101 11010111 10111011 11011101 10101011 11010101 111011101 10101111 1101111 1101101
101010111 110110101 101011101 101110101 101111011 1010101101 111110111 111101111 111111011 1010111111
101101101 1011011111 1011 1011111 101111 101101 11 111101 1011011 101011 1101 111101011 10111111 11011
111011 1111 111 111111 110111111 10101 10111 101 110111 1111011 1101011 11011111 1011101 111010101
1010110111 110111011 1010110101 1011010111 1110110101""".split()
_VARICODE = {code: chr(i) for i, code in enumerate(VARICODE)}


class PSKReader:
    """Lecture à une fréquence et une vitesse données : la porteuse garde sa phase pour un 1 et l'inverse pour un 0."""
    MEMORY = 32                                                   # symboles pris en compte pour juger la qualité (1 s en PSK31)
    DECAY = float(np.exp(-1.0 / MEMORY))
    OPEN, CLOSE = 0.5, 0.3                                        # squelch (bruit pur : qualité 0,11 en moyenne, 0,4 au plus)
    LOOKBACK = 24                                                 # à l'ouverture, on relit les 24 symboles précédents : le squelch met
                                                                  # une trentaine de symboles à s'ouvrir, le début du texte serait perdu
    HOLD = 16                                                     # un caractère n'est écrit que 16 symboles plus tard, si le signal est
                                                                  # toujours là : la fin d'une émission ne laisse presque pas de déchets

    def __init__(self, fs, center, baud, emit):
        self.emit, self.baud, self.user_center = emit, baud, float(center)
        self.bb = Baseband(fs, center, 1.3 * baud, 2.5 * baud)
        self.sps = self.bb.fs_out / baud                          # 16 échantillons par symbole en PSK31
        k = int(round(self.sps))
        self.mf = StreamFIR(np.ones(k) / k)                       # moyenne sur un symbole
        self.n = 0
        self.E = 0j
        self.t_last = None
        self.tail = np.zeros(1, dtype=np.complex128)
        self.prev = 0j
        self.R, self.P = 0j, 8.0                                  # 8 symboles « désordonnés » d'avance : pas d'ouverture à froid
        self.quality = 0.0
        self.open = False                                         # squelch : un signal PSK est-il reconnu ?
        self.code = ""
        self.zeros = 0
        self.symbols = 0                                          # symboles lus depuis l'ouverture du squelch
        self.pending = collections.deque()                        # caractères en attente : (numéro du symbole, caractère)
        self.recent = np.zeros(0, dtype=np.complex128)            # derniers symboles reçus (pour la relecture à l'ouverture)
        self.trace = collections.deque(maxlen=160)                # (milieu de l'intervalle précédent, symbole), pour juger la forme
        self.points = collections.deque(maxlen=300)               # constellation : un point par symbole reçu
        self.history = collections.deque(maxlen=1500)             # niveau du signal en dB, pour l'affichage
        self.thr_db = None

    def process(self, audio):
        y = self.mf.process(self.bb.process(audio)).astype(np.complex128)
        if len(y) == 0:
            return
        self.history.extend(20 * np.log10(np.abs(y[::5]) + 1e-12))
        idx = self.n + np.arange(len(y))
        # rythme : l'amplitude est maximale au milieu de chaque symbole
        self.E = 0.95 * self.E + complex(np.sum(np.abs(y) ** 2 * np.exp(-2j * np.pi * idx / self.sps)))
        n_peak = -np.angle(self.E) * self.sps / (2 * np.pi)
        buf = np.concatenate([self.tail, y])
        base, last = self.n - 1, self.n + len(y) - 1
        t_exp = base + self.sps if self.t_last is None else self.t_last + self.sps
        t0 = max(n_peak + np.round((t_exp - n_peak) / self.sps) * self.sps, base)
        count = int(np.floor((last - t0) / self.sps)) + 1
        if count > 0:
            t = t0 + self.sps * np.arange(count)
            sym = buf[np.clip(np.round(t - base).astype(np.int64), 0, len(buf) - 1)]
            half = buf[np.clip(np.round(t - self.sps / 2 - base).astype(np.int64), 0, len(buf) - 1)]
            self.trace.extend(zip(half, sym))
            d = sym * np.conj(np.concatenate([[self.prev], sym[:-1]]))     # +A² (phase gardée) ou -A² (inversée)
            self.prev, self.t_last = sym[-1], float(t[-1])
            # un écart de fréquence fait tourner d ; d² tourne deux fois plus mais ne dépend plus du bit.
            # Qualité = part « ordonnée » du signal : proche de 1 pour une émission PSK, de 0 pour du bruit.
            # La moyenne porte sur les MEMORY derniers symboles, quelle que soit la taille des blocs : avec
            # une moyenne par bloc, de petits blocs de bruit donnaient par moments une qualité élevée, et des
            # caractères sortis de nulle part.
            # On ne garde que la PHASE de chaque symbole (d ramené à la longueur 1) : sinon quelques pointes de
            # bruit, bien plus fortes que les autres, pèsent à elles seules et font croire à un signal.
            w = self.DECAY ** np.arange(count - 1, -1, -1)
            u = d / (np.abs(d) + 1e-30)
            self.R = self.DECAY ** count * self.R + complex(np.sum(w * u * u))
            self.P = self.DECAY ** count * self.P + float(np.sum(w))
            self.quality = abs(self.R) / self.P
            rot = 0.5 * np.angle(self.R)
            # constellation : +1 (phase gardée) ou -1 (phase inversée) quand le signal est propre
            self.points.extend(d * np.exp(-1j * rot) / (np.mean(np.abs(d)) + 1e-30))
            # squelch : ouvert au-dessus de OPEN, refermé au-dessous de CLOSE (une émission faible ne hache pas le texte)
            fresh = d
            if self.open and self.quality < self.CLOSE:
                self.open, self.code, self.zeros = False, "", 0
                self.pending.clear()                                       # lus pendant que le signal s'éteignait : des déchets
            elif not self.open and self.quality > self.OPEN:
                self.open = True
                fresh = np.concatenate([self.recent, d])                   # le signal était déjà là : on relit ce qui précède
            self.recent = np.concatenate([self.recent, d])[-self.LOOKBACK:]
            if self.open:                                                  # accord fin automatique (AFC)
                df = rot / (2 * np.pi) * self.baud
                new = self.bb.center + 0.1 * df
                if abs(new - self.user_center) < 0.9 * self.baud:
                    self.bb.center = new
                    self.R *= np.exp(-2j * 0.1 * rot)
                for bit in (fresh * np.exp(-1j * rot)).real > 0:
                    self.symbols += 1
                    self._bit(bit)
                while self.pending and self.pending[0][0] <= self.symbols - self.HOLD:
                    self.emit(self.pending.popleft()[1])
        self.tail = buf[-1:]
        self.n += len(y)

    def shape(self):
        """Ressemblance (0 à 1) entre le signal reçu et celui qu'auraient donné les bits lus.

        Entre deux symboles, l'amplitude reste entière pour un 1 et passe par zéro pour un 0.  Des bruits, un morse ou un
        télétype donnent bien des bits, mais pas ce dessin-là."""
        if len(self.trace) < 48:
            return 0.0
        half, sym = np.array(self.trace).T
        turn = sym[1:] * np.conj(sym[:-1])
        turn = turn * np.exp(-0.5j * np.angle(np.sum((turn / (np.abs(turn) + 1e-30)) ** 2)))
        keep = turn.real > 0
        sign = np.concatenate([[1.0], np.cumprod(np.where(keep, 1.0, -1.0))])
        level = np.where(keep, 1.0, 0.64)                                  # moyenne d'une demi-période de part et d'autre
        ideal = sign * 0.5 * (np.concatenate([[1.0], level]) + np.concatenate([level, [1.0]]))
        between = np.where(keep, sign[1:], 0.0)
        got, want = np.stack([half[1:], sym[1:]], axis=1), np.stack([between, ideal[1:]], axis=1)
        good = []
        for i in range(0, len(got) - 11, 12):                              # par tranches : la phase peut dériver lentement
            a, b = got[i:i + 12].ravel(), want[i:i + 12].ravel()
            good.append(abs(np.vdot(b, a)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real + 1e-30))
        return float(np.sqrt(np.mean(good)))

    def _bit(self, one):
        if one:
            self.code = "1" if self.zeros >= 2 else self.code + "0" * self.zeros + "1"
            self.zeros = 0
            if len(self.code) > 12:
                self.code = ""
        else:
            self.zeros += 1
            if self.zeros == 2:                                            # « 00 » sépare les caractères
                ch = _VARICODE.get(self.code)
                if ch is not None and (ch >= " " or ch in "\r\n"):
                    self.pending.append((self.symbols, ch))
                self.code = ""


def _evidence():
    """Pour chaque caractère : est-il plus fréquent dans un vrai texte que dans des bits tirés au hasard ?  (logarithme)

    Des bits au hasard donnent surtout les codes courts : espaces, « e », « t », « o ».  Un message contient des
    consonnes, des majuscules, des chiffres.  Sert UNIQUEMENT à juger si l'on lit un message, jamais à choisir une lettre."""
    usual = dict.fromkeys(map(chr, range(32, 127)), 0.3)
    usual.update(dict(zip("etaoinsrhldcumfpgwybvkxjqz", (90, 65, 65, 60, 60, 60, 55, 55, 35, 35, 32, 30, 30, 25, 18, 20, 15, 14, 14, 11, 11, 9, 3, 2, 3, 4))))
    usual.update({c: 6.0 for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"})
    usual.update({c: 8.0 for c in "0123456789"})
    usual.update({" ": 170, ".": 10, ",": 8, "/": 3, "-": 5, "?": 3, ":": 3, "!": 2, "\r": 6, "\n": 6, "=": 1, "+": 1, "'": 3, "(": 1, ")": 1, "@": 0.5})
    chance = {ch: 2.0 ** -(len(code) + 2) for code, ch in _VARICODE.items() if ch >= " " or ch in "\r\n"}
    a, b = sum(usual.values()), sum(chance.values())
    return {ch: float(np.log(usual.get(ch, 0.1) / a) - np.log(p / b)) for ch, p in chance.items()}


EVIDENCE = _evidence()


class PSKDecoder:
    """PSK à la fréquence `center`, cherchée à ±`search` Hz.  `baud` : une vitesse, ou plusieurs à départager.

    Un lecteur calé à côté (d'un quart de la vitesse ou plus : 8 Hz en PSK31) se croit bien réglé et lit tous les bits à
    l'envers.  Rien n'est donc écrit avant que les raies aient donné la fréquence ; ce qui précède est alors relu."""
    KEEP_S = 10.0                                                 # signal gardé : analysé en entier s'il est faible, puis relu
    FAST_S = 3.0                                                  # un signal net se voit en trois secondes
    STAY_S = 20.0                                                 # après une émission, on attend la réponse au même endroit
    LINE = 350.0                                                  # raie centrale / bruit : 226 au plus sur du bruit, 950 au moins à -12 dB
    SIDE = 0.006                                                  # raies latérales / raie centrale : une porteuse n'en a pas
    SHAPE = 0.82                                                  # forme du signal : 0,86 en médiane à -12 dB, 0,80 au plus sur morse, télétype, WSPR
    PROOF = 1.5                                                   # texte : 10 à 25 pour un message, 1 au plus pour des bits au hasard
    SURE = 0.55                                                   # qualité exigée d'un signal trouvé par la recherche

    def __init__(self, fs, center, baud, emit, search=60.0):
        self.fs, self.user_center, self.emit, self.search = float(fs), float(center), emit, float(search)
        self.bauds = tuple(float(b) for b in np.atleast_1d(baud))
        self.live = False                                         # le lecteur a-t-il le droit d'écrire ?
        self.reader = PSKReader(self.fs, self.user_center, self.bauds[0], self._nothing)
        half = self.search + 0.8 * max(self.bauds)
        self.wide = Baseband(self.fs, self.user_center, half, 40.0, min_fs_out=2.2 * (2 * self.search + max(self.bauds)))
        self.z = np.zeros(0, dtype=np.complex64)
        self.sound = collections.deque()                          # derniers blocs reçus, pas encore lus
        self.kept = 0
        self._since = 0
        self.said = collections.deque(maxlen=40)                  # ressemblance des derniers caractères écrits
        self._ready = 0                                           # recherches de suite où le lecteur s'est cru calé
        self._doubt = 0                                           # recherches de suite où le signal le plus proche est resté illisible
        self.last = None                                          # (fréquence, vitesse) de la dernière émission lue
        self.quiet = 0.0                                          # secondes depuis sa fin

    @staticmethod
    def _nothing(ch):
        """Lecteur en attente : il ne sert qu'à l'affichage du niveau et de la constellation."""

    # ce que l'interface regarde
    open = property(lambda self: self.live and self.reader.open)
    quality = property(lambda self: self.reader.quality)
    baud = property(lambda self: self.reader.baud)
    bb = property(lambda self: self.reader.bb)
    points = property(lambda self: self.reader.points)
    history = property(lambda self: self.reader.history)
    thr_db = None
    OPEN, CLOSE = PSKReader.OPEN, PSKReader.CLOSE

    def process(self, audio):
        audio = np.asarray(audio, dtype=np.float32).ravel()
        if len(audio) == 0:
            return
        self.reader.process(audio)
        self.z = np.concatenate([self.z, self.wide.process(audio).astype(np.complex64)])[-int(self.KEEP_S * self.wide.fs_out):]
        if self.live:
            if self.reader.open and not (len(self.said) >= 30 and sum(self.said) < -3.0):
                self.last = (self.reader.bb.center, self.reader.baud)
                return
            self.live, self.quiet, self._since = False, 0.0, 0    # fin de l'émission : tout ce qui précède est lu
            self.reader.emit = self._nothing
            self.z = self.z[:0]
            return
        self.sound.append(audio)
        self.kept += len(audio)
        while self.kept - len(self.sound[0]) > self.KEEP_S * self.fs:
            self.kept -= len(self.sound.popleft())
        self.quiet += len(audio) / self.fs
        self._since += len(audio)
        if self._since >= self.fs:
            self._since = 0
            self._find()

    def _lines(self, seconds):
        """[(écart à la fréquence choisie, vitesse, force)] des signaux PSK présents, le plus proche d'abord."""
        n = int(seconds * self.wide.fs_out)
        if len(self.z) < 0.9 * n:
            return []
        z = self.z[-n:]
        n = len(z)
        size = 1 << int(np.ceil(np.log2(4 * n)))
        spectrum = np.fft.fft(z, size)
        df = self.wide.fs_out / size
        freqs = np.fft.fftfreq(size, 1.0 / self.wide.fs_out)
        window = np.hanning(n)
        out = []
        for baud in self.bauds:
            step = int(round(baud / df))
            reach = np.arange(-int(0.55 * baud / df), int(0.55 * baud / df) + 1)
            around = np.concatenate([np.arange(-2 * step, -step - reach[-1]), np.arange(step + reach[-1] + 1, 2 * step)])
            # le carré du bruit croît comme sa largeur au carré : on ne garde que la bande d'un seul signal à la fois
            for middle in np.arange(-np.ceil(2 * self.search / baud), np.ceil(2 * self.search / baud) + 1) * baud / 2:
                only = np.fft.ifft(spectrum * (np.abs(freqs - middle) < 1.0 * baud))[:n]
                p = np.abs(np.fft.fft(only * only * window, size)) ** 2
                at = int(round(2 * middle / df))
                floor = np.mean(p[(at + around) % size]) + 1e-30
                main = p[(at + reach) % size] / floor
                i = int(np.argmax(main))
                low, high = p[(at + reach[i] - step) % size] / floor, p[(at + reach[i] + step) % size] / floor
                offset = (at + reach[i]) * df / 2
                if main[i] > self.LINE and min(low, high) > self.SIDE * main[i] and main[i] > 1.2 * max(low, high) and abs(offset) <= self.search + 1.0:
                    if all(abs(offset - o[0]) > 0.2 * baud or o[1] != baud for o in out):
                        out.append((offset, baud, float(main[i] + 2 * min(low, high))))
        if not out:
            return []
        best = max(o[2] for o in out)
        return sorted((o for o in out if o[2] > 0.05 * best), key=lambda o: abs(o[0]))[:4]

    def _find(self):
        found = self._lines(self.FAST_S) or self._lines(self.KEEP_S)
        wait = self.last is not None and self.quiet < self.STAY_S
        tries = []
        for offset, baud, _ in found:
            freq = self.user_center + offset
            if not wait or (baud == self.last[1] and abs(freq - self.last[0]) < 0.4 * baud):
                tries.append((freq, baud))
        # signal trop faible pour montrer ses raies : on se fie au lecteur en place s'il se croit calé assez longtemps
        self._ready = self._ready + 1 if self.reader.open and not found else 0
        if self._ready >= 6 and len(self.bauds) == 1:
            tries.append((self.reader.bb.center, self.reader.baud))
        # au même endroit que l'émission précédente, un « 73 » suffit ; ailleurs, il faut un vrai début de message
        need = -1.0 if wait else self.PROOF
        chosen = None
        for freq, baud in tries:
            text = []
            trial = PSKReader(self.fs, freq, baud, text.append)
            for block in self.sound:
                trial.process(block)
            seen = text + [ch for _, ch in trial.pending]
            if (trial.open and trial.quality > self.SURE and len(seen) >= 3 and sum(EVIDENCE[ch] for ch in seen[-40:]) > need
                    and trial.shape() > self.SHAPE):
                if chosen is None or trial.quality > chosen[0].quality + 0.15:       # deux vitesses possibles : la plus nette
                    chosen = trial, text
                if len(self.bauds) == 1:
                    break
            elif chosen is None and len(self.bauds) == 1 and self._doubt < 4:
                self._doubt += 1                                  # le plus proche n'est pas encore lisible : on lui laisse
                return                                            # quelques secondes avant de prendre un voisin
        if chosen is None:
            return
        trial, text = chosen
        self._doubt = 0
        self.said.clear()
        trial.emit = self._write
        trial.history = collections.deque(list(self.reader.history) + list(trial.history)[-20:], maxlen=1500)
        self.reader, self.live, self._ready = trial, True, 0
        self.last = (trial.bb.center, trial.baud)
        self.sound.clear()
        self.kept = 0
        for ch in text:
            self._write(ch)

    def _write(self, ch):
        self.said.append(EVIDENCE[ch])
        self.emit(ch)


class PSK31Decoder(PSKDecoder):
    """Le même, pour l'ancienne interface : `process` retourne le texte lu."""

    def __init__(self, fs=8000.0, center=1000.0):
        self._out = []
        super().__init__(fs, center, 31.25, self._out.append)

    def process(self, audio):
        if audio is not None:
            super().process(audio)
        text = "".join(self._out)
        self._out.clear()
        return [text] if text else []
