"""Modes numériques HF décodés à partir de l'audio BLU : RTTY, PSK31 / PSK63 et morse (CW).

Les trois décodeurs commencent de la même façon : la fréquence audio du signal
(par exemple 1000 Hz) est ramenée à 0 Hz et le débit réduit à 500 Hz environ,
bien assez pour des signaux de quelques dizaines de hertz de large.
"""
import collections
import numpy as np
from .baseband import Baseband
from .cw import MORSE, CWDecoder  # noqa: F401  (MORSE : repris par pyphantom et les tests)
from .filters import StreamFIR
from .rtty import FIGURES as _FIGURES, LETTERS as _LETTERS, RTTYDecoder  # noqa: F401  (tables : reprises par les tests)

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



class PSKDecoder:
    """PSK31 / PSK63 : la porteuse garde sa phase pour un 1 et l'inverse pour un 0."""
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


KINDS = ("RTTY", "RTTY45", "RTTY50", "RTTY75", "PSK31", "PSK63", "CW", "PACKET300", "APRS1200", "AIS", "ACARS", "HFDL", "NAVTEX", "FAX", "SSTV", "WSPR", "FT8", "FT4", "JS8", "JS8FAST", "JS8TURBO", "JS8SLOW", "JS8ULTRA", "JT65", "OLIVIA", "CONTESTIA", "M17", "GOLAY", "HELL", "DCF77", "ALS162", "FLEX", "SUBGHZ")      # FLEX, SUBGHZ, GOLAY : ébauches (voir DRAFTS)
RTTY_BAUDS, RTTY_SHIFTS = (45.45, 50.0, 75.0), (170.0, 450.0, 850.0)
JS8_SUBMODES = {"JS8": "Normal", "JS8FAST": "Fast", "JS8TURBO": "Turbo", "JS8SLOW": "Slow", "JS8ULTRA": "Ultra"}


# Ébauches : modes prévus mais PAS ENCORE DÉCODÉS.  Les anciens modules correspondants ne lisaient aucune
# trame (ils signalaient une « détection » dès qu'il y avait du niveau, même sur du bruit).  Tant qu'un vrai
# décodeur, vérifié sur un signal de référence, n'existe pas, le menu les montre comme ébauches et rien
# d'inventé n'est affiché.  Clé : le nom dans le menu ; valeur : le nom affiché.
DRAFTS = {"DSTAR": "D-STAR", "C4FM": "C4FM (Yaesu)", "DMR": "DMR", "GOLAY": "Golay (24,12)", "FLEX": "FLEX",
          "SUBGHZ": "Sub-GHz OOK", "VDL2": "VDL2", "ADSB978": "ADS-B 978 MHz (UAT)"}


class DraftDecoder:
    """Tient la place d'un décodeur qui n'existe pas encore : avertit une fois, puis n'affiche plus rien."""
    draft = True

    def __init__(self, kind, emit=None):
        self.kind, self.name, self.emit = kind, DRAFTS.get(kind, kind), emit
        self.history = collections.deque(maxlen=1500)       # tracé du niveau, comme les vrais décodeurs
        self.thr_db = None
        self.q = 0.0
        self.messages = []
        self._told = False

    def status(self):
        return "%s : ébauche, ce mode n'est pas encore décodé (rien ne s'affichera)" % self.name

    def process(self, x):
        if x is None or len(x) == 0:
            return []
        self.history.extend((20 * np.log10(np.abs(np.asarray(x)[::16]) + 1e-12)).tolist())
        if not self._told:
            self._told = True
            if self.emit is not None:
                self.emit("[%s]\n" % self.status())
        return []


def _audio_decoder(dec, emit):
    """Adapte un décodeur qui RETOURNE une liste de messages en décodeur à callback `emit`
    (le receiver appelle digi.process() sans lire la valeur de retour)."""
    orig = dec.process

    def process(audio):
        try:
            r = orig(audio)
        except Exception:
            return
        if r:
            for m in r:
                emit(str(m))

    dec.process = process
    return dec


def make_decoder(kind, fs, center, emit, mark_high=True, shift=170.0, fmt="auto"):
    """Décodeur du mode `kind`.  `fmt` : format Olivia ou Contestia ("8/250"...), ou "auto" pour chercher les formats usuels."""
    if kind == "PSK31":
        return PSKDecoder(fs, center, 31.25, emit)
    if kind == "PSK63":
        return PSKDecoder(fs, center, 62.5, emit)
    if kind == "RTTY":                            # tout trouver : vitesses et écarts usuels
        return RTTYDecoder(fs, center, RTTY_BAUDS, emit, mark_high, shift=tuple(dict.fromkeys((float(shift),) + RTTY_SHIFTS)))
    if kind in ("RTTY45", "RTTY50", "RTTY75"):
        return RTTYDecoder(fs, center, {"RTTY45": 45.45, "RTTY50": 50.0, "RTTY75": 75.0}[kind], emit, mark_high, shift=shift)
    if kind == "CW":
        return CWDecoder(fs, center, emit)
    if kind == "AIS":                             # navires : signal pris en sortie du démodulateur FM
        from .ais import format_ais
        try:
            from cpp_dsp.python_wrapper import AISDecoder
        except ImportError:
            from .ais import AISDecoder
        return AISDecoder(fs, lambda m: emit(format_ais(m) + "\n"))
    if kind == "ACARS":                           # avions : audio AM
        from .acars import format_acars
        try:
            from cpp_dsp.python_wrapper import ACARSDecoder
        except ImportError:
            from .acars import ACARSDecoder
        return ACARSDecoder(fs, lambda m: emit(format_acars(m) + "\n"))
    if kind == "HFDL":                            # avions en ondes courtes : audio BLU supérieure, calcul dans un fil à part
        from .hfdl import HFDLDecoder, format_hfdl
        return HFDLDecoder(fs, lambda m: emit(format_hfdl(m) + "\n"))
    if kind == "NAVTEX":                          # le sens des deux fréquences est trouvé automatiquement
        from .navtex import NAVTEXDecoder
        return _audio_decoder(NAVTEXDecoder(fs, center, emit), emit)
    if kind == "FAX":                             # images : la note audio va de 1500 Hz (noir) à 2300 Hz (blanc)
        from .pictures import FaxDecoder
        return FaxDecoder(fs, emit)
    if kind == "SSTV":
        from .pictures import SSTVDecoder
        return SSTVDecoder(fs, emit)
    if kind == "HELL":
        from .pictures import HellDecoder
        return HellDecoder(fs, center, emit)
    if kind == "DCF77":                           # signaux horaires : la porteuse doit donner une note à `center`
        from .timesignals import DCF77Decoder
        return DCF77Decoder(fs, center, emit)
    if kind == "ALS162":
        from .timesignals import ALS162Decoder
        return ALS162Decoder(fs, center, emit)
    if kind == "WSPR":                            # balises de faible puissance, autour de 1500 Hz audio
        from .wspr import WSPRDecoder
        return WSPRDecoder(fs, emit)              # le décodeur WSPR émet directement via le callback
    if kind == "M17":
        from .m17 import M17Decoder
        return M17Decoder(fs, center=center, emit=emit)
    if kind in ("OLIVIA", "CONTESTIA"):
        from .olivia import USUAL, ContestiaDecoder, OliviaDecoder
        cls = ContestiaDecoder if kind == "CONTESTIA" else OliviaDecoder
        return cls(fs=fs, center=center, emit=emit, formats=USUAL if fmt in (None, "", "auto") else (fmt,))
    if kind == "JT65":
        from .jt65 import JT65Decoder
        return JT65Decoder(fs, center, emit)
    if kind in ("FT8", "FT4"):
        from .ft8 import FT8Decoder, FT4Decoder
        return FT4Decoder(fs, emit, center) if kind == "FT4" else FT8Decoder(fs, emit, center=center)
    if kind in JS8_SUBMODES:
        from .js8 import JS8Decoder
        return JS8Decoder(fs, emit, center=center, submode=JS8_SUBMODES[kind])
    if kind == "PACKET300":                       # packet HF : deux tonalités à 200 Hz d'écart, autour de `center`
        try:
            from cpp_dsp.python_wrapper import AFSKDecoder
        except ImportError:
            from .packet import AFSKDecoder
        return AFSKDecoder(fs, 300.0, center - 100.0, center + 100.0, emit)
    if kind == "APRS1200":                        # APRS / packet VHF (Bell 202), reçu en FM étroite
        try:
            from cpp_dsp.python_wrapper import AFSKDecoder
        except ImportError:
            from .packet import AFSKDecoder
        return AFSKDecoder(fs, 1200.0, 1200.0, 2200.0, emit)
    if kind in DRAFTS:                            # ébauche : aucun décodage, donc rien d'affiché à part l'avertissement
        return DraftDecoder(kind, emit)
    return None
