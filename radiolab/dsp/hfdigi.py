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
from .psk31 import VARICODE, PSKDecoder  # noqa: F401  (VARICODE : repris par les tests)
from .rtty import FIGURES as _FIGURES, LETTERS as _LETTERS, RTTYDecoder  # noqa: F401  (tables : reprises par les tests)

KINDS = ("RTTY", "RTTY45", "RTTY50", "RTTY75", "PSK", "PSK31", "PSK63", "PSK125", "CW", "PACKET300", "APRS1200", "AIS", "ACARS", "HFDL", "NAVTEX", "FAX", "SSTV", "WSPR", "FT8", "FT4", "JS8", "JS8FAST", "JS8TURBO", "JS8SLOW", "JS8ULTRA", "JT65", "OLIVIA", "CONTESTIA", "M17", "GOLAY", "HELL", "DCF77", "ALS162", "FLEX", "METEO433", "SONDE", "VDL2")      # FLEX, GOLAY : ébauches (voir DRAFTS)
RTTY_BAUDS, RTTY_SHIFTS = (45.45, 50.0, 75.0), (170.0, 450.0, 850.0)
PSK_BAUDS = {"PSK": (31.25, 62.5, 125.0), "PSK31": 31.25, "PSK63": 62.5, "PSK125": 125.0}
JS8_SUBMODES = {"JS8": "Normal", "JS8FAST": "Fast", "JS8TURBO": "Turbo", "JS8SLOW": "Slow", "JS8ULTRA": "Ultra"}


# Ébauches : modes prévus mais PAS ENCORE DÉCODÉS.  Les anciens modules correspondants ne lisaient aucune
# trame (ils signalaient une « détection » dès qu'il y avait du niveau, même sur du bruit).  Tant qu'un vrai
# décodeur, vérifié sur un signal de référence, n'existe pas, le menu les montre comme ébauches et rien
# d'inventé n'est affiché.  Clé : le nom dans le menu ; valeur : le nom affiché.
DRAFTS = {"DSTAR": "D-STAR", "C4FM": "C4FM (Yaesu)", "DMR": "DMR", "GOLAY": "Golay (24,12)", "FLEX": "FLEX",
          "ADSB978": "ADS-B 978 MHz (UAT)"}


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
    if kind in PSK_BAUDS:                         # "PSK" : la vitesse est trouvée aussi
        return PSKDecoder(fs, center, PSK_BAUDS[kind], emit)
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
    if kind == "METEO433":                        # le travail se fait sur le flux I/Q (voir gui._bank_sync) ; ici, il dit s'accorder
        from .sensors433 import SensorListener
        return SensorListener(fs, 0.0, emit)
    if kind == "VDL2":
        from .vdl2 import Vdl2Listener
        return Vdl2Listener(fs, 0.0, emit)
    if kind == "SONDE":
        from .radiosonde import RadiosondeListener
        return RadiosondeListener(fs, 0.0, emit)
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
