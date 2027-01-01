"""Plusieurs canaux à la fois : AIS (navires) et ACARS (avions) sans avoir à choisir une fréquence.

Le récepteur numérise d'un coup une large bande (2,5 MHz avec l'Airspy).  Les navires émettent
tour à tour sur DEUX canaux (161,975 et 162,025 MHz) ; les avions envoient leurs messages ACARS
sur plusieurs fréquences voisines (en Europe : 131,525 ; 131,725 ; 131,825 ; 131,850 MHz).  En
n'écoutant que la fréquence affichée, on perd donc une bonne part des messages.

Le « banc de canaux » reçoit le flux I/Q complet et traite en parallèle tous les canaux connus
qui tombent dans la bande reçue :

    flux I/Q ──> [filtre commun : la portion de bande qui contient les canaux, débit réduit]
                    ├─> canal 1 : filtre étroit ─> démodulation (FM ou AM) ─> décodeur
                    ├─> canal 2 : ...
                    └─> ...

Le filtre commun évite de refaire, pour chaque canal, le travail coûteux au plein débit.  Chaque
canal a son propre décodeur (les mêmes que pour l'écoute d'une seule fréquence : radiolab/dsp/ais.py
et acars.py) ; rien n'est affiché sans contrôle (CRC) juste.

Interface :
    bank = ChannelBank("AIS", fs, centre_hz, emit)       # emit(ligne de texte)
    bank.channels                 # canaux écoutés : fréquence, nom, décodeur
    bank.start() ; bank.feed(iq) ; bank.stop()           # calcul dans un fil à part (interface)
    bank.process_iq(iq)                                  # ou calcul immédiat (essais, fichiers)
    bank.status() ; bank.vessels ; bank.count
Si aucun canal connu n'est dans la bande reçue, `bank.channels` est vide : on revient alors à
l'écoute de la seule fréquence affichée.
"""
import collections
import queue
import threading
import time

import numpy as np

from .filters import PolyDDC, StreamFIR, lowpass_taps

AIS_CHANNELS = ((161.975e6, "A"), (162.025e6, "B"))
# ACARS en VHF : Europe d'abord, puis reste du monde (sources concordantes : UDXF, Signal Identification Wiki)
ACARS_CHANNELS = tuple((f * 1e6, ("%.3f" % f).replace(".", ",")) for f in (
    131.525, 131.725, 131.825, 131.850, 131.550, 129.125, 130.025, 130.425, 130.450, 131.125, 131.450, 131.475,
    136.700, 136.750, 136.800, 136.850, 136.900))

# pour chaque genre : canaux, démodulation, demi-largeur du canal (Hz), débit visé par canal (Hz)
KINDS = {
    "AIS": (AIS_CHANNELS, "fm", 5500.0, 48000.0),
    "ACARS": (ACARS_CHANNELS, "am", 3800.0, 12500.0),
}
MAX_CHANNELS = 8                 # au-delà, la charge de calcul devient trop forte


def _mhz(hz):
    return ("%.3f" % (hz / 1e6)).replace(".", ",")


class _Channel:
    def __init__(self, freq, label):
        self.freq, self.label = float(freq), label
        self.ddc = None
        self.narrow = None
        self.decoder = None
        self.prev = np.zeros(1, dtype=np.complex64)          # dernier échantillon, pour le discriminateur FM
        self.count = 0


class ChannelBank:
    QUEUE = 24                                               # blocs en attente avant d'en perdre
    cpu_s = 0.0                                              # temps de calcul du fil d'écoute, pour le diagnostic
    failed, failure = 0, ""                                  # blocs qui ont provoqué une erreur du programme, et la dernière erreur

    def __init__(self, kind, fs, center_hz, emit=None, extra_hz=None):
        if kind not in KINDS:
            raise ValueError("genre inconnu : %s" % kind)
        self.kind, self.fs, self.center_hz, self.emit = kind, float(fs), float(center_hz), emit
        known, self.demod, self.half, target = KINDS[kind]
        wanted = [(f, label) for f, label in known]
        self.extra_hz = None
        if kind != "AIS" and extra_hz is not None and all(abs(extra_hz - f) > 2 * self.half for f, _ in known):
            self.extra_hz = float(extra_hz)                          # la fréquence affichée, si ce n'est pas un canal connu
            wanted.append((self.extra_hz, _mhz(self.extra_hz)))
        edge = self.fs / 2 - self.half - 0.02 * self.fs              # les bords de la bande reçue sont atténués
        inside = [(f, label) for f, label in wanted if abs(f - self.center_hz) <= edge]
        self.outside = [label for f, label in wanted if (f, label) not in inside] if kind == "AIS" else []
        inside.sort(key=lambda c: -1.0 if c[0] == self.extra_hz else abs(c[0] - self.center_hz))     # les plus proches du centre d'abord
        self.skipped = max(len(inside) - MAX_CHANNELS, 0)
        self.channels = [_Channel(f, label) for f, label in sorted(inside[:MAX_CHANNELS])]
        self.vessels = {}                                    # AIS : un seul tableau des navires pour tous les canaux
        self.messages = collections.deque(maxlen=200)
        self.history = collections.deque(maxlen=400)         # niveau du canal le plus fort, en dB
        self.thr_db = None
        self.count = 0
        self.dropped = 0                                     # blocs I/Q perdus (ordinateur trop lent)
        self._queue = None
        self._thread = None
        self.common = None
        self.fs_mid = self.fs
        if not self.channels:
            return
        # 1. filtre commun : centré sur le milieu des canaux, juste assez large pour les contenir tous
        freqs = [c.freq for c in self.channels]
        self.mid = 0.5 * (min(freqs) + max(freqs))
        span = 0.5 * (max(freqs) - min(freqs)) + self.half + 10e3
        d1 = int(self.fs // max(4.0 * span, 4.0 * target))
        if d1 >= 2:
            self.common = PolyDDC(self.fs, d1, span)
            self.common.set_offset(self.mid - self.center_hz)
            self.fs_mid = self.fs / d1
        else:
            self.mid = self.center_hz
        # 2. un filtre étroit et un décodeur par canal
        d2 = max(int(self.fs_mid // target), 1)
        while d2 > 1 and self.fs_mid / d2 <= 2.2 * self.half:
            d2 -= 1
        self.fs_ch = self.fs_mid / d2
        # Le filtre de décimation ne fait qu'éviter les repliements : il laisse passer bien plus que le canal.
        # Un second filtre, au débit du canal, ne garde que sa largeur utile.  C'est lui qui fait la sensibilité :
        # en FM surtout, le bruit pris hors du canal fait « décrocher » le discriminateur bien avant le décodeur.
        ntaps = int(4.0 * self.fs_ch / (0.35 * self.half)) | 1
        taps = lowpass_taps(1.12 * self.half, self.fs_ch, ntaps)
        for ch in self.channels:
            ch.ddc = PolyDDC(self.fs_mid, d2, self.half)
            ch.ddc.set_offset(ch.freq - self.mid)
            ch.narrow = StreamFIR(taps)
            ch.decoder = self._make_decoder(ch)

    # ------------------------------------------------------------- décodeurs
    def _make_decoder(self, ch):
        if self.kind == "AIS":
            from .ais import format_ais
            try:
                from cpp_dsp.python_wrapper import AISDecoder
            except ImportError:
                from .ais import AISDecoder
            dec = AISDecoder(self.fs_ch, lambda m: self._message(ch, m, format_ais(m)))
            dec.vessels = self.vessels                       # même tableau pour les deux canaux
            return dec
        from .acars import format_acars
        try:
            from cpp_dsp.python_wrapper import ACARSDecoder
        except ImportError:
            from .acars import ACARSDecoder
        return ACARSDecoder(self.fs_ch, lambda m: self._message(ch, m, format_acars(m)))

    def _message(self, ch, msg, text):
        ch.count += 1
        self.count += 1
        if isinstance(msg, dict):
            msg = dict(msg, channel=ch.label)
        self.messages.append(msg)
        if self.emit is not None:
            self.emit("%s  [%s]\n" % (text, ch.label if self.kind == "AIS" else ch.label + " MHz"))

    # ----------------------------------------------------------- traitement
    def process_iq(self, iq):
        """Traite un bloc d'échantillons complexes au débit du récepteur."""
        if not self.channels or iq is None or len(iq) == 0:
            return
        z = np.asarray(iq)
        if self.common is not None:
            z = self.common.process(z)
            if len(z) == 0:
                return
        best = None
        for ch in self.channels:
            c = ch.ddc.process(z)
            if len(c):
                c = ch.narrow.process(c)
            if len(c) == 0:
                continue
            level = float(np.mean(c.real * c.real + c.imag * c.imag))
            best = level if best is None else max(best, level)
            if self.demod == "fm":                           # fréquence instantanée : rotation d'un échantillon au suivant
                zz = np.concatenate([ch.prev, c])
                ch.prev = c[-1:]
                audio = np.angle(zz[1:] * np.conj(zz[:-1])).astype(np.float32)
            else:                                            # AM : l'amplitude
                audio = np.abs(c).astype(np.float32)
            ch.decoder.process(audio)
        if best is not None:
            self.history.append(10 * np.log10(best + 1e-20))

    def process(self, audio):
        """Le banc ne se sert pas du son démodulé par le récepteur : il travaille sur le flux I/Q (feed)."""
        return []

    # ---------------------------------------------------- fil d'exécution
    def start(self):
        if self._thread is None and self.channels:
            self._queue = queue.Queue(maxsize=self.QUEUE)
            self._thread = threading.Thread(target=self._worker, name="plusieurs canaux", daemon=True)
            self._thread.start()

    def stop(self):
        t, self._thread = self._thread, None
        if t is not None:
            self._queue.put(None)
            t.join(timeout=2.0)

    def feed(self, iq):
        """Dépose un bloc I/Q et rend la main tout de suite."""
        q = self._queue
        if q is None:
            return
        try:
            q.put_nowait(iq)
        except queue.Full:
            self.dropped += 1

    def _worker(self):
        while True:
            iq = self._queue.get()
            if iq is None:
                return
            try:
                self.process_iq(iq)
            except Exception as e:                           # un bloc imprévu ne doit pas arrêter l'écoute
                self.failed += 1
                self.failure = "%s : %s" % (type(e).__name__, e)
            self.cpu_s = time.thread_time()

    def wait(self, timeout=10.0):
        """Attend que tous les blocs déposés soient traités (essais)."""
        end = time.time() + timeout
        while self._queue is not None and not self._queue.empty() and time.time() < end:
            time.sleep(0.01)
        time.sleep(0.05)

    # ----------------------------------------------------------------- état
    def describe(self):
        """Les canaux écoutés, en clair."""
        if self.kind == "AIS":
            names = " et ".join("%s (%s MHz)" % (c.label, _mhz(c.freq)) for c in self.channels)
        else:
            names = " ; ".join(c.label for c in self.channels) + " MHz"
        if len(self.channels) == 1:
            return "%s sur 1 canal : %s" % (self.kind, names)
        return "%s sur %d canaux à la fois : %s" % (self.kind, len(self.channels), names)

    def status(self):
        if not self.channels:
            return "%s : aucun canal connu dans la bande reçue" % self.kind
        text = self.describe() + ". "
        if self.kind == "AIS":
            text += "%d message(s), %d navire(s)" % (self.count, len(self.vessels))
            if self.outside:
                text += " ; canal %s hors de la bande reçue (accorder vers 162,000 MHz)" % " et ".join(self.outside)
        else:
            text += "%d message(s)" % self.count
            busy = [c for c in self.channels if c.count]
            if len(busy) > 1 or (busy and len(self.channels) > 1):
                text += " (" + ", ".join("%s : %d" % (c.label, c.count) for c in busy) + ")"
        if self.skipped:
            text += " ; %d autre(s) canal(ux) non écouté(s) (limite : %d)" % (self.skipped, MAX_CHANNELS)
        return text + self.trouble()

    def trouble(self):
        """Ce qui ne va pas, à ajouter à la ligne d'état : signal perdu faute de temps, ou erreur du programme."""
        text = ""
        if self.dropped:
            text += " ; %d bloc(s) perdu(s) (ordinateur trop lent)" % self.dropped
        if self.failed:
            text += " ; %d erreur(s) de lecture (%s)" % (self.failed, self.failure)
        return text

    def get_vessels(self):
        return list(self.vessels.values())


__all__ = ["ChannelBank", "AIS_CHANNELS", "ACARS_CHANNELS", "KINDS", "MAX_CHANNELS"]
