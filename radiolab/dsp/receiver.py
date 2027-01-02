import numpy as np
np.seterr(all='ignore')
from .dsp_optimized import OptimizedDSP
"""Chaîne de réception complète : I/Q du récepteur -> audio 48 kHz.

    I/Q (2,5 MS/s)
      -> PolyDDC        : sélection de la fréquence + décimation      (~50 kHz ou ~250 kHz)
      -> NoiseBlanker   : effacement des impulsions
      -> filtre de canal + démodulation (AM / BLU / CW / NFM / WFM)   (~12,5 kHz ou ~50 kHz)
      -> AutoNotch      : notch automatique (porteuses fixes)
      -> SpectralNR     : réduction de bruit
      -> squelch, AGC, volume
      -> LinearResampler: 48 kHz pour la carte son
"""
import collections
import threading
import time
from .filters import (StreamFIR, Mixer, LinearResampler, lowpass_taps,
                      bandpass_taps, taps_for_transition, exp_taps)
from .tetra_voice_pipeline import TetraVoicePipeline


from .noise import NoiseBlanker, AutoNotch, SpectralNR
from .parasites import BurstBlanker, CleanSideband, NoiseFloor
from .rnnoise import FS as NEURAL_FS, NeuralNR
from .fmradio import StereoPilot, RDSDecoder, ToneDetector
from .digital import DCSDetector, Pocsag
try:
    from cpp_dsp.python_wrapper import AudioFX, Contour, APF, DeepNotch, PolyDDC
except ImportError:
    from .audiofx import AudioFX, Contour, APF, DeepNotch
    from .filters import PolyDDC
from .hfdigi import make_decoder, DraftDecoder, DRAFTS
from .tetra import TetraDecoder
from .tetra_control import TetraControlDecoder
from .meshcore import MESH_CORE_RADIO_PRESET

# mode : (filtre par défaut bas, haut en Hz ; largeur de transition du filtre)
MODES = {
    "AM":  (-4500.0, 4500.0, 400.0),
    "LSB": (-2800.0, -100.0, 200.0),
    "USB": (100.0, 2800.0, 200.0),
    "CW":  (450.0, 950.0, 100.0),      # centré sur la note de 700 Hz
    "DSB": (-3000.0, 3000.0, 300.0),   # double bande latérale : les deux côtés de la porteuse
    "RAW": (-5000.0, 5000.0, 500.0),   # I/Q brut : I sur la voie gauche, Q sur la voie droite
    "TETRA": (-12500.0, 12500.0, 0.0), # analyse d'un canal TETRA de 25 kHz (pas de son)
    "VDL2": (-12500.0, 12500.0, 0.0),  # VDL2 aviation (136,975 MHz), canal 25 kHz ; tous les canaux sont lus à la fois (vdl2.py)
    "LORA": (-62500.0, 62500.0, 0.0),  # LoRa CSS : canal complexe de 125 kHz
    "LORA_MESH": (-31250.0, 31250.0, 0.0),  # preset MeshCore LilyGo : canal complexe de 62,5 kHz
    "LORA_APRS": (-62500.0, 62500.0, 0.0),  # LoRa APRS des radioamateurs (433,775 MHz) : SF12, 125 kHz
    "ADSB978": (-500000.0, 500000.0, 0.0),  # ÉBAUCHE : ADS-B UAT 978 MHz, canal ~1 MHz
    "NFM": (-6000.0, 6000.0, 1500.0),
    "WFM": (-90000.0, 90000.0, 0.0),
}
CW_PITCH = 700.0

# modes "analyse I/Q seule" : le flux complexe apres DDC va au decodeur, pas de son
IQ_ANALYSIS_MODES = ("TETRA", "VDL2", "LORA", "LORA_MESH", "LORA_APRS", "ADSB978")
LORA_MODES = ("LORA", "LORA_MESH", "LORA_APRS")


class AGC:
    """Commande automatique de gain.

    Le gain suit le niveau SOUTENU du signal (présent depuis 12 ms au moins) : il baisse tout de suite
    quand le signal monte, se maintient un moment après (« hang »), puis remonte à vitesse constante
    en décibels par seconde.  Entre deux mots, le bruit de fond ne remonte donc presque pas.

    Un claquement bref ne touche pas à ce gain : il est seulement écrêté le temps de son passage, et
    la voix retrouve aussitôt son niveau.

    Le son est retardé de 4 ms : le gain est déjà baissé quand une pointe arrive, sans dépassement.

    (L'ancienne version remontait le gain vers sa valeur maximale dès qu'un silence commençait : le
    bruit de fond montait de plus de 20 dB dans chaque silence entre deux mots.)
    """
    SPEEDS = {                      # maintien (s), remontée (dB/s)
        "fast": (0.10, 60.0),
        "medium": (0.40, 25.0),
        "slow": (1.00, 10.0),
    }

    def __init__(self, fs, target=0.25, speed="medium", max_gain=1e4):
        self.fs, self.target, self.max_gain = fs, target, max_gain
        self.step = max(int(fs * 0.004), 1)                  # le gain est recalculé toutes les 4 ms
        self.ceiling = np.inf                                # gain à ne pas dépasser : réglé sur le bruit de la bande
        self.gain = 1.0                                      # gain soutenu (celui du signal, hors claquements)
        self.enabled = True
        self.set_speed(speed)
        self.reset()
        self.acquire()

    def acquire(self, seconds=0.25):
        """Nouvelle station : le gain prend tout de suite la valeur qu'il lui faut, au lieu d'y monter à vitesse constante."""
        self.fresh = int(seconds * self.fs / self.step)

    def set_speed(self, speed):
        self.speed = speed if speed in self.SPEEDS else "medium"
        hang_s, release_db_s = self.SPEEDS[self.speed]
        self.hang_steps = int(round(hang_s * self.fs / self.step))
        self.release = 10.0 ** (release_db_s * self.step / self.fs / 20.0)     # facteur de remontée par pas

    def reset(self):
        self.pending = np.zeros(0, dtype=np.float32)         # échantillons d'un pas incomplet
        self.held = np.zeros(0, dtype=np.float32)            # dernier pas reçu, pas encore sorti (retard de 4 ms)
        self.recent = [0.0, 0.0]                             # crêtes des deux pas précédents
        self.hang_left = 0
        self.g_held = None                                   # gain instantané du pas tenu ...
        self.g_before = None                                 # ... et de celui d'avant

    def process(self, x):
        if not self.enabled or len(x) == 0:
            return x
        data = np.concatenate([self.pending, np.asarray(x, dtype=np.float32)])
        s = self.step
        nsteps = len(data) // s
        self.pending = data[nsteps * s:]
        if nsteps == 0:
            return data[:0]
        blocks = data[:nsteps * s].reshape(nsteps, s)
        peaks = np.abs(blocks).max(axis=1)
        fast = np.empty(nsteps)
        g, hang = self.gain, self.hang_left
        for i, pk in enumerate(peaks):
            sustained = min(pk, self.recent[0], self.recent[1])                # niveau tenu pendant trois pas
            self.recent = [self.recent[1], float(pk)]
            want = min(self.target / max(float(sustained), 1e-9), self.max_gain, self.ceiling)
            if self.fresh > 0:
                self.fresh -= 1
                g, hang = want, self.hang_steps
            elif want < g:
                g, hang = want, self.hang_steps
            elif hang > 0:
                hang -= 1
            else:
                g = min(g * self.release, want)
            fast[i] = min(g, self.target / max(float(pk), 1e-9))               # un claquement est écrêté, sans plus
        self.gain, self.hang_left = g, hang
        # Sortie retardée d'un pas.  Le gain d'un pas va, en ligne droite, du plus petit de (pas précédent, lui)
        # au plus petit de (lui, pas suivant) : jamais au-dessus de ce que ce pas supporte, et sans à-coup.
        if self.g_held is None:
            G, audio = fast, blocks[:-1].ravel()
        else:
            G, audio = np.concatenate([[self.g_held], fast]), np.concatenate([self.held, blocks[:-1].ravel()])
        m = len(G) - 1                                       # pas sortis maintenant
        before = np.concatenate([[G[0] if self.g_before is None else self.g_before], G[:-1]])
        knots = np.minimum(before, G)
        self.held, self.g_held = blocks[-1].copy(), float(G[m])
        if m == 0:
            return data[:0]
        self.g_before = float(G[m - 1])
        return (audio * np.interp(np.arange(m * s), np.arange(m + 1) * s, knots)).astype(np.float32)


class Receiver:
    """Un récepteur : reçoit des blocs I/Q complexes, rend de l'audio mono 48 kHz."""

    def __init__(self, fs_in, audio_rate=48000):
        self.lock = threading.RLock()
        self.fs_in, self.audio_rate = float(fs_in), int(audio_rate)
        self.mode = "USB"
        self.offset = 0.0
        self.lo, self.hi = MODES["USB"][:2]
        self.volume = 0.5
        self.squelch_db = -150.0
        self.level_db = -150.0
        self.nr_method = "lsa"
        self.nr_enabled = self.anf_enabled = False
        self.anf_keyed = False           # retire aussi le morse posé sur une voix
        self.nr_reduction_db = 18.0
        self.neural = None               # réduction de bruit neuronale, créée quand la méthode « rnn » est choisie
        self.agc_enabled = True
        self.agc_quiet_db = 10.0         # seuil de l'AGC : le bruit seul sort au moins à tant de dB sous la voix (0 = pas de seuil)
        self.agc_speed = "medium"        # "fast" (morse), "medium" ou "slow" (voix)
        self.stereo_enabled = True
        self.rds_enabled = True
        self.is_stereo = False
        self.rds = None
        self.ctcss_hz = None
        self.dcs_label = None
        self.pocsag_enabled = False
        self.pocsag_messages = collections.deque(maxlen=200)
        self.raw_output = False            # FM étroite : sortie directe du discriminateur, pour décodeur externe
        self.notches, self.bass_db, self.treble_db = [], 0.0, 0.0
        self.digi_kind, self.digi_center, self.digi_reverse = None, 1000.0, False
        self.digi_shift = 170.0
        self.digi_format = "auto"        # Olivia, Contestia : "8/250"... ou recherche automatique
        self.lora_config = {
            "LORA": {"bandwidth": 125000.0, "spreading_factor": 7, "cr": 4, "preamble": 8, "meshcore": False},
            "LORA_MESH": {"bandwidth": float(MESH_CORE_RADIO_PRESET["bandwidth"]),
                          "spreading_factor": MESH_CORE_RADIO_PRESET["spreading_factor"],
                          "cr": MESH_CORE_RADIO_PRESET["cr"],
                          "preamble": MESH_CORE_RADIO_PRESET["preamble"], "meshcore": True,
                          "also": MESH_CORE_RADIO_PRESET["also"]},
            "LORA_APRS": {"bandwidth": 125000.0, "spreading_factor": 12, "cr": 1, "preamble": 8, "meshcore": False, "aprs": True},
        }
        self.cw_pitch = CW_PITCH           # note entendue quand on est accordé pile sur une émission CW
        self.filter_window, self.filter_order = None, None   # forme du filtre de canal (None = automatique)
        self.binaural = False              # BLU / CW : signal en quadrature sur les deux oreilles
        self.anti_fading = False           # AM synchrone : choix de la meilleure bande latérale
        self.fade_choice = ""
        self.clean_side = False            # AM : pour chaque fréquence, la bande latérale la moins parasitée
        self.bursts_enabled = False        # bouffées de parasites (secteur) : voir parasites.py
        self.contour_cfg = (False, 1500.0, 0.0, 800.0)         # en service, fréquence, gain, largeur
        self.apf_cfg = (False, 100.0, 12.0)                    # en service, largeur, gain ; toujours centré sur la note CW
        self.deep_notch_cfg = (False, 1000.0, 30.0)            # en service, fréquence, Q
        self.rf_notches = []               # notchs posés sur la cascade : (écart à la fréquence d'accord en Hz, largeur)
        self.am_sync = False               # AM synchrone : démodulation par la porteuse reconstituée
        self.digi = None
        self.digi_error = ""                                   # pourquoi le décodeur a été arrêté (erreur, lenteur)
        self.external_digi = None                              # décodeur alimenté ailleurs (radiolab/dsp/channels.py), ou None
        self._digi_cpu = self._digi_span = 0.0
        self.cw_wpm, self.cw_threshold_db = None, None        # None = réglage automatique
        self.digi_text = collections.deque(maxlen=5000)       # caractères décodés, lus par l'interface
        self.tetra_control = TetraControlDecoder()
        self.nb = NoiseBlanker()
        self._build()

    # ------------------------------------------------------------ réglages
    def set_mode(self, mode, reset_filter=True):
        with self.lock:
            if mode not in MODES:
                raise ValueError("mode inconnu : %s" % mode)
            if mode == "WFM" and self.fs_in < 200e3:
                raise ValueError("la FM large demande au moins 200 kHz de bande")
            if mode in IQ_ANALYSIS_MODES and self.fs_in < 54e3:
                raise ValueError("l'analyse %s demande au moins 54 kHz de bande" % mode)
            if mode in LORA_MODES and self.fs_in < self.lora_config[mode]["bandwidth"]:
                raise ValueError("La bande LoRa demandée dépasse le débit des échantillons complexes")
            self.mode = mode
            if reset_filter:
                self.lo, self.hi = MODES[mode][:2]
                if mode == "CW":
                    self.lo, self.hi = self.cw_pitch - 250.0, self.cw_pitch + 250.0
                if mode in LORA_MODES:             # la largeur du réglage choisi, pas celle par défaut
                    half = 0.5 * float(self.lora_config[mode]["bandwidth"])
                    self.lo, self.hi = -half, half
            self._build()

    def set_lora_config(self, mode="LORA", bandwidth=None, spreading_factor=None, cr=None,
                        preamble=None, meshcore=None, also=None):
        """Modifie un preset LoRa ; le recalcul a lieu si ce preset est actif.  `also` : autres SF écoutés en même temps."""
        if mode not in self.lora_config:
            raise ValueError("preset LoRa inconnu : %s" % mode)
        config = dict(self.lora_config[mode])
        values = {"bandwidth": bandwidth, "spreading_factor": spreading_factor,
                  "cr": cr, "preamble": preamble, "meshcore": meshcore, "also": None if also is None else tuple(also)}
        config.update({key: value for key, value in values.items() if value is not None})
        from .lora import LoRaDecoder
        LoRaDecoder(max(float(self.fs_in), float(config["bandwidth"])), **config)
        with self.lock:
            if self.mode == mode and self.fs_in < config["bandwidth"]:
                raise ValueError("La bande LoRa demandée dépasse le débit des échantillons complexes")
            self.lora_config[mode] = config
            if self.mode == mode:
                self.lo, self.hi = -0.5 * float(config["bandwidth"]), 0.5 * float(config["bandwidth"])
                self._build()

    def set_offset(self, offset_hz):
        """Écart entre la fréquence écoutée et la fréquence centrale du récepteur."""
        with self.lock:
            if abs(float(offset_hz) - self.offset) > 1000.0:       # autre station : porteuse et gain sont à mesurer de nouveau
                self.settling = int(0.1 * self.fs2)
                self.agc.acquire()
            self.offset = float(offset_hz)
            self._apply_offset()

    def set_filter(self, lo, hi):
        with self.lock:
            if hi - lo < 50:
                return
            self.lo, self.hi = float(lo), float(hi)
            self._build_channel()

    def set_nb(self, enabled, threshold=None):
        with self.lock:
            self.nb.enabled = bool(enabled)
            if threshold is not None:
                self.nb.threshold = float(threshold)
                self._apply_audio_options()

    def set_bursts(self, enabled):
        """Effacement des bouffées de parasites (alimentations, variateurs, lignes) en AM, BLU et CW."""
        with self.lock:
            self.bursts_enabled = bool(enabled)
            self._apply_audio_options()

    def set_nr(self, enabled, method=None, reduction_db=None):
        with self.lock:
            self.nr_enabled = bool(enabled)
            if method is not None:
                self.nr_method = method if method in SpectralNR.METHODS + ("rnn",) else "lsa"
            if reduction_db is not None:
                self.nr_reduction_db = float(reduction_db)
            self._apply_audio_options()

    def set_anf(self, enabled, keyed=None):
        """Notch automatique des porteuses ; `keyed` : aussi celui du morse qui brouille une voix."""
        with self.lock:
            self.anf_enabled = bool(enabled)
            if keyed is not None:
                self.anf_keyed = bool(keyed)
            self._apply_audio_options()

    def set_digi(self, kind, center=None, reverse=None, shift=None, fmt=None):
        """Décodeur HF : None, "RTTY" (automatique), "RTTY45", "RTTY50", "PSK31", "PSK63" ou "CW" ; `center` = fréquence audio du signal, `shift` = écartement RTTY,
        `fmt` = format Olivia ou Contestia."""
        with self.lock:
            self.digi_kind = kind
            if center is not None:
                self.digi_center = float(center)
            if reverse is not None:
                self.digi_reverse = bool(reverse)
            if shift is not None:
                self.digi_shift = float(shift)
            if fmt is not None:
                self.digi_format = str(fmt)
            self._make_digi()

    def set_tetra_voice(self, enabled):
        with self.lock:
            self.tetra_voice_pipeline.set_enabled(enabled)

    def set_tetra_timeslot(self, timeslot):
        with self.lock:
            if self.mode != "TETRA":
                return
            self.tetra_voice_pipeline.set_timeslot(timeslot)
            if self.digi is not None and hasattr(self.digi, "set_timeslot"):
                self.digi.set_timeslot(timeslot)

    def reset_tetra(self):
        with self.lock:
            if self.mode == "TETRA":
                self._build()

    def set_cw_options(self, wpm=None, threshold_db=None):
        """Décodeur CW : vitesse et seuil imposés, ou None pour les laisser automatiques."""
        with self.lock:
            self.cw_wpm, self.cw_threshold_db = wpm, threshold_db
            if self.digi is not None and self.digi_kind == "CW":
                self.digi.set_speed(wpm)
                self.digi.set_threshold_db(threshold_db)

    def digi_audio_center(self):
        """Fréquence audio où le décodeur attend le signal (la note CW en mode CW)."""
        return self.cw_pitch if self.mode == "CW" else self.digi_center

    def set_cw_pitch(self, hz):
        """Hauteur de la note CW (300 à 1200 Hz) ; le filtre CW reste centré sur elle."""
        with self.lock:
            hz = float(min(max(hz, 300.0), 1200.0))
            if self.mode == "CW":
                half = (self.hi - self.lo) / 2
                self.lo, self.hi = hz - half, hz + half
            self.cw_pitch = hz
            if self.mode == "CW":
                self._build_channel()
                self._apply_offset()
                self._make_digi()
            self._apply_shaping()

    def set_clean_side(self, enabled):
        """AM : garder, pour chaque fréquence, la bande latérale la moins parasitée (fait la détection synchrone elle-même)."""
        with self.lock:
            self.clean_side = bool(enabled)

    def set_am_sync(self, enabled, anti_fading=None):
        with self.lock:
            self.am_sync = bool(enabled)
            if anti_fading is not None:
                self.anti_fading = bool(anti_fading)

    def set_filter_shape(self, window=None, order=None):
        """Fenêtre et nombre de coefficients du filtre de canal (None = choix automatique)."""
        with self.lock:
            self.filter_window = window
            self.filter_order = None if not order else int(min(max(order, 11), 3001)) | 1
            self._build_channel()

    def set_binaural(self, enabled):
        with self.lock:
            self.binaural = bool(enabled)

    DIGI_BUDGET = 1.5          # un décodeur qui prend durablement plus de 1,5 fois le temps réel est arrêté
    DIGI_WINDOW_S = 10.0       # durée de signal sur laquelle cette charge est mesurée

    def _feed_digi(self, x, fs):
        """Donne un bloc au décodeur en protégeant le son : une erreur ou une lenteur du décodeur l'arrête,
        lui seul, avec un message ; la réception continue.  (Le mode TETRA garde son appel direct.)"""
        d = self.digi
        if d is None:
            return
        t = time.perf_counter()
        try:
            d.process(x)
        except Exception as e:
            self._stop_digi("erreur interne (%s : %s)" % (type(e).__name__, e))
            return
        self._digi_cpu += time.perf_counter() - t
        self._digi_span += len(x) / fs
        if self._digi_span >= self.DIGI_WINDOW_S:
            if self._digi_cpu > self.DIGI_BUDGET * self._digi_span:
                self._stop_digi("trop lent pour cet ordinateur (%.0f %% du temps réel)" % (100 * self._digi_cpu / self._digi_span))
            self._digi_cpu = self._digi_span = 0.0

    def _stop_digi(self, why):
        name = self.mode if self.mode in IQ_ANALYSIS_MODES else self.digi_kind
        self.digi = None
        self.digi_error = "Décodeur %s arrêté : %s. Le son continue ; resélectionner le décodeur pour le relancer." % (name, why)
        self.digi_text.append("\n[%s]\n" % self.digi_error)

    def _make_digi(self):
        self.digi = None
        self.digi_error = ""
        if self.mode == "TETRA":
            self.tetra_control = TetraControlDecoder()
        self._digi_cpu = self._digi_span = 0.0
        ext = self.external_digi
        if ext is not None and (self.mode == "VDL2" if ext.kind == "VDL2" and self.mode in IQ_ANALYSIS_MODES else
                                ext.kind == self.digi_kind and self.mode not in IQ_ANALYSIS_MODES):
            self.digi = ext              # banc de canaux (AIS, ACARS...) : il travaille sur le flux I/Q, quel que soit le mode
            return
        wanted = ("NFM",) if self.digi_kind in ("APRS1200", "DMR", "DSTAR", "C4FM", "AIS", "M17") else ("USB", "LSB", "CW")
        if self.digi_kind == "ACARS":                         # ACARS : en modulation d'amplitude
            wanted = ("AM",)
        if self.digi_kind == "HFDL":                          # HFDL : en bande latérale supérieure seulement
            wanted = ("USB",)
        if self.digi_kind in ("METEO433", "SONDE", "VDL2"):   # ne se servent pas du son : quel que soit le mode, ils disent où s'accorder
            wanted = (self.mode,)
        if self.digi_kind == "SSTV":                          # la SSTV existe aussi en FM (station spatiale, relais)
            wanted += ("NFM",)
        if self.mode in IQ_ANALYSIS_MODES:
            if self.mode == "TETRA":
                self.digi = TetraDecoder(self.fs1, self.digi_text.append)
                self.digi.voice_pipeline = self.tetra_voice_pipeline
            elif self.mode in LORA_MODES:
                from .lora import LoRaDecoder
                config = dict(self.lora_config[self.mode])
                self.digi = LoRaDecoder(self.fs1, emit=self.digi_text.append, **config)
            elif self.mode == "VDL2":                         # le travail se fait sur toute la bande (gui._bank_sync) ; ici, il dit où s'accorder
                self.digi = make_decoder("VDL2", self.fs1, 0.0, self.digi_text.append)
            else:                                             # ADS-B 978 : ébauche
                self.digi = DraftDecoder(self.mode, self.digi_text.append)
        elif self.digi_kind in DRAFTS:                        # ébauche du menu : quel que soit le mode, elle dit ce qu'elle est
            self.digi = DraftDecoder(self.digi_kind, self.digi_text.append)
        elif self.digi_kind and self.mode in wanted:
            # en RTTY la fréquence de repos (mark) est la plus haute à l'antenne : en BLI elle devient la plus basse.
            # Le décodeur trouve le sens tout seul ; ceci lui sert à dire s'il est inversé.
            mark_high = (self.mode != "LSB") != self.digi_reverse
            fs = self.fs1 if self.digi_kind in ("AIS", "M17") else self.fs2
            self.digi = make_decoder(self.digi_kind, fs, self.digi_audio_center(),
                                     self.digi_text.append, mark_high, shift=self.digi_shift, fmt=self.digi_format)
            if self.digi is not None and self.digi_kind == "M17":
                self.digi.input_scale = 800.0
            if self.digi is not None and self.digi_kind == "CW":
                self.digi.set_speed(self.cw_wpm)
                self.digi.set_threshold_db(self.cw_threshold_db)

    def set_pocsag(self, enabled):
        with self.lock:
            self.pocsag_enabled = bool(enabled)

    def set_raw_output(self, enabled):
        with self.lock:
            if bool(enabled) != self.raw_output:
                self.raw_output = bool(enabled)
                self._build()

    def set_audio_fx(self, notches=None, bass_db=None, treble_db=None):
        with self.lock:
            if notches is not None:
                self.notches = list(notches)
            if bass_db is not None:
                self.bass_db = float(bass_db)
            if treble_db is not None:
                self.treble_db = float(treble_db)
            self._apply_audio_options()

    def set_agc(self, enabled, speed=None):
        """AGC en service ou non ; `speed` : "fast" (morse), "medium" ou "slow" (voix)."""
        with self.lock:
            self.agc_enabled = bool(enabled)
            if speed is not None:
                self.agc_speed = speed if speed in AGC.SPEEDS else "medium"
                self.agc.set_speed(self.agc_speed)
            self.agc.enabled = self.agc_enabled and self.mode not in ("NFM", "WFM")

    def set_agc_quiet(self, db):
        """Seuil de l'AGC : de combien de dB le bruit de la bande, seul, reste sous le niveau d'une station.  0 : pas de seuil."""
        with self.lock:
            self.agc_quiet_db = float(max(db, 0.0))

    # Crête soutenue du bruit à l'entrée de l'AGC, pour un bruit de 1 par hertz et un filtre de 1 Hz (mesuré, mode par mode)
    NOISE_PEAK, NOISE_PEAK_AM = 3.4, 1.5

    def _agc_threshold(self):
        """Gain au-delà duquel l'AGC ne ferait plus qu'amplifier le bruit de la bande."""
        d = self.floor.density
        if self.agc_quiet_db <= 0 or d is None or d <= 0:
            self.agc.ceiling = np.inf
            return
        peak = (self.NOISE_PEAK_AM if self.mode == "AM" else self.NOISE_PEAK) * np.sqrt(d * max(self.hi - self.lo, 50.0))
        self.agc.ceiling = self.agc.target * 10 ** (-self.agc_quiet_db / 20.0) / peak

    def set_contour(self, enabled, freq=1500.0, gain_db=0.0, width_hz=800.0):
        with self.lock:
            self.contour_cfg = (bool(enabled), float(freq), float(gain_db), float(width_hz))
            self._apply_shaping()

    def set_apf(self, enabled, width_hz=100.0, gain_db=12.0):
        """Pic audio du mode CW, centré sur la note CW."""
        with self.lock:
            self.apf_cfg = (bool(enabled), float(width_hz), float(gain_db))
            self._apply_shaping()

    def set_deep_notch(self, enabled, freq=1000.0, q=30.0):
        with self.lock:
            self.deep_notch_cfg = (bool(enabled), float(freq), float(q))
            self._apply_shaping()

    def _apply_shaping(self):
        """Contour, APF et notch manuel : les réglages de l'auditeur, remis en place à chaque changement de mode."""
        on, width, gain = self.apf_cfg
        self.contour.configure(*self.contour_cfg)
        self.apf.configure(on, self.cw_pitch, width, gain)
        self.deep_notch.configure(*self.deep_notch_cfg)

    # -------------------------------------------------------- construction
    def _build(self):
        wide = self.mode == "WFM"
        tetra = self.mode in IQ_ANALYSIS_MODES      # tout mode d'analyse I/Q seule
        lora = self.mode in LORA_MODES
        lora_target = max(300e3, 2 * self.lora_config[self.mode]["bandwidth"]) if lora else 300e3
        target = 250e3 if wide else (lora_target if lora else (90e3 if tetra else 50e3))
        self.M1 = max(int(self.fs_in // target), 1)
        self.fs1 = self.fs_in / self.M1
        if self.M1 >= 2:
            if wide:
                ddc_cutoff = 100e3
            elif lora:
                bandwidth = self.lora_config[self.mode]["bandwidth"]
                ddc_cutoff = min(0.45 * self.fs1, max(0.6 * bandwidth, 0.3 * self.fs1))
            elif tetra:
                ddc_cutoff = min(13e3, 0.3 * self.fs1)
            else:
                ddc_cutoff = min(8e3, 0.3 * self.fs1)
            self.ddc = PolyDDC(self.fs_in, self.M1, ddc_cutoff)
        else:
            self.ddc = Mixer(self.fs_in)
        raw = self.raw_output and self.mode == "NFM"
        self.M2 = max(int(round(self.fs1 / (50e3 if wide else (25e3 if raw else 12.5e3)))), 1)
        if tetra:
            self.M2 = 1
        self.fs2 = self.fs1 / self.M2                       # débit audio interne
        self.prev = np.zeros(1, dtype=np.complex64)         # dernier échantillon (démodulation FM)
        self.dc = 0.0
        self.settling = int(0.1 * self.fs2)                        # AM : courte mise au silence, le temps de mesurer la porteuse
        self._build_channel()
        self.anf = AutoNotch(self.fs2)
        self.nr = SpectralNR(self.fs2)
        previous_voice = getattr(self, "tetra_voice_pipeline", None)
        previous_enabled = previous_voice.enabled if previous_voice is not None else False
        previous_timeslot = previous_voice.timeslot if previous_voice is not None else 0
        if self.digi is not None:
            previous_timeslot = getattr(self.digi, "timeslot_filter", previous_timeslot)
        if previous_voice is not None:
            previous_voice.close()
        self.tetra_voice_pipeline = TetraVoicePipeline()
        self.tetra_voice_pipeline.set_enabled(previous_enabled)
        self.tetra_voice_pipeline.set_timeslot(previous_timeslot)
        self.tetra_voice = self.tetra_voice_pipeline.voice
        self.tetra_voice_resampler = LinearResampler(8000, self.audio_rate)
        self.agc = AGC(self.fs2, speed=self.agc_speed)
        self.resampler = LinearResampler(self.fs2, self.audio_rate)
        self.resampler_r = LinearResampler(self.fs2, self.audio_rate)      # voie droite (FM stéréo)
        self.is_stereo, self.ctcss_hz = False, None
        self.rds = RDSDecoder(self.fs1) if wide else None
        self.pilot = StereoPilot(self.fs1) if wide else None
        self.tones = ToneDetector(self.fs2) if self.mode == "NFM" else None
        self.dcs = DCSDetector(self.fs2) if self.mode == "NFM" else None
        self.pocsag = Pocsag(self.fs2, self.pocsag_messages.append) if self.mode == "NFM" else None
        self.dcs_label = None
        self.fx = AudioFX(self.fs2, sharp=not wide)
        self.fx_r = AudioFX(self.fs2, sharp=False)
        self.contour = Contour(self.fs2)
        self.apf = APF(self.fs2)
        self.deep_notch = DeepNotch(self.fs2)
        self._apply_shaping()
        self._make_digi()
        if tetra and previous_voice is not None and hasattr(self.digi, "set_timeslot"):
            self.digi.set_timeslot(previous_timeslot)
        self._apply_offset()
        self._apply_audio_options()
        self.set_agc(self.agc_enabled)

    def _build_channel(self):
        m, fs1, fs2 = self.mode, self.fs1, self.fs2
        trans = MODES[m][2]
        self.bursts = None
        self.floor = NoiseFloor(fs1, min(self.lo, self.hi), max(self.lo, self.hi))
        self.deemph = None
        if m in ("TETRA", "LORA_MESH", "LORA_APRS"):
            self.chan = self.post = None
            return
        if m == "WFM":
            self.chan = None                                 # le filtre du DDC suffit
            pass_hz = 15e3
            ntaps = taps_for_transition(fs1, (fs2 - pass_hz) - pass_hz) if self.M2 > 1 else 63
            taps = lowpass_taps(fs2 / 2 if self.M2 > 1 else pass_hz, fs1, ntaps)
            self.post, self.post_s = StreamFIR(taps, self.M2), StreamFIR(taps, self.M2)
            # coupe nette entre l'audio (15 kHz) et le pilote (19 kHz), une fois le débit réduit
            sharp = lowpass_taps(17000.0, fs2, taps_for_transition(fs2, 3500.0)) if fs2 > 40e3 else np.ones(1)
            self.sharp, self.sharp_s = StreamFIR(sharp), StreamFIR(sharp)
            self.deemph, self.deemph_s = StreamFIR(exp_taps(50e-6, fs2)), StreamFIR(exp_taps(50e-6, fs2))
        elif m == "NFM":
            half = min(max(abs(self.lo), abs(self.hi)), 0.45 * fs1)
            self.chan = StreamFIR(lowpass_taps(half, fs1, taps_for_transition(fs1, trans)))
            if self.raw_output:              # bande large et plate jusqu'à ~8 kHz pour les décodeurs numériques
                self.post = StreamFIR(lowpass_taps(0.36 * fs2, fs1, taps_for_transition(fs1, 0.2 * fs2)), self.M2)
            else:
                self.post = StreamFIR(lowpass_taps(3400.0, fs1, taps_for_transition(fs1, 1200.0)), self.M2)
            self.deemph = StreamFIR(exp_taps(530e-6, fs2))
        else:                                                # AM, LSB, USB, CW
            edge = min(max(abs(self.lo), abs(self.hi)) + trans, 0.46 * fs2)
            if self.M2 > 1:
                self.pre = StreamFIR(lowpass_taps(fs2 / 2, fs1,
                                                  taps_for_transition(fs1, max(fs2 - 2 * edge, 500.0))), self.M2)
            else:
                self.pre = None
            self.chan = StreamFIR(self._channel_taps())
            self.post = None
            # anti-fading : une voie par bande latérale, de part et d'autre de la porteuse
            n_sb = taps_for_transition(fs2, 150.0)
            self.sb_up = StreamFIR(bandpass_taps(80.0, max(self.hi, 500.0), fs2, n_sb))
            self.sb_lo = StreamFIR(bandpass_taps(min(self.lo, -500.0), -80.0, fs2, n_sb))
            self.p_up = self.p_lo = 0.0
            self.clean = CleanSideband(fs2)
            if m in ("AM", "LSB", "USB", "CW", "DSB"):
                self.bursts = BurstBlanker(fs1, fs2, min(self.lo, self.hi), max(self.lo, self.hi), self.pre)
                self._apply_bursts()
            # AM synchrone : filtre très étroit qui isole la porteuse, et retard égal pour le signal
            self.carrier = StreamFIR(lowpass_taps(25.0, fs2, taps_for_transition(fs2, 60.0)).astype(np.complex64))
            self.carrier_delay = np.zeros((len(self.carrier.taps) - 1) // 2, dtype=np.complex64)
            self.sync_locked = False

    def _channel_taps(self):
        """Filtre de canal, notchs compris (AM, BLU, CW).

        Les notchs posés sur la cascade sont taillés dans le filtre lui-même : ils agissent avant la démodulation et l'AGC, d'un
        seul côté de la porteuse en AM, et leur nombre ne coûte rien.  Un notch étroit demande un filtre plus long : le son est
        alors retardé de 60 ms au plus."""
        fs2 = self.fs2
        ntaps = self.filter_order or taps_for_transition(fs2, MODES[self.mode][2])
        cut = self._cuts()
        if cut:
            ntaps = max(ntaps, taps_for_transition(fs2, max(0.8 * min(w for _, w in cut), 42.0)))
        taps = bandpass_taps(self.lo, self.hi, fs2, ntaps, window=self.filter_window)
        for f, w in cut:
            lo, hi = max(f - w / 2, self.lo), min(f + w / 2, self.hi)
            taps = taps - bandpass_taps(lo, hi, fs2, ntaps, window=self.filter_window)
        return taps

    def _cuts(self):
        """Notchs qui touchent le filtre actuel, en fréquence de canal ; ceux qui se chevauchent sont réunis."""
        note = self.cw_pitch if self.mode == "CW" else 0.0
        out = []
        for f, w in sorted((f + note, w) for f, w in self.rf_notches):
            if f + w / 2 <= self.lo or f - w / 2 >= self.hi:
                continue
            if out and f - w / 2 < out[-1][1]:
                out[-1][1] = max(out[-1][1], f + w / 2)
            else:
                out.append([f - w / 2, f + w / 2])
        return [((a + b) / 2, b - a) for a, b in out]

    def set_rf_notches(self, notches):
        """Notchs attachés à des fréquences reçues : liste de (écart à la fréquence d'accord en Hz, largeur en Hz)."""
        with self.lock:
            before = self._cuts()
            self.rf_notches = [(float(f), float(w)) for f, w in notches]
            if self.mode in ("AM", "LSB", "USB", "CW", "DSB") and self._cuts() != before:
                self.chan.replace(self._channel_taps())

    def _apply_offset(self):
        shift = self.offset - (self.cw_pitch if self.mode == "CW" else 0.0)
        self.ddc.set_offset(shift)

    def _apply_bursts(self):
        b = self.bursts
        if b is None:
            return
        on = self.bursts_enabled and b.usable
        if on != b.enabled:
            b.reset()
        b.enabled, b.threshold = on, self.nb.threshold

    VOICE_MODES = ("AM", "LSB", "USB", "DSB", "NFM")              # modes où le réseau de neurones a un sens : il n'a appris que la voix
    NEURAL_FIRST_DB = 9.0
    VOICE_LEVEL = 0.056                                           # niveau efficace d'une voix à la sortie de l'AGC

    def _apply_audio_options(self):
        narrow = self.mode != "WFM"
        self._apply_bursts()
        had = self.anf.enabled, self.anf.keyed
        self.anf.enabled = self.anf_enabled and self.mode in ("AM", "LSB", "USB", "DSB", "NFM")
        self.anf.keyed = self.anf_keyed and self.mode in ("AM", "LSB", "USB", "DSB")
        if (self.anf.enabled or self.anf.keyed) and had == (False, False):
            self.anf.reset()
        elif not self.anf.keyed:
            self.anf.forget_keys()
        was = self.nr.enabled
        self.nr.enabled = self.nr_enabled and narrow
        self.nr.method = self.nr_method if self.nr_method in SpectralNR.METHODS else "lsa"
        self.nr.reduction_db = self.nr_reduction_db
        if self.nr.enabled and self.nr_method == "rnn" and self.mode in self.VOICE_MODES and self.audio_rate == NEURAL_FS:
            # Le réseau travaille mieux sur un souffle déjà réduit de moitié (mesuré sur de vraies voix)
            self.nr.reduction_db = min(self.NEURAL_FIRST_DB, self.nr_reduction_db)
            if self.neural is None:
                self.neural = NeuralNR()
            self.neural.reduction_db = self.nr_reduction_db
        else:
            self.neural = None
        if self.nr.enabled and not was:
            self.nr.reset()
        self.fx.configure(self.notches if narrow else (), self.bass_db, self.treble_db)
        self.fx_r.configure((), self.bass_db, self.treble_db)

    # ----------------------------------------------------------- traitement
    def process(self, iq):
        """iq : tableau complex64 au débit fs_in.  Retour : audio float32 à 48 kHz."""
        with self.lock:
            z = self.ddc.process(iq)
            if len(z) == 0:
                return np.zeros(0, dtype=np.float32)
            m = self.mode
            if m in IQ_ANALYSIS_MODES:                       # analyse I/Q seule : pas de son
                self._measure(z)
                if m == "TETRA":
                    self.digi.process(z)
                    self.tetra_voice_pipeline.set_timeslot(getattr(self.digi, "timeslot_filter", 0))
                    take_bursts = getattr(self.digi, "take_bursts", None)
                    if take_bursts is not None:
                        for burst in take_bursts():
                            self.tetra_control.process_burst(burst)
                            self.tetra_voice_pipeline.process_burst(burst)
                    count = int(round(len(z) * 8000.0 / self.fs1))
                    pcm = self.tetra_voice_pipeline.read_audio(count)
                    return self.tetra_voice_resampler.process(pcm)
                else:
                    self._feed_digi(z, self.fs1)
                return self.resampler.process(np.zeros(len(z), dtype=np.float32))
            if self.agc.enabled and self.agc_quiet_db > 0:
                self.floor.update(z)
            bursts = self.bursts if self.bursts is not None and self.bursts.enabled else None
            if bursts is not None:
                z, mark = bursts.mark(z)
                held = len(self.nb.tail)                           # le noise blanker, même arrêté, retarde le signal
            if m != "WFM":
                z = self.nb.process(z)
            if bursts is not None:
                mark = bursts.follow(mark, held, len(z))
                z = bursts.cut(z, mark)
            if m in ("NFM", "WFM"):
                if self.chan is not None:
                    z = self.chan.process(z)
                self._measure(z)
                zz = np.concatenate([self.prev, z])
                if len(z):
                    self.prev = z[-1:]
                dev = 75e3 if m == "WFM" else 5e3
                discriminator = np.angle(zz[1:] * np.conj(zz[:-1])).astype(np.float32) * (self.fs1 / (2 * np.pi))
                a = discriminator / dev
                if m == "WFM":
                    return self._wfm_audio(a)
                if self.digi is not None and self.digi_kind == "M17":
                    self._feed_digi(discriminator, self.fs1)
                if self.digi is not None and self.digi_kind == "AIS":       # trop rapide pour le débit audio
                    self._feed_digi(a, self.fs1)
                a = self.post.process(a)
                self.tones.process(a)
                self.ctcss_hz = self.tones.tone
                self.dcs.process(a)
                self.dcs_label = self.dcs.label()
                if self.pocsag_enabled:
                    self.pocsag.process(a)
                if self.digi is not None and self.digi_kind not in ("AIS", "M17"):       # APRS / packet 1200 bauds
                    self._feed_digi(a, self.fs2)
                if self.raw_output:
                    return self.resampler.process(np.clip(a * self.volume, -1.0, 1.0).astype(np.float32))
                a = self.deemph.process(a)
            else:
                if self.pre is not None:
                    z = self.pre.process(z)
                if bursts is not None:
                    z = bursts.fill(z, mark)
                z = self.chan.process(z)
                self._measure(z)
                if m == "RAW":
                    return self._raw_audio(z)
                if m == "AM":
                    if self.clean_side:
                        a = self._am_clean(z)
                    else:
                        env = self._am_sync(z) if self.am_sync else np.abs(z)
                        if self.settling > 0 and len(env):    # la porteuse vient d'arriver : l'AGC la prendrait pour un son très
                            self.settling -= len(env)         # fort et couperait la voix pendant deux secondes
                            self.dc = float(env[len(env) // 2:].mean())
                            env = np.full(len(env), self.dc)
                        elif len(env):
                            self.dc += 0.1 * (float(env.mean()) - self.dc)
                        a = (env - self.dc).astype(np.float32)
                    if self.digi is not None:                # ACARS
                        self._feed_digi(a, self.fs2)
                else:                                        # BLU / CW : la partie réelle suffit,
                    a = (z.real * 2.0).astype(np.float32)    # le filtre a déjà supprimé l'autre bande
                    if self.digi is not None:
                        self._feed_digi(a, self.fs2)
                    if self.binaural:                        # partie réelle à gauche, partie imaginaire à droite
                        return self._raw_audio(z * 2.0)
            a = self.anf.process(a)
            a = self.nr.process(a)
            a = self.fx.process(a)
            a = self.contour.process(a)
            if self.mode == "CW":
                a = self.apf.process(a)
            a = self.deep_notch.process(a)          # notch profond avant AGC
            if self.level_db < self.squelch_db:
                a = a * 0.0
            self._agc_threshold()
            a = self.agc.process(a)
            if not self.agc.enabled:
                a = a * 0.5
            if self.neural is not None:                          # après l'AGC : le réseau reçoit toujours la voix au même niveau
                a = self.neural.process(self.resampler.process(a.astype(np.float32)), self.VOICE_LEVEL if self.agc.enabled else None)
                return np.clip(a * self.volume, -1.0, 1.0).astype(np.float32)
            a = np.clip(a * self.volume, -1.0, 1.0)
            return self.resampler.process(a.astype(np.float32))

    def _carrier(self, z):
        """Détection synchrone : (signal retardé, porteuse isolée, son amplitude), et verrouillage."""
        c = self.carrier.process(z)
        buf = np.concatenate([self.carrier_delay, z])
        zd = buf[:len(z)]
        self.carrier_delay = buf[len(z):]
        mag = np.abs(c)
        self.sync_locked = bool(len(z)) and float(np.mean(mag)) > 0.25 * float(np.sqrt(np.mean(np.abs(zd) ** 2)) + 1e-30)
        return zd, c, mag

    def _am_clean(self, z):
        """AM, bande latérale la plus propre fréquence par fréquence.  Sans porteuse, c'est l'enveloppe ordinaire."""
        if len(z):
            self.dc += 0.1 * (float(np.abs(z).mean()) - self.dc)       # prêt si l'auditeur revient à la détection ordinaire
        zd, c, mag = self._carrier(z)
        if self.sync_locked:                                       # porteuse ramenée sur l'axe réel, puis retirée
            return self.clean.process(zd * np.conj(c) / (mag + 1e-30) - mag)
        return self.clean.process((np.abs(zd) - self.dc).astype(np.complex64))

    def _am_sync(self, z):
        """Détection synchrone : on multiplie le signal par sa propre porteuse, isolée et « nettoyée ».

        Le détecteur d'enveloppe classique déforme le son quand la porteuse faiblit (évanouissement
        sélectif en ondes courtes) ; la détection synchrone n'utilise que la PHASE de la porteuse et
        reste propre.  Si la porteuse est introuvable, on revient à l'enveloppe.
        """
        zd, c, mag = self._carrier(z)
        if not self.sync_locked:
            self.fade_choice = ""
            return np.abs(zd)
        w = zd * np.conj(c) / (mag + 1e-30)                        # porteuse ramenée sur l'axe réel
        if not self.anti_fading:
            return w.real
        # Anti-fading : l'évanouissement sélectif touche rarement les deux bandes latérales à la fois.
        # Chacune porte tout le message ; on garde la plus forte, ou les deux si elles se valent.
        up, lo = 2.0 * self.sb_up.process(w).real, 2.0 * self.sb_lo.process(w).real
        self.p_up += 0.2 * (float(np.mean(up * up)) - self.p_up)
        self.p_lo += 0.2 * (float(np.mean(lo * lo)) - self.p_lo)
        if self.p_up > 2.0 * self.p_lo:
            self.fade_choice = "haute"
            return up
        if self.p_lo > 2.0 * self.p_up:
            self.fade_choice = "basse"
            return lo
        self.fade_choice = "les deux"
        return 0.5 * (up + lo)

    def _raw_audio(self, z):
        """Mode RAW : le signal I/Q filtré, I à gauche et Q à droite (pour un logiciel externe)."""
        gain = self.volume * (0.0 if self.level_db < self.squelch_db else 1.0)
        if self.agc.enabled:
            self.agc.process(z.real.astype(np.float32))            # sert seulement à faire évoluer le gain
            gain *= self.agc.gain
        z = z * gain
        left = self.resampler.process(np.clip(z.real, -1.0, 1.0).astype(np.float32))
        right = self.resampler_r.process(np.clip(z.imag, -1.0, 1.0).astype(np.float32))
        return np.stack([left, right], axis=1)

    def _wfm_audio(self, mpx):
        """Multiplex FM -> audio 48 kHz, mono (1 colonne) ou stéréo (tableau n x 2)."""
        if self.rds_enabled:
            self.rds.process(mpx)
        carrier = self.pilot.process(mpx)                     # porteuse 38 kHz reconstruite (zéros sans pilote)
        mono = self.deemph.process(self.sharp.process(self.post.process(mpx)))               # G + D
        diff = self.deemph_s.process(self.sharp_s.process(self.post_s.process(mpx * carrier)))  # G - D
        gain = self.volume * 0.5 * (0.0 if self.level_db < self.squelch_db else 1.0)
        self.is_stereo = self.stereo_enabled and self.pilot.locked
        left = self.fx.process(mono + diff if self.is_stereo else mono)
        right = self.fx_r.process(mono - diff if self.is_stereo else mono)
        left = np.clip(left * gain, -1.0, 1.0).astype(np.float32)
        right = np.clip(right * gain, -1.0, 1.0).astype(np.float32)
        out_l, out_r = self.resampler.process(left), self.resampler_r.process(right)
        return np.stack([out_l, out_r], axis=1) if self.is_stereo else out_l

    def rds_info(self):
        with self.lock:
            return self.rds.info() if self.rds is not None else None

    def _measure(self, z):
        if len(z):
            p = float(np.mean(z.real ** 2 + z.imag ** 2))
            self.level_db = 10 * np.log10(p + 1e-20)
