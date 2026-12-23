"""Décodeur FT8 / FT4 : toute la bande audio, plusieurs stations par période.

Rappel des deux modes (protocoles de WSJT-X) :

  FT8 : 79 symboles de 0,16 s (12,64 s), 8 tonalités espacées de 6,25 Hz, périodes de 15 s.
        Trois motifs de synchronisation « Costas » de 7 symboles (positions 0, 36 et 72) ;
        58 symboles de données x 3 bits = 174 bits.
  FT4 : 103 symboles de 0,048 s (4,94 s), 4 tonalités espacées de 20,83 Hz, périodes de 7,5 s.
        Quatre motifs de 4 symboles (positions 0, 33, 66, 99) ; 87 symboles x 2 bits = 174 bits ;
        les 77 bits du message sont de plus brouillés par une suite fixe.

Dans les deux cas : 174 bits -> code correcteur LDPC(174,91) -> 91 bits = 77 bits de message
+ 14 bits de contrôle (CRC-14) -> texte (indicatifs, carré locator, report).

Comment on s'y prend, toutes les 3 secondes, sur les 18 dernières secondes reçues (9,6 s en FT4) :

  1. Spectrogramme : une FFT par quart de symbole, résolution d'une demi-tonalité.
  2. Recherche des motifs de synchronisation à TOUTES les fréquences et à tous les instants
     de départ possibles : chaque pic donne un candidat (fréquence, instant).
  3. Pour chaque candidat : on ramène son petit bout de spectre autour de 0 Hz (32 échantillons
     par symbole), on affine l'instant et la fréquence, puis on mesure l'énergie de chaque
     tonalité pour chaque symbole.
  4. Ces énergies donnent pour chaque bit une vraisemblance « souple » (à quel point le bit
     est sûr), que le décodeur LDPC (propagation de croyance) exploite.
  5. On ne garde que les mots dont le CRC-14 est juste : c'est ce contrôle qui interdit
     d'afficher un message inventé.
  6. Chaque signal décodé est reconstruit et retiré de l'audio, puis on recommence : on
     découvre ainsi les stations plus faibles cachées sous les plus fortes.

Aucune horloge n'est nécessaire : le décodeur fonctionne aussi sur un enregistrement rejoué.

Interface (inchangée) :
    d = FT8Decoder(fs, emit=None, mode="FT8", center=1500.0)
    d.process(audio)      # à chaque bloc audio
    d.on_timer()          # appelé régulièrement par l'interface (ou d.try_decode())
    d.messages            # derniers messages, « TEXTE  -12dB  1234Hz »
    d.decodes             # (texte, dB, Hz, instant de début en s)
    d.wait(), d.flush()   # attendre la fin des calculs ; flush() analyse aussi la fin d'un enregistrement
`center` n'est plus qu'un repère : toute la bande de 100 à 3200 Hz est décodée.

Avec un `emit`, le calcul se fait dans un fil d'exécution à part (l'interface ne se fige
pas) ; sans `emit`, il se fait dans try_decode().  `flush()` termine les calculs en attente.
"""
import collections
import queue
import threading
import time

import numpy as np

from .ft8_crc import add_crc14, check_crc14
from .ft8_ldpc import build_H
from .ft8_unpack import pack_standard, unpack_ft8

try:
    from cpp_dsp.python_wrapper import LDPCDecoder
except ImportError:
    from .ft8_ldpc import LDPCDecoder

FT8_COSTAS = [3, 1, 4, 0, 6, 5, 2]
FT8_SYMBOLS = 79
FT8_SYMBOL_S = 0.16
FT8_TONE_HZ = 6.25
# valeur de 3 bits -> tonalité (code de Gray : deux tonalités voisines ne diffèrent que d'un bit)
GRAY_ENC = [0, 1, 3, 2, 5, 6, 4, 7]
GRAY = [0] * 8
for _v, _t in enumerate(GRAY_ENC):
    GRAY[_t] = _v

FT4_SYMBOLS = 103
FT4_SYMBOL_S = 0.048
FT4_TONE_HZ = 1.0 / FT4_SYMBOL_S
FT4_COSTAS = [[0, 1, 3, 2], [1, 0, 2, 3], [2, 3, 1, 0], [3, 2, 0, 1]]
FT4_GRAY_ENC = [0, 1, 3, 2]
# suite de brouillage des 77 bits du message FT4 (octets 4A 5E 89 B4 B0 8A 79 55 BE 28)
FT4_RVEC = [int(b) for b in "".join(format(x, "08b") for x in
                                    (0x4A, 0x5E, 0x89, 0xB4, 0xB0, 0x8A, 0x79, 0x55, 0xBE, 0x28))[:77]]

SPS = 32                      # échantillons par symbole après retour autour de 0 Hz
HOP_S = 3.0                   # une analyse toutes les 3 s (une trame de 12,64 s tient dans
                               # toujours une fenetre de 18 s : aucun signal n'est rate, et le CPU
                               # est divise par 1,5 par rapport a 2 s)
MAX_CANDIDATES = 160
MAX_PASSES = 6                # passes successives, en retirant à chaque fois les signaux décodés
                               # (la boucle s'arrête dès qu'une passe ne trouve plus rien : 6 ne coûte
                               #  rien au repos, mais décode les empilements de stations faibles)
SYNC_MIN = 1.2                # pic de synchronisation minimal, par rapport au niveau courant de la bande


def _mode_params(name):
    if name == "FT4":
        sync = {0: FT4_COSTAS[0], 33: FT4_COSTAS[1], 66: FT4_COSTAS[2], 99: FT4_COSTAS[3]}
        return dict(name="FT4", nsym=FT4_SYMBOLS, tsym=FT4_SYMBOL_S, ntones=4, bps=2, gray=FT4_GRAY_ENC,
                    sync=sync, slot=7.5, window=9.6, min_sync=8, rvec=np.array(FT4_RVEC, dtype=np.uint8), bt=1.0)
    sync = {0: FT8_COSTAS, 36: FT8_COSTAS, 72: FT8_COSTAS}
    return dict(name="FT8", nsym=FT8_SYMBOLS, tsym=FT8_SYMBOL_S, ntones=8, bps=3, gray=GRAY_ENC,
                sync=sync, slot=15.0, window=18.0, min_sync=7, rvec=None, bt=2.0)


# ---------------------------------------------------------------------------------------------
# Code correcteur LDPC(174,91)
# ---------------------------------------------------------------------------------------------
_GEN = None


def _generator():
    """Matrice (83 x 91) donnant les 83 bits de parité à partir des 91 bits utiles (déduite de H)."""
    global _GEN
    if _GEN is None:
        H = build_H().astype(np.uint8)
        A = np.concatenate([H[:, 91:], H[:, :91]], axis=1)             # [B | A] -> on réduit B à l'identité
        m = A.shape[0]
        for c in range(m):
            p = c + int(np.flatnonzero(A[c:, c])[0])
            if p != c:
                A[[c, p]] = A[[p, c]]
            for r in np.flatnonzero(A[:, c]):
                if r != c:
                    A[r] ^= A[c]
        _GEN = A[:, m:].copy()
    return _GEN


def encode_tones(msg77, mode="FT8"):
    """77 bits de message -> suite des tonalités de la trame (sert aux essais)."""
    p = _mode_params(mode)
    m = np.array(list(msg77)[:77], dtype=np.uint8)
    if p["rvec"] is not None:
        m = m ^ p["rvec"]
    m91 = np.array(add_crc14([int(b) for b in m]), dtype=np.uint8)
    cw = np.concatenate([m91, (_generator() @ m91) % 2])
    bps = p["bps"]
    vals = cw.reshape(-1, bps) @ (1 << np.arange(bps - 1, -1, -1))
    tones = np.zeros(p["nsym"], dtype=np.int64)
    is_sync = np.zeros(p["nsym"], dtype=bool)
    for pos, pat in p["sync"].items():
        tones[pos:pos + len(pat)] = pat
        is_sync[pos:pos + len(pat)] = True
    tones[~is_sync] = np.array(p["gray"])[vals]
    return tones


def synth(tones, fs, f0, mode="FT8", gfsk=True):
    """Signal audio d'une suite de tonalités, la plus basse à f0 (sert aux essais)."""
    p = _mode_params(mode)
    return np.sin(_phase(tones, fs, f0, p["tsym"], p["bt"] if gfsk else None))


# ---------------------------------------------------------------------------------------------
# Décodeur
# ---------------------------------------------------------------------------------------------
class FT8Decoder:
    AP_MAX = 40                   # hypothèse « CQ » : essayée sur au plus 40 signaux non lus par fenêtre (les plus nets)
    AP_ITERS = 100
    AP_ERRORS = 36                # ... et rejetée si elle change plus de 36 bits reçus sur 174

    def __init__(self, fs, emit=None, mode="FT8", center=1500.0, threaded=None, params=None, downsps=SPS):
        self.fs_in = float(fs)
        # Decimation d'entree : FT8/FT4 tient dans 100..3200 Hz, ~12 kHz suffisent (comme WSJT-X) :
        # divise par ~4 la RAM et le CPU de toutes les FFT / soustractions internes.
        self._decim = max(1, int(round(self.fs_in / 12000.0)))
        self.fs = self.fs_in / self._decim
        if self._decim > 1:
            from .filters import StreamFIR, lowpass_taps
            cut = min(4500.0, 0.49 * self.fs)
            ntaps = int(min(511, max(63, np.ceil(6 * self.fs_in / 1200.0)))) | 1
            self._decim_fir = StreamFIR(lowpass_taps(cut, self.fs_in, ntaps))
        else:
            self._decim_fir = None
        self.emit = emit
        self.mode = "FT4" if mode == "FT4" else "FT8"
        self.center = float(center)
        p = self.p = _mode_params(self.mode) if params is None else params
        self.sps = int(downsps)
        self.nsym, self.tsym, self.ntones, self.bps = p["nsym"], p["tsym"], p["ntones"], p["bps"]
        self.tone = 1.0 / self.tsym
        self.period = self.nsym * self.tsym
        self.slot_s = p["slot"]
        self.window_s = p["window"]
        self.costas = FT4_COSTAS if self.mode == "FT4" else FT8_COSTAS

        # découpage de l'audio
        self.n_win = int(round(p["window"] * self.fs))                 # fenêtre d'analyse (une période et un peu plus)
        self.hop = int(round(HOP_S * self.fs))
        self.nsps = int(round(self.tsym * self.fs))                    # échantillons par symbole
        self.nfft = 2 * self.nsps                                      # cases d'une demi-tonalité
        self.bin_hz = self.fs / self.nfft
        self.step = self.tsym * self.fs / 4.0                          # un quart de symbole
        self.nframes = int((self.n_win - self.nsps) // self.step) + 1
        self.frame_idx = (np.round(np.arange(self.nframes) * self.step).astype(np.int64)[:, None]
                          + np.arange(self.nsps)[None, :])
        self.nstarts = self.nframes - 4 * (self.nsym - 1)              # instants de départ possibles
        self.f_lo = 100.0
        self.f_hi = min(3200.0, self.fs / 2 - (self.ntones + 1) * self.tone)
        self.i_lo = int(np.ceil(self.f_lo / self.bin_hz))
        self.i_hi = int(np.floor(self.f_hi / self.bin_hz))

        # signal ramené autour de 0 Hz : nombre d'échantillons par symbole du mode
        self.fs_d = self.sps / self.tsym
        self.n_d = int(round(p["window"] * self.fs_d))
        self.df = self.fs / self.n_win                                 # pas de la grande FFT
        self.q_lo = -int(round(1.5 * self.tone / self.df))
        self.q_hi = int(round((self.ntones + 0.5) * self.tone / self.df))
        nt = int(round(self.tone / self.df))
        taper = np.ones(self.q_hi - self.q_lo + 1)
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(nt) + 0.5) / nt)
        taper[:nt], taper[-nt:] = ramp, ramp[::-1]
        self.taper = taper

        # symboles de synchronisation et de données
        pos, tones = [], []
        for start, pat in sorted(p["sync"].items()):
            pos += list(range(start, start + len(pat)))
            tones += list(pat)
        self.sync_pos = np.array(pos)
        self.sync_tone = np.array(tones)
        self.data_pos = np.array([k for k in range(self.nsym) if k not in set(pos)])
        n = self._n = np.arange(self.sps)
        self.sync_ref = np.exp(-2j * np.pi * self.sync_tone[:, None] * n[None, :] / self.sps)
        self.sym_idx = np.arange(self.nsym)[:, None] * self.sps + n[None, :]
        vals = np.arange(1 << self.bps)
        self.gray = np.array(p["gray"])
        self.bit_sets = [((vals >> (self.bps - 1 - b)) & 1).astype(bool) for b in range(self.bps)]
        self.ldpc = LDPCDecoder()
        # bits communs à tous les appels généraux « CQ indicatif carré » : les 29 premiers et les 3 derniers
        cq = np.array(pack_standard("CQ", "F1ABC", grid="JN18"), dtype=np.uint8)
        if p["rvec"] is not None:
            cq = cq ^ np.asarray(p["rvec"], dtype=np.uint8)
        self._cq_pos = np.concatenate([np.arange(29), np.arange(74, 77)])
        self._cq_val = cq[self._cq_pos]

        # état
        self.clean = np.zeros(0, dtype=np.float32)   # copie de buf ou les signaux deja decodes sont retires UNE FOIS
        self._lock = threading.Lock()                 # protege buf/clean entre le fil audio et le fil de calcul
        self.samples_received = 0
        self._due = self.n_win                                         # prochaine analyse (en échantillons reçus)
        self.threaded = (emit is not None) if threaded is None else bool(threaded)
        self._jobs = queue.Queue()
        self._thread = None
        self._outbox = collections.deque(maxlen=200)
        self._last_emit_at = {}
        self._known = []                                               # signaux déjà décodés : (début absolu en s, Hz, tonalités, texte)
        self._slot = None                                              # numéro de la période en cours d'affichage
        self._slot_origin = None                                       # début (en s) d'une période, d'après le premier signal
        self.separators = True                                         # une ligne de séparation entre deux périodes
        self.messages = []
        self.decodes = collections.deque(maxlen=200)                   # (texte, dB, Hz, instant de début en s)
        self.last_snr = -99
        self.activity = False
        self.history = collections.deque(maxlen=200)
        self.last_pass_s = 0.0
        self.last_candidates = 0
        self.passes = 0
        self.dropped = 0                                               # analyses perdues (file pleine : CPU trop lent)
        self.last_error = None                                         # derniere exception du fil de calcul (diagnostic)
        self._cpp_demo = None
        if _ft8_decoder_cpp is not None:
            self._cpp_demo = _ft8_decoder_cpp.FT8Demodulator(self.fs, self.mode, self._cq_pos, self._cq_val)

    # ---------------------------------------------------------------- arrivée de l'audio
    def process(self, audio):
        if audio is None or len(audio) == 0:
            return
        y = np.asarray(audio, dtype=np.float32).ravel()
        if self._decim_fir is not None:
            y = self._decim_fir.process(y)[::self._decim]     # anti-repliement + decimation (~12 kHz)
        self.history.append(20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-8))
        for a in range(0, len(y), self.hop):
            part = y[a:a + self.hop]
            with self._lock:
                self.clean = np.concatenate([self.clean, part])[-(self.n_win + self.hop):]
                self.samples_received += len(part)
                while self.samples_received >= self._due:
                    if len(self.clean) - (self.samples_received - self._due) >= self.n_win:
                        self._submit(int(self._due), self._due / self.fs)   # fenetre reperee par son echantillon de fin absolu
                    self._due += self.hop

    def _submit(self, abs_end, t_end):
        while self._jobs.qsize() >= 6:                                 # en retard : on laisse tomber le plus ancien (compté)
            try:
                self._jobs.get_nowait()
                self._jobs.task_done()
                self.dropped += 1
            except queue.Empty:
                break
        self._jobs.put((abs_end, t_end))
        if self.threaded and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self._worker, name="ft8", daemon=True)
            self._thread.start()

    def _worker(self):
        while True:
            try:
                abs_end, t_end = self._jobs.get(timeout=30.0)
            except queue.Empty:
                return
            try:
                self._run(abs_end, t_end)
            except Exception as exc:
                self.last_error = repr(exc)
            finally:
                self._jobs.task_done()

    def _drain(self):
        while True:
            try:
                abs_end, t_end = self._jobs.get_nowait()
            except queue.Empty:
                return
            try:
                self._run(abs_end, t_end)
            finally:
                self._jobs.task_done()

    def flush(self):
        """Analyse aussi la fin d'un enregistrement (complétée par du silence) et attend la fin des calculs."""
        if self.samples_received > 0:
            missing = self._due - self.samples_received
            if 0 < missing < self.n_win and self.samples_received >= int(self.period * self.fs):
                self.process(np.zeros(missing * self._decim, dtype=np.float32))   # process() attend du fs_in
        self.wait()
        return list(self.messages)

    def wait(self):
        """Attend la fin des analyses en cours (utile quand on rejoue un fichier plus vite que le temps réel)."""
        if self.threaded and self._thread is not None and self._thread.is_alive():
            self._jobs.join()
        else:
            self._drain()

    def try_decode(self):
        """Compatibilité : lance les analyses en attente (mode sans fil d'exécution) et rend un message nouveau, ou None."""
        if not self.threaded:
            self._drain()
        return self._outbox.popleft() if self._outbox else None

    def on_timer(self):
        self.try_decode()

    def status(self):
        secs = self.samples_received / self.fs if self.fs else 0
        if secs < self.window_s:
            return "%s : écoute, première analyse dans %.0f s" % (self.mode, self.window_s - secs)
        msg = "%s : %d message(s) | %d candidat(s) | analyse en %.2f s" % (
            self.mode, len(self.messages), self.last_candidates, self.last_pass_s)
        if self.dropped:
            msg += " | %d analyse(s) PERDUES (CPU trop lent)" % self.dropped
        return msg

    # ---------------------------------------------------------------- une analyse
    def _run(self, abs_end, t_end):
        t0 = time.perf_counter()
        with self._lock:
            end = len(self.clean) - (self.samples_received - abs_end)
            if end < self.n_win:                                     # fenetre deja sortie du tampon : on la laisse tomber (compté)
                self.dropped += 1
                return
            x = self.clean[end - self.n_win:end].copy()
        w0 = t_end - self.window_s                                     # instant du début de la fenêtre
        self._known = [k for k in self._known if k[0] + self.period > w0]
        # complete dans clean la soustraction des signaux dont le bout droit vient d'arriver
        for k in self._known:
            if k[4] < k[0] + self.period and k[4] < t_end:
                ref = self._make_ref(k[2], k[1])                     # calcul couteux HORS du verrou
                with self._lock:
                    base = (self.samples_received - len(self.clean)) / self.fs
                    self._subtract(self.clean, k[2], k[1], k[0], base=base, ref=ref,
                                   frm=k[4], to=min(k[0] + self.period, t_end))
                k[4] = min(k[0] + self.period, t_end)
        seen = {k[3] for k in self._known if k[0] >= w0 - 0.5}
        found = self.analyse(x, seen)
        self.passes += 1
        self.activity = bool(found)
        for text, snr, freq, dt, tones in found:
            start = w0 + dt
            if not any(abs(k[0] - start) < 0.5 and abs(k[1] - freq) < 3.0 for k in self._known):
                ref = self._make_ref(tones, freq)                     # calcul couteux HORS du verrou
                with self._lock:                                     # retire le signal de clean UNE FOIS pour toutes les fenetres
                    base = (self.samples_received - len(self.clean)) / self.fs
                    self._subtract(self.clean, tones, freq, start, base=base, ref=ref,
                                   to=min(start + self.period, t_end))
                self._known.append([start, freq, tones, text, min(start + self.period, t_end)])
            else:
                for k in self._known:
                    if abs(k[0] - start) < 0.5 and abs(k[1] - freq) < 3.0:
                        k[4] = max(k[4], min(start + self.period, t_end))
            last = self._last_emit_at.get(text)
            if last is not None and abs(start - last) < 0.8 * self.slot_s:
                continue                                               # déjà vu dans cette période
            self._last_emit_at[text] = start
            self.last_snr = snr
            if self._slot_origin is None:                              # les émissions débutent toutes au même moment de la période
                self._slot_origin = start - 0.5 * self.slot_s
            slot = int((start - self._slot_origin) // self.slot_s)
            if self.separators and self._slot is not None and slot > self._slot:
                sep = "──────── période suivante ────────"
                self._outbox.append(sep)
                if self.emit:
                    self.emit(sep + "\n")
            self._slot = slot if self._slot is None else max(self._slot, slot)
            line = "%s  %+03ddB  %4.0fHz" % (text, snr, freq)
            self.decodes.append((text, snr, freq, start))
            self.messages.append(line)
            if len(self.messages) > 60:
                del self.messages[:-40]
            self._outbox.append(line)
            if self.emit:
                self.emit(line + "\n")
        if len(self._last_emit_at) > 400:
            limit = t_end - 4 * self.slot_s
            self._last_emit_at = {k: v for k, v in self._last_emit_at.items() if v > limit}
        self.last_pass_s = time.perf_counter() - t0

    def analyse(self, x, seen=()):
        """Une fenêtre d'audio -> liste de (texte, dB dans 2500 Hz, fréquence en Hz, début en s, tonalités).

        Plusieurs passes : les signaux décodés sont reconstruits puis RETIRÉS de l'audio, ce qui
        découvre les stations plus faibles qu'ils masquaient.  `seen` donne les textes déjà
        décodés (leurs signaux sont déjà retirés du tampon `clean`, une seule fois)."""
        x = np.array(x, dtype=np.float32)          # float32 suffit (audio 16 bits) et divise ~2x le CPU
        x -= x.mean()
        if not np.any(x):
            return []
        out = []
        seen = set(seen)          # `seen` = textes deja decodes (les signaux eux-memes sont deja retires de `clean`)
        self.last_candidates = 0
        for npass in range(MAX_PASSES):
            found = self._one_pass(x, seen)
            if not found:
                break
            out += found
            if npass < MAX_PASSES - 1:
                for text, snr, freq, start, tones in found:
                    self._subtract(x, tones, freq, start)
        out.sort(key=lambda r: r[2])
        return out

    def _one_pass(self, x, seen):
        if self._cpp_demo is not None:
            results = self._cpp_demo.one_pass(np.asarray(x, dtype=np.float32))
            self.last_candidates += self._cpp_demo.candidates
            out = []
            for result in results:
                bits = result["bits"]
                if not bits[:77].any():
                    continue
                m77 = bits[:77] ^ self.p["rvec"] if self.p["rvec"] is not None else bits[:77]
                text = unpack_ft8([int(v) for v in m77])
                if not text or text in seen:
                    continue
                if result["guessed"] and not _plain_cq(text):
                    continue
                seen.add(text)
                out.append((text, result["snr"], result["frequency"], result["start"], result["tones"]))
            return out
        cands = self._candidates(x)
        self.last_candidates += len(cands)
        if not cands:
            return []
        X = np.fft.rfft(x)
        band = np.abs(X[int(300 / self.df):int(min(2700.0, self.fs / 2 - 100) / self.df)]) ** 2
        noise_x = np.percentile(band, 25) / 0.2877 + 1e-30             # puissance moyenne du bruit par case
        noise_sym = self.sps * noise_x / self.n_d                           # ... et par case de symbole
        metrics, info = [], []
        for f0, j0 in cands:
            r = self._demodulate(X, f0, j0)
            if r is None:
                continue
            for llr in self._bit_metrics(r[0]):
                metrics.append(llr)
                info.append(r)
        if not metrics:
            return []
        metrics = np.array(metrics)
        ok, bits = self.ldpc.decode(metrics, iters=100)             # 100 tours : mesuré sur WAV réel, +6 décodages vs 30
        guessed = self._guess_cq(metrics, info, ok, bits)
        out = []
        for k in np.flatnonzero(ok):
            b = bits[k]
            if not b[:77].any():
                continue
            if not check_crc14([int(v) for v in b[:91]]):
                continue
            m77 = b[:77] ^ self.p["rvec"] if self.p["rvec"] is not None else b[:77]
            text = unpack_ft8([int(v) for v in m77])
            if not text or text in seen:
                continue
            if guessed[k] and not _plain_cq(text):
                continue
            seen.add(text)
            cs, freq, start = info[k]
            tones = self._tones_of(b)
            # bruit mesuré AUTOUR du signal : aux bords du filtre du récepteur le bruit est plus faible
            # qu'au milieu de la bande, et le rapport signal/bruit serait sinon sous-estimé
            a, z = int(max(freq - 200.0, 0.0) / self.df), int(min(freq + 250.0, self.fs / 2) / self.df)
            local = np.percentile(np.abs(X[a:z]) ** 2, 25) / 0.2877 + 1e-30 if z - a > 100 else noise_x
            out.append((text, self._snr(cs, tones, self.sps * min(local, noise_x) / self.n_d), freq, start, tones))
        return out

    def _guess_cq(self, metrics, info, ok, bits):
        """Seconde chance pour les signaux que la correction d'erreurs n'a pas pu lire : on suppose que le
        message est un appel général « CQ indicatif carré ».

        Un appel général commence toujours par les mêmes 29 bits et finit par les mêmes 3 bits (type de
        message).  En les tenant pour acquis, il reste 32 bits de moins à deviner, ce qui gagne environ
        1 à 2 dB sur ces messages : c'est le « décodage a priori » de WSJT-X, réduit ici à l'hypothèse qui
        sert à un écouteur.  Garde-fous : le contrôle CRC, un message qui se lit bien « CQ indicatif carré »,
        et pas plus de AP_ERRORS bits changés par rapport à ce qui a été reçu.  `ok` et `bits` sont complétés
        sur place ; retourne, pour chaque mesure, si elle a été lue grâce à l'hypothèse."""
        guessed = np.zeros(len(ok), dtype=bool)
        if not self.AP_MAX:
            return guessed
        read = {id(info[k]) for k in np.flatnonzero(ok)}             # candidats lus sans aide (par l'une des deux mesures)
        todo, cands = [], []
        for k in range(len(ok)):
            c = id(info[k])
            if c in read:
                continue
            if c not in cands:
                if len(cands) >= self.AP_MAX:
                    break
                cands.append(c)
            todo.append(k)
        if not todo:
            return guessed
        llr = metrics[todo].copy()
        llr[:, self._cq_pos] = np.where(self._cq_val > 0, 30.0, -30.0)[None, :]
        ok2, bits2 = self.ldpc.decode(llr, iters=self.AP_ITERS)
        for n in np.flatnonzero(ok2):
            k = todo[n]
            if int(((metrics[k] > 0) != (bits2[n] > 0)).sum()) > self.AP_ERRORS:
                continue                                             # trop loin de ce qui a été reçu : ce serait une invention
            ok[k], bits[k], guessed[k] = True, bits2[n], True
        return guessed

    # ---------------------------------------------------------------- 1 et 2 : candidats
    def _candidates(self, x):
        spec = np.fft.rfft(x[self.frame_idx], n=self.nfft, axis=1)   # float32 -> FFT ~2x plus rapide
        P = (spec.real ** 2 + spec.imag ** 2).astype(np.float64)[:, :self.i_hi + 2 * self.ntones + 1]
        ni = self.i_hi - self.i_lo + 1
        nj = self.nstarts
        if ni <= 0 or nj <= 0:
            return []
        band = np.zeros((self.nframes, ni))
        for m in range(self.ntones):
            band += P[:, self.i_lo + 2 * m:self.i_lo + 2 * m + ni]
        T = np.zeros((nj, ni))
        T0 = np.zeros((nj, ni))
        for pos, tone in zip(self.sync_pos, self.sync_tone):
            T += P[4 * pos:4 * pos + nj, self.i_lo + 2 * tone:self.i_lo + 2 * tone + ni]
            T0 += band[4 * pos:4 * pos + nj]
        sync = T / ((T0 - T) / (self.ntones - 1) + 1e-30)
        jbest = np.argmax(sync, axis=0)
        red = sync[jbest, np.arange(ni)]
        red = red / (np.percentile(red, 40) + 1e-30)
        peak = red >= getattr(self, "sync_min", SYNC_MIN)
        peak[1:] &= red[1:] >= red[:-1]
        peak[:-1] &= red[:-1] > red[1:]
        order = np.flatnonzero(peak)
        order = order[np.argsort(-red[order])][:getattr(self, "max_candidates", MAX_CANDIDATES)]
        return [((self.i_lo + i) * self.bin_hz, int(jbest[i])) for i in order]

    # ---------------------------------------------------------------- 3 : un candidat
    def _sync_power(self, z, starts, deltas=0.0):
        """Énergie retrouvée sur les symboles de synchronisation, pour chaque instant de départ
        `starts` (en échantillons) et chaque décalage de fréquence `deltas` (en tonalités).
        Retourne un tableau (instants, décalages)."""
        starts = np.atleast_1d(starts)
        deltas = np.atleast_1d(np.asarray(deltas, dtype=np.float64))
        idx = starts[:, None, None] + self.sync_pos[None, :, None] * self.sps + self._n[None, None, :]
        good = (idx >= 0) & (idx < len(z))
        seg = np.where(good, z[np.clip(idx, 0, len(z) - 1)], 0.0) * self.sync_ref[None, :, :]
        rot = np.exp(-2j * np.pi * deltas[:, None] * self._n[None, :] / self.sps)
        c = seg @ rot.T                                                # (instants, symboles, décalages)
        return (c.real ** 2 + c.imag ** 2).sum(axis=1)

    def _demodulate(self, X, f0, j0):
        k0 = int(round(f0 / self.df))
        if k0 + self.q_lo < 0 or k0 + self.q_hi >= len(X):
            return None
        Z = np.zeros(self.n_d, dtype=np.complex128)
        q = np.arange(self.q_lo, self.q_hi + 1)
        Z[q % self.n_d] = X[k0 + q] * self.taper
        z = np.fft.ifft(Z)
        start = int(round(j0 * self.sps / 4.0))
        shifts = np.arange(-self.sps // 4, self.sps // 4 + 1)
        deltas = np.linspace(-0.4, 0.4, 11)
        delta = 0.0
        for _ in range(2):                                             # instant, puis fréquence, deux fois
            start += int(shifts[np.argmax(self._sync_power(z, start + shifts, delta)[:, 0])])
            delta = float(deltas[np.argmax(self._sync_power(z, start, deltas)[0])])
        idx = start + self.sym_idx
        good = (idx >= 0) & (idx < len(z))
        seg = np.where(good, z[np.clip(idx, 0, len(z) - 1)], 0.0)
        seg = seg * np.exp(-2j * np.pi * delta * np.arange(self.sps) / self.sps)[None, :]
        cs = np.fft.fft(seg, axis=1)[:, :self.ntones]                  # (symboles, tonalités)
        hits = int((np.argmax(np.abs(cs[self.sync_pos]), axis=1) == self.sync_tone).sum())
        if hits < self.p["min_sync"]:
            return None
        # instant et fréquence au plus juste (sommet d'une parabole passant par trois mesures)
        step = deltas[1] - deltas[0]
        fine_t = start + _parabola(self._sync_power(z, start + np.array([-1, 0, 1]), delta)[:, 0])
        fine_d = delta + step * _parabola(self._sync_power(z, start, delta + step * np.array([-1.0, 0.0, 1.0]))[0])
        return cs, k0 * self.df + fine_d * self.tone, fine_t / self.fs_d

    # ---------------------------------------------------------------- 4 : vraisemblances des bits
    def _bit_metrics(self, cs):
        """Pour chaque bit : (meilleure tonalité où il vaut 1) - (meilleure tonalité où il vaut 0).

        Deux jeux de mesures, essayés l'un après l'autre :
          - les amplitudes telles quelles : le mieux quand le signal est stable ;
          - chaque symbole ramené à sa tonalité la plus forte : le mieux quand le niveau change
            pendant la trame (évanouissement, émission commencée en retard), car les passages
            faibles mais lisibles gardent alors tout leur poids."""
        mag = np.abs(cs[self.data_pos])[:, self.gray]                  # rangé par valeur des bits
        out = []
        for m in (mag, mag / (mag.max(axis=1, keepdims=True) + 1e-30)):
            bm = np.stack([m[:, s].max(axis=1) - m[:, ~s].max(axis=1) for s in self.bit_sets], axis=1).ravel()
            sd = bm.std()
            if sd > 0:
                # échelle 5.66 (et non 2.83) : mesuré sur un vrai WAV de réception 7,074 MHz
                # (75 s, 19/12/2026) comparé à WSJT-X : 75/193 signaux communs contre 69/193
                # à 2.83 — les signaux réels (évanouissement, dérive) demandent des LLR plus nets.
                out.append(5.66 * bm / sd)
        return out

    def _tones_of(self, bits):
        """174 bits décodés -> les tonalités de toute la trame (synchronisation comprise)."""
        vals = bits.reshape(-1, self.bps).astype(np.int64) @ (1 << np.arange(self.bps - 1, -1, -1))
        tones = np.zeros(self.nsym, dtype=np.int64)
        tones[self.sync_pos] = self.sync_tone
        tones[self.data_pos] = self.gray[vals]
        return tones

    def _snr(self, cs, tones, noise_sym):
        """Rapport signal/bruit ramené à 2500 Hz de bande, comme l'affiche WSJT-X."""
        sig = float(np.mean(np.abs(cs[np.arange(self.nsym), tones]) ** 2))
        ratio = max(sig / noise_sym - 1.0, 1e-3)
        return int(round(max(10 * np.log10(ratio) + 10 * np.log10(self.tone / 2500.0), -30.0)))

    # ---------------------------------------------------------------- soustraction d'un signal décodé
    def _make_ref(self, tones, freq):
        """Copie de phase parfaite (GFSK) du signal, en complex64. Appelable hors du verrou."""
        return np.exp((1j * _phase(tones, self.fs, freq, self.tsym, self.p["bt"])).astype(np.complex64))

    def _subtract(self, x, tones, freq, start, base=0.0, ref=None, frm=None, to=None):
        """Retire de `x` (sur place) le signal dont on connaît maintenant toutes les tonalités.

        On fabrique une copie de phase parfaite du signal ; le produit de l'audio par son
        conjugué donne l'amplitude et la phase réelles, qui varient lentement (propagation) :
        on les lisse sur une fraction de symbole, puis on retranche la copie ainsi ajustée."""
        if ref is None:
            ref = self._make_ref(tones, freq)
        if frm is None:
            frm = start
        if to is None:
            to = start + len(ref) / self.fs
        n0 = int(round((start - base) * self.fs))          # x[n0] = debut du signal dans x
        a = max(int(round((frm - base) * self.fs)), 0)
        b = min(int(round((to - base) * self.fs)), len(x))
        ra, rb = max(a - n0, 0), min(b - n0, len(ref))     # tranche correspondante de ref
        if rb - ra < self.nsps or b <= a:
            return
        seg = x[a:a + (rb - ra)] * np.conj(ref[ra:rb])
        amp = _smooth(seg, int(0.7 * self.nsps))
        x[a:a + (rb - ra)] -= (2.0 * np.real(amp * ref[ra:rb])).astype(np.float32)


def _plain_cq(text):
    """Vrai si le texte est exactement « CQ indicatif carré » (indicatif ordinaire, carré de 4 caractères)."""
    w = text.split()
    return (len(w) == 3 and w[0] == "CQ" and 3 <= len(w[1]) <= 6 and w[1].isalnum() and any(c.isdigit() for c in w[1])
            and any(c.isalpha() for c in w[1]) and len(w[2]) == 4 and w[2][:2].isalpha() and w[2][2:].isdigit() and w[2] != "RR73")


def _parabola(y):
    """Position (entre -0,5 et 0,5) du sommet de la parabole passant par trois points voisins."""
    y0, y1, y2 = (float(v) for v in y)
    d = y0 - 2 * y1 + y2
    return float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5)) if d < 0 else 0.0


def _smooth(v, n):
    """Moyenne glissante sur n échantillons (bords compris)."""
    n = max(int(n) | 1, 1)
    if len(v) == 0:
        return v
    half = n // 2
    pad = np.concatenate([np.full(half, v[0], dtype=v.dtype), v, np.full(n - half, v[-1], dtype=v.dtype)])
    dt = np.complex128 if v.dtype.kind == "c" else np.float64   # accumulation en double precision
    c = np.empty(len(pad) + 1, dtype=dt)
    c[0] = 0
    np.cumsum(pad, dtype=dt, out=c[1:])
    out = (c[n:n + len(v)] - c[:len(v)]) / n
    return out.astype(v.dtype, copy=False)


def _phase(tones, fs, f0, tsym, bt=None):
    """Phase (en radians) du signal émis.  Avec `bt`, les sauts de fréquence sont arrondis par
    un filtre gaussien (modulation GFSK des vrais émetteurs : BT = 2 en FT8, 1 en FT4)."""
    tones = np.asarray(tones, dtype=np.float64)
    nsps = tsym * fs
    n = int(round(len(tones) * nsps))
    k = np.minimum((np.arange(n) / nsps).astype(np.int64), len(tones) - 1)
    f = tones[k]
    if bt:
        sigma = np.sqrt(np.log(2.0)) / (2 * np.pi * bt) * nsps
        half = int(4 * sigma) + 1
        g = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
        edge = np.cumsum(g / g.sum()) - (np.arange(-half, half + 1) >= 0)      # saut arrondi - saut brusque
        for b in np.flatnonzero(np.diff(k)) + 1:                               # premier échantillon de chaque symbole
            jump = tones[k[b]] - tones[k[b - 1]]
            if jump:
                lo, hi = max(b - half, 0), min(b + half + 1, n)
                f[lo:hi] += jump * edge[lo - (b - half):hi - (b - half)]
    return 2 * np.pi * np.cumsum(f0 + f / tsym) / fs


class FT4Decoder(FT8Decoder):
    def __init__(self, fs, emit=None, center=1500.0, threaded=None):
        super().__init__(fs, emit, mode="FT4", center=center, threaded=threaded)


try:
    import sdr_dsp_ft8 as _ft8_cpp
except ImportError:
    _ft8_cpp = None

if _ft8_cpp is not None:
    encode_tones = _ft8_cpp.encode_tones
    synth = _ft8_cpp.synth

    def _phase(tones, fs, f0, tsym, bt=None):
        return _ft8_cpp.phase(tones, fs, f0, tsym, 0.0 if bt is None else bt)


try:
    import sdr_dsp_ft8_decoder as _ft8_decoder_cpp
except ImportError:
    _ft8_decoder_cpp = None
