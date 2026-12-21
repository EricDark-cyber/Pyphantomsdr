"""Cascade (« waterfall ») qui reste nette quand on zoome ou qu'on déplace la vue.

Le problème.  Une ligne de cascade est calculée pour la vue du moment : 1536 points répartis sur la
bande affichée.  Vue entière à 2,5 MS/s, un point couvre 1,6 kHz.  Si l'on zoome ensuite sur 20 kHz,
les lignes déjà tracées n'ont que 12 points à étirer sur tout l'écran : le passé devient une suite de
pavés flous, et ce qui était hors de la vue reste noir.

La solution, en deux parties :

1. MÉMOIRE FINE (FineMemory).  À chaque ligne tracée, on garde aussi le spectre de TOUTE la bande
   reçue, calculé par une grande FFT (262 144 points à 2,5 MS/s, soit 9,5 Hz par point), rangé sur un
   octet par point (pas de 0,75 dB).  300 lignes occupent 84 Mo.  Le calcul (10 ms par ligne) se fait
   dans un fil d'exécution à part : l'affichage n'attend pas.

2. RETRAÇAGE (Cascade).  Quand la vue change, les anciennes lignes sont d'abord recalées telles
   quelles (réponse immédiate), puis retracées depuis la mémoire fine, quelques millisecondes par
   image, en commençant par les plus récentes.  Le passé apparaît alors avec la finesse de la mémoire,
   y compris là où l'on ne regardait pas.

Niveaux.  Le niveau du bruit affiché dépend de la finesse de l'analyse : dix fois plus fin, 10 dB plus
bas.  Pour que les lignes retracées aient la même teinte que les lignes en direct, on regroupe les
points de la mémoire par paquets de même largeur que la finesse de l'analyse en direct, en ADDITIONNANT
leurs puissances : c'est exactement ce que mesure une analyse plus grossière, pour le bruit comme pour
une porteuse.  Il reste un écart d'un ou deux décibels (l'analyse en direct moyenne plus ou moins de
signal selon les réglages) : il est mesuré sur la ligne la plus récente, connue des deux façons, et
retranché des lignes retracées.

Limite.  Une ligne couvre environ 0,1 s : sa finesse ne peut pas dépasser une dizaine de hertz.  Au
zoom très serré, l'analyse en direct fait mieux (jusqu'à 1,7 Hz, en observant 0,6 s) : les lignes
tracées en direct à cette finesse sont donc conservées telles quelles tant qu'on ne fait que déplacer
la vue, et la mémoire ne sert qu'à remplir ce qui manque.
"""
import queue
import threading
import time

import numpy as np

from .spectrum import DEFAULT_WINDOW, WINDOWS

STEP_DB = 0.75                    # un octet par point : pas de 0,75 dB ...
FLOOR_DB = -180.0                 # ... de -180 dB à +11 dB
EMPTY_DB = -140.0                 # valeur d'un point sans donnée dans l'image
MIP = 16                          # copie réduite : puissance moyenne par groupe de 16 points (vues larges)
LINE_S = 0.1                      # durée de signal visée pour une ligne de la mémoire
MIN_BITS, MAX_BITS = 12, 18       # taille de la grande FFT : de 4096 à 262 144 points
_LUT = 10.0 ** ((FLOOR_DB + STEP_DB * np.arange(256)) / 10.0)


def memory_bins(fs):
    """Nombre de points de la grande FFT : environ 0,1 s de signal, 262 144 points au plus."""
    bits = int(np.ceil(np.log2(max(fs * LINE_S, 2.0))))
    return 1 << min(max(bits, MIN_BITS), MAX_BITS)


def _quantize(power):
    db = 10.0 * np.log10(power + 1e-30)
    return np.clip(np.rint((db - FLOOR_DB) / STEP_DB), 0, 255).astype(np.uint8)


class FineMemory:
    """Spectre fin de toute la bande reçue, pour les `rows` dernières lignes de la cascade.

    Chaque ligne a un numéro d'ordre (`push` le retourne) ; `render` redonne une ligne pour n'importe
    quelle bande de fréquences.  Les lignes gardent leur fréquence centrale : après un changement de
    fréquence, le passé reste placé aux bonnes fréquences."""

    def __init__(self, rows, threaded=True):
        self.rows = int(rows)
        self.threaded = threaded
        self.n = 0                                             # points par ligne (0 : pas encore de mémoire)
        self.data = self.mip = None
        self.seq_of = np.full(self.rows, -1, dtype=np.int64)   # numéro de la ligne rangée à chaque place (-1 : aucune)
        self.center = np.zeros(self.rows)
        self.fs = np.zeros(self.rows)
        self.next_seq = 0
        self.dropped = 0                                       # lignes abandonnées (ordinateur trop lent)
        self.last_ms = 0.0                                     # durée du dernier calcul
        self.error = None
        self._waiting = set()                                  # numéros en attente de calcul
        self._windows = {}
        self._lock = threading.Lock()
        self._jobs = queue.Queue()
        self._thread = None
        self._closed = False

    # ---------------------------------------------------------------- écriture
    def push(self, iq, fs, center_hz, window=DEFAULT_WINDOW):
        """Enregistre le spectre fin des derniers échantillons `iq` ; retourne le numéro de la ligne.
        Sans assez d'échantillons, la ligne existe mais reste vide (`render` retournera None)."""
        seq = self.next_seq
        self.next_seq += 1
        n = memory_bins(fs)
        with self._lock:
            if n != self.n:                                    # le débit a changé : on repart d'une mémoire vide
                self.n = n
                self.data = np.zeros((self.rows, n), dtype=np.uint8)
                self.mip = np.zeros((self.rows, n // MIP), dtype=np.uint8)
                self.seq_of[:] = -1
                self._waiting.clear()
            self.seq_of[seq % self.rows] = -1
            if iq is None or len(iq) < n or self._closed:
                return seq
            self._waiting.add(seq)
        job = (seq, np.asarray(iq[-n:]), float(fs), float(center_hz), window)
        if not self.threaded:
            self._compute(job)
            return seq
        while self._jobs.qsize() >= 2:                         # en retard : on abandonne la plus ancienne (comptée)
            try:
                old = self._jobs.get_nowait()
            except queue.Empty:
                break
            with self._lock:
                self._waiting.discard(old[0])
            self.dropped += 1
        self._jobs.put(job)
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._work, name="cascade", daemon=True)
            self._thread.start()
        return seq

    def _work(self):
        while not self._closed:
            try:
                job = self._jobs.get(timeout=5.0)
            except queue.Empty:
                return
            try:
                self._compute(job)
            except Exception as exc:                           # une ligne perdue ne doit jamais arrêter l'affichage
                self.error = repr(exc)
                with self._lock:
                    self._waiting.discard(job[0])

    def _window(self, name, n):
        key = (name, n)
        if key not in self._windows:
            if len(self._windows) > 3:
                self._windows.clear()
            w = WINDOWS.get(name, WINDOWS[DEFAULT_WINDOW])[1](n)
            self._windows[key] = (w / w.sum()).astype(np.float32)     # une sinusoïde pleine échelle donne 0 dB
        return self._windows[key]

    def _compute(self, job):
        seq, iq, fs, center_hz, window = job
        began = time.perf_counter()
        n = len(iq)
        spec = np.fft.fft(iq * self._window(window, n))
        power = np.fft.fftshift(spec.real ** 2 + spec.imag ** 2)
        fine, coarse = _quantize(power), _quantize(power.reshape(-1, MIP).mean(axis=1))
        with self._lock:
            self._waiting.discard(seq)
            if n != self.n or self.next_seq - seq > self.rows:   # mémoire refaite entre-temps, ou ligne déjà sortie
                return
            slot = seq % self.rows
            self.data[slot], self.mip[slot] = fine, coarse
            self.center[slot], self.fs[slot] = center_hz, fs
            self.seq_of[slot] = seq
        self.last_ms = 1000.0 * (time.perf_counter() - began)

    def wait(self, timeout=5.0):
        """Attend la fin des calculs en cours (pour les essais et les rejeux)."""
        end = time.perf_counter() + timeout
        while self._waiting and time.perf_counter() < end:
            time.sleep(0.002)

    def clear(self):
        with self._lock:
            self.seq_of[:] = -1
            self._waiting.clear()

    def close(self):
        self._closed = True
        self.clear()

    # ---------------------------------------------------------------- lecture
    def state(self, seq):
        """« ready » (ligne disponible), « waiting » (calcul en cours) ou « gone » (jamais calculée ou trop ancienne)."""
        if seq < 0:
            return "gone"
        with self._lock:
            if self.seq_of[seq % self.rows] == seq:
                return "ready"
            return "waiting" if seq in self._waiting else "gone"

    def bin_hz(self, seq):
        """Finesse de la mémoire pour cette ligne, en Hz par point (None si la ligne n'est pas disponible)."""
        slot = seq % self.rows
        if seq < 0 or self.seq_of[slot] != seq:
            return None
        return self.fs[slot] / self.n

    def megabytes(self):
        return 0.0 if self.data is None else (self.data.nbytes + self.mip.nbytes) / 1e6

    def render(self, seq, f_lo, f_hi, ncols, rbw_hz):
        """La ligne `seq` vue sur [f_lo, f_hi] en `ncols` points, en dB ; NaN là où la bande reçue à ce
        moment-là ne couvrait pas la vue.  `rbw_hz` : finesse de l'analyse en direct, pour que les niveaux
        se raccordent (voir l'en-tête du module).  Retourne None si la ligne n'est pas disponible."""
        slot = seq % self.rows
        with self._lock:
            if seq < 0 or self.seq_of[slot] != seq:
                return None
            fs, center, n = float(self.fs[slot]), float(self.center[slot]), self.n
            b = fs / n
            g = max(float(rbw_hz), 1e-9) / b                   # points de la mémoire par « grain » de l'analyse en direct
            use_mip = g >= 2 * MIP
            src = (self.mip if use_mip else self.data)[slot]
            bs = b * MIP if use_mip else b                     # largeur d'un point de la source
            f_start = center - fs / 2.0 - b / 2.0              # bord gauche du premier point
            j0 = int(np.clip(np.floor((f_lo - f_start) / bs) - 1, 0, len(src)))
            j1 = int(np.clip(np.ceil((f_hi - f_start) / bs) + 1, 0, len(src)))
            part = src[j0:j1].copy()
        p = (f_hi - f_lo) / ncols
        out = np.full(ncols, np.nan, dtype=np.float32)
        if len(part) == 0 or p <= 0:
            return out
        x = f_lo + (np.arange(ncols) + 0.5) * p                # milieux des points de l'écran
        if g >= 1.0:                                           # paquets de la largeur du grain : puissances additionnées
            gs = rbw_hz / bs                                   # points de la source par paquet
            k0, k1 = int(np.floor(j0 / gs)), int(np.ceil(j1 / gs))
            edges = np.clip(np.rint(np.arange(k0, k1 + 1) * gs).astype(np.int64), j0, j1) - j0
            csum = np.concatenate([[0.0], np.cumsum(_LUT[part] * (MIP if use_mip else 1))])
            count = np.diff(edges)
            good = count > 0
            total = (csum[edges[1:]] - csum[edges[:-1]])[good] * (g / (count[good] * (MIP if use_mip else 1)))
            level = 10.0 * np.log10(total + 1e-30)
            mid = f_start + (np.arange(k0, k1) + 0.5)[good] * gs * bs
            width = rbw_hz
        else:                                                  # l'analyse en direct est plus fine que la mémoire
            level = FLOOR_DB + STEP_DB * part.astype(np.float64) + 10.0 * np.log10(g)
            mid = f_start + (j0 + np.arange(len(part)) + 0.5) * b
            width = b
        if len(level) == 0:
            return out
        if width <= p:                                         # plusieurs paquets par point d'écran : on garde la crête
            first = np.searchsorted(mid, f_lo + np.arange(ncols + 1) * p)
            has = first[1:] > first[:-1]
            if has.any():
                a, z = int(np.argmax(has)), int(ncols - np.argmax(has[::-1]))
                out[a:z] = np.maximum.reduceat(level[:first[z]], first[a:z])
                if not has[a:z].all():                         # trous isolés : valeur du paquet le plus proche
                    out[a:z] = np.where(has[a:z], out[a:z], np.interp(x[a:z], mid, level))
        else:                                                  # paquets plus larges que les points : courbe lissée
            out[:] = np.interp(x, mid, level)
        covered = (x >= f_start) & (x <= f_start + n * b)      # hors de la bande reçue à ce moment-là : pas de donnée
        out[~covered] = np.nan
        return out


class Cascade:
    """L'image de la cascade (lignes x points, en dB, la plus récente en haut) et son retraçage."""

    def __init__(self, rows, cols, memory=None):
        self.rows, self.cols = int(rows), int(cols)
        self.image = np.full((self.rows, self.cols), EMPTY_DB, dtype=np.float32)
        self.range = None                                      # bande de fréquences couverte par l'image
        self.memory = memory
        self.seq = np.full(self.rows, -1, dtype=np.int64)      # numéro de chaque ligne dans la mémoire fine
        # partie de chaque ligne tracée en direct (plus fine que la mémoire au zoom serré) : bande et finesse
        self.live_lo = np.full(self.rows, np.nan)
        self.live_hi = np.full(self.rows, np.nan)
        self.live_res = np.full(self.rows, np.inf)
        self.rbw = None                                        # finesse de l'analyse en direct pour la vue actuelle
        self.offset = None                                     # écart de niveau direct - mémoire pour la vue actuelle (dB)
        self.offset_tries = 0
        self.pending = self.rows                               # première ligne restant à retracer (rows : aucune)
        self.retry = []                                        # numéros de lignes dont le calcul n'était pas fini
        self.redrawn = 0                                       # lignes retracées depuis la mémoire (compteur)

    def clear(self):
        self.image[:] = EMPTY_DB
        self.range = None
        self.seq[:] = -1
        self.live_lo[:] = np.nan
        self.live_hi[:] = np.nan
        self.live_res[:] = np.inf
        self.pending, self.retry = self.rows, []
        self.offset, self.offset_tries = None, 0

    # ---------------------------------------------------------------- nouvelle ligne
    def add_line(self, x0, x1, freqs, db, rbw_hz=None, seq=-1):
        """Ajoute en haut la ligne (freqs, db) calculée pour la vue [x0, x1].  Si la vue a changé, les
        anciennes lignes sont recalées tout de suite, puis retracées par `refine`."""
        p = (x1 - x0) / self.cols
        if self.range is not None and self.range != (x0, x1):
            self._rescale(x0, x1)
            self.pending, self.retry = 0, []
            self.offset, self.offset_tries = None, 0
        self.range = (x0, x1)
        self.image[1:] = self.image[:-1]
        for a in (self.seq, self.live_lo, self.live_hi, self.live_res):
            a[1:] = a[:-1]
        cols = x0 + (np.arange(self.cols) + 0.5) * p
        self.image[0] = np.interp(cols, freqs, db)
        self.rbw = float(rbw_hz) if rbw_hz else p
        self.seq[0] = seq
        self.live_lo[0], self.live_hi[0], self.live_res[0] = x0, x1, max(self.rbw, p)
        self.pending = min(self.pending + 1, self.rows)

    def _rescale(self, x0, x1):
        """Recale toutes les lignes sur la nouvelle vue : étirées si l'on zoome, crêtes gardées si l'on dézoome."""
        o0, o1 = self.range
        w = self.cols
        p_old, p_new = (o1 - o0) / w, (x1 - x0) / w
        if p_new <= p_old * 1.0000001:                         # zoom avant ou déplacement : point le plus proche
            x = x0 + (np.arange(w) + 0.5) * p_new
            idx = np.floor((x - o0) / p_old).astype(np.int64)
            valid = (idx >= 0) & (idx < w)
            self.image = np.where(valid, self.image[:, np.clip(idx, 0, w - 1)], np.float32(EMPTY_DB))
        else:                                                  # zoom arrière : plusieurs anciens points par nouveau point
            edges = np.clip(np.floor((x0 + np.arange(w + 1) * p_new - o0) / p_old), 0, w).astype(np.int64)
            has = edges[1:] > edges[:-1]
            new = np.full_like(self.image, EMPTY_DB)
            if has.any():
                a, z = int(np.argmax(has)), int(w - np.argmax(has[::-1]))
                new[:, a:z] = np.maximum.reduceat(self.image[:, :edges[z]], edges[a:z], axis=1)
            self.image = new
        self.live_res = np.maximum(self.live_res, p_new)

    # ---------------------------------------------------------------- retraçage
    def refine(self, budget_s=0.010):
        """Retrace depuis la mémoire fine les lignes qui attendent, pendant `budget_s` au plus.
        Retourne True si l'image a changé.  À appeler à chaque image."""
        m = self.memory
        if m is None or self.range is None or (self.pending >= self.rows and not self.retry):
            return False
        if self.offset is None and not self._measure_offset():
            return False                                       # la ligne de référence n'est pas encore calculée : à la prochaine image
        began = time.perf_counter()
        changed = False
        again = []
        for seq in self.retry:                                 # lignes dont le calcul n'était pas fini la dernière fois
            where = np.flatnonzero(self.seq == seq)
            state = m.state(seq)
            if len(where) and state == "ready":
                changed |= self._redraw(int(where[0]))
            elif len(where) and state == "waiting":
                again.append(seq)
        self.retry = again
        while self.pending < self.rows and time.perf_counter() - began < budget_s:
            i = self.pending
            self.pending += 1
            seq = int(self.seq[i])
            if seq < 0:
                continue
            state = m.state(seq)
            if state == "ready":
                changed |= self._redraw(i)
            elif state == "waiting" and len(self.retry) < 16:
                self.retry.append(seq)
        return changed

    MAX_OFFSET_DB = 6.0

    def _measure_offset(self):
        """Écart de niveau entre l'analyse en direct et la mémoire, mesuré sur la ligne la plus récente (tracée en
        direct pour la vue actuelle, et connue aussi de la mémoire).  Retourne False s'il faut attendre son calcul."""
        seq = int(self.seq[0])
        state = self.memory.state(seq)
        if state == "waiting" and self.offset_tries < 10:
            self.offset_tries += 1
            return False
        self.offset = 0.0
        if state == "ready":
            line = self.memory.render(seq, self.range[0], self.range[1], self.cols, self.rbw)
            if line is not None and not np.isnan(line).all():
                good = ~np.isnan(line)
                diff = float(np.median(self.image[0][good]) - np.median(line[good]))
                self.offset = float(np.clip(diff, -self.MAX_OFFSET_DB, self.MAX_OFFSET_DB))
        return True

    def _redraw(self, i):
        x0, x1 = self.range
        m = self.memory
        seq = int(self.seq[i])
        line = m.render(seq, x0, x1, self.cols, self.rbw)
        b = m.bin_hz(seq)
        if line is None or b is None:
            return False
        p = (x1 - x0) / self.cols
        new = np.where(np.isnan(line), np.float32(EMPTY_DB), line + np.float32(self.offset or 0.0)).astype(np.float32)
        lo, hi = max(self.live_lo[i], x0), min(self.live_hi[i], x1)
        if p < b and self.live_res[i] < b and hi > lo:
            # zoom plus serré que la mémoire : ce qui a été tracé en direct est plus fin, on le garde
            c0, c1 = int(np.ceil((lo - x0) / p - 1e-9)), int(np.floor((hi - x0) / p + 1e-9))
            new[c0:c1] = self.image[i, c0:c1]
            self.live_lo[i], self.live_hi[i] = lo, hi
        else:
            self.live_lo[i] = self.live_hi[i] = np.nan
            self.live_res[i] = np.inf
        self.image[i] = new
        self.redrawn += 1
        return True


_PyFineMemory = FineMemory
_Py_memory_bins = memory_bins

try:
    import sdr_dsp_cascade as _cascade_cpp
except ImportError:
    _cascade_cpp = None

if _cascade_cpp is not None:
    memory_bins = _cascade_cpp.memory_bins

    class FineMemory(_PyFineMemory):
        def __init__(self, rows, threaded=True):
            self.threaded = bool(threaded)
            self._cpp = not self.threaded
            if self._cpp:
                self._impl = _cascade_cpp.FineMemory(rows)
            else:
                super().__init__(rows, threaded=True)

        @property
        def n(self):
            if self._cpp:
                return self._impl.n
            return self.__dict__.get("_n", 0)

        @n.setter
        def n(self, value):
            if not self._cpp:
                self.__dict__["_n"] = value

        def push(self, iq, fs, center_hz, window=DEFAULT_WINDOW):
            if self._cpp:
                return self._impl.push(iq, fs, center_hz, window)
            return super().push(iq, fs, center_hz, window)

        def state(self, seq):
            if self._cpp:
                return self._impl.state(seq)
            return super().state(seq)

        def bin_hz(self, seq):
            if self._cpp:
                return self._impl.bin_hz(seq)
            return super().bin_hz(seq)

        def megabytes(self):
            if self._cpp:
                return self._impl.megabytes()
            return super().megabytes()

        def render(self, seq, f_lo, f_hi, ncols, rbw_hz):
            if self._cpp:
                return self._impl.render(seq, f_lo, f_hi, ncols, rbw_hz)
            return super().render(seq, f_lo, f_hi, ncols, rbw_hz)

        def wait(self, timeout=5.0):
            if self._cpp:
                return self._impl.wait()
            return super().wait(timeout)

        def clear(self):
            if self._cpp:
                return self._impl.clear()
            return super().clear()

        def close(self):
            if self._cpp:
                return self._impl.close()
            return super().close()
