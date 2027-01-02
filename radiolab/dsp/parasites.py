"""Deux défenses contre des parasites que le noise blanker et la réduction de bruit laissent passer.

  BurstBlanker     bouffées de 0,3 à 4 ms, cent fois par seconde : alimentations, variateurs, lignes électriques (BLU, CW, AM)
  CleanSideband    station ou sifflement qui déborde d'un seul côté d'une émission AM
"""
import numpy as np

from .filters import StreamFIR


def interpolate(x, holes, order, past, loading=1e-5):
    """Rebouche les points marqués de `x` (sur place) par les valeurs les plus vraisemblables sachant ce qui les entoure.

    Modèle autorégressif tiré des `past` premiers points, qui doivent être bons ; puis valeurs qui rendent l'erreur de prédiction la
    plus petite possible, des deux côtés du trou à la fois (moindres carrés).  Rend False si le signal est nul."""
    p = order
    unknown = np.flatnonzero(holes)
    good = x[:past]
    r = np.array([np.vdot(good[:len(good) - k], good[k:]) for k in range(p + 1)])            # somme conj(x[n]).x[n + k]
    if r[0].real <= 0 or len(unknown) == 0:
        return False
    lags = np.arange(p)[:, None] - np.arange(p)[None, :]
    R = np.where(lags >= 0, r[np.abs(lags)], np.conj(r[np.abs(lags)])) + np.eye(p) * (loading * r[0].real)
    e = np.concatenate([[1.0], -np.linalg.solve(R, r[1:])])       # filtre d'erreur de prédiction
    c = np.convolve(e, np.conj(e[::-1]))                          # c[p + l] = somme conj(e[m]).e[m + l]
    x[unknown] = 0.0
    first, last = unknown[0], unknown[-1] + 1
    near = x[max(first - p, 0):last + p]                          # seuls comptent les points à moins de p du trou
    want = -np.convolve(near, c)[p:p + len(near)][unknown - max(first - p, 0)]
    gaps = unknown[:, None] - unknown[None, :]
    C = np.where(np.abs(gaps) <= p, c[np.clip(gaps, -p, p) + p], 0.0) + np.eye(len(unknown)) * (1e-6 * c[p].real)
    if last - first > len(unknown):                               # plusieurs trous à la fois
        x[unknown] = np.linalg.solve(C, want)
        return True
    # Un seul trou : la matrice est hermitienne et de Toeplitz.  Le changement de base Q = ((1+i).I + (1-i).J) / 2, où J renverse
    # l'ordre, la rend réelle : quatre fois moins de calcul.
    u, v = 0.5 + 0.5j, 0.5 - 0.5j
    b = np.conj(u) * want + np.conj(v) * want[::-1]
    y = np.linalg.solve(C.real + C.imag[:, ::-1], np.stack([b.real, b.imag], axis=1))
    y = y[:, 0] + 1j * y[:, 1]
    x[unknown] = u * y + v * y[::-1]
    return True


class BurstBlanker:
    """Efface des bouffées de parasites plus longues que celles du noise blanker, et rebouche les trous.

    Le noise blanker compare chaque échantillon à son voisinage de 1,6 ms : une bouffée d'une milliseconde EST son voisinage, il
    ne la voit pas.  Ici :

    1. On regarde HORS du canal écouté, sur les 50 kHz voisins, le niveau des fréquences les plus CALMES du moment.  Une bouffée
       les fait toutes monter à la fois ; des stations, même fortes et nombreuses, laissent toujours des fréquences libres entre
       elles.  La voix écoutée ne peut pas déclencher l'effacement : on ne la regarde pas.
    2. Le passage touché est mis à zéro avant le filtre étroit, qui sinon l'étalerait.
    3. Au débit audio, le trou est rebouché : on y met le signal le plus vraisemblable sachant ce qui l'entoure des deux côtés
       (modèle autorégressif, moindres carrés)."""
    WINDOW, HOP = 64, 8                                           # analyse : 0,5 ms (à mi-hauteur), tous les 0,16 ms à 50 kHz
    MEMORY_S = 0.5                                                # le niveau normal est la médiane sur cette durée
    CALM = 0.3                                                    # part des tranches, les plus calmes, dont on suit le niveau
    STEADY = 2.5                                                  # variation permise du fond entre deux bouffées
    STRONG = 30.0                                                 # puissance moyenne des voisines, par rapport au fond : au-delà, elles comptent
    MAX_FRACTION = 0.4                                            # au-delà, ce ne sont plus des bouffées : on ne touche à rien
    ORDER, CONTEXT_S, MAX_GAP_S = 32, 0.060, 0.0055             # modèle du rebouchage : coefficients, passé utilisé, trou le plus long
    LOADING = 1e-5
    EDGE = 0.3                                                    # un point à moitié touché par le filtre est rétabli plutôt que refait

    def __init__(self, fs1, fs2, lo, hi, pre=None):
        self.enabled = False
        self.threshold = 4.0
        self.fs1, self.fs2 = float(fs1), float(fs2)
        n = self.WINDOW
        k = 2 * np.pi * np.arange(n) / n                          # Blackman-Harris : une station très forte ne bave pas au-delà de 3 kHz
        self.win = (0.35875 - 0.48829 * np.cos(k) + 0.14128 * np.cos(2 * k) - 0.01168 * np.cos(3 * k)).astype(np.float32)
        f = np.fft.fftfreq(n, 1 / self.fs1)
        margin = 4.0 * self.fs1 / n
        self.bins = np.flatnonzero(((f < lo - margin) | (f > hi + margin)) & (np.abs(f) < 0.45 * self.fs1))
        self.usable = len(self.bins) >= 12
        self.rank = int(self.CALM * len(self.bins))
        self.source = pre                                         # filtre et décimation entre `mark` et `fill`, ou None
        self.max_gap, self.context = int(self.MAX_GAP_S * self.fs2), int(self.CONTEXT_S * self.fs2)
        self.reset()

    def reset(self):
        """À appeler aussi à la mise en service : la marque suit le même filtre que le signal, au même rang de décimation."""
        self.pre = None
        if self.source is not None:
            taps = self.source.taps.real
            self.pre = StreamFIR((taps / np.sum(taps)).astype(np.float32), self.source.decim)
            self.pre.phase = self.source.phase
        self.tail = np.zeros(self.WINDOW, np.complex64)
        self.carry = np.zeros(self.WINDOW, dtype=bool)
        self.before = np.zeros(int(0.02 * self.fs1), np.complex64)
        self.queue = None                                         # marques en attente, voir `follow`
        self.ring = None                                          # niveaux récents des tranches calmes
        self.at = 0
        self.delay = self.ORDER + self.max_gap                    # retard de sortie, au débit audio
        self.buf = np.zeros(self.context + self.delay, np.complex128)
        self.bad = np.zeros(self.context + self.delay, dtype=bool)
        self.crowded = self.neighbour = self.rough = False        # bande trop pleine pour juger ; station forte à côté ; prolongée
        self.share = 0.0                                          # part du temps effacée, pour l'affichage

    def mark(self, z):
        """Au débit intermédiaire : (signal, retardé de la fenêtre d'analyse ; marque des échantillons touchés)."""
        n, h = self.WINDOW, self.HOP
        buf = np.concatenate([self.tail, z])
        count = (len(buf) - n) // h
        if count <= 0:
            self.tail = buf
            return buf[:0], np.zeros(0, np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(buf, n)[:count * h:h]
        X = np.fft.fft(frames * self.win, axis=1)[:, self.bins]
        P = X.real ** 2 + X.imag ** 2
        calm = np.partition(P, self.rank, axis=1)[:, self.rank]
        if self.ring is None:
            self.ring = np.full(max(int(self.MEMORY_S * self.fs1 / h), 64), np.median(calm))
        kept = calm[-len(self.ring):]
        self.ring[(self.at + np.arange(len(kept))) % len(self.ring)] = kept
        self.at = (self.at + len(kept)) % len(self.ring)
        low, usual, high = np.percentile(self.ring, (20, 50, 60))
        # Entre deux bouffées, le fond est stable.  S'il varie sans cesse, la bande est pleine de voix : il n'y a plus de fréquence
        # calme à surveiller, et mieux vaut ne rien effacer.
        self.crowded = bool(high > self.STEADY * low)
        rise = calm / (usual + 1e-30)
        hot = (rise > max((0.65 * self.threshold) ** 2, 5.0)) & (not self.crowded)
        mask = np.concatenate([self.carry, np.zeros(count * h, dtype=bool)])
        part = 0.0
        if hot.any():
            edges = np.flatnonzero(np.diff(np.concatenate([[False], hot, [False]]).astype(np.int8)))
            for a, b in zip(edges[0::2], edges[1::2]):            # la fenêtre voit la bouffée avant et après : on ne garde que le coeur
                core = a + np.flatnonzero(rise[a:b] > 0.01 * rise[a:b].max())
                mask[core[0] * h + n // 2 - h: core[-1] * h + n // 2 + h] = True
            part = float(mask[:count * h].mean())
            if part > self.MAX_FRACTION:
                mask[:] = False
        self.share += 0.1 * (part - self.share)
        self.neighbour = bool(np.median(P.mean(axis=1)) > self.STRONG * usual)
        self.tail, self.carry = buf[count * h:], mask[count * h:count * h + n]
        return buf[:count * h], mask[:count * h].astype(np.float32)

    def cut(self, z, m):
        """Retire les passages marqués, avant le filtre étroit."""
        out, bad = z.copy(), m > 0
        self.rough = self.neighbour and bool(bad.any())
        if self.rough:                                            # couper net une voisine forte éclabousserait le canal : on la prolonge
            full, p = np.concatenate([self.before, out]).astype(np.complex128), len(self.before)
            bad = np.concatenate([np.zeros(p, dtype=bool), bad])
            edges = np.flatnonzero(np.diff(np.concatenate([[False], bad, [False]]).astype(np.int8)))
            for a, b in zip(edges[0::2], edges[1::2]):
                first, last = a - p, min(b + self.ORDER, len(full))
                x = full[first:last].copy()
                interpolate(x, bad[first:last], self.ORDER, p)
                full[a:b] = x[a - first:b - first]
                bad[a:b] = False                                  # rebouché : il peut servir au suivant
            out = full[p:].astype(np.complex64)
        else:
            out[bad] = 0.0
        self.before = np.concatenate([self.before, out])[-len(self.before):]
        return out

    def follow(self, m, held, count):
        """La marque, après un étage qui garde des échantillons en réserve (noise blanker) : `held` en réserve avant ce bloc, `count` sortis."""
        buf = np.concatenate([self.queue if self.queue is not None else np.zeros(held, np.float32), m])
        self.queue = buf[count:]
        return buf[:count]

    def fill(self, z, m):
        """Au débit audio, après le filtre qui précède la décimation : rebouche les passages marqués."""
        if self.pre is not None:                                  # part de chaque point venue de la bouffée, maintenant à zéro
            m = self.pre.process(m)
        lost = np.abs(m) > self.EDGE
        if lost.any() and not self.rough:
            z = np.where(lost, 0.0, z / np.where(lost, 1.0, 1.0 - m))      # touché par le bord du filtre seulement : niveau rétabli
        buf, bad = np.concatenate([self.buf, z]), np.concatenate([self.bad, lost])
        end = len(buf) - self.delay                               # tout ce qui précède sort maintenant, et doit être rebouché
        start = self.context
        if bad[start:end].any():
            edges = np.flatnonzero(np.diff(np.concatenate([[False], bad[start:], [False]]).astype(np.int8))) + start
            for a, b in zip(edges[0::2], edges[1::2]):
                if a >= end:
                    break
                if b - a <= self.max_gap and b + self.ORDER <= len(buf):
                    first, last = a - self.context, b + self.ORDER
                    x = buf[first:last].copy()
                    interpolate(x, bad[first:last], self.ORDER, self.context)
                    buf[a:b] = x[a - first:b - first]
                bad[a:b] = False
        out = buf[start:end].astype(np.complex64)
        self.buf, self.bad = buf[end - self.context:], bad[end - self.context:]
        return out


class NoiseFloor:
    """Bruit de la bande, mesuré en continu à côté du canal écouté, sur les fréquences les plus calmes.

    Sert à l'AGC : elle sait ainsi ce qui n'est que du bruit, même quand une station parle sans arrêt."""
    SIZE, EVERY_S, KEEP = 1024, 0.08, 25                          # une mesure toutes les 80 ms, médiane sur 2 s
    REACH_HZ, CALM = 15e3, 0.3

    def __init__(self, fs, lo, hi):
        self.fs = float(fs)
        f = np.fft.fftfreq(self.SIZE, 1 / self.fs)
        margin = 4 * self.fs / self.SIZE
        self.bins = np.flatnonzero((np.abs(f) < min(self.REACH_HZ, 0.3 * self.fs)) & ((f < lo - margin) | (f > hi + margin)))
        self.win = np.hanning(self.SIZE + 1)[:-1].astype(np.float32)
        self.scale = 1.0 / (-np.log(1.0 - self.CALM) * self.fs * np.sum(self.win ** 2))       # quantile d'une loi exponentielle -> puissance par hertz
        self.reset()

    def reset(self):
        self.recent, self.since = [], 1e9
        self.density = None                                       # puissance par hertz, ou None tant que rien n'est mesuré

    def update(self, z):
        self.since += len(z) / self.fs
        if self.since < self.EVERY_S or len(z) < self.SIZE or len(self.bins) < 40:
            return
        self.since = 0.0
        X = np.fft.fft(z[-self.SIZE:] * self.win)[self.bins]
        P = X.real ** 2 + X.imag ** 2
        k = int(self.CALM * len(P))
        self.recent = (self.recent + [float(np.partition(P, k)[k])])[-self.KEEP:]
        self.density = float(np.median(self.recent)) * self.scale


class CleanSideband:
    """AM : pour chaque fréquence audio, garde la bande latérale la moins parasitée.

    Une émission AM porte deux fois la même voix, de part et d'autre de la porteuse.  Une station qui déborde ou un sifflement ne
    touche en général qu'un côté.  Le signal reçu a sa porteuse ramenée sur l'axe réel (détection synchrone) : pour chaque
    fréquence, ce que les deux côtés ont en commun est la voix, et ce qu'un côté a en plus est son parasite.  Chaque côté compte
    d'autant moins qu'il est parasité ; à parasites égaux, c'est la moyenne des deux, comme la détection ordinaire."""
    FRAME_S, HOP_DIV = 0.041, 4
    MEMORY = 0.9                                                  # lissage des puissances, par pas de 10 ms
    ALIKE = (0.7, 0.9)                                            # cohérence des deux côtés : en dessous on choisit, au-dessus on additionne
    LOW_HZ = 100.0                                                # rien d'utile en dessous : reste de porteuse, ronflement

    def __init__(self, fs):
        self.fs = float(fs)
        self.nfft = 1 << int(round(np.log2(self.fs * self.FRAME_S)))
        self.hop = self.nfft // self.HOP_DIV
        n = np.arange(self.nfft)
        self.win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * n / self.nfft))
        self.k = np.arange(self.nfft // 2 + 1)
        self.keep = self.k * self.fs / self.nfft >= self.LOW_HZ
        self.reset()

    def reset(self):
        self.inbuf = np.zeros(self.nfft - self.hop, np.complex128)
        self.ola = np.zeros(self.nfft)
        self.pending = np.zeros(0, np.complex128)
        self.up = None                                            # puissance de chaque côté, et partie commune
        self.excess_db = 0.0                                      # puissance du côté haut par rapport au côté bas, pour l'affichage

    def _mix(self, X):
        U, L = X[self.k], np.conj(X[-self.k])
        pu, pl, common = U.real ** 2 + U.imag ** 2, L.real ** 2 + L.imag ** 2, U * np.conj(L)
        if self.up is None:
            self.up, self.lo, self.common = pu, pl, common
        g = self.MEMORY
        self.up, self.lo, self.common = g * self.up + (1 - g) * pu, g * self.lo + (1 - g) * pl, g * self.common + (1 - g) * common
        voice = np.maximum(self.common.real, 0.0)
        bad_u = np.maximum(self.up - voice, 0.02 * self.up) + 1e-30
        bad_l = np.maximum(self.lo - voice, 0.02 * self.lo) + 1e-30
        a = bad_l / (bad_u + bad_l)
        # Évanouissement sélectif : les deux côtés disent toujours la même chose, mais plus avec la même phase ni la même force.
        # On les remet alors en phase avant de les additionner ; un parasite, lui, n'est jamais cohérent d'un côté à l'autre.
        size = np.abs(self.common)
        alike = np.clip((size ** 2 / (self.up * self.lo + 1e-30) - self.ALIKE[0]) / (self.ALIKE[1] - self.ALIKE[0]), 0.0, 1.0)
        a = (1.0 - alike) * a + alike * 0.5
        turn = (1.0 - alike) + alike * self.common / (size + 1e-30)
        Y = np.where(self.keep, a * U + (1.0 - a) * L * turn / (np.abs(turn) + 1e-9), 0.0)
        excess = 10 * np.log10((np.sum(self.up[self.keep]) + 1e-30) / (np.sum(self.lo[self.keep]) + 1e-30))
        self.excess_db += 0.05 * (float(excess) - self.excess_db)
        return Y

    def process(self, w):
        """`w` : signal complexe, porteuse ramenée sur l'axe réel puis retirée.  Rend la voix (réelle), retardée de 41 ms."""
        data = np.concatenate([self.pending, w])
        count = len(data) // self.hop
        out = np.empty(count * self.hop)
        for i in range(count):
            frame = np.concatenate([self.inbuf, data[i * self.hop:(i + 1) * self.hop]])
            self.inbuf = frame[self.hop:]
            self.ola += np.fft.irfft(self._mix(np.fft.fft(frame * self.win)), self.nfft) * self.win
            out[i * self.hop:(i + 1) * self.hop] = 0.5 * self.ola[:self.hop]
            self.ola = np.concatenate([self.ola[self.hop:], np.zeros(self.hop)])
        self.pending = data[count * self.hop:]
        return out.astype(np.float32)


__all__ = ["BurstBlanker", "CleanSideband", "NoiseFloor", "interpolate"]
