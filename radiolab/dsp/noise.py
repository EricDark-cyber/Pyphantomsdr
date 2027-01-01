"""Réduction de bruit : noise blanker, filtre adaptatif (notch / LMS), NR spectrale.

Chaque classe vise un type de bruit :
  NoiseBlanker         impulsions brèves (clôtures électriques, allumage, CPL)
  LineEnhancer         porteuses (mode "notch") ou souffle (mode "enhance")
  SpectralNR           souffle large bande, par gain spectral
"""
import numpy as np


class NoiseBlanker:
    """Efface les impulsions sur le signal I/Q, AVANT le filtre étroit.

    Il faut agir avant le filtre étroit : un filtre de 2,4 kHz étale une impulsion de quelques
    microsecondes sur une milliseconde, et elle devient alors impossible à séparer du signal.

    Trois idées :

    1. Une impulsion est IMPRÉVISIBLE.  Une station, même forte, est un signal à bande étroite :
       chaque échantillon se déduit presque entièrement des précédents (prédiction linéaire, 10
       coefficients recalculés à chaque bloc sur le signal déjà nettoyé).  Quand une station forte
       est là, on cherche donc les impulsions dans l'ERREUR de prédiction : la station en a
       disparu, il n'y reste que le bruit de fond et les impulsions.  Sans station forte, le
       signal brut suffit et sert de témoin.
    2. Une impulsion est BRÈVE.  On compare chaque échantillon au niveau moyen DE SON VOISINAGE
       (1,6 ms : médiane des moyennes de 5 tranches, qu'une impulsion isolée ne fait pas monter),
       et non au niveau général.  (L'ancienne version comparait le signal lui-même au niveau médian
       du bloc : au réglage par défaut elle effaçait 7 % d'une voix sans aucun parasite.)
    3. On REBOUCHE avec la prédiction.  Les échantillons effacés sont recalculés à partir de ceux
       d'avant (prédiction vers l'avant) et de ceux d'après (vers l'arrière), fondus l'un dans
       l'autre : la voix et les stations voisines traversent le trou sans à-coup.  Une simple ligne
       droite y laisserait un claquement aussi fort que la station voisine.
    """
    SLICE = 16                    # échantillons par tranche (0,32 ms à 50 kHz)
    ORDER = 10                    # coefficients de prédiction
    DAMPING = 0.995               # amortissement des coefficients : une prédiction ne s'emballe jamais
    LOADING = 1e-5                # régularisation du calcul des coefficients
    MIN_GAIN = 5.0                # la prédiction doit diviser le niveau par 5 pour servir à la détection
    MIN_RESIDUAL_THRESHOLD = 4.0  # ... et le seuil n'y descend pas sous 4 (l'erreur de prédiction d'un signal fort est nerveuse)
    MAX_FRACTION = 0.25           # au-delà, ce n'est plus un bruit impulsionnel : on ne touche à rien
    MAX_GAP = 24                  # trou le plus long rebouché par prédiction (au-delà : ligne droite)

    def __init__(self, threshold=4.0, guard=2):
        self.threshold, self.guard = float(threshold), int(guard)
        self.enabled = False
        self.ref = None                                            # niveau moyen récent de l'erreur de prédiction
        self.hold = 3 * self.SLICE                                 # retard : de quoi connaître le voisinage à venir
        self.tail = np.zeros(self.hold, dtype=np.complex64)
        self.before = np.zeros(self.ORDER, dtype=np.complex64)     # derniers échantillons déjà sortis
        self.past = np.zeros(2, dtype=np.float64)                  # moyennes des deux tranches précédentes
        self.coeffs = np.zeros(self.ORDER, dtype=np.complex128)    # prédicteur en service
        self.blanked = 0

    def _predictor(self, z):
        """Coefficients a tels que z[n] soit proche de la somme des a[k].z[n-1-k] (équations de Yule-Walker)."""
        p = self.ORDER
        z = z.astype(np.complex128)
        r = np.array([np.vdot(z[:len(z) - k], z[k:]) for k in range(p + 1)])      # r[k] = somme conj(z[n]).z[n+k]
        if r[0].real <= 0:
            return np.zeros(p, dtype=np.complex128)
        R = np.array([[r[i - j] if i >= j else np.conj(r[j - i]) for j in range(p)] for i in range(p)])
        R += np.eye(p) * (self.LOADING * r[0].real)                # un peu de régularisation : toujours soluble
        try:
            a = np.linalg.solve(R, r[1:])
        except np.linalg.LinAlgError:
            return np.zeros(p, dtype=np.complex128)
        return a * self.DAMPING ** np.arange(1, p + 1)             # prédiction qui s'éteint : jamais d'emballement

    def process(self, x):
        buf = np.concatenate([self.tail, x])
        s, p = self.SLICE, self.ORDER
        n = (len(buf) - self.hold) // s * s                        # on sort un nombre entier de tranches
        if n <= 0:
            self.tail = buf
            return buf[:0]
        if self.enabled:
            full = np.concatenate([self.before, buf[:n + 2 * s]]).astype(np.complex128)
            a = self.coeffs                                        # tirés du bloc précédent, une fois nettoyé
            err = full[p:].copy()                                  # erreur de prédiction, alignée sur buf
            for k in range(p):
                err -= a[k] * full[p - 1 - k:len(full) - 1 - k]
            direct = np.abs(full[p:])
            mag = np.abs(err)
            gain = float(direct.mean() / (mag.mean() + 1e-30))     # gain de prédiction : > 1 si des signaux forts sont là
            threshold = max(self.threshold, self.MIN_RESIDUAL_THRESHOLD)
            if gain < self.MIN_GAIN:                               # rien de fort ni de prévisible : le signal brut est le
                mag, threshold = direct, self.threshold            # meilleur témoin (l'erreur de prédiction étale les impulsions)
            means = mag.reshape(-1, s).mean(axis=1)
            all_means = np.concatenate([self.past, means])         # ..., j-2, j-1, j, j+1, j+2
            k = len(means) - 2
            level = np.median(np.stack([all_means[i:i + k] for i in range(5)]), axis=0)
            self.past = np.concatenate([self.past, means[:k]])[-2:]
            now = float(np.median(level))
            self.ref = now if self.ref is None else self.ref + 0.2 * (now - self.ref)
            level = np.maximum(np.repeat(level, s), 0.25 * self.ref) + 1e-30
            m = mag[:n]
            high = m > threshold * level
            if high.any():
                low = m > max(0.5 * threshold, 1.5) * level        # traîne de l'impulsion : encore anormalement fort
                run = np.cumsum(np.concatenate([[low[0]], low[1:] & ~low[:-1]]))      # numéro de chaque passage fort
                keep = np.bincount(run[high], minlength=run[-1] + 1) > 0              # ... contenant une vraie pointe
                mask = low & keep[run]
                mask = np.convolve(mask, np.ones(2 * self.guard + 1), "same") > 0.5
                count = int(mask.sum())
                if 0 < count <= self.MAX_FRACTION * n:
                    full = self._fill(full, mask, a)
                    buf = buf.copy()
                    buf[:n] = full[p:p + n]
                    self.blanked += count
            if n >= 8 * p:                                         # prédicteur du prochain bloc : sur le signal nettoyé
                self.coeffs = self._predictor(buf[:n])
        self.before = np.concatenate([self.before, buf[:n]])[-p:]
        self.tail = buf[n:]
        return buf[:n]

    def _fill(self, full, mask, a):
        """Rebouche les passages marqués de `full` (décalé de ORDER par rapport au masque)."""
        p, n = self.ORDER, len(mask)
        edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
        back = np.conj(a)
        idx = np.arange(len(full))
        good = np.ones(len(full), dtype=bool)
        good[p:p + n] = ~mask
        for start, stop in zip(edges[0::2] + p, edges[1::2] + p):  # [start, stop) dans `full`
            length = stop - start
            if length > self.MAX_GAP or stop + p > len(full):
                gap = idx[start:stop]
                full[start:stop] = (np.interp(gap, idx[good], full.real[good]) + 1j * np.interp(gap, idx[good], full.imag[good]))
                continue
            fwd = np.empty(length + p, dtype=np.complex128)
            fwd[:p] = full[start - p:start]
            for i in range(length):                                # vers l'avant, à partir des échantillons d'avant
                fwd[p + i] = np.dot(a, fwd[i:p + i][::-1])
            bwd = np.empty(length + p, dtype=np.complex128)
            bwd[length:] = full[stop:stop + p]
            for i in range(length - 1, -1, -1):                    # vers l'arrière, à partir de ceux d'après
                bwd[i] = np.dot(back, bwd[i + 1:i + 1 + p])
            w = (np.arange(length) + 1.0) / (length + 1.0)
            full[start:stop] = (1.0 - w) * fwd[p:] + w * bwd[:length]
        return full


class LineEnhancer:
    """Filtre adaptatif NLMS en prédicteur linéaire.

    Le filtre essaie de prédire l'échantillon courant à partir d'échantillons
    plus anciens (retardés de `delay`).  Seul ce qui est PRÉVISIBLE sur cette
    durée peut être prédit :

      * avec un long retard, seules les porteuses pures restent prévisibles ;
        la sortie « erreur » (signal - prédiction) est donc le signal débarrassé
        des porteuses : c'est le notch automatique (mode "notch") ;
      * avec un retard court, la voix et la télégraphie restent prévisibles mais
        pas le souffle ; on garde alors la prédiction (mode "enhance").

    Les coefficients sont mis à jour par blocs de `block` échantillons (LMS par
    blocs normalisé), ce qui évite une boucle Python par échantillon.
    """

    def __init__(self, ntaps=64, delay=64, mu=0.5, leak=1e-4, mode="notch", block=8):
        self.ntaps, self.delay, self.mu, self.leak = ntaps, delay, mu, leak
        self.mode, self.block = mode, block
        self.enabled = False
        self.reset()

    def reset(self):
        self.w = np.zeros(self.ntaps, dtype=np.float64)
        self.hist = np.zeros(self.ntaps + self.delay - 1, dtype=np.float64)

    def process(self, x):
        if not self.enabled or len(x) == 0:
            return x
        x64 = x.astype(np.float64)
        buf = np.concatenate([self.hist, x64])
        # U[t] = les ntaps échantillons qui précèdent x[t] d'au moins `delay`
        U = np.lib.stride_tricks.sliding_window_view(buf, self.ntaps)[:len(x64)]
        y = np.empty_like(x64)
        w, B = self.w, self.block
        for i in range(0, len(x64), B):
            Ub = U[i:i + B]
            yb = Ub @ w                                   # prédiction
            eb = x64[i:i + B] - yb                        # erreur
            y[i:i + B] = yb
            power = np.einsum("ij,ij->", Ub, Ub) + 1e-9
            w = (1 - self.leak) * w + self.mu * (Ub.T @ eb) / power   # pas normalisé : stable pour mu < 2
        self.w = w
        self.hist = buf[len(buf) - len(self.hist):]
        out = (x64 - y) if self.mode == "notch" else y
        return out.astype(np.float32)


class AutoNotch:
    """Notch automatique : retire les porteuses parasites (sifflements) sans toucher à la voix.

    Une porteuse parasite est FIXE et PERMANENTE : pendant une demi-seconde elle reste à la même
    fréquence, sans interruption.  Une voix ne l'est jamais : ses harmoniques glissent avec
    l'intonation et s'éteignent entre les syllabes ; la télégraphie et les modes numériques non plus.

    On découpe le son en trames de 82 ms (pas de 20 ms) et, pour chaque fréquence, on retient le
    MINIMUM de la puissance sur la dernière demi-seconde.  Ce minimum reste élevé pour une porteuse
    et tombe au niveau du bruit pour tout le reste.  Les fréquences dont le minimum dépasse nettement
    celui de leurs voisines sont des porteuses : on les ramène au niveau de leur voisinage du moment
    (on ne creuse pas un trou, on rabote ce qui dépasse), puis on recolle les trames.

    L'ancien notch (filtre adaptatif LMS) apprenait à prédire tout ce qui est périodique sur 5 ms, donc
    aussi les voyelles : sur une voix seule il ne laissait presque rien.  Contrepartie du nouveau : une
    porteuse disparaît en une demi-seconde environ (le temps d'être sûr que c'en est une) et le son est
    retardé de 60 ms quand le notch est en service.
    """
    FRAME_S, HOP_DIV = 0.082, 4
    MEMORY_S = 0.5                 # durée pendant laquelle une porteuse doit rester présente
    WIDTH_HZ = 250.0               # voisinage servant de référence, de part et d'autre
    ON_DB, OFF_DB = 10.0, 6.0      # écart au voisinage pour retenir une porteuse, puis pour la garder
    STEADY = 0.4                   # le minimum doit atteindre 40 % de la moyenne : niveau constant

    # Morse posé sur une voix (`keyed`) : la note s'interrompt sans cesse, mais elle sort toujours du même oscillateur.  Suivie
    # pendant 2,5 s, sa phase reste celle d'une onde pure : ramenée à zéro hertz, elle s'additionne.  Celle d'une voix tourne au gré
    # de l'intonation et s'annule.  La part qui s'additionne vaut, pour du morse, la part du temps où la clé est baissée (près de
    # la moitié) ; pour une voix, quelques centièmes.
    KEYED_S = 2.5
    KEYED_ON, KEYED_OFF = 0.30, 0.20
    KEYED_HOLD_S = 1.5             # une note reconnue le reste ce temps après le dernier signe
    KEYED_REACH = 10               # le rabot s'étend au plus à ce nombre de points (12 Hz) de part et d'autre

    def __init__(self, fs):
        self.fs = float(fs)
        self.nfft = 1 << int(round(np.log2(self.fs * self.FRAME_S)))
        self.hop = self.nfft // self.HOP_DIV
        n = np.arange(self.nfft)
        self.win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * n / self.nfft))
        self.norm = 0.5
        self.frames = max(int(round(self.MEMORY_S * self.fs / self.hop)), 4)
        self.half = max(int(round(self.WIDTH_HZ / (self.fs / self.nfft))), 4)
        self.enabled = self.keyed = False
        self.keyed_frames = int(round(self.KEYED_S * self.fs / self.hop))
        self.reset()

    def reset(self):
        nb = self.nfft // 2 + 1
        self.inbuf = np.zeros(self.nfft - self.hop)
        self.ola = np.zeros(self.nfft)
        self.pending = np.zeros(0)
        self.smooth = None
        self.past = np.zeros((self.keyed_frames, nb), np.complex64)        # trames récentes, pour suivre la phase
        self.forget_keys()                                         # keys : point de la FFT -> [trames restantes, Hz] ; tones : pour l'affichage
        self.ring = np.full((self.frames, nb), np.inf)             # puissances récentes : une ligne par trame
        self.at = 0
        self.seen = 0
        self.mask = np.zeros(nb, dtype=bool)
        self.carriers = []                                         # fréquences des porteuses retirées (Hz), pour l'affichage

    def _neighbourhood(self, v):
        """Niveau médian du voisinage de chaque fréquence (± WIDTH_HZ)."""
        h = self.half
        padded = np.concatenate([v[h:0:-1], v, v[-2:-h - 2:-1]])
        return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * h + 1), axis=1)

    def forget_keys(self):
        self.past_at = self.past_seen = 0
        self.past[:] = 0
        self.keys, self.tones = {}, []

    def coherence(self, k):
        """Part de l'énergie récente des points `k` qui tient à une onde pure, et sa fréquence : (part, Hz)."""
        n = self.keyed_frames
        rows = np.roll(self.past, -self.past_at, axis=0)[:, k]
        size = 4 * n
        S = np.abs(np.fft.fft(rows, size, axis=0)) ** 2
        best = S.argmax(axis=0)
        part = S[best, np.arange(len(k))] / (n * np.sum(np.abs(rows) ** 2, axis=0) + 1e-30)
        turn = best / size - k * self.hop / self.nfft              # tours par pas, comptés depuis le centre du point
        turn -= np.round(turn)
        return part, (k + turn * self.nfft / self.hop) * self.fs / self.nfft

    def _find_keys(self):
        """Cherche les notes de morse parmi les fréquences les plus fortes des dernières secondes."""
        power = np.mean(np.abs(self.past) ** 2, axis=0)
        ref = self._neighbourhood(power) + 1e-30
        k = np.flatnonzero((power[1:-1] > 4.0 * ref[1:-1]) & (power[1:-1] >= power[:-2]) & (power[1:-1] > power[2:])) + 1
        k = k[np.argsort(-power[k])][:12]
        if len(k):
            part, hz = self.coherence(k)
            for i, p, f in zip(k, part, hz):
                known = [j for j in self.keys if abs(j - i) <= 2]
                if p > (self.KEYED_OFF if known else self.KEYED_ON):
                    for j in known:
                        del self.keys[j]
                    self.keys[int(i)] = [int(self.KEYED_HOLD_S * self.fs / self.hop), float(f)]

    def _keyed_gain(self, X, P):
        """Gain qui rabote les notes de morse, ou None."""
        self.past[self.past_at] = X
        self.past_at = (self.past_at + 1) % self.keyed_frames
        self.past_seen += 1
        for j in [j for j, v in self.keys.items() if v[0] <= 0]:
            del self.keys[j]
        for v in self.keys.values():
            v[0] -= 1
        if self.past_seen >= self.keyed_frames // 2 and self.past_seen % 5 == 0:
            self._find_keys()
        self.tones = sorted(v[1] for v in self.keys.values())
        if not self.keys:
            return None
        spots = list(self.keys)
        mask = np.zeros(len(P), dtype=bool)
        for s in spots:
            mask[max(s - self.KEYED_REACH, 0):s + self.KEYED_REACH + 1] = True
        now = self._neighbourhood(np.where(mask, 0.0, P)) * 2.0 + 1e-30
        G = np.ones(len(P))
        for s in spots:                                            # depuis la note, tant que ça dépasse du voisinage
            for step in (-1, 1):
                for j in range(self.KEYED_REACH + 1):
                    i = s + step * j
                    if not 0 <= i < len(P) or (j > 2 and P[i] <= now[i]):
                        break
                    G[i] = min(1.0, np.sqrt(now[i] / (P[i] + 1e-30)))
        return G

    def _gain(self, P):
        self.smooth = P.copy() if self.smooth is None else 0.5 * self.smooth + 0.5 * P
        self.ring[self.at] = self.smooth
        self.at = (self.at + 1) % self.frames
        self.seen += 1
        if self.seen < self.frames:                                # pas encore une demi-seconde d'écoute
            return None
        low = self.ring.min(axis=0)                                # ce qui est resté présent tout du long
        ref = np.maximum(self._neighbourhood(low), 0.01 * np.median(low)) + 1e-30
        steady = low > self.STEADY * self.ring.mean(axis=0)        # niveau constant : une voyelle tenue varie, pas une porteuse
        on, off = 10.0 ** (self.ON_DB / 10.0), 10.0 ** (self.OFF_DB / 10.0)
        self.mask = ((low > on * ref) | (self.mask & (low > off * ref))) & steady
        if not self.mask.any():
            self.carriers = []
            return None
        wide = np.convolve(self.mask, np.ones(3), "same") > 0.5    # un point de marge de chaque côté
        now = self._neighbourhood(np.where(wide, 0.0, self.smooth)) * 2.0 + 1e-30    # voisinage du moment, porteuses exclues
        G = np.ones(len(P))
        G[wide] = np.minimum(1.0, np.sqrt(now[wide] / (P[wide] + 1e-30)))
        peaks = np.flatnonzero(self.mask & (low >= np.roll(low, 1)) & (low > np.roll(low, -1)))
        self.carriers = [float(k * self.fs / self.nfft) for k in peaks[:8]]
        return G

    def process(self, x):
        if not (self.enabled or self.keyed) or len(x) == 0:
            return x
        data = np.concatenate([self.pending, np.asarray(x, dtype=np.float64)])
        nframes = len(data) // self.hop
        out = np.empty(nframes * self.hop)
        for f in range(nframes):
            frame = np.concatenate([self.inbuf, data[f * self.hop:(f + 1) * self.hop]])
            self.inbuf = frame[self.hop:]
            X = np.fft.rfft(frame * self.win)
            P = X.real ** 2 + X.imag ** 2
            K = self._keyed_gain(X, P) if self.keyed else None
            G = self._gain(P) if self.enabled else None
            if K is not None:
                G = K if G is None else np.minimum(G, K)
            self.ola += np.fft.irfft(X if G is None else X * G, self.nfft) * self.win
            out[f * self.hop:(f + 1) * self.hop] = self.ola[:self.hop] * self.norm
            self.ola = np.concatenate([self.ola[self.hop:], np.zeros(self.hop)])
        self.pending = data[nframes * self.hop:]
        return out.astype(np.float32)


def expint_e1(x):
    """Exponentielle intégrale E1(x), x > 0 (Abramowitz & Stegun 5.1.53 et 5.1.56)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    s = x <= 1.0
    xs = np.maximum(x[s], 1e-300)
    out[s] = (-np.log(xs) - 0.57721566 + xs * (0.99999193 + xs * (-0.24991055 + xs * (
        0.05519968 + xs * (-0.00976004 + xs * 0.00107857)))))
    xl = x[~s]
    num = xl ** 4 + 8.5733287401 * xl ** 3 + 18.0590169730 * xl ** 2 + 8.6347608925 * xl + 0.2677737343
    den = xl ** 4 + 9.5733223454 * xl ** 3 + 25.6329561486 * xl ** 2 + 21.0996530827 * xl + 3.9584969228
    out[~s] = num / den * np.exp(-xl) / xl
    return out


class SpectralNR:
    """Réduction de bruit par gain spectral (soustraction spectrale, Wiener, MMSE-LSA).

    Principe : on découpe l'audio en trames de 20 ms qui se recouvrent, on passe
    chaque trame en fréquence (FFT), on multiplie chaque case par un gain entre
    `floor` et 1 selon qu'elle contient surtout du bruit ou surtout du signal,
    puis on revient en temps et on recolle les trames.

    Deux estimations sont nécessaires à chaque trame et pour chaque case :
      * la puissance du BRUIT, suivie en continu par la méthode MCRA
        (Cohen & Berdugo, 2002) : le minimum récent du spectre lissé indique
        le niveau de bruit, et on ne met à jour l'estimation que là où la
        parole semble absente ;
      * le rapport signal/bruit « a priori », par l'approche « décision
        dirigée » d'Ephraim et Malah (1984), qui lisse le gain dans le temps
        et évite le « bruit musical » de la soustraction spectrale simple.
    """

    METHODS = ("lsa", "wiener", "specsub")

    def __init__(self, fs, nfft=256, method="lsa", reduction_db=18.0):
        self.fs, self.nfft, self.hop = fs, nfft, nfft // 4
        self.method, self.reduction_db = method, reduction_db
        self.enabled = False
        n = np.arange(nfft)
        self.win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * n / nfft))   # racine de Hann, périodique
        self.norm = 1.0 / 2.0                    # somme des fenêtres de Hann à 75 % de recouvrement
        self.reset()

    def reset(self):
        nb = self.nfft // 2 + 1
        self.inbuf = np.zeros(self.nfft - self.hop, dtype=np.float64)
        self.ola = np.zeros(self.nfft, dtype=np.float64)
        self.pending = np.zeros(0, dtype=np.float64)
        self.noise = None
        self.S = self.Smin = self.Stmp = None
        self.p = np.zeros(nb)
        self.G_prev = np.ones(nb)
        self.gamma_prev = np.ones(nb)
        self.frame = 0
        self.sub = max(int(0.4 * self.fs / self.hop), 4)     # fenêtre de recherche du minimum ~0,8 s

    def _gain(self, P):
        if self.noise is None:                                # première trame : tout est du bruit
            self.noise = P.copy(); self.S = P.copy(); self.Smin = P.copy(); self.Stmp = P.copy()
        # --- estimation du bruit (MCRA)
        self.S = 0.8 * self.S + 0.2 * P
        self.Smin = np.minimum(self.Smin, self.S)
        self.Stmp = np.minimum(self.Stmp, self.S)
        self.frame += 1
        if self.frame % self.sub == 0:
            self.Smin = np.minimum(self.Stmp, self.S)
            self.Stmp = self.S.copy()
        # parole probablement présente : spectre lissé OU trame courante bien au-dessus du minimum
        present = (self.S > 5.0 * self.Smin) | (P > 12.0 * self.Smin)
        self.p = np.maximum(present, 0.8 * self.p)            # détection immédiate, relâchement lent
        a = 0.95 + 0.05 * self.p                              # parole présente -> on fige l'estimation
        self.noise = a * self.noise + (1 - a) * P
        # --- gain
        floor = 10.0 ** (-self.reduction_db / 20.0)
        gamma = np.minimum(P / (self.noise + 1e-20), 1e3)     # SNR a posteriori
        if self.method == "specsub":
            G = np.sqrt(np.maximum(1.0 - 2.0 / np.maximum(gamma, 1e-6), 0.0))
        else:
            xi = 0.98 * self.G_prev ** 2 * self.gamma_prev + 0.02 * np.maximum(gamma - 1.0, 0.0)
            xi = np.maximum(xi, 10.0 ** (-25 / 10.0))         # SNR a priori (décision dirigée)
            G = xi / (1.0 + xi)                               # filtre de Wiener
            if self.method == "lsa":
                v = np.maximum(G * gamma, 1e-8)
                G = G * np.exp(0.5 * expint_e1(v))            # MMSE-LSA (Ephraim & Malah, 1985)
        G = np.clip(G, floor, 1.0)
        self.G_prev, self.gamma_prev = G, gamma
        return G

    def process(self, x):
        if not self.enabled or len(x) == 0:
            return x
        data = np.concatenate([self.pending, x.astype(np.float64)])
        nframes = len(data) // self.hop
        out = np.empty(nframes * self.hop, dtype=np.float64)
        for f in range(nframes):
            chunk = data[f * self.hop:(f + 1) * self.hop]
            frame = np.concatenate([self.inbuf, chunk])
            self.inbuf = frame[self.hop:]
            X = np.fft.rfft(frame * self.win)
            G = self._gain(X.real ** 2 + X.imag ** 2)
            self.ola += np.fft.irfft(X * G, self.nfft) * self.win
            out[f * self.hop:(f + 1) * self.hop] = self.ola[:self.hop] * self.norm
            self.ola = np.concatenate([self.ola[self.hop:], np.zeros(self.hop)])
        self.pending = data[nframes * self.hop:]
        return out.astype(np.float32)
