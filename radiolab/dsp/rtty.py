"""RTTY (télétype) : 45,45, 50 ou 75 bauds, deux fréquences, cinq bits par caractère (code ITA2).

Chaque caractère est émis seul : un bit de départ (fréquence basse), cinq bits de données, puis la fréquence haute
pendant UN BIT AU MOINS.  La durée de ce repos n'est pas fixée : 1, 1,5 ou 2 bits pour une machine, plusieurs
secondes quand l'opérateur cherche ses touches.  Un décodeur qui attend une cadence régulière ne lit donc rien de
ce qui est tapé au clavier.  Ici :

1. le spectre moyen donne les paires de raies possibles (écart demandé, à ±`search` Hz de la fréquence choisie) ;
2. chaque fréquence a son filtre adapté (un bit) et son propre niveau, suivi dans le temps : si l'évanouissement
   efface l'une des deux, la lecture continue sur l'autre ;
3. on cherche la suite « repos, caractère, repos, caractère... » la plus vraisemblable (programmation dynamique),
   avec une préférence, sans obligation, pour la cadence d'une machine ;
4. le signal qu'aurait donné le texte lu est comparé au signal reçu : tant qu'ils ne se ressemblent pas assez, rien
   n'est écrit.  C'est aussi ce qui choisit le sens (mark en haut ou en bas) et la vitesse.
"""
import collections

import numpy as np

from .baseband import Baseband

# Baudot / ITA2 : l'indice est la valeur des 5 bits, premier bit émis = poids faible
LETTERS = "\x00E\nA SIU\rDRJNFCKTZLWHYPQOBG\x0eMXV\x0f"
FIGURES = "\x003\n- '87\r\x054\x07,!:(5+)2#6019?&\x0e./=\x0f"
FIGS, LTRS, SPACE = 27, 31, 4

M = 16                                    # pas de calcul par bit
CHAR = 7 * M                              # un caractère : départ, 5 bits, 1 bit de repos au moins
SAME = np.log(0.9 / 3) - np.log(32)       # coût d'un caractère qui suit à la cadence d'une machine (3 pas possibles)...
FREE = np.log(0.1 / 64) - np.log(32)      # ... ou à n'importe quel autre moment
GAPS = (0, 7, 8, 16)                      # repos au-delà du premier bit : 1 ; 1,42 ; 1,5 et 2 bits en tout
TRUST = 12.0                               # rapport signal/bruit par bit supposé, au plus (9 dB) : au-delà, tous les calages à un
LIMIT = 16.0                              # quart de bit près paraîtraient parfaits, et un seul parasite déciderait de tout


def log_i0(x):
    """Logarithme de la fonction de Bessel I0 (approximation continue, juste à 0,03 près)."""
    return np.where(x < 3.75, x * x / 4 / (1 + x * x / 30), x - 0.5 * np.log(2 * np.pi * np.maximum(x, 1.0)) + 0.03)


def smooth(v, half):
    """Moyenne glissante centrée de ±`half` pas (fenêtre réduite aux bords)."""
    c = np.concatenate([[0.0], np.cumsum(v)])
    i = np.arange(len(v))
    a, b = np.maximum(i - half, 0), np.minimum(i + half + 1, len(v))
    return (c[b] - c[a]) / (b - a)


def tone_level(r2, noise, half):
    """Niveau (carré) d'une fréquence quand elle est émise : moyenne pondérée par la puissance elle-même."""
    return np.maximum(smooth(r2 * r2, half) / (smooth(r2, half) + 1e-30) - 3.0 * noise, 0.05 * noise)


def bit_evidence(hi, lo, noise, half=10 * M):
    """Log-vraisemblance « fréquence haute » contre « fréquence basse » pour un bit commençant à chaque pas."""
    a, b = tone_level(hi, noise, half), tone_level(lo, noise, half)
    s2 = np.maximum(noise, np.maximum(a, b) / TRUST) / 2.0                # noise = E|bruit|² = 2 sigma²
    v = (log_i0(np.sqrt(a * hi) / s2) - a / (2 * s2)) - (log_i0(np.sqrt(b * lo) / s2) - b / (2 * s2))
    return np.clip(v, -LIMIT, LIMIT), a, b


def best_path(v, follows=False):
    """Caractères les plus vraisemblables : liste de débuts (en pas), pour les évidences `v` (positif = repos).

    `follows` : un caractère déjà lu finit au pas 0 (le suivant est donc attendu à la cadence habituelle)."""
    n = len(v) - 6 * M                                                    # derniers débuts dont les 7 bits sont reçus
    if n <= 0:
        return []
    h = 0.5 * v
    char = -h[:n] + h[6 * M:6 * M + n]
    for k in range(1, 6):
        char = char + np.abs(h[k * M:k * M + n])
    size = n + CHAR                                                       # ces caractères finissent jusqu'ici
    # repos : chaque pas compte pour 1/M de bit, mesuré par la fenêtre centrée sur lui (rien au-delà de ce qui est reçu)
    c = np.concatenate([np.full(M // 2, h[0]), h, np.zeros(size)])[:size] / M
    rest = np.concatenate([[0.0], np.cumsum(c)])[:size]                   # somme jusqu'au pas t
    end = np.full(size, -1e9)                                             # meilleur chemin finissant un caractère au pas t
    begin = np.full(size, -1e9)                                           # meilleur chemin commençant un caractère au pas t
    prev = np.full(size, -1, dtype=np.int64)                              # fin du caractère précédent, pour ce début
    end[0] = 0.0 if follows else -1e9
    top, arg = 0.0, -1                                                    # meilleur « repos » courant, ramené au pas 0
    for t0 in range(0, size, CHAR):
        s = np.arange(t0, min(t0 + CHAR, size))
        if t0 >= CHAR:
            done = s[s - CHAR < n]
            end[done] = begin[done - CHAR] + char[done - CHAR]
        w = np.concatenate([[top], end[s] - rest[s]])                     # rester au repos depuis la fin d'un caractère
        run = np.maximum.accumulate(w)
        new = np.concatenate([[True], w[1:] > run[:-1]])
        who = np.maximum.accumulate(np.where(new, np.arange(len(w)), 0))
        origin = np.where(who == 0, arg, t0 + who - 1)
        idle = run[1:] + rest[s] + FREE
        best, src = idle, origin[1:]
        for g in GAPS:                                                    # cadence de machine, à un pas près
            for j in (g - 1, g, g + 1):
                e = s - j
                if j < 0:
                    continue
                x = np.where(e >= 0, end[np.maximum(e, 0)] + rest[s] - rest[np.maximum(e, 0)], -1e9) + SAME
                better = x > best
                best, src = np.where(better, x, best), np.where(better, e, src)
        begin[s], prev[s] = best, src
        top, arg = float(run[-1]), int(origin[-1])
    # fin du chemin : au repos, ou au milieu d'un caractère encore incomplet
    e = int(np.argmax(end + rest[-1] - rest))
    last = end[e] + rest[-1] - rest[e]
    if last <= rest[-1]:
        return []
    starts = []
    while e >= CHAR:
        s = e - CHAR
        starts.append(s)
        e = int(prev[s])
    return starts[::-1]


# Fréquence des caractères dans un texte (anglais, français, allemand, trafic amateur), pour un code tiré parmi 32.
# Sert UNIQUEMENT à juger si ce qui est lu ressemble à un message ; jamais à choisir une lettre plutôt qu'une autre.
def _frequencies():
    usual = dict(zip("ETAONISRHLDCUMFPGWYBVKXJQZ", (100, 70, 65, 60, 65, 60, 55, 60, 30, 35, 35, 35, 30, 25, 25, 20, 18,
                                                    18, 15, 15, 12, 15, 10, 5, 12, 6)))
    usual.update({" ": 140, "\r": 15, "\n": 15})
    letters = np.array([usual.get(c, 1) for c in LETTERS], float)
    figures = np.array([80 if c.isdigit() else 140 if c == " " else 15 if c in "\r\n-./?:,()+" else 1 for c in FIGURES], float)
    letters[[FIGS, LTRS]], figures[[FIGS, LTRS]] = 20, (20, 60)
    return np.log(32 * letters / letters.sum()), np.log(32 * figures / figures.sum())


LOG_LETTERS, LOG_FIGURES = _frequencies()

# Ouverture : ressemblance exigée selon le nombre de caractères (mesurée sur voix, morse, PSK, FT8, WSPR, télégraphie
# quelconque, NAVTEX : 0,97 au plus sur un signal réel ; un RTTY à -8 dB dépasse 1,04).
OPEN = {6: 1.05, 9: 1.02, 12: 0.99, 18: 0.97, 24: 0.96}
DISTINCT = {6: 4, 9: 5, 12: 7, 18: 8, 24: 9}  # caractères différents, au moins : un motif répété n'est pas un texte
CLOSE = 0.68
GENUINE = 0.25                            # un vrai télétype donne 0,7 en moyenne, des bits quelconques -1
BALANCE = 0.06                            # les deux fréquences doivent exister : 12 dB d'écart au plus


class Reading:
    """Ce que donne la lecture d'un morceau de signal : débuts des caractères, codes, et de quoi les juger."""

    def __init__(self, mark, space, noise, first=0, follows=False):
        self.v, a, b = bit_evidence(mark, space, noise)
        self.starts = np.array(best_path(self.v[first:], follows), dtype=np.int64) + first
        s = self.starts
        n = len(s)
        bits = self.v[s[:, None] + M * np.arange(1, 6)] > 0 if n else np.zeros((0, 5), bool)
        self.bits = bits
        self.codes = bits @ (1 << np.arange(5)) if n else np.zeros(0, np.int64)
        # signal qu'aurait donné chaque caractère (+1 = repos), vu par la même fenêtre d'un bit
        wave = np.concatenate([-np.ones((n, 1)), np.where(bits, 1.0, -1.0), np.ones((n, 2))], axis=1).repeat(M, axis=1)
        c = np.concatenate([np.zeros((n, 1)), np.cumsum(wave, axis=1)], axis=1)
        p = (c[:, M:M + 6 * M + 1] - c[:, :6 * M + 1]) / M
        d = (mark - space) / (mark + space + 1e-30)
        q = d[s[:, None] + np.arange(6 * M + 1)] if n else p
        self.fit = np.stack([(p * q).sum(1), (q * q).sum(1), (p * p).sum(1)], axis=1)
        self.balance = np.minimum(a[s], b[s]) / np.maximum(a[s], b[s]) if n else np.zeros(0)
        # un caractère à cheval sur le bruit (juste avant ou après l'émission) a des bits sans aucune puissance
        bit = s[:, None] + M * np.arange(7)
        self.solid = np.mean(np.maximum(mark[bit], space[bit]) > 0.05 * np.maximum(a[bit], b[bit]), axis=1) > 0.6 if n else np.zeros(0, bool)

    def rows(self, figures=False, unshift=True, before=None):
        """Une ligne par caractère : trois sommes de ressemblance, vraisemblance du texte, équilibre, code, repos avant lui."""
        out = []
        for s, f, bal, code in zip(self.starts, self.fit, self.balance, self.codes):
            gap = 99.0 if before is None else s - before
            before = s + CHAR
            out.append((f[0], f[1], f[2], (LOG_FIGURES if figures else LOG_LETTERS)[code], bal, code, gap))
            figures = code == FIGS or (figures and code != LTRS and not (unshift and code == SPACE))
        return out


def likeness(rows):
    """Ressemblance d'une suite de caractères avec un vrai message (1 environ pour un RTTY net)."""
    a = np.array([r for r in rows if r[5] not in (0, LTRS)])               # les « blancs » de remplissage ne prouvent rien
    if not len(a):
        return 0.0
    f = a[:, :3].sum(0)
    return float(f[0] / np.sqrt(f[1] * f[2] + 1e-30) + 0.2 * np.clip(a[:, 3].mean(), -0.6, 0.6))


def genuine(rows):
    """Est-ce une machine télétype, ou des bits sans départ ni repos (transmission synchrone, souvent chiffrée) ?

    Un télétype garde toujours le même repos entre deux lettres, et un opérateur s'arrête n'importe quand.  Dans des
    bits quelconques, les faux « repos » valent 0, 1, 2 ou 3 bits juste, au hasard.  Positif = télétype."""
    a = np.array([r for r in rows if r[5] not in (0, LTRS)]).reshape(-1, 7)
    if not len(a):
        return 0.0
    g = a[:, 6]
    short = g[g < 3.7 * M]
    usual = max((np.count_nonzero(np.abs(short - v) <= 1.5) for v in np.unique(short)), default=0)
    whole = np.count_nonzero(np.abs(short - M * np.round(short / M)) <= 2.0)
    doubtful = min(len(short) - usual, whole)
    return float(np.clip(a[:, 3].mean(), -1.0, 0.6) + 3.0 * (0.2 - doubtful / len(a)))


def convincing(rows, least=6):
    """(marge au-dessus du seuil, premier caractère) du morceau le plus convaincant d'au moins `least` caractères, ou None."""
    keep = [i for i, r in enumerate(rows) if r[5] not in (0, LTRS)]
    a = np.array([rows[i] for i in keep]).reshape(-1, 7)
    best = None
    for k, limit in OPEN.items():
        for i in range(len(a) - k + 1 if k >= least else 0):
            w = a[i:i + k]
            count = np.bincount(w[:, 5].astype(int))
            if np.median(w[:, 4]) < BALANCE or np.count_nonzero(count) < DISTINCT[k] or count.max() > 0.45 * k:
                continue                                                  # une seule fréquence, ou toujours la même lettre
            same = w[1:, 5] == w[:-1, 5]
            if genuine(w) < GENUINE or np.any(same[2:] & same[1:-1] & same[:-2]):       # ou quatre fois de suite la même lettre
                continue
            m = likeness(w) - limit
            if m > 0 and (best is None or m > best[0]):
                best = (m, keep[i])
    return best


class RTTYDecoder:
    """RTTY : trouve seul la fréquence exacte, le sens et, si on lui en donne plusieurs, la vitesse et l'écart.

    `center` est le milieu des deux fréquences, cherché à ±`search` Hz.  `baud` et `shift` : une valeur ou une liste."""
    KEEP_S = 9.0                                                  # signal gardé pour la recherche
    AHEAD = 29                                                    # bits attendus avant d'écrire un caractère (0,6 s à 45 bauds)
    LANES = 3                                                     # essais par recherche (une par seconde)

    def __init__(self, fs=8000.0, center=1000.0, baud=45.45, emit=None, mark_high=True, shift=170.0, search=100.0):
        self.bauds = tuple(float(b) for b in np.atleast_1d(baud))
        self.shifts = tuple(float(s) for s in np.atleast_1d(shift))
        if any(not np.isfinite(s) or s <= 0 for s in self.shifts):
            raise ValueError("RTTY shift must be a positive finite frequency")
        self.shift, self.baud = self.shifts[0], self.bauds[0]
        self.emit, self.mark_high, self.search = emit, bool(mark_high), float(search)
        half = max(self.shifts) / 2 + self.search + 4.0 * max(self.bauds)
        self.bb = Baseband(float(fs), float(center), half, 150.0, min_fs_out=2.0 * half + 200.0)
        self.fs_d = self.bb.fs_out
        self.z = np.zeros(0, dtype=np.complex128)
        self.z0 = 0                                               # numéro du premier échantillon gardé
        self.lane = None                                          # (vitesse, fréquence de repos, fréquence de travail) en lecture
        self.anchor = 0.0                                         # tout ce qui précède est déjà lu
        self.follows = False                                      # un caractère finit exactement à `anchor`
        self.recent = collections.deque(maxlen=40)                # derniers caractères, pour juger les suivants
        self.pause, self.delay = 0.0, 15.0                         # pas de nouvelle recherche avant cet instant ; attente suivante (s)
        self.bad = 0
        self.last_char = 0.0
        self.turn = 0
        self._since = 0
        self._since_search = 0
        self.figures = False
        self.space_seen = False                                   # une espace vient de passer pendant une suite de chiffres
        self.unshift = self.shift < 300                           # l'espace ramène aux lettres (usage amateur ; pas les bulletins)
        self.unshift_score = 0.0
        self.pull = [0j, 0j]                                      # accord fin des deux fréquences
        self.q = 0.0
        self.history = collections.deque(maxlen=1500)
        self.thr_db = None
        self._out = []

    # ------------------------------------------------------------------------------------------------ interface
    def status(self):
        if self.lane is None and self.z0 + len(self.z) < self.pause:
            return "RTTY : ce signal n'est pas du télétype en clair (rien n'est affiché)"
        if self.lane is None:
            return "RTTY : recherche autour de %.0f Hz" % self.bb.center
        baud, mark, space = self.lane
        return "RTTY : lecture à %.0f Hz, %s bauds, écart %.0f Hz%s" % (
            self.bb.center + (mark + space) / 2, ("%g" % baud).replace(".", ","), abs(mark - space),
            "" if (mark > space) == self.mark_high else ", sens inversé")

    def process(self, audio):
        self._out = []
        if audio is None or len(audio) == 0:
            return []
        z = self.bb.process(np.asarray(audio, dtype=np.float32).ravel()).astype(np.complex128)
        if len(z):
            self.history.extend(20 * np.log10(np.abs(z[::max(int(self.fs_d / 100), 1)]) + 1e-12))
            self.z = np.concatenate([self.z, z])
            self._since += len(z)
            self._since_search += len(z)
            if self._since >= 0.25 * self.fs_d:
                self._since = 0
                self._work()
            drop = len(self.z) - int(self.KEEP_S * self.fs_d)
            if drop > 0:
                self.z, self.z0 = self.z[drop:], self.z0 + drop
        return ["".join(self._out)] if self.emit is None and self._out else []

    def flush(self):
        """Fin de l'enregistrement : lit ce qui attend encore."""
        self.process(np.zeros(int(0.8 * self.bb.fs), dtype=np.float32))
        self._work()

    def _work(self):
        if self.lane is not None:
            self._read()
        now = self.z0 + len(self.z)
        idle = self.lane is None or now - self.last_char > 1.5 * self.fs_d
        if idle and self._since_search >= self.fs_d and now >= self.pause:
            self._since_search = 0
            if self._find():
                self._read()

    # ------------------------------------------------------------------------------------------------ mesures
    def _sums(self, freq, t0, t1):
        """Somme cumulée du signal ramené de `freq` à 0 Hz, sous forme d'une fonction du temps (en échantillons)."""
        i0 = max(int(t0) - self.z0, 0)
        i1 = min(int(np.ceil(t1)) - self.z0 + 1, len(self.z))
        n = np.arange(i0, i1)
        c = np.concatenate([[0j], np.cumsum(self.z[i0:i1] * np.exp(-2j * np.pi * freq / self.fs_d * n))])
        origin, top = self.z0 + i0, len(c) - 1

        def at(t):
            u = np.clip(np.asarray(t, dtype=float) - origin, 0, top)
            k = np.minimum(u.astype(np.int64), max(top - 1, 0))
            return c[k] + (u - k) * (c[np.minimum(k + 1, top)] - c[k])
        return at

    def _measure(self, lane, t0, t1):
        """Puissance des deux fréquences et du bruit, pour un bit commençant à chaque pas entre t0 et t1."""
        baud, mark, space = lane
        bit = self.fs_d / baud
        count = int((t1 - t0 - bit) / (bit / M))
        if count < 2 * CHAR:
            return None
        t = t0 + np.arange(count) * (bit / M)
        out = np.sign(mark - space) * 3.0 * baud                   # à trois fois la vitesse de part et d'autre : le bruit seul
        sums = [self._sums(f, t0, t1) for f in (mark, space, mark + out, space - out)]
        r = [np.abs((c(t + bit) - c(t)) / bit) ** 2 for c in sums]
        span = int(1.5 * baud * M)
        noise = np.minimum(smooth(r[2], span), smooth(r[3], span)) + 1e-20
        return r[0], r[1], noise, t, sums

    # ------------------------------------------------------------------------------------------------ recherche
    def _pairs(self):
        """Paires de raies possibles : [(force, fréquence basse, fréquence haute)], la plus forte d'abord."""
        n = max(int(0.1 * self.fs_d), 32)
        z = self.z[-int(5.0 * self.fs_d):]
        if len(z) < 8 * n:
            return []
        frames = np.lib.stride_tricks.sliding_window_view(z, n)[::n // 2] * np.hanning(n)
        nfft = 1 << int(np.ceil(np.log2(self.fs_d / 4.0)))
        p = np.fft.fftshift(np.mean(np.abs(np.fft.fft(frames, nfft, axis=1)) ** 2, axis=0))
        df = self.fs_d / nfft
        half = max(self.shifts) / 2 + self.search + 2.0 * max(self.bauds)
        middle = nfft // 2
        floor = np.percentile(p[middle - int(half / df):middle + int(half / df) + 1], 25) + 1e-30
        found = []
        for shift in self.shifts:
            c = np.arange(-int(self.search / df), int(self.search / df) + 1)
            k = int(round(shift / 2 / df))
            wide = max(int(8.0 / df), 1)                           # chaque raie peut être à quelques hertz de sa place
            top = np.max(np.lib.stride_tricks.sliding_window_view(np.pad(p, wide), 2 * wide + 1), axis=1)
            s = np.minimum(top[middle + c - k], top[middle + c + k]) / floor
            both = np.sqrt(p[middle + c - k] * p[middle + c + k]) / floor
            for i in np.argsort(both)[::-1]:
                if s[i] < 1.7:
                    continue
                f = c[i] * df
                if any(abs(f - (a + b) / 2) < 30.0 and abs(b - a - shift) < 60.0 for _, a, b in found):
                    continue
                ends = []
                for j in (middle + c[i] - k, middle + c[i] + k):
                    j = j - wide + int(np.argmax(p[j - wide:j + wide + 1]))
                    ends.append((j - middle) * df)
                found.append((float(both[i]), ends[0], ends[1]))
                if sum(abs(b - a - shift) < 25.0 for _, a, b in found) >= 2:
                    break
        return sorted(found, reverse=True)

    def _find(self):
        """Essaie les paires de raies présentes ; retourne True si l'une d'elles se lit."""
        pairs = self._pairs()
        if not pairs:
            return False
        count = min(max(self.LANES // len(self.bauds), 1), len(pairs))
        self.turn = self.turn % len(pairs)
        # toutes les vitesses d'une même paire sont comparées : à 50 bauds, un signal à 45 bauds se lit à moitié
        chosen = [(baud,) + pairs[(self.turn + i) % len(pairs)][1:] for i in range(count) for baud in self.bauds]
        self.turn += count
        end = self.z0 + len(self.z)
        best = None
        for baud, low, high in chosen:
            start = max(self.z0, self.anchor)
            got = self._measure((baud, high, low), start, end)
            if got is None:
                continue
            up, down, noise, t, _ = got
            for mark, space, lane in ((up, down, (baud, high, low)), (down, up, (baud, low, high))):
                reading = Reading(mark, space, noise)
                if len(reading.starts) < min(OPEN):
                    continue
                rows = reading.rows()
                good = convincing(rows, 6 if len(self.bauds) == 1 else 12)     # à la mauvaise vitesse, un motif répété peut faire illusion
                if good is not None and (best is None or good[0] > best[0]):
                    i = good[1]
                    while i > 0 and likeness(rows[i - 1:i + 5]) > CLOSE + 0.04:      # le début du message précède
                        i -= 1
                    best = (good[0], lane, float(t[reading.starts[i]]))
        if best is None:
            return False
        if self.lane is not None and self.lane[0] == best[1][0] and abs(self.lane[1] - best[1][1]) < 8.0 and self.bad == 0:
            return False                                           # c'est le signal déjà en lecture
        self.lane = best[1]
        self.anchor = max(self.anchor, best[2] - 0.5 * self.fs_d / best[1][0])
        self.last_char, self.follows = self.anchor, False
        self.recent.clear()
        self.bad, self.pull, self.figures, self.space_seen = 0, [0j, 0j], False, False
        self.unshift, self.unshift_score = abs(self.lane[1] - self.lane[2]) < 300, 0.0
        return True

    # ------------------------------------------------------------------------------------------------ lecture
    def _read(self):
        baud, mark, space = self.lane
        bit = self.fs_d / baud
        end = self.z0 + len(self.z)
        start = max(self.anchor - 3.0 * self.fs_d, self.z0)
        got = self._measure(self.lane, start, end)
        if got is None:
            return
        m, s, noise, t, sums = got
        first = max(int(round((self.anchor - start) / (bit / M))), 0)
        reading = Reading(m, s, noise, first, self.follows)
        rows = reading.rows(self.figures, self.unshift, first + 1 if self.follows else None)
        sure = end - self.AHEAD * bit                              # un caractère est sûr quand d'autres ont pu le suivre
        for i, k in enumerate(reading.starts):
            if t[k] + 7 * bit > sure:
                break
            self.q = likeness(list(self.recent)[-8:] + rows[i:i + 5])
            self.anchor, self.follows = float(t[k]) + (7.0 - 1.0 / M) * bit, True      # le suivant peut être un pas en avance
            self.recent.append(rows[i])
            if len(self.recent) == self.recent.maxlen:
                proof = genuine(self.recent)
                if proof < -0.3:                                   # des bits, pas un télétype : on attend de plus en plus longtemps
                    self.lane, self.q, self.pause = None, 0.0, end + self.delay * self.fs_d
                    self.delay = min(2.0 * self.delay, 240.0)
                    return
                if proof > 0.5:
                    self.delay = 15.0
            if self.q < CLOSE:
                self.bad += 1
                if self.bad >= 6:
                    self.lane = None
                    self.q = 0.0
                    return
                continue
            self.bad = 0
            self.last_char = float(t[k])
            if not reading.solid[i]:
                continue
            self._tune(sums, float(t[k]), bit, reading.bits[i])
            self._char(int(reading.codes[i]))
        else:
            if sure - 8 * bit > self.anchor:                       # rien d'autre : on ne relit pas ce repos
                self.anchor, self.follows = sure - 8 * bit, False
        if end - self.last_char > 60.0 * self.fs_d:
            self.lane, self.q = None, 0.0

    def _tune(self, sums, t, bit, bits):
        """Accord fin de chaque fréquence : rotation de phase entre les deux moitiés de chaque bit."""
        level = np.concatenate([[False], bits, [True]])
        a = t + bit * np.arange(7)
        lane = list(self.lane)
        for j, use in ((0, level), (1, ~level)):
            if not use.any():
                continue
            c = sums[j]
            one, two = c(a[use] + bit / 2) - c(a[use]), c(a[use] + bit) - c(a[use] + bit / 2)
            self.pull[j] = 0.9 * self.pull[j] + complex(np.sum(np.conj(one) * two))
            step = 0.1 * np.angle(self.pull[j]) / (np.pi * bit) * self.fs_d
            lane[1 + j] += float(np.clip(step, -1.0, 1.0))
            self.pull[j] *= np.exp(-1j * np.clip(step, -1.0, 1.0) * np.pi * bit / self.fs_d)
        if abs(abs(lane[1] - lane[2]) - abs(self.lane[1] - self.lane[2])) < 5.0 and max(abs(lane[1]), abs(lane[2])) < max(self.shifts) / 2 + self.search + 20:
            self.lane = tuple(lane)

    def _char(self, code):
        if code in (FIGS, LTRS):
            # Après une espace, une machine qui répète « chiffres » suppose que l'espace ramène aux lettres ; une machine
            # qui envoie « lettres » suppose le contraire.  On suit l'usage de l'émetteur.
            if self.space_seen and code == FIGS:
                self.unshift_score = min(self.unshift_score + 1.0, 4.0)
            elif self.space_seen:
                self.unshift_score = max(self.unshift_score - 1.0, -4.0)
            if abs(self.unshift_score) >= 1.0:
                self.unshift = self.unshift_score > 0
            self.figures, self.space_seen = code == FIGS, False
            return
        ch = (FIGURES if self.figures else LETTERS)[code]
        if code == SPACE:
            self.space_seen = self.space_seen or self.figures
            if self.unshift:
                self.figures = False
        elif ch >= " ":
            self.space_seen = False
        if ch >= " " or ch in "\r\n":
            if self.emit is not None:
                self.emit(ch)
            else:
                self._out.append(ch)
