"""Olivia et Contestia : textes lents, lisibles bien au-dessous du bruit.

Le signal (description publiée par l'auteur, SP9VRC ; Contestia : UT2UZ)
  Une tonalité à la fois, parmi 4 à 64, espacées de `largeur / tonalités` Hz ; un symbole dure l'inverse de cet écart.  Le
  numéro de tonalité, en code de Gray, porte 2 à 6 bits.  Un bloc de 64 symboles (32 en Contestia) transporte un caractère
  par bit de symbole : chaque caractère est une fonction de Walsh, brouillée, répartie en diagonale sur les symboles.

La réception
  1. Énergie de chaque tonalité tous les quarts de symbole et tous les quarts d'écart, ramenée au bruit mesuré sur cette
     fréquence : une porteuse fixe dans la bande est ainsi effacée.
  2. Pour chaque début de bloc et chaque décalage possibles, avance du meilleur texte sur « du bruit seul », en
     logarithme.  Sur du bruit, dépasser x n'arrive pas plus d'une fois sur exp(x) : le seuil se calcule au lieu de se
     régler.  Les avances de blocs qui se suivent s'ajoutent, ce qui fait reconnaître un signal que chaque bloc, seul,
     ne permet pas de reconnaître.
  3. Une fois l'émission reconnue, le texte est écrit depuis son premier bloc.  Chaque bloc est relu plusieurs fois : ce
     qu'on sait d'un caractère aide à trancher entre les tonalités, donc à lire les autres.

Format « automatique » : les formats usuels sont cherchés ensemble, et celui qui est reconnu garde la main.
"""
import collections

import numpy as np

from .hfdigi import Baseband

FORMATS = ("4/125", "4/250", "8/250", "8/500", "16/500", "16/1000", "32/1000", "4/500", "8/1000", "64/2000")
USUAL = FORMATS[:7]                                          # cherchés par le mode automatique
SCRAMBLING, SHIFT = 0xE257E6D0291574EC, 13                    # Olivia
SCRAMBLING_C, SHIFT_C = 0xEDB88320, 5                         # Contestia

Q = 4                                                        # mesures par symbole, et par écart entre tonalités
STRENGTH = 4.0                                               # énergie d'un symbole, en bruits, supposée pour la recherche
CEILING = 40.0                                               # énergie au-delà de laquelle rien ne change
SEARCH_HZ = 125.0                                            # décalage de fréquence toléré (au plus 4 tonalités)
LOCK = 23.0                                                  # avance (nats) pour reconnaître une émission
KEEP = 7.0                                                   # ... et pour écrire un bloc de plus
WEAK = 1.0                                                   # ... ou l'écrire si un bloc suivant montre que l'émission continue
MOVE = 2.0                                                   # coût d'un glissement d'un quart de symbole ou d'écart
LOST = 3                                                     # blocs illisibles de suite avant d'abandonner
CHUNK = 8 * Q                                                # mesures traitées à la fois
MEMORY = 12                                                  # blocs gardés


def _hadamard(size):
    """Fonctions de Walsh dans l'ordre et avec les signes du protocole : une par ligne."""
    w = np.ones((1, 1))
    while len(w) < size:
        w = np.block([[w, w], [-w, w]])
    return w


def _codes(contestia, bits):
    """Pour chaque bit de symbole : signes (code, symbole) des 64 (32) premiers codes, brouillage compris ; les suivants
    sont leurs opposés."""
    size = 32 if contestia else 64
    walsh, word, shift = _hadamard(size), SCRAMBLING_C if contestia else SCRAMBLING, SHIFT_C if contestia else SHIFT
    signs = np.array([[-1.0 if (word >> ((b * shift + t) % size)) & 1 else 1.0 for t in range(size)] for b in range(bits)])
    return walsh[None, :, :] * signs[:, None, :]


def _tone_bits(bits):
    """Bits (0 ou 1) portés par chaque tonalité : la tonalité g vaut le symbole b tel que g = b ^ (b >> 1)."""
    table = np.zeros((1 << bits, bits))
    for symbol in range(1 << bits):
        table[symbol ^ (symbol >> 1)] = [(symbol >> b) & 1 for b in range(bits)]
    return table


def _character(code, contestia):
    """Caractère d'un code, ou "" (remplissage, retour en arrière)."""
    if contestia:
        code = {0: 0, 59: 32, 60: 13, 61: 8}.get(code, code + 32)
    return "\n" if code in (10, 13) else chr(code) if 32 <= code < 127 else ""


def _log_i0(v):
    """log I0(v), à 0,03 près."""
    return v - 0.5 * np.log1p(2 * np.pi * v * v / (1.0 + v))


class _Grid:
    """Énergie des tonalités pour une rapidité donnée, commune à tous les formats qui l'utilisent."""

    def __init__(self, fs, baud, reach, seconds):
        self.fs, self.baud = fs, baud
        self.step = fs / baud / Q                             # échantillons entre deux mesures
        self.half = int(round(fs / baud))                     # demi-longueur du filtre : un symbole de chaque côté
        self.reach = int(reach)                               # mesures de fréquence de chaque côté du centre
        m = np.arange(-self.half, self.half + 1)
        window = 1.0 + np.cos(np.pi * m / (self.half + 1.0))  # même forme que le symbole émis
        window /= np.sqrt(np.sum(window ** 2))
        k = np.arange(-self.reach, self.reach + 1)
        self.filters = (window[:, None] * np.exp(-2j * np.pi * m[:, None] * k[None, :] * baud / Q / fs)).astype(np.complex64)
        self.room = int(seconds * baud * Q) + 4 * CHUNK
        self.energy = np.zeros((2 * self.room, 2 * self.reach + 1), dtype=np.float32)
        self.first, self.count = 0, 0                         # rang de la ligne 0, nombre de lignes remplies
        self._noise = None                                    # dernier bruit calculé, et pour quel intervalle

    def end(self):
        return self.first + self.count                        # rang de la prochaine mesure

    def add(self, buffer, base):
        """Mesures possibles avec `buffer`, dont le premier échantillon a le rang `base`."""
        while True:
            n = self.end() + np.arange(CHUNK)
            at = np.rint(n * self.step).astype(np.int64) - base + self.half
            if at[-1] + self.half >= len(buffer):
                return
            if self.count + CHUNK > len(self.energy):
                cut = self.count - self.room
                self.energy[:self.room] = self.energy[cut:self.count].copy()
                self.first += cut
                self.count = self.room
            frames = buffer[at[:, None] + np.arange(-self.half, self.half + 1)]
            self.energy[self.count:self.count + CHUNK] = np.abs(frames @ self.filters) ** 2
            self.count += CHUNK

    def rows(self, lo, hi):
        return self.energy[max(lo - self.first, 0):max(hi - self.first, 0)]

    def noise(self, lo, hi):
        """Bruit de chaque fréquence entre deux instants : chacune est libre presque tout le temps."""
        lo, hi = max(lo, self.first), min(hi, self.end())
        if self._noise is None or self._noise[0] != (lo, hi):      # le même pour tous les formats de cette rapidité
            self._noise = (lo, hi), self._floor(lo, hi)
        return self._noise[1]

    def _floor(self, lo, hi):
        e = self.rows(lo, hi)
        if len(e) < 2 * Q:
            return np.full(self.energy.shape[1], 1e30, dtype=np.float32)
        k = int(0.4 * (len(e) - 1))
        q = np.partition(e, k, axis=0)[k] / 0.51              # 40 % des mesures de bruit sont sous 0,51 fois la moyenne
        return np.maximum(q, 1e-4 * e.max() + 1e-30)


class _Format:
    """Un format : recherche des blocs, suivi, lecture."""

    def __init__(self, grid, tones, contestia, name):
        self.grid, self.tones, self.contestia, self.name = grid, tones, contestia, name
        self.bits = int(np.log2(tones))
        self.size = 32 if contestia else 64
        self.block = self.size * Q                            # mesures par bloc
        self.span = int(min(SEARCH_HZ / grid.baud, 4) * Q)    # décalages de fréquence essayés, de chaque côté
        self.offsets = np.arange(-self.span, self.span + 1)
        self.columns = grid.reach + self.offsets[:, None] + Q * np.arange(tones)[None, :] - Q * (tones - 1) // 2
        self.is_one = _tone_bits(self.bits).astype(np.float32)
        self.codes = _codes(contestia, self.bits).astype(np.float32)
        t = np.arange(self.size)
        self.bit_at = (np.arange(self.bits)[:, None] + t[None, :]) % self.bits      # bit de symbole lu à chaque instant
        self.back = Q * (self.size - 1 - t)                   # recul jusqu'à chaque symbole du bloc
        likely = np.array([bool(_character(c, contestia)) or c in (0, 8, 61 if contestia else 0) for c in range(2 * self.size)])
        self.prior = np.where(likely, 0.0, -5.0)              # les codes sans caractère sont rares
        self.room = (MEMORY + 1) * self.block
        self.restart(0)

    # ------------------------------------------------------------ recherche
    def restart(self, n):
        """Recherche à partir de la mesure de rang `n`."""
        self.at = self.start = max(n, self.grid.first)
        O = len(self.offsets)
        self.soft = np.zeros((self.room + CHUNK, O, self.bits), dtype=np.float32)       # confiance dans chaque bit
        self.half_cosh = np.zeros((self.room + CHUNK, O), dtype=np.float32)
        self.lead = np.zeros((self.room + CHUNK, O), dtype=np.float32)                  # avance cumulée des blocs finissant là
        self.came = np.full((self.room + CHUNK, O), -1, dtype=np.int8)                  # d'où vient ce cumul (0 à 8), ou -1
        self.base = self.at                                   # rang de la ligne 0
        self.found = None                                     # (rang, colonne) d'un dépassement du seuil

    def _soft(self, energy, strength):
        """Confiance dans chaque bit (log du rapport 0/1), d'après l'énergie des tonalités (…, tonalités)."""
        a = _log_i0(2.0 * np.sqrt(strength * energy))
        a = np.exp(a - a.max(axis=-1, keepdims=True))
        one = a @ self.is_one
        return np.log((a.sum(axis=-1, keepdims=True) - one + 1e-6) / (one + 1e-6))

    @staticmethod
    def _limit(u):
        """Signal fort : seuls les rapports entre tonalités comptent."""
        return u * np.minimum(1.0, CEILING / np.maximum(u.max(axis=-1, keepdims=True), 1e-9))

    def search(self, most):
        """Avance la recherche de `most` tranches au plus ; vrai si une émission est reconnue."""
        for _ in range(most):
            if self.at + CHUNK > self.grid.end():
                return False
            if self.at < self.grid.first:
                self.restart(self.grid.first)
            row = self.at - self.base
            if row + CHUNK > len(self.soft):                  # fait de la place
                cut = row - self.room + self.block
                for name in ("soft", "half_cosh", "lead", "came"):
                    array = getattr(self, name)
                    array[:row - cut] = array[cut:row].copy()
                self.base += cut
                row -= cut
            noise = self.grid.noise(self.at - 96 * Q, self.at + CHUNK)
            u = self.grid.rows(self.at, self.at + CHUNK) / noise
            soft = 0.5 * self._soft(self._limit(u[:, self.columns]), STRENGTH)
            self.soft[row:row + CHUNK] = soft
            self.half_cosh[row:row + CHUNK] = np.log(np.cosh(soft)).sum(axis=-1)
            self._combine(row)
            self.at += CHUNK
            if self.found is not None:                        # une tranche de plus : le meilleur alignement est connu
                return True
            if self.lead[row:row + CHUNK].max() > LOCK:
                top = int(np.argmax(self.lead[row:row + CHUNK].max(axis=1) > LOCK))
                self.found = self.at - CHUNK + top
                if self.at > self.found + Q:
                    return True
        return False

    def _combine(self, row):
        O = len(self.offsets)
        ends = row + np.arange(CHUNK)
        ends = ends[ends >= self.block - Q]                   # il faut un bloc entier
        if len(ends) == 0:
            return
        rows = ends[:, None] - self.back[None, :]
        score = -self.half_cosh[rows].sum(axis=1)             # (instants, décalages)
        for b in range(self.bits):
            v = self.soft[rows, :, self.bit_at[b][None, :]]   # (instants, symboles, décalages)
            v = np.moveaxis(v, 1, 2).reshape(-1, self.size) @ self.codes[b].T
            score += np.abs(v).max(axis=1).reshape(len(ends), O) - np.float32(np.log(2 * self.size))
        # cumul avec le bloc précédent, à un quart de symbole et un quart d'écart près
        best, came = np.zeros_like(score), np.full(score.shape, -1, dtype=np.int8)
        for i, dn in enumerate((-1, 0, 1)):
            before = ends - self.block + dn
            ok = before >= 0
            if not ok.any():
                continue
            for j, do in enumerate((-1, 0, 1)):
                lead = np.full(score.shape, -1e9, dtype=np.float32)
                source = self.lead[np.maximum(before, 0)]
                lead[:, max(-do, 0):O - max(do, 0)] = source[:, max(do, 0):O + min(do, 0)]
                lead -= MOVE * (abs(dn) + abs(do))
                lead[~ok] = -1e9
                better = lead > best
                best[better], came[better] = lead[better], 3 * i + j
        self.lead[ends], self.came[ends] = score + best, came

    def chain(self):
        """Blocs (rang de la fin, décalage) de l'émission reconnue, dans l'ordre."""
        lo = max(self.found - Q - self.base, 0)
        area = self.lead[lo:self.at - self.base]
        k, o = np.unravel_index(int(np.argmax(area)), area.shape)
        k += lo
        out = []
        while k >= 0:
            out.append((int(k + self.base), int(self.offsets[o])))
            came = int(self.came[k, o])
            if came < 0:
                break
            k, o = k - self.block + came // 3 - 1, o + came % 3 - 1
        return out[::-1]

    # ------------------------------------------------------------ lecture d'un bloc
    def energies(self, end, offset):
        """Énergie (symboles, tonalités), en bruits, du bloc qui finit à la mesure `end` ; None s'il n'est pas là."""
        first = end - self.back[0]
        if first < self.grid.first or end >= self.grid.end() or abs(offset) > self.span:
            return None
        noise = self.grid.noise(first - 16 * Q, end + 16 * Q)
        rows = self.grid.energy[end - self.back - self.grid.first]
        return rows[:, self.columns[offset + self.span]] / noise[self.columns[offset + self.span]]

    def score(self, energy, strength=STRENGTH):
        """Avance d'un bloc sur « du bruit seul »."""
        soft = 0.5 * self._soft(self._limit(energy), strength)
        total = -float(np.log(np.cosh(soft)).sum())
        t = np.arange(self.size)
        for b in range(self.bits):
            total += float(np.abs(self.codes[b] @ soft[t, self.bit_at[b]]).max()) - np.log(2 * self.size)
        return total

    def read(self, energy):
        """(codes, rapport signal/bruit d'un symbole) du bloc : lecture itérative."""
        strength = max((2.0, 4.0, 8.0, 16.0), key=lambda s: self.score(energy, s))
        a = _log_i0(2.0 * np.sqrt(strength * self._limit(energy)))      # (symboles, tonalités)
        a -= a.max(axis=1, keepdims=True)
        t = np.arange(self.size)
        one = self.is_one
        known = np.zeros((self.size, self.bits))              # ce que les autres symboles disent de chaque bit (log 0/1)
        best = None
        for _ in range(6):
            tone = a - (known @ one.T)                        # une tonalité dont un bit vaut 1 perd ce qu'on sait du 0
            soft = np.zeros_like(known)
            for b in range(self.bits):
                other = tone + known[:, b:b + 1] * one[:, b][None, :]
                other = np.exp(other - other.max(axis=1, keepdims=True))
                p1 = other @ one[:, b]
                soft[:, b] = np.log((other.sum(axis=1) - p1 + 1e-9) / (p1 + 1e-9))
            codes = []
            for b in range(self.bits):
                line = soft[t, self.bit_at[b]]
                half = self.codes[b] @ (0.5 * line)
                like = np.concatenate([half, -half]) + self.prior
                codes.append(int(np.argmax(like)))
                p = np.exp(like - like.max())
                p /= p.sum()
                mean = np.clip((p[:self.size] - p[self.size:]) @ self.codes[b], -1 + 1e-6, 1 - 1e-6)
                known[t, self.bit_at[b]] = np.clip(2.0 * np.arctanh(mean) - line, -12.0, 12.0)
            if codes == best:
                break
            best = codes
        sent = np.zeros((self.size, self.bits))
        for b, code in enumerate(best):
            sign = self.codes[b][code % self.size] * (1 if code < self.size else -1)
            sent[t, self.bit_at[b]] = sign < 0
        tone = np.argmin(np.abs(one[None, :, :] - sent[:, None, :]).sum(axis=2), axis=1)
        return best, max(float(np.mean(energy[t, tone])) - 1.0, 1e-3)


class OliviaDecoder:
    """Lit Olivia (ou Contestia) dans l'audio, autour de `center`.

    Sans autre précision, les formats usuels sont cherchés ensemble.  `formats` en donne la liste ("8/250"...) ; `tones` et
    `bandwidth`, ensemble, donnent un format unique, même hors norme.  `emit` reçoit le texte ; sans lui, `process` rend la
    liste des textes lus."""
    contestia = False

    def __init__(self, fs=8000, center=1500.0, emit=None, tones=None, bandwidth=None, formats=None):
        if tones is None and bandwidth is None:
            wanted = [tuple(map(float, f.split("/"))) for f in (USUAL if formats is None else formats)]
        elif tones is None or bandwidth is None or formats is not None:
            raise ValueError("give tones and bandwidth together, or formats alone")
        else:
            wanted = [(tones, bandwidth)]
        for m, width in wanted:
            if m < 2 or m > 256 or m != int(m) or int(m) & (int(m) - 1):
                raise ValueError("tones must be a power of two between 2 and 256")
            if not np.isfinite(width) or width <= 0:
                raise ValueError("bandwidth must be positive")
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("fs must be positive")
        self.fs, self.center, self.emit = float(fs), float(center), emit
        self.wanted = [(int(m), float(width)) for m, width in wanted]
        self.messages = []
        self.history = collections.deque(maxlen=1500)         # niveau (dB), 100 points par seconde
        self.thr_db = None
        self.reset()

    def reset(self):
        edge = max(0.5 * width + min(SEARCH_HZ, 4 * width / m) + width / m for m, width in self.wanted)
        self.bb = Baseband(self.fs, self.center, edge, max(0.4 * edge, 120.0), min_fs_out=2.5 * edge)
        self.grids = {}
        for m, width in self.wanted:
            reach = 2 * (m - 1) + 4 * Q
            baud = width / m
            self.grids[baud] = max(reach, self.grids.get(baud, 0))
        self.grids = {baud: _Grid(self.bb.fs_out, baud, reach, (MEMORY + 2) * self.symbols_per_block / baud) for baud, reach in self.grids.items()}
        self.seekers = [_Format(self.grids[width / m], m, self.contestia, "%d/%d" % (m, width)) for m, width in self.wanted]
        self._half = max(grid.half for grid in self.grids.values())
        self._buffer = np.zeros(self._half, dtype=np.complex64)      # la première mesure est centrée sur le premier échantillon
        self._base = -self._half
        self.lock = None                                      # format reconnu
        self._end, self._offset, self._bad = 0, 0, 0          # fin du dernier bloc, décalage (quarts d'écart), blocs perdus
        self._good = 0
        self._held = []                                       # blocs douteux, en attente du suivant
        self.q = 0.0                                          # qualité de lecture, de 0 à 1
        self.snr_db = None                                    # rapport signal/bruit dans 2,5 kHz
        self._cr = False
        self._new, self._trace = [], np.zeros(0)

    @property
    def symbols_per_block(self):
        return 32 if self.contestia else 64

    def status(self):
        mode = "Contestia" if self.contestia else "Olivia"
        if self.lock is None:
            name = self.seekers[0].name if len(self.seekers) == 1 else "format automatique"
            return "%s %s : recherche" % (mode, name)
        shift = self._offset * self.lock.grid.baud / Q
        return "%s %s : accroché, %s%+.0f Hz, qualité %.0f %%" % (
            mode, self.lock.name, "" if self.snr_db is None else "%.0f dB, " % self.snr_db, shift, 100 * self.q)

    def process(self, audio):
        self._new = []
        if audio is not None and len(audio):
            x = np.asarray(audio, dtype=np.float32).ravel()
            for i in range(0, len(x), int(self.fs)):          # une seconde à la fois : la mémoire est limitée
                self._take(x[i:i + int(self.fs)])
        return [] if self.emit is not None else list(self._new)

    def _take(self, x):
        self._level(x)
        self._buffer = np.concatenate([self._buffer, self.bb.process(x).astype(np.complex64)])
        before = [grid.end() for grid in self.grids.values()]
        for grid in self.grids.values():
            grid.add(self._buffer, self._base + grid.half)
        if before != [grid.end() for grid in self.grids.values()]:
            need = min(int(grid.end() * grid.step) - grid.half for grid in self.grids.values()) - 2
            cut = min(max(need - self._base, 0), len(self._buffer))
            self._buffer, self._base = self._buffer[cut:], self._base + cut
            self._advance()

    def flush(self):
        return [] if self.emit is not None else list(self._new)

    def _level(self, x):
        self._trace = np.concatenate([self._trace, x])
        w = max(int(self.fs / 100), 1)
        n = len(self._trace) // w
        if n:
            power = np.mean(self._trace[:n * w].reshape(n, w).astype(np.float64) ** 2, axis=1)
            self.history.extend((10 * np.log10(power + 1e-24)).tolist())
            self._trace = self._trace[n * w:]

    def _advance(self):
        for _ in range(4):
            if self.lock is not None:
                if self._follow():
                    return
            # quelques tranches à la fois : après une perte, le retard se rattrape sans à-coup
            for seeker in self.seekers:
                if seeker.search(6):
                    self._start(seeker)
                    break
            else:
                return

    def _start(self, seeker):
        """Une émission est reconnue : tout ce qui a servi à la reconnaître est écrit."""
        chain = seeker.chain()
        self.lock, self._bad, self.q, self._held = seeker, 0, 0.5, []
        for end, offset in chain:
            energy = seeker.energies(end, offset)
            if energy is not None:
                self._write(energy)
        self._end, self._offset = chain[-1]
        self._good = self._end

    def _follow(self):
        """Lit les blocs suivants ; vrai s'il faut attendre la suite, faux si l'émission est finie."""
        seeker = self.lock
        while self._end + seeker.block + 1 < seeker.grid.end():
            best = None
            for dn in (0, -1, 1):
                for do in (0, -1, 1):
                    energy = seeker.energies(self._end + seeker.block + dn, self._offset + do)
                    if energy is not None:
                        score = seeker.score(energy) - MOVE * (abs(dn) + abs(do))
                        if best is None or score > best[0]:
                            best = (score, dn, do, energy)
            if best is not None and best[0] >= KEEP:
                self._end += seeker.block + best[1]
                self._offset += best[2]
                self._bad, self._good = 0, self._end
                for energy in self._held + [best[3]]:
                    self._write(energy)
                self._held = []
                self.q = 0.7 * self.q + 0.3
                continue
            if best is not None and best[0] >= WEAK:
                self._held.append(best[3])
            self._end += seeker.block
            self._bad += 1
            self.q *= 0.6
            if self._bad >= LOST or best is None:
                seconds = self._good / Q / seeker.grid.baud   # on cherche de nouveau à partir du dernier bloc lu
                self.lock, self.snr_db = None, None
                for other in self.seekers:
                    other.restart(int(seconds * other.grid.baud * Q) + 1)
                return False
        return True

    def _write(self, energy):
        seeker = self.lock
        codes, strength = seeker.read(energy)
        snr = 10 * np.log10(strength * seeker.grid.baud / 2500.0)
        self.snr_db = snr if self.snr_db is None else 0.7 * self.snr_db + 0.3 * snr
        text = ""
        for code in codes:
            char = _character(code, self.contestia)
            if char == "\n" and self._cr and code != self._cr:      # CR LF : un seul saut de ligne
                self._cr = False
                continue
            self._cr = code if char == "\n" else False
            text += char
        if text:
            self.messages.append(text)
            del self.messages[:-50]
            self._new.append(text)
            if self.emit is not None:
                self.emit(text)


class ContestiaDecoder(OliviaDecoder):
    """Contestia : blocs de 32 symboles, deux fois plus rapide, majuscules seulement."""
    contestia = True
