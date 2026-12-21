"""HFDL : la liaison de données des avions en ondes courtes (norme ARINC 635).

Au-dessus des océans, hors de portée de la VHF, les avions échangent avec une quinzaine de
stations au sol (Shannon, Reykjavik, New York...) : demandes de connexion, positions, messages
ACARS.  Chaque station annonce aussi, toutes les 32 secondes, les fréquences qu'elle écoute.
On écoute en BLU supérieure sur la fréquence publiée (par exemple 8942 kHz pour Shannon).

Le signal, dans l'audio BLU : une porteuse à 1440 Hz modulée en phase, 1800 symboles par seconde.
Une salve dure 2,3 s (ou 4,7 s) :

    0,25 s de porteuse pure,
    le préambule, 531 symboles connus (2 phases) : A, A (127 chacun), M (127 + 15), puis 9 fois T (15),
    72 trames (ou 168) de 30 symboles de données suivis des 15 symboles connus de T.

M est une suite pseudo-aléatoire dont le DÉCALAGE annonce le débit : 300, 600, 1200 ou 1800 bit/s
(2, 2, 4 ou 8 phases), sur 72 ou 168 trames.  Les symboles connus, un tiers du signal, servent à
mesurer en permanence le canal : en ondes courtes le signal arrive par plusieurs chemins qui se
mélangent et changent sans cesse.

La chaîne de réception, étape par étape :
  1. l'audio est ramené autour de 0 Hz et réduit à 2 échantillons par symbole ;
  2. on cherche la suite A (deux fois de suite), quel que soit le décalage en fréquence ;
  3. le préambule donne le débit, la fréquence exacte et la « réponse du canal » (l'écho de
     chaque symbole sur ses voisins) ;
  4. trame par trame : on retire l'effet des symboles connus, on résout les 30 symboles inconnus
     d'un coup (moindres carrés), puis on remet à jour la réponse du canal ;
  5. débrouillage, désentrelacement (les erreurs groupées sont dispersées), décodage de Viterbi
     (code convolutif de rendement 1/2, répété deux fois à 300 bit/s) ;
  6. lecture des blocs.  CHAQUE BLOC PORTE UN CONTRÔLE (CRC-16) : rien n'est affiché sans lui.

Les constantes du signal (suites A, M et T, brouilleur, entrelaceur) sont celles de la norme, telles
que les applique le décodeur libre dumphfdl ; ce fichier-ci est une écriture indépendante.

Interface :
    d = HFDLDecoder(fs, emit)        # fs : débit de l'audio BLU (12 kHz ou plus)
    d.process(audio)                 # emit(message) pour chaque bloc au contrôle juste
    d.wait() ; d.flush()             # attendre la fin des calculs (rejeu d'un fichier)
    d.messages, d.status()
Un message est un dictionnaire (voir parse_pdu) ; format_hfdl(message) en fait une ligne de texte.
"""
import collections
import queue
import threading

import numpy as np

from .filters import StreamFIR, lowpass_taps

BAUD = 1800.0
CARRIER_HZ = 1440.0                 # porteuse dans l'audio BLU supérieure
FS_B = 2 * BAUD                     # signal ramené à 0 Hz : 2 échantillons par symbole

# --------------------------------------------------------------------------------------------- constantes de la norme
A_BITS = np.unpackbits(np.array([0x5B, 0xBC, 0x74, 0x57, 0x03, 0xD9, 0x89, 0x39,
                                 0xF2, 0x08, 0xD5, 0x36, 0x94, 0x2C, 0x32, 0xFE], dtype=np.uint8))[:127]
M_BITS = np.array([int(c) for c in
                   "01110110111101000101100" "10111110001000000110011011" "00011100111010111000010011"
                   "00000101010110100100101001" "11100100011010100001111111"], dtype=np.uint8)
M_SHIFTS = (72, 82, 113, 123, 61, 103, 93, 9)        # décalage de M pour chacun des 8 formats
T_BITS = np.array([0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1], dtype=np.uint8)

PREKEY, N_A, N_M, N_M2, N_T, N_T9 = 448, 127, 127, 15, 15, 9
PREAMBLE = 2 * N_A + N_M + N_M2 + N_T9 * N_T         # 531 symboles connus
DATA, FRAME = 30, 45                                 # 30 symboles de données + 15 de T

Mode = collections.namedtuple("Mode", "index bps rep frames shift rate slot")
MODES = tuple(Mode(i, bps, rep, frames, shift, int(BAUD * bps * DATA / FRAME / (2 * rep)), slot)
              for i, (bps, rep, frames, shift, slot) in enumerate([
                  (1, 2, 72, 17, "simple"), (1, 1, 72, 17, "simple"), (2, 1, 72, 17, "simple"), (3, 1, 72, 17, "simple"),
                  (1, 2, 168, 23, "double"), (1, 1, 168, 23, "double"), (2, 1, 168, 23, "double"), (3, 1, 168, 23, "double")]))


def _bpsk(bits):
    """Bit 0 -> +1, bit 1 -> -1."""
    return (1.0 - 2.0 * np.asarray(bits, dtype=np.float64)).astype(np.complex128)


A_SYM, T_SYM = _bpsk(A_BITS), _bpsk(T_BITS)


def _m_bits(index):
    return np.roll(M_BITS, -M_SHIFTS[index])


def _scrambler():
    """Brouilleur : registre de 15 cases, bit sorti = case 14 XOR case 0, remis à zéro tous les 120 symboles.
    Un 1 retourne le symbole (demi-tour de phase)."""
    state, out = 0x4D4B, []
    for _ in range(120):
        b = ((state >> 14) ^ state) & 1
        state = ((state << 1) | b) & 0x7FFF
        out.append(b)
    return np.array(out, dtype=np.uint8)


SCRAMBLE = _scrambler()
SCRAMBLE_SIGN = 1.0 - 2.0 * SCRAMBLE


def _constellation(bps):
    """Phases des symboles : la valeur des bits (premier bit = poids fort) passe par un code de Gray
    (deux phases voisines ne diffèrent que d'un bit), puis phase = rang x 360° / nombre de phases."""
    v = np.arange(1 << bps)
    rank = v ^ (v >> 1) ^ (v >> 2)
    return np.exp(2j * np.pi * rank / (1 << bps))


CONST = {bps: _constellation(bps) for bps in (1, 2, 3)}
_perm_cache = {}


def interleaver(mode):
    """Entrelaceur : tableau de 40 lignes.  Le codeur le remplit en sautant de 9 lignes à chaque bit ;
    l'émetteur le lit ligne après ligne en reculant de 17 colonnes (23 en salve double) à chaque bit.
    Retourne perm tel que : bit codé n° m = bit transmis n° perm[m]."""
    if mode.index not in _perm_cache:
        cols = mode.frames * DATA * mode.bps // 40
        n = np.arange(40 * cols)
        sent_cell = (n % 40) * cols + (n // 40 - mode.shift * n) % cols
        coded_cell = ((9 * (n % 40)) % 40) * cols + n // 40
        where = np.empty(40 * cols, dtype=np.int64)
        where[sent_cell] = n
        _perm_cache[mode.index] = where[coded_cell]
    return _perm_cache[mode.index]


# --------------------------------------------------------------------------------------------- code convolutif
POLYS = (0x6D, 0x4F)                 # les deux équations du codeur (7 bits de mémoire)


def conv_encode(bits):
    """Rendement 1/2 : pour chaque bit, deux bits = sommes (modulo 2) de bits récents choisis par POLYS."""
    bits = np.asarray(bits, dtype=np.uint8)
    u = np.concatenate([np.zeros(6, dtype=np.uint8), bits])
    out = np.zeros((len(bits), 2), dtype=np.uint8)
    for j, poly in enumerate(POLYS):
        for k in range(7):
            if (poly >> k) & 1:
                out[:, j] ^= u[6 - k:6 - k + len(bits)]
    return out.ravel()


def _viterbi_tables():
    new = np.arange(64)
    bit = new & 1
    prev = (new >> 1, (new >> 1) | 32)                   # les deux états d'où l'on peut venir
    signs = []
    for p in prev:
        reg = (p << 1) | bit
        signs.append([2.0 * (np.array([bin(int(r) & poly).count("1") & 1 for r in reg])) - 1.0 for poly in POLYS])
    return prev, signs


_VIT_PREV, _VIT_SIGN = _viterbi_tables()


def viterbi(llr):
    """Décodage de Viterbi à décisions souples.  llr : vraisemblances des bits codés (positif = 1), par paires.
    On garde, pour chacun des 64 états du codeur, le meilleur chemin qui y mène ; à la fin on remonte le meilleur."""
    llr = np.asarray(llr, dtype=np.float64).reshape(-1, 2)
    n = len(llr)
    (p0, p1), ((a0, b0), (a1, b1)) = _VIT_PREV, _VIT_SIGN
    bm0 = llr[:, :1] * a0 + llr[:, 1:] * b0              # gain de chaque transition, pour toute la salve
    bm1 = llr[:, :1] * a1 + llr[:, 1:] * b1
    metric = np.full(64, -1e18)
    metric[0] = 0.0                                      # le codeur part de zéro
    choice = np.empty((n, 64), dtype=bool)
    for t in range(n):
        m0 = metric[p0] + bm0[t]
        m1 = metric[p1] + bm1[t]
        choice[t] = m1 > m0
        metric = np.where(choice[t], m1, m0)
    state = int(np.argmax(metric))
    bits = np.empty(n, dtype=np.uint8)
    for t in range(n - 1, -1, -1):
        bits[t] = state & 1
        state = (state >> 1) | (int(choice[t, state]) << 5)
    return bits


# --------------------------------------------------------------------------------------------- émission (pour les essais)
def preamble_symbols(index, sign_a2=1.0, sign_m=1.0, sign_t=1.0):
    m = _bpsk(_m_bits(index))
    return np.concatenate([A_SYM, sign_a2 * A_SYM, sign_m * m, sign_m * m[:N_M2], np.tile(sign_t * T_SYM, N_T9)])


def capacity(index):
    """Nombre d'octets utiles d'une salve (6 bits de fin servent à vider le codeur)."""
    m = MODES[index]
    return (m.frames * DATA * m.bps // (2 * m.rep) - 6) // 8


def burst_symbols(pdu, index=1, prekey=True):
    """Bloc d'octets -> les symboles d'une salve complète (un nombre complexe par symbole)."""
    m = MODES[index]
    nbits = m.frames * DATA * m.bps // (2 * m.rep)
    data = bytes(pdu)
    if len(data) > capacity(index):
        raise ValueError("bloc trop long pour ce format : %d octets, %d au plus" % (len(data), capacity(index)))
    bits = np.zeros(nbits, dtype=np.uint8)
    bits[:8 * len(data)] = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")   # poids faible d'abord
    coded = np.repeat(conv_encode(bits), m.rep)
    sent = np.empty_like(coded)
    sent[interleaver(m)] = coded
    values = sent.reshape(-1, m.bps).astype(np.int64) @ (1 << np.arange(m.bps - 1, -1, -1))
    data_sym = CONST[m.bps][values] * SCRAMBLE_SIGN[np.arange(len(values)) % 120]
    parts = [np.ones(PREKEY, dtype=np.complex128)] if prekey else []
    parts.append(preamble_symbols(index))
    for f in range(m.frames):
        parts += [data_sym[DATA * f:DATA * (f + 1)], T_SYM]
    return np.concatenate(parts)


def _rrc(t, beta):
    """Impulsion en racine de cosinus surélevé (t en durées de symbole), d'énergie 1."""
    t = np.asarray(t, dtype=np.float64)
    out = np.empty_like(t)
    zero = np.abs(t) < 1e-9
    edge = np.abs(np.abs(4 * beta * t) - 1.0) < 1e-9
    ok = ~(zero | edge)
    x = t[ok]
    out[ok] = (np.sin(np.pi * x * (1 - beta)) + 4 * beta * x * np.cos(np.pi * x * (1 + beta))) / (np.pi * x * (1 - (4 * beta * x) ** 2))
    out[zero] = 1 - beta + 4 * beta / np.pi
    out[edge] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
    return out


def modulate(symbols, fs, carrier=CARRIER_HZ, beta=0.3, lead=0.05, tail=0.05, complex_out=False):
    """Symboles -> signal au débit fs : audio BLU réel, ou signal complexe (I/Q) si complex_out."""
    symbols = np.asarray(symbols, dtype=np.complex128)
    sps = fs / BAUD
    n0 = int(lead * fs)
    n = n0 + int(len(symbols) * sps) + int(tail * fs)
    tau = (np.arange(n) - n0) / sps                      # temps, en symboles
    centre = np.rint(tau).astype(np.int64)
    s = np.zeros(n, dtype=np.complex128)
    for off in range(-6, 7):
        k = centre + off
        ok = (k >= 0) & (k < len(symbols))
        s[ok] += symbols[k[ok]] * _rrc(tau[ok] - k[ok], beta)
    x = s * np.exp(2j * np.pi * carrier * np.arange(n) / fs)
    return x.astype(np.complex64) if complex_out else x.real.astype(np.float32)


# --------------------------------------------------------------------------------------------- réception
TAP_LO, TAP_HI = -8, 15              # réponse du canal cherchée de -8 à +15 demi-symboles (6,7 ms)
PAD = 40                             # marge d'échantillons gardée de part et d'autre d'une salve
DETECT_MIN = 0.13                    # part de l'énergie qui doit ressembler à la suite A
SEGMENTS, SEG_LEN = 16, 8            # la suite A est comparée par tranches de 8 symboles
FORGET = 0.5                         # mémoire de la réponse du canal, d'une trame à la suivante
BEFORE = 13                          # symboles connus pris avant chaque bloc de données
PASSES = 2                           # chaque trame est résolue deux fois : la seconde avec le canal mis à jour par la trame elle-même


def _corr_segments(windows):
    """windows : (n, 127) échantillons pris un sur deux.  Ressemblance avec A par tranches : (n, 16)."""
    c = np.zeros((len(windows), SEGMENTS * SEG_LEN), dtype=np.complex64)
    c[:, :N_A] = windows * A_SYM.real.astype(np.float32)
    return c.reshape(len(windows), SEGMENTS, SEG_LEN).sum(axis=2)


class PyHFDLDecoder:
    def __init__(self, fs, emit=None, threaded=None):
        self.fs = float(fs)
        self.emit = emit
        self.ok = self.fs >= 2 * (CARRIER_HZ + 1300.0)       # il faut voir jusqu'à 2740 Hz
        # 1. passage à 0 Hz, filtre, puis 3600 échantillons par seconde
        self._phi = 0.0
        self._lp = StreamFIR(lowpass_taps(1825.0, self.fs, int(5.5 * self.fs / 950.0) | 1))
        self._fbuf = np.zeros(0, dtype=np.complex64)         # échantillons filtrés pas encore rééchantillonnés
        self._tpos = 1.0                                     # position (dans _fbuf) du prochain échantillon à sortir
        self._lock = threading.Lock()
        self.bb = np.zeros(0, dtype=np.complex64)            # signal à 3600 Hz
        self.bb0 = 0                                         # rang absolu de bb[0]
        self._keep = int(16 * FS_B)
        self._scan_pos = 0
        self._last_job = 0
        self._pending = None
        # fil d'exécution : les calculs lourds ne se font pas dans le fil de l'audio
        self.threaded = (emit is not None) if threaded is None else bool(threaded)
        self._jobs = queue.Queue()
        self._thread = None
        # résultats
        self.messages = collections.deque(maxlen=300)
        self.history = collections.deque(maxlen=400)
        self.aircraft = {}                                   # numéro d'avion sur la fréquence -> adresse OACI
        self.positions = {}                                  # avion (adresse ou vol) -> dernière position annoncée, pour la carte
        self.ground = {}                                     # stations au sol entendues -> nom et position
        self.bursts = 0                                      # salves démodulées
        self.good = 0                                        # ... dont le contrôle était juste
        self.count = 0                                       # messages affichés
        self.last = None                                     # dernière salve : format, niveau, décalage...
        self.samples = 0

    # ------------------------------------------------------------------ arrivée de l'audio
    def process(self, audio):
        if audio is None or len(audio) == 0 or not self.ok:
            return
        x = np.asarray(audio, dtype=np.float32).ravel()
        self.samples += len(x)
        self.history.append(20 * np.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9))
        w = 2 * np.pi * CARRIER_HZ / self.fs
        lo = np.exp(-1j * (self._phi + w * np.arange(len(x)))).astype(np.complex64)
        self._phi = float((self._phi + w * len(x)) % (2 * np.pi))
        self._fbuf = np.concatenate([self._fbuf, self._lp.process(x * lo)])
        step = self.fs / FS_B
        count = int(np.ceil((len(self._fbuf) - 2 - self._tpos) / step))
        if count > 0:                                        # interpolation cubique entre 4 échantillons voisins
            pos = self._tpos + step * np.arange(count)
            i = np.floor(pos).astype(np.int64)
            mu = (pos - i).astype(np.float32)
            f = self._fbuf
            y = (f[i - 1] * (-mu * (mu - 1) * (mu - 2) / 6) + f[i] * ((mu + 1) * (mu - 1) * (mu - 2) / 2)
                 + f[i + 1] * (-(mu + 1) * mu * (mu - 2) / 2) + f[i + 2] * ((mu + 1) * mu * (mu - 1) / 6))
            nxt = self._tpos + step * count
            drop = min(int(np.floor(nxt)) - 1, len(self._fbuf))
            self._fbuf = self._fbuf[drop:]
            self._tpos = nxt - drop
            with self._lock:
                bb = np.concatenate([self.bb, y.astype(np.complex64)])
                if len(bb) > self._keep:
                    self.bb0 += len(bb) - self._keep
                    bb = bb[-self._keep:]
                self.bb = bb
        end = self.bb0 + len(self.bb)
        if end - self._last_job >= int(0.25 * FS_B):         # un examen tous les quarts de seconde
            self._last_job = end
            self._submit()

    def _submit(self):
        if not self.threaded:
            self._scan()
            return
        if self._jobs.qsize() < 2:
            self._jobs.put(1)
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, name="hfdl", daemon=True)
            self._thread.start()

    def _worker(self):
        while True:
            try:
                self._jobs.get(timeout=30.0)
            except queue.Empty:
                return
            try:
                self._scan()
            except Exception:
                pass
            finally:
                self._jobs.task_done()

    def wait(self):
        """Attend la fin des calculs en cours (rejeu d'un fichier plus vite que le temps réel)."""
        if self.threaded and self._thread is not None and self._thread.is_alive():
            self._jobs.join()
        else:
            self._scan()

    def flush(self):
        """Fin d'un enregistrement : on ajoute un peu de silence pour que la dernière salve soit traitée."""
        if self.samples:
            self.process(np.zeros(int(0.5 * self.fs), dtype=np.float32))
        if self.threaded:
            self._jobs.put(1)
            self._submit()
        self.wait()
        return list(self.messages)

    def on_timer(self):
        pass

    def status(self):
        if not self.ok:
            return "HFDL : débit audio trop faible (il faut au moins 5,5 kHz)"
        if not self.bursts:
            return "HFDL : écoute, aucune salve reçue pour l'instant"
        text = "HFDL : %d salve(s), %d au contrôle juste, %d message(s)" % (self.bursts, self.good, self.count)
        if self.last:
            text += " | dernière : %d bit/s, %+.0f dB, décalage %+.1f Hz" % (self.last["rate"], self.last["snr"], self.last["offset"])
        return text

    # ------------------------------------------------------------------ 2. recherche des salves
    def _scan(self):
        with self._lock:
            bb, base = self.bb, self.bb0
        end = base + len(bb)
        while True:
            if self._pending is None:
                a = max(self._scan_pos, base + PAD)
                b = end - (4 * N_A + PAD)                    # il faut voir A deux fois en entier
                if b <= a:
                    return
                b = min(b, a + 2048)
                hit = self._detect(bb, base, a, b)
                if hit is None:
                    self._scan_pos = b
                    continue
                self._pending = {"n0": hit[0], "f": hit[1], "mode": None}
            p = self._pending
            if p["n0"] - PAD < base:                         # trop de retard : le début de la salve n'est plus en mémoire
                self._pending, self._scan_pos = None, base + PAD
                continue
            if p["mode"] is None:
                if end < p["n0"] + 2 * PREAMBLE + PAD:
                    return
                if not self._acquire(bb, base, p):
                    self._pending, self._scan_pos = None, p["n0"] + 2 * N_A
                    continue
            total = PREAMBLE + FRAME * p["mode"].frames
            if end < p["n0"] + 2 * total + PAD:
                return
            self._pending, self._scan_pos = None, p["n0"] + 2 * total - 2 * N_T
            try:
                self._demodulate(bb, base, p)
            except np.linalg.LinAlgError:                    # canal impossible à résoudre : salve abandonnée
                pass

    def _detect(self, bb, base, a, b):
        """Cherche A entre les rangs a et b.  Pour ne pas dépendre du décalage en fréquence, A est comparée
        par tranches de 8 symboles ; une petite FFT sur les 16 tranches trouve la fréquence qui les met d'accord."""
        seg = bb[a - base:b - base + 2 * N_A - 1]
        win = np.lib.stride_tricks.sliding_window_view(seg, 2 * N_A - 1)[:, ::2]
        spec = np.fft.fft(_corr_segments(win), n=64, axis=1)
        power = spec.real ** 2 + spec.imag ** 2
        k = np.argmax(power, axis=1)
        energy = (win.real ** 2 + win.imag ** 2).sum(axis=1) + 1e-20
        score = power[np.arange(len(k)), k] / (N_A * energy)
        skip = -1
        for i in np.flatnonzero(score >= DETECT_MIN):
            if i <= skip:
                continue
            j = i + int(np.argmax(score[i:i + 6]))
            skip = j + 3
            n0 = a + j
            freq = (k[j] if k[j] < 32 else k[j] - 64) * BAUD / (64 * SEG_LEN)
            second = bb[n0 + 2 * N_A - base:n0 + 4 * N_A - base:2]
            rot = np.exp(-2j * np.pi * freq * np.arange(N_A) / BAUD)
            c2 = np.abs(np.sum(second * A_SYM * rot)) ** 2 / (N_A * (np.sum(np.abs(second) ** 2) + 1e-20))
            if c2 >= DETECT_MIN:                             # A une seconde fois, 127 symboles plus loin
                return n0, freq
        return None

    # ------------------------------------------------------------------ 3. préambule : fréquence, format, canal
    @staticmethod
    def _design(u, rows, lo, hi):
        """Matrice du modèle : ligne = un échantillon reçu, colonne = un coefficient du canal.
        u : les symboles, un sur deux échantillons (zéros entre eux), précédés de PAD zéros."""
        return u[rows[:, None] - np.arange(lo, hi + 1)[None, :] + PAD]

    @staticmethod
    def _stuff(sym):
        u = np.zeros(2 * len(sym) + 2 * PAD, dtype=np.complex128)
        u[PAD:PAD + 2 * len(sym):2] = sym
        return u

    def _acquire(self, bb, base, p):
        n0 = p["n0"]
        raw = bb[n0 - PAD - base:n0 + 2 * PREAMBLE + PAD - base].astype(np.complex128)
        t = np.arange(-PAD, 2 * PREAMBLE + PAD) / FS_B
        # fréquence, au plus fin : les deux A doivent être en accord de phase
        segs = _corr_segments(np.stack([raw[PAD:PAD + 2 * N_A:2], raw[PAD + 2 * N_A:PAD + 4 * N_A:2]]).astype(np.complex64))
        spec = np.abs(np.fft.fft(segs, n=1024, axis=1)) ** 2
        k = int(np.argmax(spec.sum(axis=0)))
        f = (k if k < 512 else k - 1024) * BAUD / (1024 * SEG_LEN)
        rot = np.exp(-2j * np.pi * f * np.arange(N_A) / BAUD)
        c1 = np.sum(raw[PAD:PAD + 2 * N_A:2] * A_SYM * rot)
        c2 = np.sum(raw[PAD + 2 * N_A:PAD + 4 * N_A:2] * A_SYM * rot) * np.exp(-2j * np.pi * f * N_A / BAUD)
        best = None
        for sign in (1.0, -1.0):                             # le second A pourrait être retourné : on essaie les deux
            delta = np.angle(sign * c2 * np.conj(c1)) / (2 * np.pi * N_A / BAUD)
            if best is None or abs(delta) < abs(best[0]):
                best = (delta, sign)
        f += best[0]
        sign_a2 = best[1]
        r = raw * np.exp(-2j * np.pi * f * t)
        # réponse du canal d'après les deux A, puis lequel des 8 décalages de M explique le mieux la suite
        known = np.concatenate([A_SYM, sign_a2 * A_SYM])
        rows = np.arange(TAP_HI, 2 * len(known) - 1 + TAP_LO)
        g = np.linalg.lstsq(self._design(self._stuff(known), rows, TAP_LO, TAP_HI), r[rows + PAD], rcond=None)[0]
        rows_m = np.arange(2 * 2 * N_A + TAP_HI, 2 * (2 * N_A + N_M + N_M2) - 1 + TAP_LO)
        scores = []
        for index in range(8):
            m = _bpsk(_m_bits(index))
            sym = np.concatenate([np.zeros(2 * N_A), m, m[:N_M2]])
            model = self._design(self._stuff(sym), rows_m, TAP_LO, TAP_HI) @ g
            scores.append(np.vdot(model, r[rows_m + PAD]).real / (np.linalg.norm(model) * np.linalg.norm(r[rows_m + PAD]) + 1e-20))
        scores = np.array(scores)
        index = int(np.argmax(np.abs(scores)))
        others = np.delete(np.abs(scores), index)
        if abs(scores[index]) < 0.3 or abs(scores[index]) < 1.6 * others.max():
            return False
        sign_m = 1.0 if scores[index] > 0 else -1.0
        # les 9 T : même vérification du sens
        rows_t = np.arange(2 * (PREAMBLE - N_T9 * N_T) + TAP_HI, 2 * PREAMBLE - 1 + TAP_LO)
        sym = np.concatenate([np.zeros(PREAMBLE - N_T9 * N_T), np.tile(T_SYM, N_T9)])
        model = self._design(self._stuff(sym), rows_t, TAP_LO, TAP_HI) @ g
        sign_t = 1.0 if np.vdot(model, r[rows_t + PAD]).real >= 0 else -1.0
        # tout le préambule : canal, bruit, et fréquence affinée par la dérive de phase le long des 531 symboles
        known = preamble_symbols(index, sign_a2, sign_m, sign_t)
        rows = np.arange(TAP_HI, 2 * PREAMBLE - 1 + TAP_LO)
        design = self._design(self._stuff(known), rows, TAP_LO, TAP_HI)
        for _ in range(3):
            g = np.linalg.lstsq(design, r[rows + PAD], rcond=None)[0]
            model = design @ g
            blocks = np.array_split(np.arange(len(rows)), 8)
            phase = np.unwrap(np.angle([np.vdot(model[b], r[rows[b] + PAD]) for b in blocks]))
            centres = np.array([rows[b].mean() for b in blocks]) / FS_B
            slope = np.polyfit(centres, phase, 1)[0] / (2 * np.pi)
            if abs(slope) < 0.02:
                break
            f += slope
            r = raw * np.exp(-2j * np.pi * f * t)
        g = np.linalg.lstsq(design, r[rows + PAD], rcond=None)[0]
        model = design @ g
        noise = float(np.mean(np.abs(r[rows + PAD] - model) ** 2)) * len(rows) / (len(rows) - len(g))
        signal = float(np.mean(np.abs(model) ** 2))
        if signal < 0.4 * noise:                             # trop faible pour espérer quoi que ce soit
            return False
        p.update(mode=MODES[index], f=f, g=g, noise=max(noise, 1e-12 * signal), signal=signal, known=known,
                 signs=(sign_a2, sign_m, sign_t))
        return True

    # ------------------------------------------------------------------ 4. les trames de données
    def _demodulate(self, bb, base, p):
        mode, n0, f = p["mode"], p["n0"], p["f"]
        total = PREAMBLE + FRAME * mode.frames
        r = bb[n0 - PAD - base:n0 + 2 * total + PAD - base].astype(np.complex128)
        r = r * np.exp(-2j * np.pi * f * np.arange(-PAD, 2 * total + PAD) / FS_B)
        sym = np.zeros(total, dtype=np.complex128)
        sym[:PREAMBLE] = p["known"]
        probe = p["signs"][2] * T_SYM
        for fr in range(mode.frames):
            k0 = PREAMBLE + FRAME * fr
            sym[k0 + DATA:k0 + FRAME] = probe
        # on ne garde que la partie utile de la réponse du canal : moins d'inconnues, moins de bruit
        g_full = p["g"]
        power = np.abs(g_full) ** 2
        strong = np.flatnonzero(power > max(0.003 * power.max(), 8.0 * p["noise"] / PREAMBLE))
        lo = max(TAP_LO, TAP_LO + int(strong.min()) - 3)
        hi = min(TAP_HI, TAP_LO + int(strong.max()) + 3)
        while hi - lo < 9:
            lo, hi = max(TAP_LO, lo - 1), min(TAP_HI, hi + 1)
        ntap = hi - lo + 1
        # état de départ du suivi du canal : le préambule
        rows = np.arange(hi, 2 * PREAMBLE + lo)
        design = self._design(self._stuff(sym[:PREAMBLE]), rows, lo, hi)
        weight = (2 * FRAME / (1 - FORGET)) / len(rows)
        R = weight * (design.conj().T @ design)
        v = weight * (design.conj().T @ r[rows + PAD])
        ridge = 1e-6 * np.trace(R).real / ntap * np.eye(ntap)
        g = np.linalg.solve(R + ridge, v)
        noise = p["noise"]
        # positions relatives, les mêmes pour toutes les trames
        rows_d = np.arange(lo, 2 * (DATA - 1) + hi + 1)                      # échantillons touchés par les 30 symboles
        ksym = np.arange(-BEFORE, FRAME)
        tap = rows_d[:, None] - 2 * ksym[None, :]
        idx_g = np.where((tap >= lo) & (tap <= hi), tap - lo, ntap)          # ntap = case vide (zéro)
        rows_u = np.arange(lo, 2 * FRAME + lo)                               # échantillons servant à suivre le canal
        q = rows_u[:, None] - np.arange(lo, hi + 1)[None, :]
        idx_s = np.where((q % 2 == 0) & (q // 2 >= -BEFORE) & (q // 2 < FRAME), q // 2 + BEFORE, BEFORE + FRAME)
        points = CONST[mode.bps]
        vals = np.arange(len(points))
        ones = np.stack([((vals >> (mode.bps - 1 - b)) & 1).astype(bool) for b in range(mode.bps)])
        llr = np.empty((mode.frames * DATA, mode.bps))
        eye = np.eye(DATA)
        cols_known = np.concatenate([np.arange(BEFORE), np.arange(BEFORE + DATA, BEFORE + FRAME)])
        for fr in range(mode.frames):
            k0 = PREAMBLE + FRAME * fr
            local = np.concatenate([sym[k0 - BEFORE:k0 + FRAME], [0.0]])
            scr = SCRAMBLE_SIGN[(DATA * fr + np.arange(DATA)) % 120]
            ru = r[2 * k0 + rows_u + PAD]
            g_now, noise_now = g, noise
            for _ in range(PASSES):
                G = np.concatenate([g_now, [0.0]])[idx_g]
                rx = r[2 * k0 + rows_d + PAD] - G[:, cols_known] @ local[cols_known]    # on retire les symboles connus
                Gd = G[:, BEFORE:BEFORE + DATA]
                inv = np.linalg.inv(Gd.conj().T @ Gd + noise_now * eye)        # moindres carrés avec bruit
                est = inv @ (Gd.conj().T @ rx)
                gain = np.clip(1.0 - noise_now * inv.diagonal().real, 1e-3, 0.999)    # part du symbole retrouvée
                z = est / gain * scr
                nu = (1.0 - gain) / gain                                      # bruit restant sur chaque symbole
                logp = -np.abs(z[:, None] - points[None, :]) ** 2 / nu[:, None]
                prob = np.exp(logp - logp.max(axis=1, keepdims=True))
                prob /= prob.sum(axis=1, keepdims=True)
                # symboles « probables » (moyenne pondérée des phases possibles) : un symbole douteux pèse peu
                local[BEFORE:BEFORE + DATA] = (prob @ points) * scr
                S = local[idx_s]
                R_new = FORGET * R + S.conj().T @ S                           # suivi du canal : on oublie peu à peu le passé
                v_new = FORGET * v + S.conj().T @ ru
                g_now = np.linalg.solve(R_new + ridge, v_new)
                noise_now = max(0.8 * noise + 0.2 * float(np.mean(np.abs(ru - S @ g_now) ** 2)), 1e-9 * p["signal"])
            for b in range(mode.bps):
                llr[DATA * fr:DATA * (fr + 1), b] = np.log(prob[:, ones[b]].sum(axis=1) + 1e-30) - np.log(prob[:, ~ones[b]].sum(axis=1) + 1e-30)
            sym[k0:k0 + DATA] = local[BEFORE:BEFORE + DATA]
            R, v, g, noise = R_new, v_new, g_now, noise_now
        # 5. désentrelacement, répétition, Viterbi
        coded = np.clip(llr.ravel(), -30.0, 30.0)[interleaver(mode)]
        if mode.rep == 2:
            coded = coded.reshape(-1, 2).sum(axis=1)
        bits = viterbi(coded)
        data = np.packbits(bits[:8 * (len(bits) // 8)], bitorder="little").tobytes()
        self.bursts += 1
        snr = 10 * np.log10(p["signal"] / p["noise"])
        self.last = {"rate": mode.rate, "slot": mode.slot, "snr": snr, "offset": f, "mode": mode.index,
                     "taps": (lo, hi), "signs": p["signs"], "start": n0 / FS_B, "ok": False}
        msgs = parse_pdu(data, self.aircraft)
        if not msgs:
            return
        self.good += 1
        self.last["ok"] = True
        for m in msgs:
            m.update(rate=mode.rate, snr=round(float(snr), 1), offset=round(float(f), 1), time=n0 / FS_B)
            self.count += 1
            self.messages.append(m)
            self._locate(m)
            if self.emit is not None:
                self.emit(m)

    def _locate(self, m):
        """Retient, pour la carte, la position annoncée par un avion et celle de la station au sol entendue."""
        gs = m.get("gs")
        if m.get("dir") == "up" and gs in STATIONS and gs not in self.ground:
            self.ground[gs] = {"id": "sol-%d" % gs, "name": "Station HFDL " + STATIONS[gs][0], "lat": STATIONS[gs][1], "lon": STATIONS[gs][2]}
        lat, lon = m.get("lat"), m.get("lon")
        if lat is None or lon is None or not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (abs(lat) < 1e-4 and abs(lon) < 1e-4):
            return                                           # pas de position, ou position vide (0, 0)
        key = m.get("icao") or m.get("flight")
        if not key:
            return
        self.positions[key] = {"id": str(key), "flight": m.get("flight", ""), "icao": m.get("icao", ""), "lat": lat, "lon": lon,
                               "utc": m.get("utc", "")}
        while len(self.positions) > 500:
            self.positions.pop(next(iter(self.positions)))


# --------------------------------------------------------------------------------------------- 6. lecture des blocs
STATIONS = {       # table du système HFDL, version 52 : numéro -> (nom, latitude, longitude, fréquences en kHz dans l'ordre de la table)
    1: ("San Francisco (États-Unis)", 38.3846, -121.7596, (21934, 17919, 13276, 11327, 10081, 8927, 6559, 5508)),
    2: ("Molokai (Hawaï)", 21.1844, -157.1868, (21937, 17919, 13324, 13312, 13276, 11348, 11312, 10027, 8936, 8912, 6565, 5514)),
    3: ("Reykjavik (Islande)", 63.8472, -22.4558, (17985, 15025, 11184, 8977, 6712, 5720, 3900)),
    4: ("Riverhead (New York)", 40.8819, -72.6376, (21931, 17919, 13276, 11387, 8912, 6661, 5652)),
    5: ("Auckland (Nouvelle-Zélande)", -37.0158, 174.8096, (17916, 13351, 10084, 8921, 6535, 5583)),
    6: ("Hat Yai (Thaïlande)", 6.9375, 100.3885, (21949, 17928, 13270, 10066, 8825, 6535, 5655)),
    7: ("Shannon (Irlande)", 52.7441, -8.9268, (11384, 10081, 8942, 8843, 6532, 5547, 3455, 2998)),
    8: ("Johannesburg (Afrique du Sud)", -26.1297, 28.2061, (21949, 17922, 13321, 11321, 8834, 5529, 4681, 3016)),
    9: ("Barrow (Alaska)", 71.2585, -156.5774, (21937, 21928, 17934, 17919, 11354, 10093, 10027, 8936, 8927, 6646, 5544, 5538,
                                                5529, 4687, 4654, 3497, 3007, 2992, 2944)),
    10: ("Muan (Corée du Sud)", 35.0324, 126.2386, (21931, 17958, 13342, 10060, 8939, 6619, 5502, 2941)),
    11: ("Albrook (Panama)", 9.0847, -79.3740, (17901, 13264, 10063, 8894, 6589, 5589)),
    13: ("Santa Cruz (Bolivie)", -17.6712, -63.1571, (21997, 17916, 13315, 11318, 8957, 6628, 4660)),
    14: ("Krasnoïarsk (Russie)", 56.1526, 92.5833, (21990, 17912, 13321, 10087, 8886, 6596, 5622)),
    15: ("Al Muharraq (Bahreïn)", 26.3085, 50.4723, (21982, 17967, 13312, 10030, 8885, 6646, 5544, 2986)),
    16: ("Agana (Guam)", 13.4888, 144.8282, (21928, 17919, 13312, 11306, 8927, 6652, 5451)),
    17: ("Canarias (Espagne)", 27.9609, -15.4056, (21955, 17928, 13303, 11348, 8948, 6529)),
}
SYSTABLE_VERSION = 52

LPDU_TYPES = {0x0D: "données", 0x1D: "données avec accusé", 0x2F: "connexion refusée", 0x3F: "déconnexion",
              0x4F: "reprise de connexion", 0x5F: "reprise de connexion acceptée", 0x8F: "demande de connexion",
              0x9F: "connexion acceptée", 0xBF: "demande de connexion (DLS)"}


def _crc_table():
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
        table.append(c)
    return table


_CRC = _crc_table()


def crc16(data):
    """CRC-16 des blocs HFDL (le même que celui des trames HDLC : polynôme 1021 à l'envers, départ FFFF, inversé)."""
    crc = 0xFFFF
    for b in data:
        crc = (crc >> 8) ^ _CRC[(crc ^ b) & 0xFF]
    return crc ^ 0xFFFF


def _check(buf, n):
    """Les n premiers octets sont suivis de leur contrôle (2 octets, poids faible d'abord)."""
    return len(buf) >= n + 2 and crc16(buf[:n]) == buf[n] | (buf[n + 1] << 8)


def station_name(gs):
    return STATIONS[gs][0] if gs in STATIONS else "station n° %d" % gs


def station_freqs(gs, mask):
    """Masque de 20 bits -> fréquences en kHz (le bit n° i désigne la i-ième fréquence de la station)."""
    freqs = STATIONS.get(gs, (None, 0, 0, ()))[3]
    return [freqs[i] if i < len(freqs) else None for i in range(20) if (mask >> i) & 1]


def _icao(b):
    """Adresse OACI de l'avion (24 bits) : chaque octet est transmis à l'envers."""
    return "%06X" % sum(int("{:08b}".format(x)[::-1], 2) << (8 * (2 - i)) for i, x in enumerate(b[:3]))


def _coord(c):
    """Latitude ou longitude sur 20 bits signés : 0x7FFFF vaut 180°."""
    if c & 0x80000:
        c -= 0x100000
    return c * 180.0 / 0x7FFFF


def _position(buf, out):
    """Champs communs aux comptes rendus : vol, position, heure (par pas de 2 secondes)."""
    out["flight"] = bytes(buf[2:8]).decode("ascii", "replace").strip("\x00 ")
    out["lat"] = round(_coord(buf[8] | buf[9] << 8 | (buf[10] & 0xF) << 16), 5)
    out["lon"] = round(_coord(buf[10] >> 4 | buf[11] << 4 | buf[12] << 12), 5)
    secs = 2 * (buf[13] | buf[14] << 8)
    out["utc"] = "%02d:%02d:%02d" % (secs // 3600 % 24, secs % 3600 // 60, secs % 60)


def _acars(buf, out):
    """Message ACARS enveloppé (après l'octet SOH) : chaque caractère a 7 bits utiles.
    Un numéro de bloc en chiffre signale un message d'avion : son texte commence par un numéro et le vol."""
    c = bytes(x & 0x7F for x in buf)
    if len(c) < 12:
        return
    text = c[12:]
    if text[:1] == b"\x02":
        text = text[1:]
    for stop in (b"\x03", b"\x17"):
        if stop in text:
            text = text[:text.index(stop)]
    text = text.decode("ascii", "replace")
    out.update(acars=True, registration=c[1:8].decode("ascii", "replace").strip(". "), label=c[9:11].decode("ascii", "replace"),
               block=c[11:12].decode("ascii", "replace"))
    if out["block"].isdigit() and len(text) >= 10:
        out["msn"], out["flight"], text = text[:4], text[4:10].strip(), text[10:]
    out["text"] = " ".join("".join(ch if 32 <= ord(ch) < 127 else " " for ch in text).split())


def _hfnpdu(buf, out):
    """Contenu d'un bloc de données : compte rendu de l'avion ou message ACARS."""
    if len(buf) < 2 or buf[0] != 0xFF:
        out["content"] = "données (%d octets)" % len(buf)
        return
    kind = buf[1]
    if kind == 0xD1 and len(buf) >= 47:
        out["content"] = "compte rendu de performances"
        _position(buf, out)
        out["gs_heard"], out["freq_id"] = buf[17] & 0x7F, buf[18]
    elif kind == 0xD5 and len(buf) >= 15:
        out["content"] = "fréquences entendues"
        _position(buf, out)
        heard = []
        for pos in range(15, len(buf) - 5, 6):
            gs = buf[pos] & 0x7F
            heard.append((gs, station_freqs(gs, buf[pos + 1] | buf[pos + 2] << 8 | (buf[pos + 3] & 0xF) << 16)))
        out["heard"] = heard
    elif kind == 0xFF:
        out["content"] = "ACARS"
        if len(buf) > 2 and buf[2] == 0x01:
            _acars(buf[3:], out)
    elif kind == 0xD0:
        out["content"] = "table du système (partie %d sur %d)" % ((buf[2] & 0xF) + 1, (buf[2] >> 4) + 1) if len(buf) >= 5 else "table du système"
    elif kind == 0xD2:
        out["content"] = "demande de la table du système"
    elif kind == 0xDE:
        out["content"] = "écho retardé"
    else:
        out["content"] = "données de type 0x%02X" % kind


def _lpdu(buf, head, aircraft):
    """Un bloc LPDU : type, contenu, contrôle sur 2 octets."""
    n = len(buf) - 2
    if n < 1 or not _check(buf, n):
        return None
    out = dict(head, type=buf[0], what=LPDU_TYPES.get(buf[0], "type 0x%02X" % buf[0]))
    if buf[0] in (0x0D, 0x1D):
        _hfnpdu(buf[1:n], out)
    elif buf[0] in (0x9F, 0x5F) and n >= 5:
        out["icao"], out["assigned"] = _icao(buf[1:4]), buf[4]
        aircraft[buf[4]] = out["icao"]
    elif buf[0] in (0x2F, 0x3F) and n >= 5:
        out["icao"], out["reason"] = _icao(buf[1:4]), buf[4]
        for key in [k for k, val in aircraft.items() if val == out["icao"]]:
            del aircraft[key]
    elif buf[0] in (0x4F, 0x8F, 0xBF) and n >= 4:
        out["icao"] = _icao(buf[1:4])
    if "icao" not in out and out.get("ac") in aircraft:
        out["icao"] = aircraft[out["ac"]]
    return out


def parse_pdu(data, aircraft=None):
    """Octets décodés d'une salve -> liste de messages (dictionnaires).  Liste vide si un contrôle est faux.

    Clés : kind (« annonce » ou « bloc »), dir (« up » = sol vers avion, « down » = avion vers sol), gs (station),
    ac (numéro de l'avion sur la fréquence), puis selon le cas : stations, icao, flight, lat, lon, utc, registration,
    label, text..."""
    aircraft = {} if aircraft is None else aircraft
    data = bytes(data)
    if len(data) < 4:
        return []
    if not data[0] & 1:                                      # annonce d'une station (SPDU), 64 octets + contrôle
        if not _check(data, 64):
            return []
        b = data
        stations = [(b[1] & 0x7F, bool(b[1] & 0x80), b[54] >> 4 | b[55] << 4 | b[56] << 12),
                    (b[57] & 0x7F, bool(b[57] & 0x80), b[58] | b[59] << 8 | (b[60] & 0xF) << 16),
                    (b[60] >> 4 | (b[61] & 0x7) << 4, bool(b[61] & 0x8), b[61] >> 4 | b[62] << 4 | b[63] << 12)]
        return [{"kind": "annonce", "dir": "up", "gs": b[1] & 0x7F, "frame": b[2] | (b[3] & 0xF) << 8, "slot": b[3] >> 4,
                 "systable": b[53] | (b[54] & 0xF) << 8, "change": b[0] >> 6,
                 "stations": [{"gs": gs, "utc_sync": sync, "freqs": station_freqs(gs, mask), "mask": mask} for gs, sync, mask in stations]}]
    out = []
    if data[0] & 2:                                          # avion vers sol
        count = (data[0] >> 2) & 0xF
        head_len = 6 + count
        if not _check(data, head_len):
            return []
        head = {"kind": "bloc", "dir": "down", "gs": data[1] & 0x7F, "ac": data[2]}
        pos = head_len + 2
        for i in range(count):
            size = data[6 + i] + 1
            if pos + size > len(data):
                break
            m = _lpdu(data[pos:pos + size], head, aircraft)
            if m:
                out.append(m)
            pos += size
        return out or [dict(head, what="en-tête seul", type=None)]
    planes = ((data[0] >> 4) & 7) + 1                        # sol vers un ou plusieurs avions
    head_len, entries = 2, []
    for _ in range(planes):
        if len(data) < head_len + 2:
            return []
        count = data[head_len + 1] >> 4
        entries.append((data[head_len], count, head_len + 2))
        head_len += 2 + count
    if not _check(data, head_len):
        return []
    pos = head_len + 2
    for ac, count, sizes_at in entries:
        head = {"kind": "bloc", "dir": "up", "gs": data[1] & 0x7F, "ac": ac}
        for i in range(count):
            size = data[sizes_at + i] + 1
            if pos + size > len(data):
                return out
            m = _lpdu(data[pos:pos + size], head, aircraft)
            if m:
                out.append(m)
            pos += size
    return out or [{"kind": "bloc", "dir": "up", "gs": data[1] & 0x7F, "ac": entries[0][0], "what": "en-tête seul", "type": None}]


def _latlon(m):
    return "%.4f°%s %.4f°%s" % (abs(m["lat"]), "N" if m["lat"] >= 0 else "S", abs(m["lon"]), "E" if m["lon"] >= 0 else "O")


def format_hfdl(m):
    """Une ligne de texte pour un message."""
    gs = station_name(m["gs"])
    if m["kind"] == "annonce":
        parts = []
        for s in m["stations"]:
            freqs = " ".join(str(f) if f else "?" for f in s["freqs"]) or "aucune"
            parts.append("%s : %s kHz" % (station_name(s["gs"]).split(" (")[0], freqs))
        return "HFDL  %s  annonce, fréquences écoutées — %s  (table n° %d)" % (gs, " | ".join(parts), m["systable"])
    plane = "avion " + (m["icao"] if m.get("icao") else "n° %d" % m["ac"])
    line = "HFDL  %s → %s" % ((plane, gs) if m["dir"] == "down" else (gs, plane))
    bits = [m.get("content") or m["what"]]
    if m.get("acars"):
        bits += [m.get("registration") or "", "étiquette " + m.get("label", "")]
    if m.get("flight"):
        bits.append("vol " + m["flight"])
    if "lat" in m and (m["lat"], m["lon"]) != (0.0, 0.0):
        bits += [_latlon(m), m["utc"] + " UTC"]
    if "assigned" in m:
        bits.append("devient l'avion n° %d" % m["assigned"])
    if m.get("heard"):
        bits.append("entend " + ", ".join("%s (%s)" % (station_name(g).split(" (")[0], " ".join(str(f) for f in fr if f) or "-") for g, fr in m["heard"]))
    if m.get("text"):
        bits.append(m["text"])
    return line + "  " + "  ".join(b for b in bits if b) + "  [%d bit/s, %+.0f dB]" % (m.get("rate", 0), m.get("snr", 0))


# --------------------------------------------------------------------------------------------- fabrication de blocs (essais)
def _with_crc(b):
    c = crc16(b)
    return bytes(b) + bytes([c & 0xFF, c >> 8])


def _rev(icao):
    return bytes(int("{:08b}".format((icao >> s) & 0xFF)[::-1], 2) for s in (16, 8, 0))


def build_spdu(gs, masks, systable=SYSTABLE_VERSION, frame=100, slot=0):
    """Annonce d'une station.  masks : trois couples (station, masque des fréquences écoutées), la première étant gs."""
    b = bytearray(64)
    (g0, m0), (g1, m1), (g2, m2) = masks
    b[0] = 0x04                                              # annonce (bit 0 à zéro), version 1
    b[1] = (g0 & 0x7F) | 0x80
    b[2], b[3] = frame & 0xFF, ((frame >> 8) & 0xF) | (slot << 4)
    b[53] = systable & 0xFF
    b[54] = ((systable >> 8) & 0xF) | ((m0 & 0xF) << 4)
    b[55], b[56] = (m0 >> 4) & 0xFF, (m0 >> 12) & 0xFF
    b[57] = (g1 & 0x7F) | 0x80
    b[58], b[59] = m1 & 0xFF, (m1 >> 8) & 0xFF
    b[60] = ((m1 >> 16) & 0xF) | ((g2 & 0xF) << 4)
    b[61] = ((g2 >> 4) & 0x7) | 0x8 | ((m2 & 0xF) << 4)
    b[62], b[63] = (m2 >> 4) & 0xFF, (m2 >> 12) & 0xFF
    return _with_crc(b)


def build_lpdu(kind, payload=b""):
    return _with_crc(bytes([kind]) + bytes(payload))


def build_downlink(ac, gs, lpdus):
    head = bytes([0x03 | (len(lpdus) << 2), gs & 0x7F, ac, 0, 0, 0]) + bytes(len(l) - 1 for l in lpdus)
    return _with_crc(head) + b"".join(lpdus)


def build_uplink(gs, planes):
    """planes : liste de (numéro d'avion, [blocs LPDU])."""
    head = bytes([0x01 | ((len(planes) - 1) << 4), (gs & 0x7F) | 0x80])
    for ac, lpdus in planes:
        head += bytes([ac, len(lpdus) << 4]) + bytes(len(l) - 1 for l in lpdus)
    return _with_crc(head) + b"".join(l for _, lpdus in planes for l in lpdus)


def _coord_bits(deg):
    return int(round(deg * 0x7FFFF / 180.0)) & 0xFFFFF


def build_performance(flight, lat, lon, utc_s, gs=7, freq_id=2):
    """Compte rendu de performances d'un avion (47 octets) : vol, position, heure."""
    b = bytearray(47)
    b[0], b[1] = 0xFF, 0xD1
    b[2:8] = flight.encode("ascii").ljust(6)[:6]
    la, lo = _coord_bits(lat), _coord_bits(lon)
    b[8], b[9], b[10] = la & 0xFF, (la >> 8) & 0xFF, ((la >> 16) & 0xF) | ((lo & 0xF) << 4)
    b[11], b[12] = (lo >> 4) & 0xFF, (lo >> 12) & 0xFF
    b[13], b[14] = (utc_s // 2) & 0xFF, (utc_s // 2) >> 8
    b[15], b[17], b[18] = 2, gs, freq_id
    return bytes(b)


def build_acars(registration, label, text, mode="2", down=True, msn="M01A", flight="AF0123"):
    """Message ACARS enveloppé : parité impaire sur chaque caractère, contrôle de bloc, comme en VHF.
    Numéro de bloc : un chiffre pour un avion, une lettre pour le sol."""
    body = (mode + registration.rjust(7, ".")[:7] + "\x15" + label[:2] + ("1" if down else "A") + "\x02"
            + ((msn + flight) if down else "") + text + "\x03")
    raw = bytes((ord(ch) & 0x7F) | (0x80 if not bin(ord(ch) & 0x7F).count("1") & 1 else 0) for ch in body)
    crc = 0
    for x in raw:
        crc ^= x
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return bytes([0xFF, 0xFF, 0x01]) + raw + bytes([crc & 0xFF, crc >> 8, 0x7F])


def build_logon(icao, assigned=None):
    """Demande de connexion d'un avion, ou (avec `assigned`) l'acceptation par la station."""
    if assigned is None:
        return build_lpdu(0x8F, _rev(icao))
    return build_lpdu(0x9F, _rev(icao) + bytes([assigned, 0, 0, 0]))


try:
    import sdr_dsp_hfdl as _hfdl_cpp
except ImportError:
    _hfdl_cpp = None

if _hfdl_cpp is not None:
    crc16 = _hfdl_cpp.crc16
    conv_encode = _hfdl_cpp.conv_encode
    viterbi = _hfdl_cpp.viterbi
    capacity = _hfdl_cpp.capacity
    preamble_symbols = _hfdl_cpp.preamble_symbols
    burst_symbols = _hfdl_cpp.burst_symbols

    def interleaver(mode):
        return _hfdl_cpp.interleaver(mode.index if hasattr(mode, "index") else int(mode))


try:
    import sdr_dsp_hfdl_decoder as _hfdl_decoder_cpp
except ImportError:
    _hfdl_decoder_cpp = None


if _hfdl_decoder_cpp is None:
    class HFDLDecoder(PyHFDLDecoder):
        pass
else:
    class HFDLDecoder:
        def __init__(self, fs, emit=None, threaded=None):
            self.fs = float(fs)
            self.emit = emit
            self.threaded = (emit is not None) if threaded is None else bool(threaded)
            self._impl = _hfdl_decoder_cpp.HFDLDemodulator(self.fs, self._on_pdu)
            self.messages = collections.deque(maxlen=300)
            self.history = collections.deque(maxlen=400)
            self.aircraft = {}
            self.positions = {}
            self.ground = {}
            self.count = 0
            self.last = None
            self.samples = 0
            self._jobs = queue.Queue()
            self._thread = None

        @property
        def bursts(self):
            return self._impl.bursts

        @property
        def good(self):
            return self._impl.good

        @property
        def ok(self):
            return self._impl.ok

        def _on_pdu(self, info):
            try:
                messages = parse_pdu(info["data"], self.aircraft)
            except Exception:
                return False
            self.last = {"rate": info["rate"], "slot": "simple" if info["simple"] else "double",
                         "snr": info["snr"], "offset": info["offset"], "mode": info["mode"],
                         "taps": info["taps"], "signs": info["signs"], "start": info["start"], "ok": False}
            if not messages:
                return False
            self.last["ok"] = True
            for message in messages:
                message.update(rate=info["rate"], snr=round(float(info["snr"]), 1),
                               offset=round(float(info["offset"]), 1), time=info["start"])
                self.count += 1
                self.messages.append(message)
                self._locate(message)
                if self.emit is not None:
                    self.emit(message)
            return True

        def _locate(self, message):
            return PyHFDLDecoder._locate(self, message)

        def _ensure_thread(self):
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._worker, name="hfdl", daemon=True)
                self._thread.start()

        def _worker(self):
            while True:
                try:
                    item = self._jobs.get(timeout=30.0)
                except queue.Empty:
                    return
                try:
                    if item is None:
                        self._impl.flush()
                    else:
                        self._impl.process(item)
                except Exception:
                    pass
                finally:
                    self._jobs.task_done()

        def process(self, audio):
            if audio is None or len(audio) == 0 or not self.ok:
                return
            values = np.asarray(audio, dtype=np.float32).ravel()
            self.samples += len(values)
            self.history.append(20 * np.log10(float(np.sqrt(np.mean(values.astype(np.float64) ** 2))) + 1e-9))
            if self.threaded:
                self._jobs.put(values.copy())
                self._ensure_thread()
            else:
                self._impl.process(values)

        def feed(self, audio):
            self.process(audio)

        def start(self):
            if self.threaded:
                self._ensure_thread()

        def wait(self):
            if self.threaded and self._thread is not None and self._thread.is_alive():
                self._jobs.join()

        def flush(self):
            if self.samples:
                if self.threaded:
                    self._jobs.put(None)
                    self._ensure_thread()
                else:
                    self._impl.flush()
            self.wait()
            return list(self.messages)

        def on_timer(self):
            pass

        def status(self):
            if not self.ok:
                return "HFDL : débit audio trop faible (il faut au moins 5,5 kHz)"
            if not self.bursts:
                return "HFDL : écoute, aucune salve reçue pour l'instant"
            text = "HFDL : %d salve(s), %d au contrôle juste, %d message(s)" % (self.bursts, self.good, self.count)
            if self.last:
                text += " | dernière : %d bit/s, %+.0f dB, décalage %+.1f Hz" % (
                    self.last["rate"], self.last["snr"], self.last["offset"])
            return text
