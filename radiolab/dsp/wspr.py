"""WSPR (Weak Signal Propagation Reporter) : balises de quelques milliwatts, entendues à l'autre bout du monde.

Protocole de K1JT (guide de WSPR 2.0 ; guide de WSJT-X, « Protocol Specifications »), réécrit ici d'après sa description.

Le signal : 162 symboles de 0,683 s (8192/12000), l'un de quatre sons écartés de 1,46 Hz, à partir de la première
seconde d'une minute paire.  Un symbole porte deux bits : celui de poids faible est la suite de synchronisation,
connue (SYNC) ; celui de poids fort est un bit du message.

Le message : 50 bits (indicatif 28, locator 15, puissance 7), suivis de 31 zéros, passent dans un code convolutif de
longueur 32 et de taux 1/2, ce qui donne 162 bits, mélangés ensuite (l'ordre est celui des numéros écrits à l'envers en
binaire).  Trois formes de message :
    type 1    F4ABC JN18 23            le cas ordinaire
    type 2    EA8/F4ABC 23             préfixe ou suffixe : il n'y a plus de place pour le locator
    type 3    <EA8/F4ABC> IL18AB 23    locator précis ; l'indicatif est réduit à un code de 15 bits, traduit s'il a été
                                       entendu en clair auparavant, sinon affiché <...>

La réception, période par période (2 minutes) :
  1. le son est ramené autour de 0 Hz et réduit à 375 échantillons par seconde (256 par symbole) ;
  2. on mesure la force de chaque son, et on cherche la suite de synchronisation : instant, fréquence, dérive ;
  3. chaque piste est affinée, puis ses bits estimés un par un, par deux et par trois symboles : regrouper gagne
     2 dB quand la phase du signal reste stable ;
  4. le code est défait par une recherche en largeur : à chaque bit, seuls les meilleurs débuts de message sont gardés
     (avec une longueur de 32, l'algorithme de Viterbi demanderait deux milliards d'états) ;
  5. la balise lue est retirée du signal, et on recommence : elle en cachait peut-être une autre.

WSPR n'A PAS DE CONTRÔLE D'ERREUR : tout mélange de bits est « un message ».  Une lecture n'est gardée que si le signal
ressemble assez au message relu (MIN_MATCH, MIN_SYMBOLS) et si celui-ci est plausible : puissance de la liste officielle,
indicatif bien formé.  Seuils réglés sur du bruit.

(La version précédente avait un code, un entrelacement, une synchronisation et des indicatifs inventés : elle ne lisait
que son propre émetteur d'essai, aucune vraie balise.)
"""
import collections
import re
import threading
import time

import numpy as np

SYMBOLS = 162
SYMBOL_S = 8192.0 / 12000.0            # 0,6827 s
TONE_HZ = 12000.0 / 8192.0             # 1,4648 Hz
SLOT_S = 120.0
FS_D = 375.0                           # débit de travail : 256 échantillons par symbole
SPS = 256
N_SLOT = int(SLOT_S * FS_D)
F_CENTER = 1500.0                      # la bande des balises (1400-1600 Hz) est ramenée autour de 0
F_SEARCH = 110.0                       # recherche à ± 110 Hz de F_CENTER
CANDIDATES = 60                        # pistes suivies à chaque passage
T_SEARCH = (-4.0, 6.5)                 # début de l'émission par rapport à la période (1 s en théorie) : les deux horloges peuvent être fausses

MIN_SYNC = 0.06                        # synchronisation d'une piste affinée : 1 si parfaite
MIN_MATCH = 0.65                       # ressemblance entre les bits estimés et ceux du message relu (1 = parfaite)
RARE_MATCH = 0.68                      # la même, pour les types 2 et 3 : rares, et plus faciles à former par hasard
MIN_SYMBOLS = 0.33                     # part de la puissance sur les sons du message relu (0,25 pour du bruit)

SYNC = np.array([int(c) for c in
                 "110000001000111000100101111000000010010100000010110011010001101000011010101010010010110001101010001000"
                 "001001001110110011010001110000010100110000000110101100011000"], dtype=np.int8)
POLY = (0xF2D05351, 0xE4613C47)
INTERLEAVE = np.array([r for r in (int("{:08b}".format(i)[::-1], 2) for i in range(256)) if r < SYMBOLS])   # bit codé -> symbole

POWERS = frozenset(p for p in range(61) if p % 10 in (0, 3, 7))            # puissances permises, en dBm
_ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ "
_CALL = re.compile(r"(?:[A-PR-Z][A-Z]|[A-PR-Z][0-9]|[1-9][A-Z]|[A-PR-Z])[0-9][A-Z]{1,3}")     # préfixe attribué, chiffre, lettres


# ------------------------------------------------------------------ message
def _pack_call(call):
    """Indicatif de 6 signes (le troisième est le chiffre) -> 28 bits."""
    if len(call) > 2 and call[2].isdigit() and len(call) <= 6:
        text = call.ljust(6)
    elif len(call) > 1 and call[1].isdigit() and len(call) <= 5:
        text = " " + call.ljust(5)
    else:
        raise ValueError("indicatif invalide : %r" % call)
    if any(c not in _ALNUM for c in text) or text[1] == " " or any(c.isdigit() for c in text[3:]):
        raise ValueError("indicatif invalide : %r" % call)
    n = _ALNUM.index(text[0]) * 36 + _ALNUM.index(text[1])
    n = n * 10 + int(text[2])
    for c in text[3:]:
        n = n * 27 + (_ALNUM.index(c) - 10)
    return n


def _unpack_call(n):
    """28 bits -> les 6 signes, espaces compris, ou None."""
    if not 0 <= n < 37 * 36 * 10 * 27 ** 3:
        return None
    end = ""
    for _ in range(3):
        n, r = divmod(n, 27)
        end = _ALNUM[r + 10] + end
    n, digit = divmod(n, 10)
    n, second = divmod(n, 36)
    return _ALNUM[n] + _ALNUM[second] + str(digit) + end


def _rot(x, k):
    return ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF


def lookup3(data, seed):
    """Fonction de hachage « lookup3 » de Bob Jenkins (hashlittle, domaine public)."""
    a = b = c = (0xDEADBEEF + len(data) + seed) & 0xFFFFFFFF
    words = lambda part: [int.from_bytes(part[i:i + 4].ljust(4, b"\0"), "little") for i in (0, 4, 8)]
    m = 0xFFFFFFFF
    while len(data) > 12:
        x, y, z = words(data[:12]); data = data[12:]
        a, b, c = (a + x) & m, (b + y) & m, (c + z) & m
        a = ((a - c) & m) ^ _rot(c, 4); c = (c + b) & m
        b = ((b - a) & m) ^ _rot(a, 6); a = (a + c) & m
        c = ((c - b) & m) ^ _rot(b, 8); b = (b + a) & m
        a = ((a - c) & m) ^ _rot(c, 16); c = (c + b) & m
        b = ((b - a) & m) ^ _rot(a, 19); a = (a + c) & m
        c = ((c - b) & m) ^ _rot(b, 4); b = (b + a) & m
    if not data:
        return c
    x, y, z = words(data)
    a, b, c = (a + x) & m, (b + y) & m, (c + z) & m
    c = ((c ^ b) - _rot(b, 14)) & m
    a = ((a ^ c) - _rot(c, 11)) & m
    b = ((b ^ a) - _rot(a, 25)) & m
    c = ((c ^ b) - _rot(b, 16)) & m
    a = ((a ^ c) - _rot(c, 4)) & m
    b = ((b ^ a) - _rot(a, 14)) & m
    return ((c ^ b) - _rot(b, 24)) & m


def call_hash(call):
    """Code de 15 bits qui remplace l'indicatif dans un message de type 3."""
    return lookup3(call.encode("ascii"), 146) & 0x7FFF


def _bits(value, n):
    return [(value >> (n - 1 - k)) & 1 for k in range(n)]


def pack(call, loc, dbm):
    """(indicatif, locator, dBm) -> 50 bits.  Le type est choisi d'après la forme : indicatif simple et locator de
    4 signes (type 1), indicatif composé sans locator (type 2), indicatif entre < > et locator de 6 signes (type 3)."""
    call, loc, dbm = str(call).upper().strip(), str(loc or "").upper().strip(), int(dbm)
    if dbm not in POWERS:
        raise ValueError("puissance hors de la liste : %d dBm" % dbm)
    if call.startswith("<"):
        if not re.fullmatch(r"[A-R]{2}[0-9]{2}[A-X]{2}", loc):
            raise ValueError("locator invalide : %r" % loc)
        n, m = _pack_call(loc[1:] + loc[0]), call_hash(call.strip("<>")) * 128 + 64 - (dbm + 1)
    elif "/" in call:
        # le protocole ne connaît que ces suffixes : un signe, ou un nombre de 10 à 99.  /00 à /09 n'existent pas : leurs
        # codes seraient ceux de /Q à /Z, que le récepteur doit lire comme tels
        left, _, right = call.partition("/")
        if len(left) > 2 and re.fullmatch(r"[0-9A-Z]|[1-9][0-9]", right):
            value = 60000 + (_ALNUM.index(right) if len(right) == 1 else 26 + int(right))
            base = left
        elif not re.fullmatch(r"[0-9A-Z]{1,3}", left) or len(right) < 3:
            raise ValueError("préfixe ou suffixe impossible en WSPR : %r" % call)
        else:                                                                    # préfixe de 1 à 3 signes
            value = 0
            for c in left.rjust(3):
                value = value * 37 + _ALNUM.index(c)
            base = right
        add, value = divmod(value, 32768)
        n, m = _pack_call(base), value * 128 + 64 + dbm + 1 + add
    else:
        if not re.fullmatch(r"[A-R]{2}[0-9]{2}", loc):
            raise ValueError("locator invalide : %r" % loc)
        square = (179 - 10 * (ord(loc[0]) - 65) - int(loc[2])) * 180 + 10 * (ord(loc[1]) - 65) + int(loc[3])
        n, m = _pack_call(call), square * 128 + dbm + 64
    return _bits(n, 28) + _bits(m, 22)


def unpack(bits, hashes=None):
    """50 bits -> (indicatif, locator, dBm), ou None si ce n'est pas un message plausible.
    `hashes` : codes de 15 bits déjà traduits (complété ici avec les indicatifs lus en clair)."""
    if len(bits) != 50:
        return None
    value = int("".join(str(int(b)) for b in bits), 2)
    n, m = value >> 22, value & 0x3FFFFF
    text = _unpack_call(n)
    if text is None:
        return None
    kind, field = (m & 127) - 64, m >> 7
    if kind < 0:                                                                 # type 3
        dbm, loc = -(kind + 1), text[5] + text[:5]
        if dbm not in POWERS or not re.fullmatch(r"[A-R]{2}[0-9]{2}[A-X]{2}", loc):
            return None
        return "<%s>" % (hashes or {}).get(field, "..."), loc[:4] + loc[4:].lower(), dbm
    call = text.strip()
    if not _CALL.fullmatch(call) or (text[0] == " ") != (len(call) > 1 and call[1].isdigit() and not (len(call) > 2 and call[2].isdigit())):
        return None
    if kind in POWERS:                                                           # type 1
        if field >= 180 * 180:
            return None
        lon, lat = 179 - field // 180, field % 180
        loc, dbm = "%s%s%d%d" % (chr(65 + lon // 10), chr(65 + lat // 10), lon % 10, lat % 10), kind
    else:                                                                        # type 2
        add = kind % 10 - max(p for p in (0, 3, 7) if p <= kind % 10)
        dbm, field = kind - add, field + 32768 * (add - 1)
        if dbm not in POWERS:
            return None
        if field < 60000:
            prefix = "".join(_ALNUM[field // d % 37] for d in (1369, 37, 1))
            if field >= 37 ** 3 or not re.fullmatch(r" *[0-9A-Z]+", prefix):
                return None
            call = prefix.strip() + "/" + call
        elif field - 60000 < 36:
            call += "/" + _ALNUM[field - 60000]
        elif field - 60000 < 126:
            call += "/%02d" % (field - 60026)
        else:
            return None
        loc = ""
    if hashes is not None:
        hashes[call_hash(call)] = call
    return call, loc, dbm


# ------------------------------------------------------------------ code convolutif
def convolve(bits):
    """81 bits (message, puis 31 zéros) -> 162 bits codés."""
    reg, out = 0, []
    for b in bits:
        reg = ((reg << 1) | int(b)) & 0xFFFFFFFF
        out += [bin(reg & p).count("1") & 1 for p in POLY]
    return out


def encode(call, loc, dbm):
    """Message -> 162 symboles, de 0 à 3."""
    return symbols(pack(call, loc, dbm))


def symbols(bits):
    out = SYNC.copy()
    out[INTERLEAVE] += 2 * np.array(convolve(list(bits) + [0] * 31), dtype=np.int8)
    return out


def _parity(x):
    for k in (16, 8, 4, 2, 1):
        x = x ^ (x >> np.uint32(k))
    return x & np.uint32(1)


def search(soft, width=1024):
    """Valeurs estimées des 162 bits codés, dans l'ordre du code (positif = 1) -> (50 bits, ressemblance de 0 à 1).

    Recherche en largeur : les débuts de message sont prolongés d'un bit à la fois et notés sur les deux valeurs que ce
    bit produit ; on garde les `width` mieux notés.  Durée fixe, contrairement à la recherche séquentielle de Fano."""
    soft = np.asarray(soft, dtype=np.float32)
    norm = float(np.sqrt(SYMBOLS * np.sum(soft.astype(np.float64) ** 2)))
    if norm <= 0:
        return None, 0.0
    reg, score = np.zeros(1, dtype=np.uint32), np.zeros(1, dtype=np.float32)
    message = np.zeros(1, dtype=np.uint64)
    pa, pb = (np.uint32(p) for p in POLY)
    for k in range(81):
        a, b = soft[2 * k], soft[2 * k + 1]
        shifted = reg << np.uint32(1)
        if k < 50:                                            # les deux polynômes sont impairs : un bit 1 inverse les deux sorties
            sa, sb = _parity(shifted & pa).astype(np.float32) * 2 - 1, _parity(shifted & pb).astype(np.float32) * 2 - 1
            gain = sa * a + sb * b
            score = np.concatenate([score + gain, score - gain])
            reg = np.concatenate([shifted, shifted | np.uint32(1)])
            message = np.concatenate([message << np.uint64(1), (message << np.uint64(1)) | np.uint64(1)])
            if len(score) > width:
                keep = np.argpartition(score, len(score) - width)[-width:]
                reg, score, message = reg[keep], score[keep], message[keep]
        else:                                                 # les 31 zéros : rien à deviner, seulement à noter
            sa, sb = _parity(shifted & pa).astype(np.float32) * 2 - 1, _parity(shifted & pb).astype(np.float32) * 2 - 1
            score = score + sa * a + sb * b
            reg = shifted
    best = int(np.argmax(score))
    return _bits(int(message[best]), 50), float(score[best]) / norm


# ------------------------------------------------------------------ recherche dans une période
_TIME = np.arange(SPS) / FS_D
_TONES = np.exp(-2j * np.pi * ((np.arange(4) - 1.5) * TONE_HZ)[:, None] * _TIME[None, :]).astype(np.complex64)
_SIGN = (2 * SYNC - 1).astype(np.float32)
_K = np.arange(SYMBOLS)
_TRIPLES = {}
for _n in (1, 2, 3):                                          # suites de bits possibles pour 1, 2 ou 3 symboles
    _TRIPLES[_n] = np.array([[(v >> (_n - 1 - j)) & 1 for j in range(_n)] for v in range(1 << _n)])


def _correlate(x, start, f0, drift):
    """Corrélations complexes (162, 4) avec les quatre sons ; `drift` : variation en Hz du début à la fin."""
    begin = start + SPS * _K
    freq = f0 + drift * (_K / (SYMBOLS - 1.0) - 0.5)
    ok = (begin >= 0) & (begin + SPS <= len(x))
    seg = np.zeros((SYMBOLS, SPS), dtype=np.complex64)
    if ok.all():
        seg = x[start:start + SYMBOLS * SPS].reshape(SYMBOLS, SPS)
    else:
        for k in np.nonzero(ok)[0]:
            seg[k] = x[begin[k]:begin[k] + SPS]
    # phase continue d'un symbole à l'autre : nécessaire pour les regrouper
    phase = np.concatenate([[0.0], np.cumsum(freq[:-1]) * SYMBOL_S])
    if drift:
        mixed = seg * np.exp(-2j * np.pi * (freq[:, None] * _TIME[None, :])).astype(np.complex64)
    else:
        mixed = seg * np.exp(-2j * np.pi * f0 * _TIME).astype(np.complex64)
    # les sons sont centrés sur f0 (-1,5 à +1,5 écart) : d'un symbole au suivant, un demi-tour de plus
    turn = np.exp(-2j * np.pi * (phase - 0.5 * _K)).astype(np.complex64)
    return (mixed @ _TONES.T) * turn[:, None]


def _sync(c):
    """Netteté de la synchronisation pour ces corrélations : 1 si parfaite."""
    a = np.abs(c)
    return float(np.sum(_SIGN * (a[:, 1] + a[:, 3] - a[:, 0] - a[:, 2])) / (np.sum(a) + 1e-30))


def _soft(c, group):
    """Valeur estimée du bit de chaque symbole, en regroupant `group` symboles de même phase."""
    pair = np.stack([c[_K, SYNC], c[_K, SYNC + 2]])           # son attendu si le bit vaut 0, et s'il vaut 1
    if group == 1:
        out = np.abs(pair[1]) - np.abs(pair[0])
    else:
        out = np.zeros(SYMBOLS)
        patterns = _TRIPLES[group]
        first = np.arange(0, SYMBOLS - group + 1, group)
        if first[-1] + group < SYMBOLS:
            first = np.append(first, SYMBOLS - group)
        total = np.abs(sum(pair[patterns[:, j]][:, first + j] for j in range(group)))
        for j in range(group):
            one = patterns[:, j] == 1
            out[first + j] = total[one].max(axis=0) - total[~one].max(axis=0)
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-30)


def _subtract(x, start, f0, drift, sym):
    """Retire de `x` la balise lue : on la refabrique, on mesure son amplitude et sa phase au fil du temps, on soustrait."""
    freq = f0 + drift * (_K / (SYMBOLS - 1.0) - 0.5) + (sym - 1.5) * TONE_HZ
    wave = np.exp(2j * np.pi * np.cumsum(np.repeat(freq, SPS)) / FS_D).astype(np.complex64)
    a, b = max(start, 0), min(start + len(wave), len(x))
    wave = wave[a - start:b - start]
    window = np.hanning(363)[1:-1].astype(np.float32)
    near = np.convolve(x[a:b] * np.conj(wave), window, "same") / np.convolve(np.ones(b - a, dtype=np.float32), window, "same")
    x[a:b] -= near.astype(np.complex64) * wave


def _noise_density(x):
    """Bruit de la bande des balises, en puissance par Hz.

    La médiane ne convient pas : aux heures chargées, les balises occupent la moitié des 200 Hz.  On prend les fréquences
    les plus calmes (une sur dix) du spectre moyen de l'émission, lissé sur 4 Hz."""
    n = 512
    window = np.hanning(n).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x[int(2 * FS_D):int(110 * FS_D)], n)[::n // 2]
    spec = np.mean(np.abs(np.fft.fft(frames * window, axis=1)) ** 2, axis=0) / (np.sum(window ** 2) * FS_D)
    half = int(F_SEARCH / FS_D * n)
    band = np.convolve(spec[np.r_[-half:half + 1]], np.ones(5) / 5, "valid")
    return float(np.quantile(band, 0.1)) * 1.06 + 1e-30       # 1,06 : le dixième le plus calme d'un bruit uni est un peu sous sa moyenne


def decode_slot(x, hashes=None, passes=3, stop=None):
    """Balises d'une période : `x`, 120 s à 375 Hz, autour de F_CENTER.  Liste de dictionnaires."""
    x = np.array(x, dtype=np.complex64)
    hashes = {} if hashes is None else hashes
    out, known = [], set()
    if len(x) < SYMBOLS * SPS or not np.any(x):
        return out
    hop, nfft = SPS // 4, 2 * SPS                             # un quart de symbole ; demi-raies de 0,73 Hz
    bin_hz = FS_D / nfft
    first, last = (int(np.floor(t * FS_D / hop)) for t in T_SEARCH)
    pad = max(-first, 0) * hop
    half = int(round((F_SEARCH + 6.0) / bin_hz))
    noise = _noise_density(x) * FS_D * SPS                    # ce que le bruit seul donne dans une corrélation d'un symbole
    for turn in range(passes):
        y = np.concatenate([np.zeros(pad, dtype=np.complex64), x, np.zeros((last + 2) * hop, dtype=np.complex64)])
        frames = np.lib.stride_tricks.sliding_window_view(y, SPS)[::hop]
        spec = np.abs(np.fft.fft(frames, nfft, axis=1)[:, np.r_[-half:half + 1]])
        amp = np.sqrt(spec / np.sqrt(noise))                  # racine : un éclat bref ne doit pas dominer
        # force des sons impairs moins force des sons pairs, pour une balise centrée sur chaque raie
        t0, t1, t2, t3 = (amp[:, 3 + s:amp.shape[1] - 3 + s] for s in (-3, -1, 1, 3))
        diff, total = t1 + t3 - t0 - t2, t0 + t1 + t2 + t3
        starts = np.arange(first, last + 1) + pad // hop
        best = np.zeros(diff.shape[1]); where = np.zeros((diff.shape[1], 2), dtype=int)
        for drift in range(-5, 6):                            # en raies, du début à la fin (± 3,7 Hz)
            shift = np.round(drift * (_K / (SYMBOLS - 1.0) - 0.5)).astype(int)
            num = np.zeros((len(starts), diff.shape[1]), dtype=np.float32); den = np.zeros_like(num)
            width = diff.shape[1]
            for s in np.unique(shift):
                ks = _K[shift == s]
                rows = starts[:, None] + (SPS // hop) * ks[None, :]
                rows = np.minimum(rows, len(diff) - 1)
                lo, hi = max(0, -s), min(width, width - s)
                num[:, lo:hi] += np.tensordot(_SIGN[ks], diff[rows][:, :, lo + s:hi + s], axes=(0, 1))
                den[:, lo:hi] += total[rows][:, :, lo + s:hi + s].sum(axis=1)
            score = num / (den + 1e-9)
            k = np.argmax(score, axis=0); v = score[k, np.arange(width)]
            better = v > best * 1.02 + 1e-6                   # à score égal, la dérive la plus faible déjà vue
            best[better] = v[better]; where[better, 0] = k[better]; where[better, 1] = drift
        peaks = [i for i in range(1, len(best) - 1) if best[i] >= MIN_SYNC * 0.7 and best[i] >= best[i - 1] and best[i] > best[i + 1]]
        peaks.sort(key=lambda i: -best[i])
        found = 0
        for i in peaks[:CANDIDATES]:
            if stop is not None and stop():
                return out
            time.sleep(0.001)                                 # laisse la main au son et à l'affichage
            f0 = (i + 3 - half) * bin_hz
            begin = (int(starts[where[i, 0]]) - pad // hop) * hop
            got = _follow(x, begin, f0, where[i, 1] * bin_hz)
            if got is None:
                continue
            start, f0, drift, c, bits, match = got
            message = unpack(bits)
            if message is None or (match < RARE_MATCH and ("/" in message[0] or "<" in message[0])):
                continue
            sym = symbols(bits)
            power = np.abs(c) ** 2
            share = float(np.sum(power[_K, sym]) / (np.sum(power) + 1e-30))
            if share < MIN_SYMBOLS:
                continue
            message = unpack(bits, hashes)                    # gardé : son indicatif servira à traduire les messages de type 3
            _subtract(x, start, f0, drift, sym)
            found += 1
            if message in known:
                continue
            known.add(message)
            level = max(float(np.mean(power[_K, sym])) - noise, 1e-3 * noise) / noise
            snr = 10 * np.log10(level / (SYMBOL_S * 2500.0))
            out.append({"call": message[0], "loc": message[1], "dbm": message[2], "snr": snr, "dt": start / FS_D - 1.0,
                        "freq": F_CENTER + f0, "drift": drift})
        if not found:
            break
    out.sort(key=lambda m: m["freq"])
    return out


def _steady(c, group=3):
    """Force du signal quand on regroupe les symboles par trois, pour les bits qui vont le mieux.  Plus exigeant que la
    synchronisation seule : sert à caler finement l'instant et surtout la fréquence."""
    pair = np.stack([c[_K, SYNC], c[_K, SYNC + 2]]).reshape(2, SYMBOLS // group, group)
    total = np.abs(sum(pair[_TRIPLES[group][:, j], :, j] for j in range(group)))
    return float(np.sum(total.max(axis=0)))


_ROUGH = [(s, f, 0.0) for s in (0, 32, -32) for f in (0.0, 0.37, -0.37) if s or f]
_FINE = [(s, f, d) for s in (0, 16, -16) for f in (0.0, 0.18, -0.18) for d in (0.0, 0.7, -0.7) if s or f or d]
_LAST = ([(s, f, 0.0) for s in (0, 12, -12) for f in (0.0, 0.1, -0.1) if s or f] + [(0, f, d) for f in (0.0, 0.05, -0.05) for d in (0.35, -0.35)],
         [(s, f, 0.0) for s in (0, 6, -6) for f in (0.0, 0.04, -0.04) if s or f] + [(0, 0.0, d) for d in (0.2, -0.2)])


def _climb(x, place, steps, measure):
    """Essaie les voisins de `place` et garde le meilleur."""
    best, here = measure(_correlate(x, *place)), place
    for ds, df, dd in steps:
        near = (place[0] + ds, place[1] + df, place[2] + dd)
        value = measure(_correlate(x, *near))
        if value > best:
            best, here = value, near
    return best, here


def _follow(x, start, f0, drift):
    """Affine une piste, puis tente de la lire.  Rend (début, fréquence, dérive, corrélations, bits, ressemblance) ou None."""
    _, place = _climb(x, (start, f0, drift), _ROUGH, _sync)
    value, place = _climb(x, place, _FINE, _sync)
    if value < MIN_SYNC:
        return None
    for steps in _LAST:
        _, place = _climb(x, place, steps, _steady)
    c = _correlate(x, *place)
    for group in (1, 2, 3):
        bits, match = search(_soft(c, group)[INTERLEAVE], 4096)
        if bits is not None and match >= MIN_MATCH:
            return place + (c, bits, match)
    return None


def format_wspr(hhmm, m):
    return "%s  %+3.0f dB  %.1f Hz  %-6s %s %d dBm" % (hhmm, m["snr"], m["freq"], m["call"], m["loc"] or "    ", m["dbm"])


# ------------------------------------------------------------------ réception en continu
class WSPRDecoder:
    """Lit les balises période par période.

    `callback` reçoit chaque ligne ; `clock()` donne l'heure en secondes (les périodes commencent aux minutes paires :
    l'horloge de l'ordinateur doit être juste à deux ou trois secondes près).  `process` rend les nouvelles lignes.  Le calcul,
    une à quelques secondes toutes les deux minutes, se fait dans un fil à part (`threaded`)."""

    def __init__(self, fs, callback=None, clock=None):
        self.fs = float(fs)
        self.callback = callback
        self.clock = clock or time.time
        self.threaded = True
        self.fs_d = FS_D
        self._div = max(int(self.fs // 1500.0), 1)            # premier étage : réduction entière, puis passage exact à 375 Hz
        n = 16 * self._div + 1
        t = np.arange(n) - (n - 1) / 2
        taps = np.sinc(t * 2 * 400.0 / self.fs) * np.hamming(n)
        self._taps = (taps / taps.sum()).astype(np.float32)
        self._tail = np.zeros(n - 1, dtype=np.complex64)
        self._phase = 0.0
        self._skip = 0
        self._fs1 = self.fs / self._div
        self._slot = None
        self._parts, self._have = [], 0
        self._begin = 0                                       # rang, dans la période, du premier échantillon reçu
        self._thread = None
        self._lines = collections.deque()
        self._hashes = {}                                     # code de 15 bits -> indicatif entendu en clair
        self.last_s = 0.0                                     # durée du dernier calcul
        self.busy = False
        self.decodes = 0
        self.messages = []
        self.history = collections.deque(maxlen=1500)
        self.thr_db = None

    def process(self, audio):
        if audio is not None and len(audio):
            x = np.asarray(audio, dtype=np.float32).ravel()
            self.history.extend((20 * np.log10(np.abs(x[::8]) + 1e-12)).tolist())
            now = float(self.clock())
            z = x * np.exp(-2j * np.pi * (self._phase + np.arange(len(x)) * F_CENTER / self.fs)).astype(np.complex64)
            self._phase = (self._phase + len(x) * F_CENTER / self.fs) % 1.0
            z = np.concatenate([self._tail, z])
            self._tail = z[len(z) - len(self._taps) + 1:]
            count = len(z) - len(self._taps) + 1              # sorties possibles du filtre ; on n'en garde qu'une sur _div
            picks = np.arange(self._skip, count, self._div)
            self._skip = (self._skip - count) % self._div
            if len(picks):
                y = np.lib.stride_tricks.sliding_window_view(z, len(self._taps))[picks] @ self._taps
                self._store(y.astype(np.complex64), now)
        out = []
        while self._lines:
            out.append(self._lines.popleft())
        return out

    def _store(self, y, now):
        """Range les échantillons dans leur période, d'après l'heure du dernier."""
        first = now - len(y) / self._fs1
        if self._slot is None:
            self._slot = int(first // SLOT_S)
            self._begin = int(round((first - self._slot * SLOT_S) * self._fs1))
        size = int(round(SLOT_S * self._fs1))
        room = size - self._begin - self._have
        late = int(now // SLOT_S) > self._slot and abs(now - (self._slot + 1) * SLOT_S) > 1.0       # le son a pris du retard
        if len(y) < room and not late:
            self._parts.append(y); self._have += len(y)
            return
        take = max(min(room, len(y)), 0)
        self._parts.append(y[:take])
        self._finish_slot(size)
        rest = y[take:]
        self._slot = max(int((now - len(rest) / self._fs1 + 0.5) // SLOT_S), self._slot + 1)
        self._begin = max(int(round((now - len(rest) / self._fs1 - self._slot * SLOT_S) * self._fs1)), 0)
        self._parts, self._have = [rest], len(rest)

    def _finish_slot(self, size):
        slot, data = self._slot, np.concatenate(self._parts) if self._parts else np.zeros(0, dtype=np.complex64)
        if len(data) < 0.6 * SYMBOLS * SYMBOL_S * self._fs1:   # trop peu de signal pour lire quoi que ce soit
            return
        full = np.zeros(size, dtype=np.complex64)
        full[self._begin:self._begin + len(data)] = data[:max(size - self._begin, 0)]
        if not self.threaded:
            self._decode(slot, full)
        elif self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._decode, args=(slot, full), name="wspr", daemon=True)
            self._thread.start()

    def _decode(self, slot, full):
        self.busy = True
        begin = time.perf_counter()
        try:
            spec = np.fft.fft(full)                           # passage exact à 375 Hz : on ne garde que le milieu du spectre
            keep = np.zeros(N_SLOT, dtype=np.complex128)
            half = N_SLOT // 2
            keep[:half] = spec[:half]; keep[-half:] = spec[-half:]
            x = np.fft.ifft(keep) * (N_SLOT / len(full))
            hhmm = time.strftime("%H:%M", time.gmtime(slot * SLOT_S))
            for m in decode_slot(x, self._hashes):
                line = format_wspr(hhmm, m)
                self.decodes += 1
                self.messages.append(line)
                del self.messages[:-500]
                self._lines.append(line)
                if self.callback:
                    self.callback(line + "\n")
        finally:
            self.last_s = time.perf_counter() - begin
            self.busy = False

    def wait(self, timeout=60.0):
        """Attend la fin du calcul en cours."""
        if self._thread is not None:
            self._thread.join(timeout)

    def status(self):
        text = "WSPR : %d balise%s décodée%s" % (self.decodes, "s" if self.decodes > 1 else "", "s" if self.decodes > 1 else "")
        return text + (" ; calcul en cours" if self.busy else "")
