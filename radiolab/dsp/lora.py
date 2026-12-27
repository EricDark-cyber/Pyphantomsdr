"""Décodeur LoRa (couche physique) sur le signal I/Q.

En-tête explicite, SF7 à SF12, toutes les largeurs de bande, codages 4/5 à 4/8.  LoRaWAN, SF5/SF6 et
l'en-tête implicite ne sont pas traités.  MeshCore : voir meshcore.py et meshcore_channels.py.

Forme d'une trame :

    préambule : 8 à 32 rampes montantes identiques
    mot de synchronisation : 2 rampes montantes décalées (0x12 pour MeshCore : 8 puis 16)
    délimiteur : 2 rampes DESCENDANTES et un quart
    en-tête : 8 symboles très protégés (longueur, codage, présence du CRC, somme de contrôle)
    message : blocs de (4 + codage) symboles

Un symbole est une rampe de fréquence qui balaie toute la bande ; sa valeur est l'endroit où elle
commence.  Multipliée par la rampe inverse, elle devient un son pur, dont une FFT donne la valeur :
toute la puissance du symbole se retrouve dans UN point.  C'est ce qui permet de lire LoRa sous le bruit.

Charge de calcul.  L'écoute permanente coûte deux petites FFT par symbole (4 ms en SF8 / 62,5 kHz),
chaque échantillon n'est regardé qu'UNE fois.  Le reste (alignement, lecture) n'est fait que lorsqu'un
préambule suivi d'un délimiteur a été trouvé.  (L'ancienne version recalculait à chaque symbole une
corrélation sur les 4 dernières secondes ; et elle attendait une trame sans mot de synchronisation ni
quart de rampe, qui n'existe pas : elle ne lisait aucune trame réelle.)

Étapes :
  1. ChannelResampler : filtre du canal et passage à 2 échantillons par « chip » (2 x la bande), par FFT.
  2. Recherche : même point de FFT dans 6 fenêtres de suite = préambule ; puis attente du délimiteur.
  3. Alignement : une rampe montante se décale de (temps + fréquence), une descendante de
     (fréquence - temps) ; les deux ensemble donnent l'instant exact et l'écart de fréquence.
  4. Lecture : le paquet est recalé (temps et fréquence, fractions comprises), puis lu par groupes de
     16 symboles en suivant la dérive de l'horloge de l'émetteur.
  5. Décodage « souple » : chaque bit garde sa vraisemblance jusqu'au code de Hamming.

Faits tirés de la littérature : Tapparel et al., « An Open-Source LoRa Physical Layer Prototype on GNU
Radio » (arXiv 2002.08208) ; code écrit pour ce projet et vérifié sur de vraies captures.
"""
from __future__ import annotations

import collections
import math
import time
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .meshcore import NodeBook, format_packet, packet_key, parse_packet, path_hops
from .meshcore_channels import REGIONS, format_group_text, open_group_text, packet_region

OS = 2                                  # échantillons par chip après le rééchantillonnage


def _coding_rate_index(cr):
    if cr in (5, 6, 7, 8):
        return cr - 4
    if cr in (1, 2, 3, 4):
        return cr
    raise ValueError("LoRa coding rate must be 4/5 to 4/8")


# --------------------------------------------------------------------------------------------- codes
def crc16_lora(data):
    """CRC-16 (polynôme 0x1021, départ 0)."""
    crc = 0
    for value in bytes(data):
        crc ^= value << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def payload_crc(payload):
    """CRC d'une trame LoRa : CRC-16 de tout sauf les deux derniers octets, combiné avec ces deux octets.
    Il est émis octet de poids faible en premier."""
    payload = bytes(payload)
    crc = crc16_lora(payload[:-2])
    if payload:
        crc ^= payload[-1]
    if len(payload) > 1:
        crc ^= payload[-2] << 8
    return crc


@lru_cache(maxsize=1)
def _whitening():
    """Suite de « blanchiment » : registre de 8 bits, x^8 + x^6 + x^5 + x^4 + 1, départ 0xFF."""
    out, state = [], 0xFF
    for _ in range(255):
        out.append(state)
        bit = ((state >> 7) ^ (state >> 5) ^ (state >> 4) ^ (state >> 3)) & 1
        state = ((state << 1) | bit) & 0xFF
    return tuple(out)


def _codeword(nibble, cr):
    """Mot de code (4 + cr bits, poids fort en premier) : le quartet émis bit faible d'abord, puis la parité."""
    d0, d1, d2, d3 = ((nibble >> i) & 1 for i in range(4))
    if cr == 1:
        parity = [d0 ^ d1 ^ d2 ^ d3]
    else:
        parity = [d0 ^ d1 ^ d2, d1 ^ d2 ^ d3, d0 ^ d1 ^ d3, d0 ^ d2 ^ d3][:cr]
    return [d0, d1, d2, d3] + parity


@lru_cache(maxsize=4)
def _codebook(cr):
    return np.array([_codeword(v, cr) for v in range(16)], dtype=np.float64) * 2.0 - 1.0


def _header_checksum(n0, n1, n2):
    """Somme de contrôle de l'en-tête (5 bits) sur ses trois premiers quartets."""
    b = [(n >> i) & 1 for n in (n0, n1, n2) for i in (3, 2, 1, 0)]      # b[0..3] = n0, b[4..7] = n1, b[8..11] = n2
    return ((b[0] ^ b[1] ^ b[2] ^ b[3]) << 4 | (b[0] ^ b[4] ^ b[5] ^ b[6] ^ b[11]) << 3
            | (b[1] ^ b[4] ^ b[7] ^ b[8] ^ b[10]) << 2 | (b[2] ^ b[5] ^ b[7] ^ b[9] ^ b[10] ^ b[11]) << 1
            | (b[3] ^ b[6] ^ b[8] ^ b[9] ^ b[10] ^ b[11]))


def _low_rate(sf, bandwidth):
    """« Low data rate optimisation » : obligatoire quand un symbole dure plus de 16 ms."""
    return (1 << sf) / float(bandwidth) > 0.016


def _payload_symbols(length, cr, has_crc, sf, low_rate):
    """Nombre de symboles après l'en-tête (qui porte déjà sf - 7 quartets du message)."""
    nibbles = 2 * length + (4 if has_crc else 0) - (sf - 7)
    return max(math.ceil(nibbles / (sf - 2 if low_rate else sf)), 0) * (4 + cr)


# --------------------------------------------------------------------------------------------- émission (essais)
@lru_cache(maxsize=32)
def _upchirp(size):
    n = np.arange(size, dtype=np.float64)
    return np.exp(1j * np.pi * (n * n / size - n))


def lora_symbols(payload, sf, cr, has_crc=True, low_rate=False):
    """Valeurs des symboles (en-tête puis message) d'une trame à en-tête explicite."""
    payload = bytes(payload)
    white = _whitening()
    nibbles = []
    for i, value in enumerate(payload):
        value ^= white[i]
        nibbles += [value & 15, value >> 4]
    if has_crc:
        crc = payload_crc(payload)
        nibbles += [crc & 15, (crc >> 4) & 15, (crc >> 8) & 15, crc >> 12]
    n0, n1, n2 = len(payload) >> 4, len(payload) & 15, (cr << 1) | int(has_crc)
    check = _header_checksum(n0, n1, n2)
    nibbles = [n0, n1, n2, check >> 4, check & 15] + nibbles
    symbols, position, first = [], 0, True
    while position < len(nibbles) or first:
        ppm = sf - 2 if first or low_rate else sf
        rate = 4 if first else cr
        block = nibbles[position:position + ppm]
        block += [0] * (ppm - len(block))
        words = [_codeword(v, rate) for v in block]
        for i in range(4 + rate):
            gray = 0
            for j in range(ppm):                             # entrelacement diagonal
                gray = (gray << 1) | words[(i - j - 1) % ppm][i]
            value = gray
            shift = gray >> 1
            while shift:                                     # code de Gray inverse
                value ^= shift
                shift >>= 1
            symbols.append(((value << (sf - ppm)) + 1) % (1 << sf))
        position += ppm
        first = False
    return symbols


def encode_lora_packet(payload, fs=125000, bandwidth=125000, spreading_factor=7, cr=4,
                       has_crc=False, preamble=8, sync_word=0x12):
    """Signal d'une trame (pour les essais), au débit `fs`."""
    payload = bytes(payload)
    cr = _coding_rate_index(cr)
    sf = int(spreading_factor)
    if not 7 <= sf <= 12:
        raise ValueError("invalid LoRa configuration")
    if not 1 <= len(payload) <= 255:
        raise ValueError("LoRa payload length must be between 1 and 255 bytes")
    body = lora_symbols(payload, sf, cr, has_crc, _low_rate(sf, bandwidth))
    return modulate_symbols(body, fs, bandwidth, sf, preamble, sync_word)


def modulate_symbols(body, fs, bandwidth, sf, preamble=8, sync_word=0x12):
    """Préambule, mot de synchronisation, délimiteur, puis les symboles donnés : le signal au débit `fs`."""
    size = 1 << sf
    values = [0] * preamble + [(sync_word >> 4) * 8, (sync_word & 15) * 8]
    # chaque morceau : (instant de début en chips, décalage de la rampe, sens, durée en chips)
    parts = [(value, 1, size) for value in values] + [(0, -1, size), (0, -1, size), (0, -1, size // 4)] + [(v, 1, size) for v in body]
    total = sum(p[2] for p in parts)
    t = np.arange(int(total * fs / bandwidth)) * bandwidth / fs          # temps en chips
    out = np.empty(len(t), dtype=np.complex64)
    start = 0
    phase0 = 0.0
    for value, sense, length in parts:
        a, b = np.searchsorted(t, [start - 1e-9, start + length - 1e-9])
        def phase(n):                                                    # intégrale de la fréquence, repliée une fois
            f0 = value / size - 0.5
            wrap = size - value
            return 2 * np.pi * (f0 * n + n * n / (2.0 * size) - np.where(n > wrap, n - wrap, 0.0))
        out[a:b] = np.exp(1j * (phase0 + sense * phase(t[a:b] - start)))
        phase0 = (phase0 + sense * float(phase(np.float64(length)))) % (2 * np.pi)
        start += length
    return out


# --------------------------------------------------------------------------------------------- réception
class ChannelResampler:
    """Filtre le canal et change le débit en une seule opération, par FFT à recouvrement.

    On prend la FFT d'un bloc, on n'en garde que la bande utile (fronts adoucis), et on revient en temps
    avec moins de points : le rapport des tailles est le rapport des débits.  Coût : deux FFT par bloc."""

    def __init__(self, fs, rate, half_hz, edge_hz):
        ratio = Fraction(float(rate) / float(fs)).limit_denominator(4000)
        self.fs = float(fs)
        self.rate = float(fs) * ratio.numerator / ratio.denominator
        up, down = ratio.numerator, ratio.denominator
        need = 12.0 * fs / edge_hz                                       # recouvrement : durée de la réponse du filtre
        self.trim = max(int(math.ceil(need / down)), 1)                  # en multiples de `down` échantillons
        blocks = max(int(math.ceil(4096.0 / down)), 6 * self.trim)
        blocks += blocks % 2
        self.n_in, self.n_out = blocks * down, blocks * up
        self.hop = (blocks - 2 * self.trim) * down
        self.skip, self.keep = self.trim * up, (blocks - 2 * self.trim) * up
        k = np.fft.fftfreq(self.n_in, 1.0 / fs)
        self.half = min(self.n_in, self.n_out) // 2
        gain = np.clip((half_hz + edge_hz - np.abs(k)) / edge_hz, 0.0, 1.0)
        gain = (0.5 - 0.5 * np.cos(np.pi * gain)) * (self.n_out / self.n_in)
        self.noise_hz = float((gain ** 2).sum() / (self.n_out / self.n_in) ** 2 * fs / self.n_in)      # largeur de bruit du filtre
        self.g_pos, self.g_neg = gain[:self.half].astype(np.float32), gain[-self.half:].astype(np.float32)
        self.buf = np.zeros(self.trim * down, dtype=np.complex64)

    def process(self, x):
        self.buf = np.concatenate([self.buf, x])
        count = (len(self.buf) - self.n_in) // self.hop + 1
        if count <= 0:
            return np.zeros(0, dtype=np.complex64)
        out = np.empty(count * self.keep, dtype=np.complex64)
        for i in range(count):
            spec = np.fft.fft(self.buf[i * self.hop:i * self.hop + self.n_in])
            y = np.zeros(self.n_out, dtype=spec.dtype)
            y[:self.half] = spec[:self.half] * self.g_pos
            y[-self.half:] = spec[-self.half:] * self.g_neg
            out[i * self.keep:(i + 1) * self.keep] = np.fft.ifft(y)[self.skip:self.skip + self.keep]
        self.buf = self.buf[count * self.hop:].copy()
        return out


def _peak(power):
    """Position (avec fraction) du maximum d'un spectre de puissance circulaire."""
    k = int(np.argmax(power))
    n = len(power)
    a, b, c = (math.sqrt(max(float(power[(k + i) % n]), 0.0)) for i in (-1, 0, 1))
    d = a - 2 * b + c
    return k + (0.5 * (a - c) / d if d < 0 else 0.0)


def _signed(x, period):
    """x ramené entre -period/2 et +period/2."""
    return (x + period / 2.0) % period - period / 2.0


class LoRaDecoder:
    WINDOWS = 6                    # fenêtres cumulées pour reconnaître un préambule
    DETECT = 30.0                  # somme des 6 maxima, bruit = 6 en moyenne (fausse alerte : une toutes les 10 min environ)
    DELIMITER = 18.0               # deux fenêtres de rampe descendante, bruit = 2 en moyenne
    MAX_PREAMBLE = 80              # au-delà, ce n'est pas une trame

    def __init__(self, fs, bandwidth=125000, spreading_factor=7, cr=4, emit=None,
                 sf=None, bw=None, preamble=8, buffer_seconds=4.0, implicit=False, meshcore=False, also=(), owner=None):
        if sf is not None:
            spreading_factor = sf
        if bw is not None:
            bandwidth = bw
        if not 7 <= spreading_factor <= 12:
            raise ValueError("LoRa explicit headers require SF7 to SF12")
        if implicit:
            raise ValueError("LoRa implicit headers are not supported")
        if fs < bandwidth:
            raise ValueError("LoRa input rate must be at least the channel bandwidth")
        if isinstance(preamble, str):
            if preamble != "auto":
                raise ValueError("invalid LoRa preamble")
        elif isinstance(preamble, (tuple, list)):
            if not preamble or any(int(v) < 0 for v in preamble):
                raise ValueError("invalid LoRa preamble")
        elif int(preamble) < 0:
            raise ValueError("invalid LoRa preamble")
        self.fs, self.bw, self.sf = float(fs), int(bandwidth), int(spreading_factor)
        self.cr = _coding_rate_index(cr)                       # indicatif : le vrai codage est lu dans l'en-tête
        self.preamble = preamble                               # indicatif : la longueur est reconnue toute seule
        self.emit, self.meshcore = emit, bool(meshcore)
        self.n = 1 << self.sf
        self.low_rate = _low_rate(self.sf, self.bw)
        half = min(0.60 * self.bw, 0.5 * self.fs)              # la bande, plus la marge pour un émetteur décalé
        self.front = owner.front if owner is not None else ChannelResampler(self.fs, OS * self.bw, half, 0.12 * self.bw)
        # `also` : autres SF écoutés en même temps sur le même canal.  Ils partagent le filtre (donc le plus gros du
        # calcul) et versent leurs résultats dans le décodeur principal (`owner`), le seul que l'interface connaisse.
        self.owner = self if owner is None else owner
        self.others = [LoRaDecoder(fs, self.bw, s, cr, meshcore=meshcore, owner=self) for s in dict.fromkeys(int(v) for v in also) if s != self.sf]
        self.idle = collections.deque(maxlen=64)               # puissance du canal dans les fenêtres sans signal
        self.step = self.n * OS                                # échantillons par symbole
        more = 1.2 * math.log(self.n / 256.0)                  # plus de points de FFT : plus de chances d'une pointe de bruit
        self.detect, self.delimiter = self.DETECT + more, self.DELIMITER + more
        up = _upchirp(self.n)
        self._down, self._up = np.conj(up).astype(np.complex64), up.astype(np.complex64)
        self.messages, self.events = [], []
        self.buf = np.zeros(0, dtype=np.complex64)             # signal à OS x bande
        self.start = 0                                         # numéro du premier échantillon de `buf`
        self.pos = 0                                           # prochaine fenêtre à examiner
        self.recent = np.zeros((0, 2 * self.n), dtype=np.float32)    # spectres des dernières fenêtres
        self.track = None                                      # préambule en cours : dictionnaire
        self.packet = None                                     # trame alignée en cours de réception
        self.channels = []                                     # MeshCore : canaux de groupe dont on possède la clé
        self.heard = {}                                        # MeshCore : paquets déjà vus -> nombre de réceptions
        self.regions = REGIONS                                 # MeshCore : noms de régions à reconnaître
        self.book = NodeBook()                                 # MeshCore : nœuds et relais entendus
        self.detected = self.damaged = 0                       # préambules reconnus ; trames au CRC faux
        self.last_snr = None
        self.history = collections.deque(maxlen=1500)
        self.thr_db, self.q, self.draft = None, 0.0, False

    @property
    def nodes(self):
        return self.book.entries

    def status(self):
        text = "LoRa : SF%s, %g kHz%s ; %d trame%s lue%s" % (
            " et SF".join(str(s) for s in sorted([self.sf] + [d.sf for d in self.others])), self.bw / 1000.0, ", MeshCore" if self.meshcore else "", len(self.events),
            "s" if len(self.events) > 1 else "", "s" if len(self.events) > 1 else "")
        if self.damaged:
            text += ", %d abîmée%s" % (self.damaged, "s" if self.damaged > 1 else "")
        if self.last_snr is not None:
            text += ", dernière à %+.0f dB" % self.last_snr
        return text

    # ---------------------------------------------------------------- flux
    def process(self, samples):
        if samples is None:
            return []
        values = np.asarray(samples).astype(np.complex64).ravel()
        if len(values) == 0:
            return []
        self.history.extend((10 * np.log10(np.abs(values[::256]) ** 2 + 1e-24)).tolist())
        y = self.front.process(values)
        out = []
        if len(y):
            for d in [self] + self.others:
                out += d._advance(y)
            if self.emit is not None:
                for message in out:
                    self.emit(message)
        return out

    def flush(self):
        """Termine l'analyse de ce qui est déjà reçu (rejeu d'un fichier : dernière trame)."""
        step = max(d.step for d in [self] + self.others)
        return self.process(np.zeros(self.front.n_in + int(4 * step * self.fs / self.front.rate), dtype=np.complex64))

    def _advance(self, y):
        self.buf = np.concatenate([self.buf, y])
        end = self.start + len(self.buf)
        out = []
        while True:
            if self.packet is not None:
                if end < self.packet["need"]:
                    break
                message = self._read_packet()
                if message is not None:
                    out.append(message)
                continue
            if end - self.pos < self.step:
                break
            self._search(end)
        keep = self.pos - 14 * self.step                       # de quoi revenir sur la fin du préambule
        if self.packet is not None:
            keep = min(keep, self.packet["keep"])
        if keep - self.start > 32 * self.step:
            self.buf = self.buf[keep - self.start:].copy()
            self.start = keep
        return out

    def _spectra(self, first, count, chirp):
        """|FFT|² (2 points par valeur) de `count` fenêtres à partir de `first`, ramenées à un bruit moyen de 1."""
        i = first - self.start
        x = self.buf[i:i + count * self.step:OS].reshape(count, self.n)
        f = np.fft.fft(x * chirp, 2 * self.n, axis=1)
        p = f.real ** 2 + f.imag ** 2
        mean = p.mean(axis=1, keepdims=True)
        self._level = mean[:, 0] / self.n                      # puissance de chaque fenêtre (échantillons au carré, en moyenne)
        return (p / (mean + 1e-30)).astype(np.float32)

    # ---------------------------------------------------------------- recherche
    def _search(self, end):
        count = min((end - self.pos) // self.step, 64)
        first = self.pos
        up = self._spectra(first, count, self._down)
        level = self._level
        w = self.WINDOWS
        if self.track is None:
            joined = np.concatenate([self.recent, up])
            if len(joined) >= w:
                sums = np.lib.stride_tricks.sliding_window_view(joined, w, axis=0).sum(axis=-1)
                hits = np.flatnonzero(sums.max(axis=1) > self.detect)
                if len(hits):
                    h = int(hits[0])                           # fenêtre h + w - 1 de `joined`
                    last = h + w - 1 - len(self.recent)        # ... soit celle-ci dans le bloc
                    quiet = list(self.idle) + level[:last + 1].tolist()
                    quiet = quiet[:-(w + 2)]                   # le préambule a commencé il y a 6 à 8 fenêtres
                    self.idle.clear()
                    self.idle.extend(quiet)
                    self.owner.detected += 1
                    self.track = {"bin": _peak(sums[h]), "sum": sums[h], "begin": first + (last + 1) * self.step, "down": []}
                    self.pos = self.track["begin"]
                    self.recent = self.recent[:0]
                    return
            self.recent = joined[-(w - 1):]
            self.idle.extend(level.tolist())
            self.pos += count * self.step
            return
        # préambule en cours : on attend deux rampes descendantes
        t = self.track
        down = self._spectra(first, count, self._up)
        for i in range(count):
            t["down"].append((first + i * self.step, down[i], up[i]))
            self.pos += self.step
            d = t["down"]
            if len(d) >= 5:                                    # deux fenêtres (a, b) ; (b, c) peut être mieux placée
                ab, bc = d[-5][1] + d[-4][1], d[-4][1] + d[-3][1]        # (les deux suivantes : de quoi aligner)
                if ab.max() > self.delimiter:
                    pair = (ab, d[-5][0]) if ab.max() >= bc.max() else (bc, d[-4][0])
                    if self._align(t, pair[0], pair[1]):
                        self.track = None
                        return                                 # sinon : pointe de bruit, le préambule continue
            near = [int(round(t["bin"])) + k for k in (-1, 0, 1)]
            level = up[i][np.array(near) % (2 * self.n)].max()
            if level > 8.0:                                    # le préambule continue : sa mesure s'affine
                t["sum"] = t["sum"] + up[i]
                t["bin"] = _peak(t["sum"])
            if len(d) > self.MAX_PREAMBLE:
                self.track = None
                return
            if len(d) >= 12 and max(x[2][np.array(near) % (2 * self.n)].max() for x in d[-12:]) < 8.0:
                self.track = None                              # préambule perdu, pas de délimiteur
                return

    # ---------------------------------------------------------------- alignement
    def _align(self, track, down, where):
        """Instant et fréquence exacts, d'après une rampe montante (b = temps + fréquence) et une descendante
        (d = fréquence - temps), toutes deux vues dans la même grille de fenêtres."""
        n = self.n
        b, d = track["bin"] / 2.0, _peak(down) / 2.0           # 2 points de FFT par valeur
        freq = _signed(b + d, n) / 2.0                         # écart de fréquence, en valeurs (bande / n)
        late = (b - freq) % n                                  # chips écoulés depuis le début du symbole au début d'une fenêtre
        base = where - late * OS                               # début d'un symbole (position fractionnaire)
        # quel symbole est la première rampe descendante ?  Celle qui en a une autre juste après, et pas avant.
        best = None
        for k in (-1, 0, 1, 2):
            s = base + k * self.step
            i = int(round(s)) - self.start
            if i - 2 * self.step < 0 or i + 2 * self.step > len(self.buf):
                continue
            rot = np.exp(-2j * np.pi * freq / n * np.arange(n))
            x = self.buf[i:i + 2 * self.step:OS].reshape(2, n) * rot * self._up
            p = np.abs(np.fft.fft(x, axis=1)) ** 2
            p /= p.mean(axis=1, keepdims=True) + 1e-30
            score = float(min(p[0][[0, 1, -1]].max(), p[1][[0, 1, -1]].max()))
            if best is None or score > best[0]:
                best = (score, s)
        if best is None or best[0] < 4.0:
            return False                                       # pas de délimiteur net : fausse alerte
        sfd = best[1]
        data = sfd + 2.25 * self.step                          # premier symbole de l'en-tête
        self.packet = {"sfd": sfd, "data": data, "freq": freq, "header": None, "keep": int(sfd - 8 * self.step),
                       "need": int(math.ceil(data + 9 * self.step))}
        return True

    def _extract(self, start, count, freq):
        """`count` symboles à partir de `start` (fractionnaire), fréquence corrigée, bande coupée au plus juste,
        1 échantillon par chip.  Tout se fait dans une seule FFT, retard fractionnaire compris."""
        guard = 32 * OS
        i0 = int(math.floor(start)) - guard
        frac = start - guard - i0
        length = count * self.step + 2 * guard
        length = int(2 ** math.ceil(math.log2(length))) if length < 4096 else (length + 1023) // 1024 * 1024
        a = i0 - self.start
        x = np.zeros(length, dtype=np.complex64)
        lo, hi = max(a, 0), min(a + length, len(self.buf))
        if hi > lo:
            x[lo - a:hi - a] = self.buf[lo:hi]
        x = x * np.exp(-2j * np.pi * freq / (self.n * OS) * np.arange(length))
        spec = np.fft.fft(x)
        f = np.fft.fftfreq(length)                             # en cycles par échantillon ; la bande va jusqu'à 0,5 / OS
        edge = np.clip((0.56 - np.abs(f) * OS) / 0.06, 0.0, 1.0)
        spec *= edge * np.exp(2j * np.pi * f * frac)
        y = np.fft.ifft(spec)
        return y[guard:guard + count * self.step:OS].reshape(count, self.n)

    # ---------------------------------------------------------------- lecture
    def _read_packet(self):
        p = self.packet
        if p["header"] is None:
            # réglage fin sur les rampes déjà reçues : les 3 dernières du préambule et les 2 descendantes
            for _ in range(2):
                ups = self._extract(p["sfd"] - 5 * self.step, 3, p["freq"]) * self._down
                downs = self._extract(p["sfd"], 2, p["freq"]) * self._up
                u = _signed(_peak((np.abs(np.fft.fft(ups, 4 * self.n, axis=1)) ** 2).sum(axis=0)) / 4.0, self.n)
                d = _signed(_peak((np.abs(np.fft.fft(downs, 4 * self.n, axis=1)) ** 2).sum(axis=0)) / 4.0, self.n)
                if max(abs(u), abs(d)) > 6.0:
                    break
                p["freq"] += (u + d) / 2.0
                shift = (u - d) / 2.0 * OS
                p["sfd"] -= shift
                p["data"] -= shift
            sync = np.abs(np.fft.fft(self._extract(p["sfd"] - 2 * self.step, 2, p["freq"]) * self._down, axis=1))
            s1, s2 = (int(round(int(np.argmax(v)) / 8.0)) & 15 for v in sync)
            p["sync"] = (s1 << 4) | s2
            p["slip"] = p["rate"] = 0.0                        # glissement de l'horloge, en chips, et sa vitesse par groupe
            p["mags"], p["done"] = [], 0
            header = self._read_header(p)
            if header is None:
                self.packet = None
                self.pos = max(self.pos, int(p["data"]))
                return None
            p["header"] = header
            p["symbols"] = 8 + _payload_symbols(header["length"], header["cr"], header["has_crc"], self.sf, self.low_rate)
            p["need"] = int(math.ceil(p["data"] + (p["symbols"] + 1) * self.step))
            return None
        self.packet = None
        self.pos = max(self.pos, int(p["data"] + p["symbols"] * self.step))
        self.recent = self.recent[:0]
        return self._read_payload(p)

    def _demodulate(self, p, count):
        """Amplitudes |FFT| des symboles jusqu'au numéro `count`, par groupes de 16 au plus.

        L'horloge de l'émetteur n'est pas exactement la nôtre : à 10 ppm, une trame longue se décale de plus
        d'un chip.  La position de la raie ne le montre pas (une rampe repliée a deux morceaux dont les
        glissements se compensent), mais sa HAUTEUR oui : on relit chaque groupe 0,4 chip plus tôt et 0,4 chip
        plus tard, et le sommet de la parabole donne le bon instant pour le groupe suivant."""
        n = self.n
        ramp = -2j * np.pi / n * np.arange(n)
        while p["done"] < count:
            first = p["done"]
            size = min(count - first, 16)
            where = p["data"] + first * self.step + p["slip"] * OS
            f = np.fft.fft(self._extract(where, size, p["freq"]) * self._down, axis=1)
            mags = np.abs(f)
            if size >= 6:
                top = np.argmax(mags, axis=1)
                tone = self._down * np.exp(ramp * top[:, None])
                now = float((mags.max(axis=1) ** 2).sum())
                early, late = (float((np.abs((self._extract(where + d * OS, size, p["freq"]) * tone).sum(axis=1)) ** 2).sum()) for d in (-0.4, 0.4))
                den = early - 2 * now + late
                if den < 0:
                    move = min(max(0.2 * (early - late) / den, -0.5), 0.5)
                    p["slip"] += 0.4 * move
                    p["rate"] += 0.08 * move * size / 16.0
            p["slip"] += p["rate"] * size / 16.0
            p["mags"].extend(mags)
            p["done"] += size

    def _soft_block(self, mags, ppm):
        """Vraisemblance de chaque bit d'un bloc de symboles, désentrelacée : tableau (ppm, symboles)."""
        width = self.n >> ppm                                  # 1, ou 4 quand le débit est réduit
        m = np.roll(np.asarray(mags), -1, axis=1)              # la valeur v est émise en v + 1
        if width > 1:
            m = np.maximum(np.maximum(m, np.roll(m, 1, axis=1)), np.roll(m, -1, axis=1))[:, ::width]
        values = np.arange(1 << ppm)
        gray = values ^ (values >> 1)
        out = np.empty((ppm, len(m)))
        for j in range(ppm):
            one = ((gray >> (ppm - 1 - j)) & 1).astype(bool)
            soft = m[:, one].max(axis=1) - m[:, ~one].max(axis=1)
            for i in range(len(m)):
                out[(i - j - 1) % ppm, i] = soft[i]
        return out

    @staticmethod
    def _nibbles(soft, cr):
        """Quartets les plus vraisemblables, et nombre de bits reçus qu'il a fallu corriger."""
        book = _codebook(cr)
        best = np.argmax(soft @ book.T, axis=1)
        wrong = int(((soft > 0) != (book[best] > 0)).sum())
        return [int(v) for v in best], wrong

    def _read_header(self, p):
        self._demodulate(p, 8)
        nibbles, wrong = self._nibbles(self._soft_block(p["mags"][:8], self.sf - 2), 4)
        n0, n1, n2, c1, c0 = nibbles[:5]
        length, cr, has_crc = (n0 << 4) | n1, n2 >> 1, bool(n2 & 1)
        if c1 > 1 or ((c1 << 4) | c0) != _header_checksum(n0, n1, n2) or length == 0 or not 1 <= cr <= 4:
            return None
        if wrong > (self.sf - 2) * 8 // 5:
            return None                                        # un en-tête dont un bit sur cinq est faux est un hasard
        return {"length": length, "cr": cr, "has_crc": has_crc, "extra": nibbles[5:], "wrong": wrong}

    def _read_payload(self, p):
        header = p["header"]
        length, cr = header["length"], header["cr"]
        self._demodulate(p, p["symbols"])
        nibbles, wrong = list(header["extra"]), 0
        ppm = self.sf - 2 if self.low_rate else self.sf
        for i in range(8, p["symbols"], 4 + cr):
            values, bad = self._nibbles(self._soft_block(p["mags"][i:i + 4 + cr], ppm), cr)
            nibbles += values
            wrong += bad
        total = length + (2 if header["has_crc"] else 0)
        if len(nibbles) < 2 * total:
            return None
        raw = bytes(nibbles[2 * i] | (nibbles[2 * i + 1] << 4) for i in range(total))
        payload = bytes(a ^ b for a, b in zip(raw[:length], _whitening()))
        coded = max((p["symbols"] - 8) * ppm, 1)
        if header["has_crc"]:
            if int.from_bytes(raw[length:], "little") != payload_crc(payload):
                self.owner.damaged += 1
                return None
        elif self.meshcore or wrong + header["wrong"] > 0.02 * coded:
            return None                                        # sans CRC, on n'affiche que ce qui est reçu presque sans faute
        mags = np.asarray(p["mags"])
        power = mags ** 2
        peak = power.max(axis=1).mean()
        noise = (power.sum(axis=1).mean() - peak) / (self.n - 1)
        snr = 10 * math.log10(max(peak - noise, 1e-30) / (noise * self.n + 1e-30))
        if snr > 3.0 and len(self.idle) >= 6:
            snr = max(snr, self._strong_snr(p))
        self.owner.last_snr = snr
        self.q = float(min(max((snr + 15.0) / 25.0, 0.0), 1.0))
        printable = all(32 <= v < 127 or v in (9, 10, 13) for v in payload)
        content = payload.decode("ascii") if printable else payload.hex(" ")
        freq_hz = p["freq"] * self.bw / self.n
        event = {"kind": "LORA", "sf": self.sf, "bw": self.bw, "cr": cr, "payload": payload, "raw": raw,
                 "crc_ok": True if header["has_crc"] else None, "header": {k: header[k] for k in ("length", "cr", "has_crc")},
                 "sync_word": p["sync"], "quality": self.q, "snr_db": snr, "offset_hz": freq_hz, "corrected": wrong + header["wrong"],
                 "time": p["data"] / self.front.rate, "meshcore": None}
        message = None
        if self.meshcore:
            message = self._meshcore_message(event, payload, snr)
        if message is None:
            message = "[LoRa] SF%d BW%d CR4/%d %+.0f dB%s : %s\n" % (
                self.sf, self.bw, 4 + cr, snr, "" if header["has_crc"] else " (sans CRC)", content)
        event["message"] = message
        events, messages = self.owner.events, self.owner.messages
        events.append(event)
        messages.append(message)
        del events[:-2000], messages[:-2000]
        return message

    def _strong_snr(self, p):
        """Rapport signal/bruit d'un signal fort.  Entre les raies d'une trame forte, ce n'est plus le bruit qu'on
        mesure mais les restes de la trame elle-même : le calcul plafonnait vers 20 dB.  On compare donc la
        puissance du canal pendant la trame à celle des instants calmes qui la précèdent."""
        a = max(int(p["data"]) - self.start, 0)
        x = self.buf[a:a + (p["symbols"]) * self.step]
        if len(x) < self.step:
            return -99.0
        during = float(np.mean(x.real ** 2 + x.imag ** 2))
        quiet = float(np.median(np.asarray(self.idle)))        # bruit dans la largeur du filtre, un peu plus large que la bande
        if quiet < 1e-7 * during:                              # silence numérique (début d'un fichier) : pas une mesure de bruit
            return -99.0
        return 10 * math.log10(max(during - quiet, 1e-30) / (quiet * self.bw / self.front.noise_hz))

    def _meshcore_message(self, event, payload, snr):
        o = self.owner
        packet = parse_packet(payload)
        event["meshcore"] = packet
        if packet is None:
            return None
        key = packet_key(packet)
        copies = o.heard.pop(key, 0) + 1                       # le même paquet revient à chaque relais qui le répète
        o.heard[key] = copies
        while len(o.heard) > 500:
            o.heard.pop(next(iter(o.heard)))
        o.book.hear(packet, snr, time.time())
        region = packet_region(packet, o.regions)
        event.update(copies=copies, region=region, hops=path_hops(packet))
        note = "" if self is o else "SF%d" % self.sf           # SF autre que le réglage principal : on le signale
        text = open_group_text(packet, o.channels) if o.channels else None
        if text is not None:
            event["text"] = text
            return format_group_text(text, packet, snr_db=snr, copies=copies, region=region, note=note)
        return format_packet(packet, snr_db=snr, copies=copies, region=region, note=note)
