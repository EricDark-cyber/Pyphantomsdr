"""wireless M-Bus (EN 13757-4), modes T1 et C1 : la radio des compteurs d'eau, de chaleur, de gaz.

Un compteur « radio » envoie tout seul, toutes les 8 à 30 secondes, une salve de quelques
millisecondes sur 868,95 MHz.  RadioLab ne fait qu'ÉCOUTER : aucune émission, rien à brancher
sur le compteur.

Le signal
---------
Modulation de fréquence à deux états (2-FSK) : la porteuse saute d'environ +50 kHz (chip 1) à
-50 kHz (chip 0), 100 000 fois par seconde.  Un « chip » est le plus petit élément émis ; il dure
10 microsecondes.

    préambule      0101 0101 ... 01        au moins 38 chips alternés : le récepteur y cale son horloge
    synchro        0000 1111 01            la marque du début de trame
    mode C1 seul   0101 0100 1100 1101     (0x54CD) trame de format A
                   0101 0100 0011 1101     (0x543D) trame de format B
    données        mode T1 : chaque demi-octet devient 6 chips dont exactement 3 valent 1
                             (code « 3 parmi 6 » : horloge facile à suivre, erreurs visibles)
                   mode C1 : un chip = un bit (NRZ), d'où une trame plus courte

La trame (les octets)
---------------------
    L   longueur          C   type d'envoi (0x44 : envoi spontané)
    M   fabricant, 2 octets (trois lettres codées sur 15 bits)
    A   adresse, 6 octets : numéro du compteur (4), version (1), type d'appareil (1)
    CI  nature de la suite, puis les données de comptage (souvent chiffrées ou brouillées)

Format A : un contrôle (CRC, 2 octets) après ces 10 premiers octets, puis après chaque bloc de
16 octets.  Format B : un seul contrôle pour les 126 premiers octets, un autre pour le reste.
Le CRC est celui de la norme (polynôme 0x3D65, résultat complémenté, octet fort en premier).

Vie privée : le filtre dès le premier bloc
------------------------------------------
Sur 868,95 MHz on capte aussi les compteurs des voisins.  Le décodeur reçoit donc une fonction
`accept(en_tete)` : dès que les 10 premiers octets sont lus (fabricant et adresse, toujours en
clair), elle dit si c'est LE compteur voulu.  Si ce n'est pas lui, on s'arrête là : le reste de
la trame n'est pas démodulé, rien n'est gardé, seul un compteur « autres émetteurs » avance.
`confirm(trame)`, facultative, refait ce contrôle sur la trame entière (certains fabricants
rangent l'adresse autrement selon le type de trame, connu seulement au onzième octet).

La chaîne de réception
----------------------
    1. filtre de ±150 kHz autour de 868,95 MHz et réduction du débit vers 500 kHz ;
    2. détection des salves par leur puissance (6 dB au-dessus du bruit de fond) ;
    3. discriminateur : angle de z[n].conj(z[n-1]) = fréquence instantanée (comme en NFM) ;
    4. moyenne sur un chip, décalage de fréquence mesuré sur le préambule et retiré ;
    5. horloge : les passages par zéro tombent aux frontières des chips ; une boucle les suit
       (phase et durée du chip), ce qui tolère un compteur dont le rythme s'écarte de 100 kHz ;
    6. recherche de la synchro dans les deux polarités, lecture T1 ou C1, contrôle des CRC.

Interface
---------
    d = WMBusDecoder(fs, centre_hz, accept, emit)    # fs : débit I/Q, au moins 400 kHz
    d.process(iq)                 # emit(trame) pour chaque trame acceptée, dans l'appel
    d.start() ; d.feed(iq) ; d.stop()                # variante : calcul dans un fil à part
    d.take()                      # sans fonction emit : trames acceptées depuis le dernier appel
Une trame est un dictionnaire : mode, format, frame (octets sans CRC), crc_ok, level_db, snr_db,
offset_hz, deviation_hz, chip_rate, inverted, time_s.

Pour les essais : build_frame, chips_t1, chips_c1 et modulate fabriquent un signal conforme.
Non traité : le mode S1 (868,3 MHz, 32 768 chips/s, code Manchester).
"""
import collections
import queue
import threading
import time

import numpy as np

from .filters import PolyDDC

F_TC = 868.95e6                          # fréquence des modes T et C
CHIP_RATE = 100e3
DEVIATION = 50e3
SYNC = (0, 0, 0, 0, 1, 1, 1, 1, 0, 1)    # marque de début, après le préambule 0101...
C1_A, C1_B = 0x54CD, 0x543D              # mot qui suit la synchro en mode C1 : format de trame A ou B
CODE_3OF6 = (0x16, 0x0D, 0x0E, 0x0B, 0x1C, 0x19, 0x1A, 0x13, 0x2C, 0x25, 0x26, 0x23, 0x34, 0x31, 0x32, 0x29)

_CODE_BITS = np.array([[(c >> (5 - k)) & 1 for k in range(6)] for c in CODE_3OF6], dtype=np.uint8)
_CODE_SIGNS = (2.0 * _CODE_BITS - 1.0).astype(np.float32)          # +1 / -1, pour la corrélation


# ------------------------------------------------------------------ contrôle
def _make_crc_table():
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x3D65) if crc & 0x8000 else (crc << 1)
        table.append(crc & 0xFFFF)
    return table


_CRC_TABLE = _make_crc_table()


def crc16(data):
    """CRC de la norme EN 13757 : polynôme 0x3D65, départ à 0, résultat complémenté."""
    crc = 0
    for b in bytes(data):
        crc = ((crc << 8) & 0xFFFF) ^ _CRC_TABLE[(crc >> 8) ^ b]
    return crc ^ 0xFFFF


def _crc_bytes(data):
    c = crc16(data)
    return bytes((c >> 8, c & 0xFF))


def length_a(L):
    """Nombre d'octets émis (longueur et CRC compris) pour une trame de format A de champ L."""
    return L + 1 + 2 * (1 + max(0, -(-(L - 9) // 16)))


def add_crc_a(frame):
    """Trame sans CRC (frame[0] = nombre d'octets qui suivent) -> octets émis en format A."""
    frame = bytes(frame)
    out = bytearray(frame[:10] + _crc_bytes(frame[:10]))
    for i in range(10, len(frame), 16):
        out += frame[i:i + 16] + _crc_bytes(frame[i:i + 16])
    return bytes(out)


def add_crc_b(frame):
    """Trame sans CRC -> octets émis en format B (le champ L compte alors aussi les CRC)."""
    body = bytes(frame)[1:]
    if len(body) + 3 <= 128:
        raw = bytes((len(body) + 2,)) + body
        return raw + _crc_bytes(raw)
    if len(body) + 4 > 255:
        raise ValueError("trame trop longue pour le format B")
    first = bytes((len(body) + 4,)) + body[:125]
    return first + _crc_bytes(first) + body[125:] + _crc_bytes(body[125:])


def strip_crc_a(raw):
    """Octets reçus en format A -> (trame sans CRC, tous les CRC sont-ils justes ?)."""
    raw = bytes(raw)
    ok = len(raw) >= 12 and _crc_bytes(raw[:10]) == raw[10:12]
    frame = bytearray(raw[:10])
    i = 12
    while i < len(raw):
        block = raw[i:i + 18]
        if len(block) < 3:
            ok = False
            break
        ok = ok and _crc_bytes(block[:-2]) == block[-2:]
        frame += block[:-2]
        i += 18
    return bytes(frame), ok


def strip_crc_b(raw):
    """Octets reçus en format B -> (trame sans CRC, champ L ramené à la convention du format A, CRC justes ?)."""
    raw = bytes(raw)
    if len(raw) < 12:
        return raw, False
    if len(raw) <= 128:
        ok = _crc_bytes(raw[:-2]) == raw[-2:]
        body = raw[1:-2]
    else:
        ok = _crc_bytes(raw[:126]) == raw[126:128] and len(raw) >= 131 and _crc_bytes(raw[128:-2]) == raw[-2:]
        body = raw[1:126] + raw[128:-2]
    return bytes((len(body) & 0xFF,)) + body, ok


# ------------------------------------------------------- fabrication (essais)
def manufacturer_code(letters):
    """Trois lettres -> les 2 octets du champ M (5 bits par lettre, octet faible en premier)."""
    a, b, c = (ord(ch) - 64 for ch in letters.upper())
    v = (a << 10) | (b << 5) | c
    return bytes((v & 0xFF, v >> 8))


def build_frame(manufacturer, address, payload, c_field=0x44):
    """Trame sans CRC : L, C, M (trois lettres), A (6 octets tels qu'émis), puis CI et données (payload)."""
    address = bytes(address)
    if len(address) != 6:
        raise ValueError("l'adresse fait 6 octets")
    body = bytes((c_field,)) + manufacturer_code(manufacturer) + address + bytes(payload)
    if len(body) > 255:
        raise ValueError("trame trop longue")
    return bytes((len(body),)) + body


def encode_3of6(data):
    """Octets -> chips du mode T1 : 6 chips par demi-octet, le demi-octet fort en premier."""
    data = np.frombuffer(bytes(data), dtype=np.uint8)
    nibbles = np.stack([data >> 4, data & 15], axis=1).reshape(-1)
    return _CODE_BITS[nibbles].reshape(-1)


def _bits(value, n):
    return [(value >> (n - 1 - k)) & 1 for k in range(n)]


def chips_t1(frame, preamble=19):
    """Chips d'une salve T1 : préambule (`preamble` fois 01), synchro, trame en 3 parmi 6, fin alternée."""
    data = encode_3of6(add_crc_a(frame))
    last = int(data[-1])
    tail = [1 - last, last, 1 - last, last]
    return np.concatenate([np.tile([0, 1], preamble), SYNC, data, tail]).astype(np.uint8)


def chips_c1(frame, fmt="A", preamble=16):
    """Chips d'une salve C1 : préambule, 0x543D, mot de format (A ou B), puis un chip par bit."""
    raw = add_crc_a(frame) if fmt == "A" else add_crc_b(frame)
    data = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    head = _bits(C1_B, 16) + _bits(C1_A if fmt == "A" else C1_B, 16)
    return np.concatenate([np.tile([0, 1], preamble), head, data]).astype(np.uint8)


def modulate(chips, fs, deviation=DEVIATION, chip_rate=CHIP_RATE, offset_hz=0.0, amplitude=1.0,
             lead=0.0, tail=0.0, smooth=0.35, invert=False):
    """Signal I/Q d'une salve : chip 1 = +deviation, chip 0 = -deviation (l'inverse si `invert`).

    `smooth` : durée (en chips) du lissage des sauts de fréquence, comme le fait un vrai émetteur.
    `lead`, `tail` : silence avant et après, en secondes.  `offset_hz` : décalage de la porteuse.
    """
    chips = np.asarray(chips, dtype=np.float32) * 2 - 1
    if invert:
        chips = -chips
    n = int(np.ceil(len(chips) * fs / chip_rate))
    index = np.minimum((np.arange(n) * (chip_rate / fs)).astype(np.int64), len(chips) - 1)
    f = chips[index] * deviation
    w = int(round(smooth * fs / chip_rate))
    if w > 1:                                               # sauts de fréquence adoucis (cloche de w points)
        bell = np.hanning(w + 2)[1:-1]
        padded = np.concatenate([np.full(w, f[0]), f, np.full(w, f[-1])])
        f = np.convolve(padded, bell / bell.sum(), "same")[w:-w]
    ramp = max(int(fs / chip_rate), 2)                      # l'émetteur s'allume et s'éteint en un chip, hors données
    f = np.concatenate([np.full(ramp, f[0]), f, np.full(ramp, f[-1])])
    phase = 2 * np.pi * np.cumsum(f + offset_hz) / fs
    burst = amplitude * np.exp(1j * phase)
    edge = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    burst[:ramp] *= edge
    burst[-ramp:] *= edge[::-1]
    out = np.concatenate([np.zeros(int(lead * fs)), burst, np.zeros(int(tail * fs))])
    return out.astype(np.complex64)


# ------------------------------------------------------------------ décodeur
def _moving_average(x, n):
    """Moyenne glissante de n points, de même longueur que x (bords prolongés)."""
    if n <= 1:
        return x
    c = np.cumsum(np.concatenate([[0.0], x]))
    y = (c[n:] - c[:-n]) / n
    left = (n - 1) // 2
    return np.concatenate([np.full(left, y[0]), y, np.full(n - 1 - left, y[-1])])


class PyWMBusDecoder:
    FS2 = 500e3              # débit de travail visé : 5 échantillons par chip
    PASS_HZ = 150e3          # demi-largeur du filtre de canal
    SQUELCH_DB = 6.0         # une salve dépasse le bruit de fond d'au moins cette valeur
    MIN_S, MAX_S = 1.2e-3, 45e-3     # durées extrêmes d'une salve utile
    GAP_S = 0.15e-3          # un creux plus court ne coupe pas une salve
    ALPHA = 0.25             # boucle d'horloge : part de l'écart de phase corrigée à chaque passage par zéro
    BETA_EXACT, BETA_LOOSE = 0.001, 0.012    # correction de la durée du chip : horloge exacte, horloge approximative
    HEAD_CHIPS = 420         # chips lus d'abord : préambule, synchro et premier bloc

    def __init__(self, fs, center_hz, accept, emit=None, confirm=None, channel_hz=F_TC):
        self.fs = float(fs)
        self.accept, self.emit, self.confirm = accept, emit, confirm
        self.D = max(int(self.fs // (0.96 * self.FS2)), 1)   # 2,5 MS/s : 5 ; 10 MS/s : 20 ; 1,6 MS/s : 3 ; moins de 960 kHz : 1
        self.fs2 = self.fs / self.D
        if self.fs2 < 380e3:
            raise ValueError("débit I/Q trop faible pour le wireless M-Bus : il faut au moins 400 kHz")
        self.offset_hz = float(channel_hz) - float(center_hz)
        if abs(self.offset_hz) + self.PASS_HZ > self.fs / 2:
            raise ValueError("%.3f MHz n'est pas dans la bande reçue : accorder le récepteur dessus" % (channel_hz / 1e6))
        self.ddc = PolyDDC(self.fs, self.D, self.PASS_HZ)
        self.ddc.set_offset(self.offset_hz)
        self.spc = self.fs2 / CHIP_RATE                      # échantillons par chip
        self.win = max(int(round(self.fs2 * 80e-6)), 4)      # lissage de la puissance : 8 chips
        self.pad = int(round(12 * self.spc))
        self.buf = np.zeros(0, dtype=np.complex64)
        self.base = 0                                        # rang absolu (au débit réduit) de buf[0]
        self._floors = collections.deque(maxlen=96)
        self.floor = None                                    # puissance du bruit de fond
        self._skip = False                                   # vrai pendant une émission trop longue (pas un compteur)
        self._fresh = 0                                      # échantillons arrivés depuis le dernier examen
        self.chunk = int(self.fs2 * 8e-3)                    # on examine le signal par tranches d'au moins 8 ms
        self.count = 0           # trames acceptées, CRC justes
        self.damaged = 0         # trames acceptées mais abîmées (un CRC faux après le premier bloc)
        self.others = 0          # trames d'autres émetteurs : arrêt après l'en-tête, rien n'est gardé
        self.bursts = 0          # salves examinées
        self.unreadable = 0      # salves sans trame lisible (autre chose qu'un compteur, ou trop faible)
        self.dropped = 0         # blocs I/Q perdus (ordinateur trop lent)
        self.burst_level_db = self.burst_snr_db = None       # niveau (dBFS) et rapport signal/bruit de la salve en cours d'examen
        self.burst_time_s = 0.0                              # son instant, en secondes depuis le début du signal
        self.messages = collections.deque(maxlen=100)
        self._queue = None
        self._thread = None
        self._lock = threading.Lock()

    # ------------------------------------------------------ fil d'exécution
    def start(self):
        if self._thread is None:
            self._queue = queue.Queue(maxsize=48)
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def stop(self):
        t, self._thread = self._thread, None
        if t is not None:
            self._queue.put(None)
            t.join(timeout=2.0)

    def feed(self, iq):
        """Dépose un bloc I/Q et rend la main tout de suite (le calcul se fait dans le fil du décodeur)."""
        q = self._queue
        if q is None:
            return
        try:
            q.put_nowait(iq)
        except queue.Full:
            self.dropped += 1

    def _worker(self):
        while True:
            iq = self._queue.get()
            if iq is None:
                return
            try:
                self.process(iq)
            except Exception:                                # ne jamais arrêter le fil en silence : on repart d'un tampon vide
                self.unreadable += 1
                self.base += len(self.buf)
                self.buf = np.zeros(0, dtype=np.complex64)

    def wait(self, timeout=5.0):
        """Attend que tous les blocs déposés soient traités (essais et lecture de fichiers)."""
        end = time.time() + timeout
        while self._queue is not None and not self._queue.empty() and time.time() < end:
            time.sleep(0.01)
        time.sleep(0.02)

    def take(self):
        """Trames acceptées depuis le dernier appel."""
        with self._lock:
            out = list(self.messages)
            self.messages.clear()
        return out

    def status(self):
        return "%d trame(s) lue(s), %d abîmée(s), %d d'autres émetteurs ignorée(s)" % (self.count, self.damaged, self.others)

    # ------------------------------------------------------------ réception
    def process(self, iq):
        z = self.ddc.process(np.asarray(iq))
        if len(z):
            self.buf = np.concatenate([self.buf, z])
            self._fresh += len(z)
            if self._fresh >= self.chunk:
                self._scan(False)

    def flush(self):
        """Fin du signal : examine la salve éventuellement restée en attente."""
        self._scan(True)

    def _scan(self, final):
        buf, W, pad = self.buf, self.win, self.pad
        fresh, self._fresh = self._fresh, 0
        if len(buf) < W + 2 * pad:
            return
        p = (buf.real * buf.real + buf.imag * buf.imag).astype(np.float64)
        c = np.cumsum(np.concatenate([[0.0], p]))
        ps = (c[W:] - c[:-W]) / W                            # ps[i] : puissance moyenne de buf[i:i+W]
        # Bruit de fond : dans chaque tranche nouvelle, le niveau au-dessous duquel le signal ne passe que 10 %
        # du temps ; puis la plus petite de ces valeurs sur la dernière seconde (une tranche occupée par des
        # salves donne une valeur trop forte, jamais trop faible).  Le silence numérique (zéros) ne compte pas.
        if fresh > W:
            quiet = float(np.percentile(ps[-fresh:], 10))
            if quiet > 1e-14:
                self._floors.append(quiet)
        self.floor = min(self._floors) if self._floors else 1e-20
        on = ps > self.floor * 10 ** (self.SQUELCH_DB / 10)
        edges = np.flatnonzero(on[1:] != on[:-1]) + 1
        if on[0]:
            edges = np.concatenate([[0], edges])
        if on[-1]:
            edges = np.concatenate([edges, [len(on)]])
        runs = edges.reshape(-1, 2).tolist()
        gap = int(self.GAP_S * self.fs2)
        merged = []
        for a, b in runs:                                    # un creux très court ne sépare pas deux salves
            if merged and a - merged[-1][1] < gap:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        keep = len(buf) - W - pad                            # ce qui suit n'est pas encore jugé
        n_min, n_max = int(self.MIN_S * self.fs2), int(self.MAX_S * self.fs2)
        for a, b in merged:
            ended = b < len(on) - gap or final
            if not ended:                                    # salve en cours : attendre la suite
                if b - a > 2 * n_max:                        # émission continue : ce n'est pas un compteur
                    self._skip = True
                    keep = min(keep, len(on) - gap - pad)
                else:
                    keep = min(keep, a - pad)
                break
            if self._skip:                                   # fin de l'émission continue
                self._skip = False
                continue
            if a == 0 and self.base > 0:                     # début déjà perdu
                continue
            if n_min <= b - a <= n_max:
                lo, hi = max(a - pad, 0), min(b + W + pad, len(buf))
                try:
                    self._burst(buf[lo:hi], self.base + lo, float(p[a + W:b].mean()))
                except Exception:                            # une salve imprévue ne doit ni arrêter ni bloquer le décodeur
                    self.unreadable += 1
        keep = max(min(keep, len(buf)), 0)
        self.buf = buf[keep:]
        self.base += keep

    def _burst(self, z, start, power):
        """Une salve isolée (avec un peu de bruit avant et après) : y cherche une trame."""
        self.bursts += 1
        fs2, spc = self.fs2, self.spc
        # Discriminateur : z[n].conj(z[n-1]) tourne d'un angle égal à l'avance de phase, donc à la fréquence.
        # On additionne ces produits sur la durée d'un chip AVANT de prendre l'angle : les instants où le
        # signal est faible (bruit, extinction de l'émetteur) pèsent peu, au lieu de donner des angles au hasard.
        turn = (z[1:] * np.conj(z[:-1])).astype(np.complex128)
        x = np.angle(_moving_average(turn, max(int(spc), 1))) * (fs2 / (2 * np.pi))        # fréquence, en Hz
        amp = _moving_average(np.abs(z).astype(np.float64), max(int(3 * spc), 2))
        strong = amp > 0.5 * np.median(amp[len(amp) // 4:3 * len(amp) // 4])
        edges = np.flatnonzero(strong[1:] != strong[:-1]) + 1                  # la salve : le plus long passage « fort »
        edges = np.concatenate([[0] if strong[0] else [], edges, [len(strong)] if strong[-1] else []]).astype(np.int64)
        runs = edges.reshape(-1, 2)
        if len(runs) == 0:
            self.unreadable += 1
            return
        i0, i1 = (int(v) for v in runs[np.argmax(runs[:, 1] - runs[:, 0])])
        i1 = min(i1, len(x) - 1)
        if i1 - i0 < 60 * spc:
            self.unreadable += 1
            return
        level_db = 10 * np.log10(max(power, 1e-20))
        snr_db = 10 * np.log10(max(power / self.floor - 1.0, 1e-3))
        # Niveau et instant de la salve en cours d'examen : la fonction `accept` peut les lire (recherche du compteur le plus fort)
        self.burst_level_db, self.burst_snr_db, self.burst_time_s = float(level_db), float(snr_db), start / fs2
        pre = x[i0 + int(3 * spc):i0 + int(33 * spc)]
        tries = (float(np.median(pre)),                                        # milieu du préambule alterné
                 0.5 * float(np.percentile(x[i0:i1], 5) + np.percentile(x[i0:i1], 95)))
        for dc in tries:
            result = self._demodulate(x - dc, i0, i1)
            if result is not None:
                break
        else:
            self.unreadable += 1
            return
        if result == "other":
            self.others += 1
            return
        mode, fmt, raw, inverted, T, level, middle = result
        dc += middle
        frame, ok = strip_crc_a(raw) if fmt == "A" else strip_crc_b(raw)
        if ok and self.confirm is not None and not self.confirm(frame):
            self.others += 1                                 # second contrôle, la trame entière étant connue
            return
        msg = {"mode": mode, "format": fmt, "frame": frame, "crc_ok": bool(ok),
               "level_db": round(float(level_db), 1), "snr_db": round(float(snr_db), 1),
               "offset_hz": int(round(dc)), "deviation_hz": int(round(level)), "chip_rate": int(round(fs2 / T)),
               "inverted": bool(inverted), "time_s": float(start * self.D / self.fs)}
        if ok:
            self.count += 1
        else:
            self.damaged += 1
        if self.emit is not None:
            self.emit(msg)
        else:
            with self._lock:
                self.messages.append(msg)

    def _clock(self, tc, t0, T0, t_end, beta):
        """Boucle d'horloge : suit les passages par zéro `tc` à partir de la frontière t0.

        Rend les instants du milieu de chaque chip (jusqu'à t_end) et la durée finale du chip.
        Un passage par zéro trop loin d'une frontière attendue (bruit) est ignoré.
        """
        t, T = t0, T0
        lo, hi = 0.86 * self.spc, 1.14 * self.spc
        bounds, counts = [t0], []
        for c in tc:
            if c <= t:
                continue
            if c > t_end:
                break
            n = int((c - t) / T + 0.5)                       # nombre de chips écoulés depuis la dernière frontière
            if n <= 0:
                continue
            e = c - (t + n * T)                              # avance ou retard du passage par zéro sur l'horloge
            if abs(e) > 0.35 * T:
                continue
            t = t + n * T + self.ALPHA * e
            T = min(max(T + beta * e / n, lo), hi)
            bounds.append(t)
            counts.append(n)
        n = int((t_end - t) / T)
        if n > 0:
            bounds.append(t + n * T)
            counts.append(n)
        if not counts:
            return np.zeros(0), T
        bounds, counts = np.asarray(bounds), np.asarray(counts)
        seg = np.repeat(np.arange(len(counts)), counts)
        k = np.arange(len(seg)) - np.repeat(np.cumsum(counts) - counts, counts)
        step = (bounds[1:] - bounds[:-1]) / counts
        return bounds[seg] + (k + 0.5) * step[seg], T

    def _demodulate(self, x, i0, i1):
        """x : fréquence instantanée centrée.  Rend None, "other", ou (mode, format, octets, inversé, T, excursion, reste de décalage)."""
        spc = self.spc
        s = x > 0
        idx = np.flatnonzero(s[1:] != s[:-1])
        idx = idx[(idx >= i0) & (idx < i1)]
        if len(idx) < 40:
            return None
        tc = idx + x[idx] / (x[idx] - x[idx + 1])            # passages par zéro, au dixième d'échantillon
        # Le préambule 0101... est, vu du discriminateur, une onde de période 2 chips.  On cherche la durée
        # de chip T0 qui s'y accorde le mieux (corrélation avec cette onde, pour 57 durées de -14 % à +14 %) :
        # c'est plus sûr que de mesurer l'écart entre deux passages par zéro quand le signal est faible.
        width = int(30 * spc)
        n = np.arange(width)
        cand = spc * np.linspace(0.86, 1.14, 57)
        waves = np.exp(-1j * np.pi * n[None, :] / cand[:, None])
        best = None
        for n0 in range(i0, min(i0 + int(90 * spc), i1 - width), int(8 * spc)):    # le préambule peut commencer un peu plus loin
            pre = x[n0:n0 + width]
            score = np.abs(waves @ pre)
            k = int(np.argmax(score))
            purity = score[k] ** 2 * 2 / (width * float(np.dot(pre, pre)) + 1e-30)
            if best is None or purity > best[0]:
                best = (purity, n0, k, score)
        if best is None or best[0] < 0.3:
            return None                                      # pas de préambule : ce n'est pas un compteur
        _, n0, k, score = best
        T0 = float(cand[k])
        if 0 < k < len(cand) - 1:                            # sommet affiné par une parabole
            y0, y1, y2 = score[k - 1], score[k], score[k + 1]
            T0 += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * float(cand[1] - cand[0])
        # Un compteur C1 a une horloge exacte et peut envoyer de longues suites de chips identiques, sans
        # aucun passage par zéro : on garde alors 100 kHz pile et on ne retouche presque pas la durée du
        # chip.  Un compteur T1 peut s'écarter de 10 %, mais son code n'a jamais plus de 4 chips identiques
        # de suite : la boucle peut suivre de près.
        beta = self.BETA_LOOSE
        if abs(T0 - spc) < 0.015 * spc:
            T0, beta = spc, self.BETA_EXACT
        tone = (x[n0:n0 + width] * np.exp(-1j * np.pi * n / T0)).sum()
        t0 = n0 + float((-(np.angle(tone) + np.pi / 2) * T0 / np.pi) % T0)     # une frontière entre deux chips
        grid = np.arange(len(x), dtype=np.float64)

        end = i1 + 2.5 * spc                                 # l'émetteur s'éteint en douceur : le dernier chip dépasse un peu

        def chips_until(t_end):
            centres, T = self._clock(tc, t0, T0, min(t_end, end), beta)
            centres = centres[centres < len(x) - 1]
            return np.interp(centres, grid, x), T

        soft, T = chips_until(t0 + self.HEAD_CHIPS * T0)
        found = self._find_sync(soft)
        if not found:
            soft, T = chips_until(t0 + 3 * self.HEAD_CHIPS * T0)       # préambule très long
            found = self._find_sync(soft)
        for pos, sign in found:
            chips = soft * sign
            word = int("".join("1" if v > 0 else "0" for v in chips[pos:pos + 16]), 2) if len(chips) >= pos + 16 else -1
            if word == C1_A:
                mode, fmt, start, per_byte = "C1", "A", pos + 16, 8
            elif word == C1_B:
                mode, fmt, start, per_byte = "C1", "B", pos + 16, 8
            else:
                mode, fmt, start, per_byte = "T1", "A", pos, 12
            read = self._read_c1 if mode == "C1" else self._read_t1
            n_head = 12 if fmt == "A" else 10
            if len(chips) < start + n_head * per_byte:
                soft, T = chips_until(t0 + (start + n_head * per_byte + 8) * T0 * 1.1)
                chips = soft * sign
            first = read(chips, start, n_head)
            if first is None:
                continue
            if fmt == "A" and _crc_bytes(first[:10]) != first[10:12]:
                continue                                     # fausse synchro ou trame abîmée dès l'en-tête
            if not self.accept(bytes(first[:10])):
                return "other"                               # un autre émetteur : on n'en lit pas davantage
            total = length_a(first[0]) if fmt == "A" else first[0] + 1
            if total < n_head:
                continue
            soft, T = chips_until(end)                       # c'est le bon compteur : lecture de toute la salve
            chips = soft * sign
            raw = read(chips, start, total)
            if raw is None:
                raw = read(chips, start, (len(chips) - start) // per_byte)
                if raw is None or len(raw) < n_head:
                    continue
            data = soft[start:start + total * per_byte]      # niveaux des chips 1 et des chips 0 : excursion et centre exacts
            high, low = data[data > 0], data[data < 0]
            if len(high) == 0 or len(low) == 0:
                continue
            level, middle = 0.5 * float(high.mean() - low.mean()), 0.5 * float(high.mean() + low.mean())
            return mode, fmt, bytes(raw), sign < 0, T, level, middle
        return None

    @staticmethod
    def _find_sync(soft):
        """Positions (premier chip après la synchro, polarité +1 ou -1) des marques 0101 0000111101."""
        if len(soft) < 40:
            return []
        hard = (soft > 0).astype(np.uint8)
        pattern = bytes((0, 1, 0, 1) + SYNC)
        out = []
        for sign, chips in ((1.0, hard), (-1.0, 1 - hard)):
            data, at = chips.tobytes(), 0
            for _ in range(3):
                at = data.find(pattern, at)
                if at < 0:
                    break
                out.append((at + len(pattern), sign))
                at += 1
        return sorted(out)

    @staticmethod
    def _read_t1(chips, start, nbytes):
        """Lecture « 3 parmi 6 » : pour chaque groupe de 6 chips, le mot du code le plus ressemblant."""
        seg = chips[start:start + 12 * nbytes]
        if len(seg) < 12 * nbytes or nbytes <= 0:
            return None
        nib = np.argmax(seg.reshape(-1, 6) @ _CODE_SIGNS.T, axis=1).astype(np.uint8)
        return bytes(((nib[0::2] << 4) | nib[1::2]).tolist())

    @staticmethod
    def _read_c1(chips, start, nbytes):
        seg = chips[start:start + 8 * nbytes]
        if len(seg) < 8 * nbytes or nbytes <= 0:
            return None
        return np.packbits((seg > 0).astype(np.uint8)).tobytes()


try:
    import sdr_dsp_wmbus as _wmbus_cpp
except ImportError:
    _wmbus_cpp = None

if _wmbus_cpp is not None:
    crc16 = _wmbus_cpp.crc16
    length_a = _wmbus_cpp.length_a
    add_crc_a = _wmbus_cpp.add_crc_a
    add_crc_b = _wmbus_cpp.add_crc_b
    strip_crc_a = _wmbus_cpp.strip_crc_a
    strip_crc_b = _wmbus_cpp.strip_crc_b
    manufacturer_code = _wmbus_cpp.manufacturer_code
    build_frame = _wmbus_cpp.build_frame
    encode_3of6 = _wmbus_cpp.encode_3of6
    chips_t1 = _wmbus_cpp.chips_t1
    chips_c1 = _wmbus_cpp.chips_c1
    PyWMBusDecoder._read_t1 = staticmethod(_wmbus_cpp.read_t1)
    PyWMBusDecoder._read_c1 = staticmethod(_wmbus_cpp.read_c1)
    PyWMBusDecoder._find_sync = staticmethod(_wmbus_cpp.find_sync)


try:
    from sdr_dsp_wmbus_decoder import WMBusDecoder as _CppWMBusDecoder
except ImportError:
    _CppWMBusDecoder = None

WMBusDecoder = _CppWMBusDecoder if _CppWMBusDecoder is not None else PyWMBusDecoder


__all__ = ["WMBusDecoder", "PyWMBusDecoder", "F_TC", "CHIP_RATE", "DEVIATION", "CODE_3OF6", "crc16", "length_a", "add_crc_a", "add_crc_b",
           "strip_crc_a", "strip_crc_b", "manufacturer_code", "build_frame", "encode_3of6", "chips_t1", "chips_c1", "modulate"]
