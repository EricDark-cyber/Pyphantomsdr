"""Packet AX.25 (APRS 1200 bauds en FM, packet HF 300 bauds en BLU) : AFSK + HDLC complet.

Le signal : deux notes audio (APRS : 1200 Hz et 2200 Hz), 1200 ou 300 bits par seconde.
HDLC : drapeau 0x7E, codage NRZI (un 0 change de note, un 1 la garde), bourrage d'un 0 après
cinq 1, octets transmis bit de poids faible d'abord, FCS = CRC-16/X.25 (résidu 0xF0B8 sur la
trame).  UNE TRAME N'EST AFFICHÉE QUE SI SON CRC EST JUSTE : du bruit ne passe pas pour un paquet.

Le décodeur travaille EN FLUX : chaque échantillon n'est traité qu'une fois, la charge de calcul
ne dépend donc pas de la durée d'écoute.
    1. Deux corrélateurs mesurent, sur la durée d'un bit, la force de chaque note.
    2. Leur différence change de signe quand la note change : ces passages par zéro tombent aux
       frontières des bits.  Une boucle d'horloge se recale sur chacun d'eux, si bien que chaque
       station est lue à son propre rythme, même si elle suit de près une autre station.
    3. Trois « trancheurs » comparent les deux notes avec des poids différents : selon l'émetteur et
       le récepteur FM, la note aiguë arrive plus faible ou plus forte que la grave.  Chacun a son
       horloge et son décodage HDLC ; une trame trouvée par plusieurs n'est affichée qu'une fois.
"""
import collections

import numpy as np

FLAG = [0, 1, 1, 1, 1, 1, 1, 0]      # 0x7E, transmis bit de poids faible d'abord


def crc16_x25(data):
    """CRC-16/X.25 (poly 0x1021 réfléchi 0x8408, init 0xFFFF, xorout 0xFFFF) — check 0x906E."""
    crc = 0xFFFF
    for b in data:
        crc ^= b & 0xFF
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc ^ 0xFFFF


def _crc16_raw(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b & 0xFF
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc


FCS_RESIDUE = 0xF0B8                   # crc16_x25 sans xorout sur trame + FCS valide


def parse_ax25(frame):
    """Trame AX.25 (sans FCS) -> "SRC>DEST,PATH:info", ou None si malformée."""
    if frame is None or len(frame) < 16:
        return None
    addrs, i, saw_last = [], 0, False
    while i + 7 <= len(frame):
        a = frame[i:i + 7]
        call = bytes((b >> 1) & 0x7F for b in a[:6]).decode("ascii", "replace").strip()
        ssid = (a[6] >> 1) & 0x0F
        addrs.append(call + ("-%d" % ssid if ssid else ""))
        i += 7
        if a[6] & 1:
            saw_last = True
            break
    if not saw_last or len(addrs) < 2 or i + 2 > len(frame):
        return None
    dest, src = addrs[0], addrs[1]
    path = addrs[2:]
    if frame[i] != 0x03:               # trame UI (APRS)
        return None
    info = frame[i + 2:].decode("latin-1")
    return "%s>%s%s:%s" % (src, dest, ("," + ",".join(path)) if path else "", info)


def _base91(text):
    value = 0
    for ch in text:
        if not 33 <= ord(ch) <= 124:
            return None
        value = value * 91 + ord(ch) - 33
    return value


def aprs_position(info):
    """Position contenue dans un paquet APRS -> (latitude, longitude, symbole, commentaire), ou None.

    Deux écritures sont lues :
      - en clair :      « !4925.00N/00105.00E-texte »  degrés et minutes (ddmm.mmN, dddmm.mmE), encadrant
                        les deux caractères du symbole ; un chiffre remplacé par une espace (position floue)
                        est lu comme 0 ;
      - compressée :    « !/5L!!<*e7>7P[texte »  4 caractères pour la latitude et 4 pour la longitude, en
                        base 91 : lat = 90 - n / 380926, lon = -180 + n / 190463.
    Le paquet commence par « ! » ou « = », ou par « / » ou « @ » suivi d'une heure de 7 caractères.
    Non lues : les positions Mic-E (appareils portatifs), les objets et les trames météo sans position.
    """
    if not info or info[0] not in "!=/@":
        return None
    body = info[1:] if info[0] in "!=" else info[8:]
    if len(body) >= 19 and body[0].isdigit():                # en clair
        lat, table, lon, code = body[0:8], body[8], body[9:18], body[18]
        try:
            la = lat[:7].replace(" ", "0")
            lo = lon[:8].replace(" ", "0")
            if la[4] != "." or lo[5] != "." or lat[7] not in "NS" or lon[8] not in "EW":
                return None
            latitude = int(la[0:2]) + float(la[2:7]) / 60.0
            longitude = int(lo[0:3]) + float(lo[3:8]) / 60.0
        except ValueError:
            return None
        if lat[7] == "S":
            latitude = -latitude
        if lon[8] == "W":
            longitude = -longitude
        comment = body[19:]
    elif len(body) >= 13 and (body[0] in "/\\" or "A" <= body[0] <= "Z" or "a" <= body[0] <= "j"):     # compressée
        y, x = _base91(body[1:5]), _base91(body[5:9])
        if y is None or x is None:
            return None
        latitude, longitude = 90.0 - y / 380926.0, -180.0 + x / 190463.0
        table, code, comment = body[0], body[9], body[13:]
    else:
        return None
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0) or (latitude == 0.0 and longitude == 0.0):
        return None
    return round(latitude, 5), round(longitude, 5), table + code, comment.strip()


class _Slicer:
    """Un trancheur : son poids pour la note aiguë, son horloge, son décodage HDLC."""

    def __init__(self, gain, sps, keep):
        self.gain, self.sps = float(gain), float(sps)
        self.d = np.zeros(keep)        # derniers échantillons de la différence des deux notes
        self.boundary = 0.0            # instant (en échantillons, depuis le début) de la dernière frontière de bit
        self.level = 1                 # dernière note lue (1 : grave / mark)
        self.pattern = 0               # les 8 derniers bits (le plus récent en poids fort)
        self.frame = None              # octets de la trame en cours, ou None hors trame
        self.acc = self.nacc = 0       # octet en cours d'assemblage


class AFSKDecoder:
    """Démodulateur AFSK (Bell 202 ou 300 bauds) + trames HDLC AX.25.
    `emit` reçoit chaque trame décodée (une ligne de texte).
    """
    GAINS = (1.0, 1.9, 0.53)           # poids de la note aiguë pour chaque trancheur (0 dB, +5,6 dB, -5,6 dB)
    ALPHA = 0.3                        # part de l'écart d'horloge corrigée à chaque changement de note
    MAX_BYTES = 400                    # une trame plus longue n'existe pas : abandon

    def __init__(self, fs, baud=1200.0, f_mark=1200.0, f_space=2200.0, emit=None):
        self.fs = float(fs)
        self.baud = float(baud)
        self.f_mark = float(f_mark)
        self.f_space = float(f_space)
        self.emit = emit
        self.sps = self.fs / self.baud
        if self.sps < 3:
            raise ValueError("débit audio trop faible pour %d bauds" % self.baud)
        self.m = max(int(round(self.sps)), 2)             # durée d'un bit, en échantillons : fenêtre des corrélateurs
        self._keep = self.m + 4
        self._n = 0                                       # échantillons déjà reçus
        self._phase = np.zeros(2)                         # phase courante des deux oscillateurs de corrélation
        self._tail = np.zeros((2, self.m), dtype=np.complex128)     # derniers produits, pour la somme glissante
        self._slicers = [_Slicer(g, self.sps, self._keep) for g in self.GAINS]
        self._recent = collections.deque(maxlen=16)       # (trame, instant) : dédoublonnage entre trancheurs
        self.messages = []
        self.stations = {}              # indicatif -> dernière position APRS reçue (lat, lon, symbole, commentaire)
        self.frames = 0                 # trames HDLC valides (FCS ok)
        self.history = collections.deque(maxlen=1500)   # niveaux en dB, pour l'affichage
        self.thr_db = None
        self.synced = False             # une trame vient-elle d'être lue (2 dernières secondes) ?
        self._last_frame_n = None

    # ---------------------------------------------------------------- démodulation
    def process(self, audio):
        if audio is None or len(audio) == 0:
            return []
        x = np.asarray(audio, dtype=np.float64).flatten()
        self.history.extend((20 * np.log10(np.abs(x[::4]) + 1e-12)).tolist())
        n, m = len(x), self.m
        k = np.arange(n)
        power = []
        for i, f in enumerate((self.f_mark, self.f_space)):
            w = 2 * np.pi * f / self.fs
            prod = np.concatenate([self._tail[i], x * np.exp(-1j * (self._phase[i] + w * k))])
            self._phase[i] = (self._phase[i] + w * n) % (2 * np.pi)
            c = np.cumsum(prod)
            power.append(np.abs(c[m:] - c[:-m]))          # force de la note sur le dernier bit, pour chaque échantillon
            self._tail[i] = prod[-m:]
        for s in self._slicers:
            self._slice(s, power[0] - s.gain * power[1])
        self._n += n
        self.synced = self._last_frame_n is not None and self._n - self._last_frame_n < 2 * self.fs
        return []

    def _slice(self, s, fresh):
        """Horloge et lecture des bits d'un trancheur sur les nouveaux échantillons `fresh`."""
        d = np.concatenate([s.d, fresh])
        base = self._n - len(s.d)                         # instant du premier échantillon de d
        end = self._n + len(fresh) - 1                    # instant du dernier
        T, tb = s.sps, s.boundary
        if tb < base:                                     # première fois, ou silence très long
            tb = float(base)
        sign = d > 0
        idx = np.flatnonzero(sign[1:] != sign[:-1])
        idx = idx[idx >= len(s.d) - 1]                    # les changements déjà vus ont déjà servi
        cross = base + idx + d[idx] / (d[idx] - d[idx + 1])           # instants où la note change (interpolés)
        starts, counts = [], []
        for c in cross.tolist():
            nb = int((c - tb) / T + 0.5)                  # bits écoulés depuis la dernière frontière
            if nb <= 0:
                continue                                  # changement trop rapproché : du bruit
            starts.append(tb)
            counts.append(nb)
            tb += nb * T + self.ALPHA * (c - (tb + nb * T))           # l'horloge se rapproche du changement observé
        nb = int((end - tb) / T)                          # bits entiers restants avant la fin du bloc
        if nb > 0:
            starts.append(tb)
            counts.append(nb)
            tb += nb * T
        s.boundary = tb
        s.d = d[-self._keep:]
        if not counts:
            return
        starts, counts = np.asarray(starts), np.asarray(counts)
        seg = np.repeat(np.arange(len(counts)), counts)
        k = np.arange(len(seg)) - np.repeat(np.cumsum(counts) - counts, counts)
        at = starts[seg] + (k + 0.5) * T                  # milieu de chaque bit
        levels = (np.interp(at - base, np.arange(len(d)), d) > 0).astype(np.int8)
        previous = np.concatenate([[s.level], levels[:-1]])
        s.level = int(levels[-1])
        self._hdlc(s, (levels == previous).astype(np.int8).tolist(), at)      # NRZI : même note = 1, changement = 0

    # ----------------------------------------------------------------------- HDLC
    def _hdlc(self, s, bits, at):
        pattern, frame, acc, nacc = s.pattern, s.frame, s.acc, s.nacc
        for i, bit in enumerate(bits):
            pattern = (pattern >> 1) | (bit << 7)
            if pattern == 0x7E:                           # drapeau : fin d'une trame, début de la suivante
                if frame is not None and nacc == 7 and len(frame) >= 17:
                    self._frame(bytes(frame), at[i])
                frame, acc, nacc = bytearray(), 0, 0
            elif pattern & 0xFE == 0xFE:                  # sept 1 de suite : trame annulée (ou bruit)
                frame = None
            elif pattern & 0xFC == 0x7C:                  # un 0 après cinq 1 : bit de bourrage, retiré
                pass
            elif frame is not None:
                acc = (acc >> 1) | (bit << 7)             # octets transmis bit de poids faible d'abord
                nacc += 1
                if nacc == 8:
                    frame.append(acc)
                    acc = nacc = 0
                    if len(frame) > self.MAX_BYTES:
                        frame = None
        s.pattern, s.frame, s.acc, s.nacc = pattern, frame, acc, nacc

    def _frame(self, frame, when):
        if _crc16_raw(frame) != FCS_RESIDUE:
            return
        text = parse_ax25(frame[:-2])
        if not text:
            return
        span = 0.9 * len(frame) * 8 * self.sps            # la même trame ne peut pas être réémise avant sa propre fin
        if any(f == frame and abs(when - t) < span for f, t in self._recent):
            return                                        # déjà trouvée par un autre trancheur
        self._recent.append((frame, when))
        self._last_frame_n = when
        self.frames += 1
        head, _, info = text.partition(":")
        where = aprs_position(info)
        if where is not None:                                 # station APRS avec position : pour la carte
            call = head.split(">")[0]
            self.stations[call] = {"call": call, "lat": where[0], "lon": where[1], "symbol": where[2], "comment": where[3]}
            while len(self.stations) > 500:
                self.stations.pop(next(iter(self.stations)))
        self.messages.append(text)
        del self.messages[:-200]
        if self.emit:
            self.emit(text + "\n")


PacketDecoder = AFSKDecoder             # ancien nom
