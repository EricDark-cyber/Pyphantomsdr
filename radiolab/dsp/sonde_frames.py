"""Trames des radiosondes : Vaisala RS41, Meteomodem M10 et M20, Graw DFM.

Une radiosonde est lâchée sous un ballon, une ou deux fois par jour, par les services météo.  Elle envoie chaque seconde sa
position GPS et ses mesures, en clair, entre 400 et 406 MHz.  Ici, uniquement le contenu des trames ; la réception (recherche
dans la bande, démodulation) est dans radiosonde.py.

Chaque lecteur reçoit des octets (ou des bits) et rend un dictionnaire, ou None si le contrôle est faux :
    type, serial, frame, utc (« HH:MM:SS »), lat, lon, alt, speed (m/s), heading (degrés, vers où elle va), climb (m/s),
    temperature (°C), humidity (%), pressure (hPa), battery (V)
Les RS41 militaires chiffrent leurs mesures : elles sont signalées comme telles, et rien n'est lu.
"""
import math
import struct

import numpy as np

GPS_UTC = 18                                                      # secondes d'avance du temps GPS sur le temps universel


# ------------------------------------------------------------------------------------------------ outils communs
def clock(seconds):
    s = int(seconds) % 86400
    return "%02d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60)


def motion(east, north, up):
    return {"speed": math.hypot(east, north), "heading": math.degrees(math.atan2(east, north)) % 360.0, "climb": up}


def plausible(m):
    """Une position de sonde : sur la Terre, pas au point (0, 0), à une altitude possible."""
    return (abs(m["lat"]) <= 90 and abs(m["lon"]) <= 180 and (abs(m["lat"]) > 0.01 or abs(m["lon"]) > 0.01)
            and -500 < m["alt"] < 60000 and m.get("speed", 0) < 200 and abs(m.get("climb", 0)) < 150)


def thermistor(r, p):
    """Loi de Steinhart et Hart : résistance (ohms) -> °C, ou None."""
    if not r > 0:
        return None
    x = math.log(r)
    t = 1.0 / (p[0] + p[1] * x + p[2] * x * x + p[3] * x ** 3) - 273.15
    return round(t, 1) if -110.0 < t < 60.0 else None


def ecef_to_place(x, y, z):
    """Coordonnées cartésiennes (mètres) -> latitude, longitude, altitude (ellipsoïde WGS 84)."""
    a, f = 6378137.0, 1 / 298.257223563
    b = a * (1 - f)
    e2, ep2 = 1 - (b / a) ** 2, (a / b) ** 2 - 1
    p = math.hypot(x, y)
    if p < 1.0:
        return None
    t = math.atan2(z * a, p * b)
    lat = math.atan2(z + ep2 * b * math.sin(t) ** 3, p - e2 * a * math.cos(t) ** 3)
    alt = p / math.cos(lat) - a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    return math.degrees(lat), math.degrees(math.atan2(y, x)), alt


# ------------------------------------------------------------------------------------------------ Reed-Solomon (255, 231)
_EXP, _LOG = [1] * 512, [0] * 256
for _i in range(1, 512):
    _v = _EXP[_i - 1] << 1
    _EXP[_i] = _v ^ 0x11D if _v & 0x100 else _v
for _i in range(255):
    _LOG[_EXP[_i]] = _i
_POWER = np.array(_EXP[:255], dtype=np.int64)


def _mul(a, b):
    return _EXP[_LOG[a] + _LOG[b]] if a and b else 0


def _syndromes(word):
    at = np.flatnonzero(word)
    logs = np.array(_LOG)[word[at]]
    return [int(np.bitwise_xor.reduce(_POWER[(logs + k * at) % 255])) if len(at) else 0 for k in range(24)]


def rs_correct(word):
    """Mot de 255 octets, le terme de degré 0 d'abord : (mot corrigé, nombre d'erreurs), ou (None, -1)."""
    word = np.array(word, dtype=np.int64)
    s = _syndromes(word)
    if not any(s):
        return word, 0
    # Berlekamp-Massey : polynôme dont les racines disent où sont les erreurs
    c, b, size, shift, last = [1], [1], 0, 1, 1
    for n in range(24):
        d = s[n]
        for i in range(1, size + 1):
            if i < len(c):
                d ^= _mul(c[i], s[n - i])
        if d == 0:
            shift += 1
            continue
        ratio = _EXP[(_LOG[d] - _LOG[last]) % 255]
        new = c + [0] * max(len(b) + shift - len(c), 0)
        for i, v in enumerate(b):
            new[i + shift] ^= _mul(ratio, v)
        if 2 * size <= n:
            b, last, size, shift = c, d, n + 1 - size, 1
        else:
            shift += 1
        c = new
    while c and c[-1] == 0:
        c.pop()
    if size > 12 or len(c) - 1 != size:
        return None, -1
    where = [i for i in range(255) if not _value(c, (255 - i) % 255)]
    if len(where) != size:
        return None, -1
    omega = [0] * 24                                              # Forney : valeur de chaque erreur
    for i in range(24):
        for j in range(min(i, size) + 1):
            omega[i] ^= _mul(c[j], s[i - j])
    slope = [c[i] if i % 2 else 0 for i in range(len(c))][1:]
    for i in where:
        inverse = (255 - i) % 255
        low = _value(slope, inverse)
        if not low:
            return None, -1
        word[i] ^= _mul(_mul(_value(omega, inverse), _EXP[(255 - _LOG[low]) % 255]), _EXP[i])
    return (word, size) if not any(_syndromes(word)) else (None, -1)


def _value(poly, power):
    """Valeur du polynôme en alpha ** power."""
    out = 0
    for i, v in enumerate(poly):
        if v:
            out ^= _EXP[(_LOG[v] + i * power) % 255]
    return out


# ------------------------------------------------------------------------------------------------ Vaisala RS41
RS41_HEAD = bytes.fromhex("10B6CA11229612F8")                     # telle qu'elle est émise, poids faible d'abord
RS41_MASK = bytes.fromhex("96833E51B149089832 05590EF944C626 2160C2EA795D6DA1 5469470CDCE85CF1 F776827F0799A22C 937C3063F5102E61"
                          "D0BCB4B606AAF423 786E3BAEBF7B4CC1")
RS41_SHORT, RS41_LONG = 320, 518


def crc16(data):
    r = 0xFFFF
    for v in data:
        r ^= v << 8
        for _ in range(8):
            r = ((r << 1) ^ 0x1021) & 0xFFFF if r & 0x8000 else (r << 1) & 0xFFFF
    return r


class RS41:
    """Assemble les trames d'une RS41 : la table d'étalonnage arrive par morceaux de 16 octets, un par trame."""

    def __init__(self):
        self.tables = {}                                          # numéro de série -> {morceau: 16 octets}

    def read(self, raw):
        """`raw` : octets reçus, tête comprise (320 ou 518).  Rend un dictionnaire, ou None."""
        data = np.frombuffer(bytes(raw), dtype=np.uint8).astype(np.int64) ^ np.resize(np.frombuffer(RS41_MASK, np.uint8), len(raw))
        size = RS41_LONG if data[0x38] == 0xF0 and len(raw) >= RS41_LONG else RS41_SHORT
        for size in dict.fromkeys((size, RS41_SHORT)):
            frame, fixed = self._correct(data[:size])
            if frame is not None:
                break
        else:
            frame, fixed = bytes(data[:RS41_SHORT].astype(np.uint8)), -1        # trop abîmée : chaque bloc a encore son propre CRC
        blocks = {}
        at = 0x39
        while at + 4 <= len(frame):
            kind, n = frame[at], frame[at + 1]
            if at + 4 + n > len(frame):
                break
            body = frame[at + 2:at + 2 + n]
            if crc16(body) == frame[at + 2 + n] | frame[at + 3 + n] << 8:
                blocks[kind << 8 | n] = body
            at += 4 + n
        head = blocks.get(0x7928)
        if head is None:
            return None
        serial = head[2:10].decode("ascii", "replace")
        if not (serial.isalnum() and serial.isascii()):
            return None
        out = {"type": "RS41", "serial": serial, "frame": head[0] | head[1] << 8, "battery": head[10] / 10.0, "corrected": fixed}
        table = self.tables.setdefault(serial, {})
        if head[23] <= 0x32:
            table[head[23]] = bytes(head[24:40])
        if any(kind >> 8 == 0x80 for kind in blocks):
            out["encrypted"] = True
            return out
        place = None
        if 0x7B15 in blocks:
            body = blocks[0x7B15]
            place = struct.unpack("<3i3h", body[:18])
            out["satellites"] = body[18]
        elif 0x8226 in blocks:
            body = blocks[0x8226]
            place = struct.unpack("<3i3h", body[:18])
            out["utc"] = clock(body[22] * 3600 + body[23] * 60 + body[24])
        if 0x7C1E in blocks:
            out["utc"] = clock(struct.unpack("<I", blocks[0x7C1E][2:6])[0] // 1000 - GPS_UTC)
        if place is not None:
            x, y, z, vx, vy, vz = (v / 100.0 for v in place)
            found = ecef_to_place(x, y, z)
            if found is not None:
                lat, lon = math.radians(found[0]), math.radians(found[1])
                north = -vx * math.sin(lat) * math.cos(lon) - vy * math.sin(lat) * math.sin(lon) + vz * math.cos(lat)
                up = vx * math.cos(lat) * math.cos(lon) + vy * math.cos(lat) * math.sin(lon) + vz * math.sin(lat)
                fix = dict(zip(("lat", "lon", "alt"), found), **motion(-vx * math.sin(lon) + vy * math.cos(lon), north, up))
                if plausible(fix):
                    out.update(fix)
        measures = blocks.get(0x7A2A) or blocks.get(0x7F1B)
        if measures:
            out.update(self._measures(table, measures, out.get("alt")))
        return out

    @staticmethod
    def _correct(data):
        """Deux mots de Reed-Solomon entrelacés, qui protègent tout sauf la tête."""
        half = (len(data) - 56) // 2
        out, total = data.copy(), 0
        for k in (0, 1):
            word = np.zeros(255, dtype=np.int64)
            word[:24] = data[8 + 24 * k:32 + 24 * k]
            word[24:24 + half] = data[56 + k::2][:half]
            word, n = rs_correct(word)
            if word is None or word[24 + half:].any():
                return None, -1
            total += n
            out[56 + k::2] = word[24:24 + half]
        return bytes(out.astype(np.uint8)), total

    @staticmethod
    def _measures(table, body, altitude):
        """Température, humidité et pression, avec l'étalonnage déjà reçu."""
        raw = [body[3 * i] | body[3 * i + 1] << 8 | body[3 * i + 2] << 16 for i in range(min(len(body) // 3, 12))]

        def have(*parts):
            return all(p in table for p in parts)

        def cal(at, n=1):
            data = b"".join(table.get(p, bytes(16)) for p in range(at // 16, (at + 4 * n - 1) // 16 + 1))
            v = struct.unpack("<%df" % n, data[at % 16:at % 16 + 4 * n])
            return v if n > 1 else v[0]

        def platinum(f, f1, f2, co, ct):
            r1, r2 = cal(61), cal(65)
            if f2 == f1 or r2 == r1:
                return None
            r = (f * (r2 - r1) / (f2 - f1) - (f1 * r2 - f2 * r1) / (f2 - f1)) * ct[0]
            t = (co[0] + co[1] * r + co[2] * r * r + ct[1]) * (1.0 + ct[2])
            return t if -120.0 < t < 80.0 else None

        out = {}
        if not have(3, 4, 5, 6) or len(raw) < 9:
            return out
        air = platinum(raw[0], raw[1], raw[2], cal(77, 3), cal(89, 3))
        if air is None:
            return out
        out["temperature"] = round(air, 1)
        pressure = None
        if len(raw) == 12 and have(0x21, *range(0x25, 0x2B)) and table[0x21][15:16] == b"P" and len(body) >= 40 and raw[10] != raw[11] and raw[9] != raw[10]:
            pressure = _rs41_pressure(cal, raw, struct.unpack("<h", body[38:40])[0])
            if pressure is not None and 1.0 < pressure < 1100.0:
                out["pressure"] = round(pressure, 1)
            else:
                pressure = None
        if have(*range(7, 0x14), *range(0x2A, 0x2F)) and raw[4] != raw[5]:
            probe = platinum(raw[6], raw[7], raw[8], cal(293, 3), cal(305, 3))
            if probe is not None:
                if pressure is None and altitude is not None:
                    pressure = 1013.25 * math.exp(-max(altitude, 0.0) / 7300.0)
                out["humidity"] = _rs41_humidity(cal, raw, air, probe, pressure)
        return out


def _rs41_pressure(cal, raw, temperature):
    order = (0, 4, 8, 12, 16, 20, 24, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11)
    k = [0.0] * 25
    for place, value in zip(order, cal(606, 18)):
        k[place] = value
    a, b = k[24] / ((raw[9] - raw[10]) / (raw[11] - raw[10])), temperature * 0.01
    return sum(a ** j * b ** i * k[4 * j + i] for j in range(6) for i in range(4))


def _steam(celsius):
    """Pression de vapeur saturante de l'eau (Hyland et Wexler), en pascals."""
    t = celsius + 273.15
    return math.exp(-5800.2206 / t + 1.3914993 + 6.5459673 * math.log(t) - 4.8640239e-2 * t + 4.1764768e-5 * t * t - 1.4452093e-8 * t ** 3)


def _rs41_humidity(cal, raw, air, probe, pressure):
    c1, c2 = cal(69), cal(73)
    zero, gain = cal(117), cal(121)
    if not zero:
        return None
    cp = ((c1 + (c2 - c1) * (raw[3] - raw[4]) / (raw[5] - raw[4])) / zero - 1.0) * gain
    x = [((probe - 20.0) / 180.0) ** k for k in range(6)]
    if pressure:
        bar = pressure / 1000.0
        by_p, by_t = cal(678, 3), cal(698, 12)
        cp -= sum(by_p[j] * (bar / (1.0 + by_p[j] * bar) - cp ** j / (1.0 + by_p[j])) * sum(by_t[4 * j + k] * x[k] for k in range(4)) for j in range(3))
    grid = cal(125, 42)
    rh = sum(cp ** j * x[k] * grid[6 * j + k] for j in range(7) for k in range(6)) * _steam(probe) / _steam(air)
    return round(min(max(rh, 0.0), 100.0)) if math.isfinite(rh) else None


# ------------------------------------------------------------------------------------------------ Meteomodem M10 et M20
def modem_check(data):
    """Somme de contrôle des M10 et M20 (16 bits)."""
    c = 0
    for v in data:
        v = (v >> 1 | v << 7) & 0xFF
        v ^= v >> 2
        t = c & 0x3F | ((c ^ c >> 2 ^ c >> 4) & 1) << 6 | ((c >> 1 ^ c >> 3 ^ c >> 5) & 1) << 7
        s = c >> 7 & 0xFF
        s ^= s >> 2
        c = (c & 0xFF) << 8 | (v ^ t ^ s) & 0xFF
    return c


NTC = (1.07303516e-03, 2.41296733e-04, 2.26744154e-06, 6.52855181e-08)
NTC_SERIES, NTC_PARALLEL = (12.1e3, 36.5e3, 475.0e3), (math.inf, 330.0e3, 2000.0e3)


def _modem_temperature(value, scale):
    if not 0 < value < 4095 or scale > 2:
        return None
    x = (4095.0 - value) / value - NTC_SERIES[scale] / NTC_PARALLEL[scale]
    return thermistor(NTC_SERIES[scale] / x, NTC) if x > 0 else None


def read_modem(frame):
    """Trame M10 ou M20, à partir de l'octet de longueur."""
    if len(frame) < 2:
        return None
    n, kind = frame[0], frame[1]
    if kind not in (0x9F, 0xAF, 0x20) or not 0x43 <= n <= 0x76 or len(frame) < n + 1:
        return None
    if modem_check(frame[:n - 1]) != frame[n - 1] << 8 | frame[n]:
        return None
    big = lambda at, size, signed=False: int.from_bytes(frame[at:at + size], "big", signed=signed)
    small = lambda at, size: int.from_bytes(frame[at:at + size], "little")
    fixed = True
    if kind == 0x20:
        sn = small(0x12, 3)
        month = sn & 0x7F
        out = {"type": "M20", "serial": "%d%02d-%d-%d%04d" % (month // 12, month % 12 + 1, (sn >> 7 & 7) + 1, sn >> 23, sn >> 10 & 0x1FFF), "frame": frame[0x15]}
        out.update(utc=clock(big(0x0F, 3) - GPS_UTC), lat=big(0x1C, 4, True) / 1e6, lon=big(0x20, 4, True) / 1e6, alt=big(8, 3) / 100.0,
                   **motion(big(0x0B, 2, True) / 100.0, big(0x0D, 2, True) / 100.0, big(0x18, 2, True) / 100.0))
        raw = small(4, 2)
        out["temperature"] = _modem_temperature(raw & 0xFFF, raw >> 12 if raw >> 12 < 3 else 0)
        out["humidity"] = _m20_humidity(frame, small)
        pressure = (small(0x24, 2) << 8 | (frame[0x16] if frame[0x43] >= 7 else 0)) / 4096.0
        out["pressure"] = round(pressure, 1) if 1.0 < pressure < 1100.0 else None
        out["battery"] = round(frame[0x26] * 3.3 / 255, 1)
    else:
        a, b, c = frame[0x5D], frame[0x5F], small(0x60, 2)
        out = {"type": "M10", "serial": "%X%02d-%X-%d%04d" % (b >> 4, b & 0xF, a & 0xF, c >> 13, c & 0x1FFF), "frame": frame[0x62]}
        if kind == 0x9F:
            fixed = frame[0x02] == 0x20 and not frame[0x1D] & 1
            turn = 360.0 / 2 ** 32
            out.update(utc=clock(big(0x0A, 4) // 1000 - frame[0x1F]), lat=big(0x0E, 4, True) * turn, lon=big(0x12, 4, True) * turn, alt=big(0x16, 4, True) / 1000.0,
                       satellites=frame[0x1E], **motion(big(4, 2, True) / 200.0, big(6, 2, True) / 200.0, big(8, 2, True) / 200.0))
        else:                                                     # M10+ : autre récepteur GPS
            t = big(0x15, 3)
            out.update(utc="%02d:%02d:%02d" % (t // 10000 % 100, t // 100 % 100, t % 100), lat=big(4, 4, True) / 1e6, lon=big(8, 4, True) / 1e6, alt=big(0x0C, 3, True) / 100.0,
                       **motion(big(0x0F, 2, True) / 100.0, big(0x11, 2, True) / 100.0, big(0x13, 2, True) / 100.0))
        out["temperature"] = _modem_temperature(small(0x3F, 2) - 0xA000, frame[0x3E])
        out["humidity"] = _m10_humidity(small(0x32, 3), small(0x35, 3), out["temperature"])
        out["battery"] = round(2.709 * small(0x45, 2) * 2.5 / 1023.0, 1)
    if not (fixed and plausible(out)):                            # le GPS n'a pas encore trouvé sa position
        for k in ("lat", "lon", "alt", "speed", "heading", "climb"):
            del out[k]
    return {k: v for k, v in out.items() if v is not None}


def _m10_humidity(reference, count, air):
    if not reference or air is None:
        return None
    rh = (count / reference - 0.8955) / 0.002
    if air < 0:
        rh -= air / 5.5
    if air < -30:
        rh *= 1.0 + (-30.0 - air) / 75.0
    return round(min(max(rh, 0.0), 100.0)) if -20 < rh < 140 else None


def _m20_humidity(frame, small):
    value, cal, ntc = small(2, 2), small(0x2F, 2), small(6, 2)
    if not 0 < value < 48000 or not 0 < ntc < 4095:
        return None
    probe = 1.0 / (1.0 / 298.15 + math.log(22.1e3 * ntc / (4095.0 - ntc) / 2.2e3) / 3650.0) - 273.15
    x = 4.16e9 / ((value + 80000.0) * 6.4e8 / (cal + 80000.0) * (1.0 - 5.8e-4 * (probe - 25.0)))
    rh = 10.087 * x ** 3 - 211.62 * x * x + 1388.2 * x - 2797.0
    return round(min(max(rh, 0.0), 100.0)) if -20 < rh < 120 else None


# ------------------------------------------------------------------------------------------------ Graw DFM
_CODE = {}                                                        # octet reçu -> (quartet, erreurs)
for _n in range(16):
    _d = [_n >> 3 & 1, _n >> 2 & 1, _n >> 1 & 1, _n & 1]
    _w = _n << 4 | (_d[1] ^ _d[2] ^ _d[3]) << 3 | (_d[0] ^ _d[2] ^ _d[3]) << 2 | (_d[0] ^ _d[1] ^ _d[3]) << 1 | _d[0] ^ _d[1] ^ _d[2]
    _CODE[_w] = (_n, 0)
    for _i in range(8):
        _CODE[_w ^ 1 << _i] = (_n, 1)
DFM_NTC = (1.09698417e-03, 2.39564629e-04, 2.48821437e-06, 5.84354921e-08)


class DFM:
    """Assemble les morceaux d'une DFM : une position complète demande une dizaine de paquets successifs."""

    def __init__(self):
        self.parts, self.setup, self.serial, self._half = {}, {}, None, {}
        self.mode, self.count, self.last, self.clock = 2, 0, None, None

    def read(self, bits):
        """`bits` : 264 bits qui suivent la tête.  Rend un dictionnaire quand une position complète est arrivée."""
        blocks, errors = [], 0
        for start, width in ((0, 7), (56, 13), (160, 13)):
            part = np.asarray(bits[start:start + 8 * width], dtype=np.int64).reshape(8, width)
            words = (part.T * (1 << np.arange(7, -1, -1))).sum(axis=1)
            found = [_CODE.get(int(w)) for w in words]
            if width == 7 and None not in found:
                errors = sum(f[1] for f in found)
            blocks.append(None if None in found or sum(f[1] for f in found) > (1 if width == 7 else 3) else [f[0] for f in found])
        if blocks == [None] * 3:
            return None
        self.count += 1
        if blocks[0] is not None:
            self._setup(blocks[0], errors == 0)
        out = None
        for q in blocks[1:]:
            if q is not None and q[12] <= 8:
                out = self._data(q[12], int("".join("%X" % v for v in q[:12]), 16)) or out
        return out

    def _setup(self, q, clean):
        """Canal de mesure (24 bits) ou numéro de série, réparti sur le dernier canal.  `clean` : reçu sans aucune correction."""
        channel, value = q[0], int("".join("%X" % v for v in q[1:]), 16)
        if channel >= 6 and q[1] in (0xC, 0x0) and q[6] < 2 and value & 0xFFFFF:
            self._half[channel, q[6]] = (value >> 4 & 0xFFFF, clean)
            if (channel, 0) in self._half and (channel, 1) in self._half:
                high, low = self._half.pop((channel, 0)), self._half.pop((channel, 1))
                serial = high[0] << 16 | low[0]
                if channel >= 0xA and serial and (serial == self._half.get("last") or high[1] and low[1]):   # reçu parfait, ou deux fois de suite
                    self.serial = (channel, "%d" % serial)
                self._half["last"] = serial
        elif channel == 6 and all(v <= 9 for v in q[1:]) and value > 0xFFFF:              # DFM-06 : six chiffres
            if self._half.get("old") == value:
                self.serial = (channel, "%06X" % value)
            self._half["old"] = value
        if channel <= 8:
            self.setup[channel] = ((value & 0xFFFFF) / float(1 << (value >> 20)), self.count)

    def _new(self):
        """Les DFM-17 ont repris le canal des DFM-09, avec des numéros à partir de 23 millions."""
        return self.serial[0] == 0xA and int(self.serial[1]) >= 23_000_000

    def _temperature(self):
        kind = self.serial[0] if self.serial else 0
        pick = (1, 5, 6) if kind == 0xD or (kind == 0xC and self.setup.get(6, (1e9,))[0] < 220e3) else (0, 3, 4)
        if kind < 0xA or any(k not in self.setup or self.count - self.setup[k][1] > 40 for k in pick):
            return None
        f, low, high = (self.setup[k][0] for k in pick)
        reference = 332e3 if kind in (0xB, 0xD) or (kind == 0xC and pick[0] == 0) or self._new() else 220e3
        return thermistor((f - low) / high * reference, DFM_NTC) if high > 0 else None

    def _data(self, part, value):
        """Paquet de 48 bits.  Les champs changent de place selon le mode, donné par le paquet 0."""
        if part == 0:
            mode = value >> 24 & 0xFF
            self.mode = mode if mode in (3, 4) else 2
            self.parts = {}
        self.parts[part] = (value, self.count)
        if part == 8 and 1 in self.parts and self.mode == 2:      # heure et minute ici, secondes dans le paquet 1
            self.clock = ((value >> 22 & 31) * 3600 + (value >> 16 & 63) * 60 + (self.parts[1][0] & 0xFFFF) / 1000.0, self.count)
        need = (2, 3, 4) if self.mode == 2 else (0, 1, 2, 3)
        if part != need[-1] or any(p not in self.parts for p in need):
            return None
        wide = lambda p: self.parts[p][0] >> 16
        sign = lambda v, n: v - (1 << n) if v >> n - 1 else v
        tail = lambda p: self.parts[p][0] & 0xFFFF
        if self.mode == 2:
            lat, lon, alt, speed, heading, climb = wide(2), wide(3), wide(4), tail(2), tail(3), tail(4)
        else:
            lat, lon, alt, speed, heading, climb = wide(1), wide(2), wide(3), tail(0), tail(1), tail(2)
        m = {"type": "DFM", "lat": sign(lat, 32) / 1e7, "lon": sign(lon, 32) / 1e7, "alt": sign(alt, 32) / 100.0,
             "speed": speed / 100.0, "heading": heading / 100.0, "climb": sign(climb, 16) / 100.0}
        # pas de somme de contrôle dans une DFM : on ne croit une position que si la précédente la confirme
        old, self.last = self.last, (m, self.count)
        near = old is not None and self.count - old[1] < 60 and abs(m["lat"] - old[0]["lat"]) < 0.02 and abs(m["lon"] - old[0]["lon"]) < 0.03 and abs(m["alt"] - old[0]["alt"]) < 800
        if not plausible(m) or not near or not 0 <= m["heading"] <= 360 or self.serial is None:
            return None
        names = {6: "DFM-06", 0xA: "DFM-09", 0xB: "DFM-17", 0xC: "DFM-09P / 17", 0xD: "DFM-17P"}
        m["type"] = "DFM-17" if self._new() else names.get(self.serial[0], "DFM")
        m["serial"] = self.serial[1]
        t = self._temperature()
        if t is not None:
            m["temperature"] = t
        if self.clock is not None:
            m["utc"] = clock(round(self.clock[0] + (self.count - self.clock[1]) * 0.224))
        return m
