"""Capteurs météo sans fil en 433,92 MHz : thermomètres, hygromètres, pluviomètres, anémomètres.

Ces capteurs envoient leurs mesures en clair, toutes les 30 à 60 secondes, en allumant et coupant une porteuse.
Un bit est codé par la durée de l'impulsion, par la durée du silence qui la suit, ou par le sens d'une transition.

    signal -> amplitude -> durées des impulsions et des silences -> bits -> champs

    SensorListener(fs, centre_hz, emit)     écoute la bande entière, dans un fil à part (interface)
    read_pulses(durées)                     lit une émission : liste de mesures (dictionnaires)
    format_sensor(mesure)                   une ligne de texte

RIEN N'EST AFFICHÉ SANS PREUVE : somme de contrôle juste, ou, pour les modèles qui n'en ont pas, le même message reçu
au moins trois fois de suite.  Les valeurs doivent aussi être plausibles.

SEULS LES CAPTEURS MÉTÉO sont lus.  Alarmes, télécommandes, clés de voiture, détecteurs d'ouverture ou de pression des
pneus partagent cette bande : ils ne sont ni reconnus, ni signalés.
"""
import collections
import time

import numpy as np

from .channels import ChannelBank
from .filters import PolyDDC

CENTER_HZ = 433_920_000.0
HALF_BAND = 200e3                                                 # les capteurs dérivent facilement de 50 kHz
TICK_US = 16.0                                                    # résolution des durées


# ------------------------------------------------------------------------------------------------ sommes de contrôle
def crc8(data, poly=0x31, start=0x00):
    for b in data:
        start ^= b
        for _ in range(8):
            start = ((start << 1) ^ poly) & 0xFF if start & 0x80 else (start << 1) & 0xFF
    return start


def crc4(data, poly):
    """CRC de quatre bits sur des octets."""
    r = 0
    for b in data:
        r ^= b
        for _ in range(8):
            r = ((r << 1) ^ (poly << 4)) & 0xFF if r & 0x80 else (r << 1) & 0xFF
    return r >> 4


def digest(data, poly, key):
    """Somme pondérée par un registre à décalage, du dernier octet au premier (LaCrosse, TFA)."""
    out = 0
    for b in reversed(data):
        for i in range(8):
            if b >> i & 1:
                out ^= key
            key = ((key << 1) ^ poly) & 0xFF if key & 0x80 else (key << 1) & 0xFF
    return out


def nibble_sum(bits):
    return sum(number(bits[i:i + 4]) for i in range(0, len(bits) - 3, 4))


def number(bits):
    """Suite de bits -> entier, poids fort d'abord."""
    return int(bits, 2) if bits else 0


def signed(bits):
    v = number(bits)
    return v - (1 << len(bits)) if bits[0] == "1" else v


def octets(bits):
    return [number(bits[i:i + 8]) for i in range(0, len(bits) - 7, 8)]


def _repeated(rows, length, times, spare=1):
    """Lignes de `length` bits (ou `spare` de plus, bit de fin) reçues au moins `times` fois.  Deux capteurs peuvent se suivre."""
    count = collections.Counter(r[:length] for r in rows if length <= len(r) <= length + spare)
    return [r for r, n in count.most_common() if n >= times and "1" in r and "0" in r]


# ------------------------------------------------------------------------------------------------ durées -> bits
def by_gap(pulses, short, long, widest=1000, tolerance=0.3):
    """Impulsions identiques ; le silence qui suit est court (0) ou long (1).  Tout autre silence termine la ligne."""
    rows, row = [], ""
    for width, gap in pulses:
        if not 150 < width < widest:
            rows, row = rows + [row], ""
        elif abs(gap - short) < tolerance * short:
            row += "0"
        elif abs(gap - long) < tolerance * long:
            row += "1"
        else:
            rows, row = rows + [row], ""
    return [r for r in rows + [row] if r]


def by_width(pulses, low, middle, high, limit, whole=False):
    """Impulsion courte (1, plus de `low`) ou longue (0, moins de `high`) ; un silence de plus de `limit` termine la ligne.

    `middle` n'est qu'un point de départ : le partage est refait à mi-chemin des deux durées vraiment reçues.
    `whole` : une ligne interrompue par une impulsion anormale est jetée (un message tronqué ressemble parfois à un autre).
    """
    widths = np.array([w for w, _ in pulses if low < w < high])
    if len(widths) < 16:
        return []
    for _ in range(3):
        above = widths > middle
        if above.all() or not above.any():
            break
        middle = 0.5 * (np.median(widths[above]) + np.median(widths[~above]))
    rows, row = [], ""
    for width, gap in pulses:
        if not low < width < high:
            rows, row = rows if whole else rows + [row], ""
            continue
        row += "1" if width <= middle else "0"
        if gap > limit:
            rows, row = rows + [row], ""
    return [r for r in rows + [row] if r]


def levels(pulses, half, limit):
    """Durées -> niveaux (« 1 » porteuse, « 0 » silence), un par demi-bit ; une ligne par groupe d'impulsions."""
    rows, row = [], ""
    for width, gap in pulses:
        n = int(round((width + 0.18 * half) / half))              # les récepteurs raccourcissent un peu les impulsions
        if n < 1 or n > 3:
            rows, row = rows + [row], ""
            continue
        row += "1" * n
        if gap > limit:
            rows, row = rows + [row], ""
        else:
            row += "0" * max(int(round((gap - 0.18 * half) / half)), 1)
    return [r for r in rows + [row] if r]


# ------------------------------------------------------------------------------------------------ modèles
def _climate(model, ident, channel=None, battery=None, temperature=None, humidity=None, **more):
    out = {"model": model, "id": ident, "channel": channel, "battery_ok": battery, "temperature": temperature, "humidity": humidity}
    out.update(more)
    if temperature is not None and not -45.0 <= temperature <= 75.0:
        return None
    if humidity is not None and not 0 <= humidity <= 100:
        return None
    return {k: v for k, v in out.items() if v is not None}


def nexus_family(rows):
    """Silences de 1 et 2 ms : Rubicson (contrôle CRC) ; Nexus, Auriol, Bresser (aucun contrôle : trois messages identiques)."""
    out = []
    for row in _repeated(rows, 52, 3):
        ident, humidity = number(row[:8]), number(row[28:36])
        if row[24:28] != "1111" or not 1 <= humidity <= 100:
            continue
        temperature = signed(row[12:24]) / 10.0
        if not number(row[36:]) and row[8:10] != "00" and row[10] == "0":
            out.append(_climate("Bresser 3CH", ident, number(row[9] + row[8]), row[11] == "0", temperature, humidity))
        elif row[9] == "0":
            out.append(_climate("Auriol 4-LD6654", ident, number(row[10:12]) + 1, row[8] == "1", temperature, humidity, rain=round(number(row[36:52]) * 1.16, 1)))
    if out:
        return out
    for row in _repeated(rows, 36, 3):
        ident, channel, battery, temperature = number(row[:8]), number(row[10:12]) + 1, row[8] == "1", signed(row[12:24]) / 10.0
        humidity = number(row[28:36])
        if row[24:28] == "1111":
            if crc8(octets(row[:24]) + [0xF0], 0x31, 0x6C) == humidity:
                out.append(_climate("Rubicson", ident, channel, battery, temperature))
            else:
                out.append(_climate("Nexus", ident, channel, battery, temperature, humidity or None))
        elif row[24:28] == "1010" and 1 <= humidity:
            out.append(_climate("Auriol AFW 2 A1", ident, channel, battery, temperature, humidity))
    return out


def prologue_family(rows):
    """Silences de 2 et 4 ms : Alecto et TFA Twin Plus (somme de contrôle), Prologue (aucune : quatre messages identiques)."""
    out = _alecto(rows) or _long_rows(rows)
    if out:
        return out
    for row in _repeated(rows, 36, 2):
        back = [r[::-1] for r in (row[0:8], row[8:16], row[16:24], row[24:32])]
        total = sum(number(b[:4]) + number(b[4:]) for b in back) & 0xF
        if total == number(row[32:36][::-1]) and row[31] == "1" and row[21:24] in ("000", "111"):
            raw = number(row[12:21][::-1])
            found = _climate("TFA Twin Plus", number(row[7] + row[6] + row[3::-1]), number(row[4:6]), row[8] == "0",
                             (raw - 512 if row[21] == "1" else raw) / 10.0, number(row[24:31][::-1]) - 28)
            if found:
                return [found]
    for row in _repeated(rows, 36, 4):
        if row[:4] in ("1001", "0101"):
            humidity = number(row[28:36])
            out.append(_climate("Prologue", number(row[4:12]), number(row[14:16]) + 1, None, signed(row[16:28]) / 10.0,
                                None if humidity == 0xCC else humidity))
    return out


def _long_rows(rows):
    """Lignes de 40 et 42 bits : inFactory, Auriol AHFL et AFT 77 A1, Kedsum ; 28 bits : thermomètre de piscine TFA."""
    for row in dict.fromkeys(r for r in rows if 40 <= len(r) <= 43 and "1" in r):
        times = rows.count(row)
        b = octets(row[:40])
        if (b[1] >> 4) == crc4([b[0], (b[1] & 0xF) | (b[4] & 0xF) << 4, b[2], b[3]], 0x3) ^ (b[4] >> 4) and b[4] & 3 and times >= 3:
            tens, unit = b[3] & 0xF, b[4] >> 4
            if unit <= 9 and 10 <= tens * 10 + unit <= 100:
                return [_climate("inFactory", b[0], b[4] & 3, not b[1] & 4, round(((b[2] << 4 | b[3] >> 4) / 10.0 - 122.0) / 1.8, 1), tens * 10 + unit)]
        if len(row) >= 42 and times >= 2:
            if nibble_sum(row[:36]) & 0x3F == number(row[36:42]):
                ahfl = row[31:36] == "00100"
                return [_climate("Auriol AHFL" if ahfl else "Auriol AFT 77 A1", b[0], number(row[10:12]) + 1, row[8] == "1" if ahfl else row[35] == "0",
                                 signed(row[12:24]) / 10.0, number(row[24:31]))]
            c = octets(row[2:42])
            if row[:2] == "00" and any(c) and crc4(c[:4], 0x3) ^ (c[4] >> 4) == c[4] & 0xF:
                raw = (c[2] & 0xF) << 8 | c[2] & 0xF0 | c[1] & 0xF
                return [_climate("Kedsum", c[0], (c[1] >> 4 & 3) + 1, None, round((raw / 10.0 - 122.0) / 1.8, 1), (c[3] & 0xF) << 4 | c[3] >> 4)]
    for row in _repeated(rows, 28, 5, 0):
        if (nibble_sum(row[4:28]) - 1) & 0xF == number(row[:4]):
            return [_climate("TFA piscine", number(row[4:12]), number(row[24:26]), None, signed(row[12:24]) / 10.0)]
    return []


def tfa_303211(rows):
    """74 bits : quatre octets, leurs contraires, puis une somme de contrôle."""
    for row in rows:
        if len(row) == 74:
            b = octets(row[2:])
            back = [v ^ 0xFF for v in b[4:8]]
            b[0] = b[0] & 0x7F | back[0] & 0x80
            x, y = sum((v & 0xF) + (v >> 4) for v in b[:4]), sum((v & 5) + (v >> 4 & 5) for v in b[:4])
            if b[:4] == back and b[8] == (~x & 0xF) << 4 | ~y & 0xF and max(b[2] & 0xF, b[3] >> 4, b[3] & 0xF) <= 9:
                t = (b[2] & 0xF) * 10 + (b[3] >> 4) + (b[3] & 0xF) / 10.0
                return [_climate("TFA 30.3211", (b[1] & 7) << 4 | b[2] >> 4, b[1] >> 4 & 3, None, -t if b[1] & 8 else t,
                                 (b[0] >> 4) * 10 + (b[0] & 0xF) if b[0] >> 4 <= 9 and b[0] & 0xF <= 9 else None)]
    return []


def _alecto(rows):
    """Température et humidité, pluie, vent.  Quartets émis à l'envers ; le dernier est la somme de contrôle."""
    good = collections.Counter()
    for r in rows:
        if len(r) != 36:
            continue
        quads = [number(r[i:i + 4][::-1]) for i in range(0, 36, 4)]
        kind, rain = r[9:11], r[12:16] == "1100"
        if kind == "11" and rain:
            check = (7 + sum(quads[:8])) & 0xF
        else:
            check = (0xF - sum(quads[:8])) & 0xF
        if check == quads[8] and any(quads[:8]):
            good[r] += 1
    out = []
    wind = {}
    for r, n in good.items():
        if n < 2:
            continue
        ident, channel, battery = number(r[:8][::-1]), number(r[4:6]), r[8] == "0"
        value = lambda a, b: number(r[a:b][::-1])
        if r[9:11] != "11":
            humidity = value(24, 28) + 10 * value(28, 32)
            if value(24, 28) > 9 or value(28, 32) > 9:
                continue
            found = _climate("Alecto", ident, channel, battery, signed(r[12:24][::-1]) / 10.0, humidity)
            if found and n >= 3:
                out.append(found)
        elif r[12:16] == "1100":
            out.append(_climate("Alecto pluie", ident, channel, battery, rain=value(16, 32) * 0.25))
        elif r[12:24] == "100000000000":
            wind.update(ident=ident, channel=channel, battery=battery, speed=value(24, 32) * 0.2)
        elif r[12:15] == "111":
            wind.update(ident=ident, channel=channel, battery=battery, gust=value(24, 32) * 0.2, direction=value(15, 24))
    if "speed" in wind and "gust" in wind and wind["direction"] <= 360:
        out.append(_climate("Alecto vent", wind["ident"], wind["channel"], wind["battery"], wind=wind["speed"], gust=wind["gust"], direction=wind["direction"]))
    return out


def short_pulses(rows):
    """Impulsions de 0,2 à 0,6 ms, la longue valant 1 : Bresser 3CH, LaCrosse TX141, Auriol HG02832, pluviomètre TFA Drop."""
    rows = [r.translate(str.maketrans("01", "10")) for r in rows]
    for row in dict.fromkeys(rows):
        n, times, b = len(row), rows.count(row), octets(row)
        if n < 33 or not any(b[:4]):
            continue
        if n in (40, 41):
            low = signed(row[12:24])
            if digest(b[:4], 0x31, 0xF4) == b[4] and b[0] and 1 <= b[3] <= 100:
                return [_climate("LaCrosse TX141TH", b[0], number(row[10:12]) + 1, row[8] == "0", round(number(row[12:24]) / 10.0 - 50.0, 1), b[3])]
            if _rolled(b[:4]) ^ 0x2D == b[4] and (20 <= b[1] <= 95 or b[1] in (10, 110)) and (b[0] or b[2]):
                return [_climate("GT-WT-03", b[0], number(row[18:20]) + 1, row[16] == "0", signed(row[20:32]) / 10.0, {10: None, 110: None}.get(b[1], b[1]))]
            if crc8([b[0] ^ b[1] ^ b[2] ^ b[3]], 0x31, 0x53) == b[4] and 1 <= b[1] <= 100:
                return [_climate("Auriol HG02832", b[0], number(row[18:20]) + 1, row[16] == "0", signed(row[20:32]) / 10.0, b[1])]
            if times >= 2 and sum(b[:4]) & 0xFF == b[4] and low:
                return [_climate("Bresser 3CH", b[0], number(row[10:12]), row[8] == "0", round((number(row[12:24]) / 10.0 - 122.0) / 1.8, 1), b[3])]
        if n in (33, 37) and times >= 3 and (sum(b[:3]) + 0x56 - b[3]) % 255 == 0 and b[0]:
            return [_climate("LaCrosse TX141", b[0], number(row[10:12]) + 1, row[8] == "1", round(number(row[12:24]) / 10.0 - 50.0, 1))]
        if n in (64, 65) and row[:5] == "00001" and crc8(b[:8]) == 0:
            kind, first, second = number(row[28:32]), number(row[32:44]), number(row[44:56])
            ident, channel, battery = number(row[5:24]), number(row[26:28]) + 1, row[24] == "0"
            if kind == 1:
                return [_climate("LaCrosse TX141W", ident, channel, battery, round(first / 10.0 - 50.0, 1), second)]
            if kind == 2 and second <= 360:
                return [_climate("LaCrosse TX141W vent", ident, channel, battery, wind=round(first / 36.0, 1), direction=second)]
        if 64 <= n <= 70 and row[:4] == "0011" and b[5] == 0xAA and digest(b[:7], 0x31, 0xF4) == b[7]:
            tips = ((b[6] << 8 | b[4]) + 10) & 0xFFFF
            return [_climate("TFA Drop", number(row[4:24]), None, row[24] == "0", rain=round(tips * 0.254, 1))]
    return []


def _rolled(data):
    out = 0
    for b in data:
        key = 0x3100
        for i in range(7, -1, -1):
            if b >> i & 1:
                out ^= key & 0xFF
            key >>= 1
    return out


def auriol_aft77b2(rows):
    """68 bits : température en décimal, somme d'octets."""
    for row in rows:
        if len(row) == 68 and row[:8] == "10100101":
            b, q = octets(row[4:]), [number(row[i:i + 4]) for i in range(0, 68, 4)]
            if sum(b[:6]) & 0xFF == b[6] and max(q[8:11]) <= 9:
                t = q[8] * 10 + q[9] + q[10] / 10.0
                return [_climate("Auriol AFT 77 B2", b[1], temperature=-t if q[7] & 8 else t)]
    return []


COMPASS = 22.5


def fine_offset(rows):
    """Tête de sept ou huit « 1 », puis des octets protégés par un CRC : thermomètres WH2, stations WH1080 et WH1050, pluviomètre WH0530."""
    for r in rows:
        body = r.lstrip("1")
        if len(r) - len(body) >= 7:
            found = _fine_offset(body, len(r) - len(body)) or _fine_offset("1" + body)
            if found:
                return [found]
    return []


def _fine_offset(row, ones=8):
    n, b = len(row), octets(row)
    if len(b) < 5:
        return None
    ident, low = number(row[4:12]), row[12] == "1"
    offset40 = number(row[14:24]) / 10.0 - 40.0
    if 40 <= n <= 49 and b[0] >> 4 == 4 and crc8(b[:4]) == b[4]:
        if len(b) == 6 and sum(b[:5]) & 0xFF != b[5]:
            return None
        if len(b) == 6 and b[3] == 0xFF:            # modèle sans hygromètre : décalage de 40 °C
            return _climate("Fine Offset", ident, None, not low, round(number(row[13:24]) / 10.0 - 40.0, 1))
        value = number(row[13:24]) / 10.0
        if ones == 7 and len(b) == 5 and not low and 0.0 <= value <= 100.0:      # WH5 : décalage de 40 °C, et un bit de tête de moins
            return _climate("Fine Offset WH5", ident, None, None, round(value - 40.0, 1), b[3])
        return _climate("Fine Offset", ident, None, None, -value if low else value, None if b[3] == 0xFF else b[3])
    if n in (64, 65, 88, 89) and b[0] >> 4 == 3 and crc8(b[:6]) == b[6] and sum(b[:7]) & 0xFF == b[7]:
        return _climate("Fine Offset pluie", ident, None, not low, round(offset40, 1), rain=round((b[4] << 8 | b[3]) * 0.3, 1))
    if 56 <= n <= 57 and b[0] >> 4 == 3 and b[5] == 0xFF and crc8(b[:6]) == b[6]:
        return _climate("Alecto WS-1200", ident, None, not low, round(offset40, 1), rain=round((b[4] << 8 | b[3]) * 0.3, 1))
    if 72 <= n <= 73 and b[0] >> 4 == 5 and crc8(b[:8]) == b[8]:
        return _climate("Station WH1050", ident, None, row[13] == "0", round(offset40, 1), b[3],
                        wind=round(b[4] * 0.34, 1), gust=round(b[5] * 0.34, 1), rain=round((b[6] << 8 | b[7]) * 0.3, 1))
    if 80 <= n <= 81 and b[0] >> 4 == 0xA and crc8(b[:9]) == b[9]:
        return _climate("Station WH1080", ident, None, b[8] >> 4 != 1, round(offset40, 1), b[3], wind=round(b[4] * 0.34, 1),
                        gust=round(b[5] * 0.34, 1), direction=(b[8] & 0xF) * COMPASS, rain=round(((b[6] & 0xF) << 8 | b[7]) * 0.3, 1))
    return None


def lacrosse_tx(rows):
    """44 bits en 11 quartets : 0, 10, type, adresse, valeur en décimal, valeur répétée, somme de contrôle."""
    for r in rows:
        at = r.find("00001010")
        if at < 0 or len(r) - at < 44:
            continue
        r = r[at:at + 44]
        q = [number(r[i:i + 4]) for i in range(0, 44, 4)]
        if sum(q[:10]) & 0xF != q[10] or q[5:7] != q[8:10] or (r[19:32].count("1") & 1):
            continue
        ident, value = number(r[12:19]), q[5] * 10 + q[6] + q[7] / 10.0
        if q[2] == 0 and max(q[5:8]) <= 9:
            return [_climate("LaCrosse TX", ident, temperature=round(value - 50.0, 1))]
        if q[2] == 0xE and max(q[5:8]) <= 9:
            return [_climate("LaCrosse TX", ident, humidity=int(value))]
    return []


def oregon(rows):
    """Oregon Scientific 2.1 et 3 : code Manchester, quartets émis à l'envers, somme des quartets."""
    for r in rows:
        for shift in (0, 1):
            pairs = [r[i:i + 2] for i in range(shift, len(r) - 1, 2)]
            bits = "".join("1" if p == "10" else "0" if p == "01" else "x" for p in pairs)
            for flip in (False, True):
                line = bits.translate(str.maketrans("01", "10")) if flip else bits
                # version 2.1 : chaque bit est suivi de son contraire
                for version, data in ((3, line), (2, line[0::2] if _opposed(line, 0) else line[1::2] if _opposed(line, 1) else "")):
                    at = data.find("11111111" + "0101" if version == 3 else "1111" + "0101")
                    if at < 0:
                        continue
                    found = _oregon_fields(data[at + (12 if version == 3 else 8):], version)
                    if found:
                        return [found]
    return []


def _opposed(line, start):
    pairs = [line[i:i + 2] for i in range(start, min(len(line) - 1, start + 48), 2)]
    return len(pairs) >= 16 and sum(p in ("01", "10") for p in pairs) >= len(pairs) - 2


def _oregon_fields(data, version):
    data = data.split("x")[0]
    q = [number(data[i:i + 4][::-1]) for i in range(0, len(data) - 3, 4)]
    if len(q) < 14:
        return None
    ident = "%X%X%X%X" % tuple(q[:4])

    def checked(n):
        return len(q) >= n + 2 and sum(q[:n]) & 0xFF == q[n] | q[n + 1] << 4

    channel, code, battery = q[4], q[5] | q[6] << 4, not q[7] & 4
    channel2 = {1: 1, 2: 2, 4: 3}.get(channel, channel)           # version 2.1 : un bit par canal
    decimal = lambda *k: all(q[i] <= 9 for i in k)

    def temperature(at):
        return (-1 if q[at + 3] & 8 else 1) * (q[at + 2] * 10 + q[at + 1] + q[at] / 10.0 + (q[at + 3] & 7) * 100)

    if (ident in ("1D20", "1D30", "F824", "F8B4", "F024", "CC23") or ident[1:] == "CC3") and checked(15) and decimal(8, 9, 10, 12, 13):
        names = {"1D20": "THGR122N", "1D30": "THGR968"}
        return _climate("Oregon " + names.get(ident, "THGR810" if version == 3 else "THGR328N"), code, channel2 if version == 2 else channel, battery, temperature(8), q[13] * 10 + q[12])
    if (ident in ("EC40", "C844", "CC43") or ident[1:] == "CD3") and checked(12) and decimal(8, 9, 10):
        return _climate("Oregon THN132N" if ident == "EC40" else "Oregon thermomètre", code, channel2 if version == 2 else channel, battery, temperature(8))
    if ident in ("1984", "1994") and checked(17) and decimal(11, 12, 13, 14, 15, 16):
        return _climate("Oregon WGR800", code, channel, battery, wind=round(q[16] * 10 + q[15] + q[14] / 10.0, 1), gust=round(q[13] * 10 + q[12] + q[11] / 10.0, 1), direction=q[8] * COMPASS)
    if ident in ("EC70", "D874") and checked(12 if ident == "EC70" else 13) and decimal(8, 9):
        return _climate("Oregon UV", code, None if version == 2 else channel, battery, uv=q[9] * 10 + q[8])
    if ident == "3D00" and checked(17) and decimal(8, 9, 10, 11, 12, 13, 14, 15, 16):
        return _climate("Oregon WGR968", code, channel, battery, wind=round(q[16] * 10 + q[15] + q[14] / 10.0, 1), gust=round(q[13] * 10 + q[12] + q[11] / 10.0, 1), direction=q[8] + 10 * q[9] + 100 * q[10])
    if ident in ("2914", "2D14") and checked(18) and decimal(*range(8, 18)):
        inches = q[17] * 100 + q[16] * 10 + q[15] + q[14] / 10.0 + q[13] / 100.0 + q[12] / 1000.0
        return _climate("Oregon PCR800", code, channel, battery, rain=round(inches * 25.4, 1))
    if ident in ("5D50", "5D60", "5D53") and checked(19) and decimal(8, 9, 10, 12, 13):
        pressure = (q[16] << 4 | q[15]) + (795 if ident == "5D60" else 856)
        return _climate("Oregon baromètre", code, channel2, battery, temperature(8), q[13] * 10 + q[12], pressure=pressure)
    return None


def hideki(rows):
    """Hideki, Cresta, TFA, Bresser 5CH : une transition à chaque bit, une parité par octet, un XOR et un CRC."""
    for r in rows:
        for start in (0, 1):
            bits = "".join("1" if r[i] == r[i + 1] else "0" for i in range(start, len(r) - 1, 2))
            for line in (bits, bits.translate(str.maketrans("01", "10"))):
                at = line.find("111110010")                       # octet de tête 0x9F et sa parité, tels qu'ils sont émis
                while at >= 0:
                    found = _hideki_fields(line[at:])
                    if found:
                        return [found]
                    at = line.find("111110010", at + 1)
    return []


def _hideki_fields(line):
    raw = []
    for i in range(0, len(line) - 7, 9):
        if len(line) > i + 8 and line[i:i + 8].count("1") % 2 != int(line[i + 8]):
            break
        raw.append(number(line[i:i + 8]))
    b = [number("{:08b}".format(v)[::-1]) for v in raw]
    for size, kind in ((14, "vent"), (10, "climat"), (9, "pluie"), (8, "température")):
        x = 0
        for v in b[1:size - 1]:
            x ^= v
        # la fin d'un message de vent manque parfois : le XOR et les parités suffisent alors
        if len(b) < size - 1 or x or (len(b) >= size and crc8(raw[1:size - 1], 0x07) != raw[size - 1]) or (len(b) < size and size < 14):
            continue
        channel, code = b[1] >> 5, b[1] & 0x0F
        channel = channel - 1 if channel >= 5 else channel
        value = lambda lo, hi: (b[hi] & 0xF) * 10 + (b[lo] >> 4) + (b[lo] & 0xF) / 10.0
        if kind == "pluie":
            return _climate("Hideki pluie", code, channel, bool(b[2] & 0x40), rain=round((b[5] << 8 | b[4]) * 0.7, 1))
        battery, t = bool(b[5] & 0x40), round(value(4, 5) * (1 if b[5] & 0x80 else -1), 1)
        if kind != "vent":
            return _climate("Hideki", code, channel, battery, t, (b[6] >> 4) * 10 + (b[6] & 0xF) if kind == "climat" else None)
        speed = (b[9] & 0xF) * 10 + (b[8] >> 4) + (b[8] & 0xF) / 10.0
        gust = (b[10] >> 4) * 10 + (b[10] & 0xF) + (b[9] >> 4) / 10.0
        turn = (0, 15, 13, 14, 9, 10, 12, 11, 1, 2, 4, 3, 8, 7, 5, 6)
        return _climate("Hideki vent", code, channel, battery, t, wind=round(speed * 0.44704, 1), gust=round(gust * 0.44704, 1), direction=turn[b[11] >> 4] * COMPASS)
    return None


def read_pulses(pulses):
    """Durées (impulsion, silence) en microsecondes d'une émission -> mesures lues."""
    if len(pulses) < 24:
        return []
    for slicer, args, model in (
            (by_gap, (1000, 2000), nexus_family), (by_gap, (2000, 4000), prologue_family), (by_gap, (500, 940), auriol_aft77b2),
            (by_gap, (1950, 3900, 5000), tfa_303211),
            (by_width, (300, 1000, 1900, 2500, True), fine_offset), (by_width, (100, 335, 690, 700), short_pulses),
            (by_width, (350, 950, 1700, 3000), lacrosse_tx), (levels, (488, 1900), oregon), (levels, (520, 1900), hideki)):
        rows = slicer(pulses, *args)
        found = [f for f in model(rows) if f] if rows else []
        if found:
            return found
    return []


# ------------------------------------------------------------------------------------------------ amplitude -> durées
def pulses_of(level, tick=TICK_US):
    """Amplitude d'une émission -> durées (impulsion, silence) en microsecondes."""
    top, floor = np.percentile(level, 98), np.percentile(level, 5)
    for _ in range(3):                                            # niveaux typiques de la porteuse et du silence
        high = level > 0.5 * (top + floor)
        if high.all() or not high.any():
            return []
        top, floor = np.median(level[high]), np.median(level[~high])
    high = level > 0.5 * (top + floor)
    edges = np.flatnonzero(np.diff(high.astype(np.int8)))
    if len(edges) < 2:
        return []
    # instant exact du passage, entre deux points
    middle = floor + 0.5 * (top - floor)
    at = edges + (middle - level[edges]) / (level[edges + 1] - level[edges] + 1e-30)
    if not high[edges[0] + 1]:
        at = at[1:]
    if len(at) % 2:
        at = np.append(at, len(level))
    width = (at[1::2] - at[0::2]) * tick
    gap = np.append((at[2::2] - at[1:-1:2]) * tick, 1e5)
    # parasites et trous plus courts que 100 microsecondes : recousus
    out = []
    for w, g in zip(width, gap):
        if out and out[-1][1] < 100.0:
            out[-1] = (out[-1][0] + out[-1][1] + w, g)
        elif w < 60.0 and out:
            out[-1] = (out[-1][0], out[-1][1] + w + g)
        else:
            out.append((float(w), float(g)))
    return out


# ------------------------------------------------------------------------------------------------ écoute de la bande
def _average(x, n):
    """Moyenne glissante sur `n` points."""
    if n < 2:
        return x
    c = np.cumsum(np.concatenate([np.full(n // 2 + 1, x[0]), x, np.full(n - n // 2 - 1, x[-1])]), dtype=np.float64)
    return (c[n:] - c[:-n]) / n


UNITS = (("temperature", "%.1f °C"), ("humidity", "%d %% d'humidité"), ("rain", "compteur de pluie à %.1f mm"), ("wind", "vent %.1f m/s"),
         ("gust", "rafales %.1f m/s"), ("direction", "de %.0f°"), ("pressure", "%d hPa"), ("uv", "indice UV %d"))


def format_sensor(m):
    """Mesure -> une ligne de texte."""
    name = "%s n° %d" % (m["model"], m["id"])
    if m.get("channel"):
        name += ", canal %d" % m["channel"]
    text = name + " : " + ", ".join(("%s" % form) % m[key] for key, form in UNITS if key in m).replace(".", ",")
    if m.get("battery_ok") is False:
        text += ", PILE FAIBLE"
    if "level_db" in m:
        text += " (niveau %.0f dB)" % m["level_db"]
    return text


class SensorListener(ChannelBank):
    """Écoute d'un coup 433,92 MHz ± 200 kHz dans la bande reçue (même usage que ChannelBank, voir channels.py).

    Un spectre rapide surveille toute la bande.  Quand une émission dépasse le bruit, le signal est gardé jusqu'à sa fin, puis
    lu à travers un filtre étroit posé sur sa fréquence : le bruit du reste de la bande ne gêne pas, et deux capteurs qui
    émettent en même temps sur des fréquences un peu différentes sont lus tous les deux.
    """
    FRAME_US = 256.0                                              # surveillance : tranches de 6 kHz
    FRAMES = 32                                                   # 4 ms : pas de la recherche d'émissions
    HOLD = 6                                                      # 24 ms de silence : l'émission est finie
    LONGEST_S = 4.0
    # filtre de lecture (largeur en microsecondes), puis moyenne : du plus rapide au plus sensible
    TRIES = ((128.0, 0.0), (256.0, 130.0), (400.0, 260.0))

    def __init__(self, fs, center_hz, emit=None):
        self.kind, self.fs, self.center_hz, self.emit = "METEO433", float(fs), float(center_hz), emit
        self.outside, self.skipped, self.dropped, self.count = [], 0, 0, 0
        self.sensors = {}                                         # (modèle, identité, canal) -> dernière mesure
        self.messages = collections.deque(maxlen=200)
        self.history = collections.deque(maxlen=400)
        self.thr_db = None
        self._queue = self._thread = None
        self.now = 0.0                                            # temps du signal, en secondes
        offset = CENTER_HZ - self.center_hz
        self.channels = [CENTER_HZ] if abs(offset) <= 0.45 * self.fs else []
        if not self.channels:
            return
        decim = max(int(self.fs // 500e3), 1)
        self.fs_mid = self.fs / decim
        self.half = min(HALF_BAND, 0.42 * self.fs_mid)
        self.ddc = PolyDDC(self.fs, decim, self.half)
        self.ddc.set_offset(offset)
        self.size = max(int(round(self.fs_mid * self.FRAME_US * 0.5e-6)), 8) * 2
        self.window = np.hanning(self.size + 1)[:-1].astype(np.float32)
        freqs = np.fft.fftfreq(self.size, 1 / self.fs_mid)
        self.bins = np.flatnonzero(np.abs(freqs) <= self.half)
        self.bins = self.bins[np.argsort(freqs[self.bins])]
        self.freqs = freqs[self.bins]
        self.block = self.FRAMES * self.size // 2                 # trames à demi recouvertes
        self.span = self.block / self.fs_mid
        self.left = np.zeros(0, np.complex64)
        self.floor = None                                         # bruit de chaque tranche
        self.quiet = collections.deque(maxlen=64)
        self.keep = collections.deque(maxlen=4)                   # un peu de signal avant l'émission
        self.burst, self.still, self.fresh = [], 0, 0

    def process_iq(self, iq):
        if not self.channels or iq is None or len(iq) == 0:
            return
        z = np.concatenate([self.left, self.ddc.process(np.asarray(iq))])
        half = self.size // 2
        n = max((len(z) - half) // self.block, 0)
        for k in range(n):
            part = z[k * self.block:(k + 1) * self.block + half]
            frames = np.lib.stride_tricks.sliding_window_view(part, self.size)[::half]
            spec = np.fft.fft(frames * self.window, axis=1)[:, self.bins]
            self._block(part[: self.block].copy(), (spec.real ** 2 + spec.imag ** 2).astype(np.float32))
        self.left = z[n * self.block:].copy()

    def _block(self, z, power):
        self.now += self.span
        mean = power.mean(axis=0)
        if self.floor is None:                                    # d'abord, un dixième de seconde pour connaître le bruit
            self.quiet.append(mean)
            if len(self.quiet) >= 24:
                self.floor = np.median(np.array(self.quiet), axis=0)
            return
        ratio = float((mean / (self.floor + 1e-30)).max())
        self.history.append(10 * np.log10(ratio + 1e-20))
        if ratio > 2.4:
            if not self.burst:
                self.burst = list(self.keep)
            self.still = 0
        elif self.burst:
            self.still += 1
        if self.burst:
            self.burst.append((z, power))
            endless = len(self.burst) * self.span > self.LONGEST_S
            if self.still >= self.HOLD or endless:
                burst, self.burst, self.still = self.burst, [], 0
                self._read(np.concatenate([b[0] for b in burst]), np.concatenate([b[1] for b in burst]))
                if endless:                                       # une porteuse s'est installée : c'est le nouveau fond
                    self.quiet.clear()
                    self.quiet.extend(b[1].mean(axis=0) for b in burst[-self.quiet.maxlen:])
                    self.floor = np.median(np.array(self.quiet), axis=0)
        else:
            self.quiet.append(mean)
            self.fresh += 1
            if self.fresh % 16 == 0:
                self.floor = np.median(np.array(self.quiet), axis=0)
        self.keep.append((z, power))

    def _track(self, z, freq, width):
        """Puissance du signal toutes les 16 microsecondes, à travers un filtre de `width` microsecondes posé sur `freq`."""
        hop = max(int(round(self.fs_mid * TICK_US * 1e-6)), 1)
        n = max(int(round(self.fs_mid * width * 1e-6)), 4)
        taps = (np.hanning(n + 2)[1:-1] * np.exp(-2j * np.pi * freq / self.fs_mid * np.arange(n))).astype(np.complex64)
        out = np.lib.stride_tricks.sliding_window_view(z, n)[::hop] @ taps
        return out.real ** 2 + out.imag ** 2, hop / self.fs_mid * 1e6

    def _read(self, z, power):
        """Une salve : la lire sur les fréquences où elle dépasse, la plus forte d'abord."""
        if len(z) < 0.02 * self.fs_mid:
            return
        top = np.percentile(power, 95, axis=0)
        strength = top / (self.floor + 1e-30)
        order = [i for i in np.argsort(-top) if strength[i] > 4.0
                 and top[i] >= top[max(i - 1, 0)] and top[i] >= top[min(i + 1, len(top) - 1)]]
        for i in order[:4]:
            near = slice(max(i - 1, 0), i + 2)                    # fréquence exacte : entre deux tranches
            freq = float(np.sum(self.freqs[near] * top[near]) / np.sum(top[near]))
            for width, smooth in self.TRIES:
                track, tick = self._track(z, freq, width)
                found = read_pulses(pulses_of(np.sqrt(_average(track, int(round(smooth / tick)))), tick))
                if found:
                    break
            for m in found:
                self._found(m, 10 * np.log10(float(strength[i])), freq)

    def _found(self, m, level, offset):
        key = (m["model"], m["id"], m.get("channel"))
        old = self.sensors.get(key)
        m = dict(m, time=self.now, level_db=float(level), offset_hz=float(offset), received=(old["received"] if old else 0) + 1)
        self.sensors[key] = m
        same = old is not None and self.now - old["time"] < 10.0 and all(old.get(k) == m.get(k) for k, _ in UNITS)
        if same:                                                  # répétition de la même émission
            return
        self.count += 1
        self.messages.append(m)
        if self.emit is not None:
            self.emit("%s  %s\n" % (time.strftime("%H:%M:%S"), format_sensor(m)))

    def describe(self):
        return "Capteurs météo sur 433,92 MHz ± %d kHz" % (self.half / 1e3)

    def status(self):
        if not self.channels:
            return "Capteurs météo : 433,92 MHz n'est pas dans la bande reçue (accorder vers 433,900 MHz)"
        text = "%s. %d mesure(s), %d capteur(s)" % (self.describe(), self.count, len(self.sensors))
        if self.dropped:
            text += " ; %d bloc(s) perdu(s) (ordinateur trop lent)" % self.dropped
        return text
