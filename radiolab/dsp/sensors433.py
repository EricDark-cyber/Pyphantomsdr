"""Capteurs météo sans fil en 433,92 MHz : thermomètres, hygromètres, pluviomètres, anémomètres.

Ces capteurs envoient leurs mesures en clair, toutes les 30 à 60 secondes, en allumant et coupant une porteuse.
Un bit est codé par la durée de l'impulsion, par la durée du silence qui la suit, ou par le sens d'une transition.

    signal -> amplitude -> durées des impulsions et des silences -> bits -> champs

    SensorListener(fs, centre_hz, emit)     écoute la bande entière, dans un fil à part (interface)
    read_pulses(durées)                     lit une émission : liste de mesures (dictionnaires)
    format_sensor(mesure)                   une ligne de texte

RIEN N'EST AFFICHÉ SANS PREUVE : somme de contrôle juste, ou, pour les modèles qui n'en ont pas (ou une trop courte), le même
message répété dans l'émission, PUIS une deuxième émission dont les valeurs se suivent.  Les valeurs doivent aussi être plausibles.

SEULS LES CAPTEURS MÉTÉO sont lus.  Alarmes, télécommandes, clés de voiture, détecteurs d'ouverture ou de pression des
pneus partagent cette bande : ils ne sont ni reconnus, ni signalés.
"""
import collections
import time

import numpy as np

from .channels import ChannelBank
try:
    from cpp_dsp.python_wrapper import PolyDDC                    # même choix que receiver.py : en C++ quand il est là
except ImportError:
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
            rows.append(row)
            row = ""
        elif abs(gap - short) < tolerance * short:
            row += "0"
        elif abs(gap - long) < tolerance * long:
            row += "1"
        else:
            rows.append(row)
            row = ""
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
            if not whole:
                rows.append(row)
            row = ""
            continue
        row += "1" if width <= middle else "0"
        if gap > limit:
            rows.append(row)
            row = ""
    return [r for r in rows + [row] if r]


def levels(pulses, half, limit):
    """Durées -> niveaux (« 1 » porteuse, « 0 » silence), un par demi-bit ; une ligne par groupe d'impulsions."""
    rows, row = [], ""
    for width, gap in pulses:
        n = int(round((width + 0.18 * half) / half))              # les récepteurs raccourcissent un peu les impulsions
        if n < 1 or n > 3:
            rows.append(row)
            row = ""
            continue
        row += "1" * n
        if gap > limit:
            rows.append(row)
            row = ""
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


def _unsure(found):
    """Mesure d'un message sans somme de contrôle, ou protégé par trop peu de bits : à confirmer par une autre émission."""
    if found:
        found["unsure"] = True
    return found


def nexus_family(rows):
    """Silences de 1 et 2 ms : Rubicson (contrôle CRC) ; Nexus, Auriol, Bresser (aucun contrôle : trois messages identiques)."""
    out = []
    for row in _repeated(rows, 52, 3):
        ident, humidity = number(row[:8]), number(row[28:36])
        if row[24:28] != "1111" or not 1 <= humidity <= 100:
            continue
        temperature = signed(row[12:24]) / 10.0
        if not number(row[36:]) and row[8:10] != "00" and row[10] == "0":
            out.append(_unsure(_climate("Bresser 3CH", ident, number(row[9] + row[8]), row[11] == "0", temperature, humidity)))
        elif row[9] == "0":
            out.append(_unsure(_climate("Auriol 4-LD6654", ident, number(row[10:12]) + 1, row[8] == "1", temperature, humidity,
                                        rain=round(number(row[36:52]) * 1.16, 1))))
    if out:
        return out
    for row in _repeated(rows, 36, 3):
        ident, channel, battery, temperature = number(row[:8]), number(row[10:12]) + 1, row[8] == "1", signed(row[12:24]) / 10.0
        humidity = number(row[28:36])
        if row[24:28] == "1111":
            if crc8(octets(row[:24]) + [0xF0], 0x31, 0x6C) == humidity:
                out.append(_climate("Rubicson", ident, channel, battery, temperature))
            else:
                out.append(_unsure(_climate("Nexus", ident, channel, battery, temperature, humidity or None)))
        elif row[24:28] == "1010" and 1 <= humidity:
            out.append(_unsure(_climate("Auriol AFW 2 A1", ident, channel, battery, temperature, humidity)))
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
                return [_unsure(found)]
    for row in _repeated(rows, 36, 4):
        if row[:4] in ("1001", "0101"):
            humidity = number(row[28:36])
            battery = row[12] == "1" if row[0] == "0" else None   # l'autre genre (ThermoPro TX2) emploie ce bit à l'envers : on ne sait pas
            out.append(_unsure(_climate("Prologue", number(row[4:12]), number(row[14:16]) + 1, battery, signed(row[16:28]) / 10.0,
                                        None if humidity == 0xCC else humidity)))
    return out


def _long_rows(rows):
    """Lignes de 40 et 42 bits : inFactory, Auriol AHFL et AFT 77 A1, Kedsum ; 28 bits : thermomètre de piscine TFA."""
    for row in dict.fromkeys(r for r in rows if 40 <= len(r) <= 43 and "1" in r):
        times = rows.count(row)
        b = octets(row[:40])
        if (b[1] >> 4) == crc4([b[0], (b[1] & 0xF) | (b[4] & 0xF) << 4, b[2], b[3]], 0x3) ^ (b[4] >> 4) and b[4] & 3 and times >= 3:
            tens, unit = b[3] & 0xF, b[4] >> 4
            if unit <= 9 and 10 <= tens * 10 + unit <= 100:
                return [_unsure(_climate("inFactory", b[0], b[4] & 3, not b[1] & 4, round(((b[2] << 4 | b[3] >> 4) / 10.0 - 122.0) / 1.8, 1), tens * 10 + unit))]
        if len(row) >= 42 and times >= 2:
            if nibble_sum(row[:36]) & 0x3F == number(row[36:42]):
                ahfl = row[31:36] == "00100"
                return [_climate("Auriol AHFL" if ahfl else "Auriol AFT 77 A1", b[0], number(row[10:12]) + 1, row[8] == "1" if ahfl else row[35] == "0",
                                 signed(row[12:24]) / 10.0, number(row[24:31]))]
            c = octets(row[2:42])
            if row[:2] == "00" and any(c) and crc4(c[:4], 0x3) ^ (c[4] >> 4) == c[4] & 0xF:
                raw = (c[2] & 0xF) << 8 | c[2] & 0xF0 | c[1] & 0xF
                return [_unsure(_climate("Kedsum", c[0], (c[1] >> 4 & 3) + 1, None, round((raw / 10.0 - 122.0) / 1.8, 1), (c[3] & 0xF) << 4 | c[3] >> 4))]
    for row in _repeated(rows, 28, 5, 0):
        if (nibble_sum(row[4:28]) - 1) & 0xF == number(row[:4]):
            return [_unsure(_climate("TFA piscine", number(row[4:12]), number(row[24:26]), row[26] == "1", signed(row[12:24]) / 10.0))]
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
            found = _unsure(_climate("Alecto", ident, channel, battery, signed(r[12:24][::-1]) / 10.0, humidity))
            if found and n >= 3:
                out.append(found)
        elif r[12:16] == "1100":
            out.append(_unsure(_climate("Alecto pluie", ident, channel, battery, rain=value(16, 32) * 0.25)))
        elif r[12:24] == "100000000000":
            wind.update(ident=ident, channel=channel, battery=battery, speed=value(24, 32) * 0.2)
        elif r[12:15] == "111":
            wind.update(ident=ident, channel=channel, battery=battery, gust=value(24, 32) * 0.2, direction=value(15, 24))
    if "speed" in wind and "gust" in wind and wind["direction"] <= 360:
        out.append(_unsure(_climate("Alecto vent", wind["ident"], wind["channel"], wind["battery"], wind=wind["speed"], gust=wind["gust"],
                                    direction=wind["direction"])))
    return out


def short_pulses(rows):
    """Impulsions de 0,2 à 0,6 ms, la longue valant 1 : Bresser 3CH, LaCrosse TX141, Auriol HG02832, pluviomètre TFA Drop."""
    rows = [r.translate(str.maketrans("01", "10")) for r in rows]
    for row in dict.fromkeys(rows):
        n, times, b = len(row), rows.count(row), octets(row)
        # une seule ligne et huit bits de contrôle : trop peu (certains capteurs ajoutent un ou deux bits de fin, sans valeur)
        sure = (lambda found: found) if sum(r[:40] == row[:40] for r in rows if 40 <= len(r) <= 42) >= 2 else _unsure
        if n < 33 or not any(b[:4]):
            continue
        if n in (40, 41):
            low = signed(row[12:24])
            if digest(b[:4], 0x31, 0xF4) == b[4] and b[0] and 1 <= b[3] <= 100:
                return [sure(_climate("LaCrosse TX141TH", b[0], number(row[10:12]) + 1, row[8] == "0", round(number(row[12:24]) / 10.0 - 50.0, 1), b[3]))]
            if _rolled(b[:4]) ^ 0x2D == b[4] and (20 <= b[1] <= 95 or b[1] in (10, 110)) and (b[0] or b[2]):
                return [sure(_climate("GT-WT-03", b[0], number(row[18:20]) + 1, row[16] == "0", signed(row[20:32]) / 10.0, {10: None, 110: None}.get(b[1], b[1])))]
            if crc8([b[0] ^ b[1] ^ b[2] ^ b[3]], 0x31, 0x53) == b[4] and 1 <= b[1] <= 100:
                return [sure(_climate("Auriol HG02832", b[0], number(row[18:20]) + 1, row[16] == "0", signed(row[20:32]) / 10.0, b[1]))]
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


FASTEST = 2000.0                                                  # impulsions par seconde : le capteur le plus bavard en fait 1600


def read_pulses(pulses):
    """Durées (impulsion, silence) en microsecondes d'une émission -> mesures lues."""
    if len(pulses) < 24:
        return []
    if len(pulses) > FASTEST * 1e-6 * sum(w + min(g, 5e4) for w, g in pulses):      # plus serré que n'importe quel capteur : du bruit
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
    name = "%s n° %d" % (m["model"], m["id"]) + (" (%d)" % m["twin"] if m.get("twin") else "")
    if m.get("channel"):
        name += ", canal %d" % m["channel"]
    text = name + " : " + ", ".join(("%s" % form) % m[key] for key, form in UNITS if key in m).replace(".", ",")
    if m.get("battery_ok") is False:
        text += ", PILE FAIBLE"
    if "level_db" in m:
        text += " (niveau %.0f dB)" % m["level_db"]
    return text


def _close(a, b):
    """Deux mesures du même numéro peuvent-elles venir du même capteur ?  La température et l'humidité bougent lentement."""
    minutes = abs(a["time"] - b["time"]) / 60.0
    near = lambda key, step, drift: key not in a or key not in b or abs(a[key] - b[key]) <= step + drift * minutes
    return near("temperature", 1.5, 0.1) and near("humidity", 8, 1.0)


class _Burst:
    """Une émission en cours : sa tranche de fréquence, son premier et son dernier pas, la puissance reçue sur toute la bande."""
    __slots__ = ("k", "first", "last", "power")

    def __init__(self, k, first, power):
        self.k, self.first, self.last, self.power = k, first, first, power.copy()


class SensorListener(ChannelBank):
    """Écoute d'un coup 433,92 MHz ± 200 kHz dans la bande reçue (même usage que ChannelBank, voir channels.py).

    Un spectre rapide surveille la bande, tranche par tranche.  Chaque émission est suivie SUR SA FRÉQUENCE, du premier au dernier
    dépassement du bruit, puis lue à travers un filtre étroit : en ville, il y a toujours quelqu'un qui émet, et attendre
    que la bande entière se taise ne marche pas.

    Un modèle sans vraie somme de contrôle (« unsure ») n'est montré qu'à sa deuxième émission, si les deux mesures se suivent.

    Chaque mesure porte aussi : heard, first (première et dernière réceptions), received (émissions reçues), gaps (secondes entre
    deux émissions), past (instant, température) : voir radiolab/sensors_view.py.
    """
    QUEUE = 96                                                    # une lecture longue ne doit pas faire perdre de signal
    FRAME_US = 256.0                                              # surveillance : tranches de 6 kHz
    FRAMES = 32                                                   # 4 ms : pas de la recherche d'émissions
    HOLD = 6                                                      # 24 ms de silence : l'émission est finie
    LONGEST_S = 4.0
    BUSY = 0.3                                                    # part du temps que les lectures peuvent prendre, en écoute réelle
    NARROW = 1.8                                                  # une émission dépasse d'autant la médiane de ses voisines (à 12 - 36 kHz)
    ABOVE = 2.4                                                   # une tranche est occupée à 2,4 fois son bruit (4 dB)
    TRIES = ((128.0, 0.0), (256.0, 130.0), (400.0, 260.0))        # filtre puis moyenne (microsecondes) : du rapide au sensible
    APART_S = 5.0                                                 # deux émissions d'un même capteur : au moins 5 s entre elles
    FORGET_S = 1200.0                                             # une mesure non confirmée est oubliée après 20 minutes

    def __init__(self, fs, center_hz, emit=None):
        self.kind, self.fs, self.center_hz, self.emit = "METEO433", float(fs), float(center_hz), emit
        self.outside, self.skipped, self.dropped, self.count = [], 0, 0, 0
        self.sensors = {}                                         # (modèle, identité, canal) -> dernière mesure ; voir _owner
        self.waiting = {}                                         # même clé -> mesures pas encore confirmées
        self.messages = collections.deque(maxlen=200)
        self.journal = collections.deque(maxlen=5000)             # mesures retenues, pour le fichier journal
        self.history = collections.deque(maxlen=400)
        self.thr_db = 10 * np.log10(self.ABOVE)
        self._queue = self._thread = None
        self.now = 0.0                                            # temps du signal, en secondes
        self.alive = time.time()                                  # heure du dernier bloc reçu
        offset = CENTER_HZ - self.center_hz
        self.channels = [CENTER_HZ] if abs(offset) <= 0.45 * self.fs else []
        if not self.channels:
            return
        decim = max(int(self.fs // 500e3), 1)
        self.fs_mid = self.fs / decim
        self.half = min(HALF_BAND, 0.42 * self.fs_mid)
        # Débit déjà bas : rien à filtrer, on décale simplement les fréquences regardées (`shift`).
        self.ddc, self.shift = None, offset
        if decim > 1:
            self.ddc, self.shift = PolyDDC(self.fs, decim, self.half), 0.0
            self.ddc.set_offset(offset)
        self.size = max(int(round(self.fs_mid * self.FRAME_US * 0.5e-6)), 8) * 2
        self.window = np.hanning(self.size + 1)[:-1].astype(np.float32)
        raw = np.fft.fftfreq(self.size, 1 / self.fs_mid)
        freqs = raw - self.shift                                  # par rapport à 433,92 MHz
        self.bins = np.flatnonzero((np.abs(freqs) <= self.half) & (np.abs(raw) <= 0.48 * self.fs_mid))
        self.bins = self.bins[np.argsort(freqs[self.bins])]
        self.freqs = freqs[self.bins]
        self.block = self.FRAMES * self.size // 2                 # trames à demi recouvertes
        self.span = self.block / self.fs_mid
        self.longest = int(self.LONGEST_S / self.span)
        self.left = np.zeros(0, np.complex64)
        self.floor = None                                         # bruit de chaque tranche
        self.calm = []                                            # derniers niveaux calmes : d'abord une liste, puis un tableau
        self.at = np.zeros(len(self.bins), int)                   # prochaine case de `calm`, pour chaque tranche
        self.tape = collections.deque(maxlen=self.longest + self.HOLD + 8)      # signal et niveaux des dernières secondes
        self.beat = 0                                             # numéro du pas en cours
        self.bursts = []                                          # émissions en cours
        self.peak = 0.0
        self.credit = 1.0                                         # temps de calcul disponible pour les lectures (secondes), voir _afford
        self.unread = 0                                           # émissions laissées de côté faute de temps

    def process_iq(self, iq):
        if not self.channels or iq is None or len(iq) == 0:
            return
        self.alive = time.time()
        iq = np.asarray(iq).astype(np.complex64, copy=False)
        z = np.concatenate([self.left, iq if self.ddc is None else self.ddc.process(iq)])
        half = self.size // 2
        n = max((len(z) - half) // self.block, 0)
        if n:                                                     # tous les pas d'un coup : bien moins d'appels
            frames = np.lib.stride_tricks.sliding_window_view(z[: n * self.block + half], self.size)[::half]
            spec = np.fft.fft(frames * self.window, axis=1)[:, self.bins]
            power = (spec.real ** 2 + spec.imag ** 2).reshape(n, self.FRAMES, -1).mean(axis=1).astype(np.float32)
            kept = z[: n * self.block].copy()
            for k in range(n):
                self._block(kept[k * self.block:(k + 1) * self.block], power[k])
        self.left = z[n * self.block:].copy()

    def _block(self, z, level):
        """Un pas de 4 ms : le signal, et la puissance moyenne de chaque tranche."""
        self.now += self.span
        self.beat += 1
        self.tape.append((z, level))
        if self.floor is None:                                    # d'abord, un dixième de seconde pour connaître le bruit
            self.calm.append(level)
            if len(self.calm) >= 24:
                self.floor = np.median(np.array(self.calm), axis=0)
                self.calm = np.tile(self.floor, (64, 1))
            return
        ratio = level / (self.floor + 1e-30)
        # Toute la bande monte d'un coup (parasite, gain changé) : ce n'est pas une émission.  Il faut aussi dépasser le niveau médian du moment.
        middle = float(np.partition(level, len(level) // 2)[len(level) // 2])
        hot = (ratio > self.ABOVE) & (level > self.ABOVE * middle)
        self.peak = max(self.peak, float(ratio.max()))
        if self.beat % 12 == 0:                                   # tracé du niveau : un point toutes les 50 ms
            self.history.append(10 * np.log10(self.peak + 1e-20))
            self.peak = 0.0
        quiet = np.flatnonzero(~hot)
        self.calm[self.at[quiet] % 64, quiet] = level[quiet]
        self.at[quiet] += 1
        self.credit = min(self.credit + self.BUSY * self.span, 1.0)
        if self.beat % 16 == 0:
            self.floor = np.median(self.calm, axis=0)
        if hot.any():
            self._follow(level, hot)
        over = [b for b in self.bursts if self.beat - b.last >= self.HOLD or self.beat - b.first >= self.longest]
        for b in sorted(over, key=lambda b: -b.power[b.k]) if over else ():      # les plus fortes d'abord
            self.bursts.remove(b)
            self._read(b)
            if self.beat - b.last < self.HOLD:                    # une porteuse s'est installée : c'est le nouveau fond de ces tranches
                near = slice(max(b.k - 2, 0), b.k + 3)
                self.calm[:, near] = np.array([t[1][near] for t in list(self.tape)[-64:]])
                self.floor[near] = np.median(self.calm[:, near], axis=0)

    def _follow(self, level, hot):
        """Rattache chaque bosse du spectre à une émission en cours, ou en ouvre une."""
        n = len(level)
        tops = hot.copy()
        tops[1:] &= level[1:] >= level[:-1]
        tops[:-1] &= level[:-1] > level[1:]
        seen = set()
        for k in np.flatnonzero(tops).tolist():
            b = None
            for other in self.bursts:
                if abs(other.k - k) <= 1 and (b is None or abs(other.k - k) < abs(b.k - k)):
                    b = other
            if b is None:
                # une émission est une bosse étroite ; une ride sur le flanc d'un émetteur très fort n'en est pas une
                around = sorted(level[max(k - 6, 0): max(k - 1, 0)].tolist() + level[k + 2: min(k + 7, n)].tolist())
                if level[k] > self.NARROW * around[len(around) // 2]:
                    b = _Burst(k, self.beat, level)
                    self.bursts.append(b)
                else:
                    continue
            elif id(b) not in seen:
                b.last = self.beat
                b.power += level
                near = max(b.k - 1, 0)
                b.k = near + int(np.argmax(b.power[near:b.k + 2]))
            seen.add(id(b))
        for b in self.bursts:                                     # cachée un instant par une voisine plus forte : elle dure encore
            if hot[b.k]:
                b.last = self.beat

    def _track(self, z, freq):
        """Signal ramené à la fréquence zéro et filtré sur 64 microsecondes, un point toutes les 16 microsecondes."""
        freq = freq + self.shift
        hop = max(int(round(self.fs_mid * TICK_US * 1e-6)), 1)
        n = 4 * hop
        taps = (np.hanning(n + 2)[1:-1] * np.exp(-2j * np.pi * freq / self.fs_mid * np.arange(n))).astype(np.complex64)
        out = np.lib.stride_tricks.sliding_window_view(z, n)[::hop] @ taps
        out = out * np.exp(-2j * np.pi * freq / self.fs_mid * hop * np.arange(len(out))).astype(np.complex64)
        return out, hop / self.fs_mid * 1e6

    def _read(self, b):
        """Une émission finie : la lire sur sa fréquence."""
        if (b.last - b.first + 1) * self.span < 0.02:
            return
        if self._queue is not None and self.credit <= 0:          # écoute réelle : ne jamais étouffer le reste du programme
            self.unread += 1
            return
        began = time.perf_counter()
        try:
            self._decode(b)
        finally:
            self.credit -= time.perf_counter() - began

    def _decode(self, b):
        start = self.beat - len(self.tape) + 1                    # numéro du plus ancien pas gardé
        tape = list(self.tape)[max(b.first - 4 - start, 0): b.last + 3 - start]
        power = np.mean([t[1] for t in tape], axis=0)
        k = b.k
        strength = float(np.percentile([t[1][k] for t in tape], 80) / (self.floor[k] + 1e-30))
        near = slice(max(k - 1, 0), k + 2)
        if power[k] < power[near].max() or strength < 2.0:        # le flanc d'une émission plus forte
            return
        freq = float(np.sum(self.freqs[near] * power[near]) / np.sum(power[near]))      # entre deux tranches
        base, tick = self._track(np.concatenate([t[0] for t in tape]), freq)
        found = []
        for width, smooth in self.TRIES[:1] if strength > 60.0 else self.TRIES:      # au-dessus de 18 dB, la première lecture suffit
            taps = np.hanning(int(round(width / tick)) + 2)[1:-1].astype(np.float32)
            out = np.convolve(base, taps, "same")
            track = out.real ** 2 + out.imag ** 2
            found = read_pulses(pulses_of(np.sqrt(_average(track, int(round(smooth / tick)))), tick))
            if found:
                break
        for m in found:
            self._found(m, 10 * np.log10(strength), freq)

    def _found(self, m, level, offset):
        m = dict(m, time=self.now, clock=time.time(), level_db=float(level), offset_hz=float(offset))
        key, before = self._owner(m, m.pop("unsure", False))
        if key is None:
            return
        if before is not None and key not in self.sensors:        # enfin confirmé : la première émission compte aussi
            self.sensors[key] = dict(before, heard=before["time"], received=1, first=before["clock"], gaps=collections.deque(maxlen=8),
                                     past=collections.deque([(before["time"], before["temperature"])] if "temperature" in before else [], maxlen=720))
            before = key
        old = self.sensors.get(key)
        same = old is not None and all(old.get(k) == m.get(k, old.get(k)) for k, _ in UNITS)
        gap = self.now - old["heard"] if old else 0.0             # depuis la dernière réception, répétitions comprises
        again = same and gap < self.APART_S                       # répétition de la même émission
        if again and old["level_db"] > m["level_db"]:             # entendue aussi, plus faible, à côté de sa vraie fréquence : une image
            m["level_db"], m["offset_hz"] = old["level_db"], old["offset_hz"]
        m.update(heard=self.now, received=(old["received"] if old else 0) + (0 if again else 1), first=old["first"] if old else m["clock"],
                 gaps=old["gaps"] if old else collections.deque(maxlen=8), past=old["past"] if old else collections.deque(maxlen=720))
        if old and not again and gap >= self.APART_S:
            m["gaps"].append(gap)
        if "temperature" in m and not again:
            m["past"].append((self.now, m["temperature"]))
        if len(key) > 3:
            m["twin"] = key[3]
        if "rain" in m:
            m["rain_first"] = (old or {}).get("rain_first", m["rain"])
        for field in UNITS:                                       # température et humidité envoyées tour à tour (LaCrosse TX)
            if old and field[0] in old:
                m.setdefault(field[0], old[field[0]])
        self.sensors[key] = m
        held = [w for w in self.waiting.get(key[:3], ()) if not _close(w, m)]
        if held:                                                  # ce qui attendait et ressemble à cette mesure n'attend plus
            self.waiting[key[:3]] = collections.deque(held, maxlen=6)
        else:
            self.waiting.pop(key[:3], None)
        if again:
            return
        self.count += 1
        self.messages.append(m)
        self.journal.append(m)
        if self.emit is not None and (not same or before == key):
            self.emit("%s  %s\n" % (time.strftime("%H:%M:%S"), format_sensor(m)))

    def _owner(self, m, unsure):
        """(clé du capteur qui a envoyé cette mesure, mesure qui la confirme) ; (None, None) s'il faut attendre une confirmation.

        Le numéro est tiré au hasard sur huit bits : en ville, deux capteurs du même modèle portent parfois le même.  Une mesure
        très différente de la dernière attend donc d'être confirmée ; si l'ancien capteur s'est fait entendre entre-temps,
        ils sont deux, et le second est rangé à part (« n° 165 (2) »).
        """
        base = (m["model"], m["id"], m.get("channel"))
        if base not in self.sensors and unsure and self._double(m):
            return None, None
        known = [k for k in (base,) + tuple(base + (n,) for n in range(2, 5)) if k in self.sensors]
        for k in known:
            if _close(self.sensors[k], m):
                return k, None
        if not known and not unsure:
            return base, None
        first = self._confirmed(base, m)
        if first is None:
            return None, None
        for k in known:
            if self.sensors[k]["time"] < first["time"]:           # il s'est tu depuis : c'est le même, et sa mesure a vraiment sauté
                return k, first
        return (base if not known else base + (len(known) + 1,) if len(known) < 4 else known[-1]), first

    def _double(self, m):
        """Vrai si un autre modèle affiche déjà ce numéro, ce canal et cette mesure sur cette fréquence : la même émission se lit
        parfois de deux façons (Nexus et Bresser 3CH, par exemple)."""
        for k, s in self.sensors.items():
            if (k[0] != m["model"] and k[1:3] == (m["id"], m.get("channel")) and self.now - s["time"] < 900.0
                    and abs(s["offset_hz"] - m["offset_hz"]) < 4e3 and "temperature" in s and _close(s, m)):
                return True
        return False

    def _confirmed(self, key, m):
        """La mesure d'une émission précédente qui ressemble à celle-ci, ou None (elle est alors gardée pour la prochaine fois)."""
        for k in [k for k, seen in self.waiting.items() if self.now - seen[-1]["time"] > self.FORGET_S]:
            del self.waiting[k]
        seen = self.waiting.setdefault(key, collections.deque(maxlen=6))
        for w in seen:
            if m["time"] - w["time"] >= self.APART_S and _close(w, m):
                seen.remove(w)
                if not seen:
                    del self.waiting[key]
                return w
        if not any(m["time"] - w["time"] < self.APART_S and _close(w, m) for w in seen):
            seen.append(m)
        return None

    def clear(self):
        """Repart de zéro (bouton « Effacer »)."""
        self.sensors, self.waiting, self.count = {}, {}, 0

    def carry(self, old):
        """Reprend les capteurs d'une écoute précédente : changer de fréquence ou de débit ne vide pas le tableau."""
        self.now = old.now + max(time.time() - old.alive, 0.0)
        self.sensors, self.waiting, self.count, self.journal = dict(old.sensors), dict(old.waiting), old.count, old.journal

    def describe(self):
        return "Capteurs météo sur 433,92 MHz ± %d kHz" % (self.half / 1e3)

    def status(self):
        if not self.channels:
            return "Capteurs météo : 433,92 MHz n'est pas dans la bande reçue (accorder vers 433,900 MHz)"
        text = "%d capteur(s), %d mesure(s)" % (len(self.sensors), self.count)
        if self.unread:
            text += ", %d émission(s) laissée(s) de côté (trop à la fois)" % self.unread
        if self.waiting:
            text += ", %d à confirmer" % len(self.waiting)
        return text + self.trouble()
