"""APRS : ce que disent les trames (position, météo, télémétrie), d'après la spécification APRS 1.0.1 et ses additifs.

    parse(texte)            « F4ABC>APRS,RELAIS*:!4311.12N/00555.12E_... » -> dictionnaire, ou None
    weather(texte)          « 220/004g005t045r000p000P000h65b10132 » -> mesures en unités métriques
    StationBook             une fiche par station entendue : dernière position, météo, télémétrie, relais

Les radioamateurs émettent ces messages pour qu'ils soient lus par tous.  Les fiches restent en mémoire : rien n'est enregistré.
"""
import math
import re
import time

MPH, INCH = 0.44704, 25.4                                         # m/s et mm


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


# ------------------------------------------------------------------------------------------------ météo
WEATHER = re.compile(r"(?:g(?P<g>[\d.\s]{3})|t(?P<t>-?\d{2,3}|[.\s]{3})|r(?P<r>[\d.\s]{3})|p(?P<p>[\d.\s]{3})|P(?P<P>[\d.\s]{3})|h(?P<h>[\d.\s]{2})"
                     r"|b(?P<b>\d{5}|\d{4}|[.\s]{5})|L(?P<L>[\d.\s]{3})|l(?P<l>[\d.\s]{3})|s(?P<s>[\d.\s]{3})|F(?P<F>[\d.\s-]{4})|#(?P<n>\d+))")


def _number(text):
    """« 045 » -> 45.0 ; points ou espaces (mesure absente) -> None."""
    try:
        return float(text.strip())
    except (AttributeError, ValueError):
        return None


def weather(text, wind=None):
    """Mesures d'une station météo -> (dictionnaire, texte restant).  `wind` : (direction, vitesse en mph) déjà lus.

    Le message compte en pouces, en miles et en degrés Fahrenheit ; 00 % d'humidité veut dire 100 %."""
    out, at = {}, 0
    found = re.match(r"([\d.\s]{3})/([\d.\s]{3})", text) or re.match(r"c([\d.\s]{3})s([\d.\s]{3})", text)
    if found:
        wind, at = (_number(found[1]), _number(found[2])), found.end()
    raw = {}
    while True:
        found = WEATHER.match(text, at)
        if not found:
            break
        raw[found.lastgroup] = _number(found[found.lastgroup])
        at = found.end()
    if not raw:
        return {}, text
    direction, speed = wind or (None, None)
    if speed is not None and speed * MPH < 110:
        out["wind"] = round(speed * MPH, 1)
        if direction is not None and direction <= 360 and (direction or speed):
            out["direction"] = direction % 360
    fields = (("g", "gust", lambda v: v * MPH, 0, 110), ("t", "temperature", lambda v: (v - 32) / 1.8, -65, 65),
              ("h", "humidity", lambda v: v or 100, 1, 100), ("b", "pressure", lambda v: v / 10, 850, 1100),
              ("r", "rain_1h", lambda v: v / 100 * INCH, 0, 400), ("p", "rain_24h", lambda v: v / 100 * INCH, 0, 2000),
              ("P", "rain_day", lambda v: v / 100 * INCH, 0, 2000), ("L", "light", lambda v: v, 0, 1500), ("l", "light", lambda v: v + 1000, 0, 2000))
    for letter, name, convert, low, high in fields:
        value = raw.get(letter)
        if value is not None and low <= convert(value) <= high:   # une valeur impossible (capteur absent ou en panne) est tue
            out[name] = round(convert(value), 1)
    rest = text[at:].strip()
    return out, "" if re.fullmatch(r"[A-Za-z.][\w-]{1,15}", rest) else rest      # marque du logiciel et de la station (« wDAV »)


# ------------------------------------------------------------------------------------------------ télémétrie
def telemetry(info):
    """« T#004,128,000,000,000,128,00000000 » -> {number, values, bits}, ou None."""
    found = re.match(r"T#(MIC|[^,\s]{1,5}),?(.*)", info, re.S)
    if not found:
        return None
    parts = found[2].split(",")
    values = [_number(v) for v in parts[:5]]
    if not any(v is not None for v in values):
        return None
    bits = re.match(r"[01]{1,8}", parts[5].strip()) if len(parts) > 5 else None
    return {"number": found[1], "values": values, "bits": bits[0] if bits else ""}


def telemetry_91(comment):
    """Télémétrie tassée dans un commentaire (« |ss11223344| ») -> ({number, values, bits} ou None, commentaire sans elle)."""
    found = re.search(r"\|((?:[!-{]{2}){2,7})\|", comment)
    if not found:
        return None, comment
    numbers = [_base91(found[1][i:i + 2]) for i in range(0, len(found[1]), 2)]
    bits = format(numbers[6] & 0xFF, "08b")[::-1] if len(numbers) == 7 else ""
    return ({"number": str(numbers[0]), "values": [float(v) for v in numbers[1:6]], "bits": bits},
            (comment[:found.start()] + comment[found.end():]).strip())


# ------------------------------------------------------------------------------------------------ positions des portatifs (Mic-E)
def mic_e(dest, info):
    """Position tassée dans l'adresse de destination (Kenwood, Yaesu...) -> champs, ou None."""
    dest = dest.split("-")[0]
    if len(dest) != 6 or len(info) < 9 or info[0] not in "`'\x1c\x1d" or not re.fullmatch(r"[0-9A-LP-Z]{3}[0-9LP-Z]{3}", dest):
        return None
    digit = lambda c: int(c) if c.isdigit() else 0 if c in "KLZ" else ord(c) - (65 if c < "K" else 80)
    d = [digit(c) for c in dest]
    high = [c >= "P" for c in dest]
    lat = d[0] * 10 + d[1] + (d[2] * 10 + d[3] + (d[4] * 10 + d[5]) / 100.0) / 60.0
    b = [ord(c) - 28 for c in info[1:7]]
    lon = b[0] + (100 if high[4] else 0)
    lon -= 80 if 180 <= lon <= 189 else 190 if 190 <= lon <= 199 else 0
    minutes = b[1] - 60 if b[1] >= 60 else b[1]
    if not (0 <= lon <= 179 and 0 <= minutes < 60 and 0 <= b[2] <= 99 and lat <= 90 and d[2] * 10 + d[3] < 60 and min(b) >= 0):
        return None
    lon += (minutes + b[2] / 100.0) / 60.0
    speed, course = b[3] * 10 + b[4] // 10, b[4] % 10 * 100 + b[5]
    speed, course = speed - 800 if speed >= 800 else speed, course - 400 if course >= 400 else course
    out = {"lat": round(lat if high[3] else -lat, 5), "lon": round(-lon if high[5] else lon, 5), "symbol": info[8] + info[7]}
    comment = info[9:]
    found = re.search(r"([!-{]{3})\}", comment)
    if found:
        out["altitude"] = _base91(found[1]) - 10000
        comment = comment[:found.start()] + comment[found.end():]
    if speed:
        out.update(speed=round(speed * 1.852), course=course)
    out["comment"] = "".join(c for c in comment.lstrip("`'>]") if c.isprintable()).strip()
    return out


# ------------------------------------------------------------------------------------------------ une trame
SYMBOLS = {"_": "station météo", "#": "relais", "&": "passerelle", "-": "maison", ">": "voiture", "[": "piéton", "j": "tout-terrain", "k": "camion",
           "u": "camion", "v": "fourgon", "b": "vélo", "<": "moto", "s": "bateau", "Y": "voilier", "O": "ballon", "^": "avion", "'": "avion",
           "X": "hélicoptère", "r": "relais phonie", "n": "nœud", "I": "station internet", "R": "camping-car", "a": "secours", "y": "maison",
           "K": "école", "$": "téléphone", "l": "ordinateur", "W": "station météo"}


def parse(text):
    """Trame en clair -> {call, via, ...} selon son contenu : lat, lon, symbol, comment, weather, telemetry, notice, status, name."""
    head, colon, info = text.partition(":")
    call, sign, path = head.partition(">")
    if not colon or not sign or not info:
        return None
    dest, *path = path.split(",")
    last = max((i for i, p in enumerate(path) if p.endswith("*")), default=-1)      # dernier relais qui a répété la trame
    used = [p.rstrip("*") for p in path[: last + 1] if not re.match(r"(WIDE|TRACE|RELAY)", p)]
    out = {"call": call, "via": used[-1] if used else None, "direct": last < 0}
    kind, where = info[0], None
    if kind in "!=/@":
        where = info
    elif kind == ";" and len(info) >= 30 and info[10] in "*_":    # objet : une station annoncée par une autre
        out["name"], where = info[1:10].strip(), "@" + info[11:]
        if info[10] == "_":                                       # objet retiré
            return dict(out, gone=True)
    elif kind == ")":
        found = re.match(r"\)([^!_]{3,9})([!_])(.*)", info, re.S)
        if found and found[2] == "!":
            out["name"], where = found[1].strip(), "!" + found[3]
    elif kind == "_" and len(info) > 12:                          # météo sans position
        out["weather"], out["comment"] = weather(info[9:])
    elif kind == "T":
        out["telemetry"] = telemetry(info)
    elif kind == ">":
        out["status"] = re.sub(r"^\d{6}z", "", info[1:]).strip()
    elif kind == ":":
        found = re.match(r":(.{9}):(PARM|UNIT|EQNS|BITS)\.(.*)", info, re.S)
        if found:                                                 # notice de la télémétrie : noms, unités, calculs
            out.update(name=found[1].strip(), notice=(found[2], [v.strip() for v in found[3].split(",")]))
    else:
        out.update(mic_e(dest, info) or {})
    if where is not None:
        found = aprs_position(where)
        if found is None:
            return {k: v for k, v in out.items() if k != "name"}
        out.update(zip(("lat", "lon", "symbol", "comment"), found))
        if out["symbol"][1] == "_":
            wind, body = None, where[1:] if where[0] in "!=" else where[8:]
            if not body[0].isdigit():                             # compressée : le vent est dans les deux caractères suivants
                c, s = ord(body[10]) - 33, ord(body[11]) - 33
                if 0 <= c <= 90 and 0 <= s <= 90:
                    wind = (c * 4, (1.08 ** s - 1) * 1.852 / 1.609344)
            out["weather"], out["comment"] = weather(out["comment"], wind)
        else:
            body = where[1:] if where[0] in "!=" else where[8:]
            if not body[0].isdigit():                             # compressée : cap et vitesse, ou altitude, en deux caractères
                c, s, t = (ord(v) - 33 for v in body[10:13])
                if t >= 0 and c >= 0 and t & 0x18 == 0x10:
                    out["altitude"] = round(1.002 ** (c * 91 + s) * 0.3048)
                elif 0 <= c <= 89 and s > 0:
                    out.update(course=c * 4, speed=round((1.08 ** s - 1) * 1.852))
            found = re.match(r"(\d{3})/(\d{3})", out["comment"])
            if found:
                if int(found[2]):
                    out.update(course=int(found[1]) % 360, speed=round(int(found[2]) * 1.852))
                out["comment"] = out["comment"][7:].strip()
        found = re.search(r"/A=(-?\d{5,6})", out["comment"])
        if found:
            out["altitude"] = round(int(found[1]) * 0.3048)
            out["comment"] = (out["comment"][:found.start()] + out["comment"][found.end():]).strip()
    if out.get("comment"):
        packed, out["comment"] = telemetry_91(out["comment"])
        if packed:
            out["telemetry"] = packed
    return {k: v for k, v in out.items() if v is not None and v != {}}


# ------------------------------------------------------------------------------------------------ en clair
def _dec(value, digits=1):
    return ("%.*f" % (digits, value)).replace(".", ",")


ROSE = ("nord", "nord-est", "est", "sud-est", "sud", "sud-ouest", "ouest", "nord-ouest")


def compass(degrees):
    return ROSE[int(degrees / 45.0 + 0.5) % 8]


def wind_text(w):
    """« sud-ouest 6 km/h, rafales 8 »."""
    if "wind" not in w and "gust" not in w:
        return ""
    text = "%d km/h" % round(3.6 * w["wind"]) if "wind" in w else ""
    if "direction" in w:
        text = compass(w["direction"]) + " " + text
    if w.get("gust"):
        text += "%srafales %d%s" % (", " if text else "", round(3.6 * w["gust"]), "" if text else " km/h")
    return text


def rain_text(w):
    """La pluie annoncée, du plus court au plus long : 1 h, jour, 24 h."""
    parts = [(w[k], label) for k, label in (("rain_1h", "en 1 h"), ("rain_day", "depuis minuit"), ("rain_24h", "en 24 h")) if k in w]
    if not parts:
        return ""
    return ", ".join("%s mm %s" % (_dec(v), label) for v, label in parts if v) or "0 mm"


def weather_text(w):
    """Mesures -> « 7,2 °C, 65 % d'humidité, 1013,2 hPa, vent sud-ouest 6 km/h »."""
    out = []
    if "temperature" in w:
        out.append("%s °C" % _dec(w["temperature"]))
    if "humidity" in w:
        out.append("%d %% d'humidité" % w["humidity"])
    if "pressure" in w:
        out.append("%s hPa" % _dec(w["pressure"]))
    if wind_text(w):
        out.append("vent " + wind_text(w))
    if rain_text(w):
        out.append("pluie " + rain_text(w))
    if w.get("light"):
        out.append("%d W/m²" % w["light"])
    return ", ".join(out)


def telemetry_text(t, notice):
    """Télémétrie -> « Batterie 13,2 V, Temp 21 °C », avec la notice de la station si elle l'a envoyée."""
    names, units, sums = notice.get("PARM", []), notice.get("UNIT", []), notice.get("EQNS", [])
    at = lambda items, i: items[i] if i < len(items) else ""
    out = []
    for i, v in enumerate(t["values"]):
        if v is None or (names and not at(names, i)):
            continue
        a, b, c = (_number(at(sums, 3 * i + k)) for k in range(3))
        if sums and None not in (a, b, c):
            v = a * v * v + b * v + c
        value = ("%g" % round(v, 2)).replace(".", ",")
        out.append(("%s %s %s" % (at(names, i), value, at(units, i))).strip() if names else value)
    on = [at(names, 5 + i) for i, bit in enumerate(t["bits"]) if bit == "1" and at(names, 5 + i)]
    if not names:
        return "voies %s (la station n'a pas encore dit ce qu'elle mesure)" % " ; ".join(out)
    return ", ".join(out + on)


class StationBook:
    """Les stations entendues, la plus ancienne d'abord.  Une fiche garde la dernière valeur de chaque chose reçue."""
    LIMIT = 500

    def __init__(self):
        self.entries, self.notices, self.changes = {}, {}, 0

    def add(self, text, now=None, snr=None):
        """Trame en clair -> fiche mise à jour, ou None si elle n'apprend rien.  `fresh` : cette trame donnait une position."""
        m = parse(text)
        if m is None:
            return None
        now = time.time() if now is None else now
        sender, name = m.pop("call"), m.pop("name", None)
        notice = m.pop("notice", None)
        if notice:
            self.notices.setdefault(name, {})[notice[0]] = notice[1]
            name = None
        self.changes += 1
        if m.pop("gone", False):
            self.entries.pop(name, None)
            return None
        call = name or sender
        st = dict(self.entries.get(call) or {"call": call, "first": now, "received": 0, "symbol": "", "comment": ""})
        for key in ("speed", "course"):                           # une vitesse ne vaut que pour la trame qui la porte
            if "lat" in m:
                st.pop(key, None)
        comment = m.pop("comment", None)
        if comment or "lat" in m:
            st["comment"] = comment or ""
        st.update(m, clock=now, received=st["received"] + 1, fresh="lat" in m, news=tuple(k for k in ("weather", "telemetry") if k in m))
        st["via"] = m.get("via")
        if snr is not None:
            st["snr"] = float(snr)
        if name:
            st["sender"] = sender
        if "weather" in m:
            st["weather_clock"] = now
        self.entries[call] = st
        while len(self.entries) > self.LIMIT:
            self.entries.pop(min(self.entries, key=lambda k: self.entries[k]["clock"]))
        return st

    def clear(self):
        """Vide la liste ; les notices de télémétrie, rares, sont gardées."""
        self.entries, self.changes = {}, self.changes + 1

    def kind(self, st):
        if "weather" in st:
            return "station météo"
        table, code = st["symbol"][:1], st["symbol"][1:2]
        if code == "_":
            return "station météo"
        name = "passerelle" if code == "a" and table not in "/" else SYMBOLS.get(code, "")
        return name + " LoRa" if table == "L" and name in ("relais", "passerelle") else name      # « L » en surimpression

    def telemetry(self, st):
        return telemetry_text(st["telemetry"], self.notices.get(st["call"], {})) if "telemetry" in st else ""

    def explain(self, st):
        """Traduction de la trame qui vient d'arriver : une ligne sous le texte brut, ou rien."""
        if "weather" in st["news"]:
            return "    météo : %s\n" % weather_text(st["weather"])
        if "telemetry" in st["news"]:
            return "    télémétrie : %s\n" % self.telemetry(st)
        return ""

    def label(self, st):
        """Texte du point sur la carte."""
        if "weather" in st:
            w = st["weather"]
            return "%s %s" % (st["call"], weather_text({k: w[k] for k in ("temperature", "humidity", "pressure", "wind", "direction") if k in w}))
        return (st["call"] + " " + st["comment"]).strip()


def bearing(here, there):
    """(distance en km, azimut en degrés)."""
    a, b, d = math.radians(here["lat"]), math.radians(there["lat"]), math.radians(there["lon"] - here["lon"])
    h = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(d / 2) ** 2
    azimuth = math.degrees(math.atan2(math.sin(d) * math.cos(b), math.cos(a) * math.sin(b) - math.sin(a) * math.cos(b) * math.cos(d))) % 360
    return 12742.0 * math.asin(math.sqrt(min(h, 1.0))), azimuth


__all__ = ["aprs_position", "parse", "weather", "telemetry", "mic_e", "weather_text", "wind_text", "rain_text", "StationBook", "bearing"]
