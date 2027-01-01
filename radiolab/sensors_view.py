"""Capteurs météo 433 MHz : le tableau (une ligne par capteur) et le journal (un fichier par jour, pour un tableur).

Les mesures viennent de radiolab/dsp/sensors433.py.  Rien ici ne dépend de Qt.

Calculé, et non reçu : point de rosée, tendance, mini et maxi (depuis le début de l'écoute), pluie tombée depuis le début,
intervalle entre deux émissions.
"""
import math
import time

from .dsp.sensors433 import CENTER_HZ

SENSOR_COLUMNS = ("Modèle", "N°", "Canal", "Température", "Tendance", "Mini / maxi", "Humidité", "Point de rosée", "Pluie, vent, divers",
                  "Pile", "Niveau", "Fréquence", "Émet toutes les", "Vu il y a", "Reçus")
BATTERY = SENSOR_COLUMNS.index("Pile")
SILENT_S = 600.0                                                  # au-delà, la ligne est grisée
LOG_COLUMNS = ("Date", "Heure", "Modèle", "N°", "Canal", "Température (°C)", "Humidité (%)", "Point de rosée (°C)", "Pluie, compteur (mm)",
               "Vent (m/s)", "Rafales (m/s)", "Direction (°)", "Pression (hPa)", "Indice UV", "Pile", "Niveau (dB)", "Fréquence (MHz)")
LOG_EVERY_S = 600.0                                               # une mesure qui ne change pas : une ligne toutes les dix minutes


def _dec(value, digits=1):
    return ("%.*f" % (digits, value)).replace(".", ",")


def dew_point(temperature, humidity):
    """Point de rosée en °C (formule de Magnus), ou None."""
    if temperature is None or not humidity:
        return None
    a = math.log(humidity / 100.0) + 17.62 * temperature / (243.12 + temperature)
    return 243.12 * a / (17.62 - a)


def trend(past):
    """Variation de température en °C par heure sur la dernière heure écoulée, ou None avant un quart d'heure d'écoute."""
    past = list(past)
    if len(past) < 4:
        return None
    end = past[-1][0]
    recent = [p for p in past if end - p[0] <= 3600.0]
    span = end - recent[0][0]
    if span < 900.0:
        return None
    n = max(len(recent) // 4, 1)                                  # moyenne des premières et des dernières mesures : moins de saccades
    mean = lambda part: [sum(v) / len(part) for v in zip(*part)]
    (t0, v0), (t1, v1) = mean(recent[:n]), mean(recent[-n:])
    return (v1 - v0) / (t1 - t0) * 3600.0 if t1 > t0 else None


def period(gaps):
    """Secondes entre deux émissions, ou None.  Parmi les derniers écarts, un des plus courts : les longs ont sauté une émission."""
    gaps = sorted(list(gaps or ()))
    return gaps[len(gaps) // 4] if gaps else None


def since(seconds):
    """« 75 s », « 3 min », « 2 h 05 »."""
    seconds = max(seconds, 0.0)
    if seconds < 120:
        return "%d s" % seconds
    if seconds < 3600:
        return "%d min" % (seconds // 60)
    return "%d h %02d" % (seconds // 3600, seconds % 3600 // 60)


def _others(m):
    """Pluie, vent, pression, UV."""
    out = []
    if "rain" in m:
        fallen = m["rain"] - m.get("rain_first", m["rain"])
        out.append("pluie %s mm%s" % (_dec(m["rain"]), " (+%s)" % _dec(fallen) if fallen > 0 else ""))
    if "wind" in m:
        out.append("vent %s km/h" % _dec(3.6 * m["wind"], 0))
    if "gust" in m:
        out.append("rafales %s km/h" % _dec(3.6 * m["gust"], 0))
    if "direction" in m:
        out.append("de %s (%d°)" % (("N", "NE", "E", "SE", "S", "SO", "O", "NO")[int(m["direction"] / 45.0 + 0.5) % 8], m["direction"]))
    if "pressure" in m:
        out.append("%d hPa" % m["pressure"])
    if "uv" in m:
        out.append("UV %d" % m["uv"])
    return ", ".join(out)


def _cells(m, now):
    """Une ligne : (texte, clé de tri) par colonne.  Clé None : toujours à la fin."""
    t, h, rate = m.get("temperature"), m.get("humidity"), trend(m.get("past", ()))
    dew, every, age = dew_point(t, h), period(m.get("gaps")), now - m["clock"]
    values = [v for _, v in list(m.get("past", ()))]              # copie : l'écoute continue dans un autre fil
    low, high = (min(values), max(values)) if values else (None, None)
    arrow = "" if rate is None else ("→ stable" if abs(rate) < 0.5 else "%s %s%s °C/h" % ("↗" if rate > 0 else "↘", "+" if rate > 0 else "−", _dec(abs(rate))))
    battery = m.get("battery_ok")
    return ((m["model"], m["model"].lower()),
            ("%d" % m["id"] + (" (%d)" % m["twin"] if m.get("twin") else ""), m["id"]),
            ("%d" % m["channel"] if m.get("channel") else "", m.get("channel")),
            ("" if t is None else "%s °C" % _dec(t), t),
            (arrow, rate),
            ("" if low is None or high - low < 0.05 else "%s / %s" % (_dec(low), _dec(high)), low),
            ("" if h is None else "%d %%" % h, h),
            ("" if dew is None else "%s °C" % _dec(dew), dew),
            (_others(m), _others(m) or None),
            ("" if battery is None else "bonne" if battery else "FAIBLE", None if battery is None else int(battery)),
            ("%d dB" % round(m["level_db"]), m["level_db"]),
            (_dec((CENTER_HZ + m["offset_hz"]) / 1e6, 3), m["offset_hz"]),
            ("" if every is None else since(every), every),
            (since(age), age),
            ("%d" % m["received"], m["received"]))


def sensor_rows(sensors, column=None, reverse=False, now=None):
    """Tableau : liste de (textes, pile faible, muet depuis longtemps).  Sans colonne de tri : dans l'ordre de découverte."""
    now = time.time() if now is None else now
    lines = [(_cells(m, now), m) for m in sorted(sensors, key=lambda m: m["first"])]
    if column is not None:
        known = [x for x in lines if x[0][column][1] is not None]
        lines = sorted(known, key=lambda x: x[0][column][1], reverse=reverse) + [x for x in lines if x[0][column][1] is None]
    return [([text for text, _ in cells], m.get("battery_ok") is False, now - m["clock"] > SILENT_S) for cells, m in lines]


class SensorLog:
    """Journal : une ligne quand la mesure d'un capteur change, et au moins une toutes les dix minutes."""
    HEADER = ";".join(LOG_COLUMNS) + "\n"

    def __init__(self):
        self.last = {}                                            # capteur -> (heure, mesure) de la dernière ligne

    def lines(self, measures):
        """Mesures nouvelles -> {jour AAAAMMJJ : texte à ajouter au fichier de ce jour}."""
        days = {}
        for m in measures:
            key = (m["model"], m["id"], m.get("channel"), m.get("twin"))
            values = tuple(m.get(k) for k in ("temperature", "humidity", "rain", "wind", "gust", "direction", "pressure", "uv", "battery_ok"))
            when, old = self.last.get(key, (0.0, None))
            if values == old and m["clock"] - when < LOG_EVERY_S:
                continue
            self.last[key] = (m["clock"], values)
            at, t, h = time.localtime(m["clock"]), m.get("temperature"), m.get("humidity")
            number = lambda v, digits=1: "" if v is None else _dec(v, digits)
            battery = m.get("battery_ok")
            row = [time.strftime("%d/%m/%Y", at), time.strftime("%H:%M:%S", at), m["model"], "%d" % m["id"] + (" (%d)" % m["twin"] if m.get("twin") else ""),
                   "%d" % m["channel"] if m.get("channel") else "", number(t), number(h, 0), number(dew_point(t, h)), number(m.get("rain")), number(m.get("wind")),
                   number(m.get("gust")), number(m.get("direction"), 0), number(m.get("pressure"), 0), number(m.get("uv"), 0),
                   "" if battery is None else "bonne" if battery else "faible", number(m["level_db"], 0), number((CENTER_HZ + m["offset_hz"]) / 1e6, 3)]
            day = time.strftime("%Y%m%d", at)
            days[day] = days.get(day, "") + ";".join(row) + "\n"
        return days


__all__ = ["SENSOR_COLUMNS", "LOG_COLUMNS", "sensor_rows", "SensorLog", "dew_point", "trend", "period", "since"]
