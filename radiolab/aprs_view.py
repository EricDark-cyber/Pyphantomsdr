"""Tableau des stations APRS : une ligne par station entendue.  Rien ici ne dépend de Qt.

Les fiches viennent de radiolab/dsp/aprs.py (StationBook).
"""
import time

from .dsp.aprs import bearing, rain_text, wind_text
from .sensors_view import dew_point, since

APRS_COLUMNS = ("Station", "Type", "Distance", "Azimut", "Température", "Humidité", "Point de rosée", "Pression", "Vent", "Pluie", "Télémétrie, texte",
                "Niveau", "Reçue par", "Vu il y a", "Reçues")
SILENT_S = 3600.0                                                 # au-delà, la ligne est grisée (une station émet toutes les 10 à 30 minutes)


def _dec(value, digits=1):
    return ("%.*f" % (digits, value)).replace(".", ",")


def _cells(st, book, here, now):
    """Une ligne : (texte, clé de tri) par colonne."""
    w, age = st.get("weather", {}), now - st["clock"]
    t, h = w.get("temperature"), w.get("humidity")
    dew = dew_point(t, h)
    far, azimuth = bearing(here, st) if here is not None and "lat" in st else (None, None)
    notes = [book.telemetry(st), st["comment"], st.get("status", "")]
    if st.get("altitude"):
        notes.append("altitude %d m" % st["altitude"])
    if st.get("speed"):
        notes.append("%d km/h" % st["speed"])
    text, kind = " — ".join(n for n in notes if n), book.kind(st)
    heard = "directe" if st.get("direct") else st.get("via") or "un relais"
    return ((st["call"], st["call"]), (kind, kind or None),
            ("" if far is None else "%s km" % _dec(far, 0 if far >= 10 else 1), far),
            ("" if azimuth is None else "%d°" % azimuth, azimuth),
            ("" if t is None else "%s °C" % _dec(t), t),
            ("" if h is None else "%d %%" % h, h),
            ("" if dew is None else "%s °C" % _dec(dew), dew),
            ("" if "pressure" not in w else "%s hPa" % _dec(w["pressure"]), w.get("pressure")),
            (wind_text(w), w.get("wind")),
            (rain_text(w), w.get("rain_24h", w.get("rain_day", w.get("rain_1h")))),
            (text, text or None), ("" if "snr" not in st else "%+.0f dB" % st["snr"], st.get("snr")), (heard, heard), (since(age), age), ("%d" % st["received"], st["received"]))


def aprs_rows(book, here=None, column=None, reverse=False, now=None):
    """Tableau : liste de (textes, à signaler, muette depuis longtemps).  Sans colonne de tri : dans l'ordre de découverte."""
    now = time.time() if now is None else now
    lines = [(_cells(st, book, here, now), st) for st in sorted(list(book.entries.values()), key=lambda st: st["first"])]
    if column is not None:
        known = [x for x in lines if x[0][column][1] is not None]
        lines = sorted(known, key=lambda x: x[0][column][1], reverse=reverse) + [x for x in lines if x[0][column][1] is None]
    return [([text for text, _ in cells], False, now - st["clock"] > SILENT_S) for cells, st in lines]


__all__ = ["APRS_COLUMNS", "aprs_rows"]
