"""Décodage et formatage des messages METAR / SPECI.

Les rapports METAR arrivent en texte clair par l'ACARS et l'HFDL, plus rarement en RTTY ou en morse.  Ce module
repère les messages dans le flux de texte et les formate de façon lisible.

Un METAR se lit groupe par groupe : il commence à « METAR » (ou directement à « LFML 311700Z 32025KT ») et se termine à
« = », à un autre message, ou au premier groupe qui n'en fait pas partie.
"""
import collections
import re

from .aviation_text import CLOSED, LINE, OPEN, MessageFinder

_WIND_RE = re.compile(r'(\d{3}|VRB)(\d{2,3})(G(\d{2,3}))?(KT|MPS)')
_VIS_RE = re.compile(
    r'(?<!\S)(CAVOK|\d{4}|M?\d+/\d+SM|(?:\d+\s+)?\d+/\d+SM|P?\d+SM)(?!\S)'
)
_TEMP_RE = re.compile(r'(M?\d{2})/(M?\d{2})?')
_QNH_RE = re.compile(r'(Q|A)(\d{4})')
_WEATHER_RE = re.compile(r'([+-]|VC)?(MI|BC|PR|DR|BL|SH|TS|FZ)?((?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PO|SQ|FC|SS|DS)*)')
_CLOUD_RE = re.compile(r'(FEW|SCT|BKN|OVC|VV)(\d{3}|///)(CB|TCU|///)?')
_ICAO_RE = re.compile(r'[A-Z]{4}')
_TIME_RE = re.compile(r'\d{6}Z')
# les autres groupes possibles : variation du vent, visibilité, piste, nuages absents, mer, états de piste, couleurs...
_OTHER_RE = re.compile(r'AUTO|COR|CAVOK|NSC|NCD|NSW|SKC|CLR|\d{3}V\d{3}|\d{4}(?:NDV|N|NE|E|SE|S|SW|W|NW)?|[PM]?\d+(?:/\d+)?SM|\d|'
                       r'R\d\d[LCR]?/\S+|/{2,6}(?:KT|CB|TCU)?|RE[A-Z]{2,8}|WS|ALL|RWY\d*[LCR]?|W(?:M?\d\d|//)/[SH]\S+|\d{8}|[QA]////|'
                       r'BLU|WHT|GRN|YLO1?|YLO2|AMB|RED|BLACK\S*')
_TREND = ("NOSIG", "BECMG", "TEMPO")
_TREND_RE = re.compile(r'(?:FM|TL|AT)\d{4}|\d{4}/\d{4}')
_STOP = ("METAR", "SPECI", "TAF", "SIGMET", "AIRMET", "NNNN", "ZCZC")

WEATHER = {"DZ": "bruine", "RA": "pluie", "SN": "neige", "SG": "neige en grains", "IC": "cristaux de glace", "PL": "granules de glace",
           "GR": "grêle", "GS": "petite grêle", "UP": "précipitation inconnue", "BR": "brume", "FG": "brouillard", "FU": "fumée",
           "VA": "cendres volcaniques", "DU": "poussière", "SA": "sable", "HZ": "brume sèche", "PO": "tourbillons de poussière",
           "SQ": "grains", "FC": "trombe ou tornade", "SS": "tempête de sable", "DS": "tempête de poussière"}
_WHOLE = {"TS": "orage", "SH": "averses", "FZFG": "brouillard givrant", "FZRA": "pluie verglaçante", "FZDZ": "bruine verglaçante",
          "MIFG": "brouillard mince", "BCFG": "bancs de brouillard", "PRFG": "brouillard sur une partie du terrain"}
_AMOUNT = {"FEW": "peu", "SCT": "épars", "BKN": "fragmentés", "OVC": "couvert"}


def _is_weather(token):
    m = _WEATHER_RE.fullmatch(token)
    return bool(m and (m.group(2) or m.group(3)))


def _known(token):
    if _WIND_RE.fullmatch(token) or _TEMP_RE.fullmatch(token) or _QNH_RE.fullmatch(token) or _CLOUD_RE.fullmatch(token):
        return True
    return bool(_OTHER_RE.fullmatch(token)) or _is_weather(token)


def _head(tokens, i):
    """Début de METAR au groupe i : (type, corrigé, terrain, heure, rang du groupe suivant), None, ou "?" s'il manque la suite."""
    k = i
    kind = tokens[k] if tokens[k] in ("METAR", "SPECI") else None
    k += kind is not None
    cor = k < len(tokens) and tokens[k] == "COR"
    k += cor
    if k >= len(tokens):
        return "?"
    if not _ICAO_RE.fullmatch(tokens[k]) or tokens[k] in _STOP:
        return None
    if k + 1 >= len(tokens):
        return "?"
    if not _TIME_RE.fullmatch(tokens[k + 1]):
        return None
    if kind is None:                                              # sans le mot METAR, le vent doit suivre (un TAF donne sa validité)
        j = k + 2
        while j < len(tokens) and tokens[j] in ("AUTO", "COR"):
            j += 1
        if j >= len(tokens):
            return "?"
        if not _WIND_RE.fullmatch(tokens[j]):
            return None
    return kind or "METAR", cor, tokens[k], tokens[k + 1], k + 2


def scan_metar(text, end=CLOSED):
    """(messages, texte à garder) : chaque message est un dictionnaire {kind, icao, time, cor, main, trend, remarks}."""
    spans = [(m.group(), m.start(), m.end()) for m in re.finditer(r"=|[^\s=]+", text)]
    tail = len(text)
    if end == OPEN and spans and spans[-1][2] == len(text) and spans[-1][0] != "=":
        tail = spans.pop()[1]                                     # le dernier groupe n'est peut-être pas fini
    tokens = [s[0] for s in spans]
    found, i, keep = [], 0, None
    while i < len(tokens):
        head = _head(tokens, i)
        if head is None:
            i += 1
            continue
        if head == "?":
            if end == OPEN or end == LINE:
                keep = spans[i][1]
                break
            i += 1
            continue
        kind, cor, icao, when, k = head
        parts, where, strange, pressure, done = {"main": [], "trend": [], "remarks": []}, "main", 0, False, False
        while k < len(tokens):
            t = tokens[k]
            if t == "=":
                done, k = True, k + 1
                break
            if t in _STOP or (_ICAO_RE.fullmatch(t) and _head(tokens, k) not in (None, "?")):
                done = True
                break
            if t == "RMK":
                where = "remarks"
            elif where != "remarks" and t in _TREND:
                where = "trend"
                parts[where].append(t)
            elif where == "remarks":
                parts[where].append(t)
            elif _known(t) or (where == "trend" and _TREND_RE.fullmatch(t)):
                parts[where].append(t)
                pressure = pressure or bool(_QNH_RE.fullmatch(t))
            else:                                                 # groupe inconnu : texte abîmé, ou fin du message
                strange += 1
                if pressure or strange > 2:
                    done = True
                    break
                parts[where].append(t)
            k += 1
        if not done and (end == OPEN or (end == LINE and not pressure)):
            keep = spans[i][1]
            break
        if sum(_known(t) for t in parts["main"]) >= 2:
            found.append({"kind": kind, "icao": icao, "time": when, "cor": cor or "COR" in parts["main"],
                          **{n: " ".join(v) for n, v in parts.items()}})
        i = max(k, i + 1)
    return found, text[tail if keep is None else keep:]


def weather_text(token):
    """Phénomène en français : « -SHRA » -> « averses de pluie (faible) »."""
    m = _WEATHER_RE.fullmatch(token)
    if not m or not (m.group(2) or m.group(3)):
        return token
    force, kind, rest = m.group(1), m.group(2) or "", m.group(3)
    codes = [rest[i:i + 2] for i in range(0, len(rest), 2)]
    names = " et ".join(WEATHER[c] for c in codes)
    if kind + rest in _WHOLE:
        text = _WHOLE[kind + rest]
    elif kind == "SH":
        text = "averses de " + names
    elif kind == "TS":
        text = "orage avec " + names
    elif kind == "FZ":
        text = names + " (verglaçant)"
    elif kind in ("DR", "BL"):
        text = "%s soulevée par le vent (%s)" % (names, "bas" if kind == "DR" else "haut")
    else:
        text = names
    return text + {"-": " (faible)", "+": " (fort)", "VC": " (à proximité)"}.get(force, "")


def _celsius(text):
    return None if not text else text.replace("M", "-") + "°C"


def _build(m):
    """Message repéré par scan_metar -> champs lisibles."""
    body = m["main"]
    groups = body.split()
    result = {"kind": m["kind"], "icao": m["icao"], "time": m["time"], "raw": "%s %s %s %s" % (m["kind"], m["icao"], m["time"], body),
              "corrected": m["cor"], "wind": None, "visibility": None, "temperature": None, "dewpoint": None, "qnh": None,
              "weather": [g for g in groups if _is_weather(g)], "clouds": [g for g in groups if _CLOUD_RE.fullmatch(g)],
              "trend": m["trend"], "remarks": m["remarks"]}

    wm = next((w for w in map(_WIND_RE.fullmatch, groups) if w), None)
    if wm:
        direction, speed, gust, unit = wm.group(1), wm.group(2), wm.group(4), wm.group(5)
        result["wind"] = f"{direction}° {speed}{unit}" + (f" G{gust}" if gust else "")

    vm = _VIS_RE.search(body)
    if vm:
        result["visibility"] = vm.group(1)

    tm = next((t for t in map(_TEMP_RE.fullmatch, groups) if t), None)
    if tm:
        result["temperature"], result["dewpoint"] = _celsius(tm.group(1)), _celsius(tm.group(2))

    qm = next((q for q in map(_QNH_RE.fullmatch, groups) if q), None)
    if qm:
        val = int(qm.group(2))
        result["qnh"] = f"{val} hPa" if qm.group(1) == "Q" else f"{val/100:.2f} inHg"
    return result


def parse_metar(text):
    """Extrait et analyse le premier message METAR/SPECI d'un texte.

    Retourne un dict avec les champs principaux, ou None si ce n'est pas un METAR.
    """
    found, _ = scan_metar(text.upper(), CLOSED)
    return _build(found[0]) if found else None


def _visibility_text(value):
    if value == "CAVOK":
        return "CAVOK (10 km ou plus, pas de nuage gênant)"
    if value and value.isdigit():
        metres = int(value)
        return "10 km ou plus" if metres == 9999 else "%g km" % (metres / 1000) if metres >= 5000 else "%d m" % metres
    return value or "—"


def _cloud_text(token):
    m = _CLOUD_RE.fullmatch(token)
    height = "" if not m.group(2).isdigit() else " à %d ft" % (int(m.group(2)) * 100)
    if m.group(1) == "VV":
        return "ciel invisible, visibilité verticale%s" % height.replace(" à", "")
    return _AMOUNT[m.group(1)] + height + {"CB": " (cumulonimbus)", "TCU": " (cumulus bourgeonnants)"}.get(m.group(3), "")


def format_metar(parsed):
    """Formate un METAR analysé en texte lisible."""
    if not parsed:
        return ""
    lines = [
        f"{parsed['kind']} {parsed['icao']}  {parsed['time']}" + ("  (corrigé)" if parsed.get("corrected") else ""),
        f"  Vent : {parsed['wind'] or '—'}",
        f"  Visibilité : {_visibility_text(parsed['visibility'])}",
        f"  Température : {parsed['temperature'] or '—'}  /  Point de rosée : {parsed['dewpoint'] or '—'}",
        f"  QNH : {parsed['qnh'] or '—'}",
    ]
    if parsed["weather"]:
        lines.append("  Phénomènes : " + " ; ".join(weather_text(w) for w in parsed["weather"]))
    if parsed.get("clouds"):
        lines.append("  Nuages : " + ", ".join(_cloud_text(c) for c in parsed["clouds"]))
    if parsed.get("trend"):
        lines.append("  Évolution : " + ("pas de changement notable" if parsed["trend"] == "NOSIG" else parsed["trend"]))
    return "\n".join(lines)


class MetarCollector:
    """Collecte les METAR à partir d'un flux de texte décodé : chaque message une seule fois."""

    def __init__(self, maxlen=50):
        self.messages = []
        self.maxlen = maxlen
        self._finder = MessageFinder(scan_metar)
        self._seen = collections.deque(maxlen=max(100, maxlen * 4))

    def _keep(self, hits):
        found = []
        for source, m in hits:
            key = (m["icao"], m["time"], " ".join(g for g in m["main"].split() if g != "COR"))
            if key in self._seen:                                 # déjà lu, même longtemps avant
                continue
            self._seen.append(key)
            parsed = dict(_build(m), source=source)
            self.messages.append(parsed)
            found.append(parsed)
            if len(self.messages) > self.maxlen:
                self.messages.pop(0)
        return found

    def feed(self, text, now=None):
        """Ajoute du texte décodé et extrait les nouveaux METAR."""
        return self._keep(self._finder.feed(text, now))

    def poll(self, now=None):
        """METAR dont la suite n'est pas venue : à appeler régulièrement."""
        return self._keep(self._finder.poll(now))

    def clear(self):
        self.messages.clear()
        self._finder.clear()
        self._seen.clear()
