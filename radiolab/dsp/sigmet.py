"""SIGMET et AIRMET : avertissements météo pour les avions (orages, turbulence, givrage, cendres volcaniques...).

Forme d'un message (annexe 3 de l'OACI) :

    LFMM SIGMET 3 VALID 311600/312000 LFPW-                  région, type, numéro, validité (jour, heure, minute UTC), centre émetteur
    LFMM MARSEILLE FIR/UIR SEV TURB FCST WI N4430 E00400 - ...    région en clair, phénomène, observé ou prévu, zone
    SFC/FL100 STNR NC=                                       altitudes, déplacement, évolution

Ils arrivent en texte clair, surtout par l'ACARS et l'HFDL.
"""
import re

from .aviation_text import CLOSED, OPEN, MessageFinder

_HEAD = re.compile(r"(?<!\S)(?:([A-Z]{4})\s+)?(SIGMET|AIRMET)\s+((?:[A-Z]{3,8}\s+)?[A-Z]{0,2}\d{1,3}[A-Z]?|[A-Z]{1,8})\s+"
                   r"VALID\s+(\d{6})/(\d{6})\s+([A-Z]{4})(?:\s*[-–]+)?(?=\s|$)")
_END = re.compile(r"=|\bNNNN\b|\bZCZC\b|(?<!\S)(?:METAR|SPECI|TAF)\s+[A-Z]{3,4}\b|\n[ \t\r]*\n")
_START = re.compile(r"(?<!\S)(?:[A-Z]{4}\s+)?(?:SIGMET|AIRMET)\b[\s\S]{0,60}$")      # un en-tête qui n'est pas encore complet
_REGION = re.compile(r"^\s*([A-Z]{4})\s+([A-Z][A-Z .'/-]*?)\s+(FIR/UIR|FIR|UIR|CTA|UTA|ACC)\b\s*")
_LAST = re.compile(r"\b(?:NC|WKN|INTSF|STNR|\d{4}Z)\s*$")
LONGEST = 1500

_TS = {"OBSC": "masqués par la brume ou la fumée", "EMBD": "noyés dans les nuages", "FRQ": "fréquents", "SQL": "en ligne de grains",
       "ISOL": "isolés", "OCNL": "épars"}
_WX = {"BR": "brume", "FG": "brouillard", "RA": "pluie", "SN": "neige", "DZ": "bruine", "HZ": "brume sèche", "FU": "fumée",
       "DU": "poussière", "SA": "sable", "GR": "grêle", "GS": "petite grêle", "PL": "granules de glace", "SS": "tempête de sable",
       "DS": "tempête de poussière", "SG": "neige en grains", "SQ": "grains", "PO": "tourbillons de poussière", "VA": "cendres volcaniques",
       "FC": "trombe", "IC": "cristaux de glace"}
_FORCE = {"SEV": " forte", "MOD": " modérée", "HVY": " forte"}


def _clouds(m):
    what = {"CB": "cumulonimbus", "TCU": "cumulus bourgeonnants"}[m.group(2)]
    how = {"OBSC": "masqués", "EMBD": "noyés dans les nuages", "FRQ": "fréquents", "ISOL": "isolés", "OCNL": "épars"}[m.group(1)]
    return what + " " + how


# phénomènes, cherchés dans l'ordre et mot par mot (« VALENCIA » ne contient pas de cendres volcaniques)
_HAZARDS = (
    (r"\b(OBSC|EMBD|FRQ|SQL|ISOL|OCNL)\s+TS(GR)?\b", lambda m: "orages " + _TS[m.group(1)] + (", avec grêle" if m.group(2) else "")),
    (r"\bTS(GR)?\b", lambda m: "orages" + (" avec grêle" if m.group(1) else "")),
    (r"\bTC\s+(?!CENTRE)([A-Z0-9-]+)", lambda m: "cyclone tropical " + m.group(1).capitalize()),
    (r"\b(?:(SEV|MOD)\s+)?TURB\b", lambda m: "turbulence" + _FORCE.get(m.group(1), "")),
    (r"\b(?:(SEV|MOD)\s+)?ICE\b(\s*\(FZRA\))?", lambda m: "givrage" + {"SEV": " fort", "MOD": " modéré"}.get(m.group(1), "")
     + (" (pluie verglaçante)" if m.group(2) else "")),
    (r"\b(?:(SEV|MOD)\s+)?MTW\b", lambda m: "ondes de relief" + {"SEV": " fortes", "MOD": " modérées"}.get(m.group(1), "")),
    (r"\bHVY\s+DS\b", lambda m: "forte tempête de poussière"),
    (r"\bHVY\s+SS\b", lambda m: "forte tempête de sable"),
    (r"\bVA\s+(?:ERUPTION|CLD)\b(?:\s+MT\s+([A-Z]+))?", lambda m: "cendres volcaniques" + (" (%s)" % m.group(1).capitalize() if m.group(1) else "")),
    (r"\bRDOACT\s+CLD\b", lambda m: "nuage radioactif"),
    (r"\bSFC\s+(?:WIND|WSPD)\s+(?:(\d{3})/)?(\d{2,3})(KT|MPS)", lambda m: "vent au sol %s %s%s" % (
        m.group(2).lstrip("0"), {"KT": "kt", "MPS": "m/s"}[m.group(3)], " du %s°" % m.group(1) if m.group(1) else "")),
    (r"\bSFC\s+VIS\s+(\d{4})M?(?:\s+\(?([A-Z]{2})\)?(?=\s|$))?", lambda m: "visibilité au sol %d m" % int(m.group(1))
     + (" (%s)" % _WX[m.group(2)] if m.group(2) in _WX else "")),
    (r"\bMT\s+OBSC\b", lambda m: "relief masqué par les nuages"),
    (r"\b(BKN|OVC)\s+CLD\s+(SFC|\d+)/(?:ABV)?(\d+)(FT|M)", lambda m: "nuages bas %s, de %s à %s %s" % (
        {"BKN": "fragmentés", "OVC": "couvrant le ciel"}[m.group(1)], "0" if m.group(2) == "SFC" else str(int(m.group(2))), int(m.group(3)), m.group(4).lower())),
    (r"\b(OBSC|EMBD|FRQ|ISOL|OCNL)\s+(CB|TCU)\b", _clouds),
)
_LEVELS = (
    (r"\bSFC/(FL\d{3})\b", lambda m: "du sol au " + m.group(1)),
    (r"\bSFC/(\d{3,5})(FT|M)\b", lambda m: "du sol à %d %s" % (int(m.group(1)), m.group(2).lower())),
    (r"\bFL(\d{3})/(?:FL)?(\d{3})\b", lambda m: "du FL%s au FL%s" % (m.group(1), m.group(2))),
    (r"\b(\d{3,5})(?:FT)?/(\d{3,5})FT\b", lambda m: "de %d à %d ft" % (int(m.group(1)), int(m.group(2)))),
    (r"\b(\d{3,5})FT/FL(\d{3})\b", lambda m: "de %d ft au FL%s" % (int(m.group(1)), m.group(2))),
    (r"\bTOPS?\s+ABV\s+FL(\d{3})\b", lambda m: "sommet au-dessus du FL" + m.group(1)),
    (r"\bTOPS?\s+(?:BLW\s+|UP TO\s+)?FL(\d{3})(?:/(\d{3}))?\b", lambda m: "sommet au FL" + (m.group(2) or m.group(1))),
    (r"\bABV\s+FL(\d{3})\b", lambda m: "au-dessus du FL" + m.group(1)),
    (r"\bBLW\s+FL(\d{3})\b", lambda m: "sous le FL" + m.group(1)),
    (r"\bFL(\d{3})\b", lambda m: "FL" + m.group(1)),
)
_DIRECTIONS = {"N": "nord", "S": "sud", "E": "est", "W": "ouest"}


def _direction(code):
    """« NNE » -> « nord-nord-est »."""
    return "-".join(_DIRECTIONS[c] for c in code)


def _validity(start, stop):
    a, b = ("%s:%s" % (t[2:4], t[4:6]) for t in (start, stop))
    if start[:2] == stop[:2]:
        return "le %d de %s à %s UTC" % (int(start[:2]), a, b)
    return "du %d à %s au %d à %s UTC" % (int(start[:2]), a, int(stop[:2]), b)


def scan_sigmet(text, end=CLOSED):
    """(messages, texte à garder) : chaque message est un dictionnaire {head, body, complete}."""
    found, at = [], 0
    while True:
        head = _HEAD.search(text, at)
        if head is None:
            break
        follow = _HEAD.search(text, head.end())
        stop = _END.search(text, head.end(), follow.start() if follow else len(text))
        if stop:
            last, at, complete = stop.start(), (stop.end() if stop.group() == "=" else stop.start()), stop.group() == "="
        elif follow:
            last, at, complete = follow.start(), follow.start(), False
        elif end == CLOSED or len(text) - head.end() > LONGEST:
            last, at, complete = min(len(text), head.end() + LONGEST), min(len(text), head.end() + LONGEST), False
        else:                                                      # la suite peut encore arriver
            return found, text[head.start():]
        body = " ".join(text[head.end():last].split())
        if body:
            found.append({"head": head.groups(), "body": body, "complete": complete or bool(_LAST.search(body))})
    if end == CLOSED:
        return found, ""
    begin = _START.search(text, at)
    return found, text[begin.start():] if begin else text[max(at, len(text) - 12):]


def _build(hit):
    area, kind, number, start, stop, office = hit["head"]
    body = hit["body"]
    region = _REGION.match(body)
    fir = region.group(1) if region else area or office
    rest = body[region.end():] if region else body
    cancel = re.search(r"\bCNL\s+(SIGMET|AIRMET)\s+((?:[A-Z]{3,8}\s+)?[A-Z]{0,2}\d{1,3}[A-Z]?|[A-Z]{1,8})(?=\s|$)(?:\s+(\d{6}/\d{6}))?", rest)
    test = re.search(r"\b(?:TEST|EXER)\b", body)
    # le phénomène est nommé avant « observé » ou « prévu » ; ensuite viennent les lieux
    when = re.search(r"\b(OBS(?:\s+AND\s+FCST)?|FCST)\b", rest)
    named = rest[:when.start()] if when else rest
    hazards, left = [], named
    if not cancel:
        for pattern, name in _HAZARDS:
            m = re.search(pattern, left)
            if m:
                label = name(m)
                hazards.append(label[0].upper() + label[1:])
                left = left[:m.start()] + " " + left[m.end():]     # « EMBD TS » ne compte pas une seconde fois comme « TS »
    level = None
    for pattern, name in _LEVELS:
        m = None if cancel else re.search(pattern, rest)
        if m:
            level = name(m)
            break
    move = None
    if re.search(r"\bSTNR\b", rest):
        move = "stationnaire"
    else:
        m = re.search(r"\bMOV\s+([NSEW]{1,3})(?:\s+(\d{1,3})(?:-\d+)?(KT|KMH))?", rest)
        if m:
            move = "vers le %s" % _direction(m.group(1)) if m.group(1)[0] in "NS" else "vers l'%s" % _direction(m.group(1))
            if m.group(2):
                move += " à %d %s" % (int(m.group(2)), {"KT": "kt", "KMH": "km/h"}[m.group(3)])
    m = re.search(r"\b(INTSF|WKN|NC)\b", rest)
    change = {"INTSF": "se renforce", "WKN": "s'affaiblit", "NC": "sans changement"}[m.group(1)] if m else None
    zone = rest[when.end():].strip() if when else ""
    zone = re.split(r"\s*\b(?:SFC/|TOPS?\b|ABV\b|BLW\b|FL\d{3}|MOV\b|STNR\b|INTSF\b|WKN\b|NC\b|\d{3,5}(?:FT)?/\d{3,5}FT)", zone)[0]
    return {
        "kind": kind,
        "number": " ".join(number.split()),
        "valid": "%s/%s" % (start, stop),
        "validity": _validity(start, stop),
        "office": office,
        "fir": fir,
        "fir_name": region.group(2).title() if region else "",
        "hazards": hazards,
        "phenomenon": " ".join(named.split()),
        "observed": {"OBS": "observé", "FCST": "prévu"}.get(when.group(1), "observé et prévu") if when else None,
        "flight_level": level,
        "movement": move,
        "change": change,
        "zone": zone.strip(" -"),
        "cancels": None if not cancel else {"kind": cancel.group(1), "number": cancel.group(2), "valid": cancel.group(3)},
        "test": bool(test),
        "complete": hit["complete"],
        "raw": ("%s%s %s VALID %s/%s %s- %s" % (area + " " if area else "", kind, number, start, stop, office, body))[:600],
        "body": body,
    }


def parse_sigmet(text):
    """Analyse le premier SIGMET ou AIRMET d'un texte.  Retourne un dictionnaire, ou None."""
    found, _ = scan_sigmet(text.upper(), CLOSED)
    return _build(found[0]) if found else None


def format_sigmet(parsed):
    """Formate un SIGMET ou un AIRMET analysé."""
    if not parsed:
        return ""
    lines = ["%s %s  %s%s%s" % (parsed["kind"], parsed["number"], parsed["fir"], " " + parsed["fir_name"] if parsed["fir_name"] else "",
                                "  (ESSAI, à ignorer)" if parsed["test"] else "")]
    gone = parsed["cancels"]
    if gone:
        lines.append("  ANNULE le %s %s%s" % (gone["kind"], gone["number"], " (%s)" % _validity(*gone["valid"].split("/")) if gone["valid"] else ""))
    else:
        what = ", ".join(parsed["hazards"]) or parsed["phenomenon"] or "—"
        lines.append("  Phénomène%s : %s" % (" " + parsed["observed"] if parsed["observed"] else "", what))
        lines.append("  Altitude : %s" % (parsed["flight_level"] or "—"))
    lines.append("  Validité : %s" % parsed["validity"])
    if not gone:
        news = [t for t in (parsed["movement"], parsed["change"]) if t]
        if news:
            lines.append("  Évolution : " + ", ".join(news))
        if parsed["zone"]:
            lines.append("  Zone : " + parsed["zone"])
    if not parsed["complete"]:
        lines.append("  (la fin du message n'a pas été reçue)")
    return "\n".join(lines)


class SigmetCollector:
    """Collecte les SIGMET et AIRMET à partir d'un flux de texte : chaque message une seule fois."""

    def __init__(self, maxlen=30):
        self.messages = []
        self.maxlen = maxlen
        self._finder = MessageFinder(scan_sigmet)
        self._seen = {}                                            # message -> reçu en entier ?

    def _keep(self, hits):
        found = []
        for source, hit in hits:
            parsed = dict(_build(hit), source=source)
            key = (parsed["kind"], parsed["fir"], parsed["number"], parsed["valid"])
            if key in self._seen and (self._seen[key] or not parsed["complete"]):
                continue                                           # déjà lu ; une version entière remplace une version coupée
            self._seen[key] = parsed["complete"]
            while len(self._seen) > 300:
                self._seen.pop(next(iter(self._seen)))
            self.messages.append(parsed)
            found.append(parsed)
            if len(self.messages) > self.maxlen:
                self.messages.pop(0)
        return found

    def feed(self, text, now=None):
        """Ajoute du texte décodé et extrait les nouveaux messages."""
        return self._keep(self._finder.feed(text, now))

    def poll(self, now=None):
        """Messages dont la suite n'est pas venue : à appeler régulièrement."""
        return self._keep(self._finder.poll(now))

    def clear(self):
        self.messages.clear()
        self._seen.clear()
        self._finder.clear()
