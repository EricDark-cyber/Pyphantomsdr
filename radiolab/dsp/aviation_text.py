"""Retrouver un message météo (METAR, SIGMET, AIRMET) dans le texte des autres décodeurs.

Le texte arrive de deux façons :
  - en continu, une lettre ou quelques lettres à la fois (RTTY, NAVTEX, PSK, morse, Olivia) ;
  - par blocs entiers (ACARS, HFDL), chacun précédé de l'avion concerné.  Un message long y est coupé en blocs de
    220 caractères, parfois au milieu d'un mot, et les blocs de plusieurs avions s'entremêlent.
Ici chaque provenance a sa propre mémoire.  Un message n'est rendu qu'une fois, quand sa fin est reçue (« = », un autre
message, une ligne vide) ou quand plus rien n'arrive.
"""
import re
import time

_ACARS = re.compile(r"^(\? )?ACARS  (\S+)  étiquette (.{0,2}?)  bloc (\S*) {1,2}(.*?)(?:  \[[\d,.]+ MHz\])?$", re.S)
_HFDL = re.compile(r"^HFDL  (.+? → .+?)  (?:ACARS  )?(?:(\S+)  étiquette \S*  )?(?:vol \S+  )?(.*?)(?:  \[\d+ bit/s[^\]]*\])?$", re.S)
_VDL2 = re.compile(r"^(?:\d\d:\d\d:\d\d  )?VDL2 météo  (\S+)  (.*)$", re.S)
_DOWNLINK = re.compile(r"^[A-Z]\d\d[A-Z][A-Z0-9]{2}\d{4}\s*")      # numéro de message et vol, répétés en tête de chaque bloc
_CODE = re.compile(r"^(?:[NS]\d{2,4}|[EW]\d{3,5}|(?:SFC/)?FL\d{3}(?:/\d{3})?|SFC/\d{4}(?:FT|M)|\d{6}/\d{6}|\d{6}Z|\d{4}Z|[QA]\d{4}|"
                   r"\d{1,3}(?:KT|NM|KM)|\d{5}(?:G\d\d)?KT|M?\d\d/M?\d\d|(?:FEW|SCT|BKN|OVC)\d{3}(?:CB|TCU)?|9999)$")
_WORDS = frozenset("""SIGMET AIRMET METAR SPECI VALID FIR UIR FIR/UIR SEV MOD HVY TURB ICE MTW TS TSGR OBSC EMBD FRQ SQL ISOL OCNL VA TC CB TCU
    CLD ERUPTION MT PSN OBS FCST AT AND WI OF LINE BTN WID APRX SFC TOP TOPS ABV BLW MOV STNR INTSF WKN NC CNL ENTIRE CENTRE
    NOSIG TEMPO BECMG CAVOK AUTO N S E W NE NW SE SW NNE ENE ESE SSE SSW WSW WNW NNW""".split())
OPEN, LINE, CLOSED = 0, 1, 2                                      # la suite peut venir ; une ligne entière est finie ; rien ne suivra
BLOCK = 220                                                       # caractères de texte dans un bloc ACARS, au plus


def unwrap(piece):
    """Morceau reçu -> (provenance, texte), ou None s'il ne faut pas s'y fier.  Provenance vide : texte en continu."""
    line = piece.strip("\r\n")
    m = _ACARS.match(line)
    if m:
        return None if m.group(1) else (m.group(2), m.group(5))    # « ? » : contrôle de bloc faux, pas de météo là-dessus
    m = _HFDL.match(line)
    if m:
        return m.group(2) or m.group(1), m.group(3)
    m = _VDL2.match(line)
    if m:                                                          # déjà isolé et complet
        return m.group(1), m.group(2)
    return "", piece


def join_blocks(first, second, last_length):
    """Recolle deux blocs.  Le décodeur ACARS retire les espaces du bord : on ne sait donc pas si la coupure tombe entre
    deux mots ou au milieu d'un seul.  On garde ce qui forme des mots connus ; à défaut, un bloc plein est coupé net."""
    def known(word):
        word = word.rstrip("=")
        return bool(_CODE.match(word)) or word in _WORDS
    words = first.split() or [""]
    a, b = words[-1], (second.split() or [""])[0]
    apart = (known(a) or a in words[:-1]) + known(b)              # un mot déjà vu (l'indicatif de la région, surtout) est entier
    together = 2 * known(a + b)
    cut = together > apart if together != apart else last_length >= BLOCK
    return first + ("" if cut else " ") + second


class MessageFinder:
    """`scan(texte, fin)` -> (messages trouvés, texte à garder) ; c'est lui qui connaît la forme des messages.
    `fin` vaut OPEN, LINE ou CLOSED."""
    STREAM_S = 10.0                                                # silence après lequel un message en continu est fini
    BLOCK_S = 45.0                                                 # attente du bloc suivant d'un même avion
    KEEP = 3000

    def __init__(self, scan):
        self.scan = scan
        self.sources = {}                                          # provenance -> [texte, instant, longueur du dernier bloc]

    def feed(self, text, now=None):
        """[(provenance, message)] terminés par ce morceau de texte."""
        now = time.monotonic() if now is None else now
        found = self.poll(now)
        lines = text.splitlines(True)
        pieces = lines if any(unwrap(ln) is None or unwrap(ln)[0] for ln in lines) else [text]
        for piece in pieces:
            got = unwrap(piece)
            if got is None or not got[1]:
                continue
            source, body = got
            body = body.upper()
            old = self.sources.get(source)
            if source:
                size = len(body)
                body = _DOWNLINK.sub("", body, count=1)
                kept = join_blocks(old[0], body, old[2]) if old and old[0].strip() else body
                end = CLOSED if size < BLOCK - 20 else OPEN        # un bloc court est le dernier
            else:
                size, kept = 0, (old[0] if old else "") + body
                end = LINE if len(body) > 20 and body.endswith("\n") else OPEN
            messages, rest = self.scan(kept, end)
            found += [(source, m) for m in messages]
            if source and end == CLOSED:
                self.sources.pop(source, None)
            else:
                # un avion : tout le bloc est gardé, il peut finir au milieu du mot SIGMET
                self.sources[source] = [(kept if source and not messages else rest)[-self.KEEP:], now, size]
        return found

    def poll(self, now=None):
        """Rend les messages dont la suite n'est pas venue.  À appeler régulièrement."""
        now = time.monotonic() if now is None else now
        found = []
        for source, (text, since, _) in list(self.sources.items()):
            if now - since >= (self.BLOCK_S if source else self.STREAM_S):
                found += [(source, m) for m in self.scan(text, CLOSED)[0]]
                del self.sources[source]
        return found

    def clear(self):
        self.sources.clear()
