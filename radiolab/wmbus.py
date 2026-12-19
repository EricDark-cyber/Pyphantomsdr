"""Compteurs : lire SON PROPRE compteur d'eau, de chaleur ou de gaz (wireless M-Bus, 868,95 MHz).

But : contrôler soi-même l'index de son compteur, pour information (aucune valeur de preuve).

Trois règles, tenues par le programme lui-même
----------------------------------------------
1. UN SEUL COMPTEUR.  On donne l'identité de son compteur ; toute trame d'un autre émetteur est
   abandonnée dès ses 10 premiers octets (voir radiolab/dsp/wmbus.py) : elle n'est ni démodulée
   en entier, ni gardée, ni affichée, ni écrite sur le disque.  Seul un nombre « ignorées » avance.
2. ÉCOUTE SEULE.  RadioLab ne sait pas émettre ; rien n'est à ouvrir ni à brancher sur le compteur.
3. PAS DE CONTOURNEMENT.  Si la trame est chiffrée (AES), on le dit et on s'arrête : la clé
   appartient au gestionnaire du compteur.

L'identité du compteur (classe Meter)
-------------------------------------
    "K24MB 004711"   l'inscription d'un compteur Diehl / Sappel (module IZAR) : une lettre, l'année,
                     deux lettres, puis le numéro à 6 chiffres.  Ces compteurs émettent exactement
                     cette inscription dans leur adresse radio : on la retrouve donc sans tâtonner.
    "12345678"       sinon, les 8 chiffres (ou lettres A à F) de l'identifiant radio, souvent imprimé
                     sur le module ; c'est aussi l'écriture attendue par wmbusmeters.
Numéro inconnu ?  La classe MeterFinder le propose : antenne posée contre son compteur, elle ne
retient que l'émetteur le plus fort et ne l'annonce que s'il se détache nettement des autres.

Ce que RadioLab lit, et ce qu'il laisse à wmbusmeters
-----------------------------------------------------
    en-tête (fabricant, adresse, type)    toujours en clair : lu ici
    données en clair (EN 13757-3)         lues ici : volume, date...
    données chiffrées (AES)               arrêt
    données au format propre à Diehl      (PRIOS : IZAR R3/R4) non interprétées ici.  La trame
                                          contrôlée est donnée en hexadécimal ; le logiciel libre
                                          wmbusmeters sait l'interpréter (commande toute prête, ou
                                          appel automatique dès que wmbusmeters est détecté : PATH,
                                          dossier de l'exe, tools/wmbusmeters (voir tools/wmbusmeters/README.md).

Sans interface graphique
------------------------
    python -m radiolab.wmbus identifiant "K24MB 004711"
    python -m radiolab.wmbus chercher capture_IQ.wav        (numéro inconnu : l'émetteur le plus fort, antenne contre le compteur)
    python -m radiolab.wmbus lire capture_IQ.wav --compteur "K24MB 004711"
    python -m radiolab.wmbus convertir capture_IQ.wav capture.cu8      (format rtl_sdr, pour rtl_wmbus)
"""
import argparse
import collections
import json
import math
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from .dsp.filters import Mixer
from .dsp.wmbus import F_TC, WMBusDecoder
from .sources.iqfile import IQFileSource

DIEHL = ("DME", "EWT", "HYD", "SAP", "SPL")          # codes fabricant du groupe Diehl (Sappel, Hydrometer...)
RTL_RATE = 1_600_000                                 # débit attendu par rtl_wmbus

DEVICE_TYPES = {
    0x00: "autre", 0x01: "fioul", 0x02: "électricité", 0x03: "gaz", 0x04: "chaleur", 0x05: "vapeur",
    0x06: "eau chaude (30 à 90 °C)", 0x07: "eau", 0x08: "répartiteur de frais de chauffage", 0x09: "air comprimé",
    0x0A: "froid (retour)", 0x0B: "froid (départ)", 0x0C: "chaleur (départ)", 0x0D: "chaleur et froid",
    0x15: "eau très chaude (90 °C et plus)", 0x16: "eau froide", 0x17: "eau chaude et froide", 0x18: "pression",
    0x1A: "détecteur de fumée", 0x1B: "sonde d'ambiance", 0x28: "eaux usées", 0x31: "contrôleur de communication",
    0x32: "répéteur", 0x33: "répéteur", 0x36: "convertisseur radio", 0x37: "convertisseur radio",
}
SECURITY = {
    1: "propre au fabricant", 2: "DES", 3: "DES", 5: "AES-128 CBC", 7: "AES-128 CBC, clé dérivée",
    8: "AES-128 CTR", 9: "AES-128 GCM", 10: "AES-128 CCM",
}
_LABEL = re.compile(r"^([A-Z])(\d{2})([A-Z])([A-Z])(\d{6})$")


# ---------------------------------------------------------------- en-tête
def manufacturer_letters(frame):
    """Champ M (octets 2 et 3) -> les trois lettres du fabricant."""
    v = frame[2] | (frame[3] << 8)
    return "".join(chr(64 + ((v >> s) & 31)) for s in (10, 5, 0))


def diehl_layout(frame):
    """Variante de trame des compteurs du groupe Diehl, d'après les champs en clair ("" : trame ordinaire).

    "SAP PRIOS" : l'adresse porte l'inscription du compteur ; "PRIOS", "PRIOS SCR", "DONNEES" : le
    numéro du compteur est rangé après la version et le type (adresse permutée).
    """
    if len(frame) < 11 or manufacturer_letters(frame) not in DIEHL or frame[1] not in (0x44, 0x46):
        return ""
    sap, ci = manufacturer_letters(frame) == "SAP", frame[10]
    if 0xA0 <= ci <= 0xA7:
        return "SAP PRIOS" if sap else "PRIOS"
    if ci == 0xB0 and sap:
        return "SAP PRIOS"
    if 0xB1 <= ci <= 0xB3:
        return "PRIOS SCR"
    if ci == 0x71 or (ci == 0x7A and len(frame) >= 15 and frame[14] & 0x10):
        return "DONNEES"
    return ""


def label_address(label):
    """Inscription Diehl « K24MB 004711 » -> (6 octets d'adresse attendus, masque des bits connus).

    Les 6 octets, lus comme un seul nombre (octet faible en premier), rangent : le nombre « année
    puis numéro » (24004711) sur 26 bits, 3 bits dont on ne connaît pas l'usage (ignorés par le
    masque), puis 5 bits par lettre, la dernière d'abord (A = 1 ... Z = 26).
    """
    m = _LABEL.match(re.sub(r"[^0-9A-Za-z]", "", str(label)).upper())
    if not m:
        raise ValueError("inscription attendue : une lettre, 2 chiffres, 2 lettres, 6 chiffres (ex. K24MB 004711)")
    first, year, second, third, serial = m.groups()
    value = int(year) * 1_000_000 + int(serial)
    if value >= 1 << 26:
        raise ValueError("année trop grande pour ce codage")
    a, b, c = (ord(ch) - 64 for ch in (first, second, third))
    address = bytes((value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF,
                     ((value >> 24) & 0x03) | ((c & 0x07) << 5),
                     ((a & 1) << 7) | (b << 2) | (c >> 3),
                     a >> 1))
    return address, bytes((0xFF, 0xFF, 0xFF, 0xE3, 0xFF, 0x0F))


def address_label(address):
    """Opération inverse : 6 octets d'adresse d'une trame SAP PRIOS -> inscription « K24MB 004711 »."""
    address = bytes(address)
    digits = "%08d" % (address[0] | (address[1] << 8) | (address[2] << 16) | ((address[3] & 3) << 24))
    letters = [((address[5] & 0x0F) << 1) | (address[4] >> 7), (address[4] >> 2) & 0x1F, ((address[4] & 3) << 3) | (address[3] >> 5)]
    if not all(1 <= v <= 26 for v in letters):
        return ""
    a, b, c = (chr(64 + v) for v in letters)
    return "%s%s%s%s %s" % (a, digits[:2], b, c, digits[2:])


class Meter:
    """L'identité de MON compteur, et le filtre qui écarte tous les autres."""

    def __init__(self, text):
        clean = re.sub(r"[^0-9A-Za-z]", "", str(text)).upper()
        if _LABEL.match(clean):
            self.kind = "inscription"
            self.address, self.mask = label_address(clean)
            self.radio_id = self.address[3::-1].hex()
            self.name = address_label(self.address)
        elif re.fullmatch(r"[0-9A-F]{8}", clean):
            self.kind = "identifiant"
            self.radio_id = clean.lower()
            self.name = clean
        else:
            raise ValueError("identité du compteur non reconnue : donner l'inscription Diehl (ex. K24MB 004711) "
                             "ou les 8 caractères de l'identifiant radio")
        self._id = bytes.fromhex(self.radio_id)[::-1]

    def describe(self):
        if self.kind == "inscription":
            return "compteur %s (identifiant radio attendu : %s)" % (self.name, self.radio_id)
        return "compteur d'identifiant radio %s" % self.radio_id

    def matches_header(self, header):
        """Premier tri, sur les 10 premiers octets (L, C, M, A) : est-ce peut-être mon compteur ?"""
        header = bytes(header)
        if len(header) < 10:
            return False
        if self.kind == "inscription":
            return all((header[4 + i] ^ self.address[i]) & self.mask[i] == 0 for i in range(6))
        return header[4:8] == self._id or (manufacturer_letters(header) in DIEHL and header[6:10] == self._id)

    def matches_frame(self, frame):
        """Contrôle exact, sur la trame entière : est-ce bien mon compteur ?"""
        frame = bytes(frame)
        if len(frame) < 11:
            return False
        if self.kind == "inscription":
            return self.matches_header(frame)
        return frame_id(frame) == self.radio_id


def frame_id(frame):
    """Identifiant radio (8 caractères) d'une trame, tel que l'écrit wmbusmeters."""
    if diehl_layout(frame) in ("PRIOS", "PRIOS SCR", "DONNEES"):
        return bytes(frame[9:5:-1]).hex()
    return bytes(frame[7:3:-1]).hex()


def driver_for(frame):
    """Pilote wmbusmeters pour cette trame : 'izarv2' pour un fabricant du groupe Diehl
    (trames PRIOS : la détection auto peut hésiter entre pilotes proches), 'auto' sinon."""
    try:
        return "izarv2" if manufacturer_letters(bytes(frame)) in DIEHL else "auto"
    except Exception:
        return "auto"


# ------------------------------------------------------- données en clair
def _bcd(raw):
    value = 0
    for b in reversed(bytes(raw)):
        if (b >> 4) > 9 or (b & 15) > 9:
            return None
        value = value * 100 + (b >> 4) * 10 + (b & 15)
    return value


def _date(raw):
    """Date de la norme (type G, 2 octets) ou date et heure (type F, 4 octets) -> texte."""
    if len(raw) == 2:
        d, m, y = raw[0] & 0x1F, raw[1] & 0x0F, ((raw[0] & 0xE0) >> 5) | ((raw[1] & 0xF0) >> 1)
        return "%04d-%02d-%02d" % (2000 + y, m, d)
    if len(raw) == 4:
        d, m, y = raw[2] & 0x1F, raw[3] & 0x0F, ((raw[2] & 0xE0) >> 5) | ((raw[3] & 0xF0) >> 1)
        return "%04d-%02d-%02d %02d:%02d" % (2000 + y, m, d, raw[1] & 0x1F, raw[0] & 0x3F)
    return ""


_QUANTITIES = (                      # (premier VIF, dernier VIF, grandeur, unité, exposant de 10 pour le premier)
    (0x00, 0x07, "énergie", "Wh", -3), (0x08, 0x0F, "énergie", "J", 0), (0x10, 0x17, "volume", "m³", -6),
    (0x18, 0x1F, "masse", "kg", -3), (0x28, 0x2F, "puissance", "W", -3), (0x38, 0x3F, "débit", "m³/h", -6),
    (0x58, 0x5B, "température de départ", "°C", -3), (0x5C, 0x5F, "température de retour", "°C", -3),
    (0x60, 0x63, "écart de température", "K", -3), (0x64, 0x67, "température extérieure", "°C", -3),
    (0x68, 0x6B, "pression", "bar", -3),
)
_SIZES = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 6, 7: 8, 8: 0, 9: 1, 10: 2, 11: 3, 12: 4, 14: 6}     # octets de la valeur, selon le DIF


def parse_records(data):
    """Enregistrements de la norme EN 13757-3 (suite de DIF, VIF, valeur) -> liste de dictionnaires.

    DIF : taille et codage de la valeur, numéro de mémoire (0 = valeur actuelle, 1, 2... = relevés
    passés).  VIF : la grandeur et son échelle (0x13 = volume en litres, 0x6D = date et heure...).
    """
    data, i, out = bytes(data), 0, []
    while i < len(data):
        dif = data[i]
        i += 1
        if dif == 0x2F:                              # octet de remplissage
            continue
        if dif in (0x0F, 0x1F):                      # la suite est propre au fabricant
            out.append({"quantity": "données du fabricant", "text": "données du fabricant (%d octets)" % (len(data) - i)})
            break
        storage, function, field, shift, tariff = (dif >> 6) & 1, (dif >> 4) & 3, dif & 15, 1, 0
        more = dif & 0x80
        while more and i < len(data):
            dife = data[i]
            i += 1
            storage |= (dife & 0x0F) << shift
            tariff |= ((dife >> 4) & 3) << (2 * ((shift - 1) // 4))
            shift += 4
            more = dife & 0x80
        if i >= len(data):
            break
        vif = data[i]
        i += 1
        if vif & 0x7F == 0x7C:                       # unité écrite en toutes lettres
            n = data[i] if i < len(data) else 0
            i += 1 + n
        extra, more = [], vif & 0x80
        while more and i < len(data):
            extra.append(data[i])
            more = data[i] & 0x80
            i += 1
        if field == 13:                              # longueur variable
            if i >= len(data):
                break
            size = data[i]
            i += 1
            size = size if size < 0xC0 else (size - 0xC0 if size < 0xD0 else (size - 0xD0 if size < 0xE0 else (size - 0xE0 if size < 0xF0 else 0)))
        else:
            size = _SIZES.get(field)
        if size is None or i + size > len(data):
            break
        raw = data[i:i + size]
        i += size
        if field in (9, 10, 11, 12, 14):
            number = _bcd(raw)
        elif field == 5:
            number = float(np.frombuffer(raw, dtype="<f4")[0])
        elif field in (1, 2, 3, 4, 6, 7):
            number = int.from_bytes(raw, "little", signed=True)
        else:
            number = None
        rec = {"storage": storage, "tariff": tariff, "function": function, "vif": vif, "plain": not extra, "raw": raw.hex()}
        code = vif & 0x7F
        where = "" if storage == 0 else " (mémoire %d)" % storage
        for lo, hi, name, unit, exp in _QUANTITIES:
            if lo <= code <= hi and number is not None:
                value = number * 10.0 ** (exp + code - lo)
                rec.update(quantity=name, value=value, unit=unit, text="%s%s : %s %s" % (name, where, ("%.6f" % value).rstrip("0").rstrip("."), unit))
                break
        else:
            if code in (0x6C, 0x6D) and len(raw) in (2, 4):
                rec.update(quantity="date", value=_date(raw), text="date%s : %s" % (where, _date(raw)))
            elif code == 0x78 and number is not None:
                rec.update(quantity="numéro de fabrication", value=number, text="numéro de fabrication : %d" % number)
            else:
                rec.update(quantity="VIF 0x%02X" % vif, value=number, text="VIF 0x%02X%s : %s" % (vif, where, raw.hex()))
        out.append(rec)
    return out


# -------------------------------------------------------- interprétation
def interpret(frame):
    """Trame contrôlée (sans CRC) -> ce qu'on peut en dire sans rien contourner.

    Rend un dictionnaire : manufacturer, id, version, type, type_name, ci, layout, label, content
    ("clair", "chiffré", "propriétaire" ou "inconnu"), security, records, index_m3, note.
    """
    frame = bytes(frame)
    if len(frame) < 11:
        return {"manufacturer": "", "id": "", "c_field": None, "ci": None, "layout": "ordinaire", "label": "", "content": "inconnu",
                "security": "", "records": [], "index_m3": None, "note": "trame trop courte", "version": None, "type": None,
                "type_name": ""}
    layout = diehl_layout(frame)
    info = {"manufacturer": manufacturer_letters(frame), "id": frame_id(frame), "c_field": frame[1], "ci": frame[10],
            "layout": layout or "ordinaire", "label": "", "content": "inconnu", "security": "", "records": [],
            "index_m3": None, "note": ""}
    if layout == "SAP PRIOS":
        info.update(version=None, type=None, type_name="eau (module Diehl IZAR)", label=address_label(frame[4:10]))
    else:
        version, kind = (frame[4], frame[5]) if layout in ("PRIOS", "PRIOS SCR", "DONNEES") else (frame[8], frame[9])
        info.update(version=version, type=kind, type_name=DEVICE_TYPES.get(kind, "type 0x%02X" % kind))
    if layout:
        prios = (" PRIOS (CI 0xA2) : contenu brouillé par le LFSR du fabricant avec sa clé par défaut — "
                 "PyPhantom n'embarque aucune clé par défaut et ne le débrouille pas ; wmbusmeters, oui."
                 if frame[10] == 0xA2 else "")
        info.update(content="propriétaire", security="brouillage propre au fabricant",
                    note="Contenu au format propre à Diehl (%s).%s RadioLab ne l'interprète pas ; la trame "
                         "est donnée à wmbusmeters (détection auto), seul l'index en revient." % (layout, prios))
        return info
    i = 10
    while i < len(frame):                            # couches intermédiaires éventuelles, avant les données
        ci = frame[i]
        if ci == 0x8C:                               # liaison étendue, forme courte : 2 octets
            i += 3
        elif ci in (0x8D, 0x8F):                     # avec numéro de session : ses 3 bits forts annoncent un chiffrement
            at = i + 3 if ci == 0x8D else i + 11
            if at + 4 > len(frame):
                break
            if (int.from_bytes(frame[at:at + 4], "little") >> 29) & 7:
                info.update(content="chiffré", security="AES-128 CTR (couche liaison)",
                            note="Trame chiffrée (AES) : la clé appartient au gestionnaire du compteur. On s'arrête là.")
                return info
            i += 9 if ci == 0x8D else 17
        elif ci == 0x8E:
            i += 11
        elif ci == 0x90 and i + 1 < len(frame):      # couche d'authentification : un octet de longueur puis son contenu
            i += 2 + frame[i + 1]
        else:
            break
    if i >= len(frame):
        info["note"] = "trame sans données"
        return info
    ci = frame[i]
    info["ci"] = ci
    if ci in (0x72, 0x7A):                           # en-tête long (12 octets) ou court (4 octets) : accès, état, configuration
        j = i + 1 + (8 if ci == 0x72 else 0)
        if j + 4 > len(frame):
            info["note"] = "trame trop courte"
            return info
        mode = frame[j + 3] & 0x1F                   # 5 bits du mot de configuration : le mode de sécurité
        if mode:
            info.update(content="chiffré", security="%s (mode %d)" % (SECURITY.get(mode, "chiffrement"), mode),
                        note="Trame chiffrée (%s, mode %d) : la clé appartient au gestionnaire du compteur. "
                             "On s'arrête là." % (SECURITY.get(mode, "chiffrement"), mode))
            return info
        body = frame[j + 4:]
    elif ci == 0x78:                                 # données sans en-tête
        body = frame[i + 1:]
    elif 0xA0 <= ci <= 0xB7:
        info.update(content="propriétaire", security="format propre au fabricant",
                    note="Contenu au format propre au fabricant %s (CI 0x%02X) : PyPhantom n'embarque aucune clé "
                         "par défaut et ne l'interprète pas ; la trame est donnée à wmbusmeters (détection auto)."
                         % (info["manufacturer"], ci))
        return info
    else:
        info["note"] = "type de contenu non interprété (CI 0x%02X) ; la trame peut être donnée à wmbusmeters." % ci
        return info
    info["content"] = "clair"
    info["security"] = "aucune"
    info["records"] = parse_records(body)
    for rec in info["records"]:
        if rec.get("quantity") == "volume" and rec["storage"] == 0 and rec["function"] == 0 and rec["tariff"] == 0 and rec["plain"]:
            info["index_m3"] = rec["value"]
            break
    info["note"] = "Données en clair." if info["records"] else "Données en clair, sans enregistrement reconnu."
    return info


def _candidate_dirs():
    """Dossiers où chercher l'exécutable wmbusmeters : dossier de l'exe, _internal
    (PyInstaller), racine du dépôt, tools/wmbusmeters/, cwd."""
    dirs = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(meipass)
    try:
        dirs.append(os.path.dirname(os.path.abspath(sys.argv[0] or ".")))
    except Exception:
        pass
    dirs.append(os.getcwd())
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du dépôt
    dirs.append(root)
    dirs.append(os.path.join(root, "tools", "wmbusmeters"))
    out, seen = [], set()
    for d in dirs:
        if d and d not in seen and os.path.isdir(d):
            seen.add(d)
            out.append(d)
    return out


def find_wmbusmeters(program=""):
    """Localise wmbusmeters : commande saisie d'abord, puis dossier de l'exe, _internal,
    racine du dépôt, tools/wmbusmeters/, cwd, et enfin le PATH. Chaîne vide si absent."""
    p = (program or "").strip().strip('"')
    if p:
        if os.path.isfile(p):
            return p
        w = shutil.which(p)
        return w or p
    names = ("wmbusmeters.exe", "wmbusmeters") if sys.platform == "win32" else ("wmbusmeters",)
    for d in _candidate_dirs():
        for n in names:
            c = os.path.join(d, n)
            if os.path.isfile(c):
                return c
    return shutil.which("wmbusmeters") or ""


KEY_RE = re.compile(r"^[0-9a-fA-F]{32}$")


def clean_key(key):
    """Clé AES-128 wMBus FOURNIE PAR LE GESTIONNAIRE au propriétaire du compteur
    (32 caractères hexadécimaux). Toute autre forme est refusée : on ne devine rien,
    aucune clé par défaut, aucun contournement."""
    k = (key or "").strip()
    return k.upper() if KEY_RE.match(k) else None


def wmbusmeters_command(frame, program="wmbusmeters", name="MonCompteur", key=None):
    """Commande wmbusmeters qui interprète cette trame, et elle seule
    (pilote : izarv2 pour les trames Diehl, auto sinon).
    `key` : clé AES fournie par le gestionnaire (32 hex) -> --key= ; sinon NOKEY."""
    frame = bytes(frame)
    program = (program or "").strip() or find_wmbusmeters() or "wmbusmeters"
    k = clean_key(key)
    tail = "--key=%s" % k if k else "NOKEY"
    return "%s --format=json %s %s %s %s %s" % (program, frame.hex().upper(), name, driver_for(frame), frame_id(frame), tail)


def run_wmbusmeters(program, frame, timeout=20.0, key=None):
    """Donne la trame à wmbusmeters (installé à part) et rend sa réponse (dictionnaire JSON).

    `program` : la commande qui lance wmbusmeters, par exemple "wmbusmeters" ou "wsl wmbusmeters"
    (ou la liste de ses mots).   `key` : clé AES-128 fournie par le gestionnaire (32 hex).
    Sans clé valide, une trame chiffrée est REFUSEE : on ne tente rien sur ce qui est chiffré.
    Avec la clé du gestionnaire (propriétaire du compteur), l'appel est légitime.
    Le pilote est choisi d'après la trame (izarv2 pour Diehl, auto sinon) ; si wmbusmeters
    ne connait pas ce pilote, on retombe sur auto.
    """
    frame = bytes(frame)
    k = clean_key(key)
    if interpret(frame)["content"] == "chiffré" and k is None:
        raise ValueError("trame chiffrée : on s'arrête là (il faudrait la clé fournie par le gestionnaire)")
    if not program:
        program = find_wmbusmeters()
    if not program:
        raise RuntimeError("wmbusmeters introuvable : l'installer (PATH) ou le placer à côté de "
                           "l'exe / dans tools\\wmbusmeters — voir tools/wmbusmeters/README.md")
    if isinstance(program, (list, tuple)):
        start = list(program)
    else:                                            # sous Windows on garde les barres obliques inverses des chemins
        start = [word.strip('"') for word in shlex.split(program, posix=(sys.platform != "win32"))]
    drivers = [driver_for(frame)]
    if drivers[0] != "auto":
        drivers.append("auto")                     # repli si cette version de wmbusmeters ne connait pas le pilote
    last = "wmbusmeters n'a rien répondu"
    for drv in drivers:
        args = start + ["--format=json", frame.hex().upper(), "MonCompteur", drv, frame_id(frame),
                        "--key=%s" % k if k else "NOKEY"]
        done = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # pas de fenêtre noire sous Windows
        for line in done.stdout.splitlines():
            if line.startswith("{"):
                return json.loads(line)
        last = (done.stderr or done.stdout or last).strip().splitlines()[-1]
        if drv == "auto" or "driver" not in last.lower():
            break
    raise RuntimeError(last)


# -------------------------------------------------------------- lecteur
class MeterReader:
    """Lecteur de MON compteur : le démodulateur wireless M-Bus, fermé par le filtre d'identité.

        r = MeterReader(fs, centre_hz, Meter("K24MB 004711"))
        r.start() ; r.feed(iq) ; ... ; r.stop()      # calcul dans un fil à part (interface)
        r.process(iq) ; r.flush()                    # ou calcul immédiat (fichiers, essais)
        r.take()                                     # relevés nouveaux ; r.readings : tous les relevés
    Un relevé est un dictionnaire : time, mode, format, crc_ok, level_db, snr_db, offset_hz, chip_rate,
    hex, id, label, manufacturer, type_name, content, security, index_m3, source, note, command.
    Les trames des autres émetteurs n'arrivent jamais jusqu'ici ; `others` en donne seulement le nombre.
    """

    def __init__(self, fs, center_hz, meter, program="", live=True, key=""):
        if not isinstance(meter, Meter):
            raise TypeError("donner l'identité du compteur à lire (classe Meter)")
        self.meter, self.live = meter, live
        self.program = list(program) if isinstance(program, (list, tuple)) else (program or "").strip()
        self.key = clean_key(key)                    # clé du gestionnaire uniquement ; jamais enregistrée
        self.decoder = WMBusDecoder(fs, center_hz, meter.matches_header, self._on_frame, meter.matches_frame)
        self.readings = collections.deque(maxlen=500)
        self._fresh = collections.deque()
        self._lock = threading.Lock()
        self._jobs = None
        self._answers = {}                           # trame (hex) -> réponse de wmbusmeters, pour ne pas le relancer

    # le calcul
    def start(self):
        self.decoder.start()

    def stop(self):
        self.decoder.stop()
        if self._jobs is not None:
            self._jobs.put(None)

    def feed(self, iq):
        self.decoder.feed(iq)

    def process(self, iq):
        self.decoder.process(iq)

    def flush(self):
        self.decoder.flush()

    @property
    def others(self):
        return self.decoder.others

    def take(self):
        with self._lock:
            out = list(self._fresh)
            self._fresh.clear()
        return out

    def status(self):
        d = self.decoder
        text = "%d trame(s) de mon compteur" % d.count
        if d.damaged:
            text += ", %d abîmée(s)" % d.damaged
        text += " ; %d d'autres émetteurs ignorée(s)" % d.others
        if d.dropped:
            text += " ; %d bloc(s) perdu(s) (ordinateur trop lent)" % d.dropped
        if d.count == 0 and d.damaged == 0 and d.others >= 20:
            text += ". Aucune ne porte l'identité indiquée : vérifier l'inscription, ou donner l'identifiant radio imprimé sur le module"
        return text

    # une trame de mon compteur
    def _on_frame(self, msg):
        frame = msg["frame"]
        reading = {"time": time.strftime("%H:%M:%S") if self.live else "+%.3f s" % msg["time_s"],
                   "mode": msg["mode"], "format": msg["format"], "crc_ok": msg["crc_ok"],
                   "level_db": msg["level_db"], "snr_db": msg["snr_db"], "offset_hz": msg["offset_hz"],
                   "chip_rate": msg["chip_rate"], "hex": "", "id": self.meter.radio_id, "label": "", "manufacturer": "",
                   "type_name": "", "content": "abîmée", "security": "", "index_m3": None, "source": "", "records": [],
                   "note": "Trame de mon compteur reçue avec des erreurs (contrôle CRC faux) : rien n'en est tiré. "
                           "Rapprocher l'antenne du compteur.", "command": ""}
        if msg["crc_ok"]:
            info = interpret(frame)
            reading.update(hex=frame.hex().upper(), id=info["id"], label=info.get("label", ""),
                           manufacturer=info.get("manufacturer", ""), type_name=info.get("type_name", ""),
                           content=info["content"], security=info["security"], index_m3=info["index_m3"],
                           records=[r["text"] for r in info["records"]], note=info["note"])
            if info["index_m3"] is not None:
                reading["source"] = "RadioLab"
            # chiffré : sans clé du gestionnaire, ni commande ni appel, on s'arrête là.
            # Avec la clé fournie par le gestionnaire (propriétaire), wmbusmeters peut lire :
            # la commande AFFICHEE reste en NOKEY (la clé ne part pas dans le presse-papiers),
            # seul l'appel automatique interne passe --key=.
            if info["content"] != "chiffré" or self.key:
                shown = " ".join(self.program) if isinstance(self.program, list) else (self.program or "").strip()
                prog = shown or find_wmbusmeters()          # champ « wmbusmeters » vide -> détection auto
                reading["command"] = wmbusmeters_command(frame, prog or "wmbusmeters")
                if prog and info["index_m3"] is None:       # index inconnu ici (ex. format Diehl CI 0xA2) -> wmbusmeters
                    self._ask(reading)
        with self._lock:
            self.readings.append(reading)
            self._fresh.append(reading)

    # appel facultatif de wmbusmeters, dans un fil à part
    def _ask(self, reading):
        if reading["hex"] in self._answers:
            self._apply(reading, self._answers[reading["hex"]])
            return
        if self._jobs is None:
            self._jobs = queue.Queue()
            threading.Thread(target=self._external, daemon=True).start()
        self._jobs.put(reading)

    def _external(self):
        while True:
            reading = self._jobs.get()
            if reading is None:
                return
            try:
                answer = run_wmbusmeters(self.program or find_wmbusmeters(), bytes.fromhex(reading["hex"]), key=self.key)
            except Exception as e:
                answer = {"error": "wmbusmeters : %s" % e}
            if len(self._answers) > 200:
                self._answers.clear()
            self._answers[reading["hex"]] = answer
            self._apply(reading, answer)

    @staticmethod
    def _apply(reading, answer):
        if "error" in answer:
            reading["note"] = answer["error"]
            return
        total = answer.get("total_m3")
        if isinstance(total, (int, float)):
            reading["index_m3"], reading["source"] = float(total), "wmbusmeters"
        keep = {k: v for k, v in answer.items() if k not in ("_", "name", "timestamp", "media")}
        reading["note"] = "wmbusmeters : " + ", ".join("%s = %s" % kv for kv in keep.items())


class MeterFinder:
    """Trouver l'identité de MON compteur par le signal le plus fort, quand son numéro radio est inconnu.

    L'antenne est posée CONTRE son compteur : il est alors, de loin, l'émetteur le mieux reçu.
      - De chaque salve on ne lit que l'en-tête (10 octets : fabricant et adresse) et on mesure le niveau.
      - On ne retient qu'UN émetteur à la fois : le plus fort.  Des autres il ne reste qu'un nombre, le
        meilleur niveau entendu ; leur adresse n'est ni gardée ni affichée.
      - Rien n'est annoncé avant 90 secondes d'écoute (le temps, pour chaque compteur du voisinage, d'émettre
        au moins une fois : sinon le premier entendu passerait pour le plus fort), ni tant que le plus fort ne
        se détache pas : entendu au moins 3 fois, 20 dB de signal/bruit, 10 dB de plus que tout autre émetteur
        (ou, s'il est le seul entendu, 30 dB de signal/bruit).
    Conseil : baisser le gain du récepteur.  Les compteurs lointains disparaissent alors, celui qui touche
    l'antenne reste très fort, et le récepteur ne sature pas.
      - Dès que c'est le cas, sa trame (et elle seule) est lue en entier pour connaître son identité exacte ;
        la recherche s'arrête alors et plus rien n'est lu.
    Le résultat (`found`) est une PROPOSITION.  Si son propre compteur est resté muet pendant l'écoute, le plus
    fort est celui d'un voisin : il faut donc vérifier (inscription du cadran ou du module ; ou bien éloigner
    l'antenne d'un mètre : le niveau de son compteur chute alors nettement, pas celui d'un voisin).

        f = MeterFinder(fs, centre_hz)
        f.start() ; f.feed(iq) ; ... ; f.stop()      # ou f.process(iq) ; f.flush()
        f.found      # None, ou un dictionnaire : identity (à donner à Meter), label, id, manufacturer,
                     # type_name, content, level_db, snr_db, count, margin_db
        f.status()   # où en est la recherche (sans aucune identité tant que rien n'est sûr)
    """
    MIN_COUNT, MIN_SNR_DB, MARGIN_DB, LISTEN_S = 3, 20.0, 10.0, 90.0
    ALONE_SNR_DB = 30.0              # signal/bruit exigé quand aucun autre émetteur ne permet de comparer

    def __init__(self, fs, center_hz, listen_s=None):
        self.decoder = WMBusDecoder(fs, center_hz, self._header, self._frame)
        self.listen_s = self.LISTEN_S if listen_s is None else float(listen_s)
        self.key = None                  # fabricant et adresse (8 octets) de l'émetteur le plus fort, lui seul
        self.levels, self.snrs = [], []  # ses niveaux (dBFS) et ses rapports signal/bruit (dB)
        self.other_db = None             # meilleur niveau de tous les autres émetteurs : un nombre, pas d'identité
        self.heard = 0                   # en-têtes valides entendus, tous émetteurs confondus
        self.found = None

    def start(self):
        self.decoder.start()

    def stop(self):
        self.decoder.stop()

    def feed(self, iq):
        self.decoder.feed(iq)

    def process(self, iq):
        self.decoder.process(iq)

    def flush(self):
        self.decoder.flush()

    @property
    def elapsed(self):
        """Durée de signal déjà examinée, en secondes."""
        return max(self.decoder.base / self.decoder.fs2, self.decoder.burst_time_s)

    def _level(self):
        return float(np.mean(self.levels)) if self.levels else None

    def _stands_out(self):
        """Le plus fort se détache-t-il assez pour être annoncé ?  Rend "" ou la raison de l'attente."""
        if len(self.levels) < self.MIN_COUNT:
            return "il faut l'entendre %d fois (un compteur émet toutes les 8 à 30 secondes)" % self.MIN_COUNT
        if self.elapsed < self.listen_s:
            return "encore %d s d'écoute, le temps que chaque compteur du voisinage ait pu émettre" % math.ceil(self.listen_s - self.elapsed)
        snr = float(np.mean(self.snrs))
        if snr < self.MIN_SNR_DB or (self.other_db is None and snr < self.ALONE_SNR_DB):
            return "signal trop faible pour être celui d'un compteur tout proche : poser l'antenne contre le compteur"
        if self.other_db is not None and self._level() - self.other_db < self.MARGIN_DB:
            return ("un autre émetteur est presque aussi fort (écart de %.0f dB seulement) : poser l'antenne contre le compteur%s"
                    % (self._level() - self.other_db, " et réduire le gain, le récepteur sature" if self._level() > -3.0 else ""))
        return ""

    def _header(self, header):
        """Appelée par le démodulateur avec l'en-tête de chaque salve.  Vrai : lire cette trame en entier."""
        if self.found is not None:
            return False                             # recherche terminée : plus rien n'est lu
        level, snr = self.decoder.burst_level_db, self.decoder.burst_snr_db
        key = bytes(header[2:10])
        self.heard += 1
        if key != self.key:
            mine = self._level()
            if mine is not None and level <= mine:   # un émetteur plus faible : on n'en garde que le niveau
                self.other_db = level if self.other_db is None else max(self.other_db, level)
                return False
            if mine is not None:                     # un émetteur plus fort prend la place ; de l'ancien, seul le niveau reste
                self.other_db = mine if self.other_db is None else max(self.other_db, mine)
            self.key, self.levels, self.snrs = key, [], []
        self.levels.append(level)
        self.snrs.append(snr)
        return self._stands_out() == ""

    def _frame(self, msg):
        """La trame entière de l'émetteur qui se détache : on n'en tire que son identité."""
        if not msg["crc_ok"] or self.found is not None:
            return                                   # abîmée : on attend la suivante
        info = interpret(msg["frame"])
        self.found = {"identity": info["label"] or info["id"], "label": info["label"], "id": info["id"],
                      "manufacturer": info["manufacturer"], "type_name": info["type_name"], "content": info["content"],
                      "level_db": round(self._level(), 1), "snr_db": round(float(np.mean(self.snrs)), 1), "count": len(self.levels),
                      "margin_db": None if self.other_db is None else round(self._level() - self.other_db, 1)}

    def describe(self):
        """Le résultat en une phrase (chaîne vide tant que rien n'est sûr)."""
        f = self.found
        if f is None:
            return ""
        name = "%s (identifiant radio %s)" % (f["label"], f["id"]) if f["label"] else "identifiant radio %s" % f["id"]
        apart = ("seul émetteur entendu, sans point de comparaison" if f["margin_db"] is None
                 else "%.0f dB au-dessus de tout autre émetteur" % f["margin_db"])
        kind = {"clair": "données en clair", "chiffré": "trames chiffrées", "propriétaire": "trames au format du fabricant"}.get(f["content"], "")
        return "Émetteur le plus fort : %s, fabricant %s, %s%s ; %.0f dBFS, signal/bruit %.0f dB, entendu %d fois, %s" % (
            name, f["manufacturer"], f["type_name"], ", " + kind if kind else "", f["level_db"], f["snr_db"], f["count"], apart)

    def status(self):
        if self.found is not None:
            return self.describe()
        if not self.levels:
            return "Recherche (%d s) : aucun compteur entendu pour l'instant. Poser l'antenne contre le compteur et patienter." % self.elapsed
        return "Recherche (%d s) : %d salve(s) de compteurs entendue(s) ; la plus forte à %.0f dBFS, signal/bruit %.0f dB, %d fois. Pas encore annoncée : %s." % (
            self.elapsed, self.heard, self._level(), float(np.mean(self.snrs)), len(self.levels),
            self._stands_out() or "elle se détache, on attend sa prochaine émission pour lire son identité")


def format_reading(r):
    """Un relevé sur une ligne, pour la console."""
    index = "index %.3f m³ (%s)" % (r["index_m3"], r["source"]) if r["index_m3"] is not None else r["content"]
    head = "%s  %s%s  %5.1f dBFS  S/B %4.1f dB  %s  %s" % (r["time"], r["mode"], r["format"] if r["mode"] == "C1" else "",
                                                          r["level_db"], r["snr_db"], r["label"] or r["id"], index)
    return head + ("\n    " + r["hex"] if r["hex"] else "")


# ------------------------------------------------------------- fichiers
def _open(path, sample_rate=None, center=None, block=262144):
    src = IQFileSource(path, loop=False, realtime=False, block=block, sample_rate=sample_rate)
    if center:
        src.center_hz = float(center)
    return src


def read_file(path, meter, sample_rate=None, center=None, program="", progress=None):
    """Cherche les trames de MON compteur dans un enregistrement I/Q (WAV ou .cf32).  Rend (relevés, lecteur).

    La fréquence centrale est lue dans le nom du fichier (« _868950000Hz ») ; à défaut, ou si `center`
    est donné, on la précise.  Sans indication, l'enregistrement est supposé centré sur 868,95 MHz.
    """
    src = _open(path, sample_rate, center)
    reader = MeterReader(src.sample_rate, src.center_hz or F_TC, meter, program, live=False)
    done = 0
    while True:
        block = src.read_block()
        if block is None:
            break
        reader.process(block)
        done += len(block)
        if progress is not None:
            progress(done / max(src.frames, 1))
    reader.flush()
    src.close()
    if reader._jobs is not None:                     # laisser wmbusmeters finir de répondre
        end = time.time() + 30
        while not reader._jobs.empty() and time.time() < end:
            time.sleep(0.05)
        time.sleep(0.2)
    return list(reader.readings), reader


def find_in_file(path, sample_rate=None, center=None, progress=None, listen_s=None):
    """Cherche l'émetteur le plus fort d'un enregistrement de 2 à 3 minutes fait antenne contre SON compteur.

    Rend le chercheur (MeterFinder) : son attribut `found` porte la proposition, `status()` l'explication.
    """
    src = _open(path, sample_rate, center)
    finder = MeterFinder(src.sample_rate, src.center_hz or F_TC, listen_s)
    done = 0
    while finder.found is None:
        block = src.read_block()
        if block is None:
            break
        finder.process(block)
        done += len(block)
        if progress is not None:
            progress(done / max(src.frames, 1))
    finder.flush()
    src.close()
    return finder


class Resampler:
    """Change le débit d'un signal dans un rapport de deux entiers (L / M), en flux.

    Principe : intercaler L - 1 zéros entre les échantillons, filtrer (passe-bas sous la moitié du
    plus petit des deux débits), garder un échantillon sur M.  On ne calcule que les sorties utiles :
    chacune est le produit de `taps` échantillons d'entrée par une des L « phases » du filtre.
    """

    def __init__(self, fs_in, fs_out, quality=8):
        g = math.gcd(int(fs_in), int(fs_out))
        self.L, self.M = int(fs_out) // g, int(fs_in) // g
        if self.L > 400:
            raise ValueError("rapport de débits trop compliqué (%d / %d)" % (self.L, self.M))
        self.K = int(math.ceil(quality * max(1.0, self.M / self.L))) * 2
        n = np.arange(self.K * self.L) - (self.K * self.L - 1) / 2
        cut = 0.45 * min(1.0, self.L / self.M) / self.L          # coupure, en fraction du débit intercalé
        h = 2 * cut * np.sinc(2 * cut * n) * np.kaiser(len(n), 8.0)
        h *= self.L / h.sum()
        self.phases = h.reshape(self.K, self.L).T[:, ::-1].astype(np.float32).copy()     # phases[p, j] s'applique à x[i - K + 1 + j]
        self.buf = np.zeros(self.K - 1, dtype=np.complex64)
        self.first = -(self.K - 1)                   # rang absolu de buf[0]
        self.n = 0                                   # rang de la prochaine sortie

    def process(self, x):
        if self.L == 1 and self.M == 1:
            return np.asarray(x, dtype=np.complex64)
        buf = np.concatenate([self.buf, np.asarray(x, dtype=np.complex64)])
        last = self.first + len(buf) - 1             # dernier échantillon d'entrée connu
        n_end = (last * self.L + self.L - 1) // self.M + 1     # sorties dont l'échantillon d'entrée le plus récent est connu
        if n_end <= self.n:
            self.buf = buf
            return np.zeros(0, dtype=np.complex64)
        ns = np.arange(self.n, n_end, dtype=np.int64)
        i = ns * self.M // self.L - self.first       # rang, dans buf, de l'échantillon le plus récent de chaque sortie
        p = ns * self.M % self.L
        out = np.empty(len(ns), dtype=np.complex64)
        for a in range(0, len(ns), 16384):           # par tranches, pour ne pas remplir la mémoire
            sl = slice(a, a + 16384)
            windows = buf[(i[sl] - self.K + 1)[:, None] + np.arange(self.K)[None, :]]
            out[sl] = np.einsum("nk,nk->n", windows, self.phases[p[sl]])
        self.n = n_end
        keep = min(max(int(n_end * self.M // self.L - self.first) - self.K + 1, 0), len(buf))
        self.buf = buf[keep:]
        self.first += keep
        return out


def to_rtlsdr(path, out_path, sample_rate=None, center=None, progress=None):
    """Convertit un enregistrement I/Q au format de rtl_sdr : 1,6 MS/s, octets non signés I, Q, I, Q...

    La sortie est centrée sur 868,95 MHz (ce qu'attend rtl_wmbus sans option).  Rend un texte de bilan.
    Attention : ce fichier contient tout ce qui a été capté, compteurs des voisins compris ; ne le
    donner à wmbusmeters qu'avec l'identifiant de SON compteur, et l'effacer après usage.
    """
    src = _open(path, sample_rate, center)
    shift = (F_TC - src.center_hz) if src.center_hz else 0.0
    if abs(shift) + 150e3 > src.sample_rate / 2:
        src.close()
        raise ValueError("868,95 MHz n'est pas dans la bande de cet enregistrement (centre %.3f MHz)" % (src.center_hz / 1e6))
    peak, done = 0.0, 0
    while True:                                      # premier passage : le niveau le plus fort, pour bien remplir les 8 bits
        block = src.read_block()
        if block is None:
            break
        peak = max(peak, float(np.abs(block.view(np.float32)).max()))
        done += len(block)
        if progress is not None:
            progress(0.25 * done / max(src.frames, 1))
    gain = 0.95 / peak if peak > 0 else 1.0
    src.rewind()
    mixer, resampler, done, written = Mixer(src.sample_rate), Resampler(src.sample_rate, RTL_RATE), 0, 0
    mixer.set_offset(shift)
    with open(out_path, "wb") as f:
        while True:
            block = src.read_block()
            if block is None:
                break
            y = resampler.process(mixer.process(block) if abs(shift) > 1.0 else block)
            u8 = np.clip(np.round(y.view(np.float32) * (gain * 127.5) + 127.5), 0, 255).astype(np.uint8)
            f.write(u8.tobytes())
            written += len(y)
            done += len(block)
            if progress is not None:
                progress(0.25 + 0.75 * done / max(src.frames, 1))
    src.close()
    return "%s : %.2f s à %.3f MS/s -> %s : %.2f s à 1,6 MS/s, centré sur 868,95 MHz%s" % (
        path, done / src.sample_rate, src.sample_rate / 1e6, out_path, written / RTL_RATE,
        "" if src.center_hz else " (fréquence centrale de l'enregistrement inconnue : supposée égale à 868,95 MHz)")


# --------------------------------------------------------------- console
def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m radiolab.wmbus",
                                description="Lecture de SON compteur (wireless M-Bus, 868,95 MHz) dans un enregistrement I/Q")
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("identifiant", help="montre l'adresse radio attendue pour une inscription Diehl")
    a.add_argument("compteur")
    a = sub.add_parser("lire", help="cherche les trames de mon compteur dans un enregistrement I/Q")
    a.add_argument("fichier")
    a.add_argument("--compteur", required=True, help="inscription Diehl (ex. \"K24MB 004711\") ou identifiant radio à 8 caractères")
    a.add_argument("--debit", type=float, help="débit d'un fichier .cf32 (sans en-tête), en échantillons par seconde")
    a.add_argument("--centre", type=float, help="fréquence centrale de l'enregistrement, en Hz (sinon lue dans le nom du fichier)")
    a.add_argument("--wmbusmeters", default="", help="commande qui lance wmbusmeters (ex. \"wsl wmbusmeters\") pour interpréter les trames Diehl")
    a = sub.add_parser("chercher", help="propose l'identité de l'émetteur le plus fort (enregistrement de 2 à 3 min, antenne contre SON compteur)")
    a.add_argument("fichier")
    a.add_argument("--debit", type=float)
    a.add_argument("--centre", type=float)
    a.add_argument("--ecoute", type=float, help="durée d'écoute avant toute annonce, en secondes (90 par défaut)")
    a = sub.add_parser("convertir", help="convertit un enregistrement au format rtl_sdr (1,6 MS/s, 8 bits) pour rtl_wmbus")
    a.add_argument("fichier")
    a.add_argument("sortie")
    a.add_argument("--debit", type=float)
    a.add_argument("--centre", type=float)
    args = p.parse_args(argv)

    def progress(x, state=[-1]):
        step = int(x * 20)
        if step != state[0]:
            state[0] = step
            print("\r%3d %%" % (5 * step), end="", file=sys.stderr, flush=True)

    try:
        if args.action == "identifiant":
            m = Meter(args.compteur)
            print(m.describe())
            if m.kind == "inscription":
                print("adresse radio attendue (6 octets) : %s" % m.address.hex(" ").upper())
            print("pour wmbusmeters : wmbusmeters --format=json <trame> MonCompteur auto %s NOKEY" % m.radio_id)
            return 0
        if args.action == "chercher":
            finder = find_in_file(args.fichier, args.debit, args.centre, progress, args.ecoute)
            print("\r" + finder.status())
            if finder.found is not None:
                print("C'est une proposition : à comparer avec l'inscription du cadran ou du module. Si c'est bien votre compteur :")
                print("    python -m radiolab.wmbus lire %s --compteur \"%s\"" % (args.fichier, finder.found["identity"]))
            return 0
        if args.action == "convertir":
            print("\r" + to_rtlsdr(args.fichier, args.sortie, args.debit, args.centre, progress))
            return 0
        meter = Meter(args.compteur)
        readings, reader = read_file(args.fichier, meter, args.debit, args.centre, args.wmbusmeters, progress)
        print("\r" + meter.describe())
        for r in readings:
            print(format_reading(r))
            if r["note"]:
                print("    " + r["note"])
            if r["command"] and r["index_m3"] is None:
                print("    " + r["command"])
        print(reader.status())
        return 0
    except (ValueError, OSError) as e:
        print("\nErreur : %s" % e, file=sys.stderr)
        return 2


__all__ = ["Meter", "MeterReader", "MeterFinder", "find_in_file", "interpret", "parse_records", "label_address", "address_label", "frame_id", "diehl_layout",
           "manufacturer_letters", "wmbusmeters_command", "run_wmbusmeters", "read_file", "to_rtlsdr", "Resampler", "format_reading"]

if __name__ == "__main__":
    raise SystemExit(main())
