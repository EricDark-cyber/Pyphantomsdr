"""Interface graphique (PySide6 + pyqtgraph) : spectre, cascade et réglages."""
import collections
import csv
import datetime
import html
import io
import os
import re
import sys
import threading
import time
import unicodedata
import zlib
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
pg.setConfigOptions(antialias=False, useOpenGL=True)

from .radio import Radio, MODES, load_config, save_config, allowed_decimations
from .dsp.receiver import IQ_ANALYSIS_MODES, LORA_MODES
from .dsp.hfdigi import DRAFTS, JS8_SUBMODES
from .dsp.olivia import FORMATS as OLIVIA_FORMATS
from .dsp.channels import ChannelBank, KINDS as CHANNEL_KINDS
from .dsp.radiosonde import RadiosondeListener
from .dsp.sensors433 import SensorListener
from .sensors_view import BATTERY, SENSOR_COLUMNS, SensorLog, sensor_rows
from .aprs_view import APRS_COLUMNS, aprs_rows
from .pace import Pace, Sampler, favour_radio, memory_mb, report
from .dsp.vdl2 import Vdl2Listener
from .sources.iqfile import IQFileSource
from .scanner import Scanner
from .bandplan import BANDS, COLORS, band_at
from .dsp.spectrum import WINDOWS, DEFAULT_WINDOW, TraceMemory
from .dsp.meshcore import RADIO_PRESETS, radio_preset
from .mapwindow import MapWindow
from . import meshdirectory
from .meshmap import LinkHistory, MeshPlaces, route
from .dsp.meshcore_channels import GUIDE_HASHTAGS, parse_channels, parse_regions
from .dsp.cascade import Cascade, FineMemory, memory_bins
from .dsp.pictures import write_png
from .dsp.metar import MetarCollector, format_metar
import math

def maidenhead_to_latlon(locator):
    """Convertit un locator Maidenhead (4 ou 6 caractères) en (lat, lon)."""
    locator = locator.upper().strip()
    if len(locator) < 4:
        return None
    try:
        lon = (ord(locator[0]) - ord('A')) * 20 - 180
        lat = (ord(locator[1]) - ord('A')) * 10 - 90
        lon += int(locator[2]) * 2
        lat += int(locator[3]) * 1
        if len(locator) >= 6:
            lon += (ord(locator[4]) - ord('A')) * 5 / 60
            lat += (ord(locator[5]) - ord('A')) * 2.5 / 60
        # Centre du carré
        lon += 1 if len(locator) < 6 else 2.5 / 60
        lat += 0.5 if len(locator) < 6 else 1.25 / 60
        return lat, lon
    except Exception:
        return None

def haversine_km(lat1, lon1, lat2, lon2):
    """Distance en km entre deux points (formule de Haversine)."""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1) * math.cos(p2) * math.sin(dl/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

MY_LOCATOR = "JN33ad"                                          # « Ma position » tant que l'utilisateur n'a rien écrit


def parse_place(text):
    """« 43.12, 5.93 » (latitude, longitude) ou un locator -> {lat, lon, note}, ou None."""
    text = str(text).strip()
    numbers = (re.fullmatch(r"([-+]?\d+(?:\.\d+)?)\s*[,;\s]\s*([-+]?\d+(?:\.\d+)?)", text)              # 43.12, 5.93
               or re.fullmatch(r"([-+]?\d+(?:,\d+)?)\s*[;\s]\s*([-+]?\d+(?:,\d+)?)", text))                 # 43,12 ; 5,93
    if numbers:
        lat, lon = (float(v.replace(",", ".")) for v in numbers.groups())
        return {"lat": lat, "lon": lon, "note": ""} if abs(lat) <= 90 and abs(lon) <= 180 else None
    found = maidenhead_to_latlon(text) if re.fullmatch(r"(?i)[A-R]{2}\d\d([A-X]{2})?", text) else None
    return found and {"lat": found[0], "lon": found[1], "note": "centre du carré %s, à %s km près" % (text, "4" if len(text) == 6 else "70")}


def locator_distance(locator, here):
    """« [JN18 640 km] » : distance de ma position au centre du carré, ou rien s'il manque l'un des deux."""
    there = maidenhead_to_latlon(locator) if locator else None
    if there is None or here is None:
        return ""
    return "  [%s %.0f km]" % (locator, haversine_km(here["lat"], here["lon"], there[0], there[1]))


def wspr_log_entry(line, distance, now, tuned):
    """Ligne de journal d'une balise WSPR : (jour AAAAMMJJ, texte), en temps universel.

    `line` commence par l'heure de sa période, mais n'arrive que deux minutes plus tard, après le calcul : la date et la
    fréquence sont celles de la période, même si minuit est passé ou si l'on a changé de bande depuis.  `tuned` : liste des
    (instant, fréquence) successifs du récepteur."""
    slot, rest = line.split(None, 1)
    minutes = int(slot[:2]) * 60 + int(slot[3:5])
    today = time.gmtime(now)
    begin = now - now % 60 - 60 * ((today.tm_hour * 60 + today.tm_min - minutes) % 1440)
    hz = tuned[0][1] if tuned else 0.0
    for at, value in tuned:
        if at <= begin + 56:                                  # milieu de l'émission
            hz = value
    day = time.gmtime(begin)
    return time.strftime("%Y%m%d", day), "%s %s  %.4f MHz  WSPR  %s%s\n" % (time.strftime("%Y-%m-%d", day), slot, hz / 1e6, rest, distance)


def find_locator(line):
    """Premier carré locator (4 ou 6 caractères) d'un message FT8/FT4 ou d'une balise WSPR, ou None.
    « RR73 » a la forme d'un locator mais veut dire « bien reçu, 73 » : on l'écarte."""
    for word in line.split():
        w = word.upper().strip(".,;")
        if w == "RR73" or len(w) not in (4, 6):
            continue
        if w[0] in "ABCDEFGHIJKLMNOPQR" and w[1] in "ABCDEFGHIJKLMNOPQR" and w[2].isdigit() and w[3].isdigit():
            if len(w) == 4 or (w[4].isalpha() and w[5].isalpha()):
                return w
    return None

from .dsp.sigmet import SigmetCollector, format_sigmet
from .dsp.adsb import decode_adsb_payload
try:
    from cpp_dsp.python_wrapper import ADSBDecoder, ACARSDecoder, AISDecoder
except ImportError:
    from .dsp.adsb import ADSBDecoder
    from .dsp.acars import ACARSDecoder
    from .dsp.ais import AISDecoder
from .dsp.modes import decode_mode_s
from .netcontrol import RigCtlServer, SerialCatServer
from . import planner
from . import wmbus as meters

from .widgets import *        # noqa: F401,F403  (constantes, thème et petits éléments d'interface)


LORA_APRS_HZ = 433_775_000.0                                   # fréquence européenne (sauf Royaume-Uni : 439,9125 MHz)
LORA_NAMES = {"LORA": "LoRa", "LORA_MESH": "LoRa MeshCore", "LORA_APRS": "LoRa APRS"}
MESH_COLUMNS = ("Nœud", "Type", "Niveau", "Distance", "Reçu", "Dernière fois", "Position", "Identifiant", "Signature")
# tri d'une colonne : (valeur à comparer, sens du premier clic : True = du plus grand au plus petit)
MESH_SORT = {0: (lambda e: e["name"].casefold(), False), 1: (lambda e: e["type"], False), 2: (lambda e: e["snr"], True),
             3: (lambda e: e["hops"], False), 4: (lambda e: e["count"], True), 5: (lambda e: e["last"], True),
             6: (lambda e: None if e["lat"] is None else e["lat"], True), 7: (lambda e: e["id"], False),
             8: (lambda e: e.get("signed") or None, True)}


def ago(seconds):
    """« il y a 5 min » : l'âge d'une réception, en clair."""
    s = max(float(seconds), 0.0)
    if s < 10:
        return "à l'instant"
    if s < 90:
        return "il y a %d s" % (10 * int(s // 10))
    if s < 5400:
        return "il y a %d min" % round(s / 60.0)
    if s < 129600:
        return "il y a %d h" % round(s / 3600.0)
    return "il y a %d j" % round(s / 86400.0)


def mesh_nodes(entries, sort=None, reverse=False):
    """Les nœuds MeshCore dans l'ordre du tableau (cent au plus) : le plus récent en premier, ou triés sur une colonne
    (`reverse` inverse le sens du premier clic).  Les cases vides vont toujours à la fin."""
    nodes = list(entries.values())[::-1]
    if sort in MESH_SORT:
        key, down = MESH_SORT[sort]
        known = sorted((e for e in nodes if key(e) is not None), key=key, reverse=down != bool(reverse))
        nodes = known + [e for e in nodes if key(e) is None]
    return nodes[:100]


NAME_ORIGINS = {"carte": "nom : carte publique", "main": "nom donné à la main", "annonce": "nom : annonce précédente"}


def mesh_rows(entries, sort=None, reverse=False, now=None):
    """Lignes du tableau des nœuds MeshCore."""
    now = time.time() if now is None else now
    rows = []
    for e in mesh_nodes(entries, sort, reverse):
        signed = e.get("signed")
        rows.append((e["name"], e["type"], "" if e["snr"] is None else "%+.0f dB" % e["snr"],
                     "" if e["hops"] is None else ("en direct" if e["hops"] == 0 else "%d relais" % e["hops"]),
                     str(e["count"]), ago(now - e["last"]),
                     "" if e["lat"] is None else "%.4f, %.4f" % (e["lat"], e["lon"]), e["id"][:8],
                     NAME_ORIGINS.get(e.get("origin"), "") if signed is None else ("annonce vérifiée" if signed else "annonce fausse")))
    return rows


CHAT_COLUMNS = ("Heure", "Canal", "De", "Message", "Reçu", "Région")
CHAT_COLORS = ("#7fd4ff", "#f6ad55", "#68d391", "#f687b3", "#b794f4", "#faf089", "#4fd1c5", "#fc8181")


def chat_color(channel):
    """Couleur d'un canal : toujours la même pour le même nom."""
    return CHAT_COLORS[zlib.crc32(channel.encode("utf-8")) % len(CHAT_COLORS)]


def chat_received(entry, label=str):
    """Comment un message a été reçu : la première réception, puis le nombre de répétitions par les relais.
    `label` donne le nom d'un relais d'après son code."""
    first = entry["receptions"][0]
    how = "en direct" if not first["hops"] else "via " + " > ".join(label(h) for h in first["hops"][-3:])
    if first["snr"] is not None:
        how += ", %+.0f dB" % first["snr"]
    more = len(entry["receptions"]) - 1
    return how + (" · %d répétition%s" % (more, "s" if more > 1 else "") if more else "")


def plain(text):
    """Texte sans accents ni majuscules, pour chercher."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(ch)).casefold()


def chat_select(entries, channel=None, needle="", limit=200):
    """Messages à montrer, le plus récent en dernier : ceux d'un canal, et/ou qui contiennent `needle` (texte, auteur)."""
    needle = plain(needle).strip()
    out = [e for e in list(entries.values()) if (not channel or e["channel"] == channel)
           and (not needle or needle in plain(e["text"]) or needle in plain(e["author"]))]
    return out[-limit:]


def chat_rows(entries, channel=None, needle="", label=str):
    """Lignes de la liste des messages MeshCore (les 200 derniers, le plus récent en bas)."""
    return [(time.strftime("%H:%M:%S", time.localtime(e["heard"])), e["channel"], e["author"], e["text"], chat_received(e, label), e["region"])
            for e in chat_select(entries, channel, needle)]


def chat_details(entry, label=str):
    """Infobulle d'un message : l'heure notée par l'émetteur et chacune des réceptions."""
    lines = ["Émis à %s (horloge de l'émetteur)" % time.strftime("%H:%M:%S le %d/%m/%Y", time.localtime(entry["sent"]))]
    for r in entry["receptions"]:
        how = "en direct" if not r["hops"] else "relayé par " + " > ".join(label(h) for h in r["hops"])
        lines.append("%s  %s%s" % (time.strftime("%H:%M:%S", time.localtime(r["time"])), how,
                                  "" if r["snr"] is None else ", %+.0f dB" % r["snr"]))
    if any(r["hops"] for r in entry["receptions"]):
        lines.append("Relais vus dans les paquets reçus — chemin non authentifié")
    return "\n".join(lines)


def chat_csv(selected, label=str):
    """Les messages en CSV (séparateur « ; », comme l'attend Excel en français)."""
    def cell(value):
        value = str(value)
        # Le texte vient de la radio : une case qui commence par = + - @ serait exécutée comme une formule par un tableur.
        return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value
    out = io.StringIO()
    writer = csv.writer(out, delimiter=";", lineterminator="\r\n")
    writer.writerow(("Reçu le", "Émis le", "Canal", "De", "Message", "Région", "Relais", "Niveau (dB)", "Réceptions"))
    stamp = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
    for e in selected:
        first = e["receptions"][0]
        writer.writerow((stamp(e["heard"]), stamp(e["sent"]), cell(e["channel"]), cell(e["author"]), cell(e["text"]), cell(e["region"]),
                         cell(" > ".join(label(h) for h in first["hops"]) or "en direct"),
                         "" if first["snr"] is None else ("%.1f" % first["snr"]).replace(".", ","), len(e["receptions"])))
    return out.getvalue()


def alert_words(text):
    """Mots à guetter dans les messages, séparés par des virgules."""
    return [w for w in (plain(p).strip() for p in str(text).replace(";", ",").split(",")) if w]


def has_word(text, words):
    """Un des mots figure-t-il, ENTIER, dans le texte ?  (« Eric » n'est pas dans « générique ».)"""
    text = plain(text)
    return any(re.search(r"(?<!\w)%s(?!\w)" % re.escape(w), text) for w in words)


def link_legend(history, idents, label, colors):
    """Légende HTML des courbes de niveau, avec les chiffres utiles pour comparer avant et après le repère."""
    lines = []
    for ident, color in zip(idents, colors):
        s = history.stats(ident)
        if s is None:
            continue
        text = "%d réception%s, médiane %+.0f dB (de %+.0f à %+.0f)" % (s["count"], "s" if s["count"] > 1 else "", s["median"], s["low"], s["high"])
        if s["before"] is not None:
            text += " — avant le repère : %s ; après : %s" % tuple(
                "rien" if middle is None else "%+.1f dB sur %d" % (middle, count) for count, middle in (s["before"], s["after"]))
        lines.append("<span style='color:%s'>●</span> <b>%s</b> : %s" % (color, html.escape(label(ident)), text))
    return "<br>".join(lines)


def headroom_text(margin, since=None):
    """Marge du convertisseur avant saturation, en clair : (texte, couleur)."""
    if margin is None:
        return "—", ""
    if margin < 1.0:
        return "SATURÉ : baisse le gain", "#fc8181"
    if since is not None and since < 60.0:
        return "%.0f dB, mais saturé il y a %d s : baisse un peu le gain" % (margin, since), "#f6ad55"
    if margin < 6.0:
        return "%.0f dB seulement (crête des 3 dernières secondes)" % margin, "#f6ad55"
    return "%.0f dB (crête des 3 dernières secondes)" % margin, ""


def alert_names(text):
    """Canaux qui déclenchent l'alerte sonore : noms séparés par des virgules, « # » et majuscules indifférents."""
    return {name.strip().lstrip("#").casefold() for name in str(text).replace(";", ",").split(",") if name.strip().lstrip("#")}


def is_alert(channel, names):
    return channel.lstrip("#").casefold() in names


FRAME_STATES = (("lue", "#68d391"), ("abîmée", "#fc8181"), ("sans CRC", "#f6ad55"), ("en-tête illisible", "#a0aec0"))


def frame_segments(frames, now, span=60.0, floor=-20.0):
    """Frise des trames LoRa : pour chaque état, les traits à dessiner (x : secondes avant maintenant ; y : niveau en dB).
    Une trame dont le niveau n'a pas pu être mesuré (en-tête illisible) est tracée tout en bas."""
    out = {state: ([], []) for state, _ in FRAME_STATES}
    for f in frames:
        if f["end"] < now - span or f["state"] not in out:
            continue
        x, y = out[f["state"]]
        level = floor if f["snr"] is None else max(float(f["snr"]), floor)
        x += [max(f["start"] - now, -span), min(f["end"] - now, 0.0)]
        y += [level, level]
    return {state: (np.array(x, dtype=np.float32), np.array(y, dtype=np.float32)) for state, (x, y) in out.items()}


METER_COLUMNS = ("Heure", "Mode", "Niveau", "S/B", "Compteur", "Index", "État")
METER_STATES = {"clair": "en clair", "chiffré": "chiffrée : arrêt", "propriétaire": "format Diehl (PRIOS) : lu par wmbusmeters",
                "abîmée": "abîmée (CRC faux)", "inconnu": "non interprétée"}


def meter_cells(r):
    """Les cases d'une ligne du tableau « Compteurs » pour un relevé de mon compteur."""
    index = "—" if r["index_m3"] is None else ("%.3f m³" % r["index_m3"]).replace(".", ",")
    state = METER_STATES.get(r["content"], r["content"])
    if r["index_m3"] is not None and r["source"] == "wmbusmeters":
        state = "lu par wmbusmeters"
    return [r["time"], r["mode"] + (" " + r["format"] if r["mode"] == "C1" else ""), "%.0f dBFS" % r["level_db"],
            "%.0f dB" % r["snr_db"], r["label"] or r["id"], index, state]


def meter_detail(r):
    """Le détail d'un relevé : explication, enregistrements lus, trame et commande."""
    lines = [r["note"]] + list(r["records"])
    if r["hex"]:
        lines.append("Trame (hex, sans CRC) : " + r["hex"])
        lines.append("%s %s, fabricant %s, %s ; écart de fréquence %+.1f kHz, %.1f kchips/s" % (
            r["mode"], r["format"], r["manufacturer"], r["type_name"], r["offset_hz"] / 1e3, r["chip_rate"] / 1e3))
    if r["command"]:
        lines.append("Commande : " + r["command"])
    return "\n".join(lines)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, radio, cfg):
        super().__init__()
        self.radio, self.cfg = radio, cfg
        self.setWindowTitle("PyPhantom SDR")
        self.setStyleSheet("""
            QMainWindow { background: #1a1a1a; }
            QWidget { background: #1a1a1a; color: #ddd; }
            QPushButton { 
                background: #2d2d2d; 
                border: 1px solid #444; 
                padding: 5px 12px; 
                border-radius: 2px;
                min-width: 60px;
            }
            QPushButton:hover { background: #3d3d3d; }
            QPushButton:pressed { background: #1d1d1d; }
            QComboBox { 
                background: #2d2d2d; 
                border: 1px solid #444; 
                padding: 4px;
                border-radius: 2px;
            }
            QComboBox:hover { border-color: #666; }
            QComboBox::drop-down { border: none; }
            QSlider::groove:horizontal { 
                background: #333; 
                height: 6px; 
                border-radius: 3px;
            }
            QSlider::handle:horizontal { 
                background: #888; 
                width: 14px; 
                margin: -4px 0;
                border-radius: 7px;
            }
            QGroupBox { 
                border: 1px solid #333; 
                margin-top: 10px; 
                padding-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title { 
                subcontrol-origin: margin; 
                left: 10px; 
                color: #aaa;
            }
            QLabel { color: #ccc; }
            QCheckBox { color: #ccc; }
            QCheckBox::indicator { 
                width: 14px; 
                height: 14px;
                border: 1px solid #555;
                background: #2d2d2d;
            }
            QCheckBox::indicator:checked { background: #4a9; }
            QStatusBar { background: #222; color: #888; }
            QMenuBar { background: #222; color: #ddd; }
            QMenuBar::item:selected { background: #3a3a3a; }
            QDockWidget { 
                titlebar-close-icon: none;
                font-weight: bold;
            }
            QDockWidget::title { 
                background: #252525; 
                padding: 6px;
                border-bottom: 1px solid #333;
            }
        """)
        self.resize(1280, 800)
        # cascade : l'image, et la mémoire fine qui permet de retracer le passé quand on zoome ou déplace la vue
        self.cascade = Cascade(WF_ROWS, WF_COLS, FineMemory(WF_ROWS) if cfg.get("wf_memory", True) else None)
        self.pace = Pace()                                     # cadence du tracé : la réception d'abord (voir pace.py)
        self._diag = None                                      # diagnostic en cours : (mesure, compteurs au départ)
        self._tick_s = [0, 0.0]                                # passages de la minuterie et temps passé dedans
        self._spec_next = 0.0
        self.resolution_hz = 0.0
        self._updating = False
        self._ticks = 0
        self._shown_center = None
        self._followed_vfo = None
        self.scanner = Scanner(radio)
        self.scheduler = planner.Scheduler(cfg.setdefault("jobs", []))
        self.net = None
        self.cat = None
        self.net_port = 4532
        self.notch_values = []
        self._was_holding = False
        self._pocsag_seen = 0
        self.metar = MetarCollector()
        self.sigmet = SigmetCollector()
        self.adsb = None
        self.acars = None
        self.ais = None
        self.meter = None                                      # lecteur de MON compteur (wireless M-Bus), ou None
        self.meter_rows = []                                   # relevés affichés (ceux de mon compteur seulement)
        self._meter_key = ()                                   # réglages (identité, débit, fréquence centrale) du lecteur en service
        self._meter_text = ("", "")                            # identité du compteur et commande wmbusmeters validées
        self.finder = None                                     # recherche du compteur par le signal le plus fort, ou None
        self.bank = None                                       # AIS, ACARS, capteurs météo : banc de canaux en service, ou None
        self._map_points = {}                                  # carte : identifiant -> (heure, point, source)
        self._map_dirty = False                                # carte : des points ont changé depuis le dernier envoi
        self._note = ("", 0.0)                                # annonce passagère de la barre d'état : texte, heure de fin
        self._bank_key = None                                  # réglages (genre, débit, centre) du banc en service
        self._finder_end = 0.0                                 # instant où la recherche s'arrête d'elle-même
        self._finder_key = None                                # (débit, fréquence centrale) au lancement de la recherche
        self._found = None                                     # identité proposée par la recherche, à confirmer
        self.trace = TraceMemory()                             # moyenne et crêtes de la courbe du spectre
        self._band_set = False                                 # vrai pendant que le programme déplace lui-même la zone du filtre
        self._player_set = False
        self.pic_rows, self.pic_id, self.pic_done, self._pic_decoder = [], None, 0, None

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        pg.setConfigOptions(imageAxisOrder="row-major", antialias=False, background="#0a0d11", foreground="#aeb7c0")
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 0)
        top = QtWidgets.QHBoxLayout()
        outer.addLayout(top)
        # Splitter horizontal pour permettre le redimensionnement à la souris des panneaux gauche et droit
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        outer.addWidget(self.splitter, 1)

        # panneau de gauche : sections repliables, avec défilement si l'écran est trop petit
        self.side = QtWidgets.QScrollArea()
        self.side.setWidgetResizable(True)
        self.side.setMinimumWidth(180)
        self.side.setMaximumWidth(700)
        self.side.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_page = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side_page)
        side_layout.setContentsMargins(0, 0, 4, 0)
        side_layout.setSpacing(0)
        self.side.setWidget(side_page)
        self.splitter.addWidget(self.side)
        self.panels = SidePanel(side_layout, cfg)

        # Contenu central (spectre, cascade, etc.)
        # en haut le décodeur, en bas le spectre : la barre entre les deux se déplace aussi à la souris
        self.center_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.center_split.setChildrenCollapsible(False)
        self.center_split.setHandleWidth(6)
        self.center_split.setMinimumWidth(320)                 # sans cela, un texte long impose sa largeur à toute la fenêtre
        self.decoder_area = QtWidgets.QWidget()
        above = QtWidgets.QVBoxLayout(self.decoder_area)
        above.setContentsMargins(0, 0, 0, 0)
        below = QtWidgets.QWidget()
        left = QtWidgets.QVBoxLayout(below)
        left.setContentsMargins(0, 0, 0, 0)
        self.center_split.addWidget(self.decoder_area)
        self.center_split.addWidget(below)
        self.center_split.setStretchFactor(0, 0)
        self.center_split.setStretchFactor(1, 1)
        self.center_split.splitterMoved.connect(self.on_area_moved)
        self._area_shown = {"digi": False, "meter": False}     # bandeaux visibles au-dessus du spectre
        self._area_key = None                                  # décodeur pour lequel la hauteur a été réglée
        self.decoder_area.setVisible(False)
        self.splitter.addWidget(self.center_split)

        # ---- barre du haut : panneau, marche/arrêt, fichier, volume, fréquence, pas
        self.btn_side = QtWidgets.QPushButton("☰ Réglages")
        self.btn_side.setObjectName("sideButton")
        self.btn_side.setToolTip("Afficher ou masquer le panneau des réglages")
        self.btn_side.setAccessibleName("Afficher ou masquer les réglages")
        self.btn_side.setCheckable(True)
        self.btn_side.setChecked(bool(cfg.get("side_visible", True)))
        self.btn_side.toggled.connect(self.on_side)
        self.side.setVisible(self.btn_side.isChecked())
        self.btn_start = QtWidgets.QPushButton("▶ Airspy")
        self.btn_start.setObjectName("startButton")
        self.btn_start.setToolTip("Démarrer ou arrêter l'Airspy")
        self.btn_start.clicked.connect(self.toggle_airspy)
        self.mute = QtWidgets.QPushButton("🔊 Son")
        self.mute.setToolTip("Couper ou rétablir le son")
        self.mute.setAccessibleName("Couper ou rétablir le son")
        self.mute.setCheckable(True)
        self.mute.toggled.connect(self.on_mute)
        self.vol_box = QtWidgets.QHBoxLayout()
        self.freq_digits = FreqDigits(self.on_digit)
        self.freq_digits.setToolTip("Fréquence : cliquer sur un chiffre ou utiliser la molette pour l'ajuster")
        self.btn_file = QtWidgets.QPushButton("Ouvrir un fichier I/Q…")
        self.btn_file.setToolTip("Ouvrir et lire un enregistrement I/Q (WAV ou CF32)")
        self.btn_file.clicked.connect(self.open_file)
        self.btn_help = QtWidgets.QPushButton("Aide")
        self.btn_help.setToolTip("Afficher les raccourcis clavier (F1)")
        self.btn_help.clicked.connect(lambda *_: self.show_shortcuts())
        self.freq = FreqSpin()
        self.freq.setRange(0, 1_800_000_000)
        self.freq.setGroupSeparatorShown(True)
        self.freq.setSuffix(" Hz")
        self.freq.setKeyboardTracking(False)
        f = self.freq.font(); f.setPointSize(11); self.freq.setFont(f)
        self.freq.setMinimumWidth(170)
        self.freq.setToolTip("Saisie directe de la fréquence, en hertz")
        self.freq.valueChanged.connect(self.on_freq)
        self.freq.valueChanged.connect(self.freq_digits.set_value)
        self.step = QtWidgets.QComboBox()
        self.step.setToolTip("Pas d'accord utilisé par la fréquence, la molette et les flèches du clavier")
        for hz in STEP_VALUES:
            self.step.addItem(step_label(hz), hz)
        self.step.setMaxVisibleItems(len(STEP_VALUES))
        self.step.currentIndexChanged.connect(self.on_step)
        wanted = cfg.get("step_hz", 1000)
        self.step.setCurrentIndex(min(range(len(STEP_VALUES)), key=lambda i: abs(STEP_VALUES[i] - wanted)))
        self.on_step(self.step.currentIndex())
        for w in (self.btn_side, self.btn_start, self.btn_file, self.btn_help, self.mute):
            top.addWidget(w)
        top.addLayout(self.vol_box)
        for w in (self.freq_digits, self.freq, QtWidgets.QLabel("Pas"), self.step):
            top.addWidget(w)
        # modes : une grille de boutons, placée en tête de la section « Radio »
        self.mode_buttons = {}
        group = QtWidgets.QButtonGroup(self)
        self.mode_grid = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self.mode_grid)
        grid.setContentsMargins(0, 0, 0, 4)
        grid.setSpacing(4)
        for i, mode in enumerate(("NFM", "AM", "LSB", "USB", "WFM", "DSB", "CW", "RAW", "TETRA", "VDL2", "LORA", "LORA_MESH", "LORA_APRS", "ADSB978")):
            b = QtWidgets.QPushButton({"LORA_MESH": "LORA MeshCore", "LORA_APRS": "LORA APRS"}.get(mode, mode))
            b.setObjectName("modeButton")
            b.setCheckable(True)
            if mode in DRAFTS:                                # ADSB978 : rien n'est encore décodé
                b.setToolTip("%s : ébauche, ce mode n'est pas encore décodé (pas de son, rien ne s'affichera)." % DRAFTS[mode])
            if mode == "VDL2":
                b.setToolTip("VDL2 : liaison de données des avions.  S'accorder vers 136,690 MHz : tous les canaux de\n"
                             "136,600 à 136,975 MHz sont lus à la fois.  Pas de son.")
            if mode == "LORA_MESH":
                b.setToolTip("MeshCore : en France 869,618 MHz, 62,5 kHz, SF8 (et SF7 en même temps).\n"
                             "Les autres réseaux se choisissent dans Décodage > MeshCore > Réseau.")
            if mode == "LORA_APRS":
                b.setToolTip("LoRa APRS : stations, relais et météo des radioamateurs sur 433,775 MHz (SF12, 125 kHz).\n"
                             "Le bouton règle la fréquence.  Une trame dure 2 à 6 secondes ; une station émet toutes les 10 à 30 minutes.")
            b.clicked.connect(lambda _=False, m=mode: self.on_mode(m))
            if mode == "LORA_APRS":
                b.clicked.connect(lambda *_: self._tune_lora_aprs())
            group.addButton(b)
            self.mode_buttons[mode] = b
            grid.addWidget(b, i // 4, i % 4)
        self.band_label = QtWidgets.QLabel("")
        top.addWidget(self.band_label)
        top.addStretch(1)
        self.s_bar = QtWidgets.QProgressBar()
        self.s_bar.setRange(0, 1000); self.s_bar.setTextVisible(False); self.s_bar.setFixedWidth(170)
        self.s_bar.setToolTip("S-mètre : de S0 à S9+60 dB (à étalonner dans la section Affichage)")
        self.s_text = QtWidgets.QLabel("S0")
        self.s_text.setMinimumWidth(86)
        top.addWidget(self.s_bar); top.addWidget(self.s_text)

        # ---- bandeau de décodage (modes numériques HF) : tracé du niveau et texte, sur toute la largeur
        self.digi_panel = QtWidgets.QWidget()
        dlay = QtWidgets.QVBoxLayout(self.digi_panel)
        dlay.setContentsMargins(0, 0, 0, 0)
        head = QtWidgets.QHBoxLayout()
        self.digi_title = QtWidgets.QLabel("Décodeur")
        f = self.digi_title.font(); f.setBold(True); self.digi_title.setFont(f)
        self.digi_status = QtWidgets.QLabel("")
        self.digi_status.setWordWrap(True)                     # l'état peut être long : il passe à la ligne, il n'élargit pas la fenêtre
        self.digi_status.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.sensor_log = QtWidgets.QCheckBox("Journal")
        self.sensor_log.setChecked(bool(cfg.get("sensor_log", True)))
        self.sensor_log.setToolTip("Écrit les mesures dans un fichier Capteurs433_AAAAMMJJ.csv par jour, sur le Bureau (à défaut : dossier personnel).\n"
                                   "Il s'ouvre dans un tableur.  Une ligne quand la mesure d'un capteur change, et au moins une toutes les dix minutes.")
        self.sensor_log.toggled.connect(self.on_sensor_log)
        self.sensor_log.setVisible(False)
        self.digi_clear = QtWidgets.QPushButton("Effacer le texte")
        self.digi_clear.clicked.connect(lambda *_: self.on_digi_clear())
        head.addWidget(self.digi_title); head.addWidget(self.digi_status, 1); head.addWidget(self.sensor_log); head.addWidget(self.digi_clear)
        self.digi_mode_info = QtWidgets.QLabel("")
        self.digi_mode_info.setWordWrap(True)
        self.digi_mode_info.setVisible(False)
        self.level_plot = pg.PlotWidget()
        self.level_plot.setFixedHeight(110)
        self.level_plot.setMouseEnabled(x=False, y=False)
        self.level_plot.hideAxis("bottom")
        self.level_plot.setLabel("left", "Niveau", units="dB")
        self.level_plot.showGrid(x=False, y=True, alpha=0.3)
        self.level_curve = self.level_plot.plot(pen=None, symbol="o", symbolSize=2, symbolPen=None, symbolBrush="w")
        self.level_thr = pg.InfiniteLine(pos=-60, angle=0, movable=False, pen=pg.mkPen("g"))
        self.level_plot.addItem(self.level_thr)
        # LoRa : frise des trames de la dernière minute (un trait par trame, à la hauteur de son niveau)
        self.frame_curves = {state: self.level_plot.plot(pen=pg.mkPen(color, width=5), connect="pairs") for state, color in FRAME_STATES}
        for curve in self.frame_curves.values():
            curve.setVisible(False)
        self._timeline = False
        self.digi_out = QtWidgets.QPlainTextEdit(); self.digi_out.setReadOnly(True)
        # retour à la ligne automatique à la largeur de la fenêtre, même au milieu d'un long mot
        self.digi_out.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.digi_out.setWordWrapMode(QtGui.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.digi_out.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.digi_out.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.digi_out.setMinimumHeight(60)                     # la hauteur se règle avec la barre au-dessus du spectre
        self.const_plot = pg.PlotWidget()
        self.const_plot.setFixedSize(110, 110)
        self.const_plot.setToolTip("Constellation : deux taches nettes à gauche et à droite = signal PSK propre")
        self.const_plot.setMouseEnabled(x=False, y=False)
        self.const_plot.hideAxis("bottom"); self.const_plot.hideAxis("left")
        self.const_plot.setXRange(-1.8, 1.8, padding=0); self.const_plot.setYRange(-1.8, 1.8, padding=0)
        self.const_curve = self.const_plot.plot(pen=None, symbol="o", symbolSize=3, symbolPen=None, symbolBrush="#7fd4ff")
        self.const_plot.setVisible(False)
        graphs = QtWidgets.QHBoxLayout()
        graphs.addWidget(self.level_plot, 1); graphs.addWidget(self.const_plot)
        dlay.addLayout(head); dlay.addWidget(self.digi_mode_info); dlay.addLayout(graphs); dlay.addWidget(self.digi_out, 1)
        # capteurs météo 433 MHz : une ligne par capteur, mise à jour sur place
        def station_table(columns, on_sort):
            table = QtWidgets.QTableWidget(0, len(columns))
            table.setHorizontalHeaderLabels(list(columns))
            table.verticalHeader().setVisible(False)
            table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
            table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            table.horizontalHeader().setResizeContentsPrecision(0)     # largeurs d'après les seules lignes visibles : bien moins de calcul
            table.horizontalHeader().setStretchLastSection(True)
            table.horizontalHeader().setSectionsClickable(True)
            table.horizontalHeader().sectionClicked.connect(on_sort)
            table.setMinimumHeight(80)
            table.setVisible(False)
            return table
        self.sensor_table = station_table(SENSOR_COLUMNS, self.on_sensor_sort)
        self.sensor_table.setToolTip("Clic sur un titre de colonne : tri (un second clic l'inverse).\n"
                                     "N° : tiré au hasard par le capteur, il change avec les piles.  « 165 (2) » : un second capteur au même numéro.\n"
                                     "Niveau : en dB au-dessus du bruit ; le tien est sans doute parmi les plus forts.\n"
                                     "Point de rosée, tendance, mini et maxi sont calculés depuis le début de l'écoute ; la tendance demande un quart d'heure.\n"
                                     "« À confirmer » : modèle sans somme de contrôle, montré à sa deuxième émission (une minute environ).\n"
                                     "Ligne grise : plus rien reçu depuis dix minutes.")
        self._sensor_bank = None                               # dernière écoute des capteurs : le tableau survit à un changement de fréquence
        self._sensor_sort = (None, False)                      # colonne de tri, sens inversé
        self._sensor_seen = None                               # (écoute, compteurs, tri, instant) du dernier remplissage
        self._sensor_shown = []                                # lignes affichées : (textes, pile faible, muet)
        self._sensor_lines = SensorLog()
        self._sensor_pending = {}                              # jour -> lignes de journal pas encore écrites
        self._sensor_log_next = 0.0
        self.sensor_log_path = None                            # dernier fichier journal écrit
        dlay.addWidget(self.sensor_table, 1)
        # APRS : une ligne par station, au-dessus du texte des trames
        self.aprs_table = station_table(APRS_COLUMNS, self.on_aprs_sort)
        self.aprs_table.setToolTip("Clic sur un titre de colonne : tri (un second clic l'inverse).  Double-clic sur une station : la carte.\n"
                                   "Distance et azimut : depuis « Ma position ».\n"
                                   "« Reçue par » : directe, ou le relais que l'on entend répéter la station.\n"
                                   "Télémétrie : les noms et les unités n'arrivent qu'avec la notice de la station, envoyée de temps en temps.\n"
                                   "Ligne grise : plus rien reçu depuis une heure.  La liste n'est pas enregistrée.")
        self.aprs_table.cellDoubleClicked.connect(lambda *_: self.open_common_map())
        self._aprs_sort = (None, False)
        self._aprs_book = None                                 # stations entendues : gardées quand le décodeur est refait
        self._aprs_seen = None                                 # (carnet, compteur, tri, instant) du dernier remplissage
        self._aprs_shown = []
        dlay.insertWidget(dlay.indexOf(self.digi_out), self.aprs_table, 2)
        # Fenêtre FT8/FT4 style cartes
        self.ft8_frame = QtWidgets.QFrame()
        self.ft8_frame.setVisible(False)
        self.ft8_frame.setStyleSheet("QFrame { background: #1a1d23; border-radius: 6px; }")
        ft8_lay = QtWidgets.QVBoxLayout(self.ft8_frame)
        ft8_lay.setContentsMargins(8, 6, 8, 6)
        ft8_lay.setSpacing(4)
        # En-tête
        head_ft8 = QtWidgets.QHBoxLayout()
        self.ft8_title = QtWidgets.QLabel("FT8 Messages")
        self.ft8_title.setStyleSheet("color: #e2e8f0; font-weight: bold; font-size: 13px;")
        self.ft8_far = QtWidgets.QLabel("")
        self.ft8_far.setStyleSheet("color: #a0aec0; font-size: 11px;")
        head_ft8.addWidget(self.ft8_title)
        head_ft8.addStretch()
        head_ft8.addWidget(self.ft8_far)
        ft8_lay.addLayout(head_ft8)
        # Liste
        self.ft8_list = QtWidgets.QListWidget()
        self.ft8_list.setStyleSheet("""
            QListWidget { background: transparent; border: none; color: #e2e8f0; }
            QListWidget::item { background: #252a33; border-radius: 4px; margin: 2px 0; padding: 6px 8px; }
            QListWidget::item:selected { background: #2d3748; }
        """)
        self.ft8_list.setMinimumHeight(80)
        self.ft8_list.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.ft8_list.itemClicked.connect(self.on_ft8_locator_click)
        ft8_lay.addWidget(self.ft8_list)
        dlay.addWidget(self.ft8_frame, 1)

        # Affichage des METAR extraits
        self.metar_list = QtWidgets.QListWidget()
        self.metar_list.setMaximumHeight(150)
        self.metar_list.setWordWrap(True)
        self.metar_clear = QtWidgets.QPushButton("Effacer les METAR")
        self.metar_clear.clicked.connect(self.on_metar_clear)
        self.metar_label = QtWidgets.QLabel("Météo des aérodromes (METAR) :")
        dlay.addWidget(self.metar_label)
        dlay.addWidget(self.metar_list)
        dlay.addWidget(self.metar_clear)

        # SIGMET
        self.sigmet_list = QtWidgets.QListWidget()
        self.sigmet_list.setMaximumHeight(150)
        self.sigmet_list.setWordWrap(True)
        self.sigmet_clear = QtWidgets.QPushButton("Effacer les SIGMET et AIRMET")
        self.sigmet_clear.clicked.connect(self.on_sigmet_clear)
        self.sigmet_label = QtWidgets.QLabel("Avertissements SIGMET et AIRMET :")
        dlay.addWidget(self.sigmet_label)
        dlay.addWidget(self.sigmet_list)
        dlay.addWidget(self.sigmet_clear)
        # MeshCore : messages des canaux lus, et nœuds entendus (ceux qui s'annoncent, et les relais)
        self.mesh_chat = QtWidgets.QTableWidget(0, len(CHAT_COLUMNS))
        self.mesh_chat.setHorizontalHeaderLabels(list(CHAT_COLUMNS))
        self.mesh_chat.verticalHeader().setVisible(False)
        self.mesh_chat.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mesh_chat.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.mesh_chat.setWordWrap(True)
        self.mesh_chat.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.mesh_chat.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.mesh_chat.setToolTip("Messages des canaux dont tu as la clé, le plus récent en bas.\n"
                                  "Un message répété par des relais tient en une ligne : la colonne « Reçu » compte les répétitions,\n"
                                  "et l'infobulle de la ligne les détaille.  Double-clic : le trajet du message sur la carte.\n"
                                  "La liste n'est pas enregistrée.")
        self.mesh_chat_filter = QtWidgets.QComboBox()
        self.mesh_chat_filter.addItem("Tous les canaux", "")
        self.mesh_chat_filter.setToolTip("N'afficher que les messages d'un canal")
        self.mesh_chat_filter.currentIndexChanged.connect(lambda *_: self._refill_mesh_chat())
        self.mesh_chat_clear = QtWidgets.QPushButton("Vider la liste")
        self.mesh_chat_clear.clicked.connect(lambda *_: self.on_mesh_chat_clear())
        chat_page = QtWidgets.QWidget()
        chat_lay = QtWidgets.QVBoxLayout(chat_page)
        chat_lay.setContentsMargins(0, 2, 0, 0)
        chat_head = QtWidgets.QHBoxLayout()
        self.mesh_search = QtWidgets.QLineEdit("")
        self.mesh_search.setPlaceholderText("Chercher un mot ou un auteur")
        self.mesh_search.setClearButtonEnabled(True)
        self.mesh_search.setMaximumWidth(260)
        self.mesh_search.textChanged.connect(lambda *_: self._refill_mesh_chat())
        self.mesh_export = QtWidgets.QPushButton("Exporter…")
        self.mesh_export.setToolTip("Enregistre les messages affichés (canal et recherche compris) dans un fichier CSV, pour un tableur.")
        self.mesh_export.clicked.connect(lambda *_: self.on_mesh_export())
        self.mesh_chat.cellClicked.connect(self.on_mesh_message_click)
        self.mesh_chat.cellDoubleClicked.connect(self.on_mesh_message_open)
        chat_head.addWidget(QtWidgets.QLabel("Canal")); chat_head.addWidget(self.mesh_chat_filter); chat_head.addWidget(self.mesh_search)
        chat_head.addStretch(1)
        chat_head.addWidget(self.mesh_export); chat_head.addWidget(self.mesh_chat_clear)
        chat_lay.addLayout(chat_head); chat_lay.addWidget(self.mesh_chat)
        self.mesh_table = QtWidgets.QTableWidget(0, len(MESH_COLUMNS))
        self.mesh_table.setHorizontalHeaderLabels(list(MESH_COLUMNS))
        self.mesh_table.verticalHeader().setVisible(False)
        self.mesh_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mesh_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.mesh_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.mesh_table.horizontalHeader().setStretchLastSection(True)
        self.mesh_table.horizontalHeader().setSectionsClickable(True)
        self.mesh_table.horizontalHeader().sectionClicked.connect(self.on_mesh_sort)
        self.mesh_table.cellClicked.connect(self.on_mesh_node_click)
        self.mesh_table.setToolTip("Nœuds qui s'annoncent et relais qui répètent les paquets.\n"
                                   "Clic sur un titre de colonne : tri (un second clic l'inverse).  Clic sur un nœud : la carte s'ouvre, centrée sur lui.\n"
                                   "Niveau : seulement quand le nœud est entendu directement (en dB par rapport au bruit du canal).\n"
                                   "Signature : l'annonce est bien signée par la clé du nœud.  Un relais n'a de nom qu'après son annonce.\n"
                                   "Elle ne dit rien des chemins : MeshCore ne les signe pas, un relais cité par un paquet n'est pas une preuve.\n"
                                   "La liste n'est pas enregistrée.")
        self.mesh_tabs = QtWidgets.QTabWidget()
        self.mesh_tabs.addTab(chat_page, "Messages")
        self.mesh_lookup = QtWidgets.QPushButton("Chercher les noms")
        self.mesh_lookup.setToolTip("Lit une fois la liste publique de la carte MeshCore (map.meshcore.io) et garde les relais à moins de\n"
                                    "200 km de « Ma position » : leurs noms remplacent les codes, leurs positions vont sur la carte.\n"
                                    "Il faut Internet.  Un relais que personne n'a inscrit sur cette carte garde son code.")
        self.mesh_lookup.clicked.connect(lambda *_: self.on_mesh_lookup())
        self.mesh_rename = QtWidgets.QPushButton("Nommer le relais…")
        self.mesh_rename.setToolTip("Donne un nom au relais sélectionné dans le tableau.")
        self.mesh_rename.clicked.connect(lambda *_: self.on_mesh_rename())
        self.mesh_directory_info = QtWidgets.QLabel("")
        nodes_page = QtWidgets.QWidget()
        nodes_lay = QtWidgets.QVBoxLayout(nodes_page)
        nodes_lay.setContentsMargins(0, 2, 0, 0)
        nodes_head = QtWidgets.QHBoxLayout()
        nodes_head.addWidget(self.mesh_lookup); nodes_head.addWidget(self.mesh_rename); nodes_head.addWidget(self.mesh_directory_info, 1)
        nodes_lay.addLayout(nodes_head); nodes_lay.addWidget(self.mesh_table)
        self._mesh_selected = None                             # identifiant du dernier nœud cliqué
        self._mesh_job = None                                  # lecture de l'annuaire en cours : dictionnaire rempli par son fil
        self.mesh_tabs.addTab(nodes_page, "Nœuds")
        self.mesh_out = QtWidgets.QPlainTextEdit(); self.mesh_out.setReadOnly(True)
        self.mesh_out.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.mesh_out.setPlaceholderText("Les autres paquets : annonces, traces, accusés, messages des canaux dont tu n'as pas la clé.")
        self.mesh_tabs.addTab(self.mesh_out, "Paquets")
        self.mesh_tabs.addTab(self._build_mesh_levels(), "Niveaux")
        self.mesh_map_button = QtWidgets.QPushButton("Carte")
        self.mesh_map_button.setToolTip("Ouvre une fenêtre avec la position des nœuds qui l'annoncent, sur fond OpenStreetMap.")
        self.mesh_map_button.clicked.connect(lambda *_: self.open_mesh_map())
        self.mesh_tabs.setCornerWidget(self.mesh_map_button)
        self.mesh_places = MeshPlaces(cfg.get("mesh_places"), None, cfg.get("mesh_names"))      # noms et positions connus
        self._mesh_directory_seen = None                       # (fiches, en service ou non) : dernier état de l'annuaire
        self.mesh_map = MapWindow("mesh_map.html")             # fenêtre de la carte (processus à part : voir mapwindow.py)
        self._mesh_map_sent = None                             # version des positions déjà envoyée à la carte
        self._mesh_map_seen = None                             # (carnet de nœuds, compteur) déjà repris
        if self.mesh_places.points():
            self.mesh_map_button.setText("Carte (%d)" % len(self.mesh_places.points()))
        self.mesh_tabs.setMinimumHeight(140)
        self.mesh_tabs.setVisible(False)
        self._mesh_seen = None                                 # (décodeur, compteur, tri, dizaine de secondes) du dernier remplissage
        self._mesh_sort = (None, False)                        # colonne de tri du tableau des nœuds, sens inversé
        self._mesh_shown = []                                  # messages affichés, dans l'ordre des lignes
        self._mesh_nodes = []                                  # nœuds affichés, dans l'ordre des lignes
        self._mesh_chat_seen = None                            # (journal, compteur, canal) du dernier remplissage
        self._mesh_chat_busy = False                           # la liste des canaux est en train d'être refaite
        self._mesh_chat_serial = (None, 0)                     # (journal, numéro du dernier message déjà annoncé)
        self._mesh_logged = (None, 0)                          # (décodeur, nombre de trames déjà écrites au journal)
        dlay.addWidget(self.mesh_tabs, 1)
        above.addWidget(self.digi_panel)
        self.digi_panel.setVisible(False)

        # ---- bandeau « Compteurs » : les trames de MON compteur (jamais celles des autres émetteurs)
        self.meter_panel = QtWidgets.QWidget()
        mlay = QtWidgets.QVBoxLayout(self.meter_panel)
        mlay.setContentsMargins(0, 0, 0, 0)
        self.meter_title = QtWidgets.QLabel("Compteurs — mon compteur")
        self.meter_title.setWordWrap(True)
        self.meter_title.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.meter_table = QtWidgets.QTableWidget(0, len(METER_COLUMNS))
        self.meter_table.setHorizontalHeaderLabels(list(METER_COLUMNS))
        self.meter_table.verticalHeader().setVisible(False)
        self.meter_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.meter_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.meter_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.meter_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.meter_table.horizontalHeader().setStretchLastSection(True)
        self.meter_table.setMinimumHeight(80)
        self.meter_table.itemSelectionChanged.connect(self.on_meter_select)
        self.meter_detail = QtWidgets.QPlainTextEdit()
        self.meter_detail.setReadOnly(True)
        self.meter_detail.setMaximumHeight(96)
        self.meter_detail.setPlaceholderText("Cliquer sur une ligne : trame en hexadécimal, explication, commande wmbusmeters.")
        mrow = QtWidgets.QHBoxLayout()
        self.meter_copy_hex = QtWidgets.QPushButton("Copier la trame (hex)")
        self.meter_copy_hex.clicked.connect(lambda *_: self.on_meter_copy("hex"))
        self.meter_copy_cmd = QtWidgets.QPushButton("Copier la commande wmbusmeters")
        self.meter_copy_cmd.clicked.connect(lambda *_: self.on_meter_copy("command"))
        self.meter_clear = QtWidgets.QPushButton("Effacer la liste")
        self.meter_clear.clicked.connect(lambda *_: self.on_meter_clear())
        mrow.addWidget(self.meter_title, 1); mrow.addWidget(self.meter_copy_hex)
        mrow.addWidget(self.meter_copy_cmd); mrow.addWidget(self.meter_clear)
        mlay.addLayout(mrow); mlay.addWidget(self.meter_table); mlay.addWidget(self.meter_detail)
        above.addWidget(self.meter_panel)
        self.meter_panel.setVisible(False)

        # ---- Panneau TETRA amélioré (dockable)
        self.tetra_dock = QtWidgets.QDockWidget("TETRA", self)
        self.tetra_dock.setStyleSheet("""
            QDockWidget { font-weight: bold; }
            QDockWidget::title { background: #2a2a2a; padding: 4px; }
            QGroupBox { font-weight: bold; border: 1px solid #444; margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; }
            QLabel { color: #ddd; }
            QPushButton { background: #3a3a3a; border: 1px solid #555; padding: 4px 8px; border-radius: 3px; }
            QPushButton:hover { background: #4a4a4a; }
            QCheckBox { color: #ddd; }
        """)
        self.tetra_dock.setAllowedAreas(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea | QtCore.Qt.DockWidgetArea.RightDockWidgetArea)
        self.tetra_panel = QtWidgets.QWidget()
        self.tetra_dock.setWidget(self.tetra_panel)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self.tetra_dock)
        self.tetra_dock.hide()
        tlay = QtWidgets.QVBoxLayout(self.tetra_panel)
        tlay.setContentsMargins(4, 4, 4, 4)

        # En-tête
        head = QtWidgets.QHBoxLayout()
        self.tetra_demod = QtWidgets.QCheckBox("Demodulator")
        self.tetra_demod.setChecked(True)
        head.addWidget(self.tetra_demod)
        head.addStretch()
        head.addWidget(QtWidgets.QLabel("Received"))
        tlay.addLayout(head)

        # Infos cellule
        grid = QtWidgets.QGridLayout()
        self.tetra_mcc = QtWidgets.QLabel("MCC: —")
        self.tetra_mnc = QtWidgets.QLabel("MNC: —")
        self.tetra_la = QtWidgets.QLabel("LA: —")
        self.tetra_color = QtWidgets.QLabel("Color: —")
        self.tetra_main = QtWidgets.QLabel("Main: —")
        self.tetra_current = QtWidgets.QLabel("Current: —")
        grid.addWidget(self.tetra_mcc, 0, 0)
        grid.addWidget(self.tetra_main, 0, 1)
        grid.addWidget(self.tetra_mnc, 1, 0)
        grid.addWidget(self.tetra_current, 1, 1)
        grid.addWidget(self.tetra_la, 2, 0)
        grid.addWidget(self.tetra_color, 3, 0)
        tlay.addLayout(grid)

        # Boutons
        btns = QtWidgets.QHBoxLayout()
        self.tetra_config = QtWidgets.QPushButton("Config")
        self.tetra_config.clicked.connect(self.on_tetra_config)
        self.tetra_netinfo = QtWidgets.QPushButton("Net Info")
        self.tetra_netinfo.clicked.connect(self.on_tetra_netinfo)
        self.tetra_auto_play = QtWidgets.QCheckBox("Lecture auto")
        self.tetra_auto_play.setToolTip("Joue automatiquement quand un timeslot est actif")
        self.tetra_play = QtWidgets.QPushButton("▶ Voix")
        self.tetra_play.clicked.connect(self.on_tetra_play)
        btns.addWidget(self.tetra_config)
        btns.addWidget(self.tetra_auto_play)
        btns.addWidget(self.tetra_play)
        btns.addStretch()
        btns.addWidget(self.tetra_netinfo)
        tlay.addLayout(btns)

        # SDS / Packet Data
        sds_box = QtWidgets.QGroupBox("Messages")
        sds_lay = QtWidgets.QVBoxLayout(sds_box)
        self.tetra_sds = QtWidgets.QTextEdit()
        self.tetra_sds.setReadOnly(True)
        self.tetra_sds.setMaximumHeight(80)
        self.tetra_sds.setPlaceholderText("SDS / packet : en attente de trames validées")
        sds_lay.addWidget(self.tetra_sds)
        tlay.addWidget(sds_box)

        # Voice / Timeslots
        voice = QtWidgets.QGroupBox("Voice")
        vlay = QtWidgets.QGridLayout(voice)
        self.tetra_auto = QtWidgets.QCheckBox("Auto")
        self.tetra_auto.setChecked(True)
        self.tetra_auto.toggled.connect(self.on_tetra_auto)
        self.tetra_audio = QtWidgets.QCheckBox("Audio")
        self.tetra_audio.setChecked(False)
        self.tetra_audio.setToolTip("Active la lecture audio continue du timeslot sélectionné")
        vlay.addWidget(self.tetra_auto, 0, 0)
        vlay.addWidget(self.tetra_audio, 0, 3)
        vlay.addWidget(QtWidgets.QLabel("From"), 0, 1)
        vlay.addWidget(QtWidgets.QLabel("To"), 0, 2)
        self.tetra_ts_radios = []
        self.tetra_from_labels = []
        self.tetra_to_labels = []
        for i in range(4):
            rb = QtWidgets.QRadioButton(f"Ts {i+1}")
            rb.toggled.connect(lambda on, ts=i+1: self.on_tetra_ts_radio(on, ts))
            self.tetra_ts_radios.append(rb)
            from_label = QtWidgets.QLabel("—")
            to_label = QtWidgets.QLabel("—")
            self.tetra_from_labels.append(from_label)
            self.tetra_to_labels.append(to_label)
            vlay.addWidget(rb, i+1, 0)
            vlay.addWidget(from_label, i+1, 1)
            vlay.addWidget(to_label, i+1, 2)
        self.tetra_ts_status = QtWidgets.QLabel("Timeslot : Auto")
        vlay.addWidget(self.tetra_ts_status, 5, 0, 1, 4)
        tlay.addWidget(voice)

        # Filtre RRC
        rrc_box = QtWidgets.QGroupBox("Filtre RRC")
        rrc_lay = QtWidgets.QFormLayout(rrc_box)
        self.rrc_alpha = QtWidgets.QDoubleSpinBox()
        self.rrc_alpha.setRange(0.1, 1.0)
        self.rrc_alpha.setSingleStep(0.05)
        self.rrc_alpha.setValue(0.35)
        self.rrc_alpha.valueChanged.connect(self.on_rrc_changed)
        self.rrc_span = QtWidgets.QSpinBox()
        self.rrc_span.setRange(4, 20)
        self.rrc_span.setValue(12)
        self.rrc_span.valueChanged.connect(self.on_rrc_changed)
        rrc_lay.addRow("Alpha", self.rrc_alpha)
        rrc_lay.addRow("Span", self.rrc_span)
        tlay.addWidget(rrc_box)

        # Courbe de réponse RRC
        self.rrc_plot = pg.PlotWidget()
        self.rrc_plot.setFixedHeight(80)
        self.rrc_plot.setLabel("bottom", "Fréquence", units="kHz")
        self.rrc_curve = self.rrc_plot.plot(pen=pg.mkPen("y"))
        tlay.addWidget(self.rrc_plot)

        # Indicateurs
        ind = QtWidgets.QHBoxLayout()
        self.tetra_fer = QtWidgets.QLabel("FER 0Hz")
        self.tetra_ber = QtWidgets.QLabel("Qualité —")
        self.tetra_mer = QtWidgets.QLabel("BSCH —")
        ind.addWidget(self.tetra_fer)
        ind.addWidget(self.tetra_ber)
        ind.addWidget(self.tetra_mer)
        tlay.addLayout(ind)

        self.tetra_diagram = pg.PlotWidget()
        self.tetra_diagram.setFixedHeight(110)
        self.tetra_diagram.setMouseEnabled(x=False, y=False)
        self.tetra_diagram.hideAxis("bottom")
        self.tetra_diagram.hideAxis("left")
        self.tetra_diagram.setXRange(-1.8, 1.8, padding=0)
        self.tetra_diagram.setYRange(-1.8, 1.8, padding=0)
        self.tetra_diagram_curve = self.tetra_diagram.plot(
            pen=None, symbol="o", symbolSize=3, symbolPen=None, symbolBrush="#7fd4ff")
        tlay.addWidget(self.tetra_diagram)

        # Le panneau TETRA sera ajouté dans la barre latérale
        # Le dock contrôle la visibilité

        # ---- spectre et cascade
        self.plot = TunePlot()
        self.plot.on_steps = self.on_wheel_steps
        self.plot.setLabel("bottom", "Fréquence", units="Hz")
        self.plot.setLabel("left", "Niveau", units="dB")
        self.plot.setYRange(-120, 0)
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve = self.plot.plot(pen=pg.mkPen("#e6ecf2"), fillLevel=-250, brush=(31, 111, 176, 110))
        self.peak_curve = self.plot.plot(pen=pg.mkPen("#ffb347"))
        self.peak_curve.setVisible(False)
        # zone du filtre : tirer un bord change la largeur, tirer le milieu déplace la fréquence
        self.band = pg.LinearRegionItem(values=(0, 1), movable=True, brush=(255, 255, 255, 45),
                                        hoverBrush=(255, 255, 255, 70), pen=pg.mkPen((255, 255, 255, 110)))
        self.band.sigRegionChangeFinished.connect(lambda *_: self.on_band_signal())
        self.plot.addItem(self.band)
        self.notch_marks = []                                  # notchs posés : une bande rouge sur le spectre et sur la cascade
        self.mem_labels = []
        for _ in range(MEM_LABELS):
            item = pg.TextItem("", color="#ffd866", anchor=(0, 0))
            item.setVisible(False)
            self.plot.addItem(item)
            self.mem_labels.append(item)
        self.vfo_line = pg.InfiniteLine(pos=0, angle=90, movable=True, pen=pg.mkPen("r", width=2))
        self.vfo_line.sigPositionChangeFinished.connect(lambda: self.tune(self.vfo_line.value()))
        self.plot.addItem(self.vfo_line)
        self.wf_plot = TunePlot()
        self.wf_plot.on_steps = self.on_wheel_steps
        self.wf_plot.setXLink(self.plot)
        self.wf_plot.setMouseEnabled(x=True, y=False)
        # même marge à gauche pour les deux graphiques : les fréquences sont alignées verticalement
        self.plot.getAxis("left").setWidth(AXIS_WIDTH)
        self.wf_plot.getAxis("left").setWidth(AXIS_WIDTH)
        self.wf_plot.getAxis("left").setStyle(showValues=False)
        self.wf_plot.hideAxis("bottom")
        self.wf_plot.getViewBox().invertY(True)
        self.img = pg.ImageItem()
        self.img.setLookupTable(waterfall_lut())
        self.wf_plot.addItem(self.img)
        self.wf_line = pg.InfiniteLine(pos=0, angle=90, movable=False, pen=pg.mkPen("r"))
        self.wf_plot.addItem(self.wf_line)
        self.plot.scene().sigMouseClicked.connect(lambda ev: self.on_click(ev, self.plot))
        self.wf_plot.scene().sigMouseClicked.connect(lambda ev: self.on_click(ev, self.wf_plot))
        left.addWidget(self.plot, 2)
        left.addWidget(self.wf_plot, 3)

        # ---- lecteur de fichier I/Q : pause et position (visible seulement pendant la lecture d'un fichier)
        self.player = QtWidgets.QWidget()
        play = QtWidgets.QHBoxLayout(self.player)
        play.setContentsMargins(0, 0, 0, 0)
        self.play_pause = QtWidgets.QPushButton("⏸")
        self.play_pause.setCheckable(True)
        self.play_pause.setToolTip("Pause / lecture du fichier (touche P)")
        self.play_pause.toggled.connect(self.on_play_pause)
        self.play_pos = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.play_pos.setRange(0, 1000)
        self.play_pos.valueChanged.connect(self.on_play_seek)
        self.play_time = QtWidgets.QLabel("")
        play.addWidget(self.play_pause); play.addWidget(self.play_pos, 1); play.addWidget(self.play_time)
        left.addWidget(self.player)
        self.player.setVisible(False)

        # ---- images reçues (fax météo, SSTV)
        self.pic_panel = QtWidgets.QWidget()
        play = QtWidgets.QVBoxLayout(self.pic_panel)
        play.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.pic_title = QtWidgets.QLabel("Image reçue")
        self.pic_shift = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.pic_shift.setRange(0, 100); self.pic_shift.setFixedWidth(160)
        self.pic_shift.setToolTip("Fax pris en cours de route : décale l'image pour remettre son bord à gauche")
        self.pic_shift.valueChanged.connect(lambda *_: self.show_picture())
        self.pic_save = QtWidgets.QPushButton("Enregistrer l'image (PNG)")
        self.pic_save.clicked.connect(lambda *_: self.save_picture())
        self.pic_clear = QtWidgets.QPushButton("Effacer l'image")
        self.pic_clear.clicked.connect(lambda *_: self.clear_picture())
        row.addWidget(self.pic_title, 1); row.addWidget(QtWidgets.QLabel("Cadrage")); row.addWidget(self.pic_shift)
        row.addWidget(self.pic_save); row.addWidget(self.pic_clear)
        self.pic_plot = pg.PlotWidget()
        self.pic_plot.setFixedHeight(330)
        self.pic_plot.hideAxis("bottom"); self.pic_plot.hideAxis("left")
        self.pic_plot.getViewBox().invertY(True)
        self.pic_plot.getViewBox().setAspectLocked(True)
        self.pic_img = pg.ImageItem()
        self.pic_plot.addItem(self.pic_img)
        play.addLayout(row); play.addWidget(self.pic_plot)
        left.addWidget(self.pic_panel)
        self.pic_panel.setVisible(False)

        # ---- fenêtres d'analyse supplémentaires (cases à cocher dans « Affichage et accord »)
        def analysis_plot(title, color):
            w = pg.PlotWidget()
            w.setFixedHeight(150)
            w.setTitle(title)
            w.setLabel("bottom", "Fréquence", units="Hz")
            w.setMouseEnabled(x=False, y=False)
            w.showGrid(x=True, y=True, alpha=0.3)
            w.getAxis("left").setWidth(AXIS_WIDTH)
            curve = w.plot(pen=pg.mkPen(color), fillLevel=-200, brush=(40, 90, 150, 140))
            w.setVisible(False)
            left.addWidget(w)
            return w, curve
        self.if_plot, self.if_curve = analysis_plot("Spectre FI (autour de la fréquence écoutée)", "w")
        self.if_band = pg.LinearRegionItem(values=(0, 1), movable=False, brush=(255, 255, 255, 35))
        self.if_plot.addItem(self.if_band)
        self.if_plot.addItem(pg.InfiniteLine(pos=0, angle=90, movable=False, pen=pg.mkPen("r")))
        self.af_plot, self.af_curve = analysis_plot("Spectre audio (ce que tu entends)", "w")
        self.band_items = []                                   # plan de bandes : zones colorées sous la courbe
        for lo, hi, _, family in BANDS:
            item = pg.LinearRegionItem(values=(lo, hi), movable=False, brush=COLORS[family] + (28,),
                                       pen=pg.mkPen(COLORS[family] + (90,)))
            item.setZValue(-10)
            self.plot.addItem(item)
            self.band_items.append(item)

        # ---- curseurs verticaux à droite du spectre : zoom, contraste, plage et décalage de l'échelle
        col = QtWidgets.QVBoxLayout()
        self.right_panel = QtWidgets.QWidget()
        self.right_panel.setLayout(col)
        self.right_panel.setMinimumWidth(86)                   # de quoi lire « Contraste » et « Décalage » en entier
        self.right_panel.setMaximumWidth(180)
        self.splitter.addWidget(self.right_panel)

        # Restaure les largeurs des panneaux (gauche, centre, droite) mémorisées
        default_sizes = [390, 780, 70]
        saved = cfg.get("panel_sizes")
        if isinstance(saved, list) and len(saved) == 3 and all(isinstance(x, (int, float)) and x > 0 for x in saved):
            self.splitter.setSizes([int(x) for x in saved])
        else:
            self.splitter.setSizes(default_sizes)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setHandleWidth(6)

        def vslider(title, lo, hi, value, tip):
            label = QtWidgets.QLabel(title)
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
            s = QtWidgets.QSlider(QtCore.Qt.Orientation.Vertical)
            s.setRange(lo, hi); s.setValue(value); s.setToolTip(tip)
            s.valueChanged.connect(self.on_display)
            col.addWidget(label); col.addWidget(s, 1, QtCore.Qt.AlignmentFlag.AlignHCenter)
            return s
        self.zoom = vslider("Zoom", 0, 100, 0, "Resserre la vue autour de la fréquence écoutée")
        self.contrast = vslider("Contraste", 0, 100, int(cfg.get("contrast", 50)),
                                "Cascade en mode automatique : en haut, les signaux faibles ressortent davantage")
        self.range_db = vslider("Plage", 20, 160, int(cfg.get("range_db", 120)), "Hauteur de l'échelle du spectre, en dB")
        self.offset_db = vslider("Décalage", -100, 20, int(cfg.get("offset_db", 0)), "Niveau du haut de l'échelle, en dB")

        # ---- réglages : toutes les sections vont dans le panneau de gauche
        panel = disp_tab = noise_tab = mem_tab = info_tab = dec_tab = tools_tab = self.panels

        box = Section("Source"); form = QtWidgets.QFormLayout(box); panel.addWidget(box)
        self.rate = QtWidgets.QComboBox(); self.rate.currentIndexChanged.connect(self.on_rate)
        self.gain = self.slider(0, 21, cfg["gain"], self.on_gain)
        self.gain_mode = QtWidgets.QComboBox()
        self.gain_mode.addItem("Linéarité (signaux forts)", "linearity")
        self.gain_mode.addItem("Sensibilité (signaux faibles)", "sensitivity")
        self.gain_mode.setCurrentIndex(1 if cfg["gain_mode"] == "sensitivity" else 0)
        self.gain_mode.currentIndexChanged.connect(self.on_gain)
        self.spyverter = QtWidgets.QCheckBox("SpyVerter (HF, décalage +120 MHz)")
        self.spyverter.setChecked(bool(cfg["spyverter"]))
        self.spyverter.toggled.connect(self.on_spyverter)
        self.sv_ppm = QtWidgets.QDoubleSpinBox()
        self.sv_ppm.setRange(-200.0, 200.0); self.sv_ppm.setDecimals(2); self.sv_ppm.setSingleStep(0.05)
        self.sv_ppm.setSuffix(" ppm"); self.sv_ppm.setValue(float(cfg.get("sv_ppm", 0.0)))
        self.sv_ppm.setToolTip("Corrige l'erreur de l'oscillateur 120 MHz du SpyVerter (1 ppm = 120 Hz).\n"
                               "Régler sur une porteuse de fréquence connue jusqu'à ce qu'elle tombe juste.")
        self.sv_ppm.setEnabled(bool(cfg["spyverter"]))
        self.sv_ppm.valueChanged.connect(self.on_sv_ppm)
        self.bias_tee = QtWidgets.QCheckBox("Bias-tee (4,5 V sur l'antenne)")
        self.bias_tee.setToolTip("Alimente le SpyVerter ou un préamplificateur par le câble d'antenne.\n"
                                 "À laisser décoché si rien n'est à alimenter.")
        self.bias_tee.setChecked(bool(cfg["bias_tee"]))
        self.bias_tee.toggled.connect(self.on_bias_tee)
        self.decim = QtWidgets.QComboBox()
        self.decim.setToolTip("Divise le débit avant l'analyse : bande affichée plus étroite,\n"
                              "mais spectre et cascade d'autant plus détaillés.")
        self.decim.currentIndexChanged.connect(self.on_decim)
        self.span_label = QtWidgets.QLabel("")
        form.addRow("Débit", self.rate); form.addRow("Décimation", self.decim)
        form.addRow("Bande affichée", self.span_label); form.addRow("Gain", self.gain)
        self.headroom = QtWidgets.QLabel("—"); self.headroom.setWordWrap(True)
        self.headroom.setToolTip("Marge du convertisseur de l'Airspy avant saturation.  Au-delà, un signal fort s'étale sur toute la bande\n"
                                 "(grands traits horizontaux dans la cascade) et cache les autres : baisse le gain.\n"
                                 "Une vingtaine de dB au repos laisse de la place aux signaux forts.  Ne voit pas un préamplificateur\n"
                                 "qui saturerait avant l'Airspy.")
        form.addRow("Marge", self.headroom)
        form.addRow("Mode de gain", self.gain_mode); form.addRow(self.spyverter)
        self.calibrate = QtWidgets.QPushButton("Étalonner sur une porteuse connue…")
        self.calibrate.setToolTip("Accorder près d'un émetteur dont la fréquence exacte est connue (station de radiodiffusion,\n"
                                  "signal horaire…), puis cliquer : la correction SV PPM est calculée automatiquement.")
        self.calibrate.clicked.connect(lambda *_: self.on_calibrate())
        form.addRow("Correction SV PPM", self.sv_ppm); form.addRow(self.calibrate); form.addRow(self.bias_tee)
        self.shift_on = QtWidgets.QCheckBox("Décalage (autre convertisseur)")
        self.shift_on.setChecked(bool(cfg.get("shift_on", False)))
        self.shift_hz = QtWidgets.QSpinBox(); self.shift_hz.setRange(-2_000_000_000, 2_000_000_000)
        self.shift_hz.setGroupSeparatorShown(True); self.shift_hz.setSuffix(" Hz"); self.shift_hz.setKeyboardTracking(False)
        self.shift_hz.setValue(int(cfg.get("shift_hz", 0)))
        self.shift_hz.setToolTip("Fréquence affichée = fréquence de l'Airspy + décalage.\n"
                                 "Un convertisseur qui ajoute 125 MHz se compense avec -125 000 000.")
        self.shift_on.toggled.connect(self.on_shift); self.shift_hz.valueChanged.connect(self.on_shift)
        self.invert = QtWidgets.QCheckBox("Inverser le spectre"); self.invert.setChecked(bool(cfg.get("invert_iq", False)))
        self.dc_fix = QtWidgets.QCheckBox("Supprimer la raie centrale (continu)")
        self.dc_fix.setChecked(bool(cfg.get("remove_dc", False)))
        self.invert.toggled.connect(self.on_iq_options); self.dc_fix.toggled.connect(self.on_iq_options)
        form.addRow(self.shift_on); form.addRow(self.shift_hz); form.addRow(self.invert); form.addRow(self.dc_fix)
        self.on_iq_options()

        box = Section("Radio"); form = QtWidgets.QFormLayout(box); panel.addWidget(box)
        form.addRow(self.mode_grid)
        self.volume = self.slider(0, 100, int(cfg["volume"] * 100), self.on_audio)
        self.volume.setFixedWidth(120)
        self.volume.setToolTip("Volume")
        self.vol_box.addWidget(self.volume)
        self.squelch = self.slider(-150, 0, -150, self.on_audio)
        self.bw = QtWidgets.QSpinBox(); self.bw.setRange(100, 500000); self.bw.setSuffix(" Hz")
        self.bw.setSingleStep(100); self.bw.setKeyboardTracking(False); self.bw.valueChanged.connect(self.on_bw)
        self.agc = QtWidgets.QCheckBox("AGC (gain automatique)"); self.agc.setChecked(True)
        self.agc.toggled.connect(self.on_audio)
        self.agc_speed = QtWidgets.QComboBox()
        for label, key in AGC_SPEEDS:
            self.agc_speed.addItem(label, key)
        self.agc_speed.setCurrentIndex(max(self.agc_speed.findData(cfg.get("agc_speed", "medium")), 0))
        self.agc_speed.setToolTip("Temps pendant lequel le gain se maintient après un signal fort, puis vitesse à laquelle il remonte.\n"
                                  "Rapide : suit le morse et les signaux qui varient vite.  Lente : le bruit de fond ne remonte\n"
                                  "presque pas entre les mots.  Un claquement bref ne fait jamais baisser le gain.")
        self.agc_speed.currentIndexChanged.connect(self.on_audio)
        self.smeter = QtWidgets.QLabel("— dB")
        form.addRow("Squelch", self.squelch)
        self.stereo = QtWidgets.QCheckBox("FM stéréo"); self.stereo.setChecked(True)
        self.stereo.toggled.connect(self.on_audio)
        self.am_sync = QtWidgets.QCheckBox("AM synchrone (contre l'évanouissement)")
        self.am_sync.setChecked(bool(cfg.get("am_sync", False))); self.am_sync.toggled.connect(self.on_audio)
        self.cw_pitch = QtWidgets.QSpinBox(); self.cw_pitch.setRange(300, 1200); self.cw_pitch.setSingleStep(50)
        self.cw_pitch.setSuffix(" Hz"); self.cw_pitch.setValue(int(cfg.get("cw_pitch", 700)))
        self.cw_pitch.setKeyboardTracking(False); self.cw_pitch.valueChanged.connect(self.on_audio)
        form.addRow("Largeur du filtre", self.bw); form.addRow(self.agc); form.addRow("Vitesse de l'AGC", self.agc_speed)
        self.agc_quiet = self.slider(0, 30, int(cfg.get("agc_quiet", 10)), self.on_audio)
        self.agc_quiet.setToolTip("Seuil de l'AGC.  Quand personne ne parle, le souffle de la bande reste au moins à tant de décibels sous la voix,\n"
                                  "au lieu de remonter au même niveau.  Le programme mesure lui-même ce souffle à côté du signal.\n"
                                  "Station très faible qui sort trop bas : diminuer.  0 : pas de seuil.")
        form.addRow("Souffle sous la voix", self.valued(self.agc_quiet, lambda v: "-%d dB" % v if v else "aucun"))
        form.addRow(self.stereo)
        self.edge_lo = QtWidgets.QSpinBox(); self.edge_hi = QtWidgets.QSpinBox()
        for w in (self.edge_lo, self.edge_hi):
            w.setRange(-250000, 250000); w.setSuffix(" Hz"); w.setSingleStep(50); w.setKeyboardTracking(False)
            w.valueChanged.connect(self.on_edges)
        self.edge_lo.setToolTip("Filtre asymétrique : bords du filtre par rapport à la fréquence affichée.")
        self.anti_fading = QtWidgets.QCheckBox("Anti-fading (meilleure bande latérale)")
        self.anti_fading.setChecked(bool(cfg.get("anti_fading", False))); self.anti_fading.toggled.connect(self.on_audio)
        self.anti_fading.setEnabled(self.am_sync.isChecked())
        self.am_sync.toggled.connect(lambda on: self.anti_fading.setEnabled(bool(on)))
        self.binaural = QtWidgets.QCheckBox("Binaural (BLU / CW, au casque)")
        self.binaural.setChecked(bool(cfg.get("binaural", False))); self.binaural.toggled.connect(self.on_audio)
        self.filter_window = QtWidgets.QComboBox()
        self.filter_window.addItem("Automatique (Kaiser)", None)
        for name in ("Blackman-Harris", "Blackman", "Hann", "Hamming", "Poisson"):
            self.filter_window.addItem(name, name)
        self.filter_order = QtWidgets.QSpinBox(); self.filter_order.setRange(0, 3001); self.filter_order.setSingleStep(100)
        self.filter_order.setSpecialValueText("Automatique"); self.filter_order.setKeyboardTracking(False)
        self.filter_order.setToolTip("Nombre de coefficients du filtre : plus il est grand, plus les flancs sont raides.")
        self.filter_window.currentIndexChanged.connect(self.on_filter_shape)
        self.filter_order.valueChanged.connect(self.on_filter_shape)
        form.addRow("Bord bas", self.edge_lo); form.addRow("Bord haut", self.edge_hi)
        form.addRow("Type de filtre", self.filter_window); form.addRow("Ordre du filtre", self.filter_order)
        form.addRow(self.am_sync); form.addRow(self.anti_fading); form.addRow(self.binaural)
        form.addRow("Note CW", self.cw_pitch)
        form.addRow("Niveau du canal", self.smeter)

        box = Section("Affichage"); form = QtWidgets.QFormLayout(box); disp_tab.addWidget(box)
        disp_tab.addStretch(1)
        self.snap_box = QtWidgets.QCheckBox("Caler la fréquence sur la grille du pas"); self.snap_box.setChecked(bool(cfg.get("snap", True)))
        self.snap_box.toggled.connect(self.on_snap)
        self.on_snap(self.snap_box.isChecked())
        form.addRow(self.snap_box)
        self.show_bands = QtWidgets.QCheckBox("Plan de bandes sur le spectre"); self.show_bands.setChecked(True)
        self.show_bands.toggled.connect(self.on_show_bands)
        self.lock = QtWidgets.QCheckBox("Verrouiller la fréquence")
        self.lock.toggled.connect(lambda on: self.freq.setEnabled(not on))
        self.fft_size = QtWidgets.QComboBox()
        self.fft_size.addItem("Automatique (suit le zoom)", None)
        for n in FFT_SIZES:
            self.fft_size.addItem("{:,} points".format(n).replace(",", " "), n)
        self.fft_size.setCurrentIndex(max(self.fft_size.findData(cfg.get("fft_size")), 0))     # choix retenu d'une fois sur l'autre
        self.fft_size.currentIndexChanged.connect(lambda i: self.cfg.__setitem__("fft_size", self.fft_size.currentData()))
        self.fft_size.setToolTip("Résolution du spectre et de la cascade, comme « Resolution » dans SDR#.\n"
                                 "Automatique : la finesse suit le zoom (jusqu'à 1,7 Hz en zoom serré).\n"
                                 "Nombre de points imposé : la finesse vaut le débit divisé par ce nombre, quel que soit\n"
                                 "le zoom.  Plus de points : raies plus fines, mais image plus lente à réagir\n"
                                 "(il faut observer le signal plus longtemps) et plus de calcul.")
        self._fft_labels_fs = None
        self.fft_window = QtWidgets.QComboBox()
        for name, (hint, _) in WINDOWS.items():
            self.fft_window.addItem(name, name)
            self.fft_window.setItemData(self.fft_window.count() - 1, hint, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.fft_window.setCurrentIndex(max(self.fft_window.findData(cfg.get("fft_window", DEFAULT_WINDOW)), 0))
        self.fft_window.currentIndexChanged.connect(lambda i: self.cfg.__setitem__("fft_window", self.fft_window.currentData()))
        self.fft_info = QtWidgets.QLabel("")
        self.fft_info.setWordWrap(True)
        self.show_if = QtWidgets.QCheckBox("Fenêtre « Spectre FI »")
        self.show_af = QtWidgets.QCheckBox("Fenêtre « Spectre audio »")
        self.show_if.setChecked(bool(cfg.get("show_if", False))); self.show_af.setChecked(bool(cfg.get("show_af", False)))
        self.show_if.toggled.connect(self.on_show_analysis); self.show_af.toggled.connect(self.on_show_analysis)
        self.on_show_analysis()
        self.show_mem = QtWidgets.QCheckBox("Noms des mémoires sur le spectre")
        self.show_mem.setChecked(bool(cfg.get("show_mem", True)))
        self.show_mem.toggled.connect(lambda on: self.cfg.__setitem__("show_mem", bool(on)))
        self.peak_hold = QtWidgets.QCheckBox("Maintien des crêtes (courbe orange)")
        self.peak_hold.toggled.connect(lambda *_: self.trace.reset())
        self.avg_n = QtWidgets.QSpinBox(); self.avg_n.setRange(1, 50); self.avg_n.setValue(int(cfg.get("avg_n", 1)))
        self.avg_n.setSpecialValueText("Aucun")
        self.avg_n.setToolTip("Moyenne de plusieurs spectres successifs : le bruit se lisse et les signaux faibles ressortent.")
        self.avg_n.valueChanged.connect(lambda v: self.cfg.__setitem__("avg_n", int(v)))
        self.s_cal = QtWidgets.QSpinBox(); self.s_cal.setRange(-120, 60); self.s_cal.setSuffix(" dB")
        self.s_cal.setValue(int(cfg.get("s_cal", -20)))
        self.s_cal.setToolTip("Niveau en dBm = niveau mesuré (dB sous la pleine échelle) + cette valeur.\n"
                              "Elle dépend du gain : sans étalonnage, le S-mètre ne donne que des comparaisons.")
        self.s_cal.valueChanged.connect(lambda v: self.cfg.__setitem__("s_cal", int(v)))
        form.addRow(self.show_bands); form.addRow(self.show_mem); form.addRow(self.lock)
        form.addRow(self.show_if); form.addRow(self.show_af)
        form.addRow(self.peak_hold); form.addRow("Moyennage", self.avg_n); form.addRow("Étalonnage S-mètre", self.s_cal)
        form.addRow("Résolution (FFT)", self.fft_size); form.addRow("Fenêtre", self.fft_window); form.addRow(self.fft_info)
        self.wf_auto = QtWidgets.QCheckBox("Cascade : niveaux automatiques"); self.wf_auto.setChecked(bool(cfg.get("wf_auto", True)))
        self.wf_sharp = QtWidgets.QCheckBox("Cascade nette au zoom (temps et fréquence)")
        self.wf_sharp.setChecked(bool(cfg.get("wf_sharp", True)))
        self.wf_sharp.setToolTip("Au zoom serré, combine une analyse longue (raies fines) et des analyses courtes\n"
                                 "(suivi du temps) : morse, FT8 et voix restent nets.  Décochée : raies les plus\n"
                                 "fines possibles, mais tout ce qui change vite est étalé.")
        self.wf_sharp.toggled.connect(lambda on: self.cfg.__setitem__("wf_sharp", bool(on)))
        self.wf_min = QtWidgets.QSpinBox(); self.wf_max = QtWidgets.QSpinBox()
        for w, value in ((self.wf_min, cfg.get("wf_min", -110)), (self.wf_max, cfg.get("wf_max", -50))):
            w.setRange(-180, 20); w.setSuffix(" dB"); w.setSingleStep(2); w.setValue(int(value))
            w.valueChanged.connect(self.on_display)
        self.wf_auto.toggled.connect(self.on_wf_auto)
        self.wf_min.setEnabled(not self.wf_auto.isChecked()); self.wf_max.setEnabled(not self.wf_auto.isChecked())
        self.wf_memory = QtWidgets.QCheckBox("Cascade : passé net après un zoom (mémoire fine)")
        self.wf_memory.setChecked(self.cascade.memory is not None)
        self.wf_memory.setToolTip("Garde le spectre fin de toute la bande reçue pour chaque ligne de la cascade (84 Mo\n"
                                  "à 2,5 MS/s).  Après un zoom ou un déplacement, les lignes déjà tracées sont retracées\n"
                                  "à la nouvelle échelle au lieu d'être étirées, y compris là où l'on ne regardait pas.\n"
                                  "Décochée : moins de mémoire et de calcul, le passé reste flou après un zoom.")
        self.wf_memory.toggled.connect(self.on_wf_memory)
        form.addRow(self.wf_sharp)
        form.addRow(self.wf_memory)
        self.pace_on = QtWidgets.QCheckBox("Ralentir l'affichage quand l'ordinateur peine")
        self.pace_on.setChecked(bool(cfg.get("pace", True)))
        self.pace_on.setToolTip("Si le tracé de la fenêtre prend plus de la moitié du temps, le spectre et la cascade passent à 10, 5...\n"
                                "images par seconde.  La réception et le décodage gardent ainsi leur place.")
        self.pace_on.toggled.connect(self.on_pace)
        self.pace.enabled = self.pace_on.isChecked()
        form.addRow(self.pace_on)
        self.diag_btn = QtWidgets.QPushButton("Diagnostic de lenteur (20 s)")
        self.diag_btn.setToolTip("À lancer pendant que le programme rame : mesure où passe le temps, et écrit un fichier texte sur le Bureau.\n"
                                 "Il ne contient que des réglages, des durées et des noms de fonctions, rien de ce qui est reçu.")
        self.diag_btn.clicked.connect(self.on_diagnostic)
        form.addRow(self.diag_btn)
        form.addRow(self.wf_auto); form.addRow("Cascade min (bleu)", self.wf_min); form.addRow("Cascade max (rouge)", self.wf_max)
        self._floor_db = -100.0
        self.on_display()

        box = Section("Anti-bruit"); form = QtWidgets.QFormLayout(box); noise_tab.addWidget(box)
        noise_tab.addStretch(1)
        self.nb = QtWidgets.QCheckBox("NB : claquements brefs"); self.nb.toggled.connect(self.on_noise)
        self.nb.setToolTip("Efface les parasites brefs (clôture électrique, allumage, variateur) avant le filtre étroit.\n"
                           "Seuil : vers la gauche il efface plus de choses.  Sans parasite, il ne change rien au son.")
        self.nb_thr = self.slider(25, 100, 40, self.on_noise)                 # seuil x10 (en dessous de 2,5 il effacerait du bruit ordinaire)
        self.nr = QtWidgets.QCheckBox("NR : réduction de bruit"); self.nr.toggled.connect(self.on_noise)
        self.nr_method = QtWidgets.QComboBox()
        for label, key in NR_METHODS:
            self.nr_method.addItem(label, key)
        self.nr_method.setCurrentIndex(max(self.nr_method.findData(cfg.get("nr_method", "lsa")), 0))
        self.nr_method.setToolTip("MMSE-LSA : calcule le bruit et le retire ; agréable, mais ne rend guère la voix plus compréhensible.\n"
                                  "Réseau de neurones (RNNoise) : a appris ce qu'est une voix ; le meilleur choix pour une voix noyée dans le souffle.\n"
                                  "En AM, BLU et FM étroite.  Il efface le morse et la musique.  En mode CW, MMSE-LSA prend le relais.")
        self.nr_method.currentIndexChanged.connect(self.on_noise)
        self.nr_level = self.slider(6, 30, int(cfg.get("nr_level", 18)), self.on_noise)
        self.anf = QtWidgets.QCheckBox("ANF : notch automatique (porteuses)"); self.anf.toggled.connect(self.on_noise)
        self.anf.setToolTip("Retire les sifflements : toute porteuse fixe et permanente disparaît en une demi-seconde.\n"
                            "La voix, le morse et les modes numériques ne sont pas touchés.  Le son est retardé de 60 ms.")
        self.anf_keyed = QtWidgets.QCheckBox("ANF morse : morse sur une voix")
        self.anf_keyed.setChecked(bool(cfg.get("anf_keyed", False)))
        self.anf_keyed.toggled.connect(self.on_noise)
        self.anf_keyed.setToolTip("Retire une ou plusieurs émissions de morse posées sur une voix, en BLU et en AM.  Reconnues à leur phase, toujours\n"
                                  "celle du même oscillateur ; il faut une à deux secondes.  À couper sur de la musique ou du chant : une note tenue\n"
                                  "plus d'une seconde serait prise pour du morse.  Le son est retardé de 60 ms.")
        self.anf_info = QtWidgets.QLabel("")
        self.anf_info.setWordWrap(True)
        self.bursts = QtWidgets.QCheckBox("NB secteur : bouffées à 100 Hz")
        self.bursts.setChecked(bool(cfg.get("bursts", False)))
        self.bursts.toggled.connect(self.on_noise)
        self.bursts.setToolTip("Pour le ronflement rêche des alimentations, variateurs et lignes électriques : des bouffées de 0,3 à 2 ms, trop\n"
                               "longues pour le NB ordinaire.  Elles sont effacées puis rebouchées.  En AM, BLU et CW.  Les deux NB peuvent\n"
                               "servir ensemble ; le seuil est commun.  Le son est retardé de 10 ms.")
        self.bursts_info = QtWidgets.QLabel("")
        self.bursts_info.setWordWrap(True)
        self.clean_side = QtWidgets.QCheckBox("AM : côté le plus propre")
        self.clean_side.setChecked(bool(cfg.get("clean_side", False)))
        self.clean_side.toggled.connect(self.on_clean_side)
        self.clean_side.setToolTip("Une émission AM porte deux fois la même voix, de part et d'autre de sa porteuse.  Quand une station ou un\n"
                                   "sifflement déborde d'un côté, la voix est reprise de l'autre, fréquence par fréquence.\n"
                                   "Remplace l'AM synchrone et l'anti-fading tant que la case est cochée.  Le son est retardé de 80 ms.")
        self.clean_info = QtWidgets.QLabel("")
        self.clean_info.setWordWrap(True)
        self.anti_fading.toggled.connect(lambda on: self.clean_side.setChecked(False) if on else None)
        form.addRow(self.nb); form.addRow(self.bursts); form.addRow("Seuil des NB", self.valued(self.nb_thr, lambda v: "x " + ("%.1f" % (v / 10.0)).replace(".", ",")))
        form.addRow(self.bursts_info)
        form.addRow(self.nr); form.addRow("Méthode", self.nr_method); form.addRow("Réduction", self.valued(self.nr_level, lambda v: "%d dB" % v))
        form.addRow(self.anf); form.addRow(self.anf_keyed); form.addRow(self.anf_info)
        form.addRow(self.clean_side); form.addRow(self.clean_info)
        noise_form = form

        box = Section("Tonalité (voix et morse)"); form = QtWidgets.QFormLayout(box); noise_tab.addWidget(box)
        # Contour (façonnage de bande passante, style FT-710)
        self.contour_on = QtWidgets.QCheckBox("Contour (façonnage)")
        self.contour_on.setChecked(bool(cfg.get("contour_on", False)))
        self.contour_on.toggled.connect(self.on_contour)
        self.contour_freq = QtWidgets.QSpinBox(); self.contour_freq.setRange(400, 3000); self.contour_freq.setSuffix(" Hz")
        self.contour_freq.setValue(int(cfg.get("contour_freq", 1500))); self.contour_freq.setSingleStep(50)
        self.contour_freq.valueChanged.connect(self.on_contour)
        self.contour_gain = QtWidgets.QSpinBox(); self.contour_gain.setRange(-15, 15); self.contour_gain.setSuffix(" dB")
        self.contour_gain.setValue(int(cfg.get("contour_gain", 6))); self.contour_gain.valueChanged.connect(self.on_contour)
        self.contour_width = QtWidgets.QSpinBox(); self.contour_width.setRange(200, 2000); self.contour_width.setSuffix(" Hz")
        self.contour_width.setValue(int(cfg.get("contour_width", 800))); self.contour_width.valueChanged.connect(self.on_contour)
        form.addRow(self.contour_on)
        form.addRow("Fréquence Contour", self.contour_freq)
        form.addRow("Gain Contour", self.contour_gain)
        form.addRow("Largeur Contour", self.contour_width)

        # APF pour CW
        self.apf_on = QtWidgets.QCheckBox("APF CW (pic audio)")
        self.apf_on.setChecked(bool(cfg.get("apf_on", False)))
        self.apf_on.toggled.connect(self.on_apf)
        self.apf_width = QtWidgets.QSpinBox(); self.apf_width.setRange(30, 400); self.apf_width.setSuffix(" Hz")
        self.apf_width.setValue(int(cfg.get("apf_width", 100))); self.apf_width.setSingleStep(10)
        self.apf_width.valueChanged.connect(self.on_apf)
        self.apf_gain = QtWidgets.QSpinBox(); self.apf_gain.setRange(3, 24); self.apf_gain.setSuffix(" dB")
        self.apf_gain.setValue(int(cfg.get("apf_gain", 12))); self.apf_gain.valueChanged.connect(self.on_apf)
        form.addRow(self.apf_on)
        form.addRow("Largeur APF", self.apf_width)
        form.addRow("Gain APF", self.apf_gain)

        # Notch profond dans la boucle AGC
        self.deep_notch_on = QtWidgets.QCheckBox("Notch AGC (profond)")
        self.deep_notch_on.setToolTip("Coupe-bande manuel, étroit et profond, placé avant l'AGC : une porteuse parasite ne fait\n"
                                      "plus baisser le gain.  Largeur retirée = fréquence / Q (33 Hz à 1000 Hz pour Q = 30).\n"
                                      "Pour un sifflement dont on ne connaît pas la fréquence, le notch automatique (ANF) suffit.")
        self.deep_notch_on.setChecked(bool(cfg.get("deep_notch_on", False)))
        self.deep_notch_on.toggled.connect(self.on_deep_notch)
        self.deep_notch_freq = QtWidgets.QSpinBox(); self.deep_notch_freq.setRange(100, 4000)
        self.deep_notch_freq.setSuffix(" Hz"); self.deep_notch_freq.setSingleStep(10)
        self.deep_notch_freq.setValue(int(cfg.get("deep_notch_freq", 1000)))
        self.deep_notch_freq.valueChanged.connect(self.on_deep_notch)
        self.deep_notch_q = QtWidgets.QSpinBox(); self.deep_notch_q.setRange(10, 100)
        self.deep_notch_q.setValue(int(cfg.get("deep_notch_q", 30)))
        self.deep_notch_q.valueChanged.connect(self.on_deep_notch)
        noise_form.addRow(self.deep_notch_on)
        noise_form.addRow("Fréquence Notch AGC", self.deep_notch_freq)
        noise_form.addRow("Q Notch AGC", self.deep_notch_q)
        self.rf_notch_width = QtWidgets.QSpinBox(); self.rf_notch_width.setRange(50, 2000); self.rf_notch_width.setSuffix(" Hz")
        self.rf_notch_width.setSingleStep(50); self.rf_notch_width.setValue(int(cfg.get("rf_notch_width", 100)))
        self.rf_notch_width.valueChanged.connect(lambda v: self.cfg.__setitem__("rf_notch_width", int(v)))
        self.rf_notch_width.setToolTip("Maj + clic sur le spectre ou la cascade pose un notch sur la raie visée ; Maj + clic dessus le retire.\n"
                                       "Il reste attaché à cette fréquence quand on change d'accord, et il est gardé d'une fois à l'autre.\n"
                                       "Il agit avant la démodulation et l'AGC, en AM, BLU et CW.")
        self.rf_notch_info = QtWidgets.QLabel("")
        self.rf_notch_info.setWordWrap(True)
        clear = QtWidgets.QPushButton("Retirer les notchs de la cascade")
        clear.clicked.connect(lambda *_: self.on_rf_notch_clear())
        self.filters_reset = QtWidgets.QPushButton("Remise à zéro des filtres")
        self.filters_reset.setToolTip("Coupe tous les filtres de ce panneau et de « Tonalité », et remet la largeur normale du mode.\n"
                                      "Les notchs posés sur la cascade restent : ils ont leur propre bouton.")
        self.filters_reset.clicked.connect(lambda *_: self.on_filters_reset())
        noise_form.addRow("Notch : Maj + clic", self.rf_notch_width); noise_form.addRow(self.rf_notch_info); noise_form.addRow(clear)
        noise_form.addRow(self.filters_reset)

        box = Section("Enregistrement"); lay = QtWidgets.QHBoxLayout(box); panel.addWidget(box)
        self.rec_audio = QtWidgets.QPushButton("● Audio"); self.rec_audio.setCheckable(True)
        self.rec_audio.toggled.connect(lambda on: self.on_record(on, False))
        self.rec_iq = QtWidgets.QPushButton("● I/Q"); self.rec_iq.setCheckable(True)
        self.rec_iq.toggled.connect(lambda on: self.on_record(on, True))
        lay.addWidget(self.rec_audio); lay.addWidget(self.rec_iq)
        lay.addWidget(QtWidgets.QLabel("Format I/Q :"))
        self.iq_fmt = QtWidgets.QComboBox()
        self.iq_fmt.addItems(["WAV 16 bits", "CF32 (SDR#)"])
        self.iq_fmt.setCurrentIndex(1 if self.cfg.get("iq_format") == "cf32" else 0)
        self.iq_fmt.currentIndexChanged.connect(self.on_iq_fmt)
        lay.addWidget(self.iq_fmt)
        panel.addStretch(1)

        box = Section("Mémoires"); lay = QtWidgets.QVBoxLayout(box); mem_tab.addWidget(box, 1)
        self.mem_group = QtWidgets.QComboBox()
        self.mem_group.currentIndexChanged.connect(lambda *_: self.refresh_memories(keep_groups=True))
        self._mem_rows = []
        lay.addWidget(self.mem_group)
        self.mem = QtWidgets.QListWidget(); self.mem.itemDoubleClicked.connect(self.on_recall)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Mémoriser"); add.clicked.connect(self.on_mem_add)
        rem = QtWidgets.QPushButton("Supprimer"); rem.clicked.connect(self.on_mem_del)
        row.addWidget(add); row.addWidget(rem)
        row2 = QtWidgets.QHBoxLayout()
        imp = QtWidgets.QPushButton("Importer CSV…"); imp.clicked.connect(self.on_mem_import)
        exp = QtWidgets.QPushButton("Exporter CSV…"); exp.clicked.connect(self.on_mem_export)
        row2.addWidget(imp); row2.addWidget(exp)
        lay.addWidget(self.mem); lay.addLayout(row); lay.addLayout(row2)
        self.refresh_memories()

        box = Section("Scanner"); form = QtWidgets.QFormLayout(box); mem_tab.addWidget(box)
        self.scan_mem = QtWidgets.QPushButton("Scanner les mémoires"); self.scan_mem.setCheckable(True)
        self.scan_mem.toggled.connect(lambda on: self.on_scan(on, self.scan_mem))
        self.scan_lo, self.scan_hi = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for w, value in ((self.scan_lo, 145_000_000), (self.scan_hi, 146_000_000)):
            w.setRange(0, 1_800_000_000); w.setGroupSeparatorShown(True); w.setSuffix(" Hz")
            w.setSingleStep(100000); w.setValue(value)
        self.scan_range = QtWidgets.QPushButton("Scanner la plage"); self.scan_range.setCheckable(True)
        self.scan_range.toggled.connect(lambda on: self.on_scan(on, self.scan_range))
        hint = QtWidgets.QLabel("Le scanner s'arrête quand le niveau du canal dépasse le squelch, "
                                "et avance avec le pas et le mode choisis.")
        hint.setWordWrap(True)
        form.addRow(self.scan_mem); form.addRow("De", self.scan_lo); form.addRow("À", self.scan_hi)
        self.log_hits = QtWidgets.QCheckBox("Journal d'activité (fichier CSV du jour)")
        form.addRow(self.scan_range); form.addRow(self.log_hits); form.addRow(hint)

        box = Section("Radiodiffusion FM"); form = QtWidgets.QFormLayout(box); info_tab.addWidget(box)
        self.rds_ps = QtWidgets.QLabel("—")
        f = self.rds_ps.font(); f.setPointSize(16); f.setBold(True); self.rds_ps.setFont(f)
        self.rds_rt = QtWidgets.QLabel(""); self.rds_rt.setWordWrap(True)
        self.rds_misc = QtWidgets.QLabel("")
        self.stereo_label = QtWidgets.QLabel("—")
        form.addRow("Station (RDS)", self.rds_ps); form.addRow("Texte", self.rds_rt)
        form.addRow("PI / genre", self.rds_misc); form.addRow("Son", self.stereo_label)
        box = Section("FM étroite"); form = QtWidgets.QFormLayout(box); info_tab.addWidget(box)
        self.ctcss_label = QtWidgets.QLabel("—")
        self.dcs_label = QtWidgets.QLabel("—")
        form.addRow("Tonalité CTCSS", self.ctcss_label); form.addRow("Code DCS", self.dcs_label)
        box = Section("Spectre audio"); lay = QtWidgets.QVBoxLayout(box); info_tab.addWidget(box, 1)
        self.audio_plot = pg.PlotWidget()
        self.audio_plot.setFixedHeight(170)
        self.audio_plot.setLabel("bottom", "Fréquence", units="Hz")
        self.audio_plot.setYRange(-100, 0)
        self.audio_plot.setMouseEnabled(x=False, y=False)
        self.audio_curve = self.audio_plot.plot(pen=pg.mkPen("c"))
        self.audio_response = self.audio_plot.plot(pen=pg.mkPen("y", width=2))  # réponse des filtres
        lay.addWidget(self.audio_plot)

        # ---- ADS-B
        box = Section("ADS-B (1090 MHz)"); lay = QtWidgets.QVBoxLayout(box); dec_tab.addWidget(box)
        self.adsb_on = QtWidgets.QCheckBox("Activer le décodage ADS-B")
        self.adsb_on.toggled.connect(self.on_adsb)
        self.adsb_list = QtWidgets.QListWidget()
        self.adsb_list.setMaximumHeight(150)
        self.adsb_clear = QtWidgets.QPushButton("Effacer la liste ADS-B")
        self.adsb_clear.clicked.connect(lambda: self.adsb_list.clear())
        lay.addWidget(self.adsb_on)
        lay.addWidget(self.adsb_list)
        lay.addWidget(self.adsb_clear)
        self.adsb_map = MapWindow("adsb_map.html")             # fenêtre à part : jamais de WebEngine à côté des tracés OpenGL
        self.adsb_map_button = QtWidgets.QPushButton("Ouvrir la carte (avions, navires, stations)")
        self.adsb_map_button.clicked.connect(lambda *_: self.open_common_map())
        lay.addWidget(self.adsb_map_button)

        # ---- ACARS
        box = Section("ACARS (131.825 MHz)"); lay = QtWidgets.QVBoxLayout(box); dec_tab.addWidget(box)
        self.acars_on = QtWidgets.QCheckBox("Activer ACARS")
        self.acars_on.toggled.connect(self.on_acars)
        self.acars_list = QtWidgets.QListWidget()
        self.acars_list.setMaximumHeight(120)
        self.acars_clear = QtWidgets.QPushButton("Effacer ACARS")
        self.acars_clear.clicked.connect(lambda: self.acars_list.clear())
        lay.addWidget(self.acars_on)
        lay.addWidget(self.acars_list)
        lay.addWidget(self.acars_clear)

        # ---- AIS
        box = Section("AIS (bateaux, 161.975 / 162.025 MHz)"); lay = QtWidgets.QVBoxLayout(box); dec_tab.addWidget(box)
        self.ais_on = QtWidgets.QCheckBox("Activer AIS")
        self.ais_on.toggled.connect(self.on_ais)
        self.ais_list = QtWidgets.QListWidget()
        self.ais_list.setMaximumHeight(120)
        self.ais_clear = QtWidgets.QPushButton("Effacer AIS")
        self.ais_clear.clicked.connect(lambda: self.ais_list.clear())
        lay.addWidget(self.ais_on)
        lay.addWidget(self.ais_list)
        lay.addWidget(self.ais_clear)

        # ---- Compteurs : lecture de SON compteur (wireless M-Bus, 868,95 MHz), écoute seule
        box = Section("Compteurs (mon compteur, 868,95 MHz)"); form = QtWidgets.QFormLayout(box); dec_tab.addWidget(box)
        self.meter_id = QtWidgets.QLineEdit(str(cfg.get("meter_id", "")))
        self.meter_id.setPlaceholderText("ex. K24MB 004711, ou identifiant radio 12345678")
        self.meter_id.setToolTip("L'inscription du compteur Diehl (lettre, année, 2 lettres, 6 chiffres) ou les 8 caractères\n"
                                 "de l'identifiant radio.  Seules les trames de CE compteur sont lues et affichées.")
        self.meter_on = QtWidgets.QCheckBox("Lire mon compteur (écoute seule)")
        self.meter_on.toggled.connect(self.on_meter)
        self.meter_id.editingFinished.connect(self.on_meter_edit)
        self.meter_tune = QtWidgets.QPushButton("Accorder sur 868,95 MHz")
        self.meter_tune.clicked.connect(lambda *_: self.on_meter_tune())
        self.meter_find = QtWidgets.QPushButton("Trouver mon compteur (signal le plus fort)")
        self.meter_find.setCheckable(True)
        self.meter_find.setToolTip("Numéro radio inconnu : poser l'antenne CONTRE son compteur, baisser le gain, puis cliquer.  RadioLab ne retient que\n"
                                   "l'émetteur le plus fort et ne l'annonce qu'après 90 secondes d'écoute, s'il se détache nettement\n"
                                   "(entendu 3 fois, 10 dB de plus que tout autre).  Aucun autre émetteur n'est affiché ni gardé.")
        self.meter_find.toggled.connect(self.on_meter_find)
        self.meter_use = QtWidgets.QPushButton("Utiliser cette identité")
        self.meter_use.setEnabled(False)
        self.meter_use.clicked.connect(lambda *_: self.on_meter_use())
        self.meter_program = QtWidgets.QLineEdit(str(cfg.get("wmbusmeters", "")))
        self.meter_program.setPlaceholderText("facultatif : laisser vide (détection auto), ou wsl wmbusmeters")
        self.meter_program.editingFinished.connect(self.on_meter_edit)
        self.meter_program.setToolTip("wmbusmeters (externe, GPL v3) est détecté automatiquement (PATH, dossier de l'exe,\n"
                                      "tools\\wmbusmeters — voir tools/wmbusmeters/README.md) ; ce champ sert à forcer une commande\n"
                                      "(ex. wsl wmbusmeters). RadioLab lui donne les trames de mon compteur ; l'index\n"
                                      "apparaît dans le tableau. Sans clé du gestionnaire, les trames chiffrées restent illisibles.")
        self.meter_key = QtWidgets.QLineEdit("")
        self.meter_key.setEchoMode(QtWidgets.QLineEdit.Password)
        self.meter_key.setPlaceholderText("clé AES-128 fournie par le gestionnaire (32 hex) — non enregistrée")
        self.meter_key.editingFinished.connect(self.on_meter_edit)
        self.meter_key.setToolTip("Facultatif : TA clé AES-128 wMBus, fournie par le gestionnaire pour TON compteur (32 hexadécimaux).\n"
                                   "Elle n'est PAS écrite dans la config ni le dépôt : elle sert uniquement à passer --key= à wmbusmeters\n"
                                   "pour lire TES trames. Sans clé valide, une trame chiffrée reste illisible (aucun contournement).")
        self.meter_status = QtWidgets.QLabel("—"); self.meter_status.setWordWrap(True)
        hint = QtWidgets.QLabel("Débit de 2,5 MS/s, sans décimation, SpyVerter désactivé, antenne branchée sur l'Airspy "
                                "et posée près du compteur. Les trames des autres émetteurs sont ignorées dès leur "
                                "en-tête : ni affichées ni gardées. Une trame chiffrée n'est pas déchiffrée.")
        hint.setWordWrap(True)
        form.addRow("Mon compteur", self.meter_id); form.addRow(self.meter_on); form.addRow(self.meter_tune)
        form.addRow(self.meter_find); form.addRow(self.meter_use)
        form.addRow("wmbusmeters", self.meter_program); form.addRow("Clé AES (gestionnaire)", self.meter_key)
        form.addRow(self.meter_status); form.addRow(hint)

        # ---- onglet Décodage
        box = Section("Ma position"); form = QtWidgets.QFormLayout(box); dec_tab.addWidget(box)
        self.my_place = QtWidgets.QLineEdit(str(cfg.get("mesh_here", MY_LOCATOR)))      # nom de réglage d'avant, gardé
        self.my_place.setPlaceholderText("43.12, 5.93 ou JN33ad — vide : aucune distance")
        self.my_place.setToolTip("Latitude, longitude, ou locator.  Sert aux distances FT8 / FT4, et pour MeshCore aux distances,\n"
                                 "à la fin des trajets et au choix des relais proches.  Elle reste sur cet ordinateur.")
        self.my_place.editingFinished.connect(self.on_my_place)
        self.my_place_info = QtWidgets.QLabel(""); self.my_place_info.setWordWrap(True)
        form.addRow("Ma position", self.my_place); form.addRow(self.my_place_info)
        self.on_my_place()

        box = Section("MeshCore (mes canaux)"); form = QtWidgets.QFormLayout(box); dec_tab.addWidget(box)
        self.mesh_public = QtWidgets.QCheckBox("Lire le canal Public")
        self.mesh_public.setChecked(bool(cfg.get("mesh_public", True)))
        self.mesh_public.setToolTip("Le canal ouvert à tous : sa clé est publiée par MeshCore et installée dans tous les appareils.")
        self.mesh_public.toggled.connect(self.on_mesh_channels)
        self.mesh_hashtags = QtWidgets.QLineEdit(str(cfg.get("mesh_hashtags", "")))
        self.mesh_hashtags.setPlaceholderText("#test, #rouen")
        self.mesh_hashtags.setToolTip("Les canaux « # » que tu suis, séparés par des virgules, écrits exactement comme sur ton appareil.")
        self.mesh_hashtags.editingFinished.connect(self.on_mesh_channels)
        self.mesh_guide = QtWidgets.QPushButton("Ajouter les canaux du guide Var / Toulon")
        self.mesh_guide.setToolTip("Canaux publics du guide de démarrage : " + ", ".join(GUIDE_HASHTAGS))
        self.mesh_guide.clicked.connect(self.on_mesh_guide)
        self.mesh_private = QtWidgets.QLineEdit("")
        self.mesh_private.setEchoMode(QtWidgets.QLineEdit.Password)
        self.mesh_private.setPlaceholderText("nom=clé ; nom=clé — non enregistré")
        self.mesh_private.setToolTip("Tes canaux privés : la clé (hexadécimal ou base64) se lit dans l'application MeshCore, en partageant le canal.\n"
                                     "Le lien de partage « meshcore://channel/add?... » convient aussi.\n"
                                     "Elle n'est jamais enregistrée : à ressaisir à chaque lancement.")
        self.mesh_private.editingFinished.connect(self.on_mesh_channels)
        self.mesh_regions = QtWidgets.QLineEdit(str(cfg.get("mesh_regions", "")))
        self.mesh_regions.setPlaceholderText("autres régions à reconnaître : fr-76, ma-ville")
        self.mesh_regions.setToolTip("Un paquet ne porte qu'un code de région, pas son nom : on ne reconnaît que les noms déjà connus.\n"
                                     "Celles du guide Var / Toulon et les régions françaises le sont d'office ; ajoute ici les tiennes.")
        self.mesh_regions.editingFinished.connect(self.on_mesh_channels)
        self.mesh_info = QtWidgets.QLabel(""); self.mesh_info.setWordWrap(True)
        self.mesh_preset = QtWidgets.QComboBox()
        for name, hz, bandwidth, sf, cr, also in RADIO_PRESETS:
            self.mesh_preset.addItem("%s — %s MHz, %s kHz, SF%d" % (name, ("%.3f" % (hz / 1e6)).replace(".", ","),
                                                                    ("%g" % (bandwidth / 1e3)).replace(".", ","), sf), name)
        self.mesh_preset.setCurrentIndex(max(self.mesh_preset.findData(str(cfg.get("mesh_preset", RADIO_PRESETS[0][0]))), 0))
        self.mesh_preset.setToolTip("Réglage radio du réseau à écouter.  En le choisissant, le récepteur s'accorde sur sa fréquence.\n"
                                    "Seul le réglage français a été vérifié sur l'air ; les autres se vérifient dans l'application\n"
                                    "MeshCore (Réglages radio).  Un réglage hors liste : mode LORA, à régler à la main.")
        self.mesh_preset.activated.connect(self.on_mesh_preset)
        # Sans cela, la liste réclame la largeur de son texte le plus long : le panneau de gauche, qui ne défile pas
        # en largeur, voyait tous ses réglages coupés à droite.  Le texte entier se lit dans la liste dépliée.
        self.mesh_preset.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mesh_preset.setMinimumContentsLength(12)
        self.mesh_preset.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.mesh_preset.view().setMinimumWidth(520)
        self.mesh_alert = QtWidgets.QLineEdit(str(cfg.get("mesh_alert", "#emergency")))
        self.mesh_alert.setPlaceholderText("#emergency, #meteo — vide : pas d'alerte")
        self.mesh_alert.setToolTip("Un bip, et la ligne en rouge, quand un NOUVEAU message arrive sur l'un de ces canaux\n"
                                   "(il faut bien sûr que le canal soit lu : coché ou listé ci-dessus).")
        self.mesh_alert.editingFinished.connect(self.on_mesh_channels)
        self.mesh_words = QtWidgets.QLineEdit(str(cfg.get("mesh_words", "")))
        self.mesh_words.setPlaceholderText("Eric, Toulon — vide : pas d'alerte")
        self.mesh_words.setToolTip("Même alerte quand un nouveau message, de n'importe quel canal lu, contient l'un de ces mots.\n"
                                   "Mots entiers, accents et majuscules indifférents ; le nom de l'auteur ne compte pas.")
        self.mesh_words.editingFinished.connect(self.on_mesh_channels)
        self.mesh_log = QtWidgets.QCheckBox("Tenir un journal (fichier MeshCore_AAAAMMJJ.log)")
        self.mesh_log.setChecked(bool(cfg.get("mesh_log", False)))
        self.mesh_log.setToolTip("Écrit chaque paquet reçu dans un fichier texte, sur le Bureau (à défaut : dossier personnel).\n"
                                 "Les messages de tes canaux y figurent en clair : à toi de voir où tu gardes ce fichier.")
        self.mesh_log.toggled.connect(self.on_mesh_channels)
        form.addRow("Réseau", self.mesh_preset)
        form.addRow(self.mesh_public); form.addRow("Canaux #", self.mesh_hashtags); form.addRow(self.mesh_guide)
        form.addRow("Canaux privés", self.mesh_private); form.addRow("Régions", self.mesh_regions)
        self.mesh_keep = QtWidgets.QCheckBox("Garder les relais de la carte d'une fois sur l'autre")
        self.mesh_keep.setChecked(bool(cfg.get("mesh_keep", True)))
        self.mesh_keep.setToolTip("Un relais lointain n'annonce sa position qu'environ tous les deux jours : sans cela, la carte\n"
                                  "repartirait de zéro à chaque lancement.  Gardés 30 jours : répéteurs, salons, capteurs.\n"
                                  "Les appareils portés par quelqu'un ne sont jamais enregistrés.")
        self.mesh_keep.toggled.connect(self.on_mesh_channels)
        form.addRow("Alerte sonore", self.mesh_alert); form.addRow("Alerte sur un mot", self.mesh_words)
        form.addRow(self.mesh_log); form.addRow(self.mesh_keep); form.addRow(self.mesh_info)
        self._mesh_channels = []
        self.mesh_alarms = 0                                   # alertes sonores déclenchées
        self.mesh_log_path = None                              # dernier fichier journal écrit
        self.on_mesh_channels()

        box = Section("Décodage numérique (RTTY, PSK, CW, packet)"); form = QtWidgets.QFormLayout(box)
        dec_tab.addWidget(box)
        self.digi_kind = QtWidgets.QComboBox()
        for label, key in (("Aucun", None), ("RTTY automatique (vitesse et écart trouvés)", "RTTY"),
                           ("RTTY 45,45 bauds", "RTTY45"), ("RTTY 50 bauds", "RTTY50"), ("RTTY 75 bauds", "RTTY75"),
                           ("PSK automatique (31, 63 ou 125)", "PSK"), ("PSK31", "PSK31"),
                           ("PSK63", "PSK63"), ("PSK125", "PSK125"), ("CW (morse)", "CW"),
                           ("Packet HF 300 bauds (AX.25)", "PACKET300"),
                           ("APRS / packet VHF 1200 bauds (en NFM)", "APRS1200"),
                           ("AIS : navires (les deux canaux à la fois, vers 162,000 MHz)", "AIS"),
                           ("ACARS : avions (tous les canaux de la bande reçue, vers 131,700 MHz)", "ACARS"),
                           ("HFDL : avions en ondes courtes (en USB, ex. 8942 ou 6532 kHz)", "HFDL"),
                           ("Capteurs météo sans fil (vers 433,920 MHz)", "METEO433"),
                           ("Radiosondes : ballons météo (vers 403,000 MHz)", "SONDE"),
                           ("VDL2 : avions (tous les canaux, vers 136,690 MHz)", "VDL2"),
                           ("NAVTEX (518 et 490 kHz)", "NAVTEX"), ("Fax météo HF", "FAX"),
                           ("SSTV (images des radioamateurs)", "SSTV"),
                           ("Hellschreiber (texte en image)", "HELL"), ("WSPR (balises, autour de 1500 Hz)", "WSPR"),
                           ("FT8 (signaux faibles)", "FT8"), ("FT4 (signaux faibles)", "FT4"),
                           ("JS8Call Normal (signaux faibles)", "JS8"), ("JS8Call Fast", "JS8FAST"),
                           ("JS8Call Turbo", "JS8TURBO"), ("JS8Call Slow", "JS8SLOW"), ("JS8Call Ultra", "JS8ULTRA"),
                           ("Heure : DCF77 (77,5 kHz)", "DCF77"), ("Heure : Allouis (162 kHz)", "ALS162"),
                           ("Olivia (textes en signal faible, en USB)", "OLIVIA"),
                           ("Contestia (Olivia, deux fois plus rapide)", "CONTESTIA"),
                           # Ébauches : ces modes ne sont pas encore décodés (voir radiolab/dsp/hfdigi.py, DRAFTS).
                           # Ils restent visibles pour mémoire, mais n'affichent rien d'inventé.
                           ("JT65 (signaux faibles)", "JT65"),
                           ("M17 4-FSK (paquets et LSF, en NFM)", "M17"),
                           ("D-STAR (ébauche : ne décode pas encore)", "DSTAR"),
                           ("C4FM Yaesu (ébauche : ne décode pas encore)", "C4FM"),
                           ("DMR (ébauche : ne décode pas encore)", "DMR"),
                           ("FLEX, pagers (ébauche : ne décode pas encore)", "FLEX"),
                           ("Golay 24,12 (ébauche : un code correcteur, pas un mode radio)", "GOLAY")):
            self.digi_kind.addItem(label, key)
        self.digi_kind.currentIndexChanged.connect(self.on_decoders)
        self.digi_kind.currentIndexChanged.connect(self._on_digi_kind_changed)
        self.digi_center = QtWidgets.QSpinBox(); self.digi_center.setRange(300, 3000); self.digi_center.setSuffix(" Hz")
        self.digi_center.setSingleStep(10); self.digi_center.setValue(1000); self.digi_center.setKeyboardTracking(False)
        self.digi_center.valueChanged.connect(self.on_decoders)
        self.digi_shift = QtWidgets.QSpinBox(); self.digi_shift.setRange(50, 2000); self.digi_shift.setSuffix(" Hz")
        self.digi_shift.setSingleStep(10); self.digi_shift.setValue(170); self.digi_shift.setKeyboardTracking(False)
        self.digi_shift.valueChanged.connect(self.on_decoders)
        self.digi_shift.setToolTip("Écart entre les deux fréquences : 170 Hz chez les amateurs, 450 Hz pour la météo du DWD,\n"
                                   "85 Hz pour DDH47 (147,3 kHz).  « RTTY automatique » essaie aussi 170, 450 et 850 Hz.\n"
                                   "Le sens (normal ou inversé) est toujours trouvé tout seul, et la fréquence à 100 Hz près.")
        self.digi_format = QtWidgets.QComboBox()
        self.digi_format.addItem("Automatique (formats usuels)", "auto")
        for name in OLIVIA_FORMATS:
            self.digi_format.addItem("%s : %s tonalités, %s Hz" % ((name,) + tuple(name.split("/"))), name)
        self.digi_format.setToolTip("Automatique : 4/125, 4/250, 8/250, 8/500, 16/500, 16/1000 et 32/1000 sont cherchés ensemble.\n"
                                    "La fréquence audio est le milieu du signal, à 100 Hz près.")
        self.digi_format.currentIndexChanged.connect(self.on_decoders)
        self.cw_auto_speed = QtWidgets.QCheckBox("CW : vitesse automatique"); self.cw_auto_speed.setChecked(True)
        self.cw_wpm = QtWidgets.QSpinBox(); self.cw_wpm.setRange(5, 60); self.cw_wpm.setValue(20)
        self.cw_wpm.setSuffix(" mots/min"); self.cw_wpm.setEnabled(False)
        self.cw_auto_thr = QtWidgets.QCheckBox("CW : seuil automatique"); self.cw_auto_thr.setChecked(True)
        self.cw_thr = QtWidgets.QSpinBox(); self.cw_thr.setRange(-160, 0); self.cw_thr.setValue(-60)
        self.cw_thr.setSuffix(" dB"); self.cw_thr.setEnabled(False)
        self.cw_auto_speed.toggled.connect(self.on_cw_auto)
        self.cw_auto_thr.toggled.connect(self.on_cw_auto)
        self.cw_wpm.valueChanged.connect(self.on_decoders)
        self.cw_thr.valueChanged.connect(self.on_decoders)
        hint = QtWidgets.QLabel("Le texte décodé et le tracé du niveau s'affichent au-dessus du spectre ; les images "
                                "(fax, SSTV) sous la cascade. Fax et SSTV : en USB, cliquer au milieu du signal.")
        hint.setWordWrap(True)
        form.addRow("Mode", self.digi_kind); form.addRow("Fréquence audio", self.digi_center)
        form.addRow("Shift RTTY", self.digi_shift); form.addRow("Format Olivia, Contestia", self.digi_format)
        form.addRow(self.cw_auto_speed); form.addRow("Vitesse", self.cw_wpm)
        self.digi_clear2 = QtWidgets.QPushButton("Effacer le texte décodé")
        self.digi_clear2.clicked.connect(lambda *_: self.on_digi_clear())
        form.addRow(self.cw_auto_thr); form.addRow("Seuil", self.cw_thr); form.addRow(self.digi_clear2); form.addRow(hint)
        self._digi_buf = ""
        self._wspr_tuned = collections.deque(maxlen=400)      # fréquences successives (instant, Hz), pour dater le journal WSPR
        self.audio_marker = pg.InfiniteLine(pos=1000, angle=90, movable=False, pen=pg.mkPen("m"))
        self.audio_plot.addItem(self.audio_marker)
        self.audio_marker.setVisible(False)
        box = Section("POCSAG"); lay = QtWidgets.QVBoxLayout(box); dec_tab.addWidget(box, 1)
        self.pocsag = QtWidgets.QCheckBox("Décoder (mode NFM, 512 / 1200 / 2400 bit/s)")
        self.pocsag.toggled.connect(self.on_decoders)
        self.pocsag_list = QtWidgets.QListWidget(); self.pocsag_list.setWordWrap(True)
        self.pocsag_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pocsag_list.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.pocsag_clear = QtWidgets.QPushButton("Effacer les messages POCSAG")
        self.pocsag_clear.clicked.connect(lambda *_: self.on_pocsag_clear())
        lay.addWidget(self.pocsag); lay.addWidget(self.pocsag_list, 1); lay.addWidget(self.pocsag_clear)

        # ---- onglet Outils
        box = Section("Filtres audio"); form = QtWidgets.QFormLayout(box); tools_tab.addWidget(box)
        self.bass = self.slider(-12, 12, 0, self.on_fx)
        self.treble = self.slider(-12, 12, 0, self.on_fx)
        self.notch_list = QtWidgets.QListWidget(); self.notch_list.setMaximumHeight(70)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Ajouter un notch…"); add.clicked.connect(self.on_notch_add)
        rem = QtWidgets.QPushButton("Supprimer"); rem.clicked.connect(self.on_notch_del)
        row.addWidget(add); row.addWidget(rem)
        form.addRow("Graves (dB)", self.bass); form.addRow("Aigus (dB)", self.treble)
        form.addRow(self.notch_list); form.addRow(row)

        box = Section("Sortie audio"); form = QtWidgets.QFormLayout(box); tools_tab.addWidget(box)
        self.audio_device = QtWidgets.QComboBox()
        self.audio_device.addItem("Périphérique par défaut", "")
        try:
            import sounddevice
            for dev in sounddevice.query_devices():
                if dev["max_output_channels"] > 0 and self.audio_device.findData(dev["name"]) < 0:
                    self.audio_device.addItem(dev["name"], dev["name"])
        except Exception:
            pass
        self.audio_device.setCurrentIndex(max(self.audio_device.findData(cfg.get("audio_device", "")), 0))
        self.audio_device.currentIndexChanged.connect(self.on_audio_device)
        self.raw = QtWidgets.QCheckBox("Sortie brute du discriminateur (NFM)")
        self.raw.setToolTip("Pour un décodeur externe (DSD+, etc.) branché sur un câble audio virtuel :\n"
                            "bande plate jusqu'à 8 kHz, sans désaccentuation, squelch ni anti-bruit.")
        self.raw.toggled.connect(self.on_decoders)
        form.addRow(self.audio_device); form.addRow(self.raw)

        box = Section("Second récepteur (VFO B)"); form = QtWidgets.QFormLayout(box); tools_tab.addWidget(box)
        self.vfo2_on = QtWidgets.QCheckBox("Écouter une seconde fréquence")
        self.vfo2_freq = QtWidgets.QSpinBox(); self.vfo2_freq.setRange(0, 1_800_000_000)
        self.vfo2_freq.setGroupSeparatorShown(True); self.vfo2_freq.setSuffix(" Hz"); self.vfo2_freq.setSingleStep(1000)
        self.vfo2_freq.setKeyboardTracking(False); self.vfo2_freq.setValue(int(cfg["vfo_hz"]))
        self.vfo2_mode = QtWidgets.QComboBox()
        for m in ("AM", "LSB", "USB", "CW", "NFM", "WFM"):
            self.vfo2_mode.addItem(m, m)
        self.vfo2_mode.setCurrentIndex(2)
        self.vfo2_volume = self.slider(0, 100, 50, self.on_vfo2)
        self.vfo2_split = QtWidgets.QCheckBox("A à gauche, B à droite (sinon mélangés)")
        self.vfo2_copy = QtWidgets.QPushButton("B = fréquence et mode actuels")
        self.vfo2_copy.clicked.connect(lambda *_: self.on_vfo2_copy())
        for w in (self.vfo2_on, self.vfo2_split):
            w.toggled.connect(self.on_vfo2)
        self.vfo2_freq.valueChanged.connect(self.on_vfo2); self.vfo2_mode.currentIndexChanged.connect(self.on_vfo2)
        form.addRow(self.vfo2_on); form.addRow("Fréquence B", self.vfo2_freq); form.addRow("Mode B", self.vfo2_mode)
        form.addRow("Volume B", self.vfo2_volume); form.addRow(self.vfo2_split); form.addRow(self.vfo2_copy)
        self.vfo2_line = pg.InfiniteLine(pos=0, angle=90, movable=True, pen=pg.mkPen("c", width=2))
        self.vfo2_line.sigPositionChangeFinished.connect(lambda: self.vfo2_freq.setValue(int(round(self.vfo2_line.value()))))
        self.plot.addItem(self.vfo2_line)
        self.vfo2_line.setVisible(False)

        box = Section("TimeShift (écoute différée)"); form = QtWidgets.QFormLayout(box); tools_tab.addWidget(box)
        self.ts_on = QtWidgets.QCheckBox("Garder les dernières secondes en mémoire")
        self.ts_delay = self.slider(0, 0, 0, self.on_timeshift)
        self.ts_label = QtWidgets.QLabel("En direct")
        self.ts_live = QtWidgets.QPushButton("Revenir au direct")
        self.ts_live.clicked.connect(lambda *_: self.ts_delay.setValue(0))
        self.ts_on.toggled.connect(self.on_timeshift)
        form.addRow(self.ts_on); form.addRow("Retard", self.ts_delay); form.addRow(self.ts_label); form.addRow(self.ts_live)

        box = Section("Commande réseau"); form = QtWidgets.QFormLayout(box); tools_tab.addWidget(box)
        self.net_box = QtWidgets.QCheckBox("Serveur rigctl, 127.0.0.1:4532 (Gpredict)")
        self.net_box.toggled.connect(self.on_net)
        form.addRow(self.net_box)

        box = Section("CAT série"); form = QtWidgets.QFormLayout(box); tools_tab.addWidget(box)
        self.cat_box = QtWidgets.QCheckBox("Serveur CAT texte sur port COM (Gpredict série, OmniRig)")
        self.cat_box.toggled.connect(self.on_cat)
        self.cat_port = QtWidgets.QLineEdit(str(self.cfg.get("cat_port", "COM3")))
        self.cat_baud = QtWidgets.QComboBox()
        self.cat_baud.addItems(["4800", "9600", "19200", "38400", "57600", "115200"])
        self.cat_baud.setCurrentText(str(self.cfg.get("cat_baud", 9600)))
        self.cat_port.editingFinished.connect(self.on_cat_params)
        self.cat_baud.currentTextChanged.connect(self.on_cat_params)
        form.addRow(self.cat_box); form.addRow("Port COM", self.cat_port); form.addRow("Baud", self.cat_baud)

        box = Section("Enregistrements programmés"); lay = QtWidgets.QVBoxLayout(box); tools_tab.addWidget(box, 1)
        self.job_list = QtWidgets.QListWidget()
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Programmer…"); add.clicked.connect(self.on_job_add)
        rem = QtWidgets.QPushButton("Supprimer"); rem.clicked.connect(self.on_job_del)
        row.addWidget(add); row.addWidget(rem)
        lay.addWidget(self.job_list); lay.addLayout(row)
        self.refresh_jobs()

        box = Section("Raccourcis clavier"); lay = QtWidgets.QVBoxLayout(box); tools_tab.addWidget(box)
        keys = QtWidgets.QLabel("\n".join("%s : %s" % (KEY_NAMES.get(k, k), text) for k, text in SHORTCUTS))
        keys.setWordWrap(True)
        lay.addWidget(keys)
        self.install_shortcuts()
        side_layout.addStretch(1)
        self.status = self.statusBar()
        self.receive_state = QtWidgets.QLabel("")
        self.receive_state.setObjectName("receiveState")
        self.receive_state.setToolTip("Source et mode de réception courants")
        self.status.addPermanentWidget(self.receive_state)
        self._update_receive_state()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.on_timer)
        self.timer.start(50)
        self.mode_buttons[cfg["mode"] if cfg["mode"] in MODES else "USB"].setChecked(True)
        self._set_freq_display(cfg["vfo_hz"])
        self.freq_digits.set_value(cfg["vfo_hz"])
        try:
            self.radio.notches = [(float(hz), float(width)) for hz, width in cfg.get("rf_notches", [])]
        except (TypeError, ValueError):
            self.radio.notches = []
        self._show_notches()
        self.status.showMessage("Cliquer sur « ▶ Airspy » ou ouvrir un fichier I/Q.")

    # ------------------------------------------------------------ utilitaires
    def slider(self, lo, hi, value, slot):
        s = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        s.setRange(lo, hi); s.setValue(value); s.valueChanged.connect(slot)
        return s

    @staticmethod
    def valued(slider, text):
        """Un curseur avec sa valeur écrite à côté ; `text` la met en forme."""
        row, label = QtWidgets.QWidget(), QtWidgets.QLabel(text(slider.value()))
        lay = QtWidgets.QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        label.setMinimumWidth(44)
        lay.addWidget(slider, 1); lay.addWidget(label)
        slider.valueChanged.connect(lambda v: label.setText(text(v)))
        slider.value_label = label
        return row

    def fail(self, title, exc):
        QtWidgets.QMessageBox.warning(self, title, str(exc))

    def _set_freq_display(self, hz):
        self._updating = True
        self.freq.setValue(int(round(hz)))
        self._updating = False

    def current_mode(self):
        return self.radio.rx.mode if self.ready() else self.cfg["mode"]

    def ready(self):
        return self.radio.source is not None and self.radio.rx is not None

    def _update_receive_state(self):
        if not hasattr(self, "receive_state"):
            return
        if not self.ready():
            state = "Arrêté"
        elif self.is_file():
            state = "Fichier I/Q"
        elif self.radio.running:
            state = "Airspy"
        else:
            state = "Source prête"
        self.receive_state.setText("%s | %s" % (state, self.current_mode()))

    # ------------------------------------------------------- source / marche
    def toggle_airspy(self):
        r = self.radio
        if r.running and r.source.kind == "airspy":
            r.stop()
            self.btn_start.setText("▶ Airspy")
            self._update_receive_state()
            return
        try:
            if r.source is None or r.source.kind != "airspy":
                from .sources.airspy import AirspySource, AirspyError
                try:
                    src = AirspySource(self.cfg.get("dll_path") or None)
                except AirspyError as e:
                    if "introuvable" not in str(e):
                        raise
                    path, _ = QtWidgets.QFileDialog.getOpenFileName(
                        self, "Indiquer airspy.dll (64 bits)", "", "Bibliothèque Airspy (*.dll *.so* *.dylib)")
                    if not path:
                        return
                    src = AirspySource(path)
                    self.cfg["dll_path"] = path
                rate = self.cfg["sample_rate"] if self.cfg["sample_rate"] in src.sample_rates else src.sample_rates[0]
                src.set_sample_rate(rate)
                src.set_sv_ppm(self.sv_ppm.value())
                src.set_shift(self.current_shift())
                src.set_spyverter(self.spyverter.isChecked())
                src.set_bias_tee(self.bias_tee.isChecked())
                src.set_gain(self.gain.value(), self.gain_mode.currentData())
                vfo = self.freq.value()
                r.decimation = self.pick_decimation(src.sample_rate)
                src.set_center(vfo - 0.125 * src.sample_rate / r.decimation)
                r.set_source(src)
                self.after_source(vfo)
            r.start()
            self.btn_start.setText("■ Arrêter")
            self._update_receive_state()
        except Exception as e:
            self.fail("Airspy", e)

    def open_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Fichier I/Q", self.cfg["record_dir"], "I/Q (*.wav *.cf32)")
        if path:
            self.open_iq(path)

    def open_iq(self, path, rate=None):
        try:
            if path.lower().endswith(".cf32") and not rate:            # .cf32 n'a pas d'en-tête : demander le débit
                rate = int(self.cfg.get("file_rate") or 0)
                if not rate:
                    rate, ok = QtWidgets.QInputDialog.getInt(self, "Fichier .cf32", "Débit en S/s :",
                                                             1_000_000, 1_000, 100_000_000, 1_000)
                    if not ok:
                        return
                    self.cfg["file_rate"] = rate
                    save_config(self.cfg)
            src = IQFileSource(path, loop=True, realtime=True, sample_rate=rate)
            self.radio.decimation = self.pick_decimation(src.sample_rate)
            self.radio.set_source(src)
            self.after_source(src.center_hz)
            self.radio.start()
            self.btn_start.setText("▶ Airspy")
            self._update_receive_state()
            self.status.showMessage("Lecture en boucle : %s" % os.path.basename(path))
            self.play_pause.setChecked(False)
        except Exception as e:
            self.fail("Fichier I/Q", e)

    def after_source(self, vfo_hz):
        """Réapplique les réglages de l'interface à la nouvelle source."""
        r = self.radio
        self._updating = True
        self.rate.clear()
        for sr in r.source.sample_rates:
            self.rate.addItem("%.3g MS/s" % (sr / 1e6), sr)
        self.rate.setCurrentIndex(max(self.rate.findData(r.source.sample_rate), 0))
        self.decim.clear()
        for d in allowed_decimations(r.source.sample_rate):
            self.decim.addItem("Aucune" if d == 1 else str(d), d)
        self.decim.setCurrentIndex(max(self.decim.findData(r.decimation), 0))
        self._updating = False
        self.player.setVisible(self.is_file())
        self.trace.reset()
        fs = r.sample_rate
        self.span_label.setText("%s kHz (%s kS/s)" % (("%.6g" % (0.8 * fs / 1e3 if r.decimation > 1 else fs / 1e3)).replace(".", ","),
                                                      ("%.6g" % (fs / 1e3)).replace(".", ",")))
        self.on_mode(self.cfg["mode"] if self.cfg["mode"] in MODES else "USB")   # le mode choisi, même pour une nouvelle source
        self.on_audio(); self.on_noise(); self.on_fx(); self.on_decoders()
        self.on_filter_shape(); self.on_vfo2(); self.on_timeshift(); self.show_filter()
        self.on_contour(); self.on_apf(); self.on_deep_notch()
        r.tune(vfo_hz)
        self._set_freq_display(r.vfo_hz)
        self.frame_view(full=True)
        self._update_receive_state()

    def frame_view(self, full=False, shift=0.0):
        """Cadre le spectre : toute la bande reçue, ou le même zoom décalé avec la fréquence centrale."""
        r = self.radio
        fs = r.sample_rate
        lo, hi = r.center_hz - fs / 2, r.center_hz + fs / 2
        vb = self.plot.getViewBox()
        vb.setLimits(xMin=None, xMax=None)
        if full:
            self.plot.setXRange(lo, hi, padding=0)
        else:
            x0, x1 = vb.viewRange()[0]
            self.plot.setXRange(x0 + shift, x1 + shift, padding=0)
        vb.setLimits(xMin=lo, xMax=hi)                         # on ne peut pas sortir de la bande reçue
        self._shown_center = r.center_hz

    def follow_vfo(self):
        """Fait glisser la vue quand la fréquence écoutée approche d'un bord ou sort de l'écran.

        Appelé seulement quand la fréquence change : on reste libre de faire glisser la vue ailleurs à la main.
        """
        r = self.radio
        self._followed_vfo = r.vfo_hz
        fs = r.sample_rate
        lo, hi = r.center_hz - fs / 2, r.center_hz + fs / 2
        x0, x1 = self.plot.getViewBox().viewRange()[0]
        width = x1 - x0
        if width >= fs * 0.999:
            return                                             # toute la bande est déjà visible
        margin = 0.1 * width
        if r.vfo_hz < x0 + margin:
            x0 = r.vfo_hz - margin
        elif r.vfo_hz > x1 - margin:
            x0 = r.vfo_hz + margin - width
        else:
            return
        x0 = min(max(x0, lo), hi - width)                      # sans dépasser la bande reçue
        self.plot.setXRange(x0, x0 + width, padding=0)

    # --------------------------------------------------------------- accord
    def tune(self, hz):
        """Accord demandé par l'utilisateur (clic, saisie, mémoire) : arrête le scanner."""
        self.stop_scan()
        if self.lock.isChecked():
            self._set_freq_display(self.radio.vfo_hz if self.ready() else self.freq.value())
            return
        if not self.ready():
            self._set_freq_display(hz)
            return
        try:
            self.radio.tune(hz)
        except Exception as e:
            self.fail("Accord", e)
        self._set_freq_display(self.radio.vfo_hz)

    def on_digit(self, delta):
        """Clic ou molette sur un chiffre du grand afficheur : la fréquence varie de l'unité de ce chiffre."""
        self.tune(float(max(0, self.freq.value() + delta)))

    def on_side(self, on):
        self.cfg["side_visible"] = bool(on)
        self.side.setVisible(bool(on))

    def on_mute(self, on):
        self.mute.setText("🔇 Muet" if on else "🔊 Son")
        self.on_audio()

    # ------------------------------------------------- clavier et souris
    def install_shortcuts(self):
        actions = {"Right": lambda: self.key_step(1), "Left": lambda: self.key_step(-1),
                   "Ctrl+Right": lambda: self.key_step(10), "Ctrl+Left": lambda: self.key_step(-10),
                   "PgUp": lambda: self.key_mode(1), "PgDown": lambda: self.key_mode(-1),
                   "Space": lambda: self.mute.setChecked(not self.mute.isChecked()),
                   "M": lambda: self.on_mem_add(),
                   "R": lambda: self.rec_audio.setChecked(not self.rec_audio.isChecked()),
                   "L": lambda: self.lock.setChecked(not self.lock.isChecked()),
                   "P": lambda: self.play_pause.setChecked(not self.play_pause.isChecked()),
                   "F1": lambda: self.show_shortcuts()}
        self.key_actions = actions
        self._shortcuts = []
        for key, _ in SHORTCUTS:
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.activated.connect(actions[key])
            self._shortcuts.append(sc)

    def key_step(self, steps):
        self.freq.stepBy(steps)

    def key_mode(self, direction):
        mode = self.current_mode()
        i = MODE_ORDER.index(mode) if mode in MODE_ORDER else 0
        self.on_mode(MODE_ORDER[(i + direction) % len(MODE_ORDER)])

    def show_shortcuts(self):
        QtWidgets.QMessageBox.information(
            self, "Raccourcis clavier", "\n".join("%s : %s" % (KEY_NAMES.get(k, k), text) for k, text in SHORTCUTS))

    def band_dragging(self):
        """Vrai pendant que l'utilisateur tire la zone du filtre ou l'un de ses bords."""
        try:
            return self.band.moving is True or any(line.moving is True for line in self.band.lines)
        except TypeError:
            return False

    def set_band(self, lo, hi):
        """Place la zone du filtre depuis le programme (sans que cela compte pour un geste de l'utilisateur)."""
        if self.band_dragging():
            return
        self._band_set = True
        self.band.setRegion((lo, hi))
        self._band_set = False

    def on_band_signal(self):
        if not self._band_set:
            lo, hi = self.band.getRegion()
            self.on_band_dragged(float(lo), float(hi))

    def on_band_dragged(self, lo, hi):
        """La zone du filtre a été tirée à la souris : milieu = nouvelle fréquence, bord = nouvelle largeur."""
        if not self.ready():
            return
        r = self.radio
        old_lo, old_hi = r.passband()
        if abs((hi - lo) - (old_hi - old_lo)) < 1.0:              # même largeur : toute la zone a été déplacée
            hz = r.vfo_hz + (lo - old_lo)
            self.tune(snap(hz, self.step.currentData() or 1) if self.snap_box.isChecked() else round(hz))
            return
        shift = old_lo - (r.vfo_hz + r.rx.lo)                     # décalage d'affichage (note de la CW)
        new_lo, new_hi = lo - r.vfo_hz - shift, hi - r.vfo_hz - shift
        if new_hi - new_lo >= 50:
            r.rx.set_filter(new_lo, new_hi)
        self.show_filter()

    # ------------------------------------------------------ étalonnage
    def on_calibrate(self):
        """Calcule la correction SV PPM à partir d'une porteuse dont l'utilisateur donne la fréquence exacte."""
        r = self.radio
        if not self.ready() or r.source.kind != "airspy" or not self.spyverter.isChecked():
            self.fail("Étalonnage", "L'étalonnage règle la correction du SpyVerter : il faut l'Airspy en marche, "
                                    "case SpyVerter cochée.")
            return
        true_hz, ok = QtWidgets.QInputDialog.getInt(
            self, "Étalonnage", "Fréquence exacte de la porteuse, en hertz :", int(snap(r.vfo_hz, 1000)), 0, 60_000_000)
        if not ok:
            return
        found = r.measure_carrier(float(true_hz))
        if found is None or found[1] < 15.0:
            self.fail("Étalonnage", "Aucune porteuse nette à moins de 3 kHz de cette fréquence.")
            return
        ppm = self.sv_ppm.value() + (found[0] - true_hz) / 120.0      # 1 ppm de l'oscillateur 120 MHz = 120 Hz
        if abs(ppm) > 100.0:
            self.fail("Étalonnage", "Correction calculée invraisemblable (%.1f ppm) : mauvaise porteuse ?" % ppm)
            return
        self.sv_ppm.setValue(round(ppm, 2))
        self.status.showMessage("Étalonnage : porteuse mesurée à %+.1f Hz, correction SV PPM réglée à %.2f ppm"
                                % (found[0] - true_hz, self.sv_ppm.value()))

    # ---------------------------------------------------- lecteur de fichier
    def is_file(self):
        return self.radio.source is not None and self.radio.source.kind == "file"

    def on_play_pause(self, paused):
        self.play_pause.setText("▶" if paused else "⏸")
        if self.is_file():
            self.radio.source.paused = bool(paused)

    def on_play_seek(self, value):
        if not self._player_set and self.is_file():
            self.radio.source.seek(value / 1000.0)

    def update_player(self):
        src = self.radio.source
        pos = src.position()
        self._player_set = True
        self.play_pos.setValue(int(round(1000 * pos)))
        self._player_set = False
        now, total = int(pos * src.duration_s), int(src.duration_s)
        self.play_time.setText("%d:%02d / %d:%02d" % (now // 60, now % 60, total // 60, total % 60))

    # ------------------------------------------------------ images reçues
    def clear_picture(self):
        self.pic_rows = []
        self.pic_img.clear()

    def picture(self):
        """L'image en cours (tableau uint8), cadrage manuel appliqué ; None s'il n'y a rien."""
        if not self.pic_rows:
            return None
        img = np.array(self.pic_rows)
        if self.pic_shift.value():
            img = np.roll(img, -int(self.pic_shift.value() / 100.0 * img.shape[1]), axis=1)
        return img

    def show_picture(self):
        img = self.picture()
        if img is None:
            return
        img = img[-PIC_SHOWN_ROWS:]
        if img.ndim == 2:
            self.pic_img.setImage(img, autoLevels=False, levels=(0, 255))
        else:
            self.pic_img.setImage(img, autoLevels=False)
        self.pic_plot.getViewBox().autoRange(padding=0)

    def save_picture(self, kind=None):
        img = self.picture()
        if img is None or len(img) < 8:
            return None
        kind = kind or (self.radio.rx.digi_kind if self.ready() and self.radio.rx.digi_kind in ("FAX", "SSTV", "HELL") else "image")
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%SZ")
        path = os.path.join(self.cfg["record_dir"], "PyPhantom_%s_%s.png" % (stamp, kind))
        try:
            os.makedirs(self.cfg["record_dir"], exist_ok=True)
            write_png(path, img)
        except OSError as e:
            self.fail("Image", e)
            return None
        self.status.showMessage("Image enregistrée : %s" % path)
        return path

    def update_picture(self, d):
        """Récupère les lignes d'image produites par le décodeur (fax ou SSTV) et les affiche."""
        if d is not self._pic_decoder:                           # nouveau décodeur : on repart d'une image vide
            self._pic_decoder, self.pic_id, self.pic_done = d, d.image_id, d.finished
            self.clear_picture()
        if d.image_id != self.pic_id:                            # une nouvelle image commence
            self.pic_id = d.image_id
            self.clear_picture()
        if hasattr(d, "tape"):                                   # Hellschreiber : une bande qui défile, redessinée en entier
            self.pic_rows = list(d.tape())
            self.show_picture()
        rows = d.take_rows()
        if rows:
            if self.pic_rows and len(rows[0]) != len(self.pic_rows[0]):
                self.pic_rows = []
            self.pic_rows = (self.pic_rows + rows)[-PIC_MAX_ROWS:]
            self.show_picture()
        if d.finished != self.pic_done:                          # image terminée : enregistrée d'office
            self.pic_done = d.finished
            self.save_picture(self.radio.rx.digi_kind)
        self.pic_title.setText("Image reçue : %d lignes" % len(self.pic_rows))

    def visible_memories(self, lo, hi):
        """Mémoires dont la fréquence tombe dans la bande affichée : [(Hz, nom)], triées, en nombre limité."""
        found = sorted((float(m["hz"]), m["name"]) for m in self.cfg["memories"] if lo <= float(m["hz"]) <= hi)
        return found[:MEM_LABELS]

    def update_mem_labels(self):
        x0, x1 = self.plot.getViewBox().viewRange()[0]
        shown = self.visible_memories(x0, x1) if self.show_mem.isChecked() else []
        top, height = float(self.offset_db.value()), float(self.range_db.value())
        for i, item in enumerate(self.mem_labels):
            if i < len(shown):
                item.setText(shown[i][1])
                item.setPos(shown[i][0], top - (i % 3) * height / 16.0)     # trois hauteurs : les noms voisins se gênent moins
            item.setVisible(i < len(shown))

    def on_freq(self, value):
        if not self._updating:
            self.tune(float(value))

    def on_wheel_steps(self, steps):
        """Molette sur le spectre ou la cascade : la fréquence avance du pas choisi, calée sur sa grille."""
        self.freq.stepBy(steps)

    def on_step(self, index):
        hz = self.step.itemData(index)
        self.freq.grid = float(hz)
        self.freq.setSingleStep(max(int(round(hz)), 1))
        self.cfg["step_hz"] = hz

    def on_click(self, ev, widget):
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        pos = ev.scenePos()
        vb = widget.getViewBox()
        if vb.sceneBoundingRect().contains(pos):
            hz = vb.mapSceneToView(pos).x()
            if ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
                x0, x1 = vb.viewRange()[0]
                self.on_rf_notch(hz, 4.0 * (x1 - x0) / max(widget.width(), 100))
                return
            exact = self.signal_to_vfo(hz) if self.ready() else None
            if exact is not None:                                  # décodeur HF actif : on vise le signal cliqué
                self.tune(round(exact))
            else:
                self.tune(snap(hz, self.step.currentData() or 1) if self.snap_box.isChecked() else round(hz))

    # -------------------------------------------- notchs posés sur la cascade, remise à zéro
    def on_rf_notch(self, hz, reach_hz):
        """Maj + clic : pose un notch sur la raie la plus proche, ou retire celui qui est là.  `reach_hz` : imprécision du clic."""
        if not self.ready():
            return
        what, at = self.radio.toggle_notch(hz, self.rf_notch_width.value(), float(np.clip(reach_hz, 30.0, 2000.0)))
        self.note("Notch %s : %s kHz" % (what, ("%.3f" % (at / 1e3)).replace(".", ",")))
        self._show_notches()

    def on_rf_notch_clear(self):
        self.radio.notches = []
        if self.radio.rx is not None:
            self.radio.place_notches()
        self._show_notches()

    def _show_notches(self):
        """Dessine les notchs, en donne la liste et les mémorise."""
        notches = self.radio.notches
        self.cfg["rf_notches"] = [[hz, width] for hz, width in notches]
        for plot, mark in self.notch_marks:
            plot.removeItem(mark)
        self.notch_marks = []
        for hz, width in notches:
            for plot in (self.plot, self.wf_plot):
                mark = pg.LinearRegionItem(values=(hz - width / 2, hz + width / 2), movable=False, brush=(255, 60, 60, 70), pen=pg.mkPen((255, 90, 90, 170)))
                plot.addItem(mark, ignoreBounds=True)
                self.notch_marks.append((plot, mark))
        shown = ", ".join(("%.3f" % (hz / 1e3)).rstrip("0").rstrip(".").replace(".", ",") for hz, _ in notches[:6])
        self.rf_notch_info.setText("" if not notches else "%d notch%s (kHz) : %s%s" % (len(notches), "s" if len(notches) > 1 else "", shown, "..." if len(notches) > 6 else ""))

    def on_filters_reset(self):
        """Tous les filtres coupés, réglages d'origine, largeur normale du mode (comme le « DSP RESET » des postes récents)."""
        for box in (self.nb, self.bursts, self.nr, self.anf, self.anf_keyed, self.clean_side, self.deep_notch_on, self.contour_on, self.apf_on):
            box.setChecked(False)
        self.nb_thr.setValue(40); self.nr_level.setValue(18); self.agc_quiet.setValue(10)
        if self.ready():
            self.on_mode(self.radio.rx.mode)
        self.note("Filtres coupés, largeur normale du mode")

    def on_mode(self, mode):
        self.mode_buttons[mode].setChecked(True)
        self.cfg["mode"] = mode
        if self.ready():
            try:
                self.radio.set_mode(mode)
            except ValueError as e:
                self.fail("Mode", e)
                return
            self.show_filter()
            self.on_noise()
            self.on_decoders()
        self._update_receive_state()

    def show_filter(self):
        """Recopie dans l'interface le filtre en vigueur (largeur et bords)."""
        rx = self.radio.rx
        self._updating = True
        self.bw.setValue(int(rx.hi - rx.lo))
        self.edge_lo.setValue(int(round(rx.lo))); self.edge_hi.setValue(int(round(rx.hi)))
        self._updating = False

    def on_bw(self, width):
        if self._updating or not self.ready():
            return
        rx = self.radio.rx
        if rx.mode == "USB":
            rx.set_filter(100.0, 100.0 + width)
        elif rx.mode == "LSB":
            rx.set_filter(-100.0 - width, -100.0)
        elif rx.mode == "CW":
            rx.set_filter(rx.cw_pitch - width / 2, rx.cw_pitch + width / 2)
        else:
            rx.set_filter(-width / 2, width / 2)
        self.show_filter()

    def on_edges(self, *_):
        """Filtre asymétrique : les deux bords sont réglés séparément."""
        if self._updating or not self.ready():
            return
        if self.edge_hi.value() - self.edge_lo.value() >= 50:
            self.radio.rx.set_filter(self.edge_lo.value(), self.edge_hi.value())
        self.show_filter()

    def on_filter_shape(self, *_):
        if self.ready():
            self.radio.rx.set_filter_shape(self.filter_window.currentData(), self.filter_order.value() or None)

    # ------------------------------------------------------------ réglages
    def on_rate(self, index):
        r = self.radio
        if self._updating or not self.ready() or r.source.kind != "airspy" or index < 0:
            return
        was_running, vfo = r.running, r.vfo_hz
        try:
            r.stop()
            r.source.set_sample_rate(self.rate.itemData(index))
            self.cfg["sample_rate"] = r.source.sample_rate
            src, r.source = r.source, None                      # même appareil, nouveau débit
            r.decimation = self.pick_decimation(src.sample_rate)
            src.set_center(vfo - 0.125 * src.sample_rate / r.decimation)
            r.set_source(src)
            self.after_source(vfo)
            if was_running:
                r.start()
        except Exception as e:
            self.fail("Débit", e)

    def pick_decimation(self, source_rate):
        """La décimation mémorisée si ce débit la permet, sinon la plus forte permise en dessous."""
        wanted = int(self.cfg.get("decimation", 1))
        return max([d for d in allowed_decimations(source_rate) if d <= wanted] or [1])

    def on_decim(self, index):
        r = self.radio
        if self._updating or not self.ready() or index < 0:
            return
        was_running, vfo = r.running, r.vfo_hz
        try:
            self.cfg["decimation"] = int(self.decim.itemData(index))
            r.stop()
            r.set_decimation(self.cfg["decimation"])
            if r.source.kind == "airspy":                       # recentrer : la bande reçue est plus étroite
                r.source.set_center(vfo - 0.125 * r.sample_rate)
                r.center_hz = float(r.source.center_hz)
            self.after_source(vfo)
            if was_running:
                r.start()
        except Exception as e:
            self.fail("Décimation", e)

    def on_gain(self, *_):
        self.cfg["gain"], self.cfg["gain_mode"] = self.gain.value(), self.gain_mode.currentData()
        if self.ready() and self.radio.source.kind == "airspy":
            try:
                self.radio.source.set_gain(self.gain.value(), self.gain_mode.currentData())
            except Exception as e:
                self.fail("Gain", e)

    def on_sv_ppm(self, ppm):
        self.cfg["sv_ppm"] = float(ppm)
        if self.ready() and self.radio.source.kind == "airspy":
            try:
                self.radio.source.set_sv_ppm(ppm)
                self.radio.set_center(self.radio.center_hz)      # même affichage, fréquence matérielle corrigée
            except Exception as e:
                self.fail("Correction SV PPM", e)

    def on_spyverter(self, on):
        self.cfg["spyverter"] = bool(on)
        self.sv_ppm.setEnabled(bool(on))
        if self.ready() and self.radio.source.kind == "airspy":
            try:
                self.radio.source.set_spyverter(on)
                self.radio.set_center(self.radio.vfo_hz - 0.125 * self.radio.sample_rate)
                self.after_source(self.radio.vfo_hz)
            except Exception as e:
                self.fail("SpyVerter", e)

    def on_bias_tee(self, on):
        self.cfg["bias_tee"] = bool(on)
        if self.ready() and self.radio.source.kind == "airspy":
            try:
                self.radio.source.set_bias_tee(on)
            except Exception as e:
                self.fail("Bias-tee", e)

    def on_audio(self, *_):
        self.cfg["volume"] = self.volume.value() / 100.0
        self.cfg["agc_speed"], self.cfg["agc_quiet"] = self.agc_speed.currentData(), self.agc_quiet.value()
        if self.ready():
            rx = self.radio.rx
            rx.volume = 0.0 if self.mute.isChecked() else self.volume.value() / 100.0
            rx.squelch_db = float(self.squelch.value())
            rx.set_agc(self.agc.isChecked(), self.agc_speed.currentData())
            rx.set_agc_quiet(self.agc_quiet.value())
            rx.stereo_enabled = self.stereo.isChecked()
            rx.set_am_sync(self.am_sync.isChecked(), self.anti_fading.isChecked())
            rx.set_binaural(self.binaural.isChecked())
            if rx.cw_pitch != self.cw_pitch.value():
                rx.set_cw_pitch(self.cw_pitch.value())
                if rx.mode == "CW":
                    self.radio.tune(self.radio.vfo_hz)
                    self.show_filter()
        self.cfg["am_sync"], self.cfg["cw_pitch"] = self.am_sync.isChecked(), self.cw_pitch.value()
        self.cfg["anti_fading"], self.cfg["binaural"] = self.anti_fading.isChecked(), self.binaural.isChecked()

    def on_iq_options(self, *_):
        self.cfg["invert_iq"], self.cfg["remove_dc"] = self.invert.isChecked(), self.dc_fix.isChecked()
        self.radio.invert_iq, self.radio.remove_dc = self.invert.isChecked(), self.dc_fix.isChecked()

    def current_shift(self):
        return float(self.shift_hz.value()) if self.shift_on.isChecked() else 0.0

    def on_shift(self, *_):
        self.cfg["shift_on"], self.cfg["shift_hz"] = self.shift_on.isChecked(), self.shift_hz.value()
        if self.ready() and self.radio.source.kind == "airspy":
            try:
                self.radio.source.set_shift(self.current_shift())
                self.radio.set_center(self.radio.vfo_hz - 0.125 * self.radio.sample_rate)
                self.after_source(self.radio.vfo_hz)
            except Exception as e:
                self.fail("Décalage", e)

    def on_snap(self, on):
        self.cfg["snap"] = bool(on)
        self.freq.snap_enabled = bool(on)

    # ---------------------------------------------------- outils et décodage
    def on_vfo2(self, *_):
        """Second récepteur : mêmes échantillons, autre fréquence et autre mode."""
        if not self.ready():
            return
        r = self.radio
        try:
            if self.vfo2_on.isChecked() != (r.rx2 is not None):
                r.vfo2_hz = float(self.vfo2_freq.value())
                r.enable_second(self.vfo2_on.isChecked())
            r.split_ears = self.vfo2_split.isChecked()
            if r.rx2 is not None:
                if r.rx2.mode != self.vfo2_mode.currentData():
                    r.rx2.set_mode(self.vfo2_mode.currentData())
                r.rx2.volume = self.vfo2_volume.value() / 100.0
                r.tune2(float(self.vfo2_freq.value()))
        except ValueError as e:
            self.fail("VFO B", e)
        self.vfo2_line.setVisible(r.rx2 is not None)

    def on_vfo2_copy(self):
        mode = self.current_mode()
        self.vfo2_mode.setCurrentIndex(max(self.vfo2_mode.findData(mode), 0))
        self.vfo2_freq.setValue(self.freq.value())

    def on_timeshift(self, *_):
        if self.ready():
            self.radio.set_timeshift(self.ts_on.isChecked(), float(self.ts_delay.value()) if self.ts_on.isChecked() else 0.0)
        if not self.ts_on.isChecked():
            self.ts_label.setText("En direct")

    def on_fx(self, *_):
        if self.ready():
            self.radio.rx.set_audio_fx(self.notch_values, self.bass.value(), self.treble.value())

    def on_notch_add(self):
        hz, ok = QtWidgets.QInputDialog.getInt(self, "Notch", "Fréquence audio à supprimer (Hz) :", 1000, 50, 6000)
        if ok:
            self.notch_values.append((hz, 100))
            self.refresh_notches()

    def on_notch_del(self):
        row = self.notch_list.currentRow()
        if 0 <= row < len(self.notch_values):
            del self.notch_values[row]
        elif self.notch_values:
            self.notch_values.pop()
        self.refresh_notches()

    def refresh_notches(self):
        self.notch_list.clear()
        for hz, width in self.notch_values:
            self.notch_list.addItem("%d Hz (largeur %d Hz)" % (hz, width))
        self.on_fx()

    def _update_js8_info(self):
        kind = self.digi_kind.currentData()
        if kind not in JS8_SUBMODES:
            self.digi_mode_info.setText("")
            self.digi_mode_info.setVisible(False)
            return
        from .dsp.js8 import format_mode_info
        rx = self.radio.rx
        active = bool(self.ready() and rx.digi is not None and rx.digi_kind == kind)
        self.digi_mode_info.setText(format_mode_info(JS8_SUBMODES[kind], self.digi_center.value(), active=active))
        self.digi_mode_info.setVisible(True)

    def _on_digi_kind_changed(self, *_):
        kind = self.digi_kind.currentData()
        if kind == "M17" and self.current_mode() != "NFM":
            self.on_mode("NFM")
        if kind in ("FT8", "FT4", "JS8", "JS8FAST", "JS8TURBO", "JS8SLOW", "JS8ULTRA", "WSPR", "OLIVIA", "CONTESTIA"):
            if self.digi_center.value() < 1200:
                self.digi_center.setValue(1500)        # milieu de la bande FT8/FT4/JS8/WSPR
        elif self.digi_center.value() == 1500:
            self.digi_center.setValue(1000)             # retour au centre par défaut des autres modes
        self._update_js8_info()

    def on_decoders(self, *_):
        if self.ready():
            rx = self.radio.rx
            rx.set_pocsag(self.pocsag.isChecked())
            rx.set_raw_output(self.raw.isChecked())
            rx.set_digi(self.digi_kind.currentData(), self.digi_center.value(), None, self.digi_shift.value(),
                        self.digi_format.currentData())
            rx.set_cw_options(None if self.cw_auto_speed.isChecked() else self.cw_wpm.value(),
                              None if self.cw_auto_thr.isChecked() else float(self.cw_thr.value()))
        tetra = self.current_mode() == "TETRA"
        iq_analysis = self.current_mode() in IQ_ANALYSIS_MODES   # TETRA, VDL2, LORA, ADSB978
        kind = self.digi_kind.currentData()
        self._update_js8_info()
        self._show_area("digi", iq_analysis or ((not tetra) and kind is not None))
        # Visibilité par mode : ne montrer que ce qui concerne le décodeur actif
        is_ft = kind in ("FT8", "FT4")
        is_wspr = kind == "WSPR"
        is_psk = kind in ("PSK", "PSK31", "PSK63", "PSK125")
        is_image = kind in ("FAX", "SSTV", "HELL")
        is_tetra = tetra

        # FT8/FT4 et WSPR : liste où chaque ligne donne la distance et ouvre la carte
        if hasattr(self, "ft8_frame"):
            self.ft8_frame.setVisible(is_ft or is_wspr)
            if is_ft or is_wspr:
                self.ft8_title.setText("Balises WSPR (heure UTC)" if is_wspr else f"{kind} Messages")
        # Texte de decodage (miroir aussi pour FT8/FT4)
        mesh = self.current_mode() == "LORA_MESH"
        sensors = kind == "METEO433" and not iq_analysis
        self.sensor_table.setVisible(sensors)
        self.sensor_log.setVisible(sensors)
        self.level_plot.setVisible(not sensors)                # la cascade montre déjà les émissions : la place va au tableau
        self.aprs_table.setVisible(self._aprs_mode())
        self.digi_clear.setText("Effacer le tableau" if sensors else "Effacer le texte")
        self.digi_out.setVisible(not is_image and not tetra and not mesh and not sensors)      # TETRA a son dock, MeshCore ses onglets ; VDL2/LORA/ADSB978 : ici
        self.mesh_tabs.setVisible(mesh)
        self._show_aviation()                                  # METAR, SIGMET, AIRMET : visibles dès qu'il y en a
        # TETRA dock — forcer l'affichage
        if hasattr(self, "tetra_dock"):
            if is_tetra:
                self.tetra_dock.setVisible(True)
                self.tetra_dock.show()
                self.tetra_dock.raise_()
                self._show_area("digi", True)     # garder le panneau digi pour les contrôles
            else:
                self.tetra_dock.hide()
                self.tetra_dock.setVisible(False)
        # Timeslot : seulement TETRA
        if hasattr(self, "tetra_ts_box"):
            self.tetra_ts_box.setVisible(is_tetra)
        # Images : FAX, SSTV, HELL
        self.pic_panel.setVisible(is_image and not is_tetra)
        # Constellation : PSK uniquement
        self.const_plot.setVisible(is_psk and not is_tetra)
        # Titre
        self.digi_title.setText(("Analyse " + self.current_mode()) if iq_analysis else "Décodeur %s" % (kind or ""))
        if "tetra_ts" not in self.__dict__:
            self.tetra_ts_box = QtWidgets.QWidget()
            ts_lay = QtWidgets.QHBoxLayout(self.tetra_ts_box)
            ts_lay.addWidget(QtWidgets.QLabel("Timeslot :"))
            self.tetra_voice = QtWidgets.QCheckBox("Audio vocal (ACELP)")
            self.tetra_voice.setToolTip("Active le décodage vocal TETRA (sdecoder ou OpenACELP requis)")
            self.tetra_voice.toggled.connect(self.on_tetra_voice)
            self.tetra_ts = QtWidgets.QComboBox()
            self.tetra_ts.addItems(["Auto", "TS1", "TS2", "TS3", "TS4"])
            self.tetra_ts.setCurrentIndex(0)
            self.tetra_ts.currentIndexChanged.connect(self.on_tetra_ts)
            ts_lay.addWidget(self.tetra_voice)
            ts_lay.addWidget(self.tetra_ts)
            self.tetra_bits_label = QtWidgets.QLabel("Bits : 0")
            ts_lay.addWidget(self.tetra_bits_label)
            rx0 = getattr(self.radio, "rx", None)
            tv = getattr(rx0, "tetra_voice", None) if rx0 is not None else None
            self.tetra_voice.setEnabled(bool(tv is not None and tv.available))
            if tv is not None and not tv.available:
                self.tetra_voice.setToolTip("Audio vocal ACELP indisponible : sdecoder/OpenACELP requis (aucun faux audio)")
            if hasattr(self, "digi_panel"):
                self.digi_panel.layout().addWidget(self.tetra_ts_box)
    def on_cw_auto(self, *_):
        """Passage en manuel : on part de la valeur que le décodeur utilisait en automatique."""
        d = self.radio.rx.digi if self.ready() else None
        is_cw = d is not None and self.radio.rx.digi_kind == "CW"
        if not self.cw_auto_speed.isChecked() and not self.cw_wpm.isEnabled() and is_cw:
            self.cw_wpm.setValue(int(round(d.wpm())))
        if not self.cw_auto_thr.isChecked() and not self.cw_thr.isEnabled() and is_cw and d.thr_db is not None:
            self.cw_thr.setValue(int(round(d.thr_db)))
        self.cw_wpm.setEnabled(not self.cw_auto_speed.isChecked())
        self.cw_thr.setEnabled(not self.cw_auto_thr.isChecked())
        self.on_decoders()

    def _log_ft8(self, message, dist_str="", mode="FT8"):
        """Enregistre un décodage FT8/FT4 dans un fichier journal."""
        import os
        from datetime import datetime
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        freq = getattr(self.radio, 'vfo_hz', 0) if self.ready() else 0
        line = f"{ts}  {freq/1e6:.3f} MHz  {mode}  {message}{dist_str}\n"
        today = datetime.utcnow().strftime("%Y%m%d")
        fname = f"{mode}_{today}.log"
        locations = [
            os.path.join(os.path.expanduser("~"), "Desktop", fname),
            os.path.join(os.path.expanduser("~"), fname),
            os.path.join(os.getcwd(), fname),
        ]
        for path in locations:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                break
            except Exception:
                continue

    def on_ft8_locator_click(self, item):
        """Ouvre la carte du locator cliqué."""
        loc = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if loc:
            url = f"https://www.levinecentral.com/ham/grid_square.php?&Grid={loc}&Zoom=13&sm=y"
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))

    def on_digi_clear(self, *_):
        """Vide la fenêtre de texte décodé, ainsi que les caractères reçus mais pas encore affichés."""
        self._digi_buf = ""
        if self.ready():
            self.radio.rx.digi_text.clear()
        self.digi_out.clear()
        self.digi_out.setPlainText("")
        self.mesh_out.setPlainText("")
        if self._sensor_bank is not None and self.digi_kind.currentData() == "METEO433":
            self._sensor_bank.clear()
            self._sensor_seen = None
            self._fill_sensor_table()
        book = getattr(self.radio.rx.digi, "aprs_book", None) if self.ready() else None
        if book is not None and self._aprs_mode():
            book.clear()
            self._fill_aprs_table(self.radio.rx.digi)
        if hasattr(self, "ft8_list"):
            self.ft8_list.clear()

    # ------------------------------------------------------------ place du décodeur au-dessus du spectre
    def _show_area(self, name, on):
        """Montre ou cache un bandeau (« digi » : décodeur, « meter » : compteur) au-dessus du spectre."""
        self._area_shown[name] = bool(on)
        {"digi": self.digi_panel, "meter": self.meter_panel}[name].setVisible(bool(on))
        self.decoder_area.setVisible(any(self._area_shown.values()))

    def _area_name(self):
        """Ce qui occupe la place du haut, pour retenir une hauteur par décodeur ; None si elle est vide."""
        kind = self.current_mode() if self.current_mode() in IQ_ANALYSIS_MODES else self.digi_kind.currentData()
        names = [str(kind)] * self._area_shown["digi"] + ["COMPTEUR"] * self._area_shown["meter"]
        return "+".join(names) or None

    def _fit_area(self):
        """Décodeur changé : lui donner la hauteur choisie la dernière fois à la souris, ou à défaut celle qui lui convient."""
        name = self._area_name()
        if name == self._area_key:
            return
        total = sum(self.center_split.sizes())
        if name is not None and total < 200:                   # fenêtre pas encore dessinée : au prochain passage
            return
        self._area_key = name
        if name is None:
            return
        chosen = (self.cfg.get("decoder_heights") or {}).get(name)
        high = int(chosen) if isinstance(chosen, (int, float)) and chosen > 0 else min(max(int(self.decoder_area.sizeHint().height()), 100), 420, total // 2)
        high = min(high, total - 100)
        self.center_split.setSizes([high, total - high])

    def on_area_moved(self, *_):
        """Barre déplacée à la souris : la hauteur est retenue pour ce décodeur."""
        if self._area_key is not None and self._area_key == self._area_name():
            self.cfg.setdefault("decoder_heights", {})[self._area_key] = int(self.center_split.sizes()[0])

    # ------------------------------------------------------------ capteurs météo 433 MHz
    def on_sensor_sort(self, column):
        """Clic sur un titre de colonne : tri sur cette colonne ; un second clic inverse le sens."""
        column = int(column)
        self._sensor_sort = (column, not self._sensor_sort[1]) if self._sensor_sort[0] == column else (column, False)
        self._fill_sensor_table()

    def on_sensor_log(self, *_):
        self.cfg["sensor_log"] = self.sensor_log.isChecked()

    def _fill_sensor_table(self):
        """Tableau des capteurs : refait quand une mesure arrive, quand le tri change, et toutes les deux secondes (« vu il y a »).
        Seules les cases qui changent sont touchées."""
        bank = self._sensor_bank
        if bank is None:
            return
        seen = (id(bank), bank.count, len(bank.sensors), self._sensor_sort, int(time.time() // 2))
        if seen == self._sensor_seen:
            return
        self._sensor_seen = seen
        rows = sensor_rows(list(bank.sensors.values()), *self._sensor_sort)
        self._fill_rows(self.sensor_table, self._sensor_shown, rows, BATTERY)
        self._sensor_shown = rows

    def _fill_rows(self, table, shown, rows, weak_column=None, left=(0,)):
        """Tableau des capteurs ou des stations : `rows` et `shown` (ce qui est affiché) sont des listes de (textes, à signaler, grisé)."""
        if len(rows) != len(shown):
            table.setRowCount(len(rows))
        for n, (texts, weak, silent) in enumerate(rows):
            old = shown[n] if n < len(shown) else None
            for col, text in enumerate(texts):
                if old is not None and old[0][col] == text and old[1:] == (weak, silent):
                    continue
                item = QtWidgets.QTableWidgetItem(text)
                if col not in left:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if silent:
                    item.setForeground(QtGui.QColor("#718096"))
                elif weak and col == weak_column:
                    item.setForeground(QtGui.QColor("#f6ad55"))
                table.setItem(n, col, item)

    def on_aprs_sort(self, column):
        """Clic sur un titre de colonne : tri sur cette colonne ; un second clic inverse le sens."""
        column = int(column)
        self._aprs_sort = (column, not self._aprs_sort[1]) if self._aprs_sort[0] == column else (column, False)
        if self.ready():
            self._fill_aprs_table(self.radio.rx.digi)

    def _aprs_mode(self):
        """Vrai si le décodeur en service lit de l'APRS : bouton LORA APRS, ou APRS / packet du menu."""
        mode = self.current_mode()
        return mode == "LORA_APRS" or (mode not in IQ_ANALYSIS_MODES and self.digi_kind.currentData() in ("APRS1200", "PACKET300"))

    def _tune_lora_aprs(self):
        """Bouton LORA APRS : le récepteur va sur la fréquence européenne (sauf fichier qui ne la contient pas)."""
        if not self.ready() or self.radio.rx.mode != "LORA_APRS":
            return
        r = self.radio
        if r.source.kind == "airspy" and self.spyverter.isChecked():
            self.spyverter.setChecked(False)
            self.note("SpyVerter désactivé : 433 MHz est reçu directement par l'Airspy", 8.0)
        if r.source.kind == "airspy" or abs(LORA_APRS_HZ - r.center_hz) + 62_500.0 <= 0.5 * r.sample_rate:
            if abs(r.vfo_hz - LORA_APRS_HZ) > 1.0:
                self.tune(LORA_APRS_HZ)
        else:
            self.note("LoRa APRS : ce fichier ne contient pas 433,775 MHz", 8.0)

    def _fill_aprs_table(self, digi):
        """Tableau des stations APRS : refait quand une trame arrive, quand le tri change, et toutes les dix secondes."""
        book = getattr(digi, "aprs_book", None)
        if book is None:                                       # pas de décodeur APRS en service
            return
        if self._aprs_book is None:
            self._aprs_book = book
        elif book is not self._aprs_book:                      # décodeur refait (fréquence, débit, réglage) : la liste continue
            book = digi.aprs_book = self._aprs_book
        here = self._my_place
        seen = (id(book), book.changes, self._aprs_sort, int(time.time() // 10), (here["lat"], here["lon"]) if here else None)
        if seen == self._aprs_seen:
            return
        self._aprs_seen = seen
        rows = aprs_rows(book, here, *self._aprs_sort)
        self._fill_rows(self.aprs_table, self._aprs_shown, rows, left=(0, 10))
        self._aprs_shown = rows

    def _sensor_journal(self, now=False):
        """Journal des capteurs, toutes les minutes (le Bureau est souvent synchronisé : chaque écriture coûte).  Un fichier ouvert dans un tableur est verrouillé par Windows : les lignes
        attendent alors qu'il soit refermé."""
        bank = self._sensor_bank
        if bank is None:
            return
        fresh = []
        while bank.journal:
            fresh.append(bank.journal.popleft())
        if self.sensor_log.isChecked():
            for day, text in self._sensor_lines.lines(fresh).items():
                self._sensor_pending[day] = (self._sensor_pending.get(day, "") + text)[-4_000_000:]
        if not self._sensor_pending or (time.time() < self._sensor_log_next and not now):
            return
        self._sensor_log_next = time.time() + 60.0
        for day in sorted(self._sensor_pending):
            path = self._append_log("Capteurs433_%s.csv" % day, self._sensor_pending[day], SensorLog.HEADER)
            if path:
                del self._sensor_pending[day]
                if path != self.sensor_log_path:
                    self.sensor_log_path = path
                    self.note("Journal des capteurs : %s" % path, 8.0)

    def signal_to_vfo(self, hz):
        """Fréquence à afficher pour qu'un signal vu à `hz` tombe sur la fréquence audio du décodeur HF."""
        rx = self.radio.rx
        if rx.digi is None or rx.mode not in ("USB", "LSB"):
            return None
        # fax et SSTV : milieu du signal d'image ; WSPR : milieu de la bande des balises
        center = {"FAX": 1900.0, "SSTV": 1900.0, "WSPR": 1500.0}.get(rx.digi_kind, rx.digi_center)
        return hz - center if rx.mode == "USB" else hz + center

    def on_pocsag_clear(self, *_):
        self.pocsag_list.clear()
        if self.ready():
            self.radio.rx.pocsag_messages.clear()
        self._pocsag_seen = 0

    def on_audio_device(self, index):
        self.cfg["audio_device"] = self.audio_device.itemData(index) or ""
        try:
            self.radio.restart_audio()
        except Exception as e:
            self.fail("Sortie audio", e)

    def on_net(self, on):
        if self.net is not None:
            self.net.close()
            self.net = None
        if on:
            try:
                self.net = RigCtlServer(self.net_state, port=self.net_port)
            except OSError as e:
                self.net_box.setChecked(False)
                self.fail("Commande réseau", "Port %d indisponible : %s" % (self.net_port, e))

    def net_state(self):
        if self.ready():
            return self.radio.vfo_hz, self.radio.rx.mode, self.radio.rx.hi - self.radio.rx.lo, self.radio.rx.level_db
        return float(self.freq.value()), self.cfg["mode"], 0.0, -100.0

    def on_cat(self, on):
        if self.cat is not None:
            self.cat.close()
            self.cat = None
        if on:
            port = self.cat_port.text().strip() or "COM3"
            try:
                self.cat = SerialCatServer(self.net_state, port=port, baud=int(self.cat_baud.currentText()))
                if self.cat.error:
                    raise OSError(self.cat.error)
            except Exception as e:
                self.cat_box.setChecked(False)
                self.fail("CAT série", "%s : %s" % (port, e))

    def on_cat_params(self, *_):
        self.cfg["cat_port"] = self.cat_port.text().strip() or "COM3"
        self.cfg["cat_baud"] = int(self.cat_baud.currentText())
        save_config(self.cfg)
        if self.cat_box.isChecked():                      # rouvre le port avec les nouveaux réglages
            self.on_cat(False)
            self.on_cat(True)

    def on_iq_fmt(self, idx):
        self.cfg["iq_format"] = "cf32" if idx == 1 else "wav"
        save_config(self.cfg)

    def run_net_commands(self):
        for srv in (self.net, self.cat):
            while srv is not None and not srv.commands.empty():
                kind, value = srv.commands.get_nowait()
                if kind == "freq":
                    self.tune(value)
                elif kind == "mode":
                    self.on_mode(value)

    # --------------------------------------------- enregistrements programmés
    def refresh_jobs(self):
        self.job_list.clear()
        for job in self.cfg["jobs"]:
            self.job_list.addItem(planner.job_label(job))

    def on_job_add(self):
        mode = self.current_mode()
        start = datetime.datetime.now() + datetime.timedelta(minutes=5)
        default = "%s;30;%d;%s;audio" % (start.strftime(planner.TIME_FORMAT), self.freq.value(), mode)
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Programmer un enregistrement", "Début ; durée en minutes ; fréquence en Hz ; mode ; audio ou iq",
            text=default)
        if not ok:
            return
        try:
            self.cfg["jobs"].append(planner.parse_job(text, MODES))
            self.refresh_jobs()
            save_config(self.cfg)
        except ValueError as e:
            self.fail("Programmation", e)

    def on_job_del(self):
        row = self.job_list.currentRow()
        if 0 <= row < len(self.cfg["jobs"]):
            del self.cfg["jobs"][row]
            self.refresh_jobs()
            save_config(self.cfg)

    def run_scheduler(self, now=None):
        for action, job in self.scheduler.tick(now):
            try:
                if action == "start":
                    if not self.radio.running:
                        raise ValueError("réception arrêtée à l'heure prévue")
                    self.lock.setChecked(False)
                    self.on_mode(job["mode"])
                    self.tune(float(job["hz"]))
                    path = self.radio.start_recording(self.cfg["record_dir"], job["iq"], fmt=self.cfg.get("iq_format") if job["iq"] else None)
                    self.status.showMessage("Enregistrement programmé : %s" % path)
                elif self.ready():
                    self.radio.stop_recording(job["iq"])
                    self.status.showMessage("Enregistrement programmé terminé.")
            except Exception as e:
                self.status.showMessage("Enregistrement programmé impossible : %s" % e)
            self.refresh_jobs()
            save_config(self.cfg)

    # ------------------------------------------------- mémoires : fichiers
    def on_mem_import(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Importer des mémoires", "", "CSV (*.csv *.txt)")
        if not path:
            return
        try:
            new = planner.import_memories(path, MODES)
            self.cfg["memories"].extend(new)
            self.refresh_memories()
            save_config(self.cfg)
            self.status.showMessage("%d mémoires importées." % len(new))
        except Exception as e:
            self.fail("Import", e)

    def on_mem_export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exporter les mémoires", "memoires.csv", "CSV (*.csv)")
        if path:
            try:
                planner.export_memories(path, self.cfg["memories"])
            except Exception as e:
                self.fail("Export", e)

    # ------------------------------------------------- échelle et cascade
    def on_display(self, *_):
        """Curseurs de droite et niveaux de la cascade."""
        for key, widget in (("contrast", self.contrast), ("range_db", self.range_db), ("offset_db", self.offset_db),
                            ("wf_min", self.wf_min), ("wf_max", self.wf_max)):
            self.cfg[key] = widget.value()
        top = float(self.offset_db.value())
        self.plot.setYRange(top - self.range_db.value(), top, padding=0)
        if self.ready() and self.zoom.value() != getattr(self, "_zoom_applied", 0):
            self._zoom_applied = self.zoom.value()
            r = self.radio
            fs = r.sample_rate
            width = max(fs * 0.5 ** (self.zoom.value() / 8.0), min(2000.0, fs))    # 8 crans = 2 fois plus serré
            lo, hi = r.center_hz - fs / 2, r.center_hz + fs / 2
            x0 = min(max(r.vfo_hz - width / 2, lo), hi - width)
            self.plot.setXRange(x0, x0 + width, padding=0)

    @property
    def wf(self):
        """Image de la cascade (lignes x points, en dB)."""
        return self.cascade.image

    @property
    def wf_range(self):
        """Bande de fréquences couverte par la cascade."""
        return self.cascade.range

    def on_wf_memory(self, on):
        self.cfg["wf_memory"] = bool(on)
        if on and self.cascade.memory is None:
            self.cascade.memory = FineMemory(WF_ROWS)
        elif not on and self.cascade.memory is not None:
            self.cascade.memory.close()
            self.cascade.memory = None
            self.cascade.seq[:] = -1                          # les lignes déjà tracées ne peuvent plus être retracées

    def on_wf_auto(self, auto):
        """Passage en manuel : on part des niveaux que l'automatique utilisait."""
        self.cfg["wf_auto"] = bool(auto)
        if not auto and not self.wf_min.isEnabled():
            lo, hi = self.auto_levels()
            self.wf_min.setValue(int(round(lo))); self.wf_max.setValue(int(round(lo)) + int(round(hi - lo)))
        self.wf_min.setEnabled(not auto); self.wf_max.setEnabled(not auto)
        self.on_display()

    def waterfall_levels(self):
        """(niveau affiché en bleu nuit, niveau affiché en rouge/blanc), en dB."""
        if self.wf_auto.isChecked():
            return self.auto_levels()
        lo, hi = float(self.wf_min.value()), float(self.wf_max.value())
        return lo, max(hi, lo + 5.0)

    def auto_levels(self):
        """Niveaux calés sur le bruit de fond ; le contraste règle la dynamique affichée."""
        span = 100.0 - 0.8 * self.contrast.value()                     # contraste 50 -> 60 dB de dynamique
        return self._floor_db - 5.0, self._floor_db - 5.0 + span

    def on_show_analysis(self, *_):
        self.cfg["show_if"], self.cfg["show_af"] = self.show_if.isChecked(), self.show_af.isChecked()
        self.if_plot.setVisible(self.show_if.isChecked())
        self.af_plot.setVisible(self.show_af.isChecked())

    def update_filter_response(self):
        """Affiche la réponse combinée des filtres audio sur le spectre audio."""
        if not self.ready() or not hasattr(self, "audio_response"):
            return
        rx = self.radio.rx
        fs = rx.fs2
        freqs = np.linspace(0, min(8000, fs / 2), 400)
        response = np.ones_like(freqs)

        # Contour
        if rx.contour.enabled and rx.contour.bq.enabled:
            # Approximation simple de la réponse du peaking
            f0 = rx.contour.freq
            gain = 10 ** (rx.contour.gain_db / 20.0)
            q = rx.contour.q
            bw = f0 / q
            mask = np.abs(freqs - f0) < bw
            response[mask] *= gain

        # APF
        if rx.mode == "CW" and rx.apf.enabled and rx.apf.bq.enabled:
            f0 = rx.apf.center
            apf_gain = 10 ** (rx.apf_cfg[2] / 20.0)
            bw = rx.apf.width
            mask = np.abs(freqs - f0) < bw / 2
            response[mask] *= apf_gain

        # Deep notch
        if rx.deep_notch.enabled and rx.deep_notch.bq.enabled:
            f0 = rx.deep_notch.freq
            bw = f0 / rx.deep_notch.q
            mask = np.abs(freqs - f0) < bw
            response[mask] *= 0.01  # -40 dB

        db = 20 * np.log10(np.maximum(response, 1e-4))
        self.audio_response.setData(freqs, db)

    def update_analysis(self):
        """Rafraîchit les fenêtres « Spectre FI » et « Spectre audio » quand elles sont affichées."""
        r = self.radio
        rx = r.rx
        if self.show_if.isChecked():
            spec = r.if_spectrum(1024, self.fft_window.currentData())
            if spec is not None:
                offsets, db, half = spec
                self.if_curve.setData(offsets, db)
                shift = -rx.cw_pitch if rx.mode == "CW" else 0.0
                self.if_band.setRegion((rx.lo + shift, rx.hi + shift))
                self.if_plot.setXRange(-half, half, padding=0)
                top = float(db.max())
                self.if_plot.setYRange(min(float(np.median(db)) - 15, top - 40), top + 10, padding=0)
        if self.show_af.isChecked():
            spec = r.audio_spectrum(4096)
            if spec is not None:
                limit = 16000 if rx.mode == "WFM" else (6000 if rx.mode in ("AM", "NFM") else 4000)
                keep = spec[0] <= limit
                self.af_curve.setData(spec[0][keep], spec[1][keep])
                self.af_plot.setXRange(0, limit, padding=0)
                self.af_plot.setYRange(-110, 0, padding=0)

    def on_show_bands(self, on):
        for item in self.band_items:
            item.setVisible(bool(on))

    # --------------------------------------------------------------- scanner
    def on_scan(self, on, button):
        if not on:
            if not (self.scan_mem.isChecked() or self.scan_range.isChecked()):
                self.scanner.stop()
            return
        other = self.scan_range if button is self.scan_mem else self.scan_mem
        other.setChecked(False)
        try:
            if not self.ready() or not self.radio.running:
                raise ValueError("Démarrer d'abord la réception.")
            if self.lock.isChecked():
                raise ValueError("La fréquence est verrouillée.")
            if self.squelch.value() <= -150:
                raise ValueError("Régler d'abord le squelch (onglet Réception) juste au-dessus du niveau "
                                 "du canal sans signal : c'est le seuil d'arrêt du scanner.")
            threshold = float(self.squelch.value())
            if button is self.scan_mem:
                self.scanner.start([(m["hz"], m["mode"]) for m in self.shown_memories()], threshold)
            else:
                self.scanner.start_range(self.scan_lo.value(), self.scan_hi.value(),
                                         self.step.currentData(), threshold)
        except Exception as e:
            button.setChecked(False)
            self.fail("Scanner", e)

    def stop_scan(self):
        self.scanner.stop()
        self.scan_mem.setChecked(False)
        self.scan_range.setChecked(False)

    def on_contour(self, *_):
        if not self.ready():
            return
        self.cfg["contour_on"] = self.contour_on.isChecked()
        self.cfg["contour_freq"] = self.contour_freq.value()
        self.cfg["contour_gain"] = self.contour_gain.value()
        self.cfg["contour_width"] = self.contour_width.value()
        self.radio.rx.set_contour(
            self.contour_on.isChecked(),
            self.contour_freq.value(),
            self.contour_gain.value(),
            self.contour_width.value()
        )

    def on_apf(self, *_):
        if not self.ready():
            return
        self.cfg["apf_on"] = self.apf_on.isChecked()
        self.cfg["apf_width"] = self.apf_width.value()
        self.cfg["apf_gain"] = self.apf_gain.value()
        self.radio.rx.set_apf(                                    # toujours centré sur la note CW
            self.apf_on.isChecked(),
            self.apf_width.value(),
            self.apf_gain.value()
        )

    def on_deep_notch(self, *_):
        if not self.ready():
            return
        self.cfg["deep_notch_on"] = self.deep_notch_on.isChecked()
        self.cfg["deep_notch_freq"] = self.deep_notch_freq.value()
        self.cfg["deep_notch_q"] = self.deep_notch_q.value()
        self.radio.rx.set_deep_notch(
            self.deep_notch_on.isChecked(),
            self.deep_notch_freq.value(),
            self.deep_notch_q.value()
        )

    def on_noise(self, *_):
        if self.ready():
            rx = self.radio.rx
            rx.set_nb(self.nb.isChecked(), self.nb_thr.value() / 10.0)
            rx.set_nr(self.nr.isChecked(), self.nr_method.currentData(), float(self.nr_level.value()))
            rx.set_anf(self.anf.isChecked(), self.anf_keyed.isChecked())
            rx.set_bursts(self.bursts.isChecked())
            self.cfg["anf_keyed"] = self.anf_keyed.isChecked()
            self.cfg["nr_method"], self.cfg["nr_level"] = self.nr_method.currentData(), self.nr_level.value()
            rx.set_clean_side(self.clean_side.isChecked())
            self.cfg["bursts"], self.cfg["clean_side"] = self.bursts.isChecked(), self.clean_side.isChecked()

    def on_clean_side(self, on):
        """AM, côté le plus propre : exclut l'anti-fading, qui garde au contraire le côté le plus fort."""
        if on and self.anti_fading.isChecked():
            self.anti_fading.setChecked(False)
        self.on_noise()

    def _noise_status(self, rx):
        """Ce que font en ce moment les deux filtres du secteur et de l'AM : (texte, texte)."""
        bursts, clean = "", ""
        if self.bursts.isChecked():
            b = rx.bursts
            if b is None or not b.enabled:
                bursts = "Sans effet dans ce mode" if b is None else "Bande reçue trop étroite pour ce filtre"
            elif b.crowded:
                bursts = "En veille : trop de stations autour pour juger"
            elif b.share < 0.003:
                bursts = "Aucune bouffée pour l'instant"
            else:
                bursts = "Bouffées : %.0f %% du temps effacé" % (100 * b.share)
        if self.clean_side.isChecked():
            if rx.mode != "AM":
                clean = "Ne sert qu'en AM"
            elif not rx.sync_locked:
                clean = "Porteuse introuvable : détection ordinaire"
            elif abs(rx.clean.excess_db) < 2.0:
                clean = "Les deux côtés se valent"
            else:
                clean = "Parasite au-%s de la porteuse (%.0f dB de plus)" % ("dessus" if rx.clean.excess_db > 0 else "dessous", abs(rx.clean.excess_db))
        return bursts, clean

    def on_record(self, on, iq):
        if not self.ready() or not self.radio.running:
            return
        try:
            if on:
                path = self.radio.start_recording(self.cfg["record_dir"], iq, fmt=self.cfg.get("iq_format") if iq else None)
                self.status.showMessage("Enregistrement : %s" % path)
            else:
                self.radio.stop_recording(iq)
                self.status.showMessage("Enregistrement terminé.")
        except Exception as e:
            self.fail("Enregistrement", e)

    # ------------------------------------------------------------- mémoires
    def shown_memories(self):
        """Les mémoires du groupe choisi (toutes si aucun groupe n'est choisi)."""
        group = self.mem_group.currentData()
        return [m for m in self.cfg["memories"] if group is None or m.get("group", "") == group]

    def refresh_memories(self, keep_groups=False):
        if not keep_groups:                                    # la liste des groupes a pu changer
            current = self.mem_group.currentData()
            self._updating_groups = True
            self.mem_group.clear()
            self.mem_group.addItem("Tous les groupes", None)
            for g in sorted({m.get("group", "") for m in self.cfg["memories"]} - {""}):
                self.mem_group.addItem(g, g)
            self.mem_group.setCurrentIndex(max(self.mem_group.findData(current), 0))
            self._updating_groups = False
        elif getattr(self, "_updating_groups", False):
            return
        self.mem.clear()
        self._mem_rows = self.shown_memories()
        for m in self._mem_rows:
            group = (" [%s]" % m["group"]) if m.get("group") else ""
            self.mem.addItem("%s — %s Hz — %s%s" % (m["name"], format(int(m["hz"]), ",").replace(",", " "), m["mode"], group))

    def on_mem_add(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Mémoriser", "Nom de la station :")
        if ok and name:
            group, ok2 = QtWidgets.QInputDialog.getText(self, "Mémoriser", "Groupe (facultatif) :",
                                                        text=self.mem_group.currentData() or "")
            mode = self.current_mode()
            self.cfg["memories"].append({"name": name, "hz": self.freq.value(), "mode": mode,
                                         "group": group.strip() if ok2 else ""})
            self.refresh_memories()
            save_config(self.cfg)

    def on_mem_del(self):
        row = self.mem.currentRow()
        if 0 <= row < len(self._mem_rows):
            self.cfg["memories"].remove(self._mem_rows[row])
            self.refresh_memories()
            save_config(self.cfg)

    def on_recall(self, item):
        m = self._mem_rows[self.mem.row(item)]
        self.on_mode(m["mode"])
        self.tune(float(m["hz"]))

    # ------------------------------------------------------------ affichage
    def on_timer(self):
        """Minuterie : 20 fois par seconde."""
        began = time.perf_counter()
        draw = self.pace.tick()
        try:
            self._tick(draw)
        finally:
            self._tick_s[0] += 1
            self._tick_s[1] += time.perf_counter() - began
        if self._diag is not None and self._diag[0].finished:
            self._diagnostic_done()

    def _tick(self, draw=True):
        r = self.radio
        self._update_receive_state()
        if not self.ready():
            return
        lo, hi = r.passband()
        self.set_band(lo, hi)
        self.vfo_line.blockSignals(True); self.vfo_line.setValue(r.vfo_hz); self.vfo_line.blockSignals(False)
        self.wf_line.setValue(r.vfo_hz)
        if not r.running:
            return
        self._ticks += 1
        self.run_net_commands()
        if self._ticks % 20 == 0:
            self.run_scheduler()
        if self.scanner.active:
            self.scanner.tick()
            self.mode_buttons[r.rx.mode].setChecked(True)
            if self.scanner.holding and not self._was_holding and self.log_hits.isChecked():
                try:
                    tone = ("%.1f Hz" % r.rx.ctcss_hz) if r.rx.ctcss_hz else (r.rx.dcs_label or "")
                    planner.log_activity(self.cfg["record_dir"], r.vfo_hz, r.rx.mode, r.rx.level_db, tone)
                except OSError:
                    pass
        self._was_holding = self.scanner.active and self.scanner.holding
        if int(round(r.vfo_hz)) != self.freq.value():         # fréquence changée par le scanner ou le réseau
            self._set_freq_display(r.vfo_hz)
        if r.center_hz != self._shown_center:                 # la fréquence centrale a bougé : on garde le zoom
            self.frame_view(shift=r.center_hz - (self._shown_center if self._shown_center is not None else r.center_hz))
        if r.vfo_hz != self._followed_vfo:                    # la fréquence écoutée a changé : la vue la suit
            self.follow_vfo()
        if self._ticks % 5 == 0:
            self.update_info()
            self._tetra_auto_play_check()
            self.update_mem_labels()
            if self.is_file():
                self.update_player()
        if self._ticks % (2 * self.pace.every) == 0:
            self.update_analysis()
            self.update_filter_response()
        # ADS-B
        if self.adsb is not None:
            try:
                for msg in self.adsb.take():
                    self._show_adsb(msg)
            except Exception:
                pass
        if self._ticks % 5 == 0:
            self._map_flush()                                 # carte : avions, navires, stations APRS
        try:
            self._bank_sync()                                 # AIS, ACARS, capteurs météo, radiosondes : tous les canaux de la bande reçue à la fois
        except Exception as e:
            self.status.showMessage("Écoute de plusieurs canaux : %s" % e)
        if self.finder is not None:                           # Compteurs : recherche par le signal le plus fort
            self.update_finder()
        # Compteurs : relevés de mon compteur
        if self.meter_on.isChecked():
            try:
                self.update_meters()
            except Exception as e:
                self.meter_status.setText("Compteurs : %s" % e)
        # ACARS / AIS (sur audio démodulé, mode NFM)
        if (self.acars or self.ais) and self.ready():
            try:
                # On utilise le spectre audio ou un buffer simple
                # Pour une version plus complète, brancher sur la sortie audio du récepteur
                pass
            except Exception:
                pass
        if not draw:                                          # l'affichage laisse la place à la réception
            return
        if self.cascade.refine(0.010) and self.wf_range is not None:      # passé retracé à la nouvelle échelle, peu à peu
            self.img.setImage(self.wf, autoLevels=False, levels=self.waterfall_levels())
            self.img.setRect(QtCore.QRectF(self.wf_range[0], 0, self.wf_range[1] - self.wf_range[0], WF_ROWS))
        now = time.perf_counter()
        if now < self._spec_next:                             # une grande FFT coûte cher : on espace les calculs
            return
        fs = r.sample_rate
        x0, x1 = self.plot.getViewBox().viewRange()[0]
        x0, x1 = max(x0, r.center_hz - fs / 2), min(x1, r.center_hz + fs / 2)
        if x1 - x0 < 10:
            return
        spec = r.spectrum_view(x0, x1, WF_COLS, self.fft_size.currentData(), self.fft_window.currentData(),
                               sharp=self.wf_sharp.isChecked())
        if spec is None:
            return
        freqs, db, nfft = spec
        self._spec_next = now + 2.0 * (time.perf_counter() - now)   # au plus un tiers du temps passé à calculer
        self.resolution_hz = fs / nfft
        shown, peak = self.trace.update(freqs, db, self.avg_n.value(), self.peak_hold.isChecked())
        self.curve.setData(freqs, shown)
        self.peak_curve.setVisible(peak is not None)
        if peak is not None:
            self.peak_curve.setData(freqs, peak)
        self.scroll_waterfall(x0, x1, freqs, db)
        self._floor_db += 0.2 * (float(np.median(db)) - self._floor_db)    # niveau du bruit, lissé
        self.img.setImage(self.wf, autoLevels=False, levels=self.waterfall_levels())
        self.img.setRect(QtCore.QRectF(x0, 0, x1 - x0, WF_ROWS))
        if self._ticks % 5 == 0:
            self.update_fft_labels(fs)
            fine = ("%.2f" if self.resolution_hz < 10 else "%.1f") % self.resolution_hz
            if getattr(r, "zoom_div", 0):                    # loupe : débit réduit autour de la bande regardée
                self.fft_info.setText("Finesse %s Hz (loupe : débit divisé par %d, %.0f ms de signal)" % (
                    fine.replace(".", ","), r.zoom_div, 1000.0 * nfft / fs))
            else:
                self.fft_info.setText("%s Hz par point (FFT de %s points, %.0f ms de signal)" % (
                    fine.replace(".", ","), "{:,}".format(nfft).replace(",", " "), 1000.0 * nfft / fs))
        dbm = r.rx.level_db + self.s_cal.value()
        s_text, s_part = s_units(dbm, vhf=r.vfo_hz > 30e6)
        self.s_bar.setValue(int(round(1000 * s_part)))
        self.s_text.setText(s_text)
        self.smeter.setText("%s  (%.0f dBm, %.0f dB sous la pleine échelle)" % (s_text, dbm, -r.rx.level_db))
        msg = "%s  |  %.3f MS/s  |  charge %d %%" % (r.rx.mode, r.sample_rate / 1e6, round(100 * r.load))
        if r.load > 0.9:
            msg += " (trop élevée : augmenter la décimation ou baisser le débit)"
        margin = r.headroom_db()
        since = None if r.saturated_at is None else time.monotonic() - r.saturated_at
        text, color = headroom_text(margin, since)
        self.headroom.setText(text)
        self.headroom.setStyleSheet("color: %s; font-weight: bold;" % color if color else "")
        if margin is not None and since is not None and since < 5.0:
            msg += "  |  SATURATION : baisser le gain"
        if r.lost_blocks:
            msg += "  |  blocs perdus : %d (ordinateur trop lent)" % r.lost_blocks
        if getattr(r.source, "dropped", 0):
            msg += "  |  échantillons perdus (USB) : %d" % r.source.dropped
        if r.audio is not None and r.audio.underruns and (r.rx2 is not None or r.rx.mode not in LORA_MODES + ("VDL2", "ADSB978")):
            msg += "  |  trous audio : %d" % r.audio.underruns       # (mode sans son, seul : ceux d'avant n'intéressent plus)
        if self.pace.every > 1:
            msg += "  |  " + self.pace.status()
        if r.error:
            msg += "  |  ERREUR : %s" % r.error
        if time.monotonic() < self._note[1]:                   # annonce passagère (alerte MeshCore, carte...) : en tête
            msg = self._note[0] + "  |  " + msg
        if not (self.rec_audio.isChecked() or self.rec_iq.isChecked()):
            self.status.showMessage(msg)

    def update_fft_labels(self, fs):
        """Liste « Résolution » : à côté de chaque nombre de points, la finesse qu'il donne au débit actuel."""
        if fs == self._fft_labels_fs or not fs:
            return
        self._fft_labels_fs = fs
        for i in range(1, self.fft_size.count()):
            n = self.fft_size.itemData(i)
            hz = fs / n
            fine = ("%.1f" if hz < 100 else "%.0f") % hz
            self.fft_size.setItemText(i, "%s points (%s Hz)" % ("{:,}".format(n).replace(",", " "), fine.replace(".", ",")))

    def scroll_waterfall(self, x0, x1, freqs, db):
        """Ajoute une ligne à la cascade.  Si le zoom a changé, les anciennes lignes sont recalées tout de suite,
        puis retracées depuis la mémoire fine (voir dsp/cascade.py)."""
        seq = -1
        memory = self.cascade.memory
        r = self.radio
        fs = r.sample_rate
        if memory is not None and fs:
            try:                                              # spectre fin de toute la bande, calculé dans un fil à part
                seq = memory.push(r.recent_iq(memory_bins(fs)), fs, r.center_hz, self.fft_window.currentData() or DEFAULT_WINDOW)
            except Exception:
                seq = -1
        self.cascade.add_line(x0, x1, freqs, db, self.resolution_hz or None, seq)

    def update_info(self):
        """Onglet Analyse et nom de la bande (4 fois par seconde)."""
        r = self.radio
        rx = r.rx
        self.band_label.setText(band_at(r.vfo_hz))
        if not self._wspr_tuned or self._wspr_tuned[-1][1] != r.vfo_hz:
            self._wspr_tuned.append((time.time(), r.vfo_hz))
        if r.rx2 is not None:
            self.vfo2_line.blockSignals(True); self.vfo2_line.setValue(r.vfo2_hz); self.vfo2_line.blockSignals(False)
        if self.ts_on.isChecked():
            available = r.history_seconds()
            self.ts_delay.setRange(0, int(available))
            self.ts_label.setText(("En direct" if self.ts_delay.value() == 0 else "%d s en arrière" % self.ts_delay.value())
                                  + " — %d s en mémoire" % available)
        info = rx.rds_info() if rx.mode == "WFM" else None
        if info is not None:
            self.rds_ps.setText(info["ps"] or "—")
            self.rds_rt.setText(info["rt"])
            self.rds_misc.setText(("%04X  %s" % (info["pi"], info["pty"])) if info["pi"] is not None else "")
            self.stereo_label.setText("Stéréo" if rx.is_stereo else "Mono")
        else:
            self.rds_ps.setText("—"); self.rds_rt.setText(""); self.rds_misc.setText(""); self.stereo_label.setText("—")
        anf = getattr(rx, "anf", None)
        if anf is not None and anf.enabled:
            found = getattr(anf, "carriers", [])
            self.anf_info.setText("Porteuses retirées : " + ", ".join("%.0f Hz" % f for f in found) if found else "Aucune porteuse fixe pour l'instant")
        else:
            self.anf_info.setText("")
        keys = anf.tones if anf is not None and anf.keyed else []
        if keys:
            self.anf_info.setText((self.anf_info.text() + "\n" if anf.enabled else "") + "Morse retiré : " + ", ".join("%.0f Hz" % f for f in keys))
        for label, text in zip((self.bursts_info, self.clean_info), self._noise_status(rx)):
            if label.text() != text:
                label.setText(text)
        tone = rx.ctcss_hz if rx.mode == "NFM" else None
        self.ctcss_label.setText("%.1f Hz" % tone if tone else "—")
        self.dcs_label.setText((rx.dcs_label if rx.mode == "NFM" else None) or "—")
        if rx.mode == "LORA_MESH":
            self._mesh_apply_preset(rx)                        # peut reconstruire le décodeur : avant tout le reste
            if rx.digi is not None and getattr(rx.digi, "channels", None) is not self._mesh_channels:
                rx.digi.channels = self._mesh_channels
                rx.digi.regions = self._mesh_regions
            if rx.digi is not None:
                rx.digi.chat_as_text = False                   # les messages vont dans la liste, pas dans le texte
            self._mesh_lookup_done()
            self._mesh_map_update(rx.digi)
            self._fill_mesh_table(rx.digi)
            self._fill_mesh_chat(rx.digi)
            self._fill_mesh_levels(rx.digi)
            self._mesh_journal(rx.digi)
        self._fit_area()
        if self.digi_kind.currentData() == "METEO433":
            self._fill_sensor_table()
            self._sensor_journal()
        if self._aprs_mode():
            self._fill_aprs_table(rx.digi)
        new = ""
        while rx.digi_text:
            piece = rx.digi_text.popleft()
            new += piece
            self._aviation_weather(piece)
        self._aviation_weather()                               # messages dont la suite n'est pas venue
        if new:
            kind = self.digi_kind.currentData() or ""
            if kind in ("APRS1200", "PACKET300", "HFDL", "SONDE"):
                self._show_positions(kind)
            elif rx.mode in ("LORA_MESH", "LORA_APRS"):
                self._show_positions(rx.mode)
            if kind == "VDL2" or rx.mode == "VDL2":
                self._show_positions("VDL2")
            if kind in ("AIS", "ACARS") and hasattr(self, "ais_list"):
                self._show_ais_acars(kind, new)
            if kind in ("FT8", "FT4", "WSPR") and hasattr(self, "ft8_list"):
                for ln in new.splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    if ln.startswith("──"):                 # séparateur entre deux périodes d'émission
                        item = QtWidgets.QListWidgetItem(ln)
                        item.setForeground(QtGui.QColor("#718096"))
                        self.ft8_list.addItem(item)
                        continue
                    loc = find_locator(ln)
                    dist_str = locator_distance(loc, self._my_place)
                    # une ligne WSPR commence déjà par l'heure de sa période
                    display = f"{ln}{dist_str}" if kind == "WSPR" else f"{time.strftime('%H:%M:%S')}  {kind}  {ln}{dist_str}"
                    item = QtWidgets.QListWidgetItem(display)
                    item.setForeground(QtGui.QColor("#e2e8f0"))
                    # Stocker le locator pour le lien
                    if loc:
                        item.setData(QtCore.Qt.ItemDataRole.UserRole, loc)
                        item.setToolTip(f"Cliquer pour voir {loc} sur la carte")
                    if self.ft8_list.count() == 0 or self.ft8_list.item(self.ft8_list.count()-1).text() != item.text():
                        self.ft8_list.addItem(item)
                        if kind == "WSPR":
                            day, entry = wspr_log_entry(ln, dist_str, time.time(), self._wspr_tuned)
                            self._append_log("WSPR_%s.log" % day, entry)
                        else:                               # journal FT8/FT4
                            self._log_ft8(ln, dist_str, mode=kind)
                while self.ft8_list.count() > (300 if kind == "WSPR" else 50):      # WSPR : jusqu'à une vingtaine de lignes par période
                    self.ft8_list.takeItem(0)
                # Défilement auto seulement si l'utilisateur est en bas
                sb = self.ft8_list.verticalScrollBar()
                at_bottom = sb.value() >= sb.maximum() - 5
                if at_bottom:
                    self.ft8_list.scrollToBottom()
            self._digi_buf = (self._digi_buf + new)[-6000:]
            for out in (self.digi_out, self.mesh_out) if rx.mode == "LORA_MESH" else (self.digi_out,):
                out.setPlainText(self._digi_buf)
                bar = out.verticalScrollBar()
                bar.setValue(bar.maximum())
        d = rx.digi
        self.audio_marker.setVisible(d is not None)
        if d is not None:
            self.audio_marker.setValue(rx.digi_audio_center())
            history = getattr(d, "history", None)
            levels = np.array(history if history is not None else [], dtype=np.float32)
            timeline = hasattr(d, "frames") and hasattr(d, "now_s")      # LoRa : la frise des trames remplace le tracé du niveau
            self._show_timeline(d if timeline else None)
            if not timeline and len(levels) > 10:
                self.level_curve.setData(np.arange(len(levels)), levels)
                top = float(np.percentile(levels, 99)) + 6
                self.level_plot.setYRange(top - 50, top, padding=0)
                self.level_plot.setXRange(0, getattr(history, "maxlen", 1500), padding=0)
            thr_db = getattr(d, "thr_db", None)
            self.level_thr.setVisible(thr_db is not None and not timeline)
            if thr_db is not None:
                self.level_thr.setValue(thr_db)
            if hasattr(d, "take_rows"):
                self.update_picture(d)
            if hasattr(d, "points") and len(d.points) > 8:
                pts = np.array(d.points)
                self.const_curve.setData(pts.real, pts.imag)
            if hasattr(d, "on_timer"):
                try:
                    d.on_timer()
                except Exception:
                    pass
            if hasattr(d, "status") and self.current_mode() != "TETRA":
                try:
                    st = d.status()
                    if st and hasattr(self, "digi_title"):
                        kind = self.digi_kind.currentData() or ""
                        if self.current_mode() in LORA_MODES:       # l'état est déjà affiché à côté du titre
                            self.digi_title.setText("Décodeur " + LORA_NAMES.get(self.current_mode(), "LoRa"))
                        else:
                            self.digi_title.setText("Décodeur " + ("VDL2" if rx.mode == "VDL2" else kind))
                except Exception:
                    pass
            if hasattr(d, "status"):                             # TETRA, NAVTEX, fax, SSTV
                if self.current_mode() == "TETRA" and hasattr(self, "tetra_mcc"):
                    pipeline = getattr(rx, "tetra_voice_pipeline", None)
                    requested = int(getattr(d, "timeslot_filter", getattr(pipeline, "timeslot", 0)) or 0)
                    selected = requested or int(getattr(pipeline, "_auto_timeslot", 0) or 0)
                    self._sync_tetra_timeslot_ui(requested, selected)
                    # Lecture audio continue si la case est cochée
                    if hasattr(self, "tetra_audio") and self.tetra_audio.isChecked():
                        if hasattr(d, "decode_voice"):
                            try:
                                audio = d.decode_voice()
                                if len(audio) > 100:
                                    import sounddevice as sd
                                    sd.play(audio, 8000, blocking=False)
                            except Exception:
                                pass
                    cell = getattr(d, "cell", None) or {}
                    control = getattr(rx, "tetra_control", None)
                    info = getattr(control, "system_info", {}) or {}
                    self.tetra_mcc.setText(f"MCC:{cell.get('mcc', '—')}")
                    self.tetra_mnc.setText(f"MNC:{cell.get('mnc', '—')}")
                    self.tetra_color.setText(f"Color:{cell.get('colour', '—')}")
                    self.tetra_la.setText(f"LA: {info.get('location_area', '—')}")
                    main_frequency = info.get("main_frequency")
                    self.tetra_main.setText(f"Main: {main_frequency} Hz" if main_frequency else "Main: —")
                    self.tetra_current.setText(f"TS:{cell.get('timeslot', getattr(d, 'timeslot', '—'))} F:{cell.get('frame', getattr(d, 'frame', '—'))}")
                    self.tetra_fer.setText(f"FER {getattr(d, 'freq_error_hz', 0):+.0f}Hz")
                    self.tetra_ber.setText(f"Qualité {100*getattr(d, 'quality', 0):.0f}%")
                    self.tetra_mer.setText(f"BSCH ok/bad {getattr(d, 'bsch_ok', 0)}/{getattr(d, 'bsch_bad', 0)}")
                    if control is not None:
                        for index, call in enumerate(control.slots()):
                            self.tetra_from_labels[index].setText(str(call.get("from")) if call and call.get("from") else "—")
                            self.tetra_to_labels[index].setText(str(call.get("to")) if call and call.get("to") else "—")
                        self.tetra_sds.setPlainText("\n".join(
                            message["text"] for message in list(control.messages)[-8:]))
                    self._update_tetra_network_info()
                    points = getattr(d, "points", None)
                    if points is not None and len(points) > 8:
                        values = np.asarray(points)
                        self.tetra_diagram_curve.setData(values.real, values.imag)
                self.digi_status.setText(d.status())
            elif rx.digi_kind == "CW":
                self.digi_status.setText("Vitesse estimée : %.0f mots/min" % d.wpm())
            elif rx.digi_kind and rx.digi_kind and rx.digi_kind.startswith("PSK"):
                self.digi_status.setText("%s — qualité %.0f %%, signal à %.0f Hz" % (
                    "Signal PSK%d reconnu" % d.baud if getattr(d, "open", True) else "Pas de signal PSK (rien n'est écrit)", 100 * d.quality, d.bb.center))
            elif rx.digi_kind in ("PACKET300", "APRS1200"):
                self.digi_status.setText("Trames valides : %d" % d.frames)
            else:
                self.digi_status.setText("Qualité %.0f %%" % (100 * d.q))
        elif getattr(rx, "digi_error", ""):                   # décodeur arrêté (erreur interne ou trop lent) : le dire
            self.digi_status.setText(rx.digi_error)
        else:
            self.digi_status.setText("" if rx.digi_kind is None else
                                     ("Passer en NFM" if rx.digi_kind == "APRS1200" else "Passer en USB, LSB ou CW"))
        messages = list(rx.pocsag_messages)
        for m in messages[self._pocsag_seen:]:
            self.pocsag_list.addItem("%s  %d bit/s  adresse %d\n%s" % (m["time"], m["baud"], m["ric"], m["text"]))
        self._pocsag_seen = len(messages)
        spec = r.audio_spectrum()
        if spec is not None:
            keep = spec[0] <= (16000 if rx.mode == "WFM" else 6000)
            self.audio_curve.setData(spec[0][keep], spec[1][keep])

    def on_acars(self, on):
        """Raccourci : choisit le décodeur ACARS du menu (le récepteur doit être en AM)."""
        self._select_digi("ACARS", on)

    def on_ais(self, on):
        """Raccourci : choisit le décodeur AIS du menu (le récepteur doit être en NFM)."""
        self._select_digi("AIS", on)

    def _select_digi(self, kind, on):
        if not on and self.digi_kind.currentData() != kind:
            return
        i = self.digi_kind.findData(kind if on else None)
        if i >= 0:
            self.digi_kind.setCurrentIndex(i)

    def _show_ais_acars(self, kind, new):
        """Recopie les lignes décodées dans la liste AIS ou ACARS, et place les navires sur la carte."""
        target = self.ais_list if kind == "AIS" else self.acars_list
        for ln in new.splitlines():
            if ln.strip():
                target.addItem(ln.strip())
        while target.count() > 300:
            target.takeItem(0)
        target.scrollToBottom()
        d = self.radio.rx.digi if self.ready() else None
        if kind == "AIS" and d is not None:
            for v in list(getattr(d, "vessels", {}).values()):
                if "lat" in v:
                    self._map_put("ais", v["mmsi"], v.get("name") or "MMSI %s" % v["mmsi"], v["lat"], v["lon"])

    def on_rrc_changed(self, *_):
        if self.ready() and self.radio.rx.mode == "TETRA":
            digi = getattr(self.radio.rx, "digi", None)
            if digi and hasattr(digi, "set_rrc"):
                digi.set_rrc(self.rrc_alpha.value(), self.rrc_span.value())
                self._update_rrc_plot()

    def _update_rrc_plot(self):
        if not self.ready():
            return
        digi = getattr(self.radio.rx, "digi", None)
        if digi and hasattr(digi, "get_rrc_response"):
            freqs, mag = digi.get_rrc_response()
            # Afficher en kHz
            self.rrc_curve.setData(freqs / 1000, mag)

    def _sync_tetra_timeslot_ui(self, requested, selected):
        if self.__dict__.get("_tetra_ui_sync", False):
            return
        requested = int(requested or 0)
        selected = int(selected or 0)
        self._tetra_ui_sync = True
        try:
            self.tetra_auto.blockSignals(True)
            self.tetra_auto.setChecked(requested == 0)
            self.tetra_auto.blockSignals(False)
            combo = self.__dict__.get("tetra_ts")
            if combo is not None:
                combo.blockSignals(True)
                combo.setCurrentIndex(requested)
                combo.blockSignals(False)
            for ts, radio in enumerate(self.tetra_ts_radios, 1):
                radio.blockSignals(True)
                radio.setChecked(requested == ts)
                radio.blockSignals(False)
            if hasattr(self, "tetra_ts_status"):
                if requested:
                    text = f"Timeslot : TS{requested} (manuel)"
                elif selected:
                    text = f"Timeslot : Auto → TS{selected}"
                else:
                    text = "Timeslot : Auto"
                self.tetra_ts_status.setText(text)
        finally:
            self._tetra_ui_sync = False

    def on_tetra_auto(self, on):
        if self.__dict__.get("_tetra_ui_sync", False):
            return
        if self.ready() and self.radio.rx.mode == "TETRA":
            digi = getattr(self.radio.rx, "digi", None)
            if digi:
                requested = 0 if on else (getattr(digi, "timeslot_filter", 0) or 1)
                self._sync_tetra_timeslot_ui(requested, requested)
                self.radio.rx.set_tetra_timeslot(requested)

    def _tetra_auto_play_check(self):
        """Vérifie et joue automatiquement si voix active."""
        if not getattr(self, "tetra_auto_play", None) or not self.tetra_auto_play.isChecked():
            return
        if not self.ready() or self.radio.rx.mode != "TETRA":
            return
        digi = getattr(self.radio.rx, "digi", None)
        if digi and hasattr(digi, "decode_voice"):
            audio = digi.decode_voice()
            if len(audio) > 100:  # assez de samples = voix active
                try:
                    import sounddevice as sd
                    sd.play(audio, 8000)
                except Exception:
                    pass

    def on_tetra_config(self):
        """Affiche les options de configuration TETRA."""
        QtWidgets.QMessageBox.information(self, "TETRA Config",
            "Options TETRA :\n"
            "- Timeslot : sélection manuelle ou auto\n"
            "- Audio vocal : active le décodage ACELP\n"
            "- Lecture auto : joue quand un slot est actif\n\n"
            "Codecs : sdecoder (WSL : /tetra/bin/sdecoder) ou adaptateur OpenACELP optionnel")

    def _ensure_tetra_network_info(self):
        dialog = self.__dict__.get("tetra_network_dialog")
        if dialog is None:
            from .tetra_network_info import TetraNetworkInfoDialog
            dialog = TetraNetworkInfoDialog(self)
            self.tetra_network_dialog = dialog
        return dialog

    def _update_tetra_network_info(self, force=False):
        dialog = self.__dict__.get("tetra_network_dialog")
        if dialog is not None and (force or dialog.isVisible()):
            dialog.update(getattr(self.radio.rx, "tetra_control", None))

    def on_tetra_netinfo(self):
        """Affiche les informations réseau TETRA dans les onglets SDR#."""
        if not self.ready() or self.radio.rx.mode != "TETRA":
            QtWidgets.QMessageBox.information(self, "Net Info", "Pas en mode TETRA")
            return
        if getattr(self.radio.rx, "digi", None) is None:
            QtWidgets.QMessageBox.information(self, "Net Info", "Pas de données")
            return
        dialog = self._ensure_tetra_network_info()
        dialog.show()
        self._update_tetra_network_info(force=True)
        dialog.raise_()
        dialog.activateWindow()

    def on_tetra_play(self):
        if not self.ready() or self.radio.rx.mode != "TETRA":
            return
        digi = getattr(self.radio.rx, "digi", None)
        if digi and hasattr(digi, "decode_voice"):
            audio = digi.decode_voice()
            if len(audio) > 0:
                # Jouer via la sortie audio existante si possible
                try:
                    import sounddevice as sd
                    sd.play(audio, 8000)
                    self.tetra_play.setText("▶ Lecture...")
                except Exception as e:
                    self.tetra_bits_label.setText(f"Audio: {len(audio)} échantillons")
            else:
                self.tetra_bits_label.setText("Pas assez de bits")

    def on_tetra_ts_radio(self, on, ts):
        if self.__dict__.get("_tetra_ui_sync", False):
            return
        if on and self.ready() and self.radio.rx.mode == "TETRA":
            digi = getattr(self.radio.rx, "digi", None)
            if digi:
                self._sync_tetra_timeslot_ui(ts, ts)
                self.radio.rx.set_tetra_timeslot(ts)

    def on_tetra_voice(self, *_):
        if self.ready() and hasattr(self.radio.rx, "set_tetra_voice"):
            self.radio.rx.set_tetra_voice(self.tetra_voice.isChecked())

    def on_tetra_ts(self, index):
        if self.__dict__.get("_tetra_ui_sync", False):
            return
        if self.ready() and self.radio.rx.mode == "TETRA":
            digi = getattr(self.radio.rx, "digi", None)
            if digi and hasattr(digi, "set_timeslot"):
                requested = int(index)
                self._sync_tetra_timeslot_ui(requested, requested)
                self.radio.rx.set_tetra_timeslot(requested)
                digi = getattr(self.radio.rx, "digi", None)
                bits = digi.get_ts_bits() if digi is not None else []
                mode = "Auto" if requested == 0 else f"TS{requested}"
                self.tetra_bits_label.setText(f"{mode} — Bits : {len(bits)}")

    def on_adsb(self, on):
        """ADS-B : le décodeur reçoit tous les blocs I/Q dans un fil à part ; on_timer affiche ses messages."""
        if self.adsb is not None:
            self.radio.iq_tap = None
            self.adsb.stop()
            self.adsb = None
        if on and self.ready():
            self.adsb = ADSBDecoder(self.radio.sample_rate)
            self.adsb.start()
            self.radio.iq_tap = self.adsb.feed

    # ------------------------------------------------- AIS / ACARS multicanal
    def _bank_stop(self):
        if self.bank is not None:
            if self.bank.feed in self.radio.iq_taps:
                self.radio.iq_taps.remove(self.bank.feed)
            self.bank.stop()
            self.bank = None

    BANKS = {"METEO433": SensorListener, "SONDE": RadiosondeListener, "VDL2": Vdl2Listener}      # décodeurs qui cherchent eux-mêmes leurs signaux

    def _bank_sync(self):
        """AIS, ACARS, capteurs météo ou radiosondes : écoute, en plus de la fréquence affichée, tous les canaux connus présents
        dans la bande reçue (radiolab/dsp/channels.py, sensors433.py, radiosonde.py).  Recréé quand le débit ou le centre changent."""
        r = self.radio
        rx = r.rx if self.ready() else None
        kind = rx.digi_kind if rx is not None and (rx.digi_kind in CHANNEL_KINDS or rx.digi_kind in self.BANKS) else None
        if rx is not None and rx.mode in IQ_ANALYSIS_MODES:
            kind = "VDL2" if rx.mode == "VDL2" else None      # bouton VDL2 ; TETRA et LoRa ont leur propre décodeur
        extra = round(r.vfo_hz, -3) if kind == "ACARS" else None
        key = (kind, r.sample_rate, r.center_hz, extra, id(rx)) if kind else None
        if key == self._bank_key:
            return
        self._bank_key = key
        self._bank_stop()
        if rx is not None and getattr(rx, "external_digi", None) is not None:
            rx.external_digi = None
            if kind is None:
                rx.set_digi(rx.digi_kind)                     # autre décodeur choisi : le récepteur reprend la main
        if kind is None:
            return
        if kind in self.BANKS:
            bank = self.BANKS[kind](r.sample_rate, r.center_hz, rx.digi_text.append)
            bank.here = self._my_place
            if kind == "METEO433" and bank.channels:          # autre fréquence, autre débit : le tableau continue
                if self._sensor_bank is not None:
                    bank.carry(self._sensor_bank)
                self._sensor_bank = bank
        else:
            bank = ChannelBank(kind, r.sample_rate, r.center_hz, rx.digi_text.append, extra)
        if not bank.channels:                                 # aucun canal connu dans la bande : écoute de la seule fréquence affichée
            rx.set_digi(rx.digi_kind)
            return
        self.bank = bank
        bank.start()
        r.iq_taps.append(bank.feed)
        rx.external_digi = bank
        rx.set_digi(rx.digi_kind)                             # rx.digi devient le banc : état, navires et carte comme avant

    # ------------------------------------------------------------ compteurs
    def on_meter(self, on):
        """Lecture de MON compteur : le décodeur wireless M-Bus reçoit les blocs I/Q dans un fil à part."""
        self._meter_stop()
        self._show_area("meter", bool(on))
        if not on:
            if self.finder is None:
                self.meter_status.setText("—")
            return
        if self.meter_find.isChecked():                       # la lecture remplace la recherche
            self.meter_find.setChecked(False)
        self.on_meter_edit()
        self._meter_sync()

    def _meter_stop(self):
        if self.meter is not None:
            if self.meter.feed in self.radio.iq_taps:
                self.radio.iq_taps.remove(self.meter.feed)
            self.meter.stop()
            self.meter = None
        self._meter_key = ()

    def on_meter_edit(self):
        """Identité ou commande modifiée : prise en compte à la validation de la saisie."""
        self._meter_text = (str(self.meter_id.text()).strip(), str(self.meter_program.text()).strip(),
                            str(self.meter_key.text()).strip())

    def _meter_sync(self):
        """(Re)crée le lecteur quand l'identité, le débit ou la fréquence centrale ont changé."""
        text, program, keystr = self._meter_text
        key = (text, program, keystr, self.radio.sample_rate, self.radio.center_hz) if self.ready() else None
        if key == self._meter_key:
            return                                            # rien n'a changé (lecteur en service, ou même refus déjà affiché)
        self._meter_stop()
        self._meter_key = key
        if key is None:
            self.meter_status.setText("Démarrer la réception (Airspy ou fichier I/Q).")
            return
        try:
            if not text:
                raise ValueError("Indiquer d'abord son compteur (inscription Diehl ou identifiant radio).")
            identity = meters.Meter(text)
            self.meter = meters.MeterReader(self.radio.sample_rate, self.radio.center_hz, identity, program, key=keystr)
        except (ValueError, TypeError) as e:
            self.meter_status.setText(str(e))
            return
        self.cfg["meter_id"], self.cfg["wmbusmeters"] = text, program   # la clé N'EST PAS enregistrée
        self.meter_title.setText("Compteurs — %s" % identity.describe())
        if program or meters.find_wmbusmeters():
            self.meter_status.setText("À l'écoute de %s." % identity.describe())
        else:
            self.meter_status.setText("À l'écoute de %s. wmbusmeters NON détecté : une trame au format propre au fabricant "
                                      "(Diehl PRIOS, CI 0xA2) gardera un index « — » — installer wmbusmeters "
                                      "(tools\\wmbusmeters\\README.md) ou remplir le champ « wmbusmeters »." % identity.describe())
        self.meter.start()
        self.radio.iq_taps.append(self.meter.feed)

    FINDER_SECONDS = 300.0                                    # la recherche s'arrête d'elle-même après ce délai

    def on_meter_find(self, on):
        """Numéro radio inconnu : cherche l'émetteur le plus fort, antenne posée contre son compteur."""
        self._finder_stop()
        if not on:
            return
        if self.meter_on.isChecked():                         # la recherche remplace la lecture
            self.meter_on.setChecked(False)
        self._found = None
        self.meter_use.setEnabled(False)
        try:
            if not self.ready() or not self.radio.running:
                raise ValueError("Démarrer d'abord la réception, accordée sur 868,95 MHz.")
            self.finder = meters.MeterFinder(self.radio.sample_rate, self.radio.center_hz)
        except ValueError as e:
            self.meter_status.setText(str(e))
            self.meter_find.setChecked(False)
            return
        self._finder_end = time.monotonic() + self.FINDER_SECONDS
        self._finder_key = (self.radio.sample_rate, self.radio.center_hz)
        self.finder.start()
        self.radio.iq_taps.append(self.finder.feed)
        self.meter_status.setText("Recherche : poser l'antenne contre son compteur, baisser le gain, et patienter une minute et "
                                  "demie au moins.")

    def _finder_stop(self):
        if self.finder is not None:
            if self.finder.feed in self.radio.iq_taps:
                self.radio.iq_taps.remove(self.finder.feed)
            self.finder.stop()
            self.finder = None

    def update_finder(self):
        f = self.finder
        if f.found is not None:                               # un émetteur se détache nettement : proposition à confirmer
            self._found = f.found
            self.meter_use.setEnabled(True)
            typed = str(self.meter_id.text()).strip()
            same = ""
            if typed:
                try:
                    same = (" C'est l'identité déjà saisie." if meters.Meter(typed).radio_id == meters.Meter(f.found["identity"]).radio_id
                            else " Ce n'est PAS l'identité saisie (%s)." % typed)
                except ValueError:
                    same = ""
            self.meter_status.setText(f.describe() + "." + same + " C'est une proposition : la comparer avec l'inscription du "
                                      "cadran ou du module, puis cliquer « Utiliser cette identité ».")
            self.meter_find.setChecked(False)
        elif (self.radio.sample_rate, self.radio.center_hz) != self._finder_key:
            self.meter_status.setText("Recherche arrêtée : le débit ou la fréquence centrale ont changé. La relancer.")
            self.meter_find.setChecked(False)
        elif time.monotonic() > self._finder_end:
            self.meter_status.setText("Recherche arrêtée après %d s sans émetteur assez net. %s" % (self.FINDER_SECONDS, f.status()))
            self.meter_find.setChecked(False)
        elif self._ticks % 10 == 0:
            self.meter_status.setText(f.status())

    def on_meter_use(self):
        """L'utilisateur confirme que l'émetteur proposé est son compteur : son identité va dans le champ."""
        if self._found is None:
            return
        self.meter_id.setText(self._found["identity"])
        self.on_meter_edit()
        self.meter_use.setEnabled(False)
        self.meter_status.setText("Identité retenue : %s. Cocher « Lire mon compteur », puis vérifier : en éloignant l'antenne "
                                  "d'un mètre, le niveau doit chuter nettement. S'il ne bouge pas, ce n'est pas votre compteur : "
                                  "effacer cette identité." % self._found["identity"])
        self._found = None

    def on_meter_tune(self):
        """Accorde le récepteur sur 868,95 MHz, reçu directement par l'Airspy (sans SpyVerter)."""
        self.freq.setValue(int(meters.F_TC))                  # d'abord l'accord, valable avec ou sans convertisseur
        if self.ready() and self.radio.source.kind == "airspy" and self.spyverter.isChecked():
            self.spyverter.setChecked(False)
            self.status.showMessage("SpyVerter désactivé : 868 MHz est reçu directement par l'Airspy "
                                    "(antenne à brancher sur l'Airspy lui-même).")

    def update_meters(self):
        self._meter_sync()
        m = self.meter
        if m is None:
            return
        for r in m.take():
            self.meter_rows.append(r)
            row = len(self.meter_rows) - 1
            self.meter_table.insertRow(row)
            for col, text in enumerate(meter_cells(r)):
                self.meter_table.setItem(row, col, QtWidgets.QTableWidgetItem(text))
            while len(self.meter_rows) > 300:
                self.meter_rows.pop(0)
                self.meter_table.removeRow(0)
            self.meter_table.scrollToBottom()
        if self._ticks % 10 == 0:
            for row in range(max(len(self.meter_rows) - 5, 0), len(self.meter_rows)):   # l'index peut arriver après coup (wmbusmeters)
                cells = meter_cells(self.meter_rows[row])
                for col in (len(cells) - 2, len(cells) - 1):
                    item = self.meter_table.item(row, col)
                    if item:
                        item.setText(cells[col])
            last = self.meter_rows[-1] if self.meter_rows else None
            self.meter_status.setText(m.status() + ("" if last is None else " ; dernière trame de mon compteur à %s, %.0f dBFS, "
                                                    "signal/bruit %.0f dB" % (last["time"], last["level_db"], last["snr_db"])))

    def _meter_current(self):
        row = int(self.meter_table.currentRow())
        return self.meter_rows[row] if 0 <= row < len(self.meter_rows) else None

    def on_meter_select(self):
        r = self._meter_current()
        self.meter_detail.setPlainText(meter_detail(r) if r else "")

    def on_meter_copy(self, what):
        r = self._meter_current() or (self.meter_rows[-1] if self.meter_rows else None)
        if r and r.get(what):
            QtWidgets.QApplication.clipboard().setText(r[what])
            self.status.showMessage("Copié dans le presse-papiers.")

    def on_meter_clear(self):
        self.meter_rows = []
        self.meter_table.setRowCount(0)
        self.meter_detail.setPlainText("")

    def _show_adsb(self, msg):
        icao = msg.get("icao") or "?"
        ac = self.adsb.aircraft.get(icao, {}) if self.adsb is not None else {}
        cs = msg.get("callsign") or ac.get("callsign") or ""
        alt = msg.get("altitude")
        lat, lon = msg.get("lat"), msg.get("lon")
        extra = " ".join(filter(None, [
            cs, "%d ft" % alt if alt is not None else "",
            "%.0f nd cap %.0f°" % (msg["speed"], msg["heading"]) if "speed" in msg else "",
            ("code %s" % msg["squawk"]) if msg.get("squawk") else "",
            "%.3f,%.3f" % (lat, lon) if lat is not None and lon is not None else ""]))
        if not extra:
            return                                            # rien de lisible dans ce message
        self.adsb_list.addItem(f"{icao}  [{msg.get('df_name', '')}]  {extra}".strip())
        while self.adsb_list.count() > 300:
            self.adsb_list.takeItem(0)
        self.adsb_list.scrollToBottom()
        if lat is not None and lon is not None:
            self._map_put("adsb", icao, cs or icao, lat, lon, alt)

    # ---------------------------------------------------------------- carte commune (avions, navires, stations APRS)
    MAP_AGE_S = {"adsb": 300.0, "meshcore": 86400.0}                               # durée d'affichage d'un point sans nouvelle (défaut : 1 h)

    def _map_put(self, source, ident, label, lat, lon, altitude=0):
        """Place ou déplace un point sur la carte.  Tous les décodeurs passent par ici : la carte reçoit toujours
        la liste ENTIÈRE des points (elle efface ceux qui n'y sont plus), si bien qu'un nouvel avion n'efface
        plus les autres."""
        key = "%s:%s" % (source, ident)
        point = {"icao": key, "callsign": str(label)[:90], "lat": float(lat), "lon": float(lon), "altitude": int(altitude or 0)}
        old = self._map_points.get(key)
        if old is None or old[1] != point:
            self._map_dirty = True
        self._map_points[key] = (time.monotonic(), point, source)

    def _map_list(self):
        """Les points à montrer (ceux restés trop longtemps sans nouvelle sont retirés)."""
        now = time.monotonic()
        for key in [k for k, (t, _, src) in self._map_points.items() if now - t > self.MAP_AGE_S.get(src, 3600.0)]:
            del self._map_points[key]
            self._map_dirty = True
        return [point for _, point, _ in self._map_points.values()]

    def open_common_map(self):
        """Ouvre la carte commune (avions, navires, stations APRS et HFDL) dans sa fenêtre."""
        if not self.adsb_map.show():
            self.note("Carte impossible : il manque Qt WebEngine (pip install PySide6-Addons)", 10.0)
            return
        self._map_dirty = True
        self._map_flush()

    def _map_flush(self):
        """Envoie la carte si elle est ouverte et a changé (appelé quelques fois par seconde)."""
        points = self._map_list()
        if self._map_dirty and self.adsb_map.is_open():
            self.adsb_map.send("updateAircraft", points)
            self._map_dirty = False
        self._map_failure(self.adsb_map)

    def _map_failure(self, window):
        why = window.failure()
        if why:
            self.note("Carte impossible : %s" % why, 10.0)

    def _show_positions(self, kind):
        """APRS, packet, HFDL, radiosondes et MeshCore : reporte sur la carte les positions lues dans les messages."""
        d = self.radio.rx.digi if self.ready() else None
        if d is None:
            return
        if kind in ("APRS1200", "PACKET300", "LORA_APRS"):
            book = getattr(d, "aprs_book", None)
            for st in list(getattr(d, "stations", {}).values()):
                known = book.entries.get(st["call"]) if book is not None else None
                label = book.label(known) if known else (st["call"] + " " + st.get("comment", "")).strip()      # météo : les mesures
                self._map_put("aprs", st["call"], label, st["lat"], st["lon"])
        elif kind == "LORA_MESH":
            for node in list(getattr(d, "nodes", {}).values()):
                if node["lat"] is not None:
                    self._map_put("meshcore", node["id"], "%s (MeshCore, %s)" % (node["name"], node["type"]), node["lat"], node["lon"])
        elif kind == "VDL2":
            for a in list(getattr(d, "aircraft", {}).values()):
                if "lat" in a:
                    self._map_put("vdl2", "%06X" % a["id"], "%s (VDL2)" % (a.get("flight") or a.get("registration") or "%06X" % a["id"]), a["lat"], a["lon"], a["altitude_ft"])
            for s in list(getattr(d, "stations", {}).values()):
                self._map_put("vdl2-sol", "%06X" % s["id"], "%s (station VDL2)" % (s["airport"] or "%06X" % s["id"]), s["lat"], s["lon"])
        elif kind == "SONDE":
            d.here = self._my_place                            # distance, azimut et hauteur de la prochaine ligne
            for m in list(getattr(d, "sondes", {}).values()):
                if "lat" in m:
                    self._map_put("sonde", m["serial"], "%s %s, %d m, %+.1f m/s" % (m["type"], m["serial"], m["alt"], m.get("climb", 0.0)), m["lat"], m["lon"])
        elif kind == "HFDL":
            for ac in list(getattr(d, "positions", {}).values()):
                self._map_put("hfdl", ac["id"], "%s (HFDL %s)" % (ac.get("flight") or ac["id"], ac.get("utc", "")), ac["lat"], ac["lon"])
            for gs in list(getattr(d, "ground", {}).values()):
                self._map_put("hfdl-sol", gs["id"], gs["name"], gs["lat"], gs["lon"])

    def on_my_place(self, *_):
        """« Ma position » : la même pour les distances FT8 / FT4 et pour MeshCore, prise en compte aussitôt."""
        text = self.cfg["mesh_here"] = str(self.my_place.text()).strip()
        here = self._my_place = parse_place(text)
        if here is not None:
            self.my_place_info.setText("%.4f, %.4f%s" % (here["lat"], here["lon"], " (%s)" % here["note"] if here["note"] else ""))
        else:
            self.my_place_info.setText("Non comprise : écris « 43.12, 5.93 » ou un locator.  En attendant, aucune distance." if text
                                       else "Aucune : les distances ne sont pas affichées.")
        self._use_mesh_directory()
        if self.mesh_map.is_open():
            self.mesh_map.send("setHere", here)

    def on_mesh_channels(self, *_):
        """Canaux MeshCore à lire.  Les clés privées ne sont ni enregistrées ni affichées."""
        self.cfg["mesh_public"] = self.mesh_public.isChecked()
        self.cfg["mesh_hashtags"] = str(self.mesh_hashtags.text()).strip()
        self.cfg["mesh_regions"] = str(self.mesh_regions.text()).strip()
        self._mesh_regions = parse_regions(self.cfg["mesh_regions"])
        self.cfg["mesh_alert"] = str(self.mesh_alert.text()).strip()
        self.cfg["mesh_log"] = self.mesh_log.isChecked()
        self.cfg["mesh_keep"] = self.mesh_keep.isChecked()
        if not self.cfg["mesh_keep"]:
            self.cfg["mesh_places"] = []                       # décoché : ce qui était enregistré est effacé
        self._mesh_alerts = alert_names(self.cfg["mesh_alert"])
        self.cfg["mesh_words"] = str(self.mesh_words.text()).strip()
        self._mesh_words = alert_words(self.cfg["mesh_words"])
        self._mesh_channels, errors = parse_channels(self.mesh_public.isChecked(), self.cfg["mesh_hashtags"], str(self.mesh_private.text()))
        names = ", ".join(c.name for c in self._mesh_channels)
        self.mesh_info.setText("\n".join((["Canaux lus : " + names] if names else ["Aucun canal : les messages restent chiffrés"]) + errors))

    # ------------------------------------------------------------ cadence de l'affichage, diagnostic
    def on_pace(self, on):
        self.cfg["pace"] = self.pace.enabled = bool(on)

    def _counters(self):
        """Compteurs dont le diagnostic montre la variation."""
        r, bank = self.radio, self.bank
        return {"at": time.perf_counter(), "interface": time.thread_time(), "signal": r.cpu_s, "canaux": bank.cpu_s if bank is not None else 0.0,
                "ticks": self._tick_s[0], "tick_s": self._tick_s[1], "lost": r.lost_blocks, "usb": getattr(r.source, "dropped", 0) or 0,
                "holes": r.audio.underruns if r.audio is not None else 0}

    def on_diagnostic(self, *_):
        """Bouton « Diagnostic de lenteur » : 20 secondes de mesure, puis un fichier texte."""
        if self._diag is not None or not self.ready():
            return
        self._diag = (Sampler(20.0), self._counters())
        self._diag[0].start()
        self.diag_btn.setEnabled(False)
        self.note("Diagnostic en cours : 20 secondes, continuer comme d'habitude", 20.0)

    def _diagnostic_done(self):
        (sampler, a), b, r = self._diag, self._counters(), self.radio
        self._diag = None
        self.diag_btn.setEnabled(True)
        span, ticks = max(b["at"] - a["at"], 1e-3), max(b["ticks"] - a["ticks"], 1)
        share = lambda key: "%.0f %% d'un coeur" % (100.0 * (b[key] - a[key]) / span)
        mem = memory_mb()
        facts = [("Bibliothèques", "numpy %s, pyqtgraph %s, Qt %s" % (np.__version__, getattr(pg, "__version__", "?"), getattr(QtCore, "__version__", "?"))),
                 ("Modules C++ chargés", ", ".join(sorted(m for m in sys.modules if m.startswith("sdr_dsp"))) or "aucun"),
                 ("Lancement", "exe" if getattr(sys, "frozen", False) else "sources"),
                 ("Source", "%s, %.3f MS/s, décimation %s" % (r.source.kind, r.source.sample_rate / 1e6, r.decimation)),
                 ("Mode, décodeur", "%s, %s" % (r.rx.mode, self.digi_kind.currentData())),
                 ("Fenêtre", "%s x %s points, FFT %s, cascade nette %s" % (self.width(), self.height(), self.fft_size.currentData(), self.wf_memory.isChecked())),
                 ("Durée de la mesure", "%.1f s" % span),
                 ("Charge affichée", "%.0f %%" % (100 * r.load)),
                 ("Calcul : interface", share("interface")), ("Calcul : réception", share("signal")), ("Calcul : plusieurs canaux", share("canaux")),
                 ("Minuterie de l'interface", "%.1f passages/s, %.1f ms chacun, une image sur %d" % (ticks / span, 1000.0 * (b["tick_s"] - a["tick_s"]) / ticks, self.pace.every)),
                 ("Perdus pendant la mesure", "%d bloc(s), %d échantillon(s) USB, %d trou(s) audio" % (b["lost"] - a["lost"], b["usb"] - a["usb"], b["holes"] - a["holes"])),
                 ("Mémoire", "%.0f Mo" % mem if mem else "?")]
        path = self._append_log(time.strftime("PyPhantom_diagnostic_%Y%m%d_%H%M%S.txt"), report(sampler, facts))
        self.note("Diagnostic écrit : %s" % path if path else "Diagnostic : impossible d'écrire le fichier", 30.0)

    def note(self, text, seconds=5.0):
        """Annonce passagère dans la barre d'état (elle est réécrite plusieurs fois par seconde)."""
        self._note = (str(text), time.monotonic() + float(seconds))

    LINKS = 6                                                  # courbes de niveau tracées à la fois

    def _build_mesh_levels(self):
        """Onglet « Niveaux » : le niveau de chaque relais entendu directement, au fil des heures."""
        self.mesh_history = LinkHistory()
        self._mesh_levels_seen = None
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 0, 0)
        head = QtWidgets.QHBoxLayout()
        self.mesh_link = QtWidgets.QComboBox()
        self.mesh_link.addItem("Les plus entendus", "")
        self.mesh_link.currentIndexChanged.connect(lambda *_: self._fill_mesh_levels())
        self.mesh_mark = QtWidgets.QPushButton("Poser un repère")
        self.mesh_mark.setToolTip("À presser quand tu changes d'antenne ou de place : les niveaux d'avant et d'après sont comparés.\n"
                                  "Compare aussi le NOMBRE de réceptions : un relais trop faible pour être lu ne compte pas dans la médiane.")
        self.mesh_mark.clicked.connect(lambda *_: self.on_mesh_mark())
        head.addWidget(QtWidgets.QLabel("Relais")); head.addWidget(self.mesh_link); head.addStretch(1); head.addWidget(self.mesh_mark)
        lay.addLayout(head)
        self.mesh_levels = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()})
        self.mesh_levels.setLabel("left", "Signal / bruit", units="dB")
        self.mesh_levels.showGrid(x=True, y=True, alpha=0.3)
        self.mesh_levels.setMouseEnabled(x=False, y=False)
        self.mesh_level_curves = [self.mesh_levels.plot(pen=pg.mkPen(c), symbol="o", symbolSize=5, symbolBrush=c, symbolPen=None)
                                  for c in CHAT_COLORS[:self.LINKS]]
        self.mesh_mark_line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("w", style=QtCore.Qt.PenStyle.DashLine))
        self.mesh_mark_line.setVisible(False)
        self.mesh_levels.addItem(self.mesh_mark_line)
        self.mesh_level_info = QtWidgets.QLabel("Rien reçu en direct pour l'instant.")
        self.mesh_level_info.setWordWrap(True)
        self.mesh_level_info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        legend = QtWidgets.QScrollArea()                       # à droite de la courbe : dessous, elle n'aurait plus de hauteur
        legend.setWidgetResizable(True)
        legend.setFixedWidth(360)
        legend.setWidget(self.mesh_level_info)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.mesh_levels, 1); body.addWidget(legend)
        lay.addLayout(body, 1)
        return page

    def on_mesh_mark(self):
        """Repère dans le temps ; un second appui le déplace à maintenant."""
        self.mesh_history.mark = time.time()
        self.mesh_history.changes += 1
        self._fill_mesh_levels()

    def _fill_mesh_levels(self, digi=None):
        """Reprend les nouvelles réceptions du décodeur et retrace les courbes si quelque chose a changé."""
        if self._mesh_chat_busy:                               # la liste des relais se refait : ce sont ses signaux
            return
        h, book = self.mesh_history, getattr(digi, "book", None)
        if book is not None and book.levels:
            fresh, book.levels = book.levels, []
            for when, ident, snr in fresh:
                h.add(when, ident, snr)
        label = self.mesh_places.label
        known = sorted(h.series, key=lambda k: plain(label(k)))
        if [(self.mesh_link.itemText(i), self.mesh_link.itemData(i)) for i in range(1, self.mesh_link.count())] != [(label(k), k) for k in known]:
            wanted = self.mesh_link.currentData() or ""
            self._mesh_chat_busy = True
            self.mesh_link.clear()
            self.mesh_link.addItem("Les plus entendus", "")
            for ident in known:
                self.mesh_link.addItem(label(ident), ident)
            self.mesh_link.setCurrentIndex(max(self.mesh_link.findData(wanted), 0))
            self._mesh_chat_busy = False
        only = self.mesh_link.currentData() or ""
        seen = (h.changes, only, self.mesh_places.changes)
        if self._mesh_levels_seen == seen:
            return
        self._mesh_levels_seen = seen
        idents = [only] if only in h.series else h.busiest(self.LINKS)
        for n, curve in enumerate(self.mesh_level_curves):
            points = h.series[idents[n]] if n < len(idents) else []
            curve.setData([t for t, _ in points], [v for _, v in points])
        self.mesh_mark_line.setVisible(h.mark is not None)
        if h.mark is not None:
            self.mesh_mark_line.setValue(h.mark)
        if idents:
            self.mesh_level_info.setText(link_legend(h, idents, label, CHAT_COLORS))

    def _fill_mesh_table(self, digi):
        """Tableau des nœuds MeshCore : refait quand un paquet est arrivé, quand le tri change, et toutes les dix
        secondes (pour que « il y a 5 min » reste vrai)."""
        book = getattr(digi, "book", None)
        seen = (id(book), getattr(book, "changes", 0), self._mesh_sort, int(time.time() // 10), self.mesh_places.changes)
        if book is None or self._mesh_seen == seen:
            return
        self._mesh_seen = seen
        entries = self.mesh_places.complete(book.entries)      # un relais connu par son code reçoit son nom
        self._mesh_nodes = mesh_nodes(entries, *self._mesh_sort)
        rows = mesh_rows(entries, *self._mesh_sort)
        bar = self.mesh_table.verticalScrollBar()
        where = bar.value()
        self.mesh_table.setRowCount(len(rows))
        for n, row in enumerate(rows):
            for col, text in enumerate(row):
                item = QtWidgets.QTableWidgetItem(text)
                if col == 8 and text == "annonce vérifiée":
                    item.setForeground(QtGui.QColor("#68d391"))
                self.mesh_table.setItem(n, col, item)
        bar.setValue(where)
        self.mesh_tabs.setTabText(1, "Nœuds (%d)" % len(book.entries) if book.entries else "Nœuds")

    def on_mesh_sort(self, column):
        """Clic sur un titre de colonne : tri sur cette colonne ; un second clic inverse le sens."""
        column = int(column)
        self._mesh_sort = (column, not self._mesh_sort[1]) if self._mesh_sort[0] == column else (column, False)
        if self.ready():
            self._fill_mesh_table(self.radio.rx.digi)

    def on_mesh_node_click(self, row, column=0):
        """Clic sur un nœud : la fenêtre de la carte s'ouvre, centrée sur lui."""
        if not 0 <= int(row) < len(self._mesh_nodes):
            return
        node = self._mesh_nodes[int(row)]
        self._mesh_selected = node["id"]
        if node["lat"] is None:
            self.note("%s n'a pas annoncé de position" % node["name"], 5.0)
        elif not self.open_mesh_map(node.get("full", node["id"])):               # pas de carte intégrée sur ce poste
            url = "https://www.openstreetmap.org/?mlat=%.6f&mlon=%.6f#map=14/%.6f/%.6f" % (node["lat"], node["lon"], node["lat"], node["lon"])
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))
            self.note("Position de %s ouverte dans le navigateur (pas de carte intégrée sur ce poste)" % node["name"], 5.0)

    def on_mesh_lookup(self):
        """Lit l'annuaire public des relais, dans un fil à part (quelques secondes, plusieurs Mo)."""
        if self._mesh_job is not None:
            return
        if self._my_place is None:
            self.note("Indique d'abord « Ma position » (section du panneau de gauche) : on ne garde que les relais proches", 10.0)
            return
        job = self._mesh_job = {"here": dict(self._my_place), "nodes": None, "error": None, "done": False}

        def work():
            try:
                job["nodes"] = meshdirectory.download(job["here"])
            except Exception as e:                             # réseau absent, site changé... : dit à l'utilisateur
                job["error"] = "%s" % (e or type(e).__name__)
            job["done"] = True
        self.mesh_lookup.setEnabled(False)
        self.mesh_directory_info.setText("Lecture de la carte MeshCore…")
        threading.Thread(target=work, daemon=True).start()

    def _mesh_lookup_done(self):
        """Reprend le résultat de la lecture de l'annuaire, dans le fil de l'interface."""
        job = self._mesh_job
        if job is None or not job["done"]:
            return
        self._mesh_job = None
        self.mesh_lookup.setEnabled(True)
        if job["error"] is not None:
            self.mesh_directory_info.setText("Carte MeshCore illisible : %s" % job["error"][:150])
            return
        self.cfg["mesh_directory"] = {"date": time.time(), "nodes": job["nodes"], "here": {k: job["here"][k] for k in ("lat", "lon")}}
        self._use_mesh_directory()
        save_config(self.cfg)

    def _use_mesh_directory(self):
        """Met l'annuaire en service, ou de côté si « Ma position » n'est plus dans la région où il a été lu : un même code
        y désigne d'autres relais, et les noms affichés seraient faux.  De retour, il resert sans être relu."""
        saved = self.cfg.get("mesh_directory")
        if not isinstance(saved, dict) or not saved.get("date"):
            return
        if self._my_place is None and (self._mesh_directory_seen or (0,))[0] == id(saved):
            return                                             # position effacée ou mal écrite : on ne sait pas, rien ne change
        if not isinstance(saved.get("here"), dict) and self._my_place is not None:      # lu par une version qui ne le notait pas
            saved["here"] = {k: self._my_place[k] for k in ("lat", "lon")}
        away = meshdirectory.moved_km(saved.get("here"), self._my_place)
        near = away <= meshdirectory.MOVED_KM
        if self._mesh_directory_seen != (id(saved), near):
            self._mesh_directory_seen = (id(saved), near)
            self.mesh_places.set_directory(saved.get("nodes") if near else None)
            self._mesh_map_seen = None                         # les relais déjà vus passer sont à revoir
        day = time.strftime("%d/%m/%Y", time.localtime(saved["date"]))
        self.mesh_directory_info.setText("Annuaire : %d relais proches, lu le %s" % (len(self.mesh_places.directory), day) if near else
                                         "Annuaire mis de côté : lu le %s à %.0f km d'ici.  « Chercher les noms » pour cet endroit." % (day, away))

    def on_mesh_rename(self):
        """Donne un nom au relais sélectionné ; accepte aussi un lien de contact MeshCore (QR code de l'application)."""
        # par son identifiant et non par sa ligne : un paquet reçu entre-temps a pu changer l'ordre du tableau
        node = next((n for n in self._mesh_nodes if n["id"] == self._mesh_selected), None)
        if node is None or node["type"] == "appareil":
            self.note("Sélectionne d'abord un relais dans le tableau", 5.0)
            return
        if len(node["id"]) < 4:
            self.note("Impossible de nommer %s : un seul octet désigne des dizaines de relais" % node["id"], 8.0)
            return
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Nommer le relais", "Nom du relais %s, ou lien meshcore://contact/… (vide : enlever le nom) :" % node["id"][:8],
            text=self.mesh_places.given_name(node.get("full", node["id"])) or "")
        if not ok:
            return
        try:
            contact = meshdirectory.read_contact(text)
        except ValueError as e:
            self.note("Nom non enregistré : %s" % e, 8.0)
            return
        if contact.get("id") and not contact["id"].startswith(node["id"]):
            self.note("Ce lien désigne un autre nœud (%s), pas %s" % (contact["id"][:8], node["id"][:8]), 8.0)
            return
        self.mesh_places.rename(contact.get("id", node.get("full", node["id"])), contact["name"])
        self.cfg["mesh_names"] = dict(self.mesh_places.names)
        save_config(self.cfg)

    def open_mesh_map(self, ident=None):
        """Ouvre la fenêtre de la carte MeshCore, centrée sur un nœud si on en donne un.  Faux si elle est impossible."""
        if not self.mesh_map.show():
            self.note("Carte impossible : il manque Qt WebEngine (pip install PySide6-Addons)", 10.0)
            return False
        self._mesh_map_sent = None                             # fenêtre peut-être neuve : tout lui (re)dire
        self._mesh_map_update(self.radio.rx.digi if self.ready() else None)
        if ident is not None:
            self.mesh_map.send("focusOn", ident)
        return True

    def on_mesh_message_open(self, row, column=0):
        """Double-clic sur un message : la carte s'ouvre avec son trajet."""
        if 0 <= int(row) < len(self._mesh_shown) and self.open_mesh_map():
            self.on_mesh_message_click(row)

    def on_mesh_message_click(self, row, column=0):
        """Clic sur un message, la carte étant déjà ouverte : elle montre son trajet."""
        if not 0 <= int(row) < len(self._mesh_shown) or not self.mesh_map.is_open():
            return
        path = route(self._mesh_shown[int(row)], self.mesh_places, self._my_place)
        self.mesh_map.send("showRoute", path)

    def on_mesh_export(self):
        """Enregistre les messages affichés dans un fichier CSV."""
        chat = getattr(self.radio.rx.digi, "chat", None) if self.ready() else None
        selected = chat_select(chat.entries, self.mesh_chat_filter.currentData() or None, str(self.mesh_search.text()), 10 ** 6) if chat is not None else []
        if not selected:
            self.note("Aucun message à exporter", 5.0)
            return
        name = "MeshCore_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exporter les messages", os.path.join(os.path.expanduser("~"), name), "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                f.write(chat_csv(selected, self.mesh_places.label))
        except OSError as e:
            self.fail("Export", e)
            return
        self.note("%d message%s exporté%s dans %s" % (len(selected), "s" if len(selected) > 1 else "", "s" if len(selected) > 1 else "", path), 10.0)

    def _mesh_map_update(self, digi):
        """Reprend les positions du décodeur et tient la carte à jour (rien n'est calculé si rien n'est arrivé)."""
        book = getattr(digi, "book", None)
        if book is not None and self._mesh_map_seen != (id(book), book.changes):
            self._mesh_map_seen = (id(book), book.changes)
            self.mesh_places.update(book.entries, codes=book.codes)
            n = len(self.mesh_places.points())
            self.mesh_map_button.setText("Carte (%d)" % n if n else "Carte")
        if self._mesh_map_sent != self.mesh_places.changes and self.mesh_map.is_open():
            self._mesh_map_sent = self.mesh_places.changes
            self.mesh_map.send("setHere", self._my_place)
            self.mesh_map.send("setNodes", self.mesh_places.points())
        self._map_failure(self.mesh_map)

    def _fill_mesh_chat(self, digi):
        """Liste des messages MeshCore ; un NOUVEAU message sur un canal d'alerte fait sonner."""
        chat = getattr(digi, "chat", None)
        if chat is None:
            return
        last = self._mesh_chat_serial[1] if self._mesh_chat_serial[0] == id(chat) else 0
        fresh = [e for e in chat.entries.values() if e["serial"] > last]
        if fresh:
            self._mesh_chat_serial = (id(chat), max(e["serial"] for e in fresh))
            alerts = [e for e in fresh if self._mesh_is_alert(e)]
            if alerts:
                QtWidgets.QApplication.beep()
                self.note("ALERTE MeshCore %s — %s : %s" % (alerts[-1]["channel"], alerts[-1]["author"], alerts[-1]["text"][:120]), 30.0)
            self.mesh_alarms += len(alerts)
        names = chat.channels()
        if [self.mesh_chat_filter.itemData(i) for i in range(1, self.mesh_chat_filter.count())] != names:
            wanted = self.mesh_chat_filter.currentData() or ""
            self._mesh_chat_busy = True                        # la liste se refait : ses signaux ne doivent pas nous rappeler
            self.mesh_chat_filter.clear()
            self.mesh_chat_filter.addItem("Tous les canaux", "")
            for name in names:
                self.mesh_chat_filter.addItem(name, name)
            self.mesh_chat_filter.setCurrentIndex(max(self.mesh_chat_filter.findData(wanted), 0))
            self._mesh_chat_busy = False
        only, needle, label = self.mesh_chat_filter.currentData() or "", str(self.mesh_search.text()), self.mesh_places.label
        seen = (id(chat), chat.changes, only, needle, self.mesh_places.changes, frozenset(self._mesh_alerts), tuple(self._mesh_words))
        if self._mesh_chat_seen == seen:
            return
        self._mesh_chat_seen = seen
        self._mesh_shown = chat_select(chat.entries, only, needle)
        bar = self.mesh_chat.verticalScrollBar()
        at_bottom = int(bar.value()) >= int(bar.maximum()) - 5
        self.mesh_chat.setRowCount(len(self._mesh_shown))
        for n, (entry, row) in enumerate(zip(self._mesh_shown, chat_rows(chat.entries, only, needle, label))):
            alert = self._mesh_is_alert(entry)
            details = chat_details(entry, lambda code: self.mesh_places.label(code, code=True))
            for col, text in enumerate(row):
                item = QtWidgets.QTableWidgetItem(text)
                item.setToolTip(details)
                if alert:
                    item.setBackground(QtGui.QColor("#742a2a"))
                elif col == 1:
                    item.setForeground(QtGui.QColor(chat_color(entry["channel"])))
                self.mesh_chat.setItem(n, col, item)
        self.mesh_chat.resizeRowsToContents()
        if at_bottom:
            self.mesh_chat.scrollToBottom()
        self.mesh_tabs.setTabText(0, "Messages (%d)" % len(chat.entries) if chat.entries else "Messages")

    def _mesh_is_alert(self, entry):
        return is_alert(entry["channel"], self._mesh_alerts) or has_word(entry["text"], self._mesh_words)

    def _refill_mesh_chat(self):
        if not self._mesh_chat_busy and self.ready() and self.radio.rx.mode == "LORA_MESH":
            self._fill_mesh_chat(self.radio.rx.digi)

    def on_mesh_chat_clear(self, *_):
        """Vide la liste des messages (les nœuds et le journal sur disque ne sont pas touchés)."""
        chat = getattr(self.radio.rx.digi, "chat", None) if self.ready() else None
        if chat is not None:
            chat.entries.clear()
            chat.changes += 1
            self._fill_mesh_chat(self.radio.rx.digi)

    def _mesh_journal(self, digi):
        """Journal MeshCore sur disque, si on l'a demandé : une ligne par paquet reçu."""
        total = getattr(digi, "received", None)
        if total is None:
            return
        done = self._mesh_logged[1] if self._mesh_logged[0] == id(digi) else 0
        self._mesh_logged = (id(digi), total)
        if total <= done or not self.mesh_log.isChecked():
            return
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        mhz = ("%.3f MHz" % (self.radio.vfo_hz / 1e6)) if self.ready() else ""
        lines = "".join("%s  %s  %s\n" % (stamp, mhz, e["message"].strip()) for e in digi.events[-(total - done):])
        self.mesh_log_path = self._append_log("MeshCore_%s.log" % datetime.datetime.now().strftime("%Y%m%d"), lines) or self.mesh_log_path

    def _append_log(self, name, text, head=""):
        """Ajoute du texte à un journal : sur le Bureau, à défaut dans le dossier personnel, à défaut ici.  Rend le
        chemin du fichier écrit, ou None.  `head` : ligne de titres d'un fichier pour tableur, écrite à sa création."""
        for folder in (os.path.join(os.path.expanduser("~"), "Desktop"), os.path.expanduser("~"), os.getcwd()):
            if not os.path.isdir(folder):
                continue
            try:
                path = os.path.join(folder, name)
                new = not os.path.exists(path)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(("\ufeff" + head if head and new else "") + text)      # cette marque dit au tableur que les accents sont en UTF-8
                return path
            except OSError:
                if head and not new:                           # déjà commencé, et ouvert dans un tableur : réessayer plus tard
                    return None
                continue
        return None

    def on_mesh_preset(self, *_):
        """Réseau MeshCore choisi dans la liste : le décodeur prend son réglage et le récepteur va sur sa fréquence."""
        preset = radio_preset(self.mesh_preset.currentData())
        if preset is None:
            return
        self.cfg["mesh_preset"] = preset["name"]
        if not self.ready():
            return
        if self._mesh_apply_preset(self.radio.rx) and self.radio.rx.mode == "LORA_MESH":
            self.tune(float(preset["frequency_hz"]))

    def _mesh_apply_preset(self, rx):
        """Met le décodeur MeshCore au réglage choisi s'il n'y est pas.  Vrai si le réglage est en place."""
        preset = radio_preset(self.cfg.get("mesh_preset", RADIO_PRESETS[0][0])) or radio_preset(RADIO_PRESETS[0][0])
        config = rx.lora_config["LORA_MESH"]
        same = (config["bandwidth"], config["spreading_factor"], tuple(config.get("also", ()))) == (
            preset["bandwidth"], preset["spreading_factor"], preset["also"])
        if same:
            return True
        try:
            rx.set_lora_config("LORA_MESH", preset["bandwidth"], preset["spreading_factor"], preset["cr"], preset["preamble"], True,
                               also=preset["also"])
        except ValueError as e:                                # débit trop faible pour cette largeur : retour au réglage français
            self.cfg["mesh_preset"] = RADIO_PRESETS[0][0]
            self.mesh_preset.setCurrentIndex(0)
            self.fail("MeshCore", e)
            return False
        if rx.mode == "LORA_MESH":
            self.show_filter()
        return True

    def _show_timeline(self, digi):
        """LoRa : le tracé du niveau laisse la place à la frise des trames de la dernière minute."""
        on = digi is not None
        if on != self._timeline:
            self._timeline = on
            self.level_curve.setVisible(not on)
            for curve in self.frame_curves.values():
                curve.setVisible(on)
            self.level_plot.setFixedHeight(150 if on else 110)      # l'axe du temps prend de la place
            if on:
                self.level_plot.showAxis("bottom")
                self.level_plot.setLabel("bottom", "secondes — vert : lue, rouge : abîmée, orange : sans CRC, gris : en-tête illisible")
                self.level_plot.setLabel("left", "Signal / bruit", units="dB")
                self.level_plot.setXRange(-60, 0, padding=0)
                self.level_thr.setVisible(False)
            else:
                self.level_plot.hideAxis("bottom")
                self.level_plot.setLabel("left", "Niveau", units="dB")
        if not on:
            return
        segments = frame_segments(digi.frames, digi.now_s)
        top = 30.0
        for state, (x, y) in segments.items():
            self.frame_curves[state].setData(x, y)
            if len(y):
                top = max(top, float(y.max()) + 5.0)
        self.level_plot.setYRange(-22, top, padding=0)

    def on_mesh_guide(self, *_):
        """Ajoute les canaux publics du guide à ceux déjà indiqués."""
        have = [c for c in str(self.mesh_hashtags.text()).replace(";", ",").replace(" ", ",").split(",") if c]
        known = {"#" + c.lstrip("#") for c in have}
        self.mesh_hashtags.setText(", ".join(have + [c for c in GUIDE_HASHTAGS if c not in known]))
        self.on_mesh_channels()

    def _aviation_weather(self, piece=None):
        """Cherche les METAR, SIGMET et AIRMET dans un morceau de texte décodé, donné une seule fois.

        Chaque liste n'apparaît que lorsqu'elle contient quelque chose, quel que soit le décodeur en service."""
        for collector, show, target in ((self.metar, format_metar, self.metar_list), (self.sigmet, format_sigmet, self.sigmet_list)):
            found = collector.poll() if piece is None else collector.feed(piece)
            for m in found:
                via = "  (reçu à %s UTC%s)" % (time.strftime("%H:%M", time.gmtime()), ", " + m["source"] if m.get("source") else "")
                first, _, rest = show(m).partition("\n")
                target.addItem(first + via + ("\n" + rest if rest else ""))
                while target.count() > 100:
                    target.takeItem(0)
            if found:
                target.scrollToBottom()
                self._show_aviation()

    def _show_aviation(self):
        for label, target, button in ((self.metar_label, self.metar_list, self.metar_clear),
                                      (self.sigmet_label, self.sigmet_list, self.sigmet_clear)):
            for w in (label, target, button):
                w.setVisible(target.count() > 0)

    def on_metar_clear(self):
        self.metar.clear()
        self.metar_list.clear()
        self._show_aviation()

    def on_sigmet_clear(self):
        self.sigmet.clear()
        self.sigmet_list.clear()
        self._show_aviation()

    def closeEvent(self, ev):
        self.timer.stop()
        if self.net is not None:
            self.net.close()
        if self.cat is not None:
            self.cat.close()
        self._meter_stop()
        self._finder_stop()
        self._bank_stop()
        if self.cascade.memory is not None:
            self.cascade.memory.close()
        self.cfg["vfo_hz"] = self.freq.value()
        self.cfg["mesh_places"] = self.mesh_places.saved() if self.cfg.get("mesh_keep", True) else []
        self.mesh_map.close()
        self.adsb_map.close()
        self._sensor_journal(now=True)
        try:
            self.cfg["panel_sizes"] = self.splitter.sizes()
        except Exception:
            pass
        save_config(self.cfg)
        self.radio.close()
        ev.accept()


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="pyphantom", description="PyPhantom SDR (port de RadioLab 0.15)")
    p.add_argument("--iq", default=None, help="fichier I/Q (WAV ou .cf32) à lire en boucle au lancement")
    p.add_argument("--rate", type=float, default=None, help="débit (S/s) d'un fichier .cf32 (pas d'en-tête)")
    a = p.parse_args(argv)
    cfg = load_config()

    def audio_factory():
        from .audio import AudioOutput
        return AudioOutput(device=cfg.get("audio_device") or None)

    favour_radio()
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    win = MainWindow(Radio(audio_factory=audio_factory), cfg)
    win.show()
    if a.iq:
        win.open_iq(a.iq, a.rate)
    return app.exec()
