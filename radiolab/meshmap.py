"""Carte des nœuds MeshCore, sur fond OpenStreetMap, dans sa propre fenêtre.

  * `MeshPlaces` : les positions annoncées, sans rien de Qt (testable seul) ;
  * `web_view` : une page Leaflet locale (assets/) dans Qt WebEngine, réglée pour OpenStreetMap ;
  * `MeshMapWindow` : la fenêtre.

Règles d'OpenStreetMap (https://operations.osmfoundation.org/policies/tiles/) : une application doit se nommer dans
son User-Agent, garder les images de fond en cache et créditer OpenStreetMap.  Une page locale ouverte avec
l'identité par défaut du navigateur est refusée (« Access blocked »).  Seules les images de la zone affichée sont
demandées ; rien n'est téléchargé d'avance.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

from PySide6 import QtCore, QtGui, QtWidgets

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
USER_AGENT = "PyPhantomSDR/1.0 (+https://github.com/EricDark-cyber/Pyphantomsdr)"

DAY = 86400.0
FIXED = ("répéteur", "serveur de salon", "capteur")          # installations fixes : gardées d'une session à l'autre si on le veut
FIELDS = ("id", "name", "type", "lat", "lon", "snr", "hops", "last", "count")


class MeshPlaces:
    """Dernière position annoncée par chaque nœud MeshCore.

    Un relais lointain ne s'annonce à travers le réseau que tous les deux jours environ (47 h d'usine) : les
    installations FIXES sont donc gardées 30 jours, et peuvent l'être d'une session à l'autre.  Un appareil porté par
    quelqu'un n'est montré que 24 h et n'est jamais enregistré.  Un nœud qui s'annonce de nouveau SANS position
    (son propriétaire l'a retirée) quitte la carte aussitôt."""

    LIMIT = 500

    def __init__(self, saved=None):
        self.places = {}
        self.changes = 0
        for item in saved if isinstance(saved, list) else []:
            try:
                place = {"id": str(item["id"])[:16], "name": str(item["name"])[:60], "type": str(item["type"]), "lat": float(item["lat"]),
                         "lon": float(item["lon"]), "snr": None, "hops": None, "last": float(item["last"]), "count": 0}
            except (KeyError, TypeError, ValueError):
                continue                                     # fichier de réglages modifié à la main ou abîmé
            if place["type"] in FIXED and all(map(math.isfinite, (place["lat"], place["lon"], place["last"]))) \
                    and abs(place["lat"]) <= 90 and abs(place["lon"]) <= 180:
                self.places[place["id"]] = place
        self.prune()

    def update(self, entries, now=None):
        """Reprend les nœuds du décodeur (`NodeBook.entries`) ; vrai si la carte doit être refaite."""
        before = self.changes
        for e in list(entries.values()):
            if e["type"] == "relais":
                continue                                     # relais jamais annoncé : ni nom, ni position
            if e["lat"] is None:
                self.changes += self.places.pop(e["id"], None) is not None
                continue
            place = {k: e[k] for k in FIELDS}
            if self.places.get(e["id"]) != place:
                self.places[e["id"]] = place
                self.changes += 1
        self.prune(now)
        return self.changes != before

    def prune(self, now=None):
        now = time.time() if now is None else now
        old = [i for i, p in self.places.items() if now - p["last"] > (30 * DAY if p["type"] in FIXED else DAY)]
        extra = sorted(self.places, key=lambda i: self.places[i]["last"])[:max(len(self.places) - self.LIMIT, 0)]
        for ident in set(old + extra):
            del self.places[ident]
            self.changes += 1

    def points(self):
        return [dict(p) for p in self.places.values()]

    def saved(self):
        """Ce qui peut être enregistré : les installations fixes, et seulement ce qu'elles annoncent."""
        return [{k: p[k] for k in ("id", "name", "type", "lat", "lon", "last")} for p in self.places.values() if p["type"] in FIXED]


_profile = None                                              # un seul profil (identité, cache) pour toutes les cartes


def web_view(page_file, on_loaded=None):
    """Page locale de assets/ dans une vue Qt WebEngine, ou None si la carte est impossible sur ce poste : une carte
    en panne ne doit jamais empêcher le récepteur de démarrer."""
    try:
        return _web_view(os.path.join(ASSETS, page_file), on_loaded)
    except ImportError:                                      # WebEngine non installé, ou bibliothèque système manquante
        return None
    except Exception as e:
        print("Carte désactivée : %s: %s" % (type(e).__name__, e), file=sys.stderr)
        return None


def _web_view(path, on_loaded):
    global _profile
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView

    class MapPage(QWebEnginePage):
        def acceptNavigationRequest(self, url, kind, main_frame):
            """La vue ne quitte jamais sa page : un lien (crédit OpenStreetMap) s'ouvre dans le navigateur."""
            if kind == QWebEnginePage.NavigationType.NavigationTypeLinkClicked:
                if url.scheme() == "https":
                    QtGui.QDesktopServices.openUrl(url)
                return False
            return super().acceptNavigationRequest(url, kind, main_frame)

    if _profile is None:
        _profile = QWebEngineProfile("PyPhantomCarte", QtWidgets.QApplication.instance())
        _profile.setHttpUserAgent(USER_AGENT)
        _profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.DiskHttpCache)
        _profile.setHttpCacheMaximumSize(100 * 1024 * 1024)
        _profile.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies)
    view = QWebEngineView()
    page = MapPage(_profile, view)
    # la page est un fichier local : sans ce droit, Qt lui refuse les images de tile.openstreetmap.org
    page.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
    view.setPage(page)
    if on_loaded is not None:
        view.loadFinished.connect(on_loaded)
    view.setUrl(QtCore.QUrl.fromLocalFile(path))
    return view


class MeshMapWindow(QtWidgets.QWidget):
    """Fenêtre de la carte.  Fermée, elle est seulement cachée : rouverte, elle garde sa vue."""

    def __init__(self, places, parent=None, make_view=web_view):
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("Carte MeshCore — OpenStreetMap")
        self.resize(900, 650)
        self.places = places
        self.loaded = False                                  # la page est prête à recevoir des nœuds
        self.shown = None                                    # version des positions déjà envoyée
        self.wanted = None                                   # nœud à centrer dès que possible
        self.view = make_view("mesh_map.html", self.on_loaded)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if self.view is not None:
            lay.addWidget(self.view)

    def on_loaded(self, ok=True):
        self.loaded = bool(ok)
        self.shown = None
        self.sync()

    def sync(self):
        """Envoie les positions si elles ont changé, puis centre le nœud demandé."""
        if self.view is None or not self.loaded or not self.isVisible():
            return
        if self.shown != self.places.changes:
            self.shown = self.places.changes
            self.view.page().runJavaScript("setNodes(%s);" % json.dumps(self.places.points()))
        if self.wanted is not None:
            self.view.page().runJavaScript("focusOn(%s);" % json.dumps(self.wanted))
            self.wanted = None

    def show_on(self, ident=None):
        """Montre la fenêtre (au premier plan), centrée sur un nœud si on en donne un."""
        self.wanted = ident
        self.show()
        self.raise_()
        self.activateWindow()
        self.sync()
