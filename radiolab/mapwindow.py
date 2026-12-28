"""Fenêtres de carte (Leaflet, fond OpenStreetMap), chacune dans SON PROPRE PROCESSUS.

Pourquoi un processus à part : la carte est affichée par Qt WebEngine (un Chromium), qui se sert de la carte
graphique ; le spectre, la cascade et la frise aussi (pyqtgraph, OpenGL).  Dans un même programme les deux se
marchent dessus : tracés noirs, ou remplacés par une image rétrécie et renversée de la fenêtre, jusqu'au redémarrage.
Séparés, ils ne partagent plus rien.  En prime, fermer la carte rend toute sa mémoire.

  * `MapWindow` : côté logiciel (sans Qt).  Lance le processus et lui envoie des lignes JSON {"nom de fonction": valeur}.
  * `run` : côté carte.  `python -m radiolab.mapwindow mesh_map.html` (ou `PyPhantom.exe --carte mesh_map.html`).

La carte se ferme avec le logiciel : quand celui-ci s'arrête, même brutalement, son entrée se ferme et elle quitte.

Règles d'OpenStreetMap (https://operations.osmfoundation.org/policies/tiles/) : une application doit se nommer dans
son User-Agent, garder les images de fond en cache et créditer OpenStreetMap.  Une page locale ouverte avec
l'identité par défaut du navigateur est refusée (« Access blocked »).  Seules les images de la zone affichée sont
demandées ; rien n'est téléchargé d'avance.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time

PACKAGE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(PACKAGE, "assets")
USER_AGENT = "PyPhantomSDR/1.0 (+https://github.com/EricDark-cyber/Pyphantomsdr)"
# page -> (titre de la fenêtre, fonctions de la page que l'on peut appeler, dans l'ordre d'envoi)
PAGES = {"mesh_map.html": ("Carte MeshCore — OpenStreetMap", ("setHere", "setNodes", "showRoute", "focusOn")),
         "adsb_map.html": ("Carte des avions, navires et stations — OpenStreetMap", ("updateAircraft",))}
NO_ENGINE = 3                                                # code de sortie : Qt WebEngine manque


# ---------------------------------------------------------------- côté logiciel
class MapWindow:
    def __init__(self, page, command=None):
        self.page = page
        self.command = command                               # commande de remplacement (essais)
        self.proc = None
        self.started = 0.0
        self._mail = {}                                      # fonction -> dernière valeur, pas encore envoyée
        self._news = threading.Condition()

    def available(self):
        """Qt WebEngine est-il installé ?  (Sans le charger.)"""
        if self.command:
            return True
        try:
            return importlib.util.find_spec("PySide6.QtWebEngineWidgets") is not None
        except (ImportError, ValueError):
            return False

    def is_open(self):
        return self.proc is not None and self.proc.poll() is None

    def show(self):
        """Ouvre la carte, ou la ramène au premier plan.  Faux si elle est impossible sur ce poste."""
        if not self.available():
            return False
        if sys.platform == "win32":
            try:                                             # Windows : droit, pour un autre processus, de passer devant nous
                import ctypes
                ctypes.windll.user32.AllowSetForegroundWindow(-1)
            except Exception:
                pass
        if self.is_open():
            self.send("show", True)
            return True
        frozen = getattr(sys, "frozen", False)
        command = self.command or ([sys.executable, "--carte", self.page] if frozen else [sys.executable, "-m", "radiolab.mapwindow", self.page])
        try:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, bufsize=0, cwd=None if frozen else os.path.dirname(PACKAGE))
        except OSError as e:
            print("Carte : lancement impossible : %s" % e, file=sys.stderr)
            self.proc = None
            return False
        self.started = time.monotonic()
        self._mail = {}
        threading.Thread(target=self._write, args=(self.proc, self._mail), daemon=True).start()
        return True

    def send(self, function, value):
        """Appelle une fonction de la page.  Ne bloque jamais : si la carte tarde, seule la dernière valeur compte."""
        if self.is_open():
            with self._news:
                self._mail[function] = value                 # garde sa place dans la file : les nœuds avant le centrage
                self._news.notify_all()

    def _write(self, proc, mail):
        """Fil d'écriture : un processus lent à démarrer ne doit pas figer le récepteur."""
        try:
            while True:
                with self._news:
                    while not mail:
                        if not self._news.wait(1.0) and proc.poll() is not None:
                            return
                    batch = dict(mail)
                    mail.clear()
                if None in batch:
                    return
                data = memoryview(b"".join((json.dumps({k: v}) + "\n").encode("ascii") for k, v in batch.items()))
                while data:                                  # écriture non tamponnée : peut être partielle
                    data = data[proc.stdin.write(data):]
        except (OSError, ValueError):
            pass                                             # la carte vient d'être fermée
        finally:
            try:
                proc.stdin.close()                           # fin de l'entrée : la carte quitte
            except (OSError, ValueError):
                pass

    def failure(self):
        """Ce qui a empêché la carte de s'ouvrir, une seule fois, ou None (fermée par l'utilisateur : ce n'est pas une panne)."""
        if self.proc is None or self.proc.poll() is None:
            return None
        code, self.proc = self.proc.returncode, None
        if code == NO_ENGINE:
            return "il manque Qt WebEngine (pip install PySide6-Addons)"
        if code and time.monotonic() - self.started < 20.0:
            return "elle s'est arrêtée au démarrage (code %d)" % code
        return None

    def close(self):
        if self.is_open():
            with self._news:
                self._mail[None] = None
                self._news.notify_all()


# ---------------------------------------------------------------- côté carte
class Mailbox:
    """Appels reçus, gardés jusqu'à ce que la page soit prête ; rejoués si elle est rechargée."""

    def __init__(self, functions):
        self.functions = functions
        self.values = {}
        self.fresh = set()
        self.loaded = False

    def receive(self, line):
        """Range une ligne reçue ; vrai s'il faut ramener la fenêtre au premier plan."""
        try:
            message = json.loads(line)
        except ValueError:
            return False
        if not isinstance(message, dict):
            return False
        for name, value in message.items():
            if name in self.functions:                       # rien d'autre que les fonctions prévues
                self.values[name] = value
                self.fresh.add(name)
        return "show" in message

    def page_loaded(self, ok=True):
        self.loaded = bool(ok)
        self.fresh = set(self.values) - {"focusOn"} | (self.fresh & {"focusOn"})

    def scripts(self):
        """Appels à faire maintenant dans la page."""
        if not self.loaded:
            return []
        out = ["%s(%s);" % (name, json.dumps(self.values[name])) for name in self.functions if name in self.fresh]
        self.fresh.clear()
        return out


def read_lines(stream):
    """Lignes d'une entrée NON tamponnée : un fil bloqué dans une lecture tamponnée ferait planter Python à la sortie."""
    rest = b""
    while True:
        try:
            block = stream.read(65536)
        except OSError:
            block = b""
        if not block:
            return
        rest += block
        *lines, rest = rest.split(b"\n")
        for line in lines:
            yield line


def run(page):
    """Le processus de la carte."""
    if page not in PAGES:
        print("Carte inconnue : %s" % page, file=sys.stderr)
        return 2
    title, functions = PAGES[page]
    try:                                                     # Qt demande WebEngine AVANT la création de l'application
        from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6 import QtCore, QtGui, QtWidgets
    except ImportError as e:
        print("Carte impossible : %s" % e, file=sys.stderr)
        return NO_ENGINE

    class MapPage(QWebEnginePage):
        def acceptNavigationRequest(self, url, kind, main_frame):
            """La vue ne quitte jamais sa page : un lien (crédit OpenStreetMap) s'ouvre dans le navigateur."""
            if kind == QWebEnginePage.NavigationType.NavigationTypeLinkClicked:
                if url.scheme() == "https":
                    QtGui.QDesktopServices.openUrl(url)
                return False
            return super().acceptNavigationRequest(url, kind, main_frame)

    app = QtWidgets.QApplication(sys.argv[:1])
    profile = QWebEngineProfile("PyPhantomCarte-" + page.split("_")[0])      # un cache par carte : deux processus ne le partagent pas
    profile.setHttpUserAgent(USER_AGENT)
    profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.DiskHttpCache)
    profile.setHttpCacheMaximumSize(100 * 1024 * 1024)
    profile.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies)
    view = QWebEngineView()
    view.setWindowTitle(title)
    view.resize(900, 650)
    web = MapPage(profile, view)
    # la page est un fichier local : sans ce droit, Qt lui refuse les images de tile.openstreetmap.org
    web.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
    view.setPage(web)

    class Bridge(QtCore.QObject):
        """Passe du fil d'écoute au fil de Qt : seul ce dernier a le droit de toucher à la fenêtre."""
        line = QtCore.Signal(object)
        ended = QtCore.Signal()

        def __init__(self):
            super().__init__()
            self.box = Mailbox(functions)
            self.line.connect(self.on_line, QtCore.Qt.ConnectionType.QueuedConnection)
            self.ended.connect(self.on_ended, QtCore.Qt.ConnectionType.QueuedConnection)

        def flush(self):
            for script in self.box.scripts():
                web.runJavaScript(script)

        def front(self):
            if view.isMinimized():
                view.showNormal()
            view.show()
            view.raise_()
            view.activateWindow()

        @QtCore.Slot(object)
        def on_line(self, data):
            if self.box.receive(data):
                self.front()
            self.flush()

        @QtCore.Slot()
        def on_ended(self):
            app.quit()

        @QtCore.Slot(bool)
        def on_loaded(self, ok):
            self.box.page_loaded(ok)
            self.flush()

    bridge = Bridge()
    view.loadFinished.connect(bridge.on_loaded)
    view.setUrl(QtCore.QUrl.fromLocalFile(os.path.join(ASSETS, page)))
    bridge.front()

    def listen():
        for line in read_lines(open(0, "rb", buffering=0, closefd=False)):
            bridge.line.emit(line)
        bridge.ended.emit()

    threading.Thread(target=listen, daemon=True).start()
    app.exec()
    try:                                                     # la page avant son profil, sinon Qt proteste et le cache se perd
        from shiboken6 import delete
        delete(view)
        delete(profile)
    except Exception:
        pass
    sys.stdout and sys.stdout.flush()
    os._exit(0)                                              # le fil d'écoute est peut-être encore dans sa lecture


if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else ""))
