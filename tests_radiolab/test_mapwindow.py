"""Fenêtres de carte dans leur propre processus.  Le processus est réel ; seule la fenêtre Qt est remplacée par un
petit programme qui note les appels qu'il aurait faits dans la page."""
import os
import re
import subprocess
import sys
import time

from radiolab import mapwindow
from radiolab.mapwindow import MapWindow, Mailbox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHILD = """
import sys, time
sys.path.insert(0, %r)
from radiolab.mapwindow import Mailbox, read_lines
out = open(sys.argv[1], "a", encoding="utf-8")
time.sleep(float(sys.argv[2]))
box = Mailbox(("setNodes", "focusOn")); box.page_loaded()
for line in read_lines(open(0, "rb", buffering=0, closefd=False)):
    if box.receive(line): out.write("DEVANT\\n")
    out.write("".join(s + "\\n" for s in box.scripts())); out.flush()
out.write("FIN\\n"); out.close()
""" % ROOT


def wait(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "attente trop longue"
        time.sleep(0.01)


def child(tmp_path, delay=0.0):
    log = tmp_path / "appels.txt"
    log.write_text("")
    return MapWindow("mesh_map.html", [sys.executable, "-c", CHILD, str(log), str(delay)]), lambda: log.read_text(encoding="utf-8").splitlines()


def test_calls_reach_the_map_and_it_closes_with_the_program(tmp_path):
    window, log = child(tmp_path)
    window.send("setNodes", [1])                                  # fermée : sans effet
    assert not window.is_open() and window.show() and window.is_open()
    window.send("setNodes", [{"id": "aa", "name": "Relais d\'été \U0001f4e1"}])
    window.send("focusOn", "aa")
    wait(lambda: len(log()) >= 2)
    assert log()[0].startswith("setNodes([{") and log()[1] == 'focusOn("aa");'
    proc = window.proc
    assert window.show() and window.proc is proc                  # déjà ouverte : ramenée devant, pas une seconde fenêtre
    wait(lambda: "DEVANT" in log())
    window.close()
    wait(lambda: not window.is_open())
    assert log()[-1] == "FIN" and proc.returncode == 0 and window.failure() is None
    assert window.show() and window.proc is not proc               # on peut la rouvrir
    window.proc.stdin.close()                                      # le logiciel s'arrête brutalement : la carte quitte aussi
    wait(lambda: not window.is_open())


def test_a_slow_map_never_blocks_the_receiver(tmp_path):
    """La carte met deux secondes à démarrer : les envois rendent la main tout de suite, et la dernière valeur gagne."""
    window, log = child(tmp_path, delay=2.0)
    window.show()
    big = [{"id": "%08x" % i, "name": "x" * 60} for i in range(500)]
    start = time.monotonic()
    for i in range(300):
        window.send("setNodes", big + [i])
    window.send("focusOn", "fin")
    assert time.monotonic() - start < 0.5
    wait(lambda: 'focusOn("fin");' in log())
    calls = log()
    assert calls[-2].endswith(", 299]);") and calls[-1] == 'focusOn("fin");' and len(calls) < 10
    window.close()
    wait(lambda: not window.is_open())


def test_user_closing_the_map_is_not_a_failure_but_a_crash_is():
    def end(code):
        window = MapWindow("mesh_map.html", [sys.executable, "-c", "import sys; sys.exit(%d)" % code])
        window.show()
        wait(lambda: not window.is_open())
        window.send("setNodes", [])                                # trop tard : sans effet
        return window
    assert end(0).failure() is None
    window = end(mapwindow.NO_ENGINE)
    assert "PySide6-Addons" in window.failure() and window.failure() is None      # dit une seule fois
    assert "code 9" in end(9).failure()
    late = end(9)
    late.started -= 60.0
    assert late.failure() is None                                  # fermée bien après l'ouverture : rien à signaler
    assert MapWindow("mesh_map.html", [os.path.join(ROOT, "programme-absent")]).show() is False


def start(code, stdin=b""):
    return subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r)\n" % ROOT + code], input=stdin, capture_output=True, timeout=60)


def test_without_browser_engine(monkeypatch):
    done = start("sys.modules['PySide6'] = None\nfrom radiolab.mapwindow import run\nsys.exit(run('mesh_map.html'))")
    assert done.returncode == mapwindow.NO_ENGINE and "Carte impossible" in done.stderr.decode("utf-8", "replace")
    done = subprocess.run([sys.executable, "run_pyphantom.py", "--carte", "inconnue.html"], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    assert done.returncode == 2 and b"Carte inconnue" in done.stderr
    monkeypatch.setattr(mapwindow.importlib.util, "find_spec", lambda name: None)
    assert MapWindow("mesh_map.html").show() is False


FAKE_QT = """
import queue, types, sys
events, log = queue.Queue(), []
class Bound:
    def __init__(self): self.slots = []
    def connect(self, f, kind=None): self.slots.append(f)
    def emit(self, *a): [events.put((f, a)) for f in self.slots]
class Signal:
    def __init__(self, *a): pass
    def __set_name__(self, owner, name): self.name = "_" + name
    def __get__(self, o, owner): return o.__dict__.setdefault(self.name, Bound())
class QObject:
    def __init__(self, *a): pass
class Any:
    def __init__(self, *a): pass
    def __getattr__(self, name): return Any()
    def __call__(self, *a): return Any()
class QApplication(QObject):
    def quit(self): events.put(None)
    def exec(self):
        while True:
            e = events.get(timeout=20)
            if e is None: return 0
            e[0](*e[1])
class QWebEngineProfile(QObject):
    HttpCacheType = PersistentCookiesPolicy = Any()
    def __init__(self, name): log.append("profil " + name)
    def setHttpUserAgent(self, ua): log.append(ua)
    def setHttpCacheType(self, t): pass
    def setHttpCacheMaximumSize(self, n): pass
    def setPersistentCookiesPolicy(self, p): pass
class QWebEnginePage(QObject):
    NavigationType = Any()
    def settings(self): return Any()
    def runJavaScript(self, js): log.append(js)
class QWebEngineView(QObject):
    loadFinished = Signal(bool)
    def setUrl(self, url): self.loadFinished.emit(True)
    def isMinimized(self): return False
    def __getattr__(self, name):
        if name.startswith("_"): raise AttributeError(name)
        return lambda *a: log.append(name) if name == "raise_" else None
def delete(o):
    log.append("fin " + type(o).__name__)
    if isinstance(o, QWebEngineProfile): print("\\n".join(log))
class Url: fromLocalFile = staticmethod(lambda p: p)
def mod(name, **k):
    m = types.ModuleType(name); m.__dict__.update(k); sys.modules[name] = m; return m
core = mod("PySide6.QtCore", QObject=QObject, Signal=Signal, Slot=lambda *a: (lambda f: f), Qt=Any(), QUrl=Url)
mod("PySide6", QtCore=core, QtGui=mod("PySide6.QtGui"), QtWidgets=mod("PySide6.QtWidgets", QApplication=QApplication)).__path__ = []
mod("PySide6.QtWebEngineCore", QWebEnginePage=QWebEnginePage, QWebEngineProfile=QWebEngineProfile, QWebEngineSettings=Any())
mod("PySide6.QtWebEngineWidgets", QWebEngineView=QWebEngineView)
mod("shiboken6", delete=delete)
"""


def test_window_program_with_a_fake_qt():
    """Le programme de la fenêtre, de bout en bout, sur un Qt factice : appels faits dans la page, puis sortie à la fin de l'entrée."""
    done = start(FAKE_QT + "from radiolab.mapwindow import run\nsys.exit(run('mesh_map.html'))",
                 b'{"setNodes": [1]}\n{"focusOn": "aa"}\n{"show": true}\n{"inconnue": 1}\n')
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    log = done.stdout.decode("utf-8", "replace").split("\n")
    assert log[0].strip() == "profil PyPhantomCarte-mesh" and log[1].strip() == mapwindow.USER_AGENT
    calls = [line.strip() for line in log[2:]]
    assert [c for c in calls if "(" in c] == ["setNodes([1]);", 'focusOn("aa");'] and calls.count("raise_") == 2
    assert calls[-3:-1] == ["fin QWebEngineView", "fin QWebEngineProfile"]


def test_mailbox_waits_for_the_page_and_calls_only_known_functions():
    box = Mailbox(("setNodes", "focusOn"))
    assert box.receive(b'{"focusOn": "aa"}') is False and box.receive(b'{"setNodes": [1, 2]}') is False
    assert box.scripts() == []                                     # page pas encore chargée : rien n'est perdu
    box.page_loaded()
    assert box.scripts() == ["setNodes([1, 2]);", 'focusOn("aa");'] and box.scripts() == []
    assert box.receive(b'{"show": true}') is True and box.scripts() == []
    for bad in (b'{"alert": 1}', b"pas du json", b"[1]", b"\xff\xfe", b""):
        assert box.receive(bad) is False and box.scripts() == []
    box.receive(b'{"setNodes": ["\\u2028);alert(1);//"]}')
    assert box.scripts() == ['setNodes(["\\u2028);alert(1);//"]);']      # une valeur reste une valeur
    box.page_loaded()                                              # page rechargée : les nœuds reviennent, pas le vieux centrage
    assert len(box.scripts()) == 1
    box.page_loaded(False)
    assert box.scripts() == []


def test_map_pages_respect_openstreetmap_rules():
    """Adresse imposée, crédit visible, logiciel nommé ; et aucun nom reçu par radio ne passe par du HTML."""
    assert re.match(r"PyPhantomSDR/\d", mapwindow.USER_AGENT) and "github.com" in mapwindow.USER_AGENT and "Mozilla" not in mapwindow.USER_AGENT
    pages = {}
    for name, (title, functions) in mapwindow.PAGES.items():
        with open(os.path.join(mapwindow.ASSETS, name), encoding="utf-8") as f:
            pages[name] = f.read()
        assert "'https://tile.openstreetmap.org/{z}/{x}/{y}.png'" in pages[name] and "openstreetmap.org/copyright" in pages[name], name
        assert title and all("function %s(" % f in pages[name] for f in functions), name
    assert "innerHTML" not in pages["mesh_map.html"] and 'src="leaflet.js"' in pages["mesh_map.html"] and "unpkg" not in pages["mesh_map.html"]
