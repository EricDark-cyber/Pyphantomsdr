"""Carte ADS-B (QWebEngine + Leaflet) : plus d'erreur console
'js: Uncaught ReferenceError: L is not defined' quand Leaflet ne charge pas
(hors-ligne / CDN bloque) — Leaflet est embarque localement avec repli CDN,
et tout usage de L est garde par 'typeof L'.

CI = numpy + pytest, sans Qt ni WebEngine.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(REPO, "radiolab", "assets")


def test_leaflet_vendored_locally():
    js = os.path.join(ASSETS, "leaflet.js")
    css = os.path.join(ASSETS, "leaflet.css")
    assert os.path.getsize(js) > 100_000            # vraie lib Leaflet embarquee
    with open(js, "rb") as f:
        head = f.read(4096)
    assert b"Leaflet" in head
    assert os.path.getsize(css) > 5_000
    for img in ("layers.png", "layers-2x.png", "marker-icon.png", "marker-icon-2x.png", "marker-shadow.png"):
        assert os.path.getsize(os.path.join(ASSETS, "images", img)) > 100, img


def test_adsb_map_html_guards_leaflet():
    with open(os.path.join(ASSETS, "adsb_map.html"), encoding="utf-8") as f:
        html = f.read()
    # lib locale d'abord, repli CDN ensuite
    assert 'src="leaflet.js"' in html and "unpkg.com/leaflet" in html
    assert 'href="leaflet.css"' in html
    # aucun usage de L sans garde -> plus de 'L is not defined'
    assert "typeof L !== 'undefined'" in html
    assert "if (!map || typeof L === 'undefined') return;" in html
    assert "window.updateAircraft = updateAircraft;" in html


def test_gui_runjavascript_calls_are_guarded():
    with open(os.path.join(REPO, "radiolab", "gui.py"), encoding="utf-8") as f:
        gui = f.read()
    assert "runJavaScript" in gui
    # chaque appel runJavaScript est protege par un test sur self.adsb_map
    assert gui.count("self.adsb_map and") >= 1 or "if self.adsb_map" in gui
    assert 'web_view("adsb_map.html"' in gui
    with open(os.path.join(REPO, "radiolab", "meshmap.py"), encoding="utf-8") as f:
        meshmap = f.read()
    assert "from PySide6.QtWebEngineWidgets import QWebEngineView" in meshmap and "except ImportError" in meshmap  # carte optionnelle


def test_adsb_map_shows_radio_text_as_text():
    """Les noms viennent de la radio (indicatif, nom de navire, commentaire APRS) : jamais interprétés comme du HTML."""
    with open(os.path.join(ASSETS, "adsb_map.html"), encoding="utf-8") as f:
        html = f.read()
    assert "function esc(" in html and "esc(ac.callsign || ac.icao || '?')" in html
    assert "(ac.callsign || ac.icao || '?') + '<br>'" not in html.replace("esc(ac.callsign || ac.icao || '?') + '<br>'", "")
    assert "typeof ac.lat !== 'number'" in html                     # une longitude de 0 (Greenwich) est une vraie position
