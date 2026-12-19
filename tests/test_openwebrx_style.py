"""Restylage de l'interface bureau façon OpenWebRX : thème sombre (QSS), barre haute
avec grande fréquence (QLCDNumber), panneaux latéraux à onglets (QTabWidget),
S-mètre dans la barre de statut.

CI = numpy + pytest (pas de Qt) : on vérifie la feuille de style et le câblage dans
les sources de la GUI.
"""
import os

from pyphantom.gui.style import OPENWEBRX_QSS, apply_openwebrx_style

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_openwebrx_qss_dark_theme():
    assert isinstance(OPENWEBRX_QSS, str) and len(OPENWEBRX_QSS) > 500
    for token in ("QMainWindow", "QTabBar::tab", "QTabWidget::pane", "QLCDNumber",
                  "QStatusBar", "QPushButton", "QListWidget", "#0b0e14", "#17a2b8"):
        assert token in OPENWEBRX_QSS, token


def test_apply_style_calls_setstylesheet():
    class FakeApp:
        def __init__(self): self.ss = None
        def setStyleSheet(self, s): self.ss = s
    app = FakeApp()
    apply_openwebrx_style(app)
    assert app.ss is OPENWEBRX_QSS


def test_gui_layout_openwebrx_style():
    with open(os.path.join(REPO, "pyphantom", "gui", "main_window.py"), encoding="utf-8") as f:
        gui = f.read()
    with open(os.path.join(REPO, "pyphantom", "gui", "__init__.py"), encoding="utf-8") as f:
        entry = f.read()
    # thème appliqué au lancement
    assert "OPENWEBRX_QSS" in entry and "setStyleSheet" in entry
    # barre haute : titre + grande fréquence LCD + zone 'topbar'
    assert "topbar" in gui and "QLCDNumber" in gui and "freq_lcd" in gui
    assert "freq_lcd.display" in gui
    # panneaux latéraux en onglets (plus de docks)
    assert "QTabWidget" in gui and "self.tabs" in gui
    assert "QDockWidget" not in gui and "addDockWidget" not in gui
    for label in ("Favoris", "FT8 / FT4", "Décodeurs", "TETRA", "Numérique"):
        assert f'addTab(' in gui and f'"{label}"' in gui, label
    # S-mètre déplacé dans la barre de statut
    assert "addPermanentWidget" in gui
