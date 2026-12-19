"""Fonctions inspirées d'OpenWebRX por tées dans PyPhantom : thèmes de waterfall,
ruban de plan de bandes, scanner des favoris, raccourcis clavier.

CI = numpy + pytest (pas de Qt) : on teste les briques pures (thèmes, plan de bandes,
scanner avec radio simulée) et le câblage présent dans les sources de la GUI.
"""
import os

import numpy as np
import pytest

from pyphantom.gui.themes import THEMES, theme_names, make_lut, theme_lut
from radiolab.bandplan import BANDS, band_at, bands_in_range
from radiolab.scanner import Scanner

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_themes_profiles_like_openwebrx():
    names = theme_names()
    for expected in ("Default", "Gris", "Nuit"):
        assert expected in names
    for name, t in THEMES.items():
        assert t["bg"] and t["pen"]
        lut = theme_lut(name)
        assert lut.shape == (256, 3) and lut.dtype == np.uint8
        # le dégradé va du premier au dernier stop
        assert tuple(lut[0]) == tuple(THEMES[name]["stops"][0])
        assert tuple(lut[-1]) == tuple(THEMES[name]["stops"][-1])


def test_make_lut_interpolation():
    lut = make_lut([(0, 0, 0), (255, 255, 255)], 256)
    assert lut.shape == (256, 3) and lut.dtype == np.uint8
    assert lut[0, 0] == 0 and lut[-1, 0] == 255
    assert lut[128, 0] in (127, 128)          # milieu ~ 127/128
    with pytest.raises(ValueError):
        make_lut([(1, 2, 3)])


def test_bands_in_range():
    bands = bands_in_range(6.9e6, 7.3e6)
    names = [b[2] for b in bands]
    assert "40 m amateur" in names
    assert band_at(7_100_000) == "40 m amateur"
    assert any(b[2] == "2 m amateur" for b in bands_in_range(144e6, 146e6))
    assert bands_in_range(5e9, 6e9) == []      # aucune bande
    assert bands_in_range(0, 1e12) == BANDS    # tout chevauche


class _FakeRadio:
    def __init__(self):
        self.vfo_hz = 0.0
        self.center_hz = 0.0                    # ne bouge pas : t_ready = dwell
        self.rx = type("Rx", (), {"level_db": -200.0, "mode": "NFM"})()
    def tune(self, hz):
        self.vfo_hz = float(hz)
    def set_mode(self, m):
        self.rx.mode = m


def test_scanner_used_by_gui_stops_on_signal():
    """Le scanner des favoris (radiolab.scanner.Scanner) s'arrête sur un signal."""
    radio = _FakeRadio()
    now = [0.0]
    sc = Scanner(radio, clock=lambda: now[0])
    sc.dwell, sc.hang = 0.25, 2.0
    sc.start([(145_000_000, "NFM"), (145_500_000, "USB"), (433_000_000, None)], threshold_db=-80.0)
    assert radio.vfo_hz == 145_000_000
    now[0] += 0.3
    radio.rx.level_db = -90.0                  # canal vide -> canal suivant
    sc.tick()
    assert radio.vfo_hz == 145_500_000 and radio.rx.mode == "USB"
    now[0] += 0.3
    radio.rx.level_db = -60.0                  # signal présent
    sc.tick()
    assert sc.holding is True
    assert radio.vfo_hz == 145_500_000         # on reste dessus
    now[0] += 5.0
    radio.rx.level_db = -90.0                  # signal parti, maintien (hang) terminé
    sc.tick()
    assert radio.vfo_hz == 433_000_000
    sc.stop()
    now[0] += 10.0
    sc.tick()
    assert radio.vfo_hz == 433_000_000         # arrêté : plus de changement


def test_gui_wiring_openwebrx_features():
    with open(os.path.join(REPO, "pyphantom", "gui", "main_window.py"), encoding="utf-8") as f:
        gui = f.read()
    with open(os.path.join(REPO, "pyphantom", "gui", "widgets.py"), encoding="utf-8") as f:
        widgets = f.read()
    # scanner des favoris + ruban bandplan + thèmes + raccourcis dans la fenêtre
    assert "Scanner" in gui and "_scan_timer" in gui and "scan_check" in gui
    assert "set_bandplan_visible" in gui and "bandplan_check" in gui
    assert "set_theme" in gui and "theme_combo" in gui
    assert "QShortcut" in gui and "F1" in gui
    # le widget waterfall sait dessiner le ruban et changer de thème
    assert "_draw_bandplan" in widgets and "bands_in_range" in widgets
    assert "set_theme" in widgets and "setLookupTable" in widgets
