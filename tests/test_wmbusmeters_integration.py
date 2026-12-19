"""Intégration de wmbusmeters (externe, GPL v3) dans PyPhantomSDR :
détection automatique de l'exécutable (dossier exe, _internal, dépôt, tools/wmbusmeters,
cwd, PATH), champ de commande forcée, script tools/wmbusmeters/fetch_wmbusmeters.bat.

CI = numpy + pytest, sans Qt ni wmbusmeters installé.
"""
import os
import subprocess

import pytest

from radiolab import wmbus as meters

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAR = "284482497856341201067A2A0000000C1323410600046D1E0ED12C4C1380050600426CBF2B023B2A00"


def test_find_wmbusmeters_in_candidate_dirs(tmp_path, monkeypatch):
    fake = tmp_path / ("wmbusmeters.exe" if os.name == "nt" else "wmbusmeters")
    fake.write_text("#!/bin/sh\n")
    monkeypatch.setattr(meters, "_candidate_dirs", lambda: [str(tmp_path)])
    assert meters.find_wmbusmeters() == str(fake)
    monkeypatch.setattr(meters.shutil, "which", lambda n: None)
    assert meters.find_wmbusmeters() == str(fake)          # avant le PATH
    # rien trouvé -> chaîne vide (ou PATH)
    (tmp_path / fake.name).unlink()
    monkeypatch.setattr(meters.shutil, "which", lambda n: None)
    assert meters.find_wmbusmeters() == ""


def test_find_wmbusmeters_program_field_wins(tmp_path, monkeypatch):
    fake = tmp_path / "custom_wmbusmeters"
    fake.write_text("x")
    monkeypatch.setattr(meters, "_candidate_dirs", lambda: [])
    assert meters.find_wmbusmeters(str(fake)) == str(fake)
    monkeypatch.setattr(meters.shutil, "which", lambda n: "/usr/bin/" + n if n == "wmbusmeters" else None)
    assert meters.find_wmbusmeters("wmbusmeters") == "/usr/bin/wmbusmeters"


def test_run_wmbusmeters_autodetects_binary(tmp_path, monkeypatch):
    fake = tmp_path / "wmbusmeters"
    fake.write_text("x")
    monkeypatch.setattr(meters, "_candidate_dirs", lambda: [str(tmp_path)])
    monkeypatch.setattr(meters.shutil, "which", lambda n: None)
    seen = {}

    def fake_run(args, **k):
        seen["args"] = list(args)
        class R:
            stdout = '{"total_m3": 64.123}\n'
            stderr = ""
        return R()

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = meters.run_wmbusmeters("", bytes.fromhex(CLEAR))     # program vide -> auto-détection
    assert out["total_m3"] == 64.123
    assert seen["args"][0] == str(fake)                         # le binaire détecté est appelé
    assert seen["args"][-1] == "NOKEY"


def test_run_wmbusmeters_not_found_is_clear_error(monkeypatch):
    monkeypatch.setattr(meters, "find_wmbusmeters", lambda program="": "")
    with pytest.raises(RuntimeError, match="introuvable"):
        meters.run_wmbusmeters("", bytes.fromhex(CLEAR))


def test_tools_and_packaging_wiring():
    readme = open(os.path.join(REPO, "tools", "wmbusmeters", "README.md"), encoding="utf-8").read()
    assert "GPL" in readme and "github.com/wmbusmeters/wmbusmeters" in readme
    bat = open(os.path.join(REPO, "tools", "wmbusmeters", "fetch_wmbusmeters.bat"), encoding="utf-8").read()
    assert "WMBUSMETERS_URL" in bat and "wmbusmeters.exe" in bat
    gui = open(os.path.join(REPO, "radiolab", "gui.py"), encoding="utf-8").read()
    assert "détection auto" in gui
    build = open(os.path.join(REPO, "fabriquer_exe.bat"), encoding="utf-8").read()
    assert "wmbusmeters.exe" in build and "GPL" in build           # embarquement optionnel, averti
    wmbus_src = open(os.path.join(REPO, "radiolab", "wmbus.py"), encoding="utf-8").read()
    assert "def find_wmbusmeters" in wmbus_src and "tools" in wmbus_src
