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
    assert "wsl sudo apt install wmbusmeters" in readme and "wsl wmbusmeters" in readme
    assert "pas de binaire Windows" in readme
    bat = open(os.path.join(REPO, "tools", "wmbusmeters", "fetch_wmbusmeters.bat"), encoding="utf-8").read()
    assert "WMBUSMETERS_URL" in bat and "wmbusmeters.exe" in bat
    assert "pause" in bat                                   # la fenetre reste ouverte en double-clic
    assert "wsl wmbusmeters" in bat and "wsl --install" in bat   # option WSL documentee dans le script
    assert "if exist wmbusmeters.exe" in bat                # detection d'un binaire deja present
    assert "where wmbusmeters" in bat                       # detection PATH
    gui = open(os.path.join(REPO, "radiolab", "gui.py"), encoding="utf-8").read()
    assert "détection auto" in gui
    build = open(os.path.join(REPO, "fabriquer_exe.bat"), encoding="utf-8").read()
    assert "wmbusmeters.exe" in build and "GPL" in build           # embarquement optionnel, averti
    wmbus_src = open(os.path.join(REPO, "radiolab", "wmbus.py"), encoding="utf-8").read()
    assert "def find_wmbusmeters" in wmbus_src and "tools" in wmbus_src


# ------------------------------------------- appel automatique (colonne Index)
def _diehl_frame():
    """Trame CI 0xA2 (PRIOS) de MON compteur fictif : PyPhantom ne la décode pas, wmbusmeters si."""
    from radiolab.dsp import wmbus as wdsp
    mine = meters.Meter("K24MB 004711")
    return mine, wdsp.build_frame("SAP", mine.address, b"\xA2" + bytes(range(14)))


def _msg(frame):
    return {"frame": frame, "crc_ok": True, "time_s": 1.0, "mode": "T1", "format": "A",
            "level_db": -40.0, "snr_db": 25.0, "offset_hz": 0.0, "chip_rate": 32768.0}


def test_autocall_fires_when_binary_autodetected(monkeypatch):
    """Champ « wmbusmeters » vide + binaire détecté -> appel auto : c'est lui qui remplira la colonne Index."""
    mine, frame = _diehl_frame()
    monkeypatch.setattr(meters, "find_wmbusmeters", lambda program="": "/opt/wmbusmeters/wmbusmeters")
    asked = []
    monkeypatch.setattr(meters.MeterReader, "_ask", lambda self, r: asked.append(r["hex"]))
    reader = meters.MeterReader(2_500_000, 868_950_000, mine, program="", live=False)
    reader._on_frame(_msg(frame))
    (r,) = reader.take()
    assert r["content"] == "propriétaire" and r["index_m3"] is None and r["source"] == ""
    assert "PRIOS" in r["note"] and "aucune clé par défaut" in r["note"]
    assert asked == [frame.hex().upper()]                       # wmbusmeters appelé malgré le champ vide
    assert r["command"].startswith("/opt/wmbusmeters/wmbusmeters --format=json")


def test_no_autocall_when_no_binary(monkeypatch):
    """Rien de détecté -> aucun appel ; la commande affichée reste générique (et l'index reste « — »)."""
    mine, frame = _diehl_frame()
    monkeypatch.setattr(meters, "find_wmbusmeters", lambda program="": "")
    asked = []
    monkeypatch.setattr(meters.MeterReader, "_ask", lambda self, r: asked.append(r["hex"]))
    reader = meters.MeterReader(2_500_000, 868_950_000, mine, program="", live=False)
    reader._on_frame(_msg(frame))
    (r,) = reader.take()
    assert asked == [] and r["command"].startswith("wmbusmeters --format=json")


def test_no_autocall_when_index_already_known(monkeypatch):
    """Trame en clair avec index lu ici : wmbusmeters inutile, pas appelé."""
    monkeypatch.setattr(meters, "find_wmbusmeters", lambda program="": "/opt/wmbusmeters/wmbusmeters")
    asked = []
    monkeypatch.setattr(meters.MeterReader, "_ask", lambda self, r: asked.append(r["hex"]))
    reader = meters.MeterReader(2_500_000, 868_950_000, meters.Meter("12345678"), program="", live=False)
    reader._on_frame(_msg(bytes.fromhex(CLEAR)))
    (r,) = reader.take()
    assert r["index_m3"] == pytest.approx(64.123) and r["source"] == "RadioLab"
    assert asked == [] and r["command"].startswith("/opt/wmbusmeters/wmbusmeters --format=json")


def test_gui_explains_empty_index_when_no_wmbusmeters():
    gui = open(os.path.join(REPO, "radiolab", "gui.py"), encoding="utf-8").read()
    assert "NON détecté" in gui and "index « — »" in gui           # le statut dit pourquoi l'index reste vide
    assert "PRIOS" in gui                                          # l'état de la ligne mentionne le format Diehl
