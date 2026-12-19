"""Champ « Clé AES (gestionnaire) » du panneau Compteurs.

Règles tenues :
- la clé doit être une clé AES-128 wMBus fournie par le gestionnaire (32 hex) ; toute
  autre forme (ex. 48 hex) est refusée, aucune clé par défaut, aucun contournement ;
- sans clé valide, une trame chiffrée reste REFUSEE (aucun appel externe) ;
- avec la clé, elle n'est passée qu'à wmbusmeters (--key=), jamais écrite dans la
  config, et la commande affichée/copiée reste en NOKEY (la clé ne fuite pas).

CI = numpy + pytest, sans Qt.
"""
import os
import subprocess

import pytest

from radiolab import wmbus as meters
from radiolab.dsp import wmbus as wm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLEAR = "284482497856341201067A2A0000000C1323410600046D1E0ED12C4C1380050600426CBF2B023B2A00"
KEY = "00112233445566778899AABBCCDDEEFF"          # forme valide (fournie par le gestionnaire)
LONG = "1944304C8BDF7D212404A2531A00130393248C398CD2FE10D631"   # 48 hex -> refusée


def _encrypted_frame():
    return wm.build_frame("RLB", bytes.fromhex("214365870107"), bytes.fromhex("7A01002005") + bytes(32))


def test_clean_key_format():
    assert meters.clean_key(KEY) == KEY
    assert meters.clean_key(KEY.lower()) == KEY            # casse indifférente, normalisée en majuscules
    assert meters.clean_key(" " + KEY + " ") == KEY
    assert meters.clean_key(LONG) is None                   # 48 hex : pas une clé AES-128 wMBus
    assert meters.clean_key("") is None and meters.clean_key(None) is None
    assert meters.clean_key("ZZZZ" * 8) is None            # pas de l'hexa


def test_command_key_vs_nokey():
    frame = bytes.fromhex(CLEAR)
    assert meters.wmbusmeters_command(frame).endswith("NOKEY")
    assert meters.wmbusmeters_command(frame, key=KEY).endswith("--key=" + KEY)
    assert meters.wmbusmeters_command(frame, key=LONG).endswith("NOKEY")   # forme invalide -> NOKEY


def test_encrypted_frame_refused_without_key(monkeypatch):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a) or pytest.fail("appel externe interdit sans clé"))
    with pytest.raises(ValueError):
        meters.run_wmbusmeters("wmbusmeters", _encrypted_frame())
    assert called == []


def test_encrypted_frame_with_gestionnaire_key_goes_to_wmbusmeters_only(monkeypatch):
    seen = {}

    def fake_run(args, **k):
        seen["args"] = list(args)
        class R:
            stdout = '{"total_m3": 12.345}\n'
            stderr = ""
        return R()

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = meters.run_wmbusmeters("wmbusmeters", _encrypted_frame(), key=KEY)
    assert out["total_m3"] == 12.345
    assert "--key=" + KEY in seen["args"]                  # clé passée à wmbusmeters, et seulement là
    assert "NOKEY" not in seen["args"]


def test_reader_stores_only_valid_key_and_command_path_has_no_key():
    r = meters.MeterReader(2_500_000, 868_950_000, meters.Meter("87654321"), program="wmbusmeters", live=False, key=KEY)
    assert r.key == KEY
    r2 = meters.MeterReader(2_500_000, 868_950_000, meters.Meter("87654321"), program="wmbusmeters", live=False, key=LONG)
    assert r2.key is None                                   # forme invalide -> aucune clé
    # la commande affichée/copiée (reading["command"]) est construite SANS la clé :
    # dans wmbus.py, l'appel à wmbusmeters_command pour reading["command"] ne passe pas key=
    import inspect
    src = inspect.getsource(meters.MeterReader)
    line = [l for l in src.splitlines() if 'reading["command"] = wmbusmeters_command' in l][0]
    assert "key=" not in line                               # NOKEY : la clé ne fuite pas dans le presse-papiers
    # mais l'appel automatique interne passe bien la clé à wmbusmeters
    line2 = [l for l in src.splitlines() if "run_wmbusmeters(self.program" in l][0]
    assert "key=self.key" in line2


def test_gui_key_field_never_saved():
    with open(os.path.join(REPO, "radiolab", "gui.py"), encoding="utf-8") as f:
        gui = f.read()
    assert "meter_key" in gui and "QLineEdit.Password" in gui
    assert "Clé AES (gestionnaire)" in gui
    # la clé n'est jamais écrite dans la config
    assert 'cfg["meter_key"]' not in gui and '"meter_key"' not in gui.split("self.cfg[\"meter_id\"]")[1][:120]
    assert "N'EST PAS enregistrée" in gui
