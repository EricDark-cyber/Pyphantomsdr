"""Tests source SDR : chargement robuste d'airspy.dll (PyInstaller/_internal, DLL de
l'app chargees par chemin absolu avant tout PothosSDR) et adaptateur AirspyDevice.

Objectif : eviter au lancement de PyPhantom.exe l'erreur Windows
\u00ab point d'entree libusb_set_option introuvable dans ... uhd.dll \u00bb, causee par le
chargement de SoapySDR/PothosSDR au demarrage alors que C:\\Program Files\\PothosSDR\\bin
est dans le PATH.
"""
import os
import sys

import numpy as np
import pytest

from pyphantom import device
from radiolab.sources import airspy as airspy_mod


def test_app_dirs_include_meipass_and_exe_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "PyPhantom.exe")])
    dirs = device._app_dirs()
    assert str(tmp_path) in dirs
    # racine du depot (dossier au-dessus de pyphantom/)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(device.__file__)))
    assert repo_root in dirs


def test_preload_airspy_deps_returns_list_and_never_raises():
    out = device.preload_airspy_deps()
    assert isinstance(out, list)
    # hors Windows il n'y a rien a charger
    if sys.platform != "win32":
        assert out == []


def test_try_pothos_paths_does_not_modify_PATH(tmp_path, monkeypatch):
    root = tmp_path / "PothosSDR"
    (root / "bin").mkdir(parents=True)
    sp = root / "lib" / "python39" / "site-packages"
    sp.mkdir(parents=True)
    monkeypatch.setattr(device, "POTHOS_ROOTS", (str(root),))
    monkeypatch.setattr(sys, "path", [p for p in sys.path if str(sp) not in p])
    before = os.environ.get("PATH", "")
    device._try_pothos_paths()
    assert os.environ.get("PATH", "") == before          # jamais de modification du PATH global
    assert str(sp) in sys.path


def test_list_devices_raises_runtimeerror_without_soapy(monkeypatch):
    monkeypatch.setattr(device, "_try_pothos_paths", lambda: None)
    monkeypatch.setitem(sys.modules, "SoapySDR", None)     # import SoapySDR -> ImportError
    before = os.environ.get("PATH", "")
    with pytest.raises(RuntimeError):
        device.list_devices()
    assert os.environ.get("PATH", "") == before


def test_airspy_available_false_when_lib_missing(monkeypatch):
    def boom(dll_path=None):
        raise airspy_mod.AirspyError("pas de lib")
    monkeypatch.setattr(airspy_mod, "load_library", boom)
    assert device.airspy_available() is False


def test_candidate_paths_win32_probes_meipass_first(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "sub" / "PyPhantom.exe")])
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    paths = airspy_mod._candidate_paths()
    assert paths[0] == os.path.join(str(tmp_path), "airspy.dll")          # _internal d'abord
    assert os.path.join(str(tmp_path), "airspy.dll") in paths
    assert paths[-1] == "airspy.dll"                                       # nom nu en dernier
    explicit = airspy_mod._candidate_paths("/x/airspy.dll")
    assert explicit[0] == "/x/airspy.dll"


class _FakeAirspySrc:
    """Remplace radiolab.sources.airspy.AirspySource (pas de vrai dongle en test).
    Reproduit la contrainte reelle : set_sample_rate interdit pendant le streaming."""
    def __init__(self, dll_path=None):
        self.sample_rate = 2_500_000
        self.sample_rates = [2_500_000, 10_000_000]
        self.center = None
        self.gain = None
        self.gain_mode = None
        self.bias = None
        self.cb = None
        self.streaming = False
        self.closed = False

    def start(self, on_block):
        self.cb = on_block
        self.streaming = True

    def stop(self):
        self.streaming = False

    def set_sample_rate(self, r):
        if self.streaming:
            raise RuntimeError("arrêter la réception avant de changer le débit")
        self.sample_rate = int(r)

    def set_center(self, hz):
        self.center = float(hz)

    def set_gain(self, v, mode="linearity"):
        self.gain, self.gain_mode = float(v), mode

    def set_bias_tee(self, on):
        self.bias = bool(on)

    def close(self):
        self.closed = True


def test_airspy_device_adapter(monkeypatch):
    monkeypatch.setattr(airspy_mod, "AirspySource", _FakeAirspySrc)
    dev = device.AirspyDevice()
    assert dev.kind == "airspy"
    # regression "arreter la reception avant de changer le debit" : la reception ne
    # demarre PAS dans le constructeur, seulement dans setup() apres le reglage du debit
    assert dev._src.streaming is False and dev._src.cb is None
    dev.setup(10_000_000, 100_000_000.0, 0.5)
    assert dev._src.streaming is True and dev._src.cb is not None
    assert dev.sample_rate == 10_000_000
    assert dev.gain_range() == (0.0, 21.0)
    # SpyVerter : lo_offset s'ajoute a la frequence reglee sur le dongle
    dev.lo_offset = 120_000_000.0
    dev.set_center_freq(7_100_000.0)
    assert dev.center_freq == 7_100_000.0
    assert dev._src.center == 127_100_000.0
    # gain fraction -> 0..21, avec le mode choisi
    dev.set_gain_mode("sensitivity")
    dev.set_gain_fraction(1.0)
    assert dev._src.gain == 21.0 and dev._src.gain_mode == "sensitivity"
    # set_gain_mode re-applique le gain au materiel (pas seulement en interne)
    dev.set_gain_fraction(0.25)
    dev.set_gain_mode("linearity")
    assert dev._src.gain_mode == "linearity" and dev._src.gain == 0.25 * 21.0
    dev.set_bias_tee(True)
    assert dev._src.bias is True
    # setup : debit + frequence + gain
    dev.setup(10_000_000, 100_000_000.0, 0.5)
    assert dev.sample_rate == 10_000_000 and dev._src.gain == 10.5
    # read(n) recupere les blocs emis par le callback
    dev._on_block(np.ones(64, dtype=np.complex64))
    dev._on_block(np.ones(64, dtype=np.complex64) * 2)
    out = dev.read(100)
    assert len(out) == 100 and out.dtype == np.complex64
    assert np.allclose(out[:64], 1.0) and np.allclose(out[64:], 2.0)
    # le surplus (28 echantillons) n'est PAS perdu : il est renvoye par le read suivant
    dev._on_block(np.ones(64, dtype=np.complex64) * 3)
    out2 = dev.read(50)
    assert len(out2) == 50
    assert np.allclose(out2[:28], 2.0) and np.allclose(out2[28:], 3.0)
    # aucun echantillon perdu au total : 64+64+64 = 100 + 50 + reste
    assert 100 + 50 + len(dev._rem) == 192
    # file bornee : au-dela de maxlen, les blocs sont laches et comptes
    for _ in range(70):
        dev._on_block(np.ones(64, dtype=np.complex64))
    assert dev.dropped_blocks >= 6 and len(dev._buf) == dev._buf.maxlen
    # supported_sample_rates filtre sur celles du dongle
    assert 2_500_000.0 in dev.supported_sample_rates([250_000, 2_500_000, 10_000_000])
    assert 250_000.0 not in dev.supported_sample_rates([250_000, 2_500_000, 10_000_000])
    dev.close()
    assert dev._src.closed and dev._closed
    assert len(dev.read(10)) == 0
