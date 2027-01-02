"""Contrôle de l'exe : sa liste doit suivre ce que CMake compile et ce que le programme importe."""
import os
import re
import subprocess
import sys

from radiolab import selfcheck

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(*parts):
    with open(os.path.join(REPO, *parts), encoding="utf-8") as f:
        return f.read()


def test_every_compiled_module_is_checked():
    built = set(re.findall(r"pybind11_add_module\((\w+)", _read("cpp_dsp", "CMakeLists.txt")))
    assert set(selfcheck.CPP_MODULES) | set(selfcheck.UNUSED) == built


def test_every_imported_module_is_checked():
    used = set()
    for folder in ("radiolab", "pyphantom", "cpp_dsp"):
        for root, _, files in os.walk(os.path.join(REPO, folder)):
            for name in files:
                if name.endswith(".py") and not name.startswith("test_"):
                    used |= set(re.findall(r"^\s*(?:import|from) (sdr_dsp_\w+)", _read(os.path.relpath(os.path.join(root, name), REPO)), re.M))
    assert used == set(selfcheck.CPP_MODULES)


def test_all_decoders_start():
    rows = selfcheck.check_decoders()
    assert len(rows) >= 40 and [r for r in rows if r[1]] == []


def test_tetra_is_checked():
    assert selfcheck.CPP_MODULES["sdr_dsp_tetra"][2] == "_HAVE_TETRA"
    assert ("TETRA", "radiolab.dsp.tetra", "TetraDecoder") in selfcheck.DECODERS


def test_the_work_check_is_right():
    assert selfcheck.check_work() == [("filtrage", None), ("spectre", None), ("cascade, avec son fil de calcul", None)]


def test_a_missing_module_is_reported(monkeypatch):
    def fake(name):
        if name == "sdr_dsp_adsb":
            raise ImportError("introuvable")
        return type("M", (), {"__file__": "/exe/%s.pyd" % name, "__getattr__": lambda self, _: True})()
    monkeypatch.setattr(selfcheck.importlib, "import_module", fake)
    assert [(n, f) for n, _, f in selfcheck.check_cpp("/exe") if f] == [("sdr_dsp_adsb", "ImportError : introuvable")]
    assert all("autre dossier" in f for n, _, f in selfcheck.check_cpp("/ailleurs") if n != "sdr_dsp_adsb")
    text, faults = selfcheck.report(full=False)
    assert faults == 1 and "MANQUE  sdr_dsp_adsb" in text and "16 sur 17" in text
    assert "MANQUE  sdr_dsp_tetra" not in text
    assert "TETRA : non contrôlé ici" not in text


def test_report_is_written(tmp_path):
    path = tmp_path / "rapport.txt"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "-m", "pyphantom", "--verifier", str(path)], cwd=REPO, env=env, capture_output=True, timeout=120)
    text = path.read_text(encoding="utf-8")
    assert "RÉSULTAT" in text and "Décodeurs" in text and done.returncode == (0 if "tout est là" in text else 1)


def test_build_script_checks_everything():
    bat = _read("fabriquer_exe.bat")
    assert bat.isascii()                                   # cmd.exe lit mal les accents d'un .bat
    assert "-m radiolab.selfcheck" in bat and "--verifier" in bat
    assert "--target sdr_dsp_tetra" in bat
    launcher = _read("PyPhantom.bat")
    for venv in (".venv", ".venv39"):                      # même Python pour lancer et pour fabriquer
        assert venv + "\\Scripts\\python.exe" in bat and venv + "\\Scripts\\python.exe" in launcher
    assert "*.bat text eol=crlf" in _read(".gitattributes")
    for name in ("JS8CALL-COPYING.txt", "rnnoise_v01.npz", "RNNOISE-COPYING.txt"):
        assert name in _read("PyPhantom.spec")
        assert os.path.isfile(os.path.join(REPO, "radiolab", "dsp", name))


def test_spec_embeds_the_runtime_airspy_needs(tmp_path, monkeypatch):
    """airspy.dll -> pthreadVC2.dll -> msvcr100.dll ; Python et les modules C++ -> msvcp140.dll, vcruntime140*.dll."""
    names = ("msvcr100.dll", "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
    (tmp_path / "System32").mkdir()
    for name in names:
        (tmp_path / "System32" / name).touch()
    spec = _read("PyPhantom.spec").split("\na = Analysis(", 1)[0].replace("from PyInstaller.utils.hooks import collect_all", "")
    space = {"collect_all": lambda _package: ([], [], [])}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    exec(compile(spec, "PyPhantom.spec", "exec"), space)
    for name in names:
        assert (os.path.join(str(tmp_path), "System32", name), ".") in space["binaries"]
