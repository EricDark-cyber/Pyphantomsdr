"""Le point d'entrée de PyPhantom doit lancer l'interface RadioLab 0.15 par défaut
(choix de l'utilisateur), avec l'interface PyPhantom moderne en option --ui pyphantom.

Réfonction : radiolab/gui.py ne doit plus être un placeholder (ça avait cassé la CI).
CI = numpy + pytest, sans Qt.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(*parts):
    with open(os.path.join(REPO, *parts), encoding="utf-8") as f:
        return f.read()


def test_radiolab_gui_is_real_not_placeholder():
    src = _read("radiolab", "gui.py")
    assert len(src.splitlines()) > 2000, "radiolab/gui.py est redevenu un placeholder !"
    assert "class MainWindow" in src and "def main(" in src
    assert "digi_kind" in src and "Version amelioree" not in src


def test_entry_defaults_to_radiolab_gui():
    src = _read("pyphantom", "__main__.py")
    assert '"--ui"' in src and '"radiolab"' in src
    assert "from radiolab.gui import main" in src
    assert "from pyphantom.gui import main" in src           # option --ui pyphantom


def test_pyinstaller_hiddenimports_cover_radiolab_gui():
    spec = _read("PyPhantom.spec")
    for mod in ("radiolab.gui", "radiolab.widgets", "radiolab.radio", "radiolab.sources.airspy"):
        assert mod in spec, mod


def test_pyinstaller_embeds_openacelp_adapter():
    spec = _read("PyPhantom.spec")
    assert "openacelp_adapter.dll" in spec
    assert "libopenacelp_adapter.dll" in spec


def test_pyinstaller_embeds_openacelp_adapter_from_repo_root(tmp_path, monkeypatch):
    names = ("openacelp_adapter.dll", "libopenacelp_adapter.dll")
    for name in names:
        (tmp_path / name).touch()
    spec = _read("PyPhantom.spec").split("\na = Analysis(", 1)[0]
    spec = spec.replace("from PyInstaller.utils.hooks import collect_all", "")
    namespace = {"collect_all": lambda _package: ([], [], [])}
    monkeypatch.chdir(tmp_path)
    exec(compile(spec, "PyPhantom.spec", "exec"), namespace)
    for name in names:
        assert (name, ".") in namespace["binaries"]


def test_pyphantom_bat_launcher():
    bat = _read("PyPhantom.bat")
    assert "%~dp0" in bat                      # se lance depuis n'importe quel dossier
    assert "-m pyphantom" in bat
    assert ".venv\\Scripts\\python.exe" in bat  # venv pris en charge
    assert "%*" in bat                          # arguments passes through (--ui, --iq...)
