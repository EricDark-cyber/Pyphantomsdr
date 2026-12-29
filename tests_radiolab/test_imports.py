"""Chaque module de radiolab/dsp doit pouvoir être importé en premier : une boucle d'imports ne se voit pas quand un autre
module, déjà chargé par les tests, a ouvert la voie."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

CHECK = """
import importlib, sys
bad = []
for name in sys.argv[1:]:
    for loaded in [m for m in sys.modules if m.split(".")[0] == "radiolab"]:
        del sys.modules[loaded]
    try:
        importlib.import_module("radiolab.dsp." + name)
    except Exception as e:
        bad.append("%s : %s : %s" % (name, type(e).__name__, e))
print("\\n".join(bad))
sys.exit(bool(bad))
"""


def test_each_dsp_module_can_be_imported_first():
    names = sorted(p.stem for p in (ROOT / "radiolab" / "dsp").glob("*.py") if p.stem != "__init__" and not p.stem.startswith(("tetra", "openacelp")))
    assert {"cw", "hfdigi", "receiver"} <= set(names)
    r = subprocess.run([sys.executable, "-c", CHECK] + names, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
