"""Anti-doublons : pyphantom/decoders ne contient plus que des shims vers radiolab.dsp.

Chaque module pyphantom/decoders/<mod>.py doit reexporter TELS QUELS les objets
publics de radiolab/dsp/<mod>.py (meme classe, meme fonction — pas de copie).
Seule exception : hfdigi.Baseband, surclasse de compat (alias .M) du vrai Baseband.
"""
import importlib
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECODERS = os.path.join(REPO, "pyphantom", "decoders")


def test_pyphantom_decoders_sont_des_shims_de_radiolab_dsp():
    mods = sorted(f[:-3] for f in os.listdir(DECODERS)
                  if f.endswith(".py") and f != "__init__.py")
    assert mods, "pyphantom/decoders vide ?"
    for mod in mods:
        pp = importlib.import_module("pyphantom.decoders." + mod)
        rl = importlib.import_module("radiolab.dsp." + mod)
        for name in dir(rl):
            if name.startswith("_"):
                continue
            obj = getattr(rl, name)
            if not callable(obj):
                continue
            got = getattr(pp, name, None)
            if mod == "hfdigi" and name == "Baseband":
                assert isinstance(got, type) and issubclass(got, obj), \
                    "hfdigi.Baseband doit heriter du vrai Baseband de radiolab"
            else:
                assert got is obj, \
                    "pyphantom.decoders.%s.%s n'est pas l'objet de radiolab.dsp.%s.%s" % (
                        mod, name, mod, name)


def test_ft8_package_est_un_shim_de_radiolab():
    for mod in ("decoder", "ft8_crc", "ft8_ldpc", "ft8_unpack"):
        pp = importlib.import_module("pyphantom.ft8." + mod)
        if mod == "decoder":
            rl = importlib.import_module("radiolab.dsp.ft8")
            assert pp.FT8Decoder is rl.FT8Decoder and pp.FT4Decoder is rl.FT4Decoder
        else:
            rl = importlib.import_module("radiolab.dsp.ft8_" + mod.split("ft8_")[-1])
            for name in dir(rl):
                if name.startswith("_") or not callable(getattr(rl, name)):
                    continue
                assert getattr(pp, name, None) is getattr(rl, name), \
                    "pyphantom.ft8.%s.%s != radiolab.dsp" % (mod, name)


def test_gui_par_defaut_utilise_les_decodeurs_radiolab_dsp():
    """L'interface par defaut (radiolab.gui) importe exclusivement radiolab.dsp."""
    with open(os.path.join(REPO, "radiolab", "gui.py"), encoding="utf-8") as f:
        src = f.read()
    assert "from .dsp.adsb import" in src
    assert "from .dsp.acars import" in src
    assert "from .dsp.ais import" in src
    assert "pyphantom.decoders" not in src
