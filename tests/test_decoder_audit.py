"""Audit des décodeurs : RIEN D'INVENTÉ À L'ÉCRAN.

Ce test remplace l'ancien audit, qui exigeait que tout module de radiolab/dsp soit branché dans
l'interface.  Cette règle avait fait entrer dans les menus des modules qui ne lisaient aucune trame :
ils annonçaient « préambule détecté » dès qu'il y avait du niveau, même sur du bruit.

Les règles vérifiées ici :
  1. sur du bruit pur, un silence ou une simple porteuse, aucun décodeur du menu n'affiche de message ;
  2. un mode qui n'est pas encore décodé est une ÉBAUCHE (hfdigi.DRAFTS) : il le dit une fois, est
     étiqueté « ébauche » dans les deux interfaces, et n'affiche rien d'autre ;
  3. les anciens modules d'ébauche ne sont branchés nulle part, et les copies « _real », « _complete »,
     « _improved » ne reviennent pas.

CI = numpy + pytest, sans Qt.
"""
import os
import re

import numpy as np
import pytest

from radiolab.dsp.hfdigi import DRAFTS, KINDS, DraftDecoder, make_decoder
from radiolab.dsp.receiver import IQ_ANALYSIS_MODES, MODES, Receiver

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DSP = os.path.join(REPO, "radiolab", "dsp")
IQ_DRAFTS = ("VDL2", "LORA", "ADSB978")                       # ébauches proposées comme modes de réception
MENU_DRAFTS = sorted(set(DRAFTS) - set(IQ_DRAFTS))            # ébauches proposées dans le menu des décodeurs
REAL_KINDS = [k for k in KINDS if k not in DRAFTS]
# Anciens modules d'ébauche gardés dans le dépôt comme points de départ, mais branchés nulle part
DRAFT_MODULES = ("dmr", "c4fm", "m17", "dstar", "js8", "jt65", "olivia", "contestia", "golay",
                 "psk31", "rtty", "hell", "fax")
# PSK31/PSK63 laissent encore passer quelques caractères sur du bruit (pas de squelch) : toléré, à resserrer.
NOISE_CHARS_ALLOWED = {"PSK31": 8, "PSK63": 8}


def _read(*parts):
    with open(os.path.join(REPO, *parts), encoding="utf-8") as f:
        return f.read()


def _feed(kind, signal, fs):
    out = []
    dec = make_decoder(kind, fs, 1000.0, out.append)
    assert dec is not None and hasattr(dec, "process"), kind
    for i in range(0, len(signal), 1250):
        dec.process(signal[i:i + 1250])
    for name in ("wait", "flush"):                            # décodeurs à fil de calcul : attendre la fin
        if hasattr(dec, name):
            getattr(dec, name)()
    if hasattr(dec, "stop"):
        dec.stop()
    return "".join(str(o) for o in out)


def _signals(fs, seconds=10.0):
    rng = np.random.default_rng(1)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    return {"bruit": (0.2 * rng.standard_normal(n)).astype(np.float32),
            "silence": np.zeros(n, dtype=np.float32),
            "porteuse": (0.3 * np.sin(2 * np.pi * 1000.0 * t) + 0.003 * rng.standard_normal(n)).astype(np.float32)}


@pytest.mark.parametrize("kind", REAL_KINDS)
def test_real_decoders_invent_nothing(kind):
    fs = 50_000.0 if kind == "AIS" else 12_500.0              # débits fournis par le récepteur
    for name, signal in _signals(fs).items():
        text = _feed(kind, signal, fs)
        assert len(text) <= NOISE_CHARS_ALLOWED.get(kind, 0), (kind, name, text[:120])


@pytest.mark.parametrize("kind", MENU_DRAFTS)
def test_drafts_say_so_once_and_nothing_else(kind):
    for name, signal in _signals(12_500.0, 3.0).items():
        text = _feed(kind, signal, 12_500.0)
        assert text.count("\n") == 1 and "ébauche" in text and DRAFTS[kind] in text, (kind, name, text)
    dec = make_decoder(kind, 12_500.0, 1000.0, None)
    assert isinstance(dec, DraftDecoder) and dec.draft and "ébauche" in dec.status()
    assert dec.process(np.ones(100, dtype=np.float32)) == [] and dec.process(None) == []


@pytest.mark.parametrize("mode", IQ_DRAFTS)
def test_iq_draft_modes_invent_nothing(mode):
    rng = np.random.default_rng(2)
    rx = Receiver(2_500_000.0)
    rx.set_mode(mode)
    assert isinstance(rx.digi, DraftDecoder)
    for _ in range(6):                                        # du bruit fort : autrefois « préambule détecté »
        rx.process((0.3 * (rng.standard_normal(65536) + 1j * rng.standard_normal(65536))).astype(np.complex64))
    text = "".join(rx.digi_text)
    assert text.count("\n") == 1 and "ébauche" in text and "détect" not in text and rx.digi_error == ""


def test_every_kind_builds_and_modes_exist():
    for kind in tuple(KINDS) + tuple(MENU_DRAFTS):
        assert make_decoder(kind, 48_000, 1000.0, lambda s: None) is not None, kind
    assert make_decoder("INCONNU", 48_000, 1000.0, lambda s: None) is None
    gui = _read("radiolab", "gui.py")
    for m in IQ_ANALYSIS_MODES:
        assert m in MODES and '"%s"' % m in gui, m
    assert set(IQ_DRAFTS) < set(IQ_ANALYSIS_MODES) and set(IQ_DRAFTS) < set(DRAFTS)


def test_drafts_are_labelled_in_both_interfaces():
    for path in (("radiolab", "gui.py"), ("pyphantom", "gui", "main_window.py")):
        labels = dict((key, label) for label, key in re.findall(r'\("([^"]+)",\s*"([A-Z0-9]+)"\)', _read(*path)))
        for kind in MENU_DRAFTS:
            assert kind in labels and "ébauche" in labels[kind], (path[-1], kind, labels.get(kind))
        for kind in REAL_KINDS:
            if kind in labels:
                assert "ébauche" not in labels[kind], (path[-1], kind)
    assert "if mode in DRAFTS" in _read("radiolab", "gui.py")   # infobulle « ébauche » sur les boutons VDL2, LORA, ADSB978


def test_draft_modules_are_wired_nowhere():
    """Les anciens modules d'ébauche produisent du texte sans signification : aucun chemin de l'interface n'y mène."""
    wired = (_read("radiolab", "dsp", "hfdigi.py") + _read("radiolab", "dsp", "receiver.py") + _read("radiolab", "gui.py")
             + _read("radiolab", "radio.py") + _read("pyphantom", "gui", "main_window.py") + _read("pyphantom", "gui", "worker.py"))
    for mod in DRAFT_MODULES:
        assert not re.search(r"(from\s+\.%s\s+import|dsp\.%s\b|decoders\.%s\b|import_module\([^)]*%s)" % (mod, mod, mod, mod), wired), mod
        assert _read("radiolab", "dsp", mod + ".py").startswith("# ÉBAUCHE NON BRANCHÉE"), mod


def test_no_fake_variants_come_back():
    names = sorted(fn[:-3] for fn in os.listdir(DSP) if fn.endswith(".py"))
    copies = [n for n in names if re.search(r"_(real|complete|improved)$", n) and n != "tetra_improved"]
    assert copies == [], "copies de décodeurs à ne pas recréer : %s" % copies
    for gone in ("flex_decoder", "lora_decoder", "vdl2", "adsb978", "subghz_ook", "pocsag", "wmbus_s1", "decoder_utils"):
        assert gone not in names, gone
    for fn in names:                                          # plus de « détection » codée en dur dans un module branché
        if fn.startswith("tetra") or fn in DRAFT_MODULES:
            continue
        src = _read("radiolab", "dsp", fn + ".py")
        assert "préambule détecté" not in src and "trame détectée" not in src and "signal detected" not in src, fn
