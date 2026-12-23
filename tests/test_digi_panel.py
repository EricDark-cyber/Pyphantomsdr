"""Le panneau « Décodeurs numériques » de la GUI PyPhantom doit exposer tous les
decodeurs de radiolab.dsp.hfdigi.make_decoder (sauf FT8/FT4, qui ont leur panneau dédié),
et le worker doit les alimenter sur l'audio démodulé (régression : 'les décodeurs de
radiolab/dsp ne figurent pas dans l'interface').

CI = numpy + pytest uniquement : on teste make_decoder directement et le câblage
présent dans les sources de la GUI (pas besoin de PySide6).
"""
import os

import numpy as np

from radiolab.dsp.hfdigi import KINDS, make_decoder

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXTRA_KINDS = ["M17", "DSTAR", "DMR", "C4FM", "OLIVIA", "CONTESTIA"]
ALL_MAKE_KINDS = list(KINDS) + EXTRA_KINDS


def _gui_and_worker_src():
    with open(os.path.join(REPO, "pyphantom", "gui", "main_window.py"), encoding="utf-8") as f:
        gui_src = f.read()
    with open(os.path.join(REPO, "pyphantom", "gui", "worker.py"), encoding="utf-8") as f:
        worker_src = f.read()
    return gui_src, worker_src


def test_gui_exposes_every_make_decoder_kind():
    gui_src, _ = _gui_and_worker_src()
    assert "DIGI_ITEMS" in gui_src
    # retrouve les kinds déclarés dans DIGI_ITEMS
    import re
    kinds_in_gui = set(re.findall(r'\("[^"]+",\s*"([A-Z0-9]+)"\)', gui_src))
    missing = [k for k in ALL_MAKE_KINDS if k not in kinds_in_gui and k not in ("FT8", "FT4")]
    assert not missing, f"decodeurs absents du panneau digi: {missing}"
    # FT8/FT4 exclus volontairement (panneau dédié) mais présents dans le panneau FT8
    assert "ft8_list" in gui_src and "FT8 / FT4" in gui_src


def test_worker_feeds_digi_decoders():
    _, worker_src = _gui_and_worker_src()
    assert "digiReady = Signal(str)" in worker_src
    assert "def set_digi(" in worker_src
    assert "make_decoder" in worker_src
    assert "digi.process(audio)" in worker_src


def test_make_decoder_builds_every_gui_kind_at_audio_rate():
    gui_src, _ = _gui_and_worker_src()
    import re
    kinds_in_gui = re.findall(r'\("[^"]+",\s*"([A-Z0-9]+)"\)', gui_src)
    for kind in kinds_in_gui:
        dec = make_decoder(kind, 48_000, 1000.0, lambda s: None)
        assert dec is not None, kind
        assert hasattr(dec, "process")


def test_js8_mode_info_is_wired_in_both_guis():
    with open(os.path.join(REPO, "radiolab", "gui.py"), encoding="utf-8") as f:
        radiolab_src = f.read()
    pyphantom_src, _ = _gui_and_worker_src()
    assert "digi_mode_info" in radiolab_src and "format_mode_info" in radiolab_src
    assert "digi_mode_info" in pyphantom_src and "format_mode_info" in pyphantom_src
    assert "_update_js8_info" in radiolab_src and "_update_digi_info" in pyphantom_src


def test_digi_path_decodes_navtex_end_to_end():
    """Signal NAVTEX synth -> make_decoder('NAVTEX') -> callback emit : le texte sort."""
    from radiolab.dsp import navtex
    fs = 48_000.0
    center = 1700.0
    text = "ZCZC TEST123 SECURITE NAVIGATION 45678 NNNN"
    bits = []
    for code in navtex.encode(text):
        bits += [(code >> k) & 1 for k in range(6, -1, -1)]
    n = int(len(bits) * fs / 100.0)
    b = np.array(bits)[np.minimum((np.arange(n) * 100.0 / fs).astype(np.int64), len(bits) - 1)]
    f = center + 85.0 * (2 * b - 1)
    audio = np.sin(2 * np.pi * np.cumsum(f) / fs).astype(np.float32)
    seen = []
    dec = make_decoder("NAVTEX", fs, center, seen.append)
    assert dec is not None
    for i in range(0, len(audio), 4096):
        dec.process(audio[i:i + 4096])
    if hasattr(dec, "on_timer"):
        dec.on_timer()
    joined = "".join(seen)
    assert "TEST123" in joined
