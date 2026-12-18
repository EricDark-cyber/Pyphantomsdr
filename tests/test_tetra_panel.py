"""Le panneau TETRA doit exister dans la GUI PyPhantom et le decodeur TETRA doit rester
cablae sur le flux I/Q du worker (regression : 'ou est le decodeur TETRA ?').

Ces tests ne demandent pas PySide6 (CI = numpy + pytest) : ils valident l'interface du
decodeur utilisee par le worker et le cablage present dans les sources de la GUI.
"""
import os

import numpy as np

from pyphantom.filters import tetra_decim_for_fs, TETRA_TARGET_FS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_tetra_decim_for_fs():
    assert tetra_decim_for_fs(250_000) == 1
    assert tetra_decim_for_fs(300_000) == 1
    assert tetra_decim_for_fs(2_500_000) == 10
    assert tetra_decim_for_fs(10_000_000) == 40
    assert 2_500_000 / tetra_decim_for_fs(2_500_000) >= 54_000  # bande mini TETRA


def test_tetra_decoder_interface_used_by_worker():
    from pyphantom.decoders.tetra import TetraDecoder
    lines = []
    dec = TetraDecoder(TETRA_TARGET_FS, callback=lines.append)
    # interface attendue par pyphantom/gui/worker.py
    dec.set_timeslot(2)
    assert dec.timeslot_filter == 2
    assert isinstance(dec.status(), str)
    assert set(dec.slot_counts) == {1, 2, 3, 4}
    assert hasattr(dec, "bsch_ok") and hasattr(dec, "bsch_bad")
    assert isinstance(dec.messages, list)
    # process() accepte le flux decime et ne plante pas sur du bruit nul
    dec.process(np.zeros(5000, dtype=np.complex64))
    dec.process((np.random.randn(20000) + 1j * np.random.randn(20000)).astype(np.complex64) * 1e-3)
    assert isinstance(dec.status(), str)
    assert len(dec.get_ts_bits()) <= 510


def test_tetra_improved_version_importable():
    # le worker importe radiolab.dsp.tetra_improved pour la version "Amélioré"
    # (le worker protege les appels avec hasattr : l'ancienne version n'a pas set_timeslot)
    from radiolab.dsp.tetra_improved import TetraDecoder as Improved
    dec = Improved(TETRA_TARGET_FS)
    if hasattr(dec, "set_timeslot"):
        dec.set_timeslot(0)
    assert isinstance(dec.status(), str)
    with open(os.path.join(REPO, "pyphantom", "gui", "worker.py"), encoding="utf-8") as f:
        assert 'hasattr(self.tetra, "set_timeslot")' in f.read()


def test_gui_has_tetra_panel_and_worker_wiring():
    with open(os.path.join(REPO, "pyphantom", "gui", "main_window.py"), encoding="utf-8") as f:
        gui_src = f.read()
    with open(os.path.join(REPO, "pyphantom", "gui", "worker.py"), encoding="utf-8") as f:
        worker_src = f.read()
    # panneau TETRA visible dans la fenetre principale
    assert "TETRA" in gui_src and "tetra_list" in gui_src and "tetra_check" in gui_src
    assert "tetraReady" in gui_src and "tetraStatus" in gui_src
    # le worker alimente le decodeur TETRA depuis le flux I/Q
    assert "tetraReady = Signal(str)" in worker_src
    assert "tetra_decim_for_fs" in worker_src
    assert "self.tetra.process(" in worker_src
    assert "PolyDDC" in worker_src
