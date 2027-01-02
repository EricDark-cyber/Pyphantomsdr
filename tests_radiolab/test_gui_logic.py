"""Logique de l'interface et liaison ctypes Airspy, avec des doublures (pas d'écran, pas de récepteur)."""
import ctypes
import os
import subprocess
import sys
import time
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "fakes"))
import fakeqt
FileDialog, MessageBox = fakeqt.install()
try:
    from radiolab import gui                                # noqa: E402
except Exception:
    pytest.skip("radiolab.gui indisponible (placeholder)", allow_module_level=True)

if not hasattr(gui, "MainWindow"):
    pytest.skip("radiolab.gui est un placeholder sur cette branche", allow_module_level=True)
from radiolab.radio import Radio, load_config               # noqa: E402
from radiolab.pace import Sampler as pace_sampler            # noqa: E402
gui.pace_sampler = pace_sampler
from radiolab.dsp.receiver import Receiver                   # noqa: E402
from radiolab.sources.airspy import AirspySource            # noqa: E402
from test_radio import make_iq_file                         # noqa: E402


@pytest.fixture(scope="session")
def fake_lib(tmp_path_factory):
    import shutil
    if shutil.which("gcc") is None or sys.platform == "win32":
        pytest.skip("gcc absent : essai de la liaison Airspy ignoré")
    out = tmp_path_factory.mktemp("lib") / "libfakeairspy.so"
    src = os.path.join(os.path.dirname(__file__), "fakes", "fake_airspy.c")
    subprocess.check_call(["gcc", "-shared", "-fPIC", "-O1", "-o", str(out), src, "-lpthread", "-lm"])
    return str(out)


@pytest.fixture
def window(tmp_path):
    MessageBox.messages.clear()
    cfg = load_config(str(tmp_path / "none.json"))
    cfg["record_dir"] = str(tmp_path)
    gui.save_config = lambda cfg, path=None: None           # ne pas écrire dans le dossier personnel
    win = gui.MainWindow(Radio(), cfg)
    yield win
    win.radio.close()


def test_airspy_binding(fake_lib):
    src = AirspySource(fake_lib)
    assert src.sample_rates == [2_500_000, 10_000_000] and src.sample_rate == 2_500_000
    lib = ctypes.CDLL(fake_lib)
    lib.fake_last_freq.restype = ctypes.c_uint32
    src.set_spyverter(True)
    src.set_center(7_100_000)
    assert lib.fake_last_freq() == 127_100_000 and lib.fake_last_bias() == 0     # le décalage seul n'alimente rien
    src.set_bias_tee(True); assert lib.fake_last_bias() == 1
    src.set_spyverter(False); assert lib.fake_last_bias() == 1                   # les deux réglages sont indépendants
    src.set_bias_tee(False); assert lib.fake_last_bias() == 0
    src.set_gain(15); assert lib.fake_last_gain() == 15
    src.set_gain(9, "sensitivity"); assert lib.fake_last_gain() == 109
    src.set_spyverter(False)
    with pytest.raises(Exception):
        src.set_center(7_100_000)                           # la HF sans convertisseur est refusée
    src.set_center(100_000_000)
    blocks = []
    src.start(blocks.append)
    time.sleep(0.3)
    src.stop(); src.close()
    assert blocks and blocks[0].dtype == np.complex64 and len(blocks[0]) == 65536
    spec = np.abs(np.fft.fft(blocks[0][:4096]))
    assert abs(np.argmax(spec) * 2.5e6 / 4096 - 100e3) < 1300 and abs(abs(blocks[0][10]) - 0.1) < 0.01
    assert src.dropped >= 7


def test_tuning_steps(window):
    win = window
    labels = [it[0] for it in win.step.items]
    for wanted in ("6,25 kHz", "12,5 kHz", "25 kHz", "8,33 kHz", "9 kHz", "1 Hz", "1 MHz"):
        assert wanted in labels, labels
    win.step.setCurrentIndex(labels.index("6,25 kHz"))
    win.freq.setValue(145_500_000); win.freq.stepBy(1); assert win.freq.value() == 145_506_250
    win.freq.stepBy(-3); assert win.freq.value() == 145_487_500
    win.freq.setValue(145_501_000); win.freq.stepBy(1); assert win.freq.value() == 145_506_250   # retour sur la grille
    win.freq.setValue(145_501_000); win.freq.stepBy(-1); assert win.freq.value() == 145_500_000
    win.step.setCurrentIndex(labels.index("8,33 kHz"))
    win.freq.setValue(118_000_000)
    seen = []
    for _ in range(3):
        win.freq.stepBy(1); seen.append(win.freq.value())
    assert seen == [118_008_333, 118_016_667, 118_025_000]                                        # pas de dérive
    assert gui.snap(7_103_400, 5000) == 7_105_000 and gui.snap(7_102_400, 5000) == 7_100_000

    class Wheel:                                               # molette sur le spectre ou la cascade
        def __init__(self, delta, ctrl=False): self.delta, self.ctrl, self.accepted = delta, ctrl, False
        def modifiers(self): return type("M", (), {"__and__": lambda s, other: self.ctrl})()
        def angleDelta(self): return type("P", (), {"y": lambda s: self.delta})()
        def accept(self): self.accepted = True
    win.step.setCurrentIndex(labels.index("12,5 kHz")); win.freq.setValue(145_500_000)
    ev = Wheel(120); win.plot.wheelEvent(ev); assert win.freq.value() == 145_512_500 and ev.accepted
    win.wf_plot.wheelEvent(Wheel(-240)); assert win.freq.value() == 145_487_500
    win.plot.wheelEvent(Wheel(60)); assert win.freq.value() == 145_487_500        # demi-cran : rien encore
    win.plot.wheelEvent(Wheel(60)); assert win.freq.value() == 145_500_000
    win.plot.wheelEvent(Wheel(120, ctrl=True)); assert win.freq.value() == 145_500_000   # Ctrl : zoom, pas d'accord
    assert win.cfg["step_hz"] == 12500                                                   # le dernier pas choisi est mémorisé


def test_gui_with_file(window, tmp_path):
    p = tmp_path / "RadioLab_20260101_000000Z_7100000Hz_IQ.wav"
    make_iq_file(p, seconds=2.0)
    FileDialog.path = str(p)
    win = window
    win.open_file()
    r = win.radio
    assert r.running and r.vfo_hz == 7_100_000 and win.freq.value() == 7_100_000
    time.sleep(0.4)
    win.on_timer()
    for mode in ("AM", "USB", "CW", "NFM", "LSB"):
        win.mode_buttons[mode].clicked.emit(False)
        assert r.rx.mode == mode and win.bw.value() == int(r.rx.hi - r.rx.lo)
    win.bw.setValue(1800); assert (r.rx.lo, r.rx.hi) == (-1900.0, -100.0)
    win.freq.setValue(7_120_000); assert r.vfo_hz == 7_120_000
    win.freq.setValue(9_000_000); assert win.freq.value() == int(7_100_000 + 0.48 * 250000)   # borné au fichier
    win.nb.setChecked(True); win.nr.setChecked(True); win.anf.setChecked(True); win.nr_level.setValue(24)
    assert r.rx.nb.enabled and r.rx.nr.enabled and r.rx.anf.enabled and r.rx.nr.reduction_db == 24
    win.nr_method.setCurrentIndex(win.nr_method.findData("wiener")); assert r.rx.nr.method == "wiener" and r.rx.nr.enabled
    assert [key for _, key in win.nr_method.items] == ["lsa", "rnn", "wiener", "specsub"]
    for gone in ("kalman_nr", "ekf_enable", "neural_nr", "kalman_q", "kalman_r"):      # retirés : ils dégradaient la voix (mesuré)
        assert gone not in vars(win), gone
    assert win.agc_speed.currentData() == "medium" and r.rx.agc.speed == "medium"
    win.agc_speed.setCurrentIndex(2); assert r.rx.agc.speed == "slow" and win.cfg["agc_speed"] == "slow"
    win.agc_speed.setCurrentIndex(1)
    win.update_info(); assert win.anf_info.text_ == "Aucune porteuse fixe pour l'instant"
    r.rx.anf.carriers = [1000.2, 1730.0]; win.update_info(); assert win.anf_info.text_ == "Porteuses retirées : 1000 Hz, 1730 Hz"
    win.anf.setChecked(False); win.update_info(); assert win.anf_info.text_ == ""; win.anf.setChecked(True)
    win.volume.setValue(80); win.squelch.setValue(-100); assert r.rx.volume == 0.8 and r.rx.squelch_db == -100
    win.rec_audio.setChecked(True); time.sleep(0.3); win.rec_audio.setChecked(False)
    win.rec_iq.setChecked(True); time.sleep(0.3); win.rec_iq.setChecked(False)
    assert len([f for f in os.listdir(tmp_path) if f.startswith("RadioLab_") and f.endswith(("AF.wav", "IQ.wav"))]) >= 3
    n = len(win.cfg["memories"]); win.on_mem_add(); assert len(win.cfg["memories"]) == n + 1
    win.mode_buttons["WFM"].clicked.emit(False)             # 250 kHz de bande : la FM large est acceptée
    win.on_recall(1); assert r.rx.mode == "LSB"
    time.sleep(0.2); win.on_timer()
    assert r.error is None and MessageBox.messages == []
    win.closeEvent(fakeqt.Any())
    assert not r.running


def test_gui_with_airspy(window, fake_lib):
    win = window
    win.cfg["dll_path"] = fake_lib
    win.freq.setValue(7_100_000)
    win.mode_buttons["LSB"].clicked.emit(False)
    win.toggle_airspy()
    r = win.radio
    assert MessageBox.messages == [] and r.running and r.source.kind == "airspy"
    assert r.vfo_hz == 7_100_000 and r.center_hz == 7_100_000 - 312_500 and r.source.converter_offset == 120_000_000
    assert r.rx.mode == "LSB"                               # le mode choisi avant le démarrage est appliqué
    time.sleep(0.5); win.on_timer()
    win.freq.setValue(14_200_000)                           # hors de l'écran : la fréquence centrale suit
    assert r.vfo_hz == 14_200_000 and abs(r.center_hz - 14_200_000) < 0.4 * 2.5e6
    win.gain.setValue(5)
    lib = ctypes.CDLL(fake_lib)
    lib.fake_last_freq.restype = ctypes.c_uint32
    before = lib.fake_last_freq()
    assert win.sv_ppm.isEnabled()
    win.sv_ppm.setValue(1.5)                                # +1,5 ppm sur 120 MHz = +180 Hz demandés à l'Airspy
    assert lib.fake_last_freq() - before == 180 and r.vfo_hz == 14_200_000 and win.cfg["sv_ppm"] == 1.5
    win.sv_ppm.setValue(-2.0); assert lib.fake_last_freq() - before == -240
    win.sv_ppm.setValue(0.0); assert lib.fake_last_freq() == before
    assert win.bias_tee.isChecked() and lib.fake_last_bias() == 1               # repris de l'ancienne case unique
    win.bias_tee.setChecked(False)
    assert lib.fake_last_bias() == 0 and r.source.converter_offset == 120_000_000 and r.vfo_hz == 14_200_000
    win.bias_tee.setChecked(True); assert lib.fake_last_bias() == 1
    win.rate.setCurrentIndex(1)                             # passage à 10 MS/s en marche
    assert r.sample_rate == 10_000_000 and r.running and r.vfo_hz == 14_200_000
    assert [it[1] for it in win.decim.items] == [1, 2, 4, 8, 16, 32]
    win.decim.setCurrentIndex(4)                            # 10 MS/s décimé par 16, comme dans SDR#
    assert r.sample_rate == 625_000 and r.running and r.vfo_hz == 14_200_000 and win.cfg["decimation"] == 16
    assert abs(r.center_hz - (14_200_000 - 0.125 * 625_000)) < 1 and win.span_label.text_ == "500 kHz (625 kS/s)"
    time.sleep(0.6); win._spec_next = 0.0; win.on_timer()
    assert r.error is None and r.lost_blocks == 0 and win.resolution_hz == 625_000 / 4096
    win.freq.setValue(14_600_000)                           # sortie de la bande décimée : la fréquence centrale suit
    assert r.vfo_hz == 14_600_000 and abs(r.vfo_hz - r.center_hz) < 0.4 * 625_000
    win.freq.setValue(14_200_000)
    win.rate.setCurrentIndex(0)                             # retour à 2,5 MS/s : la décimation par 16 reste permise
    assert r.source.sample_rate == 2_500_000 and r.decimation == 16 and r.sample_rate == 156_250
    win.decim.setCurrentIndex(0); assert r.sample_rate == 2_500_000 and r.decimator is None
    win.spyverter.setChecked(False)                         # sans convertisseur, 14 MHz est hors plage
    assert MessageBox.messages and "SpyVerter" in MessageBox.messages[-1][0]
    assert lib.fake_last_bias() == 1                        # décocher SpyVerter ne coupe pas le bias-tee
    assert not win.sv_ppm.isEnabled()
    MessageBox.messages.clear()
    win.freq.setValue(100_000_000); win.mode_buttons["WFM"].clicked.emit(False)
    assert r.vfo_hz == 100_000_000 and r.rx.mode == "WFM" and MessageBox.messages == []
    time.sleep(0.5); win.on_timer()
    assert r.error is None and r.lost_blocks == 0
    win.toggle_airspy(); assert not r.running
    win.toggle_airspy(); assert r.running
    win.closeEvent(fakeqt.Any())


def test_gui_scanner_lock_and_info(window, tmp_path):
    from test_fm import fm_station
    from radiolab.audio import WavWriter
    p = tmp_path / "fm_98000000Hz_IQ.wav"
    w = WavWriter(str(p), 1_000_000, iq=True); w.write(fm_station(4.0) * 5); w.close()   # station à 98,150 MHz
    FileDialog.path = str(p)
    win = window
    win.open_file()
    r = win.radio
    win.mode_buttons["WFM"].clicked.emit(False)
    win.freq.setValue(98_150_000)
    deadline = time.time() + 12
    while time.time() < deadline and win.rds_ps.text_ != "TESTFM 1":
        time.sleep(0.25)
        for _ in range(5):
            win.on_timer()
    assert win.rds_ps.text_ == "TESTFM 1" and win.stereo_label.text_ == "Stéréo", (win.rds_ps.text_, r.error)
    assert win.rds_misc.text_.startswith("F123") and win.band_label.text_ == "Radiodiffusion FM"
    assert r.audio_spectrum() is not None and r.error is None
    win.stereo.setChecked(False); time.sleep(0.3); win.update_info(); assert win.stereo_label.text_ == "Mono"
    # scanner : refusé tant que le squelch n'est pas réglé
    win.scan_range.setChecked(True)
    assert not win.scanner.active and not win.scan_range.isChecked() and "squelch" in MessageBox.messages[-1][1]
    MessageBox.messages.clear()
    win.squelch.setValue(-10)
    win.step.setCurrentIndex([it[0] for it in win.step.items].index("50 kHz"))
    win.scan_lo.setValue(97_800_000); win.scan_hi.setValue(98_400_000)
    win.scan_range.setChecked(True)
    assert win.scanner.active and len(win.scanner.channels) == 13 and r.vfo_hz == 97_800_000
    deadline = time.time() + 15
    while time.time() < deadline and not win.scanner.holding:
        time.sleep(0.05); win.on_timer()
    assert win.scanner.holding and abs(r.vfo_hz - 98_150_000) <= 100_000, r.vfo_hz      # arrêt sur la station
    assert win.freq.value() == r.vfo_hz
    win.scan_mem.setChecked(True)                           # l'autre scanner prend la main
    assert not win.scan_range.isChecked() and win.scanner.active and len(win.scanner.channels) == len(win.cfg["memories"])
    win.freq.setValue(98_000_000)                           # un accord manuel arrête le scanner
    assert not win.scanner.active and not win.scan_mem.isChecked() and r.vfo_hz == 98_000_000
    win.lock.setChecked(True)
    win.freq.setValue(98_300_000)
    assert r.vfo_hz == 98_000_000 and win.freq.value() == 98_000_000                      # verrouillée
    win.scan_range.setChecked(True); assert not win.scanner.active
    win.lock.setChecked(False); win.freq.setValue(98_300_000); assert r.vfo_hz == 98_300_000
    win.show_bands.setChecked(False)
    win.closeEvent(fakeqt.Any())


def test_gui_tools(window, tmp_path):
    import datetime, socket
    from test_digital import pocsag_bits, fm, FS as PFS
    from radiolab.audio import WavWriter
    bits = pocsag_bits(1234567, "BONJOUR DE RADIOLAB 73")
    n = int(PFS * (len(bits) / 1200 + 0.6))
    idx = ((np.arange(n) / PFS - 0.3) * 1200).astype(np.int64)
    level = np.where((idx >= 0) & (idx < len(bits)), 1.0 - 2.0 * bits[np.clip(idx, 0, len(bits) - 1)], 0.0)
    p = tmp_path / "pocsag_466000000Hz_IQ.wav"
    w = WavWriter(str(p), int(PFS), iq=True); w.write(fm(np.convolve(level, np.ones(50) / 50, "same"), dev=4.5e3) * 5); w.close()
    FileDialog.path = str(p)
    win = window
    win.pocsag.setChecked(True)                               # coché avant même d'avoir une source
    win.open_file()
    r = win.radio
    win.mode_buttons["NFM"].clicked.emit(False)
    win.freq.setValue(466_020_000)
    assert r.rx.pocsag_enabled
    deadline = time.time() + 12
    while time.time() < deadline and win.pocsag_list.count() == 0:
        time.sleep(0.2); win.update_info()
    assert win.pocsag_list.count() >= 1 and "BONJOUR DE RADIOLAB 73" in win.pocsag_list.rows[0] and "1234567" in win.pocsag_list.rows[0]
    win.on_pocsag_clear(); assert win.pocsag_list.count() == 0
    # filtres audio
    fakeqt.InputDialog.number = 1200
    win.on_notch_add(); win.bass.setValue(6)
    assert r.rx.notches == [(1200, 100)] and r.rx.bass_db == 6 and r.rx.fx.active
    win.on_notch_del(); win.bass.setValue(0); assert not r.rx.fx.active
    win.raw.setChecked(True); assert r.rx.raw_output and r.rx.fs2 == 25000.0
    win.raw.setChecked(False)
    win.audio_device.currentIndexChanged.emit(0); assert r.running and r.error is None
    # commande réseau (port libre choisi par le système pour l'essai)
    win.net_port = 0
    win.net_box.setChecked(True)
    s = socket.create_connection(("127.0.0.1", win.net.port), timeout=2); f = s.makefile("rw", newline="\n")
    f.write("f\n"); f.flush(); assert f.readline().strip() == "466020000"
    f.write("F 466050000\nM AM 0\n"); f.flush(); assert f.readline().strip() == "RPRT 0" and f.readline().strip() == "RPRT 0"
    time.sleep(0.1); win.on_timer()
    assert r.vfo_hz == 466_050_000 and win.freq.value() == 466_050_000 and r.rx.mode == "AM" and win.mode_buttons["AM"].isChecked()
    s.close(); win.net_box.setChecked(False); assert win.net is None
    # mémoires CSV
    FileDialog.save_path = str(tmp_path / "mem.csv"); win.on_mem_export()
    n_mem = len(win.cfg["memories"]); FileDialog.path = FileDialog.save_path; win.on_mem_import()
    assert len(win.cfg["memories"]) == 2 * n_mem
    # enregistrement programmé
    now = datetime.datetime.now()
    fakeqt.InputDialog.text = "%s;0.02;466020000;NFM;audio" % now.strftime("%Y-%m-%d %H:%M")
    win.on_job_add(); assert len(win.cfg["jobs"]) == 1 and win.job_list.count() == 1 and MessageBox.messages == []
    win.run_scheduler(now.replace(second=0, microsecond=0) + datetime.timedelta(seconds=0.5))
    assert r.audio_rec is not None and r.rx.mode == "NFM" and r.vfo_hz == 466_020_000
    time.sleep(0.3)
    win.run_scheduler(now.replace(second=0) + datetime.timedelta(seconds=5))
    assert r.audio_rec is None and win.cfg["jobs"] == []
    assert any(f.endswith("AF.wav") for f in os.listdir(tmp_path))
    fakeqt.InputDialog.text = "n'importe quoi"; win.on_job_add(); assert MessageBox.messages and win.cfg["jobs"] == []
    MessageBox.messages.clear()
    # journal d'activité du scanner
    win.log_hits.setChecked(True); win.squelch.setValue(-40)
    win.scan_lo.setValue(466_000_000); win.scan_hi.setValue(466_040_000)
    win.step.setCurrentIndex([it[0] for it in win.step.items].index("20 kHz"))
    win.scan_range.setChecked(True)
    deadline = time.time() + 10
    while time.time() < deadline and not any("journal" in f for f in os.listdir(tmp_path)):
        time.sleep(0.05); win.on_timer()
    log = [f for f in os.listdir(tmp_path) if "journal" in f]
    assert log and ";NFM;" in open(tmp_path / log[0], encoding="utf-8-sig").read()
    assert r.error is None and MessageBox.messages == []
    win.closeEvent(fakeqt.Any())


def test_gui_hf_digital(window, tmp_path):
    from test_hfdigi import psk_signal, add_noise, FS as HFS, OFF
    from radiolab.audio import WavWriter
    p = tmp_path / "psk_14070000Hz_IQ.wav"
    w = WavWriter(str(p), int(HFS), iq=True); w.write(add_noise(psk_signal("CQ CQ de F4TEST pse k", 31.25, 1000.0), 20) * 10); w.close()
    FileDialog.path = str(p)
    win = window
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("PSK31"))      # PSK31 choisi avant d'ouvrir la source
    win.open_file()
    r = win.radio
    win.mode_buttons["USB"].clicked.emit(False)
    assert r.rx.digi_kind == "PSK31" and r.rx.digi is not None
    signal_hz = 14_070_000 + OFF + 1000                         # là où le signal apparaît sur la cascade
    assert win.signal_to_vfo(signal_hz) == 14_070_000 + OFF
    win.freq.setValue(int(win.signal_to_vfo(signal_hz)))
    deadline = time.time() + 20
    while time.time() < deadline and "CQ CQ de F4TEST pse k" not in win.digi_out.text_:
        time.sleep(0.2); win.update_info()
    assert "CQ CQ de F4TEST pse k" in win.digi_out.text_ and "PSK" in win.digi_status.text_ and "qualité" in win.digi_status.text_
    win.digi_center.setValue(1500); assert r.rx.digi_center == 1500 and win.signal_to_vfo(signal_hz) == signal_hz - 1500
    win.mode_buttons["LSB"].clicked.emit(False); assert win.signal_to_vfo(signal_hz) == signal_hz + 1500
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("CW")); win.mode_buttons["CW"].clicked.emit(False)
    assert r.rx.digi_kind == "CW" and r.rx.digi_audio_center() == 700.0 and win.signal_to_vfo(signal_hz) is None
    win.mode_buttons["NFM"].clicked.emit(False); win.update_info()
    assert r.rx.digi is None and "USB" in win.digi_status.text_
    assert win.digi_out.text_ != ""
    win.digi_clear.click(); assert win.digi_out.text_ == "" and win._digi_buf == ""        # bouton du bandeau
    win._digi_buf = "abc"; win.digi_out.setPlainText("abc"); r.rx.digi_text.append("x")
    win.digi_clear2.click(); win.update_info()                                             # bouton de l'onglet
    assert win.digi_out.text_ == "" and len(r.rx.digi_text) == 0
    win.mode_buttons["CW"].clicked.emit(False)
    win.cw_auto_speed.setChecked(False)
    assert win.cw_wpm.isEnabled() and r.rx.cw_wpm == win.cw_wpm.value() and not r.rx.digi.auto_speed
    win.cw_wpm.setValue(25); assert r.rx.digi.wpm() == 25
    win.cw_auto_thr.setChecked(False); win.cw_thr.setValue(-70)
    assert r.rx.cw_threshold_db == -70.0 and r.rx.digi.manual_thr is not None
    win.cw_auto_speed.setChecked(True); win.cw_auto_thr.setChecked(True)
    assert r.rx.cw_wpm is None and r.rx.cw_threshold_db is None and r.rx.digi.auto_speed
    time.sleep(0.5); win.update_info()
    win.digi_kind.setCurrentIndex(0); assert r.rx.digi_kind is None
    assert r.error is None and MessageBox.messages == []
    win.closeEvent(fakeqt.Any())


def test_gui_zoom_spectrum(window, tmp_path):
    from radiolab.audio import WavWriter
    fs = 1_000_000
    n = fs * 3
    tt = np.arange(n) / fs
    iq = (0.2 * np.exp(2j * np.pi * 100_000 * tt) + 0.2 * np.exp(2j * np.pi * 100_150 * tt)).astype(np.complex64)
    p = tmp_path / "z_14000000Hz_IQ.wav"
    w = WavWriter(str(p), fs, iq=True); w.write(iq); w.close()
    FileDialog.path = str(p)
    win = window
    data = {}

    class Curve:
        def setData(self, f, d): data.update(f=f, d=d)
    win.curve = Curve()
    win.open_file()
    vb = win.plot.getViewBox()

    class View:                                                  # accès commode à la bande affichée
        def __getitem__(self, key): return list(vb.range)
        def __setitem__(self, key, value): vb.range = list(value)
    view = View()
    assert view["range"] == [14_000_000 - fs / 2, 14_000_000 + fs / 2]
    r = win.radio
    time.sleep(1.5)

    def draw():
        win._spec_next = 0.0
        win.on_timer()
    draw()
    assert len(data["f"]) == gui.WF_COLS and win.wf_range == tuple(view["range"]) and win.resolution_hz == fs / 4096
    col = int((14_100_000 - view["range"][0]) / fs * gui.WF_COLS)
    assert win.wf[0, col - 2:col + 3].max() > -20 and win.wf[0, 100] < -60
    view["range"] = [14_099_000.0, 14_101_000.0]                # zoom sur 2 kHz : la finesse suit
    draw()
    assert win.resolution_hz < 2.0 and win.wf_range == (14_099_000.0, 14_101_000.0)
    f, d = data["f"], data["d"]
    strong = d > d.max() - 20
    assert int(np.sum(np.diff(strong.astype(int)) == 1) + strong[0]) == 2          # les deux porteuses sont séparées
    assert win.wf[1].max() > -20 and win.wf.shape == (gui.WF_ROWS, gui.WF_COLS)    # l'ancienne ligne a été recalée
    # ... puis retracée depuis la mémoire fine : tracée avant le zoom (651 Hz par point), elle montre
    # maintenant les deux porteuses distantes de 150 Hz
    old = win.wf[1].copy()
    assert len(np.unique(old)) <= 4                                                # étirée : un seul pavé
    win.cascade.memory.wait()
    win._spec_next = time.perf_counter() + 60                                      # pas de nouvelle ligne : le retraçage seul
    win.on_timer()
    sharp = win.wf[1]
    strong = sharp > sharp.max() - 20
    assert int(np.sum(np.diff(strong.astype(int)) == 1) + strong[0]) == 2 and win.cascade.redrawn >= 1
    col_a, col_b = (int((f0 - 14_099_000.0) / 2000.0 * gui.WF_COLS) for f0 in (14_100_000, 14_100_150))
    assert sharp[col_a - 4:col_a + 5].max() > sharp[(col_a + col_b) // 2] + 20 and sharp[col_b - 4:col_b + 5].max() > -40
    win.wf_memory.setChecked(False); win.wf_memory.toggled.emit(False)             # mémoire coupée : plus de retraçage
    assert win.cascade.memory is None and win.cfg["wf_memory"] is False and (win.cascade.seq == -1).all()
    win.wf_memory.setChecked(True); win.wf_memory.toggled.emit(True)
    assert win.cascade.memory is not None and win.cfg["wf_memory"] is True
    win._spec_next = 0.0
    # échelle du spectre, niveaux de la cascade et curseur de zoom
    seen = {}

    class Img(fakeqt.Any):
        def setImage(self, data, autoLevels=False, levels=None): seen["levels"] = levels
    win.img = Img()
    yr = {}
    win.plot.setYRange = lambda a, b, padding=0: yr.update(lo=a, hi=b)
    win.offset_db.setValue(-20); win.range_db.setValue(90)
    assert yr == {"lo": -110.0, "hi": -20.0} and win.cfg["range_db"] == 90
    for _ in range(40): draw()
    lo, hi = seen["levels"]
    assert win.wf_auto.isChecked() and abs(hi - lo - 60) < 1e-6 and abs(lo + 5 - win._floor_db) < 1e-6
    win.contrast.setValue(100); draw(); assert abs(seen["levels"][1] - seen["levels"][0] - 20) < 1e-6
    win.contrast.setValue(50)
    win.wf_auto.setChecked(False)                               # manuel : on repart des niveaux automatiques
    assert win.wf_min.isEnabled() and abs(win.wf_min.value() - lo) <= 1.5 and win.wf_max.value() - win.wf_min.value() == 60
    win.wf_min.setValue(-120); win.wf_max.setValue(-40); draw()
    assert seen["levels"] == (-120.0, -40.0) and win.cfg["wf_min"] == -120
    win.wf_max.setValue(-130); draw(); assert seen["levels"] == (-120.0, -115.0)   # max sous le min : écart minimal garanti
    win.wf_auto.setChecked(True)
    win.freq.setValue(14_100_000)
    win.zoom.setValue(16)                                       # 16 crans : vue 4 fois plus serrée, centrée sur la fréquence
    assert view["range"] == [14_100_000 - fs / 8, 14_100_000 + fs / 8]
    win.zoom.setValue(0); assert view["range"] == [14_000_000 - fs / 2, 14_000_000 + fs / 2]
    view["range"] = [14_099_000.0, 14_101_000.0]

    # fenêtres d'analyse : spectre FI (autour de la fréquence écoutée) et spectre audio
    got = {}

    class Grab:
        def __init__(self, key): self.key = key
        def setData(self, x, y): got[self.key] = (np.asarray(x), np.asarray(y))
    win.if_curve, win.af_curve = Grab("if"), Grab("af")
    win.mode_buttons["USB"].clicked.emit(False); win.freq.setValue(14_099_000)     # porteuses à +1000 et +1150 Hz
    time.sleep(0.5)
    win.update_analysis(); assert got == {}                                        # cases décochées : aucun calcul
    win.show_if.setChecked(True); win.show_af.setChecked(True)
    assert win.cfg["show_if"] and win.cfg["show_af"]
    win.update_analysis()
    x, y = got["if"]
    assert x[0] < -4000 and x[-1] > 4000 and abs(x[np.argmax(y)] - 1075) < 120      # axe relatif à la fréquence écoutée
    x, y = got["af"]
    assert x[-1] <= 4000 and abs(x[np.argmax(y)] - 1075) < 120                      # la même chose, vue côté audio
    win.show_if.setChecked(False); win.show_af.setChecked(False)
    assert win.fft_size.currentData() is None and win.fft_size.itemText(0) == "Automatique (suit le zoom)"
    win.fft_size.setCurrentIndex(1); draw()                      # résolution imposée, comme dans SDR# : 4096 points
    assert win.resolution_hz == fs / 4096 and win.cfg["fft_size"] == 4096           # choix retenu pour la prochaine fois
    win._ticks = 4; draw()                                       # la liste indique la finesse de chaque choix au débit actuel
    assert win.fft_size.itemText(1) == "4 096 points (244 Hz)" and win.fft_size.itemText(7) == "262 144 points (3,8 Hz)"
    win.fft_size.setCurrentIndex(7); draw()
    assert win.resolution_hz == fs / 262144 and win.cfg["fft_size"] == 262144
    win.fft_size.setCurrentIndex(1); draw()
    win.fft_window.setCurrentIndex(win.fft_window.findData("Hamming")); draw()
    assert win.cfg["fft_window"] == "Hamming" and r.error is None
    win.fft_size.setCurrentIndex(0)
    assert win.cfg["fft_size"] is None
    view["range"] = [14_099_000.0, 14_101_000.0]
    win.freq.setValue(14_100_000)                                # accord au milieu de la vue : rien ne bouge
    draw(); assert view["range"] == [14_099_000.0, 14_101_000.0]
    win.freq.setValue(14_100_950); draw()                        # près du bord droit : la vue glisse à droite
    assert view["range"] == [14_099_150.0, 14_101_150.0]
    win.freq.setValue(14_103_000); draw()                        # sortie de l'écran : la vue suit, même largeur
    assert view["range"] == [14_101_200.0, 14_103_200.0]
    win.freq.setValue(14_098_000); draw()                        # vers le bas : la vue glisse à gauche
    assert view["range"] == [14_097_800.0, 14_099_800.0]
    view["range"] = [14_200_000.0, 14_202_000.0]; draw()         # vue déplacée à la main : elle n'est pas ramenée
    assert view["range"] == [14_200_000.0, 14_202_000.0]
    win.freq.setValue(14_499_900); draw()                        # fichier : l'accord est borné à 14,480 MHz, la vue suit
    assert r.vfo_hz == 14_480_000 and view["range"] == [14_478_200.0, 14_480_200.0]
    win.closeEvent(fakeqt.Any())


def test_gui_radio_options(window, tmp_path, fake_lib):
    win = window
    win.cfg["dll_path"] = fake_lib
    lib = ctypes.CDLL(fake_lib); lib.fake_last_freq.restype = ctypes.c_uint32
    win.spyverter.setChecked(False)
    win.shift_hz.setValue(-125_000_000); win.shift_on.setChecked(True)      # convertisseur HF à 125 MHz
    win.freq.setValue(7_100_000); win.mode_buttons["LSB"].clicked.emit(False)
    win.toggle_airspy()
    r = win.radio
    assert MessageBox.messages == [] and r.running and r.vfo_hz == 7_100_000
    assert lib.fake_last_freq() == round(r.center_hz) + 125_000_000
    win.shift_on.setChecked(False); assert MessageBox.messages and "Décalage" in MessageBox.messages[-1][0]   # 7 MHz hors plage sans décalage
    MessageBox.messages.clear()
    win.shift_on.setChecked(True); assert lib.fake_last_freq() == round(r.center_hz) + 125_000_000
    win.invert.setChecked(True); win.dc_fix.setChecked(True)
    assert r.invert_iq and r.remove_dc and win.cfg["invert_iq"] and win.cfg["remove_dc"]
    time.sleep(0.5)
    f, db, _ = r.spectrum_view(r.center_hz - 1.25e6, r.center_hz + 1.25e6, nfft=4096)
    assert abs(f[np.argmax(db)] - (r.center_hz - 100_000)) < 2000              # la porteuse de +100 kHz passe à -100 kHz
    win.invert.setChecked(False)
    # modes et options d'écoute
    for mode in ("DSB", "RAW", "AM"):
        win.mode_buttons[mode].clicked.emit(False); time.sleep(0.2)
        assert r.rx.mode == mode and r.error is None
    win.am_sync.setChecked(True); assert r.rx.am_sync and win.cfg["am_sync"]
    win.mode_buttons["CW"].clicked.emit(False)
    win.cw_pitch.setValue(500)
    assert r.rx.cw_pitch == 500 and (r.rx.lo, r.rx.hi) == (250.0, 750.0) and r.passband() == (r.vfo_hz - 250.0, r.vfo_hz + 250.0)
    win.bw.setValue(200); assert (r.rx.lo, r.rx.hi) == (400.0, 600.0)
    # calage sur la grille
    win.step.setCurrentIndex([it[0] for it in win.step.items].index("5 kHz"))
    win.freq.setValue(7_101_300); win.freq.stepBy(1); assert win.freq.value() == 7_105_000
    win.snap_box.setChecked(False)
    win.freq.setValue(7_101_300); win.freq.stepBy(1); assert win.freq.value() == 7_106_300
    win.plot.wheelEvent(type("W", (), {"modifiers": lambda s: type("M", (), {"__and__": lambda a, b: False})(),
                                       "angleDelta": lambda s: type("P", (), {"y": lambda q: -120})(), "accept": lambda s: None})())
    assert win.freq.value() == 7_101_300
    # groupes de mémoires
    win.cfg["memories"][:] = [{"name": "A", "hz": 7_100_000, "mode": "LSB", "group": "HF"},
                              {"name": "B", "hz": 14_200_000, "mode": "USB", "group": "HF"},
                              {"name": "C", "hz": 145_500_000, "mode": "NFM", "group": "VHF"},
                              {"name": "D", "hz": 98_000_000, "mode": "WFM"}]
    win.refresh_memories()
    assert [it[0] for it in win.mem_group.items] == ["Tous les groupes", "HF", "VHF"] and len(win.mem.rows) == 4
    win.mem_group.setCurrentIndex(2); assert win.mem.rows == ["C — 145 500 000 Hz — NFM [VHF]"]
    win.on_recall(0); assert r.vfo_hz == 145_500_000 and r.rx.mode == "NFM"
    win.mem._row = 0; win.on_mem_del()
    assert [m["name"] for m in win.cfg["memories"]] == ["A", "B", "D"] and [it[0] for it in win.mem_group.items] == ["Tous les groupes", "HF"]
    win.mem_group.setCurrentIndex(1); win.squelch.setValue(-50); win.scan_mem.setChecked(True)
    assert win.scanner.active and len(win.scanner.channels) == 2               # le scanner ne parcourt que le groupe affiché
    win.stop_scan()
    assert r.error is None and MessageBox.messages == []
    win.closeEvent(fakeqt.Any())


def test_gui_small_and_medium_additions(window, tmp_path):
    from radiolab.audio import WavWriter
    fs = 250_000
    tt = np.arange(fs * 4) / fs
    iq = (0.2 * np.exp(2j * np.pi * 21_000 * tt) + 0.2 * np.exp(2j * np.pi * -40_500 * tt)).astype(np.complex64)
    p = tmp_path / "s_7100000Hz_IQ.wav"
    w = WavWriter(str(p), fs, iq=True); w.write(iq); w.close()
    FileDialog.path = str(p)
    win = window
    win.open_file()
    r = win.radio
    win.mode_buttons["USB"].clicked.emit(False)
    assert (win.edge_lo.value(), win.edge_hi.value(), win.bw.value()) == (100, 2800, 2700)
    win.edge_lo.setValue(300); win.edge_hi.setValue(2400)             # filtre asymétrique
    assert (r.rx.lo, r.rx.hi) == (300.0, 2400.0) and win.bw.value() == 2100
    win.edge_hi.setValue(310); assert (r.rx.lo, r.rx.hi) == (300.0, 2400.0) and win.edge_hi.value() == 2400   # trop étroit : refusé
    win.bw.setValue(2000); assert (win.edge_lo.value(), win.edge_hi.value()) == (100, 2100)
    win.filter_window.setCurrentIndex(1); win.filter_order.setValue(501)
    assert r.rx.filter_window == "Blackman-Harris" and r.rx.filter_order == 501 and len(r.rx.chan.taps) == 501
    win.filter_order.setValue(0); assert r.rx.filter_order is None
    win.binaural.setChecked(True); assert r.rx.binaural and win.cfg["binaural"]
    win.binaural.setChecked(False)
    assert not win.anti_fading.isEnabled()
    win.am_sync.setChecked(True); win.anti_fading.setChecked(True)
    assert win.anti_fading.isEnabled() and r.rx.am_sync and r.rx.anti_fading
    # second récepteur
    win.freq.setValue(7_120_000)
    win.vfo2_freq.setValue(7_059_000); win.vfo2_on.setChecked(True)
    assert r.rx2 is not None and r.vfo2_hz == 7_059_000 and r.rx2.mode == "USB" and r.rx2_in_band
    win.vfo2_mode.setCurrentIndex(1); win.vfo2_split.setChecked(True); win.vfo2_volume.setValue(30)
    assert r.rx2.mode == "LSB" and r.split_ears and r.rx2.volume == 0.3
    win.on_vfo2_copy(); assert r.vfo2_hz == 7_120_000 and r.rx2.mode == "USB"
    time.sleep(0.4); win.update_info(); assert r.error is None
    win.vfo2_on.setChecked(False); assert r.rx2 is None
    # TimeShift
    win.ts_on.setChecked(True); assert r.timeshift
    time.sleep(1.3); win.update_info()
    assert win.ts_delay._hi >= 1 and "en mémoire" in win.ts_label.text_ and win.ts_label.text_.startswith("En direct")
    win.ts_delay.setValue(1); win.update_info()
    assert r.delay_s == 1.0 and win.ts_label.text_.startswith("1 s en arrière")
    win.ts_live.click(); assert r.delay_s == 0.0
    win.ts_on.setChecked(False); assert not r.timeshift and r.history_seconds() == 0 and win.ts_label.text_ == "En direct"
    # packet : choix du décodeur selon le mode
    kinds = [it[1] for it in win.digi_kind.items]
    win.digi_kind.setCurrentIndex(kinds.index("APRS1200")); win.update_info()
    assert r.rx.digi is None and "NFM" in win.digi_status.text_ and win.signal_to_vfo(7_100_000) is None
    win.mode_buttons["NFM"].clicked.emit(False); win.update_info()
    assert r.rx.digi is not None and "Trames valides" in win.digi_status.text_ and win.signal_to_vfo(7_100_000) is None
    win.digi_kind.setCurrentIndex(kinds.index("PACKET300")); win.mode_buttons["USB"].clicked.emit(False)
    assert r.rx.digi is not None and win.signal_to_vfo(7_101_700) == 7_101_700 - win.digi_center.value()
    assert r.error is None and MessageBox.messages == []
    win.closeEvent(fakeqt.Any())


def test_gui_tetra_mode(window, tmp_path):
    from test_tetra import tetra_bits, modulate, FS as TFS, OFF
    from radiolab.audio import WavWriter
    bits, _ = tetra_bits(250)
    p = tmp_path / "t_390000000Hz_IQ.wav"
    w = WavWriter(str(p), int(TFS), iq=True); w.write(modulate(bits, OFF + 150.0, 22.0) * 5); w.close()
    FileDialog.path = str(p)
    win = window
    win.open_file()
    r = win.radio
    win.mode_buttons["TETRA"].clicked.emit(False)
    win.freq.setValue(int(390_000_000 + OFF))
    assert r.rx.mode == "TETRA" and r.rx.digi is not None
    deadline = time.time() + 15
    while time.time() < deadline and "Porteuse TETRA" not in win.digi_status.text_:
        time.sleep(0.3); win.update_info()
    assert "Porteuse TETRA" in win.digi_status.text_ and "Porteuse TETRA" in win.digi_out.text_, win.digi_status.text_
    assert abs(r.rx.digi.freq_error_hz - 150) < 40
    win.mode_buttons["USB"].clicked.emit(False); win.update_info()
    assert r.rx.digi is None and r.error is None and MessageBox.messages == []
    win.closeEvent(fakeqt.Any())


def test_new_layout(window, tmp_path):
    """Refonte 0.13 : grand afficheur chiffre par chiffre, coupure du son, sections repliables."""
    win = window
    p = tmp_path / "RadioLab_20260101_000000Z_7100000Hz_IQ.wav"
    make_iq_file(p, seconds=2.0)
    FileDialog.path = str(p); win.open_file()
    r = win.radio
    assert win.receive_state.text_.startswith("Fichier I/Q |")
    win.snap_box.setChecked(False)
    start = win.freq.value()
    win.freq_digits.labels[-4].on_delta(1000)               # chiffre des kilohertz : +1 kHz
    assert win.freq.value() == start + 1000 and r.vfo_hz == start + 1000
    assert win.freq_digits.text == "%010d" % (start + 1000)
    win.on_digit(-1000); assert win.freq.value() == start
    win.lock.setChecked(True); win.on_digit(1000); assert win.freq.value() == start      # verrou respecté
    win.lock.setChecked(False)
    win.volume.setValue(60); assert r.rx.volume == 0.6
    win.mute.setChecked(True); assert r.rx.volume == 0.0 and win.cfg["volume"] == 0.6     # le réglage est conservé
    win.mute.setChecked(False); assert r.rx.volume == 0.6
    heads = win.panels.headers
    assert heads["Source"].isChecked() and heads["Radio"].isChecked() and not heads["Scanner"].isChecked()
    heads["Scanner"].setChecked(True); assert win.cfg["panels"]["Scanner"] is True
    heads["Radio"].setChecked(False); assert win.cfg["panels"]["Radio"] is False
    win.btn_side.setChecked(False); assert win.cfg["side_visible"] is False
    import json; json.dumps(win.cfg["panels"])                # l'état des sections s'enregistre dans la configuration


def test_reception_controls_are_explicit(window):
    win = window
    assert "Réglages" in win.btn_side.text_
    assert win.btn_help.text_ == "Aide"
    assert win.mute.text_ == "🔊 Son"
    assert win.receive_state.text_ == "Arrêté | LSB"
    win.mute.setChecked(True)
    assert "Muet" in win.mute.text_
    win.mute.setChecked(False)
    win.on_mode("USB")
    assert win.receive_state.text_ == "Arrêté | USB"
    MessageBox.messages.clear()
    win.btn_help.clicked.emit(False)
    assert MessageBox.messages[-1][0] == "Raccourcis clavier"
    MessageBox.messages.clear()


def test_s_units():
    assert gui.s_units(-73.0)[0] == "S9" and gui.s_units(-79.0)[0] == "S8" and gui.s_units(-121.0)[0] == "S1"
    assert gui.s_units(-53.0)[0] == "S9+20 dB" and gui.s_units(-150.0) == ("S0", 0.0)
    assert gui.s_units(-93.0, vhf=True)[0] == "S9" and gui.s_units(-13.0)[1] == 1.0
    assert 0.4 < gui.s_units(-73.0)[1] < 0.5                  # S9 un peu avant le milieu de la barre


def test_comfort(window, tmp_path):
    """0.14 : filtre à la souris, clavier, étiquettes de mémoires, crêtes et moyennage, lecteur, charge."""
    win = window
    p = tmp_path / "RadioLab_20260101_000000Z_7100000Hz_IQ.wav"
    make_iq_file(p, seconds=4.0)
    FileDialog.path = str(p); win.open_file()
    r = win.radio
    win.snap_box.setChecked(False)
    win.mode_buttons["USB"].clicked.emit(False)
    win.freq.setValue(7_110_000)
    # --- zone du filtre tirée à la souris
    lo, hi = r.passband()
    win.on_band_dragged(lo, hi + 400.0)                       # bord droit : filtre plus large
    assert abs(r.rx.hi - 3200.0) < 1 and abs(r.rx.lo - 100.0) < 1 and win.edge_hi.value() == 3200 and win.bw.value() == 3100
    win.on_band_dragged(lo + 200.0, hi + 400.0)               # bord gauche
    assert abs(r.rx.lo - 300.0) < 1 and r.vfo_hz == 7_110_000
    lo, hi = r.passband()
    win.on_band_dragged(lo + 1500.0, hi + 1500.0)             # zone entière : la fréquence suit, le filtre ne change pas
    assert r.vfo_hz == 7_111_500 and abs(r.rx.lo - 300.0) < 1 and abs(r.rx.hi - 3200.0) < 1
    win.mode_buttons["CW"].clicked.emit(False)
    lo, hi = r.passband()
    win.on_band_dragged(lo - 100.0, hi + 100.0)               # en CW la zone est centrée sur la fréquence affichée
    assert abs((r.rx.hi - r.rx.lo) - (hi - lo + 200.0)) < 1 and abs((r.rx.lo + r.rx.hi) / 2 - r.rx.cw_pitch) < 1
    win._band_set = True; win.on_band_signal(); win._band_set = False     # déplacement fait par le programme : ignoré
    # --- clavier
    win.mode_buttons["USB"].clicked.emit(False); win.step.setCurrentIndex(gui.STEP_VALUES.index(1000))
    win.freq.setValue(7_100_000)
    win.key_actions["Right"](); assert r.vfo_hz == 7_101_000
    win.key_actions["Ctrl+Left"](); assert r.vfo_hz == 7_091_000
    win.key_actions["PgUp"](); assert r.rx.mode == "WFM" or MessageBox.messages      # mode suivant (refusé si la bande est trop étroite)
    MessageBox.messages.clear()
    win.mode_buttons["USB"].clicked.emit(False)
    win.key_actions["PgDown"](); assert r.rx.mode == "LSB" and win.mode_buttons["LSB"].isChecked()
    win.key_actions["Space"](); assert win.mute.isChecked() and r.rx.volume == 0.0
    win.key_actions["Space"](); assert not win.mute.isChecked()
    win.key_actions["L"](); assert win.lock.isChecked()
    win.key_actions["L"]()
    win.key_actions["F1"](); assert MessageBox.messages[-1][0] == "Raccourcis clavier" and "Espace" in MessageBox.messages[-1][1]
    MessageBox.messages.clear()
    assert [k for k, _ in gui.SHORTCUTS] == list(win.key_actions)
    # --- étiquettes des mémoires
    win.cfg["memories"] = [{"name": "A", "hz": 7_050_000, "mode": "LSB"}, {"name": "B", "hz": 7_120_000, "mode": "LSB"},
                           {"name": "Loin", "hz": 14_000_000, "mode": "USB"}]
    assert win.visible_memories(7_000_000, 7_200_000) == [(7_050_000.0, "A"), (7_120_000.0, "B")]
    win.cfg["memories"] = [{"name": str(i), "hz": 7_000_000 + i, "mode": "LSB"} for i in range(100)]
    assert len(win.visible_memories(0, 8e6)) == gui.MEM_LABELS
    win.update_mem_labels(); win.show_mem.setChecked(False); win.update_mem_labels(); assert win.cfg["show_mem"] is False
    # --- crêtes et moyennage dans la boucle d'affichage, S-mètre, charge
    win.peak_hold.setChecked(True); win.avg_n.setValue(8)
    time.sleep(0.6)
    for _ in range(3):
        win._spec_next = 0.0; win.on_timer()
    assert win.trace.peak is not None and win.trace.avg is not None and win.cfg["avg_n"] == 8
    assert np.all(win.trace.peak >= 10 * np.log10(win.trace.avg + 1e-30) - 1e-6)
    win.peak_hold.setChecked(False); win._spec_next = 0.0; win.on_timer(); assert win.trace.peak is None
    assert win.s_text.text_.startswith("S") and "dBm" in win.smeter.text_
    assert 0.0 < r.load < 5.0
    # --- lecteur : pause, reprise, déplacement
    src = r.source
    assert abs(src.duration_s - 4.0) < 0.01 and win.is_file()
    win.key_actions["P"](); assert src.paused and win.play_pause.text_ == "▶"
    time.sleep(0.3); a = src.position(); time.sleep(0.3); assert src.position() == a       # à l'arrêt
    win.play_pos.setValue(250); time.sleep(0.05)
    assert abs(src.position() - 0.25) < 0.01                                               # déplacé pendant la pause
    win.play_pause.setChecked(False); time.sleep(0.5)
    assert not src.paused and 0.3 < src.position() < 0.5                                   # la lecture a repris de là
    win.update_player(); assert win.play_time.text_.endswith("/ 0:04") and abs(win.play_pos.value() - 1000 * src.position()) < 60
    win.play_pos.setValue(900); time.sleep(0.1); assert src.position() > 0.89


def test_calibration(window, fake_lib, tmp_path):
    win = window
    p = tmp_path / "RadioLab_20260101_000000Z_7100000Hz_IQ.wav"
    make_iq_file(p, seconds=1.0)
    FileDialog.path = str(p); win.open_file()
    win.on_calibrate()                                        # sur un fichier : refusé, avec une explication
    assert MessageBox.messages and "SpyVerter" in MessageBox.messages[-1][1]
    MessageBox.messages.clear()
    win.radio.stop()
    win.cfg["dll_path"] = fake_lib
    win.freq.setValue(7_100_000); win.toggle_airspy()
    r = win.radio
    assert r.source.kind == "airspy" and MessageBox.messages == []
    time.sleep(1.2)                                           # le faux Airspy émet une porteuse à 100 kHz du centre
    carrier = r.center_hz + 100_000
    found = r.measure_carrier(carrier + 700.0)
    assert found is not None and abs(found[0] - carrier) < 1.0 and found[1] > 40
    fakeqt.InputDialog.number = int(carrier) - 120            # « la vraie fréquence est 120 Hz plus bas » : +1 ppm
    win.on_calibrate()
    assert MessageBox.messages == [] and abs(win.sv_ppm.value() - 1.0) < 0.02 and abs(r.source.sv_ppm - 1.0) < 0.02
    fakeqt.InputDialog.number = int(carrier) + 20_000         # rien à cet endroit
    win.on_calibrate(); assert "Aucune porteuse" in MessageBox.messages[-1][1] and abs(win.sv_ppm.value() - 1.0) < 0.02
    MessageBox.messages.clear()
    fakeqt.InputDialog.number = 1000


def test_pictures_in_gui(window, tmp_path):
    """Images : les lignes du décodeur s'accumulent, une image terminée est enregistrée, une nouvelle efface l'ancienne."""
    win = window
    p = tmp_path / "RadioLab_20260101_000000Z_7100000Hz_IQ.wav"
    make_iq_file(p, seconds=1.0)
    FileDialog.path = str(p); win.open_file()
    kinds = [it[1] for it in win.digi_kind.items]
    assert {"NAVTEX", "FAX", "SSTV"} <= set(kinds)
    win.mode_buttons["USB"].clicked.emit(False)
    win.digi_kind.setCurrentIndex(kinds.index("SSTV"))
    d = win.radio.rx.digi
    assert type(d).__name__ == "SSTVDecoder" and win.signal_to_vfo(7_101_900.0) == 7_100_000.0
    win.update_info(); assert "attente" in win.digi_status.text_ and win.pic_rows == []
    d.image_id = 1
    d.rows.extend(np.full((320, 3), k, dtype=np.uint8) for k in range(20))
    win.update_info()
    assert len(win.pic_rows) == 20 and win.picture().shape == (20, 320, 3)
    d.rows.extend(np.full((320, 3), 200, dtype=np.uint8) for _ in range(4)); d.finished = 1
    win.update_info()
    saved = [f for f in os.listdir(tmp_path) if f.endswith("_SSTV.png")]
    assert len(saved) == 1 and len(win.pic_rows) == 24 and open(tmp_path / saved[0], "rb").read(4) == b"\x89PNG"
    d.image_id = 2; d.rows.append(np.zeros((320, 3), dtype=np.uint8)); win.update_info()
    assert len(win.pic_rows) == 1                                  # nouvelle image : l'ancienne a quitté l'écran
    win.digi_kind.setCurrentIndex(kinds.index("FAX"))
    d = win.radio.rx.digi
    row = np.zeros(1810, dtype=np.uint8); row[905:] = 255
    d.rows.extend(row.copy() for _ in range(10)); win.update_info()
    assert win.picture().shape == (10, 1810) and win.picture()[0, 0] == 0
    win.pic_shift.setValue(50); assert win.picture()[0, 0] == 255 and win.picture()[0, 1000] == 0     # cadrage manuel
    win.pic_clear.click(); assert win.picture() is None and win.save_picture() is None
    win.digi_kind.setCurrentIndex(kinds.index("PSK31")); win.update_info()
    assert hasattr(win.radio.rx.digi, "points")


def test_new_decoders_in_gui(window, tmp_path):
    """0.15 : WSPR, Hellschreiber et signaux horaires sont proposés et branchés."""
    win = window
    p = tmp_path / "RadioLab_20260101_000000Z_7100000Hz_IQ.wav"
    make_iq_file(p, seconds=1.0)
    FileDialog.path = str(p); win.open_file()
    kinds = [it[1] for it in win.digi_kind.items]
    win.mode_buttons["USB"].clicked.emit(False)
    for kind, cls in (("WSPR", "WSPRDecoder"), ("HELL", "HellDecoder"), ("DCF77", "DCF77Decoder"), ("ALS162", "ALS162Decoder")):
        win.digi_kind.setCurrentIndex(kinds.index(kind))
        d = win.radio.rx.digi
        assert type(d).__name__ == cls
        time.sleep(0.15); win.update_info()
        assert win.digi_status.text_ == d.status() or win.digi_status.text_.split("dans")[0] == d.status().split("dans")[0]
    assert win.signal_to_vfo(14_097_100.0) == 14_097_100.0 - 1000.0
    win.digi_kind.setCurrentIndex(kinds.index("WSPR")); assert win.signal_to_vfo(14_097_100.0) == 14_095_600.0
    win.digi_kind.setCurrentIndex(kinds.index("HELL"))
    d = win.radio.rx.digi
    d.columns.extend(np.full(14, 1.0) for _ in range(30)); d.count = 30
    win.update_info()
    assert win.picture().shape == (84, 420) and win.picture()[0, 0] == 0 and win.picture()[0, 400] == 255
    assert win.save_picture().endswith("_HELL.png")


def test_ft8_display_in_gui(window):
    """FT8 : update_info ne doit pas planter sur thr_db et doit alimenter la liste des messages."""
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 250_000.0
        center_hz = 7_074_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(250_000.0)
    r.vfo_hz = 7_074_000.0
    r.center_hz = r.vfo_hz - 30_000.0
    r.rx.set_mode("USB")
    r.rx.set_offset(30_000.0)
    kinds = [it[1] for it in win.digi_kind.items]
    win.digi_kind.setCurrentIndex(kinds.index("FT8"))
    d = r.rx.digi
    assert type(d).__name__ == "FT8Decoder"
    called = []
    d.on_timer = lambda: called.append(1)
    win._log_ft8 = lambda *a, **k: None
    win.ft8_list.verticalScrollBar = lambda: type("SB", (), {"value": lambda self: 0, "maximum": lambda self: 0})()
    win.update_info()
    assert called, "update_info doit appeler on_timer du decodeur FT8"
    r.rx.digi_text.append("CQ F1ABC JN18  +12dB\n")
    win.update_info()
    assert win.ft8_list.count() == 1
    assert "CQ F1ABC JN18" in win.digi_out.text_
    assert not r.rx.digi_text
    # la distance part de « Ma position », et suit son changement dès le message suivant
    shown = lambda: win.ft8_list.item(win.ft8_list.count() - 1).text()
    for place, expected in (("JN33ad", "[JN18 640 km]"), ("48.5, 3.0", "[JN18 0 km]"), ("", "")):
        win.my_place.setText(place); win.on_my_place()
        r.rx.digi_text.append("CQ F1ABC JN18  +12dB\n")
        win.update_info()
        assert shown().endswith(expected or "+12dB"), shown()


def test_wspr_beacons_show_distance_and_open_the_map(window, monkeypatch, tmp_path):
    """Comme en FT8 : distance depuis « Ma position », et un clic ouvre la carte du locator.  Lignes reçues par Eric le
    30 décembre 2026."""
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 250_000.0
        center_hz = 7_008_600.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(250_000.0)
    r.vfo_hz = 7_038_600.0
    r.center_hz = 7_008_600.0
    r.rx.set_mode("USB")
    r.rx.set_offset(30_000.0)
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("WSPR"))
    assert win.ft8_title.text_.startswith("Balises WSPR")
    opened = []
    monkeypatch.setattr(gui.os.path, "expanduser", lambda path: str(tmp_path))
    (tmp_path / "Desktop").mkdir()
    monkeypatch.setattr(gui.time, "time", lambda: 1798650305.0)                         # 30 décembre 2026, 17:05:05 UTC
    monkeypatch.setattr(gui.QtGui, "QDesktopServices", type("D", (), {"openUrl": staticmethod(lambda url: opened.append(url))}), raising=False)
    monkeypatch.setattr(gui.QtCore, "QUrl", lambda url: url, raising=False)
    win.ft8_list.verticalScrollBar = lambda: type("SB", (), {"value": lambda self: 0, "maximum": lambda self: 0})()
    win.my_place.setText("JN33ad"); win.on_my_place()
    r.rx.digi_text.append("17:00  -25 dB  1554.5 Hz  EA7KNK IM87 23 dBm\n")
    r.rx.digi_text.append("17:02  -25 dB  1554.2 Hz  <EA7KNK> IM87rr 23 dBm\n")
    r.rx.digi_text.append("17:04  -21 dB  1503.0 Hz  EA8/F4ABC      37 dBm\n")          # indicatif composé : pas de locator
    win.update_info()
    rows = [win.ft8_list.item(i) for i in range(win.ft8_list.count())]
    assert [row.text() for row in rows] == [
        "17:00  -25 dB  1554.5 Hz  EA7KNK IM87 23 dBm  [IM87 990 km]",
        "17:02  -25 dB  1554.2 Hz  <EA7KNK> IM87rr 23 dBm  [IM87RR 943 km]",
        "17:04  -21 dB  1503.0 Hz  EA8/F4ABC      37 dBm"]
    for row in rows:
        win.on_ft8_locator_click(row)
    assert len(opened) == 2 and "Grid=IM87&" in opened[0] and "Grid=IM87RR&" in opened[1]
    assert "EA7KNK IM87 23 dBm" in win.digi_out.text_
    win.update_info()                                                                   # rien de nouveau : rien n'est écrit deux fois
    assert [f.name for f in (tmp_path / "Desktop").iterdir()] == ["WSPR_20261230.log"]
    assert (tmp_path / "Desktop" / "WSPR_20261230.log").read_text(encoding="utf-8").splitlines() == [
        "2026-12-30 17:00  7.0386 MHz  WSPR  -25 dB  1554.5 Hz  EA7KNK IM87 23 dBm  [IM87 990 km]",
        "2026-12-30 17:02  7.0386 MHz  WSPR  -25 dB  1554.2 Hz  <EA7KNK> IM87rr 23 dBm  [IM87RR 943 km]",
        "2026-12-30 17:04  7.0386 MHz  WSPR  -21 dB  1503.0 Hz  EA8/F4ABC      37 dBm"]


def test_wspr_log_uses_the_day_and_the_frequency_of_the_period():
    """La ligne arrive après la période : minuit ou un changement de bande ont pu passer entre-temps."""
    midnight = 1798675200.0                                                             # 31 décembre 2026, 00:00 UTC
    line = "23:58  -17 dB  1542.1 Hz  IU0OQM JN62 37 dBm"
    tuned = [(midnight - 3600, 7_038_600.0), (midnight - 3, 3_568_600.0)]               # passé sur 80 m trois secondes avant la fin
    day, entry = gui.wspr_log_entry(line, "  [JN62 572 km]", midnight + 12, tuned)
    assert day == "20261230"
    assert entry == "2026-12-30 23:58  7.0386 MHz  WSPR  -17 dB  1542.1 Hz  IU0OQM JN62 37 dBm  [JN62 572 km]\n"
    day, entry = gui.wspr_log_entry(line.replace("23:58", "00:00"), "", midnight + 130, tuned)
    assert day == "20261231" and entry.startswith("2026-12-31 00:00  3.5686 MHz  WSPR  -17 dB")


def test_js8_mode_info_in_gui(window):
    win = window
    kinds = [it[1] for it in win.digi_kind.items]
    win.digi_kind.setCurrentIndex(kinds.index("JS8FAST"))
    win.digi_center.setValue(1600)
    text = win.digi_mode_info.text_
    assert "JS8 Fast" in text and "100 ms/symbole" in text and "10 baud" in text
    assert "Costas modifié" in text and "centre audio 1600 Hz" in text
    win.digi_kind.setCurrentIndex(kinds.index("RTTY45"))
    assert win.digi_mode_info.text_ == ""


def test_pyphantom_js8_mode_info():
    from pyphantom.gui.main_window import MainWindow as PyPhantomWindow
    win = PyPhantomWindow()
    try:
        kinds = [win.digi_kind_combo.itemData(i) for i in range(win.digi_kind_combo.count())]
        win.digi_kind_combo.setCurrentIndex(kinds.index("JS8FAST"))
        win.digi_center.setValue(1600)
        text = win.digi_mode_info.text_
        assert "JS8 Fast" in text and "100 ms/symbole" in text and "centre audio 1600 Hz" in text
        win.digi_kind_combo.setCurrentIndex(kinds.index("RTTY45"))
        assert win.digi_mode_info.text_ == ""
    finally:
        win.audio.close()
        win.worker.stop()


def test_avions_navires_in_gui(window):
    """AIS et ACARS passent par le menu des décodeurs, l'ADS-B reçoit tous les blocs I/Q,
    « RR73 » n'est pas pris pour un locator, et les périodes FT8 sont séparées."""
    from radiolab import gui
    assert gui.find_locator("K1ABC F1ABC RR73  -05dB  1000Hz") is None
    assert gui.find_locator("CQ F1ABC JN18  -05dB  1000Hz") == "JN18"
    assert gui.find_locator("CQ DL1XYZ") is None and gui.find_locator("<PA3XYZ> G4ABC IO91NP") == "IO91NP"
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 250_000.0
        center_hz = 161_945_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(250_000.0)
    r.vfo_hz = 161_975_000.0
    r.center_hz = r.vfo_hz - 30_000.0
    r.rx.set_offset(30_000.0)
    kinds = [it[1] for it in win.digi_kind.items]
    assert {"AIS", "ACARS"} <= set(kinds)
    labels = dict((it[1], it[0]) for it in win.digi_kind.items)
    assert "ébauche" not in labels["JS8"] and "ébauche" not in labels["OLIVIA"]
    assert "ébauche" not in labels["CONTESTIA"]
    assert "ébauche" not in labels["JT65"]

    r.rx.set_mode("NFM")
    win.ais_on.setChecked(True)                               # la case AIS est un raccourci vers le menu
    assert win.digi_kind.currentData() == "AIS" and type(r.rx.digi).__name__ == "AISDecoder"
    r.rx.digi.vessels[227006760] = {"mmsi": 227006760, "lat": 49.4421, "lon": 0.1073}
    r.rx.digi_text.append("AIS  1  MMSI 227006760  49.4421°N 0.1073°E  12.3 nd\n")
    win.update_info()
    assert win.ais_list.count() == 1 and "227006760" in win.digi_out.text_
    win.ais_on.setChecked(False)
    assert win.digi_kind.currentData() is None and r.rx.digi is None

    r.rx.set_mode("AM")
    win.acars_on.setChecked(True)
    assert win.digi_kind.currentData() == "ACARS" and type(r.rx.digi).__name__ == "ACARSDecoder"
    r.rx.digi_text.append("ACARS  F-GKXA  étiquette H1  bloc 3  TEST\n")
    win.update_info()
    assert win.acars_list.count() == 1
    win.acars_on.setChecked(False)

    r.rx.set_mode("USB")
    win.digi_kind.setCurrentIndex(kinds.index("HFDL"))        # HFDL : dans le menu, en bande latérale supérieure
    assert "en USB" in labels["HFDL"] and type(r.rx.digi).__name__ == "HFDLDecoder"
    r.rx.digi_text.append("HFDL  avion 3944E8 → Shannon (Irlande)  compte rendu de performances  vol AFR066\n")
    win.update_info()
    assert "vol AFR066" in win.digi_out.text_ and "HFDL" in win.digi_title.text_
    win.digi_kind.setCurrentIndex(kinds.index("FT8"))
    win._log_ft8 = lambda *a, **k: None
    win.ft8_list.verticalScrollBar = lambda: type("SB", (), {"value": lambda self: 0, "maximum": lambda self: 0})()
    r.rx.digi_text.append("K1ABC F1ABC RR73  -05dB  1000Hz\n──────── période suivante ────────\nCQ F1ABC JN18  -05dB  1000Hz\n")
    win.update_info()
    assert win.ft8_list.count() == 3
    win.digi_kind.setCurrentIndex(kinds.index(None))

    win.adsb_on.setChecked(True)                              # ADS-B : le décodeur est branché sur les blocs I/Q de la radio
    assert win.adsb is not None and r.iq_tap == win.adsb.feed
    win.adsb._out.append({"df": 17, "icao": "4840D6", "df_name": "ADS-B Extended Squitter", "callsign": "KLM1023"})
    win.adsb._out.append({"df": 11, "icao": "4840D6", "df_name": "All-Call Reply"})       # rien à afficher
    for msg in win.adsb.take():                               # ce que fait l'horloge de l'interface à chaque tic
        win._show_adsb(msg)
    assert win.adsb_list.count() == 1 and "KLM1023" in win.adsb_list.rows[0]
    win.adsb_on.setChecked(False)
    assert win.adsb is None and r.iq_tap is None


def test_compteurs_in_gui(window):
    """Volet « Compteurs » : seules les trames de MON compteur arrivent dans le tableau ; le lecteur
    suit le débit et la fréquence centrale ; rien sans identité de compteur."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import make_wmbus_demo as demo
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 2_500_000.0
        sample_rates = [2_500_000.0]
        center_hz = 868_950_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    win.meter_on.setChecked(True)                             # réception arrêtée : rien à lire
    assert win.meter is None and "Démarrer" in win.meter_status.text_
    win.meter_on.setChecked(False)
    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(2_500_000.0)
    r.center_hz = r.vfo_hz = 868_950_000.0
    win.meter_on.setChecked(True)                             # pas d'identité : pas de lecteur
    assert win.meter is None and r.iq_taps == [] and "Indiquer" in win.meter_status.text_
    win.meter_on.setChecked(False)
    win.meter_id.setText("pas un compteur")
    win.meter_on.setChecked(True)
    assert win.meter is None and "non reconnue" in win.meter_status.text_
    win.meter_on.setChecked(False)

    win.meter_id.setText("K24MB 004711")
    win.meter_on.setChecked(True)
    assert win.meter is not None and r.iq_taps == [win.meter.feed] and r.iq_tap is None
    assert "K24MB 004711" in win.meter_title.text_ and win.cfg["meter_id"] == "K24MB 004711"
    sig = demo.capture(2)                                     # 8 salves : 2 de mon compteur, 6 d'autres émetteurs fictifs
    for i in range(0, len(sig), 65536):
        for tap in r.iq_taps:
            tap(sig[i:i + 65536])
    r.iq_taps[0](np.zeros(65536, dtype=np.complex64))
    win.meter.decoder.wait()
    win._ticks = 10
    win.update_meters()
    assert len(win.meter_rows) == 2 and all(row["label"] == "K24MB 004711" for row in win.meter_rows)
    assert "2 trame(s) de mon compteur" in win.meter_status.text_ and "6 d'autres émetteurs ignorée(s)" in win.meter_status.text_
    cells = gui.meter_cells(win.meter_rows[0])
    assert len(cells) == len(gui.METER_COLUMNS) and cells[1] == "T1" and cells[4] == "K24MB 004711"
    assert cells[2] == "-12 dBFS" and cells[5] == "—" and "wmbusmeters" in cells[6]
    detail = gui.meter_detail(win.meter_rows[0])
    assert "1844304C67486E41B405A2" in detail and "Commande : wmbusmeters --format=json" in detail and "izarv2 416e4867 NOKEY" in detail   # trame Diehl -> pilote izarv2 forcé
    shown = repr(win.meter_rows) + win.meter_status.text_ + detail
    assert "12345678" not in shown and "87654321" not in shown and "C19XA" not in shown      # rien des autres émetteurs
    win.on_meter_select(); win.on_meter_copy("hex"); win.on_meter_copy("command")
    clear = dict(win.meter_rows[0], index_m3=64.123, source="RadioLab", content="clair")
    assert gui.meter_cells(clear)[5:] == ["64,123 m³", "en clair"]
    assert gui.meter_cells(dict(clear, source="wmbusmeters", content="propriétaire"))[6] == "lu par wmbusmeters"
    assert gui.meter_cells(dict(clear, index_m3=None, content="chiffré"))[5:] == ["—", "chiffrée : arrêt"]

    first = win.meter
    r.center_hz = 867_000_000.0                               # récepteur accordé ailleurs : 868,95 MHz hors bande
    win.update_meters()
    assert win.meter is None and r.iq_taps == [] and "n'est pas dans la bande" in win.meter_status.text_
    r.center_hz = 868_625_000.0                               # de nouveau dans la bande : le lecteur repart
    win.update_meters()
    assert win.meter is not None and win.meter is not first and r.iq_taps == [win.meter.feed]
    assert win.meter.decoder.offset_hz == 325_000.0
    win.on_meter_tune()
    assert win.freq.value() == 868_950_000
    win.on_meter_clear()
    assert win.meter_rows == []
    win.meter_on.setChecked(False)
    assert win.meter is None and r.iq_taps == []


def test_trouver_mon_compteur_in_gui(window):
    """Numéro inconnu : la recherche propose l'émetteur le plus fort, sans jamais montrer les autres,
    et l'utilisateur confirme avant que l'identité soit retenue."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import make_wmbus_demo as demo
    from radiolab.dsp import wmbus as w
    win = window
    r = win.radio

    def scene(levels, repeats=4):
        rng = np.random.default_rng(5)
        parts = [np.zeros(5000, dtype=np.complex64)]
        for _ in range(repeats):
            for (mode, frame, _, offset), amplitude in zip(demo.frames(), levels):
                chips = w.chips_t1(frame) if mode == "T1" else w.chips_c1(frame, mode[-1])
                parts.append(w.modulate(chips, 2_500_000, offset_hz=offset, amplitude=amplitude, tail=0.002))
        sig = np.concatenate(parts)
        return (sig + (rng.normal(size=len(sig)) + 1j * rng.normal(size=len(sig))) * 0.004).astype(np.complex64)

    def play(sig):
        for i in range(0, len(sig), 65536):
            for tap in list(r.iq_taps):
                tap(sig[i:i + 65536])
        r.iq_taps[0](np.zeros(65536, dtype=np.complex64))
        win.finder.decoder.wait()
        win._ticks = 10
        win.update_finder()

    class DummySource:
        kind = "file"
        sample_rate = 2_500_000.0
        sample_rates = [2_500_000.0]
        center_hz = 868_950_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    win.meter_find.setChecked(True)                           # réception arrêtée : la recherche ne part pas
    assert win.finder is None and not win.meter_find.isChecked() and "Démarrer" in win.meter_status.text_
    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(2_500_000.0)
    r.center_hz = r.vfo_hz = 868_950_000.0
    r.running = True
    assert not win.meter_use.isEnabled()

    win.meter_find.setChecked(True)                           # personne ne se détache : rien n'est proposé
    assert win.finder is not None and r.iq_taps == [win.finder.feed] and "antenne contre" in win.meter_status.text_
    win.finder.listen_s = 0.03                                # essai : 30 ms d'écoute au lieu de 90 s
    play(scene((0.25, 0.06, 0.12, 0.10)))
    assert win.finder is not None and win._found is None and not win.meter_use.isEnabled()
    assert "presque aussi fort" in win.meter_status.text_
    for hidden in ("K24MB", "416e4867", "C19XA", "12345678", "87654321"):
        assert hidden not in win.meter_status.text_
    win._finder_end = 0.0                                     # délai dépassé : la recherche s'arrête d'elle-même
    win.update_finder()
    assert win.finder is None and not win.meter_find.isChecked() and r.iq_taps == [] and "Recherche arrêtée après" in win.meter_status.text_

    win.meter_id.setText("12345678")                          # une identité déjà saisie, qui n'est pas la bonne
    win.meter_find.setChecked(True)
    win.finder.listen_s = 0.03
    play(scene((0.5, 0.05, 0.03, 0.04)))                      # mon compteur, 20 dB au-dessus des autres
    assert win.finder is None and not win.meter_find.isChecked() and r.iq_taps == []
    assert win._found["identity"] == "K24MB 004711" and win.meter_use.isEnabled()
    text = win.meter_status.text_
    assert "Émetteur le plus fort : K24MB 004711" in text and "proposition" in text and "PAS l'identité saisie (12345678)" in text
    assert "C19XA" not in text and "87654321" not in text
    assert win.meter_id.text() == "12345678" and "meter_id" not in win.cfg     # rien n'est retenu sans confirmation
    win.on_meter_use()
    assert win.meter_id.text() == "K24MB 004711" and not win.meter_use.isEnabled() and win._found is None
    assert "Identité retenue : K24MB 004711" in win.meter_status.text_ and "éloignant l'antenne" in win.meter_status.text_

    win.meter_on.setChecked(True)                             # la lecture utilise l'identité confirmée
    assert win.meter is not None and win.meter.meter.name == "K24MB 004711" and win.cfg["meter_id"] == "K24MB 004711"
    win.meter_find.setChecked(True)                           # recherche et lecture ne tournent pas ensemble
    assert win.finder is not None and win.meter is None and not win.meter_on.isChecked() and r.iq_taps == [win.finder.feed]
    r.center_hz = 868_625_000.0                               # fréquence modifiée pendant la recherche : arrêt
    win.update_finder()
    assert win.finder is None and "fréquence centrale ont changé" in win.meter_status.text_
    win.meter_find.setChecked(True)
    win.meter_on.setChecked(True)
    assert win.finder is None and not win.meter_find.isChecked() and win.meter is not None
    win.meter_on.setChecked(False)
    r.center_hz = 867_000_000.0                               # 868,95 MHz hors bande : refus clair
    win.meter_find.setChecked(True)
    assert win.finder is None and not win.meter_find.isChecked() and "n'est pas dans la bande" in win.meter_status.text_
    r.running = False


def test_ebauches_et_decodeur_arrete_in_gui(window):
    """Les modes pas encore décodés sont étiquetés « ébauche » et n'affichent rien d'inventé ;
    un décodeur arrêté (erreur) le dit dans la ligne d'état au lieu de « Passer en USB »."""
    from radiolab import gui
    from radiolab.dsp.hfdigi import DRAFTS, DraftDecoder
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 250_000.0
        center_hz = 145_000_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(250_000.0)
    r.center_hz = r.vfo_hz = 145_000_000.0
    labels = dict((it[1], it[0]) for it in win.digi_kind.items)
    for kind in ("DSTAR", "C4FM", "DMR", "FLEX", "GOLAY"):
        assert kind in DRAFTS and "ébauche" in labels[kind], kind
    for kind in ("RTTY45", "PSK31", "CW", "APRS1200", "AIS", "ACARS", "HFDL", "NAVTEX", "FT8", "FT4", "JS8", "JS8FAST", "JS8TURBO", "JS8SLOW", "JS8ULTRA", "JT65", "WSPR", "ALS162", "OLIVIA", "CONTESTIA", "M17", "METEO433", "SONDE", "VDL2"):
        assert "ébauche" not in labels[kind], kind
    assert set(gui.DRAFTS) == set(DRAFTS) and {"VDL2", "LORA", "ADSB978"} <= set(win.mode_buttons)

    rng = np.random.default_rng(6)
    noise = lambda: (0.2 * (rng.standard_normal(32768) + 1j * rng.standard_normal(32768))).astype(np.complex64)
    r.rx.set_mode("NFM")
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("DMR"))
    assert isinstance(r.rx.digi, DraftDecoder)
    for _ in range(12):                                       # du bruit fort : autrefois « DMR TS2: DDDDD »
        r.rx.process(noise())
    shown = "".join(r.rx.digi_text)                           # (update_info vide cette file vers la fenêtre de texte)
    assert "TS" not in shown and "détect" not in shown and shown.count("ébauche") == 1 and shown.count("\n") == 1
    win.update_info()
    assert "ébauche" in win.digi_status.text_ and "DMR" in win.digi_status.text_

    class Broken:
        history, thr_db = (), None
        def process(self, x): raise RuntimeError("panne d'essai")

    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("APRS1200"))
    assert type(r.rx.digi).__name__ == "AFSKDecoder"
    win.update_info()
    assert win.digi_status.text_ == "Trames valides : 0"
    r.rx.digi = Broken()
    audio = r.rx.process(noise())
    assert len(audio) > 0 and r.rx.digi is None
    win.update_info()
    assert "arrêté" in win.digi_status.text_ and "panne d'essai" in win.digi_status.text_ and "Le son continue" in win.digi_status.text_
    r.rx.set_mode("USB")                                      # mauvais mode pour l'APRS : le conseil habituel revient
    win.update_info()
    assert win.digi_status.text_ == "Passer en NFM"


def test_olivia_format_in_gui(window):
    """Le format Olivia / Contestia choisi arrive au décodeur ; « automatique » cherche les formats usuels."""
    from radiolab.dsp.olivia import FORMATS, USUAL
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 250_000.0
        center_hz = 14_072_500.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(250_000.0)
    r.center_hz = r.vfo_hz = 14_072_500.0
    r.rx.set_mode("USB")
    formats = [it[1] for it in win.digi_format.items]
    assert formats == ["auto"] + list(FORMATS)
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("OLIVIA"))
    assert win.digi_center.value() == 1500 and [k.name for k in r.rx.digi.seekers] == list(USUAL)
    win.update_info()
    assert win.digi_status.text_ == "Olivia format automatique : recherche"
    win.digi_format.setCurrentIndex(formats.index("8/250"))
    assert r.rx.digi.status() == "Olivia 8/250 : recherche"
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("CONTESTIA"))
    assert r.rx.digi.status() == "Contestia 8/250 : recherche"


def test_ais_acars_multicanal_in_gui(window):
    """AIS ou ACARS choisi : tous les canaux connus de la bande reçue sont écoutés à la fois, quel que soit le mode."""
    import test_channels as tc
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 250_000.0
        sample_rates = [250_000.0]
        center_hz = 162_000_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(250_000.0)
    r.center_hz = 162_000_000.0
    r.vfo_hz = 161_975_000.0
    r.rx.set_offset(-25_000.0)
    labels = dict((it[1], it[0]) for it in win.digi_kind.items)
    assert "deux canaux à la fois" in labels["AIS"] and "tous les canaux" in labels["ACARS"]
    win._bank_sync()
    assert win.bank is None and r.iq_taps == []               # aucun décodeur choisi : pas de banc

    r.rx.set_mode("USB")                                      # même en USB : le banc ne dépend pas du mode
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("AIS"))
    win._bank_sync()
    bank = win.bank
    assert bank is not None and r.rx.digi is bank and r.iq_taps == [bank.feed]
    assert [c.label for c in bank.channels] == ["A", "B"]
    x = tc.ais_scene(250_000.0, 162.000e6, ships=6, seed=7)
    for i in range(0, len(x), 32768):
        for tap in r.iq_taps:
            tap(x[i:i + 32768])
        r.rx.process(x[i:i + 32768])
    bank.wait()
    win.update_info()
    assert len(bank.vessels) == 6 and "AIS sur 2 canaux à la fois" in win.digi_status.text_ and "6 navire(s)" in win.digi_status.text_ and win.digi_title.text_ == "Décodeur AIS"
    rows = [str(row) for row in win.ais_list.rows]
    assert len(rows) == 6 and sum("[A]" in row for row in rows) == 3 and sum("[B]" in row for row in rows) == 3
    win._bank_sync()
    assert win.bank is bank                                   # rien n'a changé : le banc reste en service

    r.center_hz = 162_010_000.0                               # le centre a bougé : nouveau banc
    win._bank_sync()
    assert win.bank is not bank and win.bank is not None and r.rx.digi is win.bank and r.iq_taps == [win.bank.feed]
    r.center_hz = 145_000_000.0                               # plus aucun canal AIS dans la bande : écoute de la fréquence affichée
    r.rx.set_mode("NFM")
    win._bank_sync()
    assert win.bank is None and r.iq_taps == [] and type(r.rx.digi).__name__ == "AISDecoder" and r.rx.external_digi is None

    r.center_hz = 131_700_000.0
    r.vfo_hz = 131_725_000.0
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("ACARS"))
    win._bank_sync()
    assert win.bank is not None and win.bank.kind == "ACARS" and r.rx.digi is win.bank
    assert [c.label for c in win.bank.channels] == ["131,725"] or "131,725" in [c.label for c in win.bank.channels]
    r.vfo_hz = 131_650_000.0                                  # fréquence affichée hors liste : écoutée en plus
    win._bank_sync()
    assert "131,650" in [c.label for c in win.bank.channels]

    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("RTTY45"))
    r.rx.set_mode("USB")
    win._bank_sync()                                          # autre décodeur : le banc s'arrête, le récepteur reprend la main
    assert win.bank is None and r.iq_taps == [] and r.rx.external_digi is None and type(r.rx.digi).__name__ != "ChannelBank"
    assert r.rx.digi is not None


def test_capteurs_meteo_433_in_gui(window, tmp_path, monkeypatch):
    """Capteurs météo : toute la bande autour de 433,92 MHz est écoutée, quels que soient le mode et la fréquence affichée."""
    import test_sensors433 as ts
    monkeypatch.setattr(gui.os.path, "expanduser", lambda path: str(tmp_path))
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = ts.FS
        sample_rates = [ts.FS]
        center_hz = 433_500_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(ts.FS)
    r.center_hz = r.vfo_hz = 868_000_000.0                    # loin de 433,92 MHz : l'état dit où s'accorder
    r.rx.set_mode("NFM")
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("METEO433"))
    win._bank_sync()
    win.update_info()
    assert win.bank is None and r.iq_taps == [] and "accorder vers 433,900 MHz" in win.digi_status.text_

    r.center_hz, r.vfo_hz = 433_500_000.0, 433_300_000.0
    win._bank_sync()
    bank = win.bank
    assert bank is not None and r.rx.digi is bank and r.iq_taps == [bank.feed]
    z = ts.signal([(0.3, ts.wh2(), 20e3, 0.2)], 0.8)
    for i in range(0, len(z), 32768):
        for tap in r.iq_taps:
            tap(z[i:i + 32768])
        r.rx.process(z[i:i + 32768])
        bank.wait()
    win.update_info()
    assert "Fine Offset n° 151 : -3,4 °C, 62 % d'humidité" in win._digi_buf and win.digi_status.text_ == "1 capteur(s), 1 mesure(s)"
    # tableau : une ligne par capteur, et le titre reste court (il élargissait toute la fenêtre)
    assert win.digi_title.text_ == "Décodeur METEO433" and win.digi_clear.text_ == "Effacer le tableau"
    assert [row[0][0] for row in win._sensor_shown] == ["Fine Offset"] and win._sensor_shown[0][0][3] == "-3,4 °C"
    # journal : un fichier par jour, pour un tableur
    path = win.sensor_log_path
    assert path and os.path.dirname(path) == str(tmp_path) and os.path.basename(path).startswith("Capteurs433_") and path.endswith(".csv")
    text = open(path, encoding="utf-8").read()
    assert text.startswith("\ufeffDate;Heure;Modèle;") and text.count("\n") == 2 and ";Fine Offset;151;;-3,4;62;" in text
    # fichier ouvert dans un tableur : les lignes attendent, rien n'est écrit ailleurs
    bank.journal.append(dict(bank.messages[-1], temperature=-3.0))
    real = open
    monkeypatch.setattr(gui, "open", lambda *a, **k: (_ for _ in ()).throw(PermissionError("verrouillé")), raising=False)
    win._sensor_journal(now=True)
    assert len(win._sensor_pending) == 1 and real(path, encoding="utf-8").read() == text
    monkeypatch.setattr(gui, "open", real, raising=False)
    win._sensor_journal(now=True)
    assert win._sensor_pending == {} and real(path, encoding="utf-8").read().count("\n") == 3
    # un peu plus bas en fréquence : le tableau continue ; « Effacer » le vide
    r.center_hz = 433_600_000.0
    win._bank_sync()
    assert win.bank is not bank and len(win.bank.sensors) == 1
    win.on_digi_clear()
    assert win.bank.sensors == {} and win._sensor_shown == [] and win.bank.count == 0
    win.digi_kind.setCurrentIndex(0)
    win._bank_sync()
    assert win.bank is None and r.iq_taps == [] and win.digi_clear.text_ == "Effacer le texte"


def test_noise_panel(window, tmp_path):
    """Panneau anti-bruit : valeur à côté des curseurs, état des filtres, et réglages gardés au changement de mode."""
    win = window
    assert win.nb_thr.value_label.text() == "x 4,0" and win.nr_level.value_label.text() == "18 dB"
    win.nr_method.setCurrentIndex(win.nr_method.findData("rnn"))
    win.nb_thr.setValue(55); win.nr_level.setValue(12)
    assert win.nb_thr.value_label.text() == "x 5,5" and win.nr_level.value_label.text() == "12 dB"
    assert "Anti-bruit" in win.panels.headers and "Tonalité (voix et morse)" in win.panels.headers
    path = tmp_path / "RadioLab_20260101_000000Z_7100000Hz_IQ.wav"
    make_iq_file(path, seconds=1.0)
    FileDialog.path = str(path)
    win.open_file()
    rx = win.radio.rx
    win.on_mode("LSB")
    win.nr.setChecked(True)
    assert rx.neural is not None and rx.neural.reduction_db == 12 and (win.cfg["nr_method"], win.cfg["nr_level"]) == ("rnn", 12)
    win.on_mode("CW")
    assert rx.neural is None and rx.nr.enabled                    # le réseau effacerait le morse
    win.on_mode("LSB")
    win.nr.setChecked(False)
    win.deep_notch_on.setChecked(True); win.contour_on.setChecked(True); win.bursts.setChecked(True)
    for mode in ("USB", "AM"):
        win.on_mode(mode)
        assert rx.deep_notch.enabled and rx.contour.enabled and rx.bursts_enabled, mode
    win.am_sync.setChecked(True); win.anti_fading.setChecked(True)
    win.clean_side.setChecked(True)                               # l'un garde le côté le plus fort, l'autre le plus propre
    assert rx.clean_side and not win.anti_fading.isChecked() and win.cfg["clean_side"] and win.cfg["bursts"]
    win.anti_fading.setChecked(True)
    assert not win.clean_side.isChecked() and not rx.clean_side
    win.clean_side.setChecked(True)
    rx.sync_locked, rx.clean.excess_db = True, 9.0
    assert win._noise_status(rx)[1] == "Parasite au-dessus de la porteuse (9 dB de plus)"
    rx.sync_locked = False
    assert "Porteuse introuvable" in win._noise_status(rx)[1]
    win.on_mode("USB")
    assert win._noise_status(rx)[1] == "Ne sert qu'en AM"
    if rx.bursts.enabled:
        rx.bursts.share = 0.16
        assert win._noise_status(rx)[0] == "Bouffées : 16 % du temps effacé"
        rx.bursts.crowded = True
        assert "En veille" in win._noise_status(rx)[0]
    win.on_mode("NFM")
    assert win._noise_status(rx)[0] == "Sans effet dans ce mode"


def test_cascade_notches_and_filter_reset(window, tmp_path):
    """Maj + clic pose un notch et le mémorise ; « Remise à zéro » coupe tous les filtres sauf ceux-là."""
    win = window
    path = tmp_path / "RadioLab_20260101_000000Z_7100000Hz_IQ.wav"
    make_iq_file(path, seconds=1.0)
    FileDialog.path = str(path)
    win.open_file()
    win.on_mode("USB")
    win.on_rf_notch(7_101_500, 50)
    assert len(win.cfg["rf_notches"]) == 1 and len(win.notch_marks) == 2 and "1 notch (kHz) : 7101" in win.rf_notch_info.text()
    win.rf_notch_width.setValue(200)
    win.on_rf_notch(7_102_200, 50)
    assert [w for _, w in win.cfg["rf_notches"]] == [100.0, 200.0] and "2 notchs" in win.rf_notch_info.text()
    rx = win.radio.rx
    for box in (win.nb, win.nr, win.anf, win.anf_keyed, win.deep_notch_on, win.contour_on):
        box.setChecked(True)
    win.agc_quiet.setValue(0); win.bw.setValue(1500)
    assert rx.anf.keyed and rx.agc_quiet_db == 0 and win.agc_quiet.value_label.text() == "aucun"
    win.on_filters_reset()
    assert not any((rx.nb.enabled, rx.nr.enabled, rx.anf.enabled, rx.anf.keyed, rx.deep_notch.enabled, rx.contour.enabled))
    assert rx.agc_quiet_db == 10 and (rx.lo, rx.hi) == (100.0, 2800.0) and len(win.radio.notches) == 2
    win.on_rf_notch_clear()
    assert win.cfg["rf_notches"] == [] and win.notch_marks == [] and win.rf_notch_info.text() == "" and not rx.rf_notches


def test_diagnostic_button_writes_a_report(window, tmp_path, monkeypatch):
    """Bouton « Diagnostic de lenteur » : un fichier de durées et de noms de fonctions, rien de ce qui est reçu."""
    monkeypatch.setattr(gui.os.path, "expanduser", lambda path: str(tmp_path))
    monkeypatch.setattr(gui, "Sampler", lambda seconds: gui.pace_sampler(0.2))
    win = window
    win.on_diagnostic()
    assert win._diag is None                                      # rien à mesurer sans réception

    class DummySource:
        kind = "airspy"
        sample_rate = 2_500_000.0
        sample_rates = [2_500_000]
        center_hz = 433_900_000.0
        dropped = 0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass
    win.radio.source, win.radio.rx = DummySource(), win.radio.rx or Receiver(625_000.0)
    win._digi_buf = "texte reçu : secret"
    win.on_diagnostic()
    assert win._diag is not None
    end = time.time() + 5
    while win._diag is not None and time.time() < end:
        win.on_timer()
        time.sleep(0.02)
    path = next(tmp_path.glob("PyPhantom_diagnostic_*.txt"))
    text = path.read_text(encoding="utf-8")
    for label in ("Calcul : interface", "Calcul : réception", "Minuterie de l'interface", "Mémoire", "airspy, 2.500 MS/s", "Fil « MainThread »"):
        assert label in text, text
    assert "secret" not in text and str(tmp_path) not in text
    assert not any(f in text for f in ("433.9", "433,9", "433900"))                       # ni la fréquence écoutée


def test_display_gives_way_to_reception(window):
    """Cadence réduite : le spectre n'est plus calculé à chaque passage, et la barre d'état le dit."""
    win = window
    calls = []
    win.cascade.refine = lambda budget: calls.append(1)
    win.ready = lambda: True
    win.radio.rx = win.radio.rx or Receiver(240_000)
    win.radio.running = True
    win._spec_next = float("inf")
    win.pace.enabled, win.pace.tick = True, iter([True, False, False, True]).__next__
    for _ in range(4):
        win.on_timer()
    win.radio.running = False
    assert len(calls) == 2
    win.on_pace(False)
    assert win.cfg["pace"] is False and win.pace.enabled is False


def test_lora_aprs_button(window):
    """Bouton LORA APRS : règle la fréquence, lit une trame SF12, remplit le tableau et la carte."""
    from radiolab.dsp.lora import encode_lora_packet
    win, fs = window, 625_000.0
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = fs
        sample_rates = [fs]
        center_hz = 433_700_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source, r.decimation, r.rx = DummySource(), 1, Receiver(fs)
    r.center_hz = r.vfo_hz = 433_700_000.0
    win._map_points.clear()
    win.mode_buttons["LORA_APRS"].clicked.emit(False)
    assert r.rx.mode == "LORA_APRS" and r.vfo_hz == 433_775_000.0 and r.rx.digi.sf == 12 and r.rx.digi.aprs_book is not None
    frame = encode_lora_packet(b"<\xff\x01F4WX-13>APLRG1,F5LHI-4*:!4331.20N/00556.40E_220/004g005t045h65b10132", fs, 125_000, 12, 1, True, 8)
    z = np.concatenate([np.zeros(200_000), 0.1 * frame, np.zeros(700_000)]).astype(np.complex64)
    z *= np.exp(2j * np.pi * 75_000.0 / fs * np.arange(len(z)))
    z += (1e-4 * np.random.default_rng(2).standard_normal(len(z))).astype(np.complex64)
    for i in range(0, len(z), 32768):
        r.rx.process(z[i:i + 32768].astype(np.complex64))
    win.update_info()
    assert win.digi_title.text_ == "Décodeur LoRa APRS" and "1 trame lue" in win.digi_status.text_ and "météo : 7,2 °C" in win._digi_buf
    row = win._aprs_shown[0][0]
    assert row[0:2] == ["F4WX-13", "station météo"] and "F5LHI-4" in row and any(text.endswith(" dB") for text in row)
    assert win._map_points["aprs:F4WX-13"][1]["callsign"].startswith("F4WX-13 7,2 °C")
    win.on_digi_clear()
    assert win._aprs_shown == [] and r.rx.digi.aprs_book.entries == {}
    # un fichier qui ne contient pas 433,775 MHz : la fréquence ne bouge pas
    r.center_hz = r.vfo_hz = 868_000_000.0
    win.mode_buttons["LORA_APRS"].clicked.emit(False)
    assert r.vfo_hz == 868_000_000.0
    # retour à MeshCore : ses onglets, pas le tableau APRS
    win.mode_buttons["LORA_MESH"].clicked.emit(False)
    win.update_info()
    assert not win._aprs_mode() and win.digi_title.text_ == "Décodeur LoRa MeshCore"


def test_decoder_area_height_is_kept_for_each_decoder(window):
    """La barre entre le décodeur et le spectre se déplace à la souris, et chaque décodeur retrouve sa hauteur."""
    win = window
    kinds = [it[1] for it in win.digi_kind.items]
    win.radio.rx = win.radio.rx or Receiver(240_000)
    win.digi_kind.setCurrentIndex(0)
    win.update_info()
    assert win._area_shown == {"digi": False, "meter": False} and win._area_name() is None
    win.digi_kind.setCurrentIndex(kinds.index("METEO433"))
    win._area_key = None
    win._fit_area()
    win.center_split.drag([520, 380])
    assert win.cfg["decoder_heights"] == {"METEO433": 520}
    win.digi_kind.setCurrentIndex(kinds.index("PSK31"))
    win._fit_area()
    assert win.center_split.sizes()[0] != 520
    win.digi_kind.setCurrentIndex(kinds.index("METEO433"))
    win._fit_area()
    assert win.center_split.sizes() == [520, 380] and sum(win.center_split.sizes()) == 900


def test_vdl2_in_gui(window):
    """Bouton VDL2 ou décodeur du menu : tous les canaux, la carte, la météo rangée avec les METAR, et aucun autre texte."""
    import test_vdl2 as tv
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = tv.FS
        sample_rates = [tv.FS]
        center_hz = tv.CENTER
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(tv.FS)
    r.center_hz = r.vfo_hz = tv.CENTER
    win.mode_buttons["VDL2"].clicked.emit(False)
    win._bank_sync()
    bank = win.bank
    assert r.rx.mode == "VDL2" and bank is not None and bank.kind == "VDL2" and r.rx.digi is bank and r.iq_taps == [bank.feed]
    z = tv.scene([(0.1, [tv.beacon()], 136.975e6, 0.3), (0.2, [tv.position()], 136.725e6, 0.3), (0.3, [tv.message("PRIVE " + tv.METAR + " PRIVE", "A", up=True)], 136.875e6, 0.3)],
                 0.8, tv.FS, tv.CENTER)
    for i in range(0, len(z), 32768):
        for tap in r.iq_taps:
            tap(z[i:i + 32768])
        r.rx.process(z[i:i + 32768])
        bank.wait()
    win.update_info()
    assert "Avion 39A123 : 43,9° 5,4°" in win._digi_buf and "PRIVE" not in win._digi_buf and "Décodeur VDL2" in win.digi_title.text_
    assert win._map_points["vdl2:39A123"][1]["altitude"] == 36000 and "LFML" in win._map_points["vdl2-sol:2D4917"][1]["callsign"]
    assert win.metar_list.count() == 1 and "F-GKXA" in str(win.metar_list.rows[0])

    win.mode_buttons["AM"].clicked.emit(False)                 # un autre mode : le banc s'arrête
    win._bank_sync()
    assert win.bank is None and r.iq_taps == [] and r.rx.digi is None
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("VDL2"))      # par le menu, dans n'importe quel mode
    win._bank_sync()
    assert win.bank is not None and win.bank.kind == "VDL2" and r.rx.digi is win.bank
    r.center_hz = r.vfo_hz = 100_000_000.0
    win._bank_sync()
    win.update_info()
    assert win.bank is None and "accorder vers 136,690 MHz" in win.digi_status.text_


def test_radiosondes_in_gui(window):
    """Radiosonde : lue où qu'elle soit dans la bande reçue, avec sa distance, et placée sur la carte."""
    import test_radiosonde as tr
    win = window
    r = win.radio
    fs = 200_000.0

    class DummySource:
        kind = "file"
        sample_rate = fs
        sample_rates = [fs]
        center_hz = 403_000_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.decimation = 1
    r.rx = Receiver(fs)
    r.center_hz = r.vfo_hz = 403_000_000.0
    r.rx.set_mode("NFM")
    win.my_place.setText("43.1, 5.9")
    win.on_my_place()
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("SONDE"))
    win._bank_sync()
    bank = win.bank
    assert bank is not None and r.rx.digi is bank and bank.here["lat"] == 43.1
    z = tr.scene([(0.2 + s, "M20", tr.modem_frame("M20", 20 + s, 43200 + s), 403.04e6, 0.5) for s in range(5)], 5.0, fs, 403.0e6)
    for i in range(0, len(z), 32768):
        for tap in r.iq_taps:
            tap(z[i:i + 32768])
        bank.wait()
    win.update_info()
    assert "M20 n° 905-2-00269" in win._digi_buf and "à 147 km, azimut 305°" in win._digi_buf and "1 sonde(s)" in win.digi_status.text_
    point = win._map_points["sonde:905-2-00269"][1]
    assert abs(point["lat"] - tr.LAT) < 1e-4 and "12345 m" in point["callsign"] and point["altitude"] == 0
    win.digi_kind.setCurrentIndex(0)
    win._bank_sync()
    assert win.bank is None and r.iq_taps == []



class FakeMap:
    """Fenêtre de carte sans processus : note ce qu'on lui envoie."""
    def __init__(self): self.sent, self.opened, self.why = [], False, None
    def is_open(self): return self.opened
    def show(self): self.opened = True; return True
    def send(self, function, value): self.sent.append((function, value))
    def close(self): self.opened = False
    def failure(self): why, self.why = self.why, None; return why


def test_map_keeps_every_point_and_shows_aprs_hfdl_positions(window):
    """La carte reçoit toujours la liste entière des points : un avion n'efface plus les autres ; les stations APRS
    et les avions HFDL s'y ajoutent ; un point sans nouvelle finit par disparaître."""
    win = window
    r = win.radio
    class DummySource:
        kind = "file"
        sample_rate = 250_000.0
        sample_rates = [250_000.0]
        center_hz = 144_800_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    def points():
        assert sent[-1][0] == "updateAircraft"
        return {p["icao"]: p for p in sent[-1][1]}

    win.adsb_map = FakeMap()
    sent = win.adsb_map.sent
    win._map_points.clear()
    win._map_flush()
    assert sent == []                                         # carte fermée : rien n'est envoyé
    win.open_common_map()
    assert sent == [("updateAircraft", [])]                   # à l'ouverture, elle reçoit tout (ici : rien)
    sent.clear()
    win._show_adsb({"icao": "4D2023", "callsign": "AMC421", "lat": 48.1, "lon": 2.2, "altitude": 36000, "df_name": "ADS-B"})
    win._show_adsb({"icao": "3944E8", "callsign": "AFR066", "lat": 49.4, "lon": 0.0, "altitude": 12000, "df_name": "ADS-B"})
    win._map_flush()
    assert len(sent) == 1 and set(points()) == {"adsb:4D2023", "adsb:3944E8"}          # les deux avions, pas seulement le dernier
    assert points()["adsb:3944E8"] == {"icao": "adsb:3944E8", "callsign": "AFR066", "lat": 49.4, "lon": 0.0, "altitude": 12000}
    win._map_flush()
    assert len(sent) == 1                                     # rien n'a changé : pas de nouvel envoi

    r.source = DummySource()
    r.rx = Receiver(250_000.0)
    r.rx.set_mode("NFM")
    r.rx.set_digi("APRS1200")
    r.rx.digi.stations["F4ABC-9"] = {"call": "F4ABC-9", "lat": 49.44, "lon": 1.1, "symbol": "/>", "comment": "<b>en route</b>"}
    win._show_positions("APRS1200")
    win._map_flush()
    assert set(points()) == {"adsb:4D2023", "adsb:3944E8", "aprs:F4ABC-9"}
    assert points()["aprs:F4ABC-9"]["callsign"] == "F4ABC-9 <b>en route</b>" and points()["aprs:F4ABC-9"]["lat"] == 49.44

    # station météo : ses mesures sur la carte et dans le tableau ; la liste survit à un décodeur refait
    st = r.rx.digi.aprs_book.add("F4WX-13>APRS:!4331.20N/00556.40E_220/004g005t045h65b10132")
    r.rx.digi.stations["F4WX-13"] = {k: st[k] for k in ("call", "lat", "lon", "symbol", "comment")}
    win._show_positions("APRS1200")
    assert win._map_points["aprs:F4WX-13"][1]["callsign"] == "F4WX-13 7,2 °C, 65 % d'humidité, 1013,2 hPa, vent sud-ouest 6 km/h"
    win._fill_aprs_table(r.rx.digi)
    assert [row[0][0] for row in win._aprs_shown] == ["F4WX-13"]
    r.rx.set_digi(None); r.rx.set_digi("APRS1200")
    assert r.rx.digi.aprs_book.entries == {}
    win._fill_aprs_table(r.rx.digi)
    assert list(r.rx.digi.aprs_book.entries) == ["F4WX-13"]
    del win._map_points["aprs:F4WX-13"]

    class FakeHFDL:
        positions = {"3944E8": {"id": "3944E8", "flight": "AFR066", "icao": "3944E8", "lat": 48.8566, "lon": -12.3456, "utc": "13:37:42"}}
        ground = {7: {"id": "sol-7", "name": "Station HFDL Shannon (Irlande)", "lat": 52.73, "lon": -8.93}}

    r.rx.digi = FakeHFDL()
    win._show_positions("HFDL")
    win._map_flush()
    got = points()
    assert {"hfdl:3944E8", "hfdl-sol:sol-7"} <= set(got) and len(got) == 5
    assert got["hfdl:3944E8"]["callsign"] == "AFR066 (HFDL 13:37:42)" and abs(got["hfdl:3944E8"]["lon"] + 12.3456) < 1e-9

    # cinq minutes sans nouvelle : les avions ADS-B disparaissent ; les autres restent une heure
    for key, (t, point, source) in list(win._map_points.items()):
        win._map_points[key] = (t - 400.0, point, source)
    win._map_flush()
    assert set(points()) == {"aprs:F4ABC-9", "hfdl:3944E8", "hfdl-sol:sol-7"}
    for key, (t, point, source) in list(win._map_points.items()):
        win._map_points[key] = (t - 3600.0, point, source)
    win._map_flush()
    assert points() == {} and win._map_points == {}

    # carte fermée : les points s'accumulent, et arrivent tous à la réouverture
    win.adsb_map.close()
    win._show_adsb({"icao": "4D2023", "callsign": "AMC421", "lat": 48.1, "lon": 2.2, "altitude": 36000, "df_name": "ADS-B"})
    win._map_flush()
    assert len(sent) == 5
    win.open_common_map()
    assert len(sent) == 6 and set(points()) == {"adsb:4D2023"}


def test_psk_status_tells_whether_a_signal_is_recognised(window):
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 250_000.0
        sample_rates = [250_000.0]
        center_hz = 14_070_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.rx = Receiver(250_000.0)
    r.rx.set_mode("USB")
    r.rx.set_digi("PSK31")
    win.update_info()
    assert win.digi_status.text_.startswith("Pas de signal PSK (rien n'est écrit)")
    r.rx.digi.live, r.rx.digi.reader.open, r.rx.digi.reader.quality = True, True, 0.8
    win.update_info()
    assert win.digi_status.text_.startswith("Signal PSK31 reconnu — qualité 80 %")


def test_gui_tetra_timeslot_selection_and_auto_status(window, tmp_path):
    p = tmp_path / "t_390000000Hz_IQ.wav"
    make_iq_file(p, seconds=0.2)
    FileDialog.path = str(p)
    win = window
    win.open_file()
    win.mode_buttons["TETRA"].clicked.emit(False)
    win.tetra_auto.setChecked(True)
    win.tetra_ts_radios[1].setChecked(True)
    assert win.radio.rx.digi.timeslot_filter == 2
    assert not win.tetra_auto.isChecked()
    assert win.tetra_ts_radios[1].isChecked()
    assert win.tetra_ts_status.text_ == "Timeslot : TS2 (manuel)"

    win.tetra_auto.setChecked(True)
    win.radio.rx.tetra_voice_pipeline._auto_timeslot = 2
    win.update_info()
    assert win.radio.rx.digi.timeslot_filter == 0
    assert win.tetra_ts_status.text_ == "Timeslot : Auto → TS2"

    win.tetra_ts.setCurrentIndex(3)
    assert win.radio.rx.digi.timeslot_filter == 3
    assert not win.tetra_auto.isChecked()
    assert win.tetra_ts_radios[2].isChecked()

    control = win.radio.rx.tetra_control
    control.system_info.update({"location_area": 16, "main_frequency": 428037500})
    control.calls[192] = {"call_id": 192, "from": 37056, "to": 27900, "assigned_slot": 4, "updated": 1,
                          "type": 1, "carrier": 1121, "encrypted": False, "duplex": 0}
    control.messages.append({"text": "D_Setup appel 192", "kind": "call"})
    win.update_info()
    assert win.tetra_la.text_ == "LA: 16"
    assert win.tetra_main.text_ == "Main: 428037500 Hz"
    assert win.tetra_from_labels[1].text_ == "37056"
    assert win.tetra_to_labels[1].text_ == "27900"
    assert "D_Setup appel 192" in win.tetra_sds.text_
    win.on_tetra_netinfo()
    assert win.tetra_network_dialog.tabs.count() == 4
    assert [win.tetra_network_dialog.tabs.tabText(i) for i in range(4)] == [
        "Calls", "Groups", "Current cell", "Neighbour cell"]
    from radiolab.tetra_network_info import _call_rows, _group_rows
    assert _call_rows(control)[0][1] == "Group"
    assert _call_rows(control)[0][6] == "Clear"
    assert _group_rows(control) == [[27900, "", "—"]]
    win.closeEvent(fakeqt.Any())


def test_meshcore_nodes_on_the_map(window):
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 2_500_000.0
        sample_rates = [2_500_000.0]
        center_hz = 869_500_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.rx = Receiver(2_500_000.0)
    r.rx.set_mode("LORA_MESH")
    entry = {"snr": None, "hops": 2, "count": 3, "last": 1_798_394_000.0}
    r.rx.digi.book.entries.update({
        "00010203": dict(entry, id="00010203", name="Relais", type="répéteur", lat=49.44, lon=1.1),
        "5066": dict(entry, id="5066", name="5066", type="relais", lat=None, lon=None, snr=-4.2, hops=0)})
    r.rx.digi.book.changes += 1
    win._map_points.clear()
    r.rx.digi_text.append("[MeshCore] ADVERT\n")
    win.update_info()
    assert [p["icao"] for p in win._map_list()] == ["meshcore:00010203"]
    assert win._map_list()[0]["callsign"] == "Relais (MeshCore, répéteur)"
    rows = gui.mesh_rows(r.rx.digi.book.entries)                 # le plus récent en haut
    assert [rows[0][c] for c in (0, 1, 2, 3, 4, 6)] == ["5066", "relais", "-4 dB", "en direct", "3", ""]
    assert [rows[1][c] for c in (0, 1, 2, 3, 6)] == ["Relais", "répéteur", "", "2 relais", "49.4400, 1.1000"]
    assert len(rows[0]) == len(gui.MESH_COLUMNS) and win._mesh_seen[:2] == (id(r.rx.digi.book), r.rx.digi.book.changes)
    win.mesh_regions.setText("fr-76"); win.on_mesh_channels(); win.update_info()
    assert r.rx.digi.regions[0] == "fr-76" and "fr-pac" in r.rx.digi.regions and win.cfg["mesh_regions"] == "fr-76"


def test_meshcore_channels_settings(window):
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 2_500_000.0
        sample_rates = [2_500_000.0]
        center_hz = 869_500_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.rx = Receiver(2_500_000.0)
    r.rx.set_mode("LORA_MESH")
    win.update_info()
    assert [c.name for c in r.rx.digi.channels] == ["Public"] and win.mesh_info.text_ == "Canaux lus : Public"
    win.mesh_hashtags.setText("#rouen"); win.mesh_private.setText("Club=" + "ab" * 16); win.on_mesh_channels()
    win.update_info()
    assert [c.name for c in r.rx.digi.channels] == ["Public", "#rouen", "Club"]
    assert win.cfg["mesh_hashtags"] == "#rouen" and "abab" not in repr(win.cfg)          # la clé privée n'est pas enregistrée
    assert "abab" not in win.mesh_info.text_
    win.mesh_private.setText(""); win.on_mesh_guide(); win.on_mesh_guide()               # deux clics : pas de doublon
    assert win.cfg["mesh_hashtags"] == "#rouen, #emergency, #info, #meteo, #test, #paca, #var, #toulon"
    assert len(win._mesh_channels) == 9
    win.mesh_public.setChecked(False); win.mesh_hashtags.setText(""); win.mesh_private.setText(""); win.on_mesh_channels()
    win.update_info()
    assert r.rx.digi.channels == [] and win.mesh_info.text_.startswith("Aucun canal")


def test_meshcore_table_functions():
    """Ce que montrent les tableaux MeshCore : tri, âge, messages regroupés, alerte, frise des trames."""
    assert [gui.ago(v) for v in (0, 9, 47, 89, 300, 5399, 7300, 200_000)] == [
        "à l'instant", "à l'instant", "il y a 40 s", "il y a 80 s", "il y a 5 min", "il y a 90 min", "il y a 2 h", "il y a 2 j"]
    node = lambda ident, **k: dict({"id": ident, "name": ident, "type": "relais", "lat": None, "lon": None, "snr": None, "hops": None,
                                    "count": 1, "last": 1000.0, "signed": None}, **k)
    entries = {"aa": node("aa", name="Zoé", snr=-3.0, count=5, last=1000.0),
               "bb": node("bb", name="alpha", type="répéteur", lat=43.1, lon=5.9, hops=2, last=1100.0, signed=True),
               "cc": node("cc", name="Mike", snr=12.0, hops=0, count=2, last=1200.0)}
    order = lambda *a: [e["id"] for e in gui.mesh_nodes(entries, *a)]
    assert order() == ["cc", "bb", "aa"]                         # sans tri : le plus récent en premier
    assert order(0) == ["bb", "cc", "aa"] and order(0, True) == ["aa", "cc", "bb"]          # nom, sans tenir compte des majuscules
    assert order(2) == ["cc", "aa", "bb"] and order(2, True) == ["aa", "cc", "bb"]          # niveau : les cases vides restent à la fin
    assert order(4) == ["aa", "cc", "bb"] and order(5) == ["cc", "bb", "aa"] and order(6) == ["bb", "cc", "aa"]
    assert order(8) == ["bb", "cc", "aa"] and order(99) == ["cc", "bb", "aa"]
    rows = gui.mesh_rows(entries, 0, False, now=1400.0)
    assert rows[0] == ("alpha", "répéteur", "", "2 relais", "1", "il y a 5 min", "43.1000, 5.9000", "bb", "annonce vérifiée")
    assert rows[1][5] == "il y a 3 min" and rows[1][8] == "" and len(rows[0]) == len(gui.MESH_COLUMNS)
    assert len(gui.mesh_rows({str(i): node(str(i)) for i in range(150)})) == 100
    # messages
    from radiolab.dsp.meshcore import ChatLog, parse_packet
    log = ChatLog()
    packet = lambda path: parse_packet(bytes([(5 << 2) | 1, 0x40 | len(path) // 2]) + path + b"\x11" + bytes(34))
    first = {"channel": "#test", "timestamp": 1_798_392_432, "text": "FR83-Eric-T-Deck: essai"}
    log.add(b"a", first, packet(b""), 17.2, "fr-pac", now=1_798_392_440.0)
    log.add(b"a", first, packet(b"\x50\x66"), -4.0, "fr-pac", now=1_798_392_441.0)
    log.add(b"a", first, packet(b"\x12\x34\x50\x66"), -6.0, "fr-pac", now=1_798_392_443.0)
    log.add(b"b", {"channel": "#emergency", "timestamp": 1_798_392_500, "text": "F4XYZ: exercice"}, packet(b"\x50\x66"), -5.0, "", now=1_798_392_502.0)
    rows = gui.chat_rows(log.entries)
    assert [r[1:] for r in rows] == [("#test", "FR83-Eric-T-Deck", "essai", "en direct, +17 dB · 2 répétitions", "fr-pac"),
                                     ("#emergency", "F4XYZ", "exercice", "via 5066, -5 dB", "")]
    assert len(rows[0]) == len(gui.CHAT_COLUMNS) and [r[2] for r in gui.chat_rows(log.entries, "#emergency")] == ["F4XYZ"]
    details = gui.chat_details(log.entries[b"a"]).splitlines()
    assert len(details) == 5 and "chemin non authentifié" in details[4]
    direct = dict(log.entries[b"a"], receptions=log.entries[b"a"]["receptions"][:1])
    assert "authentifié" not in gui.chat_details(direct)                          # reçu en direct : pas de chemin à commenter
    assert details[0].startswith("Émis à") and "en direct, +17 dB" in details[1] and "relayé par 1234 > 5066, -6 dB" in details[3]
    assert gui.chat_color("#test") == gui.chat_color("#test") and gui.chat_color("#test") in gui.CHAT_COLORS
    names = gui.alert_names("#Emergency; meteo ,")
    assert names == {"emergency", "meteo"} and gui.is_alert("#emergency", names) and gui.is_alert("#METEO", names)
    assert not gui.is_alert("#test", names) and gui.alert_names("") == set() and not gui.is_alert("#emergency", set())
    # frise
    frames = [{"start": 100.0, "end": 100.5, "snr": 12.0, "sf": 8, "state": "lue", "overlap": False},
              {"start": 130.0, "end": 130.4, "snr": -30.0, "sf": 8, "state": "abîmée", "overlap": True},
              {"start": 139.8, "end": 140.2, "snr": None, "sf": 7, "state": "en-tête illisible", "overlap": False},
              {"start": 20.0, "end": 20.5, "snr": 5.0, "sf": 8, "state": "lue", "overlap": False}]
    seg = gui.frame_segments(frames, now=140.0)
    assert seg["lue"][0].tolist() == [-40.0, -39.5] and seg["lue"][1].tolist() == [12.0, 12.0]      # celle d'il y a 2 minutes est sortie
    assert seg["abîmée"][1].tolist() == [-20.0, -20.0] and len(seg["sans CRC"][0]) == 0
    assert np.allclose(seg["en-tête illisible"][0], [-0.2, 0.0]) and seg["en-tête illisible"][1].tolist() == [-20.0, -20.0]
    assert set(seg) == {state for state, _ in gui.FRAME_STATES}


def test_meshcore_messages_alert_journal_and_network(window, tmp_path, monkeypatch):
    from test_meshcore_channels import group_packet
    from radiolab.dsp import lora, meshcore
    from radiolab.dsp import meshcore_channels as mc
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 2_500_000.0
        sample_rates = [2_500_000.0]
        center_hz = 869_500_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.rx = Receiver(2_500_000.0)
    r.rx.set_mode("LORA_MESH")
    monkeypatch.setattr(gui.os.path, "expanduser", lambda path: str(tmp_path))
    beeps = []
    monkeypatch.setattr(gui.QtWidgets, "QApplication", type("App", (), {"beep": staticmethod(lambda *a: beeps.append(1))}), raising=False)
    assert win.mesh_alert.text_ == "#emergency" and win.mesh_log.isChecked() is False
    win.mesh_hashtags.setText("#test, #emergency"); win.on_mesh_channels()

    def send(raw):
        wave = lora.encode_lora_packet(raw, fs=r.rx.fs_in, bandwidth=62_500, spreading_factor=8, cr=8, has_crc=True, preamble=32)
        wave = np.concatenate([wave, np.zeros(int(r.rx.fs_in * 0.05), dtype=np.complex64)])
        for position in range(0, len(wave), 50_000):
            r.rx.process(wave[position:position + 50_000])
        win.update_info()

    win.update_info()
    d = r.rx.digi
    assert d.chat_as_text is False and win._timeline is True
    send(group_packet(mc.hashtag_channel("#test"), "FR83-Eric-T-Deck: essai un"))
    send(group_packet(mc.hashtag_channel("#test"), "FR83-Eric-T-Deck: essai un", b"\x50\x66"))       # répété par un relais
    assert len(d.events) == 2 and len(d.chat.entries) == 1 and "essai un" not in win.digi_out.text_   # dans la liste, pas dans le texte
    assert d.events[0]["message"].startswith("[#test] ") and d.events[1]["message"].startswith("    ↳ même message, 2e réception")
    assert [win.mesh_chat_filter.itemData(i) for i in range(win.mesh_chat_filter.count())] == ["", "#test"]
    assert beeps == [] and win.mesh_alarms == 0 and win.mesh_log_path is None and list(tmp_path.glob("MeshCore_*.log")) == []
    win.mesh_log.setChecked(True)
    send(group_packet(mc.hashtag_channel("#emergency"), "F4XYZ: exercice d'alerte"))
    assert beeps == [1] and win.mesh_alarms == 1 and win._note[0].startswith("ALERTE MeshCore #emergency — F4XYZ : exercice d'alerte")
    send(group_packet(mc.hashtag_channel("#emergency"), "F4XYZ: exercice d'alerte", b"\x50\x66"))    # sa répétition ne resonne pas
    assert beeps == [1] and win.mesh_alarms == 1 and len(d.chat.entries) == 2
    (journal,) = list(tmp_path.glob("MeshCore_*.log"))
    lines = journal.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and "MHz  [#emergency]" in lines[0] and "exercice d'alerte" in lines[0] and "même message" in lines[1]
    assert str(journal) == win.mesh_log_path and "essai un" not in journal.read_text(encoding="utf-8")   # rien d'avant la case cochée
    send(bytes([(3 << 2) | 1, 0x40]) + bytes.fromhex("deadbeef"))          # un accusé : dans l'onglet « Paquets », pas dans les messages
    assert "code deadbeef" in win.mesh_out.text_ and "exercice" not in win.mesh_out.text_ and len(d.chat.entries) == 2
    win.on_digi_clear(); assert win.mesh_out.text_ == ""
    win.mesh_alert.setText(""); win.on_mesh_channels()
    send(group_packet(mc.hashtag_channel("#emergency"), "F4XYZ: fin d'exercice"))
    assert beeps == [1] and win.cfg["mesh_alert"] == "" and win.cfg["mesh_log"] is True
    win.mesh_chat_filter.setCurrentIndex(win.mesh_chat_filter.findData("#emergency"))
    assert win._mesh_chat_seen[2] == "#emergency"
    win.on_mesh_chat_clear()
    assert d.chat.entries == {} and len(d.events) == 6
    # tableau des nœuds : tri et clic
    entry = {"snr": None, "hops": 2, "count": 3, "last": time.time(), "signed": True}
    d.book.entries.update({"00010203": dict(entry, id="00010203", name="Relais", type="répéteur", lat=43.12, lon=5.93),
                           "5066": dict(entry, id="5066", name="5066", type="relais", lat=None, lon=None, snr=-4.2, hops=0, signed=None)})
    d.book.changes += 1
    win.update_info()
    assert [n["id"] for n in win._mesh_nodes] == ["00010203", "5066"]         # le relais 5066 était déjà là : le nouveau passe devant
    win.on_mesh_sort(0); assert win._mesh_sort == (0, False) and [n["id"] for n in win._mesh_nodes] == ["5066", "00010203"]
    win.on_mesh_sort(0); assert win._mesh_sort == (0, True) and [n["id"] for n in win._mesh_nodes] == ["00010203", "5066"]
    win.on_mesh_sort(2); assert win._mesh_sort == (2, False) and [n["id"] for n in win._mesh_nodes] == ["5066", "00010203"]
    opened = []
    monkeypatch.setattr(gui.QtGui, "QDesktopServices", type("Services", (), {"openUrl": staticmethod(opened.append)}), raising=False)
    assert win.mesh_map_button.text_ == "Carte (1)" and not win.mesh_map.is_open()
    win.on_mesh_node_click(1)                                    # poste sans Qt WebEngine : la position s'ouvre dans le navigateur
    assert "Position de Relais" in win._note[0] and len(opened) == 1 and not win.mesh_map.is_open()
    win.mesh_map = FakeMap()
    win.update_info(); assert win.mesh_map.sent == []            # carte fermée : rien n'est envoyé
    win.on_mesh_node_click(1)
    assert len(opened) == 1 and [name for name, _ in win.mesh_map.sent] == ["setHere", "setNodes", "focusOn"]
    assert [n["name"] for n in win.mesh_map.sent[1][1]] == ["Relais"] and win.mesh_map.sent[2][1] == "00010203"
    assert abs(win.mesh_map.sent[0][1]["lat"] - 43.146) < 0.01   # ma position : le locator réglé dans le logiciel
    win.update_info(); assert len(win.mesh_map.sent) == 3        # rien de neuf : rien n'est renvoyé
    d.book.entries["00010203"]["lat"] = 43.13; d.book.changes += 1
    win.update_info(); assert len(win.mesh_map.sent) == 5 and win.mesh_map.sent[4][1][0]["lat"] == 43.13
    win.mesh_map.opened = False                                  # fermée puis rouverte : tout lui est redit
    win.update_info(); win.open_mesh_map()
    assert [name for name, _ in win.mesh_map.sent[5:]] == ["setHere", "setNodes"]
    win.mesh_map.why = "essai"; win.update_info(); assert win._note[0] == "Carte impossible : essai"
    assert win.cfg["mesh_keep"] is True
    assert [p["id"] for p in win.mesh_places.saved()] == ["00010203"]
    win.cfg["mesh_places"] = win.mesh_places.saved()
    win.mesh_keep.setChecked(False); assert win.cfg["mesh_keep"] is False and win.cfg["mesh_places"] == []
    win.on_mesh_node_click(0); assert win._note[0] == "5066 n'a pas annoncé de position"
    win.on_mesh_node_click(7)                                    # ligne qui n'existe plus : sans effet
    # réseau : un autre réglage radio
    tuned = []
    win.tune = lambda hz: tuned.append(hz)
    names = [win.mesh_preset.itemData(i) for i in range(win.mesh_preset.count())]
    assert names == [p[0] for p in meshcore.RADIO_PRESETS] and win.mesh_preset.currentData() == names[0]
    assert "869,618 MHz, 62,5 kHz, SF8" in win.mesh_preset.itemText(0)
    win.mesh_preset.setCurrentIndex(1); win.on_mesh_preset()
    assert win.cfg["mesh_preset"] == names[1] and tuned == [869_525_000.0]
    assert (r.rx.digi.bw, r.rx.digi.sf, r.rx.digi.others) == (250_000, 11, []) and r.rx.hi - r.rx.lo == 250_000.0
    assert win.bw.value() == 250_000
    win.update_info()
    assert r.rx.digi.chat_as_text is False and [c.name for c in r.rx.digi.channels] == ["Public", "#test", "#emergency"]
    r.rx = Receiver(2_500_000.0); r.rx.set_mode("LORA_MESH")     # récepteur recréé (nouvelle source) : le réglage choisi revient
    win.update_info()
    assert (r.rx.digi.bw, r.rx.digi.sf) == (250_000, 11) and tuned == [869_525_000.0]
    win.mesh_preset.setCurrentIndex(0); win.on_mesh_preset()
    assert (r.rx.digi.bw, r.rx.digi.sf, [o.sf for o in r.rx.digi.others]) == (62_500, 8, [7]) and tuned[-1] == 869_618_000.0


def test_place_search_export_words_and_headroom():
    here = gui.parse_place("43.12, 5.93")
    assert (here["lat"], here["lon"]) == (43.12, 5.93) and gui.parse_place("43,12 ; 5,93") == gui.parse_place("43.12 5.93") == here
    square = gui.parse_place("jn33ad")
    assert abs(square["lat"] - 43.146) < 0.01 and abs(square["lon"] - 6.042) < 0.01 and "JN33AD" in square["note"].upper()
    assert gui.parse_place("") is None and gui.parse_place("Toulon") is None and gui.parse_place("95, 5") is None and gui.parse_place("ZZ99") is None
    # alerte sur un mot : mots entiers, accents et majuscules indifférents
    words = gui.alert_words("Eric; Météo ,, FR83-Eric")
    assert words == ["eric", "meteo", "fr83-eric"]
    assert gui.has_word("Salut ERIC !", words) and gui.has_word("la METEO du jour", words) and gui.has_word("@[FR83-Eric-T-Deck] reçu", ["eric"])
    assert not gui.has_word("message générique", words) and not gui.has_word("Éricka", words) and not gui.has_word("Eric", [])
    # recherche, noms de relais, export
    names = {"5066": "Relais <Faron>"}
    label = lambda code: names.get(code, code)
    entry = lambda n, author, text, *hops, **k: dict({"serial": n, "heard": 1_798_392_440.0 + n, "sent": 1_798_392_430, "channel": "#test", "author": author, "text": text,
                                                      "region": "fr-pac", "receptions": [{"hops": list(hops), "snr": -4.25, "time": 1_798_392_440.0}]}, **k)
    entries = {1: entry(1, "Zoé", "Bonjour à tous", "5066"), 2: entry(2, "4EUB", "=1+1;fin", "65a4", "5066", channel="#var"), 3: entry(3, "", "zoe ?")}
    find = lambda *a: [e["serial"] for e in gui.chat_select(entries, *a)]
    assert find() == [1, 2, 3] and find(None, "ZOE") == [1, 3] and find(None, "à tous") == [1] and find("#var", "") == [2] and find("#var", "zoe") == []
    assert gui.chat_rows(entries, "#var", "", label)[0][4] == "via 65a4 > Relais <Faron>, -4 dB"
    assert "relayé par 65a4 > Relais <Faron>" in gui.chat_details(entries[2], label)
    import csv, io
    rows = list(csv.reader(io.StringIO(gui.chat_csv(list(entries.values()), label)), delimiter=";"))
    assert rows[0][2:5] == ["Canal", "De", "Message"] and len(rows) == 4 and rows[1][6:] == ["Relais <Faron>", "-4,2", "1"]
    assert rows[2][4] == "'=1+1;fin" and rows[3][3] == "" and rows[3][6] == "en direct"      # jamais une formule pour le tableur
    # marge du convertisseur
    assert gui.headroom_text(None) == ("—", "") and gui.headroom_text(24.0)[1] == "" and "24 dB" in gui.headroom_text(24.0)[0]
    assert "SATURÉ" in gui.headroom_text(0.3)[0] and "4 dB seulement" in gui.headroom_text(4.0)[0]
    assert "saturé il y a 12 s" in gui.headroom_text(15.0, 12.0)[0] and "saturé" not in gui.headroom_text(15.0, 90.0)[0]
    # légende des niveaux
    from radiolab.meshmap import LinkHistory
    h = LinkHistory()
    for t, v in ((1.0, -6.0), (2.0, -4.0)):
        h.add(t, "5066", v)
    text = gui.link_legend(h, ["5066", "inconnu"], label, gui.CHAT_COLORS)
    assert "<b>Relais &lt;Faron&gt;</b> : 2 réceptions, médiane -5 dB (de -6 à -4)" in text and "repère" not in text and text.count("<br>") == 0
    h.mark = 1.5
    assert "avant le repère : -6.0 dB sur 1 ; après : -4.0 dB sur 1" in gui.link_legend(h, ["5066"], label, gui.CHAT_COLORS)
    h.mark = 5.0
    assert "après : rien" in gui.link_legend(h, ["5066"], label, gui.CHAT_COLORS)


def test_meshcore_names_route_levels_and_word_alert(window, tmp_path, monkeypatch):
    from test_meshcore_channels import group_packet
    from radiolab.dsp import lora
    from radiolab.dsp import meshcore_channels as mc
    win = window
    r = win.radio

    class DummySource:
        kind = "file"
        sample_rate = 2_500_000.0
        sample_rates = [2_500_000.0]
        center_hz = 869_500_000.0
        def start(self, cb): pass
        def stop(self): pass
        def close(self): pass

    r.source = DummySource()
    r.rx = Receiver(2_500_000.0)
    r.rx.set_mode("LORA_MESH")
    beeps = []
    monkeypatch.setattr(gui.QtWidgets, "QApplication", type("App", (), {"beep": staticmethod(lambda *a: beeps.append(1))}), raising=False)
    win.mesh_hashtags.setText("#test"); win.mesh_words.setText("Eric"); win.on_mesh_channels()
    win.my_place.setText("43.15, 6.04"); win.on_my_place()
    assert win.cfg["mesh_words"] == "Eric" and win._my_place["lat"] == 43.15 and win.cfg["mesh_here"] == "43.15, 6.04"
    win.update_info()
    d = r.rx.digi

    def send(raw):
        wave = lora.encode_lora_packet(raw, fs=r.rx.fs_in, bandwidth=62_500, spreading_factor=8, cr=8, has_crc=True, preamble=32)
        wave = np.concatenate([wave, np.zeros(int(r.rx.fs_in * 0.05), dtype=np.complex64)])
        for position in range(0, len(wave), 50_000):
            r.rx.process(wave[position:position + 50_000])
        win.update_info()

    channel = mc.hashtag_channel("#test")
    send(group_packet(channel, "FR83-Eric-T-Deck: essai", b"\x50\x66"))
    assert beeps == []                                           # « Eric » n'est que dans le nom de l'auteur
    send(group_packet(channel, "4EUB: bien reçu Éric", b"\x65\xa4\x50\x66"))
    assert beeps == [1] and "4EUB" in win._note[0]
    # le relais 5066 n'est qu'un code, jusqu'à ce que l'on connaisse son annonce
    assert [n["name"] for n in win._mesh_nodes] == ["5066"]
    win.mesh_places.update({"50661122": {"id": "50661122", "name": "Relais Faron", "type": "répéteur", "lat": 43.149, "lon": 5.938, "snr": None,
                                         "hops": 2, "last": time.time(), "count": 1}})
    win.update_info()
    assert [(n["name"], n["type"], n["full"]) for n in win._mesh_nodes] == [("Relais Faron", "répéteur", "50661122")]
    # annuaire public : lu sur demande, dans un fil à part
    asked = []
    monkeypatch.setattr(gui.meshdirectory, "download", lambda here: asked.append(here) or [
        {"id": "65a4beef", "name": "Coudon", "type": "répéteur", "lat": 43.163, "lon": 6.006}, {"id": "abcd0000", "name": "Jamais vu", "type": "répéteur", "lat": 43.0, "lon": 6.0}])
    monkeypatch.setattr(gui, "save_config", lambda cfg: None)
    assert asked == [] and win.mesh_places.label("65a4") == "65a4"
    win.on_mesh_lookup(); win.on_mesh_lookup()                   # un second clic pendant la lecture est sans effet
    for _ in range(500):
        if win._mesh_job["done"]: break
        time.sleep(0.01)
    win.update_info()
    assert len(asked) == 1 and win._mesh_job is None and "2 relais proches" in win.mesh_directory_info.text_
    assert win.mesh_places.label("65a4") == "Coudon" and win.cfg["mesh_directory"]["nodes"][0]["name"] == "Coudon"
    assert {p["name"] for p in win.mesh_places.points()} == {"Relais Faron", "Coudon"}      # vus passer ; pas tout l'annuaire
    assert "Coudon > Relais Faron" in gui.chat_rows(d.chat.entries, None, "", win.mesh_places.label)[1][4]
    monkeypatch.setattr(gui.meshdirectory, "download", lambda here: (_ for _ in ()).throw(OSError("pas de réseau")))
    win.on_mesh_lookup()
    for _ in range(500):
        if win._mesh_job["done"]: break
        time.sleep(0.01)
    win.update_info()
    assert "pas de réseau" in win.mesh_directory_info.text_ and win.mesh_places.label("65a4") == "Coudon" and win.mesh_lookup.isEnabled()
    # nom donné à la main au relais cliqué ; un lien de contact d'un autre nœud est refusé
    win._mesh_selected = None; win.on_mesh_rename(); assert "Sélectionne" in win._note[0]
    win.mesh_map = FakeMap(); win.on_mesh_node_click(0)
    monkeypatch.setattr(gui.QtWidgets.QInputDialog, "text", "meshcore://contact/add?name=Autre&public_key=" + "77" * 32 + "&type=2")
    win.on_mesh_rename(); assert "autre nœud" in win._note[0] and win.mesh_places.names == {}
    monkeypatch.setattr(gui.QtWidgets.QInputDialog, "text", "Mon relais")
    win.on_mesh_rename(); win.update_info()
    assert win.cfg["mesh_names"] == {"50661122": "Mon relais"} and win._mesh_nodes[0]["name"] == "Mon relais"
    monkeypatch.setattr(gui.QtWidgets.QInputDialog, "text", "")
    win.on_mesh_rename(); win.update_info()
    assert win.cfg["mesh_names"] == {} and win._mesh_nodes[0]["name"] == "Relais Faron"
    # niveaux : deux réceptions du même relais, une seule courbe à son nom
    assert list(win.mesh_history.series) == ["5066"] and len(win.mesh_history.series["5066"]) == 2 and d.book.levels == []
    assert [win.mesh_link.itemText(i) for i in range(win.mesh_link.count())] == ["Les plus entendus", "Relais Faron"]
    assert "Relais Faron</b> : 2 réceptions" in win.mesh_level_info.text_
    win.on_mesh_mark(); assert "avant le repère" in win.mesh_level_info.text_ and "après : rien" in win.mesh_level_info.text_
    # recherche et export de ce qui est affiché
    win.mesh_search.setText("bien recu")
    assert [e["author"] for e in win._mesh_shown] == ["4EUB"]
    target = tmp_path / "export.csv"
    monkeypatch.setattr(gui.QtWidgets.QFileDialog, "save_path", str(target))
    win.on_mesh_export()
    content = target.read_text(encoding="utf-8-sig")
    assert content.count("\n") == 2 and "bien reçu Éric" in content and "Coudon > Relais Faron" in content and "1 message exporté" in win._note[0]
    win.mesh_search.setText("introuvable"); target.unlink(); win.on_mesh_export()
    assert not target.exists() and "Aucun message" in win._note[0]
    win.mesh_search.setText("")
    # trajet : clic sans effet tant que la carte est fermée, double-clic pour l'ouvrir
    win.mesh_map = FakeMap()
    win.on_mesh_message_click(1); assert win.mesh_map.sent == []
    win.on_mesh_message_open(1)
    assert [name for name, _ in win.mesh_map.sent] == ["setHere", "setNodes", "showRoute"]
    path = win.mesh_map.sent[-1][1]
    assert path["title"] == "#test, 4EUB : bien reçu Éric" and [s["name"] for s in path["paths"][0]["stops"]] == ["Coudon", "Relais Faron", "moi"]
    win.on_mesh_message_click(0); assert win.mesh_map.sent[-1][1]["title"].startswith("#test, FR83-Eric-T-Deck") and len(win.mesh_map.sent) == 4
    win.on_mesh_message_click(9); assert len(win.mesh_map.sent) == 4
    win.on_mesh_node_click(0); assert win.mesh_map.sent[-1] == ("focusOn", "50661122")
    win.my_place.setText("nulle part"); win.on_my_place()
    assert win._my_place is None and "Non comprise" in win.my_place_info.text_ and win.mesh_map.sent[-1] == ("setHere", None)
    win._mesh_job = None; win.on_mesh_lookup(); assert win._mesh_job is None and "Ma position" in win._note[0]
    # un relais connu par un seul octet ne peut pas être nommé
    win._mesh_nodes = [{"id": "50", "type": "relais"}]; win._mesh_selected = "50"
    win.on_mesh_rename(); assert "un seul octet" in win._note[0] and win.mesh_places.names == {}


def test_aviation_weather_is_shown_whatever_the_decoder(window):
    """Les listes METAR et SIGMET n'apparaissaient que sans décodeur choisi, dans un panneau alors caché : jamais."""
    win = window
    shown = {}                                                 # le faux Qt ne retient pas la visibilité
    for name in ("metar_label", "metar_list", "sigmet_list"):
        getattr(win, name).setVisible = lambda on, name=name: shown.__setitem__(name, on)
    r = win.radio
    r.rx = Receiver(250_000.0)
    r.rx.set_mode("AM")
    win.digi_kind.setCurrentIndex([it[1] for it in win.digi_kind.items].index("ACARS"))
    win.on_decoders()
    assert shown == {"metar_label": False, "metar_list": False, "sigmet_list": False}
    metar = "METAR LFML 311700Z 32025G38KT 9999 -SHRA FEW040 08/M02 Q1012 NOSIG="
    r.rx.digi_text.append("ACARS  F-GXXX  étiquette H1  bloc 1  %s  [131,725 MHz]\n" % metar)
    r.rx.digi_text.append("ACARS  F-GXXX  étiquette H1  bloc 2  LFMM SIGMET 3 VALID 311600/312000 LFPW- LFMM MARSEILLE FIR/UIR SEV TURB "
                          "FCST W OF E006 SFC/FL100 STNR NC=  [131,725 MHz]\n")
    win.update_info()
    assert win.metar_list.count() == 1 and win.sigmet_list.count() == 1
    assert shown == {"metar_label": True, "metar_list": True, "sigmet_list": True}
    first = win.metar_list.rows[0]
    assert "LFML" in first and "F-GXXX" in first and "reçu à" in first and "averses de pluie" in first
    assert "Turbulence forte" in win.sigmet_list.rows[0]
    for ch in "\r\n" + metar + "\r\nMETAR LFTH 311700Z 29015KT CAVOK 11/03 Q1014=\r\n":      # le premier est déjà lu ; l'autre arrive lettre par lettre
        r.rx.digi_text.append(ch)
        win.update_info()
    assert win.metar_list.count() == 2 and "LFTH" in win.metar_list.rows[1]
    win.on_metar_clear()
    assert win.metar_list.count() == 0 and not shown["metar_list"] and shown["sigmet_list"]


def test_one_position_for_ft8_and_meshcore(window):
    """« Ma position » change les distances FT8 / FT4 sans relancer ; vide ou incomprise : aucune distance, plutôt qu'une fausse."""
    win = window
    line = "CQ F1ABC JN18  -05dB  1000Hz"
    where = lambda text: (win.my_place.setText(text), win.on_my_place(), gui.locator_distance(gui.find_locator(line), win._my_place))[-1]
    assert where("JN33ad") == "  [JN18 640 km]" and "JN33ad" in win.my_place_info.text_
    assert where("48.5, 3.0") == "  [JN18 0 km]" and win.cfg["mesh_here"] == "48.5, 3.0" and win._my_place["lat"] == 48.5
    assert where("") == "" and "Aucune" in win.my_place_info.text_
    assert where("chez moi") == "" and "Non comprise" in win.my_place_info.text_
    assert gui.locator_distance(None, {"lat": 43.1, "lon": 6.0}) == ""


def test_directory_is_set_aside_far_from_where_it_was_read(window, monkeypatch):
    """Ailleurs, le même code désigne un autre relais : l'annuaire d'ici y donnerait de faux noms."""
    win = window
    monkeypatch.setattr(gui, "save_config", lambda cfg: None)
    cards = [{"id": "5066" + "0" * 60, "name": "Relais Faron", "type": "répéteur", "lat": 43.149, "lon": 5.938}]
    monkeypatch.setattr(gui.meshdirectory, "download", lambda here: cards)
    go = lambda text: (win.my_place.setText(text), win.on_my_place())
    go("JN33ad"); win.on_mesh_lookup()
    for _ in range(500):
        if win._mesh_job["done"]: break
        time.sleep(0.01)
    win._mesh_lookup_done()
    assert win.mesh_places.label("5066") == "Relais Faron" and set(win.cfg["mesh_directory"]["here"]) == {"lat", "lon"}
    before = win.mesh_places.changes
    go("43.12, 5.93")                                          # quelques kilomètres : la même liste convient, rien n'est refait
    assert win.mesh_places.label("5066") == "Relais Faron" and win.mesh_places.changes == before
    win.mesh_places.update({}, codes={"5066": time.time()}); assert len(win.mesh_places.points()) == 1
    go("JN18eu")
    assert win.mesh_places.label("5066") == "5066" and win.mesh_places.points() == []
    assert "mis de côté" in win.mesh_directory_info.text_ and win.cfg["mesh_directory"]["nodes"] == cards
    go("nulle part"); assert win.mesh_places.label("5066") == "5066"              # position incomprise : rien ne change
    go("JN33ad")                                 # de retour : il resert sans être relu
    assert win.mesh_places.label("5066") == "Relais Faron" and "1 relais proches" in win.mesh_directory_info.text_
    # lu par une version qui ne notait pas où : c'était ici
    win.cfg["mesh_directory"] = {"date": time.time(), "nodes": cards}; win._use_mesh_directory()
    assert abs(win.cfg["mesh_directory"]["here"]["lat"] - 43.146) < 0.01
    go(""); assert win.mesh_places.label("5066") == "Relais Faron"
    go("JN18eu"); assert win.mesh_places.label("5066") == "5066"
