"""Fenetre principale de PyPhantom (inspire de l'UI de PhantomSDR-Plus)."""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLCDNumber,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import bookmarks as bm
from .. import config as cfgmod
from .. import device as devmod
from ..audio import AudioSink
from ..dsp import MODES, MODE_BW, s_unit_str
from ..recorder import AudioRecorder, IqRecorder
from .themes import theme_names
from .widgets import SpectrumWaterfall
from .worker import SdrWorker
from radiolab.scanner import Scanner
from radiolab.dsp.hfdigi import JS8_SUBMODES

SAMPLE_RATES = [250_000, 500_000, 1_000_000, 1_024_000, 1_800_000, 2_000_000, 2_048_000, 2_400_000, 2_500_000, 3_200_000, 10_000_000]

# Décodeurs "digi" exposés dans la GUI (radiolab.dsp.hfdigi.make_decoder).
# FT8/FT4 ont leur panneau dédié (avec réglage de l'offset) : ils ne sont pas repris ici.
DIGI_ITEMS = [
    ("RTTY automatique", "RTTY"), ("RTTY 45 bauds", "RTTY45"), ("RTTY 50 bauds", "RTTY50"), ("RTTY 75 bauds", "RTTY75"), ("PSK automatique", "PSK"), ("PSK31", "PSK31"), ("PSK63", "PSK63"), ("PSK125", "PSK125"),
    ("Morse (CW)", "CW"), ("Packet 300 (HF)", "PACKET300"), ("APRS 1200 (VHF)", "APRS1200"),
    ("AIS (navires)", "AIS"), ("ACARS (avions)", "ACARS"), ("HFDL (avions HF)", "HFDL"),
    ("Capteurs météo 433 MHz (dans RadioLab seulement)", "METEO433"), ("Radiosondes (dans RadioLab seulement)", "SONDE"),
    ("VDL2 : avions (dans RadioLab seulement)", "VDL2"),
    ("NAVTEX", "NAVTEX"), ("FAX météo", "FAX"), ("SSTV", "SSTV"), ("WSPR", "WSPR"),
    ("Hellschreiber", "HELL"), ("DCF77 (horaire)", "DCF77"), ("ALS162 (horaire)", "ALS162"),
    ("JS8Call Normal (signaux faibles)", "JS8"), ("JS8Call Fast", "JS8FAST"),
    ("JS8Call Turbo", "JS8TURBO"), ("JS8Call Slow", "JS8SLOW"), ("JS8Call Ultra", "JS8ULTRA"),
    ("JT65 (signaux faibles)", "JT65"),
    ("Olivia (format automatique)", "OLIVIA"), ("Contestia (format automatique)", "CONTESTIA"),
    # Ébauches : pas encore décodés (radiolab.dsp.hfdigi.DRAFTS) ; ils n'affichent rien d'inventé.
    ("M17 4-FSK (paquets et LSF, en NFM)", "M17"), ("D-Star (ébauche : ne décode pas encore)", "DSTAR"),
    ("DMR (ébauche : ne décode pas encore)", "DMR"), ("C4FM Yaesu (ébauche : ne décode pas encore)", "C4FM"),
    ("FLEX pagers (ébauche : ne décode pas encore)", "FLEX"),
    ("Golay 24,12 (ébauche : un code correcteur, pas un mode radio)", "GOLAY"),
]
# mode de réception conseillé par decodeur (comme radiolab.dsp.receiver)
DIGI_MODE_HINT = {
    "APRS1200": "NFM", "DMR": "NFM", "DSTAR": "NFM", "C4FM": "NFM", "AIS": "NFM", "SSTV": "NFM", "M17": "NFM",
    "ACARS": "AM", "HFDL": "USB", "CW": "CW",
}
DIGI_CENTER_DEFAULT = {"WSPR": 1500, "JS8": 1500, "JS8FAST": 1500, "JS8TURBO": 1500, "JS8SLOW": 1500, "JS8ULTRA": 1500,
                       "OLIVIA": 1500, "CONTESTIA": 1500}


class _ScanRx:
    """Vue 'rx' du scanner : niveau S-mètre alimenté par le signal smeterReady."""
    def __init__(self, win):
        self.win = win
        self.level_db = -200.0

    @property
    def mode(self):
        return self.win.mode_combo.currentText()


class _ScanRadio:
    """Adaptateur 'radio' pour radiolab.scanner.Scanner, piloté par la fenêtre
    (accord via freq_spin, mode via mode_combo, niveau via _on_smeter)."""
    def __init__(self, win):
        self.win = win
        self.rx = _ScanRx(win)

    @property
    def center_hz(self):
        return float(self.win.freq_spin.value() * 1e6)

    def tune(self, hz):
        hz = float(hz)
        self.win.freq_spin.blockSignals(True)
        self.win.freq_spin.setValue(hz / 1e6)
        self.win.freq_spin.blockSignals(False)
        self.win.view.set_center(hz)
        if self.win.source is not None:
            self.win.source.set_center_freq(hz)

    def set_mode(self, mode):
        if mode in MODES:
            self.win.mode_combo.setCurrentText(mode)


class MainWindow(QMainWindow):
    def __init__(self, iq_file: str | None = None, iq_rate: float = 1e6, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PyPhantom SDR (inspiré de PhantomSDR-Plus)")
        self.resize(1280, 800)
        self.cfg = cfgmod.load()
        self.bookmarks = bm.load()
        self.source = None
        self._refreshing = False
        self.iq_file = iq_file
        self.iq_rate = iq_rate
        self.iq_rec: IqRecorder | None = None
        self.wav_rec: AudioRecorder | None = None
        self.worker = SdrWorker()
        self._scan_radio = _ScanRadio(self)
        self.scanner = Scanner(self._scan_radio)
        self._scan_timer = QTimer(self)
        self._scan_timer.setInterval(50)
        self._scan_timer.timeout.connect(self._scan_tick)
        self.worker.audio_rate = int(self.cfg["audio_rate"])
        self.worker.calibration_db = float(self.cfg["calibration_db"])
        self.audio = AudioSink(int(self.cfg["audio_rate"]), float(self.cfg["volume"]), bool(self.cfg["muted"]))
        self.worker.audio_sink = self.audio
        self._build_ui()
        self._connect()
        self._restore_state()
        self._refresh_devices()
        self.statusBar().showMessage("Prêt. Choisissez une source puis START.")
        if self.iq_file:
            self.statusBar().showMessage(f"Source fichier IQ : {self.iq_file} ({self.iq_rate/1e6:g} MS/s)")
            self._start()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)

        # ---- barre de controle superieure, facon OpenWebRX (titre + grande frequence) ----
        topbar = QFrame()
        topbar.setObjectName("topbar")
        top_lay = QHBoxLayout(topbar)
        title = QLabel("PyPhantom SDR")
        title.setObjectName("apptitle")
        top_lay.addWidget(title)
        self.freq_lcd = QLCDNumber()
        self.freq_lcd.setDigitCount(12)
        self.freq_lcd.setMinimumWidth(160)
        top_lay.addWidget(self.freq_lcd)

        grid = QGridLayout()
        row = 0

        grid.addWidget(QLabel("Source :"), row, 0)
        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(220)
        grid.addWidget(self.device_combo, row, 1)
        self.btn_refresh = QPushButton("Lister")
        grid.addWidget(self.btn_refresh, row, 2)
        self.btn_open_iq = QPushButton("Fichier IQ…")
        grid.addWidget(self.btn_open_iq, row, 3)
        self.btn_start = QPushButton("START")
        self.btn_start.setCheckable(True)
        grid.addWidget(self.btn_start, row, 4)
        grid.addWidget(QLabel("Ech. (S/s) :"), row, 5)
        self.rate_combo = QComboBox()
        self.rate_combo.setEditable(True)
        for r in SAMPLE_RATES:
            self.rate_combo.addItem(f"{r:,}".replace(",", " "), r)
        grid.addWidget(self.rate_combo, row, 6)
        self.rate_label = QLabel("")
        grid.addWidget(self.rate_label, row, 7)
        row += 1

        grid.addWidget(QLabel("Fréquence :"), row, 0)
        self.freq_spin = QDoubleSpinBox()
        self.freq_spin.setDecimals(6)
        self.freq_spin.setSuffix(" MHz")
        self.freq_spin.setRange(0.0, 10_000.0)
        self.freq_spin.setSingleStep(0.001)
        self.freq_spin.setAccelerated(True)
        grid.addWidget(self.freq_spin, row, 1)
        grid.addWidget(QLabel("Mode :"), row, 2)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(MODES)
        grid.addWidget(self.mode_combo, row, 3)
        grid.addWidget(QLabel("Bande passante (Hz) :"), row, 4)
        self.bw_spin = QSpinBox()
        self.bw_spin.setRange(100, 500_000)
        self.bw_spin.setSingleStep(100)
        grid.addWidget(self.bw_spin, row, 5)
        grid.addWidget(QLabel("Zoom :"), row, 6)
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(1, 64)
        grid.addWidget(self.zoom_slider, row, 7)
        row += 1

        grid.addWidget(QLabel("Gain RF :"), row, 0)
        self.gain_slider = QSlider(Qt.Horizontal)
        self.gain_slider.setRange(0, 100)
        grid.addWidget(self.gain_slider, row, 1)
        self.agc_check = QCheckBox("AGC")
        grid.addWidget(self.agc_check, row, 2)
        self.gain_label = QLabel("")
        grid.addWidget(self.gain_label, row, 3)
        grid.addWidget(QLabel("Mode gain :"), row, 4)
        self.gain_mode_combo = QComboBox()
        self.gain_mode_combo.addItems(["Auto", "Linéarité", "Sensibilité"])
        grid.addWidget(self.gain_mode_combo, row, 5)
        self.spyverter_check = QCheckBox("Spyverter (+120 MHz)")
        grid.addWidget(self.spyverter_check, row, 6)
        self.bias_check = QCheckBox("Bias-tee (Spyverter)")
        grid.addWidget(self.bias_check, row, 7)
        row += 1

        grid.addWidget(QLabel("Volume :"), row, 0)
        self.vol_slider = QSlider(Qt.Horizontal)
        self.vol_slider.setRange(0, 100)
        grid.addWidget(self.vol_slider, row, 1)
        self.mute_check = QCheckBox("Muet")
        grid.addWidget(self.mute_check, row, 2)
        grid.addWidget(QLabel("Squelch (dB) :"), row, 3)
        self.squelch_slider = QSlider(Qt.Horizontal)
        self.squelch_slider.setRange(-120, 0)
        grid.addWidget(self.squelch_slider, row, 4, 1, 2)
        row += 1

        self.btn_rec_iq = QPushButton("● Rec IQ")
        self.btn_rec_iq.setCheckable(True)
        grid.addWidget(self.btn_rec_iq, row, 6)
        self.btn_rec_wav = QPushButton("● Rec audio")
        self.btn_rec_wav.setCheckable(True)
        grid.addWidget(self.btn_rec_wav, row, 7)
        self.bandplan_check = QCheckBox("Bandplan")
        grid.addWidget(self.bandplan_check, row, 0)
        grid.addWidget(QLabel("Thème :"), row, 1)
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(theme_names())
        grid.addWidget(self.theme_combo, row, 2)
        row += 1

        grid.addWidget(QLabel("Calibration (dB) :"), row, 0)
        self.calib_spin = QDoubleSpinBox()
        self.calib_spin.setRange(-100.0, 100.0)
        self.calib_spin.setSingleStep(1.0)
        grid.addWidget(self.calib_spin, row, 1)

        top_lay.addLayout(grid, stretch=1)
        root.addWidget(topbar)

        # ---- zone centrale : grande waterfall + panneaux lateraux a onglets (style OpenWebRX) ----
        body = QHBoxLayout()
        self.view = SpectrumWaterfall()
        body.addWidget(self.view, stretch=1)
        self.tabs = QTabWidget()
        self.tabs.setMaximumWidth(400)
        body.addWidget(self.tabs)
        root.addLayout(body, stretch=1)
        self.setCentralWidget(central)

        # S-metre dans la barre de statut (en bas), comme OpenWebRX
        self.smeter_bar = QProgressBar()
        self.smeter_bar.setRange(-140, -20)
        self.smeter_bar.setTextVisible(False)
        self.smeter_bar.setMaximumWidth(160)
        self.smeter_label = QLabel("--")
        self.statusBar().addPermanentWidget(self.smeter_label)
        self.statusBar().addPermanentWidget(self.smeter_bar)

        # ---- panneaux lateraux, presentes sous forme d'onglets ----
        dock_widget = QWidget()
        dv = QVBoxLayout(dock_widget)
        self.bm_list = QListWidget()
        dv.addWidget(self.bm_list)
        dh = QHBoxLayout()
        self.btn_bm_add = QPushButton("Ajouter la fréquence")
        self.btn_bm_del = QPushButton("Supprimer")
        dh.addWidget(self.btn_bm_add)
        dh.addWidget(self.btn_bm_del)
        dv.addLayout(dh)
        sh = QHBoxLayout()
        self.scan_check = QCheckBox("Scan favoris")
        sh.addWidget(self.scan_check)
        sh.addWidget(QLabel("seuil (dB) :"))
        self.scan_thr = QSpinBox()
        self.scan_thr.setRange(-140, -20)
        self.scan_thr.setValue(-80)
        sh.addWidget(self.scan_thr)
        dv.addLayout(sh)
        self.tabs.addTab(dock_widget, "Favoris")
        self._reload_bookmarks()

        ft8_widget = QWidget()
        fv = QVBoxLayout(ft8_widget)
        fh = QHBoxLayout()
        self.ft8_check = QCheckBox("Activer")
        fh.addWidget(self.ft8_check)
        fh.addWidget(QLabel("Mode :"))
        self.ft8_mode_combo = QComboBox()
        self.ft8_mode_combo.addItems(["FT8", "FT4"])
        fh.addWidget(self.ft8_mode_combo)
        fh.addWidget(QLabel("Offset (Hz) :"))
        self.ft8_offset = QSpinBox()
        self.ft8_offset.setRange(200, 3000)
        self.ft8_offset.setSingleStep(50)
        self.ft8_offset.setValue(1500)
        fh.addWidget(self.ft8_offset)
        fv.addLayout(fh)
        self.ft8_list = QListWidget()
        fv.addWidget(self.ft8_list)
        self.btn_ft8_clear = QPushButton("Effacer")
        fv.addWidget(self.btn_ft8_clear)
        self.tabs.addTab(ft8_widget, "FT8 / FT4")

        dec_widget = QWidget()
        dcv = QVBoxLayout(dec_widget)
        dch = QHBoxLayout()
        self.dec_ctcss_check = QCheckBox("CTCSS")
        self.dec_dcs_check = QCheckBox("DCS")
        self.dec_pocsag_check = QCheckBox("POCSAG")
        self.dec_notch50_check = QCheckBox("Notch 50 Hz")
        for w in (self.dec_ctcss_check, self.dec_dcs_check, self.dec_pocsag_check, self.dec_notch50_check):
            dch.addWidget(w)
        dcv.addLayout(dch)
        self.dec_list = QListWidget()
        dcv.addWidget(self.dec_list)
        self.btn_dec_clear = QPushButton("Effacer")
        dcv.addWidget(self.btn_dec_clear)
        self.tabs.addTab(dec_widget, "Décodeurs")

        tetra_widget = QWidget()
        tv = QVBoxLayout(tetra_widget)
        th = QHBoxLayout()
        self.tetra_check = QCheckBox("Activer")
        th.addWidget(self.tetra_check)
        th.addWidget(QLabel("Timeslot :"))
        self.tetra_slot_combo = QComboBox()
        self.tetra_slot_combo.addItems(["Auto", "TS1", "TS2", "TS3", "TS4"])
        th.addWidget(self.tetra_slot_combo)
        tv.addLayout(th)
        self.tetra_voice_check = QCheckBox("Voix ACELP (sdecoder ou OpenACELP requis)")
        self.tetra_voice_check.setEnabled(False)
        try:
            from ..decoders.tetra_voice import TetraVoiceDecoder
            self.tetra_voice_check.setEnabled(bool(TetraVoiceDecoder().available))
        except Exception:
            pass
        tv.addWidget(self.tetra_voice_check)
        self.tetra_status_label = QLabel("TETRA inactif — réglez la fréquence sur un canal TETRA (25 kHz)")
        tv.addWidget(self.tetra_status_label)
        self.tetra_list = QListWidget()
        tv.addWidget(self.tetra_list)
        self.btn_tetra_clear = QPushButton("Effacer")
        tv.addWidget(self.btn_tetra_clear)
        self.tabs.addTab(tetra_widget, "TETRA")

        digi_widget = QWidget()
        dv2 = QVBoxLayout(digi_widget)
        dh2 = QHBoxLayout()
        self.digi_check = QCheckBox("Activer")
        dh2.addWidget(self.digi_check)
        dh2.addWidget(QLabel("Décodeur :"))
        self.digi_kind_combo = QComboBox()
        for label, kind in DIGI_ITEMS:
            self.digi_kind_combo.addItem(label, kind)
        dh2.addWidget(self.digi_kind_combo)
        dh2.addWidget(QLabel("Centre (Hz) :"))
        self.digi_center = QSpinBox()
        self.digi_center.setRange(200, 3000)
        self.digi_center.setSingleStep(50)
        self.digi_center.setValue(1500)
        dh2.addWidget(self.digi_center)
        dh2.addWidget(QLabel("Shift RTTY (Hz) :"))
        self.digi_shift = QSpinBox()
        self.digi_shift.setRange(50, 2000)
        self.digi_shift.setSingleStep(10)
        self.digi_shift.setValue(170)
        dh2.addWidget(self.digi_shift)
        dv2.addLayout(dh2)
        self.digi_mode_info = QLabel("")
        self.digi_mode_info.setWordWrap(True)
        self.digi_mode_info.setVisible(False)
        dv2.addWidget(self.digi_mode_info)
        dv2.addWidget(QLabel("FT8 / FT4 : voir le panneau dédié « FT8 / FT4 » ci-dessus."))
        self.digi_list = QListWidget()
        dv2.addWidget(self.digi_list)
        self.btn_digi_clear = QPushButton("Effacer")
        dv2.addWidget(self.btn_digi_clear)
        self.tabs.addTab(digi_widget, "Numérique")

    def _connect(self) -> None:
        self.btn_refresh.clicked.connect(lambda _checked=False: self._refresh_devices(include_soapy=True))
        self.btn_open_iq.clicked.connect(self._open_iq_file)
        self.btn_start.clicked.connect(self._toggle_start)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        self.freq_spin.valueChanged.connect(self._on_freq_changed)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self.bw_spin.valueChanged.connect(self._on_bw_changed)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        self.gain_slider.valueChanged.connect(self._on_gain_changed)
        self.agc_check.toggled.connect(self._on_agc_toggled)
        self.gain_mode_combo.currentTextChanged.connect(self._on_gain_mode_changed)
        self.spyverter_check.toggled.connect(self._on_spyverter_toggled)
        self.bias_check.toggled.connect(self._on_bias_toggled)
        self.vol_slider.valueChanged.connect(self._on_vol_changed)
        self.mute_check.toggled.connect(self._on_mute_toggled)
        self.squelch_slider.valueChanged.connect(self._on_squelch_changed)
        self.calib_spin.valueChanged.connect(self._on_calib_changed)
        self.btn_rec_iq.toggled.connect(self._toggle_rec_iq)
        self.btn_rec_wav.toggled.connect(self._toggle_rec_wav)
        self.btn_bm_add.clicked.connect(self._bm_add_current)
        self.btn_bm_del.clicked.connect(self._bm_del_selected)
        self.bm_list.itemDoubleClicked.connect(self._bm_activate)
        self.view.tuneRequested.connect(self._on_tune_requested)
        self.worker.spectrumReady.connect(self._on_spectrum)
        self.worker.iqReady.connect(self._on_iq)
        self.worker.audioReady.connect(self._on_audio)
        self.worker.smeterReady.connect(self._on_smeter)
        self.worker.infoReady.connect(self.statusBar().showMessage)
        self.worker.ft8Ready.connect(self._on_ft8_msg)
        self.ft8_check.toggled.connect(self._on_ft8_toggled)
        self.ft8_offset.valueChanged.connect(self._on_ft8_offset)
        self.ft8_mode_combo.currentTextChanged.connect(self._on_ft8_mode)
        self.btn_ft8_clear.clicked.connect(self.ft8_list.clear)
        self.worker.decReady.connect(self._on_dec_msg)
        self.dec_ctcss_check.toggled.connect(self._on_dec_changed)
        self.dec_dcs_check.toggled.connect(self._on_dec_changed)
        self.dec_pocsag_check.toggled.connect(self._on_dec_changed)
        self.dec_notch50_check.toggled.connect(self._on_dec_changed)
        self.btn_dec_clear.clicked.connect(self.dec_list.clear)
        self.tetra_check.toggled.connect(self._on_tetra_toggled)
        self.tetra_slot_combo.currentIndexChanged.connect(self._on_tetra_slot)
        self.tetra_voice_check.toggled.connect(self._on_tetra_voice)
        self.btn_tetra_clear.clicked.connect(self.tetra_list.clear)
        self.worker.tetraReady.connect(self._on_tetra_msg)
        self.worker.tetraStatus.connect(self.tetra_status_label.setText)
        self.digi_check.toggled.connect(self._on_digi_toggled)
        self.digi_kind_combo.currentIndexChanged.connect(self._on_digi_kind)
        self.digi_center.valueChanged.connect(self._on_digi_center)
        self.digi_shift.valueChanged.connect(self._apply_digi)
        self.btn_digi_clear.clicked.connect(self.digi_list.clear)
        self.worker.digiReady.connect(self._on_digi_msg)
        self.freq_spin.valueChanged.connect(lambda mhz: self.freq_lcd.display(f"{mhz:.6f}"))
        self.scan_check.toggled.connect(self._on_scan_toggled)
        self.bandplan_check.toggled.connect(lambda on: self.view.set_bandplan_visible(on))
        self.theme_combo.currentTextChanged.connect(self.view.set_theme)
        self._setup_shortcuts()

    def _restore_state(self) -> None:
        c = self.cfg
        self.freq_spin.setValue(float(c["frequency_hz"]) / 1e6)
        self.mode_combo.setCurrentText(str(c["mode"]))
        self.bw_spin.setValue(int(c["bandwidth_hz"]))
        self.rate_combo.setCurrentIndex(0)
        for i in range(self.rate_combo.count()):
            if abs(self.rate_combo.itemData(i) - float(c["sample_rate"])) < 1:
                self.rate_combo.setCurrentIndex(i)
                break
        self.zoom_slider.setValue(int(c["zoom"]))
        self.gain_slider.setValue(int(c["gain"]))
        self.agc_check.setChecked(bool(c["agc"]))
        self.vol_slider.setValue(int(float(c["volume"]) * 100))
        self.mute_check.setChecked(bool(c["muted"]))
        self.squelch_slider.setValue(int(c["squelch_db"]))
        self.calib_spin.setValue(float(c["calibration_db"]))
        self.spyverter_check.setChecked(bool(c.get("spyverter", False)))
        self.bias_check.setChecked(bool(c.get("bias_tee", False)))
        gm = str(c.get("gain_mode", "Auto"))
        idx = self.gain_mode_combo.findText(gm)
        self.gain_mode_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.ft8_check.setChecked(bool(c.get("ft8_enabled", False)))
        self.ft8_offset.setValue(int(c.get("ft8_offset_hz", 1500)))
        fm = str(c.get("ft8_mode", "FT8"))
        fidx = self.ft8_mode_combo.findText(fm)
        self.ft8_mode_combo.setCurrentIndex(fidx if fidx >= 0 else 0)
        self.dec_ctcss_check.setChecked(bool(c.get("dec_ctcss", False)))
        self.dec_dcs_check.setChecked(bool(c.get("dec_dcs", False)))
        self.dec_pocsag_check.setChecked(bool(c.get("dec_pocsag", False)))
        self.dec_notch50_check.setChecked(bool(c.get("dec_notch50", False)))
        self.tetra_check.setChecked(bool(c.get("tetra_enabled", False)))
        self.tetra_slot_combo.setCurrentIndex(int(c.get("tetra_slot", 0)))
        self.digi_check.setChecked(bool(c.get("digi_enabled", False)))
        didx = int(c.get("digi_kind", 0))
        if 0 <= didx < self.digi_kind_combo.count():
            self.digi_kind_combo.setCurrentIndex(didx)
        self.digi_center.setValue(int(c.get("digi_center", 1500)))
        self.digi_shift.setValue(int(c.get("digi_shift", 170)))
        self.bandplan_check.setChecked(bool(c.get("bandplan", False)))
        tname = str(c.get("theme", "Default"))
        tidx = self.theme_combo.findText(tname)
        self.theme_combo.setCurrentIndex(tidx if tidx >= 0 else 0)
        self.scan_thr.setValue(int(c.get("scan_threshold_db", -80)))
        self.view.set_center(float(c["frequency_hz"]))
        self.view.set_zoom(float(c["zoom"]))

    def _refresh_devices(self, include_soapy: bool = False) -> None:
        """Liste les sources. Au demarrage on ne charge PAS SoapySDR/PothosSDR (charger
        uhd.dll de PothosSDR peut entrer en conflit avec libusb-1.0.dll et faire planter
        PyPhantom.exe : 'libusb_set_option introuvable dans uhd.dll') : on propose d'abord
        l'Airspy R2 natif (airspy.dll embarquee), et SoapySDR seulement sur demande."""
        self._refreshing = True
        self.device_combo.blockSignals(True)
        try:
            self.device_combo.clear()
            try:
                if devmod.airspy_available():
                    self.device_combo.addItem("Airspy R2 (natif, airspy.dll)", {"driver": "airspy"})
            except Exception:
                pass
            if include_soapy or os.environ.get("PYPHANTOM_SOAPY", "").lower() in ("1", "true", "yes", "on"):
                try:
                    devs = devmod.list_devices()
                except Exception as exc:
                    self.device_combo.addItem("(SoapySDR indisponible — voir README)", None)
                    self.statusBar().showMessage(str(exc))
                    devs = []
                for d in devs:
                    self.device_combo.addItem(d["label"], d["args"])
                if not devs:
                    self.device_combo.addItem("(aucun récepteur SoapySDR détecté)", None)
            else:
                self.device_combo.addItem("(Lister les récepteurs SoapySDR…)", {"driver": "__list_soapy__"})
            if self.device_combo.count() == 0:
                self.device_combo.addItem("(aucun récepteur détecté)", None)
        finally:
            self.device_combo.blockSignals(False)
            self._refreshing = False

    def _on_device_changed(self, _idx: int) -> None:
        if getattr(self, "_refreshing", False):
            return
        args = self.device_combo.currentData()
        if not args:
            return
        if args.get("driver") == "__list_soapy__":
            self._refresh_devices(include_soapy=True)
            return
        try:
            if args.get("driver") == "airspy":
                rates = [float(r) for r in SAMPLE_RATES if r in devmod.AIRSPY_RATES] or [float(r) for r in devmod.AIRSPY_RATES]
            else:
                probe = devmod.SdrDevice(args)
                rates = probe.supported_sample_rates(SAMPLE_RATES)
                probe.close()
        except Exception:
            return
        current = float(self.rate_combo.currentData() or 0)
        self.rate_combo.clear()
        for r in rates:
            self.rate_combo.addItem(f"{r:,}".replace(",", " "), r)
        for i in range(self.rate_combo.count()):
            if abs(self.rate_combo.itemData(i) - current) < 1:
                self.rate_combo.setCurrentIndex(i)
                break

    def _on_spyverter_toggled(self, on: bool) -> None:
        if self.source is not None and hasattr(self.source, "lo_offset"):
            self.source.lo_offset = 120_000_000.0 if on else 0.0
            self.source.set_center_freq(self.freq_spin.value() * 1e6)

    def _on_bias_toggled(self, on: bool) -> None:
        if self.source is not None and hasattr(self.source, "set_bias_tee"):
            self.source.set_bias_tee(on)

    def _on_gain_mode_changed(self, mode: str) -> None:
        if self.source is not None and hasattr(self.source, "set_gain_mode"):
            if mode == "Linéarité":
                self.source.set_gain_mode("linearity")
            elif mode == "Sensibilité":
                self.source.set_gain_mode("sensitivity")

    def _open_iq_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir un fichier IQ .cf32", "", "IQ CF32 (*.cf32);;Tous (*)")
        if path:
            self.iq_file = path
            self.device_combo.setCurrentIndex(-1)
            self.statusBar().showMessage(f"Fichier IQ sélectionné : {os.path.basename(path)}")

    def _toggle_start(self) -> None:
        if self.btn_start.isChecked():
            self._start()
        else:
            self._stop()

    def _start(self) -> None:
        rate = float(self.rate_combo.currentData() or self.iq_rate)
        freq = self.freq_spin.value() * 1e6
        try:
            if self.iq_file:
                self.source = devmod.IqFileSource(self.iq_file, self.iq_rate if self.iq_file else rate)
                self.source.sample_rate = self.iq_rate
                rate = self.iq_rate
            else:
                args = self.device_combo.currentData()
                if args is None:
                    raise RuntimeError("Aucun récepteur sélectionné. Branchez un dongle ou choisissez un fichier IQ.")
                if args.get("driver") == "__list_soapy__":
                    self._refresh_devices(include_soapy=True)
                    raise RuntimeError("Choisissez une source dans la liste (Lister pour les récepteurs SoapySDR).")
                if args.get("driver") == "airspy":
                    self.source = devmod.AirspyDevice()          # natif airspy.dll, sans PothosSDR
                else:
                    self.source = devmod.SdrDevice(args)
                self.source.lo_offset = 120_000_000.0 if self.spyverter_check.isChecked() else 0.0
                gm = self.gain_mode_combo.currentText()
                if gm == "Linéarité":
                    self.source.set_gain_mode("linearity")
                elif gm == "Sensibilité":
                    self.source.set_gain_mode("sensitivity")
                self.source.set_bias_tee(self.bias_check.isChecked())
                self.source.setup(rate, freq, self.gain_slider.value() / 100.0)
                self.source.set_agc(self.agc_check.isChecked())
                rate = self.source.sample_rate
                freq = self.source.center_freq
                self.freq_spin.blockSignals(True)
                self.freq_spin.setValue(freq / 1e6)
                self.freq_spin.blockSignals(False)
            self.source.set_center_freq(freq)
        except Exception as exc:
            QMessageBox.warning(self, "Erreur", str(exc))
            self.btn_start.setChecked(False)
            return
        self.worker.set_source(self.source, rate)
        self._apply_ft8()
        self._apply_decoders()
        self._apply_tetra()
        self._apply_digi()
        out_rate = int(round(self.worker.out_rate))
        if self.audio.rate != out_rate:
            vol, muted = self.audio.volume, self.audio.muted
            self.audio.close()
            self.audio = AudioSink(out_rate, vol, muted)
            self.worker.audio_sink = self.audio
        self.worker.set_mode(self.mode_combo.currentText(), float(self.bw_spin.value()))
        self.worker.demod.squelch_db = float(self.squelch_slider.value())
        self.worker.demod.agc_enabled = True
        self.worker.start()
        self.view.fs = rate
        self.view.set_zoom(float(self.zoom_slider.value()))
        self.rate_label.setText(f"{rate/1e6:.3f} MS/s")
        self.btn_start.setText("STOP")
        self.statusBar().showMessage("Réception en cours…")

    def _stop(self) -> None:
        self.worker.stop()
        self.worker.wait(2000)
        if self.scanner.active:
            self.scanner.stop()
            self._scan_timer.stop()
            self.scan_check.setChecked(False)
        if self.source is not None:
            self.source.close()
            self.source = None
        self._stop_rec_iq()
        self._stop_rec_wav()
        self.btn_start.setChecked(False)
        self.btn_start.setText("START")
        self.statusBar().showMessage("Arrêté.")

    def _on_freq_changed(self, mhz: float) -> None:
        freq = mhz * 1e6
        self.view.set_center(freq)
        if self.source is not None:
            self.source.set_center_freq(freq)

    def _on_tune_requested(self, freq: float) -> None:
        self.freq_spin.blockSignals(True)
        self.freq_spin.setValue(freq / 1e6)
        self.freq_spin.blockSignals(False)
        if self.source is not None:
            self.source.set_center_freq(freq)

    def _on_mode_changed(self, mode: str) -> None:
        self.bw_spin.blockSignals(True)
        self.bw_spin.setValue(int(MODE_BW.get(mode, 12_000)))
        self.bw_spin.blockSignals(False)
        self.worker.set_mode(mode, MODE_BW.get(mode, 12_000))

    def _on_bw_changed(self, bw: int) -> None:
        self.worker.demod.set_bw(float(bw))

    def _on_zoom_changed(self, z: int) -> None:
        self.view.set_zoom(float(z))

    def _on_gain_changed(self, v: int) -> None:
        if self.source is not None and not self.agc_check.isChecked():
            if hasattr(self.source, "set_gain_fraction"):
                self.source.set_gain_fraction(v / 100.0)
            else:
                self.source.set_gain(v)
            self.gain_label.setText(f"{v} %")

    def _on_agc_toggled(self, on: bool) -> None:
        if self.source is not None:
            self.source.set_agc(on)

    def _on_vol_changed(self, v: int) -> None:
        self.audio.volume = v / 100.0

    def _on_mute_toggled(self, on: bool) -> None:
        self.audio.muted = on

    def _on_squelch_changed(self, v: int) -> None:
        self.worker.demod.squelch_db = float(v)

    def _on_calib_changed(self, v: float) -> None:
        self.worker.calibration_db = float(v)

    def _on_spectrum(self, db, center: float, fs: float) -> None:
        self.view.update_spectrum(np.asarray(db), center, fs)

    def _on_iq(self, iq) -> None:
        if self.iq_rec is not None:
            self.iq_rec.write(iq)

    def _on_audio(self, audio) -> None:
        self.audio.push(audio)
        if self.wav_rec is not None:
            self.wav_rec.write(audio)

    def _on_smeter(self, dbm: float) -> None:
        v = int(np.clip(dbm, -140, -20))
        self.smeter_bar.setValue(v)
        self.smeter_label.setText(f"{s_unit_str(dbm, self.freq_spin.value())}  ({dbm:.0f} dBm)")
        self._scan_radio.rx.level_db = float(dbm)

    # ---------------------------------------------------------- scanner des favoris
    def _on_scan_toggled(self, on: bool) -> None:
        if on:
            channels = [(float(b["frequency"]), b.get("mode")) for b in self.bookmarks]
            if not channels:
                QMessageBox.information(self, "Scan", "Ajoutez d'abord des favoris (fréquences) à parcourir.")
                self.scan_check.setChecked(False)
                return
            self.scanner.dwell, self.scanner.hang = 0.4, 3.0
            self.scanner.start(channels, float(self.scan_thr.value()))
            self._scan_timer.start()
            self.statusBar().showMessage(f"Scan de {len(channels)} favoris (seuil {self.scan_thr.value()} dB)…")
        else:
            self.scanner.stop()
            self._scan_timer.stop()
            self.statusBar().showMessage("Scan arrêté.")

    def _scan_tick(self) -> None:
        if not self.scanner.active:
            return
        self.scanner.tick()
        hz, _mode = self.scanner.channels[self.scanner.index]
        self.statusBar().showMessage(
            f"Scan {self.scanner.index + 1}/{len(self.scanner.channels)} : {hz/1e6:.6f} MHz"
            + (" — SIGNAL !" if self.scanner.holding else "")
        )

    # --------------------------------------------------- raccourcis clavier (style OpenWebRX)
    def _setup_shortcuts(self) -> None:
        from PySide6.QtGui import QKeySequence, QShortcut
        self._shortcuts = []

        def add(key, fn):
            s = QShortcut(QKeySequence(key), self)
            s.activated.connect(fn)
            self._shortcuts.append(s)

        add("F1", self._show_help)
        add("Left", lambda: self._nudge(-1))
        add("Right", lambda: self._nudge(1))
        add("+", lambda: self.zoom_slider.setValue(self.zoom_slider.value() + 1))
        add("-", lambda: self.zoom_slider.setValue(self.zoom_slider.value() - 1))
        add("M", lambda: self.mute_check.setChecked(not self.mute_check.isChecked()))
        add("B", lambda: self.bandplan_check.setChecked(not self.bandplan_check.isChecked()))
        add("Space", self._space_toggle)

    def _nudge(self, direction: int) -> None:
        step = max(1e3, self.view.span / 100.0)
        self.freq_spin.setValue(self.freq_spin.value() + direction * step / 1e6)

    def _space_toggle(self) -> None:
        self.btn_start.setChecked(not self.btn_start.isChecked())
        self._toggle_start()

    def _show_help(self) -> None:
        QMessageBox.information(
            self,
            "Raccourcis clavier",
            "F1 : cette aide\n"
            "← / → : accorder de ±(span/100, min 1 kHz)\n"
            "+ / - : zoom waterfall\n"
            "M : muet on/off\n"
            "B : ruban de plan de bandes on/off\n"
            "Espace : START / STOP\n"
            "Clic sur le spectre : accorder à cette fréquence\n"
            "Molette sur le spectre : zoom autour du pointeur",
        )

    def _apply_ft8(self) -> None:
        self.worker.set_ft8(
            self.ft8_check.isChecked(),
            float(self.ft8_offset.value()),
            self.ft8_mode_combo.currentText(),
        )

    def _on_ft8_toggled(self, on: bool) -> None:
        self._apply_ft8()
        self.statusBar().showMessage("Decodeur FT8 actif." if on else "Decodeur FT8 desactive.")

    def _on_ft8_offset(self, v: int) -> None:
        self.worker.ft8_center = float(v)
        if self.worker.ft8 is not None:
            self.worker.ft8.center = float(v)

    def _on_ft8_mode(self, _mode: str) -> None:
        self._apply_ft8()

    def _on_ft8_msg(self, msg: str) -> None:
        self.ft8_list.insertItem(0, QListWidgetItem(f"{datetime.now():%H:%M:%S}  {msg}"))
        while self.ft8_list.count() > 200:
            self.ft8_list.takeItem(self.ft8_list.count() - 1)
        self.statusBar().showMessage(f"FT8 : {msg}")

    def _apply_decoders(self) -> None:
        names = set()
        if self.dec_ctcss_check.isChecked():
            names.add("ctcss")
        if self.dec_dcs_check.isChecked():
            names.add("dcs")
        if self.dec_pocsag_check.isChecked():
            names.add("pocsag")
        if self.dec_notch50_check.isChecked():
            names.add("notch50")
        self.worker.set_decoders(names)

    def _apply_tetra(self) -> None:
        self.worker.set_tetra(
            self.tetra_check.isChecked(),
            slot=self.tetra_slot_combo.currentIndex(),
        )
        self.worker.set_tetra_voice(self.tetra_voice_check.isChecked())

    def _on_tetra_toggled(self, on: bool) -> None:
        self._apply_tetra()
        self.statusBar().showMessage(
            "Décodeur TETRA actif (flux I/Q décimé vers 250 kS/s)." if on else "Décodeur TETRA désactivé."
        )

    def _on_tetra_slot(self, idx: int) -> None:
        self.worker.set_tetra_slot(idx)

    def _on_tetra_voice(self, on: bool) -> None:
        self.worker.set_tetra_voice(on)

    def _on_tetra_msg(self, msg: str) -> None:
        self.tetra_list.insertItem(0, QListWidgetItem(f"{datetime.now():%H:%M:%S}  {msg}"))
        while self.tetra_list.count() > 200:
            self.tetra_list.takeItem(self.tetra_list.count() - 1)
        self.statusBar().showMessage(f"TETRA : {msg}")

    def _update_digi_info(self) -> None:
        kind = self.digi_kind_combo.currentData()
        if kind not in JS8_SUBMODES:
            self.digi_mode_info.setText("")
            self.digi_mode_info.setVisible(False)
            return
        from radiolab.dsp.js8 import format_mode_info
        active = bool(self.digi_check.isChecked() and self.worker.digi is not None and self.worker.digi_kind == kind)
        self.digi_mode_info.setText(format_mode_info(JS8_SUBMODES[kind], self.digi_center.value(), active=active))
        self.digi_mode_info.setVisible(True)

    def _apply_digi(self, *_) -> None:
        kind = self.digi_kind_combo.currentData() if self.digi_check.isChecked() else None
        self.worker.set_digi(kind, float(self.digi_center.value()), float(self.digi_shift.value()))
        self._update_digi_info()

    def _on_digi_toggled(self, on: bool) -> None:
        self._apply_digi()
        self.statusBar().showMessage("Décodeur numérique actif." if on else "Décodeur numérique désactivé.")

    def _on_digi_kind(self, idx: int) -> None:
        kind = self.digi_kind_combo.itemData(idx)
        if not kind:
            self._update_digi_info()
            return
        # centre par défaut : 1500 Hz pour WSPR et JS8, 1000 Hz sinon (comme RadioLab)
        self.digi_center.blockSignals(True)
        self.digi_center.setValue(DIGI_CENTER_DEFAULT.get(kind, 1000))
        self.digi_center.blockSignals(False)
        # mode de réception conseillé
        hint = DIGI_MODE_HINT.get(kind, "USB")
        if hint in MODES:
            self.mode_combo.setCurrentText(hint)
        self._apply_digi()

    def _on_digi_center(self, v: int) -> None:
        self.worker.set_digi_center(float(v))
        self._update_digi_info()

    def _on_digi_msg(self, msg: str) -> None:
        self.digi_list.insertItem(0, QListWidgetItem(f"{datetime.now():%H:%M:%S}  {msg}"))
        while self.digi_list.count() > 200:
            self.digi_list.takeItem(self.digi_list.count() - 1)
        self.statusBar().showMessage(msg)

    def _on_dec_changed(self, _on: bool) -> None:
        self._apply_decoders()

    def _on_dec_msg(self, msg: str) -> None:
        self.dec_list.insertItem(0, QListWidgetItem(f"{datetime.now():%H:%M:%S}  {msg}"))
        while self.dec_list.count() > 200:
            self.dec_list.takeItem(self.dec_list.count() - 1)
        self.statusBar().showMessage(msg)

    def _toggle_rec_iq(self, on: bool) -> None:
        if on:
            path, _ = QFileDialog.getSaveFileName(self, "Enregistrer l'IQ", "recording.cf32", "IQ CF32 (*.cf32)")
            if not path:
                self.btn_rec_iq.setChecked(False)
                return
            freq = self.freq_spin.value() * 1e6
            rate = self.source.sample_rate if self.source else float(self.rate_combo.currentData())
            self.iq_rec = IqRecorder(path, freq, rate)
            self.worker.emit_iq = True
            self.statusBar().showMessage(f"Enregistrement IQ : {path}")
        else:
            self._stop_rec_iq()

    def _stop_rec_iq(self) -> None:
        if self.iq_rec is not None:
            self.iq_rec.close()
            self.iq_rec = None
        self.worker.emit_iq = False
        self.btn_rec_iq.setChecked(False)

    def _toggle_rec_wav(self, on: bool) -> None:
        if on:
            path, _ = QFileDialog.getSaveFileName(self, "Enregistrer l'audio", "recording.wav", "WAV (*.wav)")
            if not path:
                self.btn_rec_wav.setChecked(False)
                return
            self.wav_rec = AudioRecorder(path, int(round(self.worker.out_rate)))
            self.worker.emit_audio = True
            self.statusBar().showMessage(f"Enregistrement audio : {path}")
        else:
            self._stop_rec_wav()

    def _stop_rec_wav(self) -> None:
        if self.wav_rec is not None:
            self.wav_rec.close()
            self.wav_rec = None
        self.worker.emit_audio = False
        self.btn_rec_wav.setChecked(False)

    def _reload_bookmarks(self) -> None:
        self.bm_list.clear()
        for b in self.bookmarks:
            item = QListWidgetItem(f"{b['frequency']/1e6:.6f} MHz — {b['name']} [{b.get('mode','NFM')}]")
            item.setData(Qt.UserRole, b)
            self.bm_list.addItem(item)

    def _bm_add_current(self) -> None:
        name, ok = QInputDialog.getText(self, "Favori", "Nom :", text=f"{self.freq_spin.value():.6f} MHz")
        if not ok or not name:
            return
        self.bookmarks.append(
            {"frequency": self.freq_spin.value() * 1e6, "name": name, "mode": self.mode_combo.currentText()}
        )
        bm.save(self.bookmarks)
        self._reload_bookmarks()

    def _bm_del_selected(self) -> None:
        item = self.bm_list.currentItem()
        if item is None:
            return
        b = item.data(Qt.UserRole)
        self.bookmarks = [x for x in self.bookmarks if x is not b]
        bm.save(self.bookmarks)
        self._reload_bookmarks()

    def _bm_activate(self, item: QListWidgetItem) -> None:
        b = item.data(Qt.UserRole)
        self.freq_spin.setValue(float(b["frequency"]) / 1e6)
        mode = b.get("mode")
        if mode in MODES:
            self.mode_combo.setCurrentText(mode)

    def closeEvent(self, ev) -> None:
        self.cfg.update(
            {
                "frequency_hz": self.freq_spin.value() * 1e6,
                "mode": self.mode_combo.currentText(),
                "bandwidth_hz": self.bw_spin.value(),
                "sample_rate": float(self.rate_combo.currentData() or 1e6),
                "gain": self.gain_slider.value(),
                "agc": self.agc_check.isChecked(),
                "volume": self.vol_slider.value() / 100.0,
                "muted": self.mute_check.isChecked(),
                "squelch_db": self.squelch_slider.value(),
                "zoom": self.zoom_slider.value(),
                "calibration_db": self.calib_spin.value(),
                "spyverter": self.spyverter_check.isChecked(),
                "bias_tee": self.bias_check.isChecked(),
                "gain_mode": self.gain_mode_combo.currentText(),
                "ft8_enabled": self.ft8_check.isChecked(),
                "ft8_offset_hz": self.ft8_offset.value(),
                "ft8_mode": self.ft8_mode_combo.currentText(),
                "dec_ctcss": self.dec_ctcss_check.isChecked(),
                "dec_dcs": self.dec_dcs_check.isChecked(),
                "dec_pocsag": self.dec_pocsag_check.isChecked(),
                "dec_notch50": self.dec_notch50_check.isChecked(),
                "tetra_enabled": self.tetra_check.isChecked(),
                "tetra_slot": self.tetra_slot_combo.currentIndex(),
                "digi_enabled": self.digi_check.isChecked(),
                "digi_kind": self.digi_kind_combo.currentIndex(),
                "digi_center": self.digi_center.value(),
                "digi_shift": self.digi_shift.value(),
                "bandplan": self.bandplan_check.isChecked(),
                "theme": self.theme_combo.currentText(),
                "scan_threshold_db": self.scan_thr.value(),
            }
        )
        cfgmod.save(self.cfg)
        bm.save(self.bookmarks)
        self._stop()
        self.audio.close()
        super().closeEvent(ev)
