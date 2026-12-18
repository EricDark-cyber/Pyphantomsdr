"""Thread d'acquisition : lit la source, émet spectre / IQ brut / audio / S-metre / FT8."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal, QThread

from ..dsp import Demodulator, compute_spectrum_db, power_dbfs
from ..filters import PolyDDC, tetra_decim_for_fs
from ..ft8.decoder import FT4Decoder, FT8Decoder
from ..decoders import CTCSSDecoder, DCSDetector, Pocsag
from ..decoders.audiofx import AudioFX


class SdrWorker(QThread):
    spectrumReady = Signal(object, float, float)
    iqReady = Signal(object)
    audioReady = Signal(object)
    smeterReady = Signal(float)
    infoReady = Signal(str)
    ft8Ready = Signal(str)
    decReady = Signal(str)
    tetraReady = Signal(str)
    tetraStatus = Signal(str)
    digiReady = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.source = None
        self.fs = 1e6
        self.audio_rate = 48_000
        self.calibration_db = 0.0
        self.demod = Demodulator(self.fs, self.audio_rate)
        self.out_rate = self.demod.out_rate
        self.block_s = 0.025
        self.audio_sink = None
        self.emit_iq = False
        self.emit_audio = False
        self.ft8 = None
        self.ft8_enabled = False
        self.ft8_center = 1500.0
        self.ft8_mode = "FT8"
        self._ft8_tick = 0
        self.tetra = None
        self.tetra_enabled = False
        self.tetra_version = "Standard"
        self.tetra_slot = 0
        self._tetra_ddc = None
        self._tetra_tick = 0
        self.digi = None
        self.digi_kind = None
        self.digi_center = 1500.0
        self._digi_tick = 0
        self.dec_names = set()
        self._decoders = {}
        self.audiofx = None
        self._dec_tick = 0
        self._dec_status = {}
        self._stop = False

    def set_source(self, source, fs: float) -> None:
        self.source = source
        self.fs = float(fs)
        self.demod = Demodulator(self.fs, self.audio_rate, self.demod.mode, self.demod.bw)
        self.out_rate = self.demod.out_rate
        if self.ft8_enabled:
            self.set_ft8(True, self.ft8_center, self.ft8_mode)
        if self.tetra_enabled:
            self._make_tetra()
        if self.digi_kind:
            self.set_digi(self.digi_kind, self.digi_center)
        self._build_decoders()

    def set_tetra(self, enabled: bool, version: str = "Standard", slot: int = 0) -> None:
        self.tetra_enabled = bool(enabled)
        self.tetra_version = str(version)
        self.tetra_slot = int(slot)
        if enabled:
            self._make_tetra()
        else:
            self.tetra = None
            self._tetra_ddc = None

    def set_tetra_slot(self, slot: int) -> None:
        self.tetra_slot = int(slot)
        if self.tetra is not None and hasattr(self.tetra, "set_timeslot"):
            self.tetra.set_timeslot(self.tetra_slot)

    def _make_tetra(self) -> None:
        """(Re)cree le decodeur TETRA sur le flux I/Q decime vers ~250 kS/s."""
        from ..decoders.tetra import TetraDecoder
        cls = TetraDecoder
        if self.tetra_version.lower().startswith(("am\u00e9lior", "improved")):
            try:
                from radiolab.dsp.tetra_improved import TetraDecoder as ImprovedTetraDecoder
                cls = ImprovedTetraDecoder
            except Exception:
                cls = TetraDecoder
        M = tetra_decim_for_fs(self.fs)
        fs_t = self.fs / M
        if M > 1:
            self._tetra_ddc = PolyDDC(self.fs, M, min(110e3, 0.45 * fs_t))
        else:
            self._tetra_ddc = None
        self.tetra = cls(fs_t, callback=self._on_tetra_line)
        if hasattr(self.tetra, "set_timeslot"):
            self.tetra.set_timeslot(self.tetra_slot)
        self._tetra_tick = 0

    def _on_tetra_line(self, line: str) -> None:
        line = str(line).strip()
        if line:
            self.tetraReady.emit(line)

    # ------------------------------------------------------- decodeurs numeriques (audio)
    def set_digi(self, kind, center=None) -> None:
        """Decodeur 'digi' (radiolab.dsp.hfdigi.make_decoder) sur l'audio demodule.
        kind=None desactive. `center` = frequence audio du signal (1500 Hz pour WSPR...)."""
        from radiolab.dsp.hfdigi import make_decoder
        if not kind:
            self.digi = None
            self.digi_kind = None
            return
        if center is not None:
            self.digi_center = float(center)
        self.digi_kind = str(kind)
        self.digi = make_decoder(self.digi_kind, float(self.out_rate), self.digi_center, self._on_digi_line)
        self._digi_tick = 0

    def set_digi_center(self, center: float) -> None:
        if self.digi_kind:
            self.set_digi(self.digi_kind, float(center))

    def _on_digi_line(self, line: str) -> None:
        line = str(line).strip()
        if line:
            self.digiReady.emit(line)

    def set_ft8(self, enabled: bool, center: float = 1500.0, mode: str = "FT8") -> None:
        self.ft8_enabled = bool(enabled)
        self.ft8_center = float(center)
        self.ft8_mode = mode
        self._ft8_tick = 0
        if enabled:
            cls = FT4Decoder if mode == "FT4" else FT8Decoder
            self.ft8 = cls(self.out_rate, emit=None, center=self.ft8_center)
        else:
            self.ft8 = None

    def set_decoders(self, names) -> None:
        self.dec_names = set(names)
        self._build_decoders()

    def _build_decoders(self) -> None:
        self._decoders = {}
        self.audiofx = None
        self._dec_status = {}
        if not self.dec_names:
            return
        fs = float(self.out_rate)
        if "ctcss" in self.dec_names:
            self._decoders["ctcss"] = CTCSSDecoder(fs)
        if "dcs" in self.dec_names:
            self._decoders["dcs"] = DCSDetector(fs)
        if "pocsag" in self.dec_names:
            self._decoders["pocsag"] = Pocsag(fs, on_message=self._on_pocsag)
        if "notch50" in self.dec_names:
            fx = AudioFX(fs)
            fx.configure(notches=[(50.0, 40.0)])
            self.audiofx = fx

    def _on_pocsag(self, m) -> None:
        self.decReady.emit(f"POCSAG {m['baud']}b RIC {m['ric']}: {str(m['text'])[:60]}")

    def _report_decoders(self) -> None:
        for name, dec in self._decoders.items():
            if name == "ctcss":
                tone = dec.get_tone()
                s = f"CTCSS {tone:.1f} Hz" if tone else "CTCSS -"
            elif name == "dcs":
                lab = dec.label()
                s = f"DCS {lab}" if lab else "DCS -"
            else:
                continue
            if self._dec_status.get(name) != s:
                self._dec_status[name] = s
                self.decReady.emit(s)

    def run(self) -> None:
        block = max(1024, int(self.fs * self.block_s))
        while not self._stop:
            if self.source is None:
                self.msleep(50)
                continue
            try:
                iq = self.source.read(block)
            except Exception as exc:
                self.infoReady.emit(f"Erreur lecture source : {exc}")
                self.msleep(200)
                continue
            if iq is None or len(iq) == 0:
                self.msleep(5)
                continue
            db = compute_spectrum_db(iq, 2048)
            self.spectrumReady.emit(db, float(self.source.center_freq), self.fs)
            if self.emit_iq:
                self.iqReady.emit(iq)
            if self.tetra is not None:
                try:
                    z = self._tetra_ddc.process(iq) if self._tetra_ddc is not None else iq
                    if len(z):
                        self.tetra.process(z)
                    self._tetra_tick += 1
                    if self._tetra_tick >= 40:
                        self._tetra_tick = 0
                        t = self.tetra
                        slots = ", ".join("TS%d:%d" % (k, v) for k, v in sorted(getattr(t, "slot_counts", {}).items()))
                        self.tetraStatus.emit(
                            "%s | BSCH ok %d / err %d | %s"
                            % (t.status(), getattr(t, "bsch_ok", 0), getattr(t, "bsch_bad", 0), slots)
                        )
                except Exception as exc:
                    self.infoReady.emit(f"Erreur TETRA : {exc}")
            audio = self.demod.process(iq)
            if len(audio):
                if self.audiofx is not None:
                    audio = self.audiofx.process(audio)
                if self.audio_sink is not None:
                    self.audio_sink.push(audio)
                if self.emit_audio:
                    self.audioReady.emit(audio)
                for _name, dec in self._decoders.items():
                    try:
                        dec.process(audio)
                    except Exception:
                        pass
                if self.digi is not None:
                    try:
                        self.digi.process(audio)
                    except Exception:
                        pass
                self._dec_tick += 1
                if self._dec_tick >= 20:
                    self._dec_tick = 0
                    self._report_decoders()
                    if self.digi is not None and hasattr(self.digi, "on_timer"):
                        try:
                            self.digi.on_timer()
                        except Exception:
                            pass
                if self.ft8 is not None:
                    self.ft8.process(audio)
                    self._ft8_tick += 1
                    if self._ft8_tick >= 20:
                        self._ft8_tick = 0
                        try:
                            msg = self.ft8.try_decode()
                        except Exception:
                            msg = None
                        if msg:
                            self.ft8Ready.emit(msg)
            self.smeterReady.emit(power_dbfs(iq) + self.calibration_db)

    def stop(self) -> None:
        self._stop = True
