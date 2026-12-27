"""Thread d'acquisition : lit la source, émet spectre / IQ brut / audio / S-metre / FT8."""
from __future__ import annotations

import threading

import numpy as np
from PySide6.QtCore import Signal, QThread

from ..dsp import Demodulator, compute_spectrum_db, power_dbfs
from ..filters import PolyDDC, tetra_decim_for_fs
from ..ft8.decoder import FT4Decoder, FT8Decoder
from ..decoders import CTCSSDecoder, DCSDetector, Pocsag
from ..decoders.audiofx import AudioFX
from radiolab.dsp.filters import LinearResampler
from radiolab.dsp.tetra_voice_pipeline import TetraVoicePipeline
from radiolab.dsp.meshcore import MESH_CORE_RADIO_PRESET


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
        self.tetra_voice_enabled = False
        self.tetra_voice_pipeline = None
        self._tetra_voice_resampler = None
        self._tetra_fs = None
        self._tetra_ddc = None
        self._tetra_tick = 0
        self.digi = None
        self.digi_kind = None
        self.digi_center = 1500.0
        self.digi_shift = 170.0
        self.lora_spreading_factor = 7
        self.lora_cr = 4
        self.lora_preamble = 8
        self.lora_meshcore = False
        self._digi_tick = 0
        self.dec_names = set()
        self._decoders = {}
        self.audiofx = None
        self._dec_tick = 0
        self._dec_status = {}
        self._stop = False
        self._cfg_lock = threading.Lock()     # protege la config entre le thread Qt et run()

    def set_source(self, source, fs: float) -> None:
        with self._cfg_lock:
            self._set_source(source, fs)

    def _set_source(self, source, fs: float) -> None:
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
        with self._cfg_lock:
            self.tetra_enabled = bool(enabled)
        self.tetra_version = str(version)
        self.tetra_slot = int(slot)
        if enabled:
            self._make_tetra()
        else:
            self.tetra = None
            self._tetra_ddc = None
            if self.tetra_voice_pipeline is not None:
                self.tetra_voice_pipeline.close()
            self.tetra_voice_pipeline = None
            self._tetra_voice_resampler = None

    def set_tetra_slot(self, slot: int) -> None:
        with self._cfg_lock:
            self.tetra_slot = int(slot)
            if self.tetra is not None and hasattr(self.tetra, "set_timeslot"):
                self.tetra.set_timeslot(self.tetra_slot)
            if self.tetra_voice_pipeline is not None:
                self.tetra_voice_pipeline.set_timeslot(self.tetra_slot)

    def set_tetra_voice(self, enabled: bool) -> None:
        with self._cfg_lock:
            self.tetra_voice_enabled = bool(enabled)
            if self.tetra_voice_pipeline is not None:
                self.tetra_voice_pipeline.set_enabled(self.tetra_voice_enabled)

    def _make_tetra(self) -> None:
        """(Re)cree le decodeur TETRA sur le flux I/Q decime vers ~250 kS/s."""
        if self.tetra_voice_pipeline is not None:
            self.tetra_voice_pipeline.close()
        from ..decoders.tetra import TetraDecoder
        M = tetra_decim_for_fs(self.fs)
        fs_t = self.fs / M
        if M > 1:
            self._tetra_ddc = PolyDDC(self.fs, M, min(110e3, 0.45 * fs_t))
        else:
            self._tetra_ddc = None
        self.tetra = TetraDecoder(fs_t, callback=self._on_tetra_line)
        if hasattr(self.tetra, "set_timeslot"):
            self.tetra.set_timeslot(self.tetra_slot)
        self.tetra_voice_pipeline = TetraVoicePipeline(timeslot=self.tetra_slot)
        self.tetra_voice_pipeline.set_enabled(self.tetra_voice_enabled)
        self.tetra.voice_pipeline = self.tetra_voice_pipeline
        self._tetra_voice_resampler = LinearResampler(8000, self.audio_rate)
        self._tetra_fs = fs_t
        self._tetra_tick = 0

    def _on_tetra_line(self, line: str) -> None:
        line = str(line).strip()
        if line:
            self.tetraReady.emit(line)

    # ------------------------------------------------------- decodeurs numeriques (audio)
    def set_digi(self, kind, center=None, shift=None) -> None:
        """Decodeur 'digi' (radiolab.dsp.hfdigi.make_decoder) sur l'audio demodule.
        kind=None desactive. `center` = frequence audio du signal (1500 Hz pour WSPR...), `shift` = ecart RTTY."""
        from radiolab.dsp.hfdigi import make_decoder
        with self._cfg_lock:
            if self.demod.mode in ("LORA", "LORA_MESH"):
                from radiolab.dsp.lora import LoRaDecoder
                if self.demod.mode == "LORA_MESH":
                    config = {"bandwidth": MESH_CORE_RADIO_PRESET["bandwidth"],
                              "spreading_factor": MESH_CORE_RADIO_PRESET["spreading_factor"],
                              "cr": MESH_CORE_RADIO_PRESET["cr"],
                              "preamble": MESH_CORE_RADIO_PRESET["preamble"], "meshcore": True,
                              "also": MESH_CORE_RADIO_PRESET["also"]}
                else:
                    config = {"bandwidth": self.demod.bw, "spreading_factor": self.lora_spreading_factor,
                              "cr": self.lora_cr, "preamble": self.lora_preamble, "meshcore": self.lora_meshcore}
                self.digi_kind = "LORA"
                self.digi = LoRaDecoder(self.demod.fs_demod, emit=self._on_digi_line, **config)
                self._digi_tick = 0
                return
            if not kind:
                self.digi = None
                self.digi_kind = None
                return
            if center is not None:
                self.digi_center = float(center)
            if shift is not None:
                self.digi_shift = float(shift)
            self.digi_kind = str(kind)
            decoder_fs = self.demod.fs_demod if self.digi_kind == "M17" else float(self.out_rate)
            self.digi = make_decoder(self.digi_kind, decoder_fs, self.digi_center, self._on_digi_line,
                                     shift=self.digi_shift)
            if self.digi_kind == "M17" and self.digi is not None:
                self.digi.input_scale = 800.0
            self._digi_tick = 0

    def set_digi_center(self, center: float) -> None:
        if self.digi_kind:
            self.set_digi(self.digi_kind, float(center), shift=self.digi_shift)

    def set_lora_config(self, bandwidth=None, spreading_factor=None, cr=None, preamble=None, meshcore=None):
        with self._cfg_lock:
            if self.demod.mode == "LORA_MESH":
                raise ValueError("Le preset LORA_MESH est fixe ; utilise LORA pour une configuration personnalisée")
            if bandwidth is not None:
                self.demod.set_bw(float(bandwidth))
            if spreading_factor is not None:
                self.lora_spreading_factor = int(spreading_factor)
            if cr is not None:
                self.lora_cr = cr
            if preamble is not None:
                self.lora_preamble = preamble
            if meshcore is not None:
                self.lora_meshcore = bool(meshcore)
        if self.demod.mode == "LORA":
            self.set_digi("LORA", self.digi_center, self.digi_shift)

    def _on_digi_line(self, line: str) -> None:
        line = str(line).strip()
        if line:
            self.digiReady.emit(line)

    def set_ft8(self, enabled: bool, center: float = 1500.0, mode: str = "FT8") -> None:
        with self._cfg_lock:
            self.ft8_enabled = bool(enabled)
            self.ft8_center = float(center)
            self.ft8_mode = mode
            self._ft8_tick = 0
            if enabled:
                cls = FT4Decoder if mode == "FT4" else FT8Decoder
                # emit != None -> le decodage tourne dans le fil interne du decodeur :
                # la boucle d'acquisition n'est jamais bloquee par un try_decode() couteux
                self.ft8 = cls(self.out_rate, emit=self._on_ft8_line, center=self.ft8_center)
            else:
                self.ft8 = None

    def _on_ft8_line(self, line: str) -> None:
        line = str(line).strip()
        if line:
            self.ft8Ready.emit(line)

    def set_decoders(self, names) -> None:
        with self._cfg_lock:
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
        for name, dec in dict(self._decoders).items():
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

    def set_mode(self, mode: str, bw: float | None = None) -> None:
        with self._cfg_lock:
            self.demod.set_mode(mode, bw)
        if mode in ("LORA", "LORA_MESH"):
            self.set_digi("LORA", self.digi_center, self.digi_shift)
        elif self.digi_kind == "LORA":
            self.digi = None
            self.digi_kind = None
        elif self.digi_kind == "M17":
            self.set_digi(self.digi_kind, self.digi_center, self.digi_shift)

    def run(self) -> None:
        while not self._stop:
            with self._cfg_lock:                       # snapshot de la config (set_* viennent du thread Qt)
                source = self.source
                fs = float(self.fs)
                demod = self.demod
                tetra = self.tetra
                tetra_ddc = self._tetra_ddc
                tetra_voice_pipeline = self.tetra_voice_pipeline
                tetra_voice_enabled = self.tetra_voice_enabled
                tetra_voice_resampler = self._tetra_voice_resampler
                tetra_fs = self._tetra_fs
                digi = self.digi
                ft8 = self.ft8
                decoders = dict(self._decoders)
                audiofx = self.audiofx
            if source is None:
                self.msleep(50)
                continue
            block = max(1024, int(fs * self.block_s))  # recalcule a chaque tour : suit un changement de debit a chaud
            try:
                iq = source.read(block)
            except Exception as exc:
                self.infoReady.emit(f"Erreur lecture source : {exc}")
                self.msleep(200)
                continue
            if iq is None or len(iq) == 0:
                self.msleep(5)
                continue
            db = compute_spectrum_db(iq, 2048)
            self.spectrumReady.emit(db, float(source.center_freq), fs)
            if self.emit_iq:
                self.iqReady.emit(iq)
            tetra_voice_audio = np.zeros(0, dtype=np.float32)
            if tetra is not None:
                try:
                    z = tetra_ddc.process(iq) if tetra_ddc is not None else iq
                    if len(z):
                        tetra.process(z)
                        if tetra_voice_pipeline is not None:
                            take_bursts = getattr(tetra, "take_bursts", None)
                            if take_bursts is not None:
                                for burst in take_bursts():
                                    tetra_voice_pipeline.process_burst(burst)
                            if tetra_voice_enabled and tetra_fs:
                                count = int(round(len(z) * 8000.0 / tetra_fs))
                                pcm = tetra_voice_pipeline.read_audio(count)
                                tetra_voice_audio = tetra_voice_resampler.process(pcm)
                    self._tetra_tick += 1
                    if self._tetra_tick >= 40:
                        self._tetra_tick = 0
                        slots = ", ".join("TS%d:%d" % (k, v) for k, v in sorted(getattr(tetra, "slot_counts", {}).items()))
                        self.tetraStatus.emit(
                            "%s | BSCH ok %d / err %d | %s"
                            % (tetra.status(), getattr(tetra, "bsch_ok", 0), getattr(tetra, "bsch_bad", 0), slots)
                        )
                except Exception as exc:
                    self.infoReady.emit(f"Erreur TETRA : {exc}")
            audio = demod.process(iq)
            if len(audio):
                if audiofx is not None:
                    audio = audiofx.process(audio)
                use_tetra_voice = tetra_voice_enabled and len(tetra_voice_audio) > 0
                if self.audio_sink is not None and not use_tetra_voice:
                    self.audio_sink.push(audio)
                if self.emit_audio and not use_tetra_voice:
                    self.audioReady.emit(audio)
                for _name, dec in decoders.items():
                    try:
                        dec.process(audio)
                    except Exception:
                        pass
                if digi is not None:
                    try:
                        if self.digi_kind == "LORA" and demod.mode in ("LORA", "LORA_MESH") and demod.analysis_iq is not None:
                            digi.process(demod.analysis_iq)
                        elif self.digi_kind == "M17" and demod.mode == "NFM" and demod.discriminator_hz is not None:
                            digi.process(demod.discriminator_hz)
                        else:
                            digi.process(audio)
                    except Exception:
                        pass
                self._dec_tick += 1
                if self._dec_tick >= 20:
                    self._dec_tick = 0
                    self._report_decoders()
                    if digi is not None and hasattr(digi, "on_timer"):
                        try:
                            digi.on_timer()
                        except Exception:
                            pass
                if ft8 is not None:
                    ft8.process(audio)                 # met en file : le calcul tourne dans le fil interne du decodeur
                    self._ft8_tick += 1
                    if self._ft8_tick >= 20:
                        self._ft8_tick = 0
                        ft8.on_timer()                 # vide juste la sortie ; les lignes partent deja par ft8Ready
            if tetra_voice_enabled and len(tetra_voice_audio):
                if self.audio_sink is not None:
                    self.audio_sink.push(tetra_voice_audio)
                if self.emit_audio:
                    self.audioReady.emit(tetra_voice_audio)
            chan_db = getattr(demod, "last_chan_db", None)
            self.smeterReady.emit((chan_db if chan_db is not None else power_dbfs(iq)) + self.calibration_db)

    def stop(self) -> None:
        self._stop = True
