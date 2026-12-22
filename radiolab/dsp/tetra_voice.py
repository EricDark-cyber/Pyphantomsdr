"""Décodage vocal TETRA pour RadioLab.

Utilise OpenACELP (codec libre compatible ETSI EN 300 395-2)
si disponible, sinon utilise le décodeur ETSI sdecoder externe. Aucun faux audio n'est généré.
"""
import numpy as np
import subprocess
import os
import tempfile

from .openacelp import OpenACELPDecoder, openacelp_available, serial_frame


class TetraVoiceDecoder:
    """Décodeur vocal TETRA (ACELP)."""

    def __init__(self, fs=8000):
        self.fs = fs
        self.enabled = False
        self.decoder_path = None
        self.last_error = None
        self._find_decoder()
        self.audio_buf = []
        self._openacelp_decoders = {}
        self._openacelp_checked = False
        self._openacelp_available = False
        self.frame_bits = 137  # bits par trame ACELP
        self.frame_samples = 240  # échantillons par trame (30 ms @ 8 kHz)

    def _find_decoder(self):
        """Cherche un décodeur ACELP disponible."""
        candidates = [
            "sdecoder",
            "sdecoder.exe",
            os.path.expanduser("~/tetra/bin/sdecoder"),
            "/usr/local/bin/sdecoder",
            "/tetra/bin/sdecoder",
        ]
        # WSL path
        wsl_path = "wsl /tetra/bin/sdecoder"
        for c in candidates:
            if os.path.isfile(c) and os.access(c, os.X_OK):
                self.decoder_path = c
                return
        self.decoder_path = None

    @property
    def available(self):
        return self.decoder_path is not None or self._check_openacelp()

    def _check_openacelp(self):
        if not self._openacelp_checked:
            self._openacelp_checked = True
            try:
                self._openacelp_available = openacelp_available()
            except Exception as exc:
                self.last_error = str(exc)
        return self._openacelp_available

    def set_enabled(self, on):
        self.enabled = bool(on)

    def decode_frame(self, bits, bfi=0, timeslot=1):
        """Décode une trame de 137 bits avec son BFI et son timeslot."""
        if not self.enabled or len(bits) < self.frame_bits:
            return None
        frame = bits[:self.frame_bits]
        if self._check_openacelp():
            try:
                decoder = self._openacelp_decoders.get(timeslot)
                if decoder is None:
                    decoder = OpenACELPDecoder()
                    self._openacelp_decoders[timeslot] = decoder
                audio = decoder.decode_frame(frame, bfi)
                self.last_error = None
                return audio
            except Exception as exc:
                self.last_error = str(exc)
        if self.decoder_path:
            return self._decode_external(frame, bfi)
        return self._decode_simple(frame)

    def _decode_external(self, bits, bfi=0):
        """Utilise le décodeur externe ETSI sdecoder."""
        bit_path = None
        out_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".ser") as f:
                bit_path = f.name
                serial_frame(bits, bfi).tofile(f)
            out_path = bit_path + ".raw"
            if self.decoder_path.startswith("/tetra"):
                cmd = ["wsl", self.decoder_path, bit_path, out_path]
            else:
                cmd = [self.decoder_path, bit_path, out_path]
            completed = subprocess.run(cmd, capture_output=True, timeout=2)
            if completed.returncode != 0 or not os.path.exists(out_path):
                self.last_error = "sdecoder failed"
                return None
            audio = np.fromfile(out_path, dtype="<i2")
            if len(audio) != self.frame_samples:
                self.last_error = "sdecoder returned an invalid PCM frame"
                return None
            self.last_error = None
            return audio.astype(np.float32) / 32768.0
        except Exception as exc:
            self.last_error = str(exc)
            return None
        finally:
            for path in (out_path, bit_path):
                if path and os.path.exists(path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

    def _decode_simple(self, bits):
        """Pas de codec réel embarqué : on ne fabrique aucun faux audio."""
        self.last_error = "codec ACELP non disponible (sdecoder/OpenACELP requis)"
        return None

    def decode(self, bits):
        """Alias pour compatibilité."""
        return self.process_bits(bits)

    def process_frames(self, frames, timeslot=1):
        """Décode des paires (bits, bfi) en conservant l'état du timeslot."""
        if not self.enabled:
            return np.zeros(0, dtype=np.float32)
        audio_chunks = []
        for frame in frames:
            if isinstance(frame, tuple) and len(frame) == 2:
                bits, bfi = frame
            else:
                bits, bfi = frame, 0
            audio = self.decode_frame(bits, bfi, timeslot)
            if audio is not None:
                audio_chunks.append(audio)
        if audio_chunks:
            return np.concatenate(audio_chunks)
        return np.zeros(0, dtype=np.float32)

    def process_bits(self, bit_stream, bfi=0, timeslot=1):
        """Traite un flux de bits et retourne l'audio décodé."""
        frames = []
        for i in range(0, len(bit_stream) - self.frame_bits + 1, self.frame_bits):
            indicator = bfi
            if isinstance(bfi, (list, tuple, np.ndarray)) and np.ndim(bfi) > 0:
                indicator = bfi[i // self.frame_bits]
            frames.append((bit_stream[i:i + self.frame_bits], indicator))
        return self.process_frames(frames, timeslot)

    def close(self):
        for decoder in self._openacelp_decoders.values():
            decoder.close()
        self._openacelp_decoders.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
