import os
import subprocess
import tempfile

import numpy as np
import pytest

from radiolab.dsp import openacelp
from radiolab.dsp.openacelp import OpenACELPDecoder, serial_frame
from radiolab.dsp.tetra_voice import TetraVoiceDecoder


def test_serial_frame_contains_bfi_and_137_bit_words():
    bits = np.arange(137) % 2
    frame = serial_frame(bits, bfi=1)
    assert frame.dtype == np.dtype("<i2")
    assert frame.shape == (138,)
    assert frame[0] == 1
    assert np.array_equal(frame[1:], bits)


def test_serial_frame_validates_length_and_binary_values():
    with pytest.raises(ValueError):
        serial_frame(np.zeros(136, dtype=np.uint8))
    with pytest.raises(ValueError):
        serial_frame(np.full(137, 2, dtype=np.uint8))


def test_library_candidates_include_pyinstaller_locations(monkeypatch, tmp_path):
    bundle = tmp_path / "_internal"
    executable = tmp_path / "PyPhantom.exe"
    monkeypatch.setattr(openacelp.sys, "frozen", True, raising=False)
    monkeypatch.setattr(openacelp.sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(openacelp.sys, "executable", str(executable), raising=False)

    candidates = openacelp._library_candidates(None)
    bundled = str(bundle / "openacelp_adapter.dll")
    beside_executable = str(tmp_path / "openacelp_adapter.dll")
    assert bundled in candidates and beside_executable in candidates
    assert candidates.index(bundled) < candidates.index(beside_executable)


def test_library_candidates_keep_explicit_overrides(monkeypatch):
    monkeypatch.setenv("OPENACELP_ADAPTER", "environment.dll")
    assert openacelp._library_candidates(None) == ["environment.dll"]
    assert openacelp._library_candidates("explicit.dll") == ["explicit.dll"]


def test_openacelp_c_adapter_matches_cli():
    library = os.environ.get("OPENACELP_ADAPTER")
    executable = os.environ.get("OA_DECODE")
    if not library or not executable:
        pytest.skip("OpenACELP adapter and CLI not configured")
    bits = (np.arange(137) * 37 + 11) % 2
    with OpenACELPDecoder(library) as decoder:
        actual = decoder.decode_frame_pcm(bits, 0)
    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, "frame.ser")
        target = os.path.join(folder, "frame.raw")
        serial_frame(bits, 0).tofile(source)
        subprocess.run([executable, source, target], check=True, capture_output=True)
        expected = np.fromfile(target, dtype="<i2")
    assert np.array_equal(actual, expected)


def test_initial_bfi_conceals_silence():
    library = os.environ.get("OPENACELP_ADAPTER")
    if not library:
        pytest.skip("OpenACELP adapter not configured")
    with OpenACELPDecoder(library) as decoder:
        pcm = decoder.decode_frame_pcm(np.zeros(137, dtype=np.uint8), 1)
    assert pcm.shape == (240,)
    assert np.all(pcm == 0)


def test_voice_decoder_keeps_independent_timeslot_states(monkeypatch):
    import radiolab.dsp.tetra_voice as voice_module

    class FakeDecoder:
        instances = []

        def __init__(self):
            self.calls = []
            self.closed = False
            self.instances.append(self)

        def decode_frame(self, bits, bfi=0):
            self.calls.append((bits.copy(), bfi))
            return np.full(240, 0.25, dtype=np.float32)

        def close(self):
            self.closed = True

    FakeDecoder.instances.clear()
    monkeypatch.setattr(voice_module, "openacelp_available", lambda: True)
    monkeypatch.setattr(voice_module, "OpenACELPDecoder", FakeDecoder)
    decoder = TetraVoiceDecoder()
    decoder.set_enabled(True)
    bits = np.zeros(137, dtype=np.uint8)
    decoder.decode_frame(bits, 0, timeslot=1)
    decoder.decode_frame(bits, 1, timeslot=1)
    decoder.decode_frame(bits, 0, timeslot=2)
    assert len(FakeDecoder.instances) == 2
    assert [call[1] for call in FakeDecoder.instances[0].calls] == [0, 1]
    assert len(FakeDecoder.instances[1].calls) == 1
    decoder.close()
    assert all(instance.closed for instance in FakeDecoder.instances)
