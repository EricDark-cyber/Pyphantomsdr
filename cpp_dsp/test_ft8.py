"""Equivalence tests for the C++ FT8/FT4 CRC and tone synthesis."""
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import ft8 as py_ft8
from radiolab.dsp import ft8_crc as py_crc
from radiolab.dsp.ft8_unpack import pack_standard
import sdr_dsp_ft8 as cpp_ft8
import sdr_dsp_ft8_decoder as cpp_ft8_decoder


def test_crc14_official_vector_and_roundtrip():
    msg = [0] * 82
    for p in (3, 7, 44, 45, 46, 51, 61, 71):
        msg[p] = 1
    expected = [1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1]
    assert list(cpp_ft8.crc14(np.array(msg[:77], dtype=np.uint8))) == list(py_crc.crc14(msg[:77])) == expected
    m77 = pack_standard("CQ", "F1ABC", grid="JN18")
    arr = np.array(m77, dtype=np.uint8)
    assert np.array_equal(cpp_ft8.add_crc14(arr), np.array(py_crc.add_crc14(m77), dtype=np.uint8))
    assert cpp_ft8.check_crc14(cpp_ft8.add_crc14(arr))


def test_encode_tones_and_synthesis_all_modes():
    for c1, c2, grid in (("CQ", "F1ABC", "JN18"), ("K1ABC", "W9XYZ", "FN42"),
                         ("G4ABC/P", "PA9XYZ", "IO91")):
        m77 = pack_standard(c1, c2, grid=grid)
        arr = np.array(m77, dtype=np.uint8)
        for mode in ("FT8", "FT4"):
            expected_tones = py_ft8.encode_tones(m77, mode)
            actual_tones = cpp_ft8.encode_tones(arr, mode)
            assert np.array_equal(expected_tones, actual_tones)
            for gfsk in (True, False):
                expected = py_ft8.synth(expected_tones, 12500.0, 1234.5, mode, gfsk=gfsk)
                actual = cpp_ft8.synth(actual_tones, 12500.0, 1234.5, mode, gfsk)
                assert np.allclose(expected, actual, rtol=1e-6, atol=1e-6)


def test_python_modules_use_cpp():
    from radiolab.dsp import ft8, ft8_crc

    assert ft8_crc.crc14 is cpp_ft8.crc14
    assert ft8.encode_tones is cpp_ft8.encode_tones
    assert ft8.synth is cpp_ft8.synth
    m77 = pack_standard("CQ", "F1ABC", grid="JN18")
    tones = ft8.encode_tones(m77, "FT8")
    assert len(tones) == 79
    assert len(ft8.synth(tones, 12500.0, 1000.0, "FT8")) > 0


def test_one_pass_releases_gil():
    fs = 12000.0
    reference = py_ft8.FT8Decoder(fs, None, "FT8", threaded=False)
    decoder = cpp_ft8_decoder.FT8Demodulator(fs, "FT8", reference._cq_pos, reference._cq_val)
    signal = py_ft8.synth(py_ft8.encode_tones(pack_standard("CQ", "F1ABC", grid="JN18"), "FT8"),
                          fs, 1234.5, "FT8")
    audio = np.zeros(int(18 * fs), dtype=np.float32)
    start = int(fs)
    audio[start:start + len(signal)] += signal.astype(np.float32)
    done = threading.Event()
    errors = []

    def work():
        try:
            decoder.one_pass(audio)
        except Exception as error:
            errors.append(error)
        finally:
            done.set()

    worker = threading.Thread(target=work)
    worker.start()
    time.sleep(0.05)
    ticks = 0
    while not done.is_set():
        ticks += 1
        time.sleep(0.001)
    worker.join()
    assert not errors
    assert ticks > 10
