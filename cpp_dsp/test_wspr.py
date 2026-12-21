"""Equivalence tests for the C++ WSPR decoder."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import wspr as py_wspr
import sdr_dsp_wspr as cpp_wspr


FS = 12500.0


def beacon(call, loc, dbm, f_audio, start_s, total_s=120.0):
    sym = py_wspr.encode(call, loc, dbm)
    t = np.arange(int(total_s * FS)) / FS
    k = np.floor((t - start_s) / py_wspr.SYMBOL_S).astype(np.int64)
    on = (k >= 0) & (k < py_wspr.SYMBOLS)
    f = f_audio + (sym[np.clip(k, 0, py_wspr.SYMBOLS - 1)] - 1.5) * py_wspr.TONE_HZ
    return np.where(on, np.cos(2 * np.pi * np.cumsum(f) / FS), 0.0)


def noise(n, snr_db, seed):
    sigma = np.sqrt(0.5 * 10 ** (-snr_db / 10) * (FS / 2) / 2500.0)
    return sigma * np.random.default_rng(seed).standard_normal(n)


def receive_cpp(audio):
    now = [0.0]
    decoder = cpp_wspr.WSPRDecoder(FS)
    out = []
    for i in range(0, len(audio), 4096):
        now[0] = (i + 4096) / FS
        out.extend(decoder.process(audio[i:i + 4096].astype(np.float32), now[0]))
    return decoder, out


def receive_python(audio):
    now = [0.0]
    out = []
    decoder = py_wspr.WSPRDecoder(FS, out.append, clock=lambda: now[0])
    decoder.threaded = False
    for i in range(0, len(audio), 4096):
        now[0] = (i + 4096) / FS
        decoder.process(audio[i:i + 4096].astype(np.float32))
    return decoder, [line.rstrip("\n") for line in out]


def test_message_coding_matches_python():
    for call, loc, dbm in (("F4ABC", "JN18", 23), ("K1JT", "FN20", 37),
                           ("DL0XYZ", "JO62", 0), ("G4AB", "IO91", 60)):
        py_bits = py_wspr.pack(call, loc, dbm)
        cpp_bits = cpp_wspr.pack(call, loc, dbm)
        assert list(py_bits) == list(cpp_bits)
        assert py_wspr.unpack(py_bits) == cpp_wspr.unpack(cpp_bits)
        assert np.array_equal(py_wspr.encode(call, loc, dbm), cpp_wspr.encode(call, loc, dbm))
        coded = np.array(py_wspr.convolve(py_bits + [0] * 31))
        assert list(coded) == list(cpp_wspr.convolve(cpp_bits + [0] * 31))
        soft = 3.0 * (2 * coded - 1.0)
        assert py_wspr.sequential_decode(soft) == cpp_wspr.sequential_decode(soft.tolist())
        flipped = soft.copy()
        flipped[[5, 40, 41, 90, 133]] *= -1
        assert py_wspr.sequential_decode(flipped) == cpp_wspr.sequential_decode(flipped.tolist())
    assert sorted(cpp_wspr.interleave()) == list(range(162))
    assert cpp_wspr.unpack([1] * 50) is None
    rng = np.random.default_rng(0)
    assert cpp_wspr.sequential_decode((4 * rng.standard_normal(162)).tolist()) is None


def test_clean_slot_matches_python():
    audio = beacon("F4ABC", "JN18", 23, 1480.0, 1.0).astype(np.float32)
    py_decoder, py_out = receive_python(audio)
    cpp_decoder, cpp_out = receive_cpp(audio)
    assert cpp_out == py_out
    assert cpp_decoder.decodes == py_decoder.decodes == 1
    assert "F4ABC" in cpp_out[0] and "JN18" in cpp_out[0] and "23 dBm" in cpp_out[0]


def test_two_noisy_beacons():
    a = beacon("F4ABC", "JN18", 23, 1480.0, 1.0)
    b = 0.7 * beacon("DL0XYZ", "JO62", 37, 1532.7, 1.6)
    audio = (a + b + noise(len(a), -10, 1)).astype(np.float32)
    decoder, out = receive_cpp(audio)
    assert decoder.decodes == 2
    assert any("F4ABC" in line and "JN18" in line and "23 dBm" in line for line in out)
    assert any("DL0XYZ" in line and "JO62" in line and "37 dBm" in line for line in out)


def test_noise_only_produces_no_message():
    audio = noise(int(120 * FS), -20, 2).astype(np.float32)
    decoder, out = receive_cpp(audio)
    assert decoder.decodes == 0
    assert out == []
