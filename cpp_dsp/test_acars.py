"""Equivalence tests for the C++ ACARS decoder."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import acars
import sdr_dsp_acars


FS = 12500.0
TEXT = "M02AAF1234 #DFB/REPORT TEST 123 OIL PRESS OK"


def audio_for(bits, noise=True):
    rng = np.random.default_rng(1)
    audio = np.concatenate([
        np.zeros(600, dtype=np.float32), acars.modulate(bits, FS), np.zeros(600, dtype=np.float32)
    ])
    if noise:
        audio = audio + 0.1 * rng.standard_normal(len(audio)).astype(np.float32)
    return audio


def test_reference_frame_matches_python():
    bits = acars.encode(".F-GKXA", "H1", "3", TEXT)
    audio = audio_for(bits)
    expected = []
    python_decoder = acars.ACARSDecoder(FS, expected.append)
    cpp_decoder = sdr_dsp_acars.ACARSDecoder(FS)
    actual = []
    for i in range(0, len(audio), 2048):
        python_decoder.process(audio[i:i + 2048].astype(np.float32))
        actual += cpp_decoder.process(audio[i:i + 2048].astype(np.float32))
    assert len(expected) == len(actual) == 1
    for key in ("mode", "registration", "ack", "label", "block", "text", "crc_ok"):
        assert expected[0][key] == actual[0][key]


def test_bad_block_and_parity_are_rejected():
    bits = acars.encode(".F-GKXA", "H1", "3", TEXT)
    bad_block = list(bits)
    k = 128 + 8 * 5 + 8 * 20
    bad_block[k] ^= 1
    bad_block[k + 1] ^= 1
    decoder = sdr_dsp_acars.ACARSDecoder(FS)
    assert decoder.process(acars.modulate(bad_block, FS).astype(np.float32)) == []
    decoder.process(np.zeros(2048, dtype=np.float32))
    assert decoder.count == 0 and decoder.unverified == 1

    bad_parity = list(bits)
    bad_parity[k] ^= 1
    decoder = sdr_dsp_acars.ACARSDecoder(FS)
    assert decoder.process(acars.modulate(bad_parity, FS).astype(np.float32)) == []
    decoder.process(np.zeros(2048, dtype=np.float32))
    assert decoder.count == 0 and decoder.unverified == 0 and decoder.rejected >= 1


def test_noise_does_not_create_messages():
    rng = np.random.default_rng(5)
    decoder = sdr_dsp_acars.ACARSDecoder(FS)
    noise = rng.standard_normal(int(FS * 10)).astype(np.float32)
    for i in range(0, len(noise), 4096):
        assert decoder.process(noise[i:i + 4096]) == []
    assert decoder.count == 0
