"""Equivalence tests for the C++ LoRa preamble detector."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import lora as py_lora
import sdr_dsp_lora as cpp_lora


def test_find_preamble_matches_python():
    rng = np.random.default_rng(44)
    for sf in (7, 8, 12):
        wave = py_lora.encode_lora_packet(b"hello", spreading_factor=sf, cr=4, has_crc=True).astype(np.complex64)
        noise = (rng.standard_normal(len(wave)) + 1j * rng.standard_normal(len(wave))).astype(np.complex64)
        for samples in (wave, noise):
            expected = py_lora._python_find_preamble(samples, 125000, sf, 125000)
            actual = cpp_lora.find_preamble(samples, 125000, sf, 125000)
            assert (expected is None) == (actual is None)
            if expected is not None:
                assert expected[0] == actual[0]
                assert expected[1] == pytest.approx(actual[1], abs=1e-5)


def test_screen_keeps_every_python_candidate():
    rng = np.random.default_rng(123)
    for sf in (7, 8, 10):
        base = py_lora.encode_lora_packet(b"test", spreading_factor=sf, cr=4, has_crc=True).astype(np.complex64)
        for noise in (0.0, 0.01, 0.1, 0.3):
            for amplitude in (0.01, 0.1, 1.0):
                samples = base * amplitude
                if noise:
                    samples = samples + noise * (
                        rng.standard_normal(len(samples)) + 1j * rng.standard_normal(len(samples))
                    ).astype(np.complex64)
                samples = samples.astype(np.complex64)
                expected = py_lora._python_find_preamble(samples, 125000, sf, 125000)
                if expected is not None:
                    assert cpp_lora.screen_preamble(samples, 125000, sf, 125000) is not None


def test_screen_rejects_noise():
    rng = np.random.default_rng(81)
    samples = (rng.standard_normal(32768) + 1j * rng.standard_normal(32768)).astype(np.complex64)
    assert cpp_lora.screen_preamble(samples, 312500, 8, 62500) is None
