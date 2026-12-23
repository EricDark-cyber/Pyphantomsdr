"""Equivalence tests for the C++ FFT and spectrum implementation."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import spectrum as py_spectrum
import sdr_dsp_spectrum as cpp_spectrum


def scene(n, seed=11):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 250_000.0
    x = 0.08 * np.exp(2j * np.pi * 13_000.0 * t)
    x += 0.03 * np.exp(2j * np.pi * 31_000.0 * t)
    x += 0.001 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return x.astype(np.complex64)


@pytest.mark.parametrize("nfft", [64, 512, 4096])
def test_fft_power_matches_numpy_with_padding_and_truncation(nfft):
    samples = scene(100)
    window = py_spectrum.get_window("Blackman-Harris", len(samples))
    spec = np.fft.fft(samples * window, nfft)
    expected = np.fft.fftshift(spec.real ** 2 + spec.imag ** 2)
    actual = cpp_spectrum.fft_power(samples, window, nfft)
    assert np.allclose(expected, actual, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("nfft", [256, 4096])
def test_power_spectrum_matches_python_for_all_windows(nfft):
    samples = scene(nfft * 3)
    for name in py_spectrum.WINDOWS:
        expected = py_spectrum._python_power_spectrum_db(samples, nfft, 3, name)
        actual = cpp_spectrum.power_spectrum_db(
            samples, py_spectrum.get_window(name, nfft), nfft, 3)
        assert np.allclose(expected, actual, rtol=1e-4, atol=1e-3), name


def test_short_input_and_python_fallbacks():
    samples = scene(32)
    window = py_spectrum.get_window("Hann", 64)
    expected = py_spectrum._python_power_spectrum_db(samples, 64, 8, "Hann")
    actual = cpp_spectrum.power_spectrum_db(samples, window, 64, 8)
    assert np.array_equal(expected, actual)

    samples = scene(3000)
    expected = py_spectrum._python_power_spectrum_db(samples, 1000, 2, "Hann")
    actual = py_spectrum.power_spectrum_db(samples, 1000, 2, "Hann")
    assert np.array_equal(expected, actual)

    samples = scene(3000).astype(np.complex128)
    expected = py_spectrum._python_power_spectrum_db(samples, 256, 2, "Hann")
    actual = py_spectrum.power_spectrum_db(samples, 256, 2, "Hann")
    assert np.array_equal(expected, actual)


def test_python_module_uses_cpp_for_both_fft_paths():
    assert py_spectrum._cpp_spectrum is cpp_spectrum
    samples = scene(8192)
    expected = py_spectrum._python_power_spectrum_db(samples, 4096, 2, "Blackman-Harris")
    actual = py_spectrum.power_spectrum_db(samples, 4096, 2, "Blackman-Harris")
    assert np.allclose(expected, actual, rtol=1e-4, atol=1e-3)

    segment = samples[-100:]
    window = py_spectrum.get_window("Hann", len(segment))
    spec = np.fft.fft(segment * window, 65536)
    expected = np.fft.fftshift(spec.real ** 2 + spec.imag ** 2)
    actual = py_spectrum._fft_power_shifted(segment, window, 65536)
    assert np.allclose(expected, actual, rtol=1e-4, atol=1e-8)
