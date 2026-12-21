"""Equivalence tests for the C++ FAX/SSTV front-end."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import pictures as py_pictures
import sdr_dsp_pictures as cpp_pictures


FS = 12500.0


def test_frequency_track_and_tone_strength():
    rng = np.random.default_rng(3)
    t = np.arange(4096) / FS
    x = (0.4 * np.sin(2 * np.pi * (1900 + 100 * np.sin(2 * np.pi * 3 * t)) * t)
         + 0.05 * rng.standard_normal(len(t))).astype(np.float32)
    py_track = py_pictures._PyFrequencyTrack(FS, 1900.0, 700.0)
    cpp_track = cpp_pictures.FrequencyTrack(FS, 1900.0, 700.0)
    f_py, a_py = py_track.process(x)
    f_cpp, a_cpp = cpp_track.process(x)
    assert np.allclose(f_py, f_cpp, rtol=1e-5, atol=1e-3)
    assert np.allclose(a_py, a_cpp, rtol=1e-5, atol=1e-6)
    v = np.sin(2 * np.pi * 300 * t).astype(np.float64)
    assert abs(cpp_pictures.tone_strength(v, FS, 300.0) - py_pictures._Py_tone_strength(v, FS, 300.0)) < 1e-12


def test_non_contiguous_input():
    x = np.random.default_rng(4).standard_normal(8192).astype(np.float32)
    track = cpp_pictures.FrequencyTrack(FS, 1700.0, 800.0)
    f, a = track.process(x[::2])
    assert len(f) == len(a) == 4096


def test_ycc_to_rgb():
    rng = np.random.default_rng(5)
    for n in (1, 5, 17):
        y = rng.integers(0, 256, n).astype(np.uint8)
        cr = rng.integers(0, 256, n).astype(np.uint8)
        cb = rng.integers(0, 256, n).astype(np.uint8)
        assert np.array_equal(py_pictures._Py_ycc_to_rgb(y, cr, cb), cpp_pictures.ycc_to_rgb(y, cr, cb))


def test_python_module_uses_cpp_front_end():
    from radiolab.dsp import pictures

    assert pictures.FrequencyTrack is cpp_pictures.FrequencyTrack
    assert pictures.ycc_to_rgb is cpp_pictures.ycc_to_rgb
