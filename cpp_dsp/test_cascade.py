"""Equivalence tests for the C++ FineMemory implementation."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import cascade as py_cascade
import sdr_dsp_cascade as cpp_cascade


FS = 250_000.0
CENTER = 14_100_000.0
FULL = (CENTER - FS / 2, CENTER + FS / 2)
W = 512


def scene(seconds, tones, noise=0.01, seed=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    x = noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    t = np.arange(n) / FS
    for f, a in tones:
        x = x + a * np.exp(2j * np.pi * (f - CENTER) * t)
    return x.astype(np.complex64)


def test_memory_bins():
    for fs, expected in ((2_500_000, 262144), (10_000_000, 262144), (250_000, 32768),
                         (48_000, 8192), (1_000, 4096)):
        assert cpp_cascade.memory_bins(fs) == py_cascade._Py_memory_bins(fs) == expected


def test_fine_memory_render_matches_python():
    n = cpp_cascade.memory_bins(FS)
    x = scene(1.0, [(CENTER + 30_000.0, 0.05), (CENTER - 50_020.0, 0.02)])
    py_memory = py_cascade._PyFineMemory(8, threaded=False)
    cpp_memory = cpp_cascade.FineMemory(8)
    py_seq = py_memory.push(x[-n:], FS, CENTER)
    cpp_seq = cpp_memory.push(x[-n:], FS, CENTER)
    assert py_seq == cpp_seq == 0
    assert py_memory.state(py_seq) == cpp_memory.state(cpp_seq) == "ready"
    assert abs(py_memory.bin_hz(py_seq) - cpp_memory.bin_hz(cpp_seq)) < 1e-12
    assert abs(py_memory.megabytes() - cpp_memory.megabytes()) < 1e-9
    for rbw in (FS / 1024, FS / 4096, 2.0, 7.0, 0.7):
        view = FULL if rbw > 10 else (CENTER + 29_000.0, CENTER + 31_000.0)
        expected = py_memory.render(py_seq, view[0], view[1], W, rbw)
        actual = cpp_memory.render(cpp_seq, view[0], view[1], W, rbw)
        assert np.allclose(expected, actual, rtol=1e-4, atol=1e-3, equal_nan=True)
    edge = (FULL[1] - 1000.0, FULL[1] + 1000.0)
    expected = py_memory.render(py_seq, edge[0], edge[1], W, 5.0)
    actual = cpp_memory.render(cpp_seq, edge[0], edge[1], W, 5.0)
    assert np.allclose(expected, actual, rtol=1e-4, atol=1e-3, equal_nan=True)
    assert cpp_memory.render(cpp_seq + 1, FULL[0], FULL[1], W, 5.0) is None


def test_python_module_uses_cpp_memory():
    from radiolab.dsp import cascade

    assert cascade.memory_bins is cpp_cascade.memory_bins
    memory = cascade.FineMemory(4, threaded=False)
    assert memory._cpp
    x = scene(0.2, [(CENTER + 30_000.0, 0.05)])
    n = cascade.memory_bins(FS)
    seq = memory.push(x[-n:], FS, CENTER)
    assert memory.state(seq) == "ready"
    assert memory.render(seq, FULL[0], FULL[1], W, 10.0) is not None
