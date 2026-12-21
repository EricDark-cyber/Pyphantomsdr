"""Equivalence tests for the C++ HFDL coding core."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import hfdl as py_hfdl
import sdr_dsp_hfdl as cpp_hfdl


def test_crc_convolutional_code_and_viterbi():
    assert cpp_hfdl.crc16(b"123456789") == py_hfdl.crc16(b"123456789") == 0x906E
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 600).astype(np.uint8)
    bits[-6:] = 0
    coded_py = py_hfdl.conv_encode(bits).astype(float)
    coded_cpp = cpp_hfdl.conv_encode(bits).astype(float)
    assert np.array_equal(coded_py, coded_cpp)
    assert np.array_equal(py_hfdl.viterbi(2 * coded_py - 1), bits)
    assert np.array_equal(cpp_hfdl.viterbi(2 * coded_cpp - 1), bits)
    llr = 4 * (2 * coded_py - 1) + 2.0 * rng.standard_normal(len(coded_py))
    assert np.array_equal(py_hfdl.viterbi(llr), bits)
    assert np.array_equal(cpp_hfdl.viterbi(llr), bits)


def test_interleaver_and_capacity_all_modes():
    for index in range(8):
        assert cpp_hfdl.capacity(index) == py_hfdl.capacity(index)
        assert np.array_equal(cpp_hfdl.interleaver(index), py_hfdl.interleaver(py_hfdl.MODES[index]))


def test_preamble_and_burst_symbols_all_modes():
    for index in range(8):
        for signs in ((1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, -1.0, -1.0)):
            expected = py_hfdl.preamble_symbols(index, *signs)
            actual = cpp_hfdl.preamble_symbols(index, *signs)
            assert np.allclose(expected, actual, rtol=0, atol=1e-12)
    perf = py_hfdl.build_performance("AFR066", 48.8566, -12.3456, 13 * 3600 + 37 * 60 + 42, gs=7, freq_id=2)
    report = py_hfdl.build_downlink(23, 7, [py_hfdl.build_lpdu(0x0D, perf)])
    for index in range(8):
        expected = py_hfdl.burst_symbols(report, index)
        actual = cpp_hfdl.burst_symbols(report, index)
        assert len(expected) == len(actual)
        assert np.allclose(expected, actual, rtol=0, atol=1e-12)


def test_python_module_uses_cpp_core():
    from radiolab.dsp import hfdl

    assert hfdl.crc16 is cpp_hfdl.crc16
    assert hfdl.viterbi is cpp_hfdl.viterbi
    bits = [0, 1, 1, 0, 0, 0]
    coded = hfdl.conv_encode(np.array(bits, dtype=np.uint8))
    assert np.array_equal(hfdl.viterbi(2 * coded.astype(float) - 1), bits)
