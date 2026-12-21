"""Equivalence tests for the C++ audio filters and noise reducer."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import audiofx as py_fx
from radiolab.dsp.filters import StreamFIR as PyStreamFIR
from radiolab.dsp.neural_nr import NeuralNR as PyNeuralNR
import sdr_dsp_audiofx as cpp_fx


FS = 48000.0


def signal():
    return np.random.default_rng(42).standard_normal(4096).astype(np.float32)


def test_filter_design_and_stream_fir():
    x = signal()
    assert cpp_fx.taps_for_transition(FS, 150.0) == py_fx.taps_for_transition(FS, 150.0)
    for ntaps in (31, 101, 501):
        expected = py_fx.lowpass_taps(250.0, FS, ntaps)
        actual = np.array(cpp_fx.lowpass_taps(250.0, FS, ntaps))
        assert np.allclose(expected, actual, rtol=1e-10, atol=1e-12)
    py_fir = PyStreamFIR(py_fx.lowpass_taps(250.0, FS, 101))
    cpp_fir = cpp_fx.StreamFIR(cpp_fx.lowpass_taps(250.0, FS, 101))
    assert np.allclose(py_fir.process(x), cpp_fir.process(x), rtol=1e-5, atol=1e-6)


def test_biquad_peaking_and_notch():
    x = signal()
    for kind in ("peaking", "notch"):
        py_bq = py_fx.Biquad()
        cpp_bq = cpp_fx.Biquad()
        if kind == "peaking":
            py_bq.set_peaking(FS, 1200.0, 9.0, 2.5)
            cpp_bq.set_peaking(FS, 1200.0, 9.0, 2.5)
        else:
            py_bq.set_notch(FS, 1000.0, 30.0)
            cpp_bq.set_notch(FS, 1000.0, 30.0)
        assert np.allclose(py_bq.process(x), cpp_bq.process(x), rtol=1e-5, atol=1e-6)


def test_contour_apf_and_deep_notch():
    x = signal()
    cases = (
        (py_fx.Contour, cpp_fx.Contour, (True, 1500.0, 6.0, 800.0)),
        (py_fx.APF, cpp_fx.APF, (True, 700.0, 100.0, 12.0)),
        (py_fx.DeepNotch, cpp_fx.DeepNotch, (True, 1000.0, 30.0)),
    )
    for py_cls, cpp_cls, args in cases:
        py_obj = py_cls(FS)
        cpp_obj = cpp_cls(FS)
        py_obj.configure(*args)
        cpp_obj.configure(*args)
        assert np.allclose(py_obj.process(x), cpp_obj.process(x), rtol=1e-5, atol=1e-6)


def test_audiofx_and_neural_nr():
    x = signal()
    for sharp in (True, False):
        py_obj = py_fx.AudioFX(FS, sharp=sharp)
        cpp_obj = cpp_fx.AudioFX(FS, sharp)
        notches = [(1000.0, 20.0), (2500.0, 50.0)]
        py_obj.configure(notches, bass_db=4.0, treble_db=-3.0)
        cpp_obj.configure(notches, 4.0, -3.0)
        assert np.allclose(py_obj.process(x), cpp_obj.process(x), rtol=1e-4, atol=1e-5)
    py_nr = PyNeuralNR(FS)
    cpp_nr = cpp_fx.NeuralNR(int(FS))
    py_nr.set_enabled(True)
    cpp_nr.set_enabled(True)
    assert np.allclose(py_nr.process(x), cpp_nr.process(x), rtol=1e-5, atol=1e-6)


def test_wrapper_passthrough():
    from cpp_dsp.python_wrapper import AudioFX, Contour, APF, DeepNotch, NeuralNR

    x = signal()
    fx = AudioFX(FS)
    assert not fx.active and fx.process(x) is x
    fx.configure([(1000.0, 80.0)])
    assert fx.active and fx.process(x).dtype == np.float32
    fx.configure()
    assert not fx.active and fx.process(x) is x
    for cls, args in ((Contour, (True, 1500.0, 6.0, 800.0)),
                      (APF, (True, 700.0, 100.0, 12.0)),
                      (DeepNotch, (True, 1000.0, 30.0))):
        obj = cls(FS)
        assert obj.process(x) is x
        obj.configure(*args)
        assert obj.enabled and obj.process(x).dtype == np.float32
    nr = NeuralNR(FS)
    assert nr.process(x) is x
    nr.enabled = True
    assert nr.enabled and nr.process(x).dtype == np.float32
    nr.set_enabled(False)
    assert nr.process(x) is x
