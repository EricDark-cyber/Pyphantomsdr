"""Tests of the complete C++ wireless M-Bus demodulator."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import wmbus as py_wmbus
import sdr_dsp_wmbus_decoder as cpp


FS = 2_500_000


def frame(seed=1, payload=40):
    rng = np.random.default_rng(seed)
    return py_wmbus.build_frame("RLB", bytes(rng.integers(0, 256, 6, dtype=np.uint8)),
                                bytes(rng.integers(0, 256, payload, dtype=np.uint8)))


def burst(data, mode="T1", snr_db=None, **kwargs):
    chips = py_wmbus.chips_t1(data) if mode == "T1" else py_wmbus.chips_c1(data, mode[-1])
    kwargs.setdefault("lead", 0.004)
    kwargs.setdefault("tail", 0.004)
    signal = py_wmbus.modulate(chips, FS, **kwargs)
    if snr_db is not None:
        rng = np.random.default_rng(42)
        sigma = np.sqrt(FS / 300e3 / 10 ** (snr_db / 10) / 2)
        signal = signal + (rng.normal(size=len(signal)) + 1j * rng.normal(size=len(signal))).astype(np.complex64) * sigma
    return signal.astype(np.complex64)


def receive(signal, accept=lambda header: True, emit=None, block=65536):
    if emit is None:
        decoder = cpp.WMBusDecoder(FS, py_wmbus.F_TC, accept)
    else:
        decoder = cpp.WMBusDecoder(FS, py_wmbus.F_TC, accept, emit)
    for i in range(0, len(signal), block):
        decoder.process(signal[i:i + block])
    decoder.flush()
    return decoder.take(), decoder


@pytest.mark.parametrize("mode", ["T1", "C1A", "C1B"])
def test_decodes_all_modes(mode):
    data = frame(mode.__len__())
    messages, decoder = receive(burst(data, mode, snr_db=18, offset_hz=12e3))
    assert len(messages) == 1
    assert messages[0]["frame"] == data and messages[0]["crc_ok"]
    assert messages[0]["mode"] == mode[:2]
    assert messages[0]["format"] == (mode[2:] or "A")
    assert decoder.count == 1 and decoder.damaged == 0


def test_block_size_and_threaded_feed():
    data = frame(8)
    signal = burst(data, "T1", snr_db=20)
    expected, _ = receive(signal, block=701)
    actual, _ = receive(signal, block=len(signal))
    assert [m["frame"] for m in expected] == [data]
    assert [m["frame"] for m in actual] == [data]

    decoder = cpp.WMBusDecoder(FS, py_wmbus.F_TC, lambda header: True)
    decoder.start()
    for i in range(0, len(signal), 32768):
        decoder.feed(signal[i:i + 32768])
    decoder.wait()
    decoder.stop()
    assert [m["frame"] for m in decoder.take()] == [data]
    assert decoder.dropped == 0


def test_header_filter_and_counters():
    data = frame(12)
    seen = []
    emitted = []
    messages, decoder = receive(burst(data, "C1A"), accept=lambda header: seen.append(header) or False,
                                emit=emitted.append)
    assert messages == [] and emitted == [] and decoder.take() == []
    assert decoder.others == 1 and decoder.count == 0
    assert len(seen) == 1 and len(seen[0]) == 10
    decoder.others = 20
    assert decoder.others == 20


def test_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        cpp.WMBusDecoder(250_000, py_wmbus.F_TC, lambda header: True)
    with pytest.raises(ValueError):
        cpp.WMBusDecoder(FS, 867.5e6, lambda header: True)
