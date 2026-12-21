"""Equivalence tests for the C++ ADS-B/Mode S decoder."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import adsb
import sdr_dsp_adsb


IDENT = "8D4840D6202CC371C32CE0576098"
EVEN = "8D40621D58C382D690C8AC2863A7"
ODD = "8D40621D58C386435CC412692AD6"
SPEED = "8D485020994409940838175B284F"
RAW_MESSAGES = (IDENT, EVEN, ODD, SPEED)


def _decode_pair(fs):
    envelope = np.concatenate([
        adsb.modulate(raw, fs) for raw in RAW_MESSAGES * 6
    ]).astype(np.complex64)
    python_decoder = adsb.ADSBDecoder(fs)
    cpp_decoder = sdr_dsp_adsb.ADSBDecoder(fs)
    python_messages = []
    cpp_messages = []
    for i in range(0, len(envelope), 65536):
        python_messages += python_decoder.process_iq(envelope[i:i + 65536], t=i / fs)
        cpp_messages += cpp_decoder.process_iq(envelope[i:i + 65536], i / fs)
    return python_messages, cpp_messages


@pytest.mark.parametrize("fs", [2e6, 2.5e6, 10e6])
def test_reference_messages_match_python(fs):
    python_messages, cpp_messages = _decode_pair(fs)
    assert len(python_messages) == len(cpp_messages)
    for expected, actual in zip(python_messages, cpp_messages):
        for key in ("raw", "df", "icao", "callsign", "altitude", "lat", "lon",
                    "speed", "heading", "vrate"):
            if isinstance(expected.get(key), float) or isinstance(actual.get(key), float):
                assert np.isclose(expected.get(key), actual.get(key), rtol=0, atol=1e-9)
            else:
                assert expected.get(key) == actual.get(key), (fs, key)


def _damaged(raw, *bits):
    data = bytearray(bytes.fromhex(raw))
    for bit in bits:
        data[bit // 8] ^= 0x80 >> (bit % 8)
    return bytes(data).hex().upper()


def _play(decoder, raw, when):
    fs = 2.5e6
    signal = np.concatenate([
        np.zeros(600, dtype=np.float32),
        adsb.modulate(raw, fs),
        np.zeros(4000, dtype=np.float32),
    ]).astype(np.complex64)
    return decoder.process_iq(signal, when)


def test_single_bit_repair_and_noise_rejection():
    decoder = sdr_dsp_adsb.ADSBDecoder(2.5e6)
    assert _play(decoder, _damaged(IDENT, 40), 0.0) == []
    assert len(_play(decoder, IDENT, 1.0)) == 1
    for bit in (5, 8, 31, 40, 87, 88, 111):
        (message,) = _play(decoder, _damaged(IDENT, bit), 2.0)
        assert message["raw"] == IDENT
        assert message["fixed"] is True
        assert message["callsign"] == "KLM1023"
    assert decoder.corrected == 7
    assert "fixed" not in _play(decoder, IDENT, 3.0)[0]
    for bits in ((40, 41), (10, 100), (20, 60, 90), (0,), (3,)):
        assert _play(decoder, _damaged(IDENT, *bits), 4.0) == []
    assert _play(decoder, _damaged(EVEN, 50), 5.0) == []
    assert _play(decoder, _damaged(IDENT, 40), 70.0) == []


def test_wrapper_facade():
    from python_wrapper import ADSBDecoder

    decoder = ADSBDecoder(2.5e6)
    decoder.start()
    signal = adsb.modulate(IDENT, 2.5e6).astype(np.complex64)
    decoder.feed(signal)
    messages = decoder.take()
    assert messages and messages[0]["raw"] == IDENT
    assert decoder.aircraft
    assert "ADS-B" in decoder.status()
    decoder.stop()
