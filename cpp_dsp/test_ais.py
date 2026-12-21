"""Equivalence tests for the C++ AIS decoder."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import ais
import sdr_dsp_ais


REF = ais.payload_from_nmea("177KQJ5000G?tO`K>RA1wUbN0TKH")


def position(mmsi, lat, lon, sog, cog):
    def field(value, bits):
        return format(int(round(value)) & ((1 << bits) - 1), f"0{bits}b")

    bits = (field(1, 6) + "00" + field(mmsi, 30) + field(0, 4) + field(0, 8)
            + field(sog * 10, 10) + "1" + field(lon * 600000, 28)
            + field(lat * 600000, 27) + field(cog * 10, 12) + field(511, 9)
            + field(30, 6) + "0" * 25)
    return int(bits, 2).to_bytes(21, "big")


def test_reference_message_and_crc():
    assert ais.crc16_x25(b"123456789") == 0x906E
    assert sdr_dsp_ais.crc16_x25(b"123456789") == 0x906E
    assert ais.decode_message(REF) == sdr_dsp_ais.decode_message(REF)
    assert sdr_dsp_ais.decode_message(REF[:-1]) is None


def test_bursts_match_python():
    messages = [
        REF,
        position(227006760, 49.4421, 0.1073, 12.3, 215.0),
        position(228123400, -33.5, -70.25, 0.0, 0.0),
    ]
    fs = 50000.0
    rng = np.random.default_rng(4)
    parts = []
    for _ in range(4):
        for message in messages:
            parts.append(1.5 * rng.standard_normal(
                int(fs * rng.uniform(0.004, 0.02))).astype(np.float32))
            burst = ais.modulate(message, fs, offset=rng.uniform(-0.25, 0.25))
            parts.append(burst + 0.48 * 10 ** (-15 / 20)
                         * rng.standard_normal(len(burst)).astype(np.float32))
    signal = np.concatenate(parts)

    python_decoder = ais.AISDecoder(fs)
    cpp_decoder = sdr_dsp_ais.AISDecoder(fs)
    python_messages = []
    cpp_messages = []
    for i in range(0, len(signal), 3000):
        python_messages += python_decoder.process(signal[i:i + 3000])
        cpp_messages += cpp_decoder.process(signal[i:i + 3000].astype(np.float32))

    assert len(python_messages) == len(cpp_messages)
    for expected, actual in zip(python_messages, cpp_messages):
        for key in ("type", "mmsi", "status", "lon", "lat", "sog", "cog", "heading", "second"):
            if isinstance(expected.get(key), float) or isinstance(actual.get(key), float):
                assert np.isclose(expected.get(key), actual.get(key), atol=1e-6)
            else:
                assert expected.get(key) == actual.get(key), key


def test_noise_does_not_create_vessels():
    rng = np.random.default_rng(9)
    decoder = sdr_dsp_ais.AISDecoder(50000.0)
    noise = rng.standard_normal(50000 * 5).astype(np.float32)
    for i in range(0, len(noise), 5000):
        assert decoder.process(noise[i:i + 5000]) == []
    assert decoder.count == 0
    assert not decoder.vessels()
