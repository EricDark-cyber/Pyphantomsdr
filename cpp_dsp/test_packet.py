"""Equivalence tests for the C++ APRS/AX.25 decoder."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import packet
import sdr_dsp_packet


FS = 12500.0


def ax25_frame(src, dest, path, info):
    def addr(call, last):
        name, _, ssid = call.partition("-")
        return (bytes((ord(c) << 1) for c in name.ljust(6))
                + bytes([0x60 | (int(ssid or 0) << 1) | int(last)]))

    calls = [dest, src] + path
    body = b"".join(addr(c, i == len(calls) - 1) for i, c in enumerate(calls)) + b"\x03\xf0" + info.encode()
    fcs = packet.crc16_x25(body)
    return body + bytes([fcs & 0xFF, fcs >> 8])


def afsk_audio(frames, baud=1200, f_mark=1200.0, f_space=2200.0, fs=FS):
    bits = []
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    for frame in frames:
        bits += flag * 30
        ones = 0
        for byte in frame:
            for k in range(8):
                bit = (byte >> k) & 1
                bits.append(bit)
                ones = ones + 1 if bit else 0
                if ones == 5:
                    bits.append(0)
                    ones = 0
        bits += flag * 4
    tone = []
    level = 1
    for bit in bits:
        if bit == 0:
            level ^= 1
        tone.append(level)
    n = int(len(tone) * fs / baud)
    indices = np.minimum((np.arange(n) * baud / fs).astype(np.int64), len(tone) - 1)
    frequencies = np.where(np.array(tone)[indices] == 1, f_mark, f_space)
    return np.sin(2 * np.pi * np.cumsum(frequencies) / fs)


def test_crc_ax25_and_positions():
    assert packet.crc16_x25(b"123456789") == sdr_dsp_packet.crc16_x25(b"123456789") == 0x906E
    frame = ax25_frame("F4ABC-9", "APRS", ["WIDE1-1"], "!4925.00N/00105.00E>en route")
    assert packet.parse_ax25(frame[:-2]) == sdr_dsp_packet.parse_ax25(frame[:-2])
    for info in (
        "!4903.50N/07201.75W-Test 001234",
        "/092345z4903.50N/07201.75W>Test1234",
        "=/5L!!<*e7>7P[essai",
        "@092345z/5L!!<*e7>{?!",
        "!4925.00S\\00105.00E-",
        "!49  .  N/001  .  E-",
    ):
        expected = packet.aprs_position(info)
        actual = sdr_dsp_packet.aprs_position(info)
        assert expected is not None and actual is not None
        assert np.isclose(expected[0], actual["lat"])
        assert np.isclose(expected[1], actual["lon"])
        assert expected[2] == actual["symbol"]
        assert expected[3] == actual["comment"]


def test_audio_frame_matches_python():
    frame = ax25_frame("F4ABC-9", "APRS", ["WIDE1-1"], "!4925.00N/00105.00E>en route")
    audio = np.concatenate([np.zeros(2000), 0.3 * afsk_audio([frame]), np.zeros(2000)])
    expected = []
    python_decoder = packet.AFSKDecoder(FS, 1200.0, 1200.0, 2200.0, expected.append)
    cpp_decoder = sdr_dsp_packet.PacketDecoder(FS)
    actual = []
    for i in range(0, len(audio), 1250):
        python_decoder.process(audio[i:i + 1250].astype(np.float32))
        actual += cpp_decoder.process(audio[i:i + 1250].astype(np.float32))
    assert [line.strip() for line in expected] == actual
    assert python_decoder.frames == cpp_decoder.frames == 1


def test_damaged_frame_is_rejected():
    good = ax25_frame("F4ABC-2", "APRS", [], ">intact")
    damaged = bytearray(good)
    damaged[20] ^= 0x04
    audio = np.concatenate([
        np.zeros(2000), 0.3 * afsk_audio([bytes(damaged)]),
        np.zeros(2000), 0.3 * afsk_audio([good]), np.zeros(2000),
    ])
    decoder = sdr_dsp_packet.PacketDecoder(FS)
    messages = []
    for i in range(0, len(audio), 1250):
        messages += decoder.process(audio[i:i + 1250].astype(np.float32))
    assert messages == ["F4ABC-2>APRS:>intact"]
    assert decoder.frames == 1
