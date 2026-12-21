"""Equivalence tests for the C++ wireless M-Bus utilities."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from radiolab.dsp import wmbus as py_wmbus
import sdr_dsp_wmbus as cpp_wmbus


def test_crc_length_and_manufacturer():
    assert cpp_wmbus.crc16(b"123456789") == py_wmbus.crc16(b"123456789") == 0xC2B7
    for L, total in ((0, 3), (9, 12), (10, 15), (25, 30), (26, 33), (41, 48), (42, 51), (255, 290)):
        assert cpp_wmbus.length_a(L) == py_wmbus.length_a(L) == total
    assert cpp_wmbus.manufacturer_code("SAP") == py_wmbus.manufacturer_code("SAP") == bytes.fromhex("304C")
    assert np.array_equal(cpp_wmbus.encode_3of6(b"\x19\x44"), py_wmbus.encode_3of6(b"\x19\x44"))


def test_frame_formats_and_crc():
    rng = np.random.default_rng(1)
    for n in (1, 15, 16, 17, 100, 115, 116, 117, 200, 242):
        address = bytes(rng.integers(0, 256, 6, dtype=np.uint8))
        payload = bytes(rng.integers(0, 256, n, dtype=np.uint8))
        frame = py_wmbus.build_frame("RLB", address, payload)
        assert cpp_wmbus.build_frame("RLB", address, payload) == frame
        a = py_wmbus.add_crc_a(frame)
        b = py_wmbus.add_crc_b(frame)
        assert cpp_wmbus.add_crc_a(frame) == a
        assert cpp_wmbus.add_crc_b(frame) == b
        assert cpp_wmbus.strip_crc_a(a) == py_wmbus.strip_crc_a(a) == (frame, True)
        assert cpp_wmbus.strip_crc_b(b) == py_wmbus.strip_crc_b(b) == (frame, True)
        for raw, strip, cpp_strip in ((a, py_wmbus.strip_crc_a, cpp_wmbus.strip_crc_a),
                                      (b, py_wmbus.strip_crc_b, cpp_wmbus.strip_crc_b)):
            damaged = bytearray(raw)
            damaged[len(raw) // 2] ^= 0x10
            assert cpp_strip(bytes(damaged))[1] is False
            assert strip(bytes(damaged))[1] is False


def test_chips_layout_and_reading():
    frame = py_wmbus.build_frame("RLB", bytes(6), bytes(range(10)))
    assert np.array_equal(cpp_wmbus.chips_t1(frame), py_wmbus.chips_t1(frame))
    for fmt in "AB":
        assert np.array_equal(cpp_wmbus.chips_c1(frame, fmt), py_wmbus.chips_c1(frame, fmt))
    soft = np.linspace(-1, 1, 2000)
    for start, nbytes in ((100, 5), (200, 20)):
        assert cpp_wmbus.read_t1(soft, start, nbytes) == py_wmbus.PyWMBusDecoder._read_t1(soft, start, nbytes)
        assert cpp_wmbus.read_c1(soft, start, nbytes) == py_wmbus.PyWMBusDecoder._read_c1(soft, start, nbytes)
    assert cpp_wmbus.find_sync(soft) == py_wmbus.PyWMBusDecoder._find_sync(soft)


def test_python_module_uses_cpp_when_available():
    from radiolab.dsp import wmbus

    assert wmbus.crc16 is cpp_wmbus.crc16
    frame = wmbus.build_frame("RLB", bytes(6), b"test")
    assert wmbus.strip_crc_a(wmbus.add_crc_a(frame)) == (frame, True)
