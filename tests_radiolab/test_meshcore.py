import struct

import numpy as np

from radiolab.dsp import lora
from radiolab.dsp.meshcore import MESH_CORE_RADIO_PRESET, format_packet, parse_packet
from radiolab.dsp.receiver import Receiver


def _packet(route=1, payload_type=2, path=b"", hash_size=1, payload=b"\x01\x02\x03\x04"):
    header = (payload_type << 2) | route
    raw = bytes([header])
    if route in (0, 3):
        raw += struct.pack("<HH", 0x1234, 0x5678)
    count = len(path) // hash_size
    raw += bytes([((hash_size - 1) << 6) | count]) + path + payload
    return raw


def test_parse_meshcore_packet_and_encrypted_text():
    payload = bytes([0x11, 0x22, 0x33, 0x44]) + b"ciphertext"
    raw = _packet(path=b"\xaa\xbb\xcc\xdd", hash_size=2, payload=payload)
    packet = parse_packet(raw)
    assert packet is not None
    assert packet["payload_type_name"] == "TXT_MSG"
    assert packet["route_name"] == "FLOOD"
    assert packet["path_hash_size"] == 2 and packet["path_hash_count"] == 2
    assert packet["path"] == b"\xaa\xbb\xcc\xdd"
    assert packet["source_hash"] == 0x22 and packet["destination_hash"] == 0x11
    assert packet["ciphertext"] == b"ciphertext" and packet["encrypted"]
    text = format_packet(packet)
    assert "MeshCore" in text and "TXT_MSG" in text and "chiffré" in text
    assert "src=22 dst=11" in text


def test_transport_codes_and_invalid_packets():
    packet = parse_packet(_packet(route=0, payload=b"\x01\x02\x03\x04"))
    assert packet["transport_codes"] == (0x1234, 0x5678)
    assert parse_packet(bytes([0x40, 0, 1])) is None
    assert parse_packet(bytes([0x09, 0xC0, 1])) is None
    assert parse_packet(_packet(path=b"\x00" * 66, hash_size=2)) is None
    assert parse_packet(b"\x09") is None


def test_radiolib_coding_rate_and_automatic_preamble():
    wave = lora.encode_lora_packet(b"hello", spreading_factor=7, cr=8, has_crc=True, preamble=32)
    decoder = lora.LoRaDecoder(125000, spreading_factor=7, cr=8, preamble="auto")
    decoder.process(wave)
    assert len(decoder.events) == 1
    assert decoder.events[0]["payload"] == b"hello"
    assert decoder.events[0]["cr"] == 4 and decoder.events[0]["crc_ok"] is True


def test_meshcore_receiver_preset_decodes_packet():
    payload = bytes([0x11, 0x22, 0x33, 0x44]) + b"test"
    raw = _packet(path=b"\xaa\xbb\xcc\xdd", hash_size=2, payload=payload)
    receiver = Receiver(2_500_000)
    receiver.set_mode("LORA_MESH")
    decoder = receiver.digi
    assert decoder.sf == MESH_CORE_RADIO_PRESET["spreading_factor"]
    assert decoder.bw == MESH_CORE_RADIO_PRESET["bandwidth"]
    assert decoder.cr == 4 and decoder.preamble == 32 and decoder.meshcore
    wave = lora.encode_lora_packet(raw, fs=receiver.fs_in, bandwidth=62_500,
                                   spreading_factor=8, cr=8, has_crc=True, preamble=32)
    wave = np.concatenate([wave, np.zeros(int(receiver.fs_in * 0.02), dtype=np.complex64)])
    for position in range(0, len(wave), 5000):
        receiver.process(wave[position:position + 5000])
    assert len(decoder.events) == 1
    event = decoder.events[0]
    assert event["payload"] == raw and event["crc_ok"] is True
    assert event["meshcore"]["payload_type_name"] == "TXT_MSG"
    assert event["meshcore"]["path_hash_size"] == 2
    assert "[MeshCore]" in event["message"] and "chiffré" in event["message"]


def test_pyphantom_meshcore_mode_exposes_iq():
    from pyphantom.dsp import Demodulator
    demod = Demodulator(250000, mode="LORA_MESH")
    assert demod.bw == 62_500
    demod.process(np.zeros(2048, dtype=np.complex64))
    assert demod.analysis_iq is not None
    assert demod.analysis_rate == demod.fs_demod
    assert np.all(demod.analysis_iq == 0)
