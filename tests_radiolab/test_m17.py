import numpy as np
import pytest

from radiolab.dsp import m17
from radiolab.dsp.receiver import Receiver


LSF_RAW = bytes.fromhex("ffffffffffff00004b13d1060000") + bytes(14) + bytes.fromhex("970b")
LSF_REFERENCE = bytes.fromhex(
    "03030303fdfd03fd010303fdfffd0303ffff01ffff030103ff01fffffd0303ffffff030303fffffffdfdfffd01fffdfffd01fdffff030101fdfdff01fdff0101fd01030303fd03030303fdffff01ff010303ff0103010103fd0301fd010103fdfdff030103ff01ff03ff030101fdfffd01fdfffdfd03ff0101010301fdfdffff0303fffdfdfd01ffff03ff030101fffdfd0301ffff0101fffd0301fd01fd03ffff0103ffff0303fdfdfd03fd0103ff0101fffd01ffffff0103fdff01ffff01ff"
)
PKT_RAW = b"\x05BONJOUR\x00" + bytes.fromhex("f10c")
PKT_FRAME = PKT_RAW.ljust(25, b"\x00") + b"\xac"
PKT_REFERENCE = bytes.fromhex(
    "03fd0303fdfdfdfdfd0303fdff030301fd0101fd03fdff03fdfffffffd03fdffff01030101ff01fdfd0301ff01fdfdffffff03ffff03ff01fdffff01fffdff01ff03fd030101030303030301fd0301ff0103ff01010101fdff01fdfd010301fdfdfdfdff03fdfd0103ff01ff01ffff0301ff0303fd03fd01ff030301fdfdfd010301fd0303fd01ff0103fffdff01ff01030301fdff0101fd030303fd01fd03ff010101ff01fd01fffdfd01fffffdff01fffffd03ff01ff030103ff03fdff01fd"
)


def _reference_symbols(raw):
    return np.frombuffer(raw, dtype=np.int8).astype(np.float64)


def _packet_frames(packet):
    frames = []
    position = 0
    number = 0
    while position < len(packet):
        chunk = packet[position:position + 25]
        position += len(chunk)
        if position < len(packet):
            metadata = number << 2
            number += 1
        else:
            metadata = 0x80 | (len(chunk) << 2)
        frames.append(chunk.ljust(25, b"\x00") + bytes([metadata]))
    return frames


def _waveform(packet, fs=48000):
    lsf = m17.encode_callsign("@ALL") + m17.encode_callsign("N0CALL") + bytes(2) + bytes(14)
    lsf += m17.crc_m17(lsf).to_bytes(2, "big")
    symbols = [np.tile([3.0, -3.0], 96),
               np.concatenate([m17.SYNC_PATTERNS["LSF"], m17.encode_lsf_symbols(lsf)])]
    for frame in _packet_frames(packet):
        symbols.append(np.concatenate([m17.SYNC_PATTERNS["PKT"], m17.encode_packet_symbols(frame)]))
    return np.repeat(np.concatenate(symbols), int(fs / m17.SYMBOL_RATE)).astype(np.float32)


def test_reference_vectors_crc_and_addresses():
    assert m17.crc_m17(b"") == 0xFFFF
    assert m17.crc_m17(b"A") == 0x206E
    assert m17.crc_m17(b"123456789") == 0x772B
    assert m17.crc_m17(LSF_RAW) == 0
    assert m17.encode_callsign("N0CALL").hex() == "00004b13d106"
    assert m17.decode_callsign(m17.encode_callsign("#SP5WWP")) == "#SP5WWP"
    assert m17.decode_callsign(b"\xff" * 6) == "@ALL"
    lsf_symbols = _reference_symbols(LSF_REFERENCE)
    packet_symbols = _reference_symbols(PKT_REFERENCE)
    assert len(lsf_symbols) == len(packet_symbols) == 192
    assert np.array_equal(m17.encode_lsf_symbols(LSF_RAW), lsf_symbols[8:])
    assert np.array_equal(m17.encode_packet_symbols(PKT_FRAME), packet_symbols[8:])
    lsf = m17.decode_lsf_symbols(lsf_symbols[8:])
    assert lsf is not None and lsf["src"] == "N0CALL" and lsf["dst"] == "@ALL"
    packet = m17.decode_packet_symbols(packet_symbols[8:])
    assert packet is not None and packet["eof"] and packet["counter"] == len(PKT_RAW)
    assert packet["data"][:len(PKT_RAW)] == PKT_RAW


def test_fragmented_packet_and_arbitrary_chunks():
    text = b"\x05BONJOUR, CECI EST UN TEST M17 PLUS LONG\x00"
    packet = text + m17.crc_m17(text).to_bytes(2, "big")
    wave = _waveform(packet)
    whole = m17.M17Decoder(48000)
    expected = whole.process(wave)
    fragmented = m17.M17Decoder(48000)
    actual = []
    for position in range(0, len(wave), 137):
        actual.extend(fragmented.process(wave[position:position + 137]))
    assert actual == expected
    assert any(event["kind"] == "PACKET" and event["text"] == text[1:-1].decode()
               for event in whole.events)
    assert len([event for event in whole.events if event["kind"] == "LSF"]) == 1


@pytest.mark.parametrize("polarity", [1.0, -1.0])
def test_iq_and_polarity(polarity):
    text = b"\x05BONJOUR\x00"
    packet = text + m17.crc_m17(text).to_bytes(2, "big")
    wave = _waveform(packet) * polarity
    decoder = m17.M17Decoder(48000)
    decoder.process(wave)
    assert any(event["kind"] == "PACKET" for event in decoder.events)
    phase = np.cumsum(2 * np.pi * wave / 48000.0)
    iq_decoder = m17.M17Decoder(48000)
    iq_decoder.process(np.exp(1j * phase).astype(np.complex64))
    assert any(event["kind"] == "PACKET" for event in iq_decoder.events)


def test_noise_and_bad_crc_are_silent():
    rng = np.random.default_rng(12)
    decoder = m17.M17Decoder(48000)
    assert decoder.process((rng.standard_normal(48000 * 2) * 3).astype(np.float32)) == []
    bad = bytearray(LSF_RAW)
    bad[-1] ^= 1
    symbols = _reference_symbols(LSF_REFERENCE)
    symbols[8:] = m17.encode_lsf_symbols(bytes(bad))
    assert m17.decode_lsf_symbols(symbols[8:]) is None


@pytest.mark.parametrize("fs", [250000, 2500000])
def test_receiver_streaming_is_chunk_invariant(fs):
    lsf = m17.encode_callsign("@ALL") + m17.encode_callsign("N0CALL") + bytes(2) + bytes(14)
    lsf += m17.crc_m17(lsf).to_bytes(2, "big")
    text = b"\x05BONJOUR\x00"
    packet = text + m17.crc_m17(text).to_bytes(2, "big")
    frame = packet.ljust(25, b"\x00") + bytes([0x80 | (len(packet) << 2)])
    symbols = np.concatenate([
        m17.SYNC_PATTERNS["LSF"], m17.encode_lsf_symbols(lsf),
        m17.SYNC_PATTERNS["PKT"], m17.encode_packet_symbols(frame), np.zeros(32),
    ])
    frequency = np.repeat(symbols * 800.0, round(fs / m17.SYMBOL_RATE))
    iq = np.exp(1j * np.cumsum(2 * np.pi * frequency / fs)).astype(np.complex64)
    decoded = []
    for chunk in (None, 1000, 137):
        receiver = Receiver(fs)
        receiver.set_mode("NFM")
        receiver.set_digi("M17")
        for position in range(0, len(iq), chunk or len(iq)):
            receiver.process(iq[position:position + (chunk or len(iq))])
        decoded.append([(event["kind"], event.get("text")) for event in receiver.digi.events])
    assert decoded[0] == [("LSF", None), ("PACKET", "BONJOUR")]
    assert decoded[1:] == [decoded[0], decoded[0]]
