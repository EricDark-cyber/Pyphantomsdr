import numpy as np
import pytest

from radiolab.dsp.hfdigi import DRAFTS, make_decoder
from radiolab.dsp.js8 import JS8_COSTAS, JS8_COSTAS_ALT, JS8Decoder, _params, format_mode_info, encode_tones, synth
from radiolab.dsp.js8_codec import (
    crc12,
    decode_codeword,
    decode_frame,
    decode_message,
    encode_codeword_for_frame,
    encode_message,
    pack72,
    HUFFMAN,
)
from radiolab.dsp.js8_jsc import decompress
from radiolab.dsp.js8_jsc_data import load_map
from radiolab.dsp.js8_ldpc import JS8LDPC


def test_crc12_reference_vector():
    data = bytes((i * 37 + 11) & 0xFF for i in range(11))
    assert crc12(data) == 2671
    assert crc12(bytes(11)) == 0


def test_js8_ldpc_random_codewords_and_bp_recovery():
    ldpc = JS8LDPC()
    rng = np.random.default_rng(12)
    for _ in range(3):
        message = rng.integers(0, 2, 87, dtype=np.uint8)
        codeword = ldpc.encode(message)
        assert ldpc.check(codeword)
        llr = np.where(codeword > 0, 4.0, -4.0)
        ok, decoded = ldpc.decode(llr[None, :], iters=30)
        assert ok[0]
        np.testing.assert_array_equal(decoded[0], codeword)


@pytest.mark.parametrize("submode,nsps,downsps,slot,start,patterns", (
    ("Normal", 1920, 32, 15.0, 0.5, [JS8_COSTAS] * 3),
    ("Fast", 1200, 20, 10.0, 0.2, JS8_COSTAS_ALT),
    ("Turbo", 600, 12, 6.0, 0.1, JS8_COSTAS_ALT),
    ("Slow", 3840, 32, 30.0, 0.5, JS8_COSTAS_ALT),
    ("Ultra", 384, 12, 4.0, 0.1, JS8_COSTAS_ALT),
))
def test_js8_official_mode_parameters(submode, nsps, downsps, slot, start, patterns):
    params = _params(submode)
    assert params["nsps"] == nsps
    assert params["downsps"] == downsps
    assert params["slot"] == slot
    assert params["start"] == start
    assert [params["sync"][position] for position in (0, 36, 72)] == patterns


def test_js8_mode_info_format():
    assert format_mode_info("Fast", center=1600, active=True) == (
        "JS8 Fast | 100 ms/symbole (10 baud) | cycle 10 s | Costas modifié | centre audio 1600 Hz | actif"
    )
    assert format_mode_info("Normal", active=False).endswith("inactif")
    assert "Costas original" in format_mode_info("Normal")
    assert "320 ms/symbole (3,125 baud)" in format_mode_info("Slow")


def test_official_js8_frame_and_crc():
    frame = "SN5-lUuJkby0"
    message = encode_message(frame, 1)
    assert len(message) == 87
    assert decode_message(message) == (frame, 1)
    assert decode_frame(frame, 1) == "KN4CRD: K0OG  "
    codeword = encode_codeword_for_frame(frame, 1)
    assert len(codeword) == 174
    assert decode_codeword(codeword) == (frame, 1)
    damaged = message[:-1] + ("1" if message[-1] == "0" else "0")
    assert decode_message(damaged) is None


def _jsc_bits(text, reverse):
    bits = ""
    for word_index, word in enumerate(text.split(" ")):
        value = reverse[word]
        base = [0] * 8
        for i in range(1, 8):
            base[i] = base[i - 1] + (7 if i == 1 else 7 * 9 ** (i - 1))
        k = 0
        while k < 7 and value >= base[k + 1]:
            k += 1
        residual = value - base[k]
        digits = []
        high = residual // 7
        for _ in range(k):
            digits.append(high % 9 + 7)
            high //= 9
        digits.reverse()
        digits.append(residual % 7)
        for digit in digits:
            bits += format(digit, "04b")
            if digit < 7 and word_index < len(text.split(" ")) - 1:
                bits += "1"
            elif digit < 7:
                bits += "0"
    return bits


def test_jsc_table_and_known_text_round_trip():
    table = load_map()
    assert len(table) == 262144
    assert table[:5] == ["E", "T", "A", "O", "I"]
    assert table[-3:] == ["YOGIBEAR", "UWED", "ROSIDS"]
    reverse = {}
    for index, value in enumerate(table):
        reverse.setdefault(value, index)
    for text in ("E", "HELLO", "HELLO WORLD", "CQ", "TEST"):
        assert decompress(_jsc_bits(text, reverse)) == text


def _frame_from_payload(prefix, payload):
    bits = prefix + payload
    bits += "0" + "1" * (72 - len(bits) - 1)
    return pack72(int(bits[:64], 2), int(bits[64:], 2))


def test_js8_data_frame_payload_offsets_and_heartbeat():
    table = load_map()
    reverse = {}
    for index, value in enumerate(table):
        reverse.setdefault(value, index)
    for text in ("HELLO", "HELLO WORLD", "CQ", "TEST"):
        frame = _frame_from_payload("11", _jsc_bits(text, reverse))
        assert decode_frame(frame, 0) == text
    huffman = "".join(HUFFMAN[char] for char in "HELLO")
    assert decode_frame(_frame_from_payload("10", huffman), 0) == "HELLO"
    assert decode_frame("2Y-wUW3FOjFp", 3) == "KN4ZXG: @HB HEARTBEAT FM16"


def _audio_scene(fs=12000, submode="Normal"):
    params = _params(submode)
    signal = synth(encode_tones("SN5-lUuJkby0", 1, submode=submode), fs=fs, f0=1500.0, submode=submode)
    audio = np.zeros(int((params["window"] + 1.0) * fs), dtype=np.float32)
    start = int(params["start"] * fs)
    audio[start:start + len(signal)] += signal.astype(np.float32)
    return audio


def _decode(audio, fs=12000, submode="Normal"):
    decoder = JS8Decoder(fs, emit=None, center=1500.0, submode=submode)
    for offset in range(0, len(audio), 4096):
        decoder.process(audio[offset:offset + 4096])
        decoder.try_decode()
    decoder.flush()
    return decoder


def test_js8_audio_round_trip_and_factory():
    decoder = _decode(_audio_scene())
    assert any(text.strip() == "KN4CRD: K0OG" for text, _, _, _ in decoder.decodes)
    assert "JS8" not in DRAFTS
    factory_decoder = make_decoder("JS8", 12000, 1500.0, None)
    assert isinstance(factory_decoder, JS8Decoder)


@pytest.mark.parametrize("submode", ("Fast", "Turbo", "Slow", "Ultra"))
def test_js8_additional_modes_audio_round_trip(submode):
    params = _params(submode)
    decoder = _decode(_audio_scene(submode=submode), submode=submode)
    assert decoder.sps == params["downsps"]
    assert decoder.tsym == params["nsps"] / 12000.0
    assert any(text.strip() == "KN4CRD: K0OG" for text, _, _, _ in decoder.decodes)


@pytest.mark.parametrize("kind,submode", (("JS8FAST", "Fast"), ("JS8TURBO", "Turbo"),
                                          ("JS8SLOW", "Slow"), ("JS8ULTRA", "Ultra")))
def test_js8_additional_mode_factory(kind, submode):
    decoder = make_decoder(kind, 12000, 1500.0, None)
    assert isinstance(decoder, JS8Decoder)
    assert decoder.submode == submode


def test_js8_shared_seen_set_prevents_duplicate_passes():
    decoder = JS8Decoder(12000, emit=None, center=1500.0)
    audio = _audio_scene()[:decoder.n_win]
    seen = set()
    assert decoder._one_pass(audio, seen)
    assert seen
    assert decoder._one_pass(audio, seen) == []


@pytest.mark.parametrize("submode", ("Normal", "Fast", "Turbo", "Slow", "Ultra"))
def test_js8_rejects_silence_noise_and_carrier(submode):
    fs = 12000
    n = int((_params(submode)["window"] + 1.0) * fs)
    rng = np.random.default_rng(4)
    signals = (
        np.zeros(n, dtype=np.float32),
        (0.2 * rng.standard_normal(n)).astype(np.float32),
        (0.3 * np.sin(2 * np.pi * 1500 * np.arange(n) / fs)).astype(np.float32),
    )
    for signal in signals:
        assert not _decode(signal, submode=submode).messages
