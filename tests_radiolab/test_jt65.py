import numpy as np

from radiolab.dsp.hfdigi import make_decoder
from radiolab.dsp.jt65 import JT65Decoder, SYNC_PATTERN, decode_jt65
from radiolab.dsp.jt65_codec import (
    decode_channel_symbols,
    encode_channel_symbols,
    pack_message,
    rs_decode,
    rs_encode,
    unpack_message,
)

PACKED = [61, 37, 30, 28, 9, 27, 61, 58, 26, 3, 49, 16]
CHANNEL = [
    14, 16, 9, 18, 4, 60, 41, 18, 22, 63, 43, 5, 30, 13, 15, 9, 25, 35, 50, 21, 0,
    36, 17, 42, 33, 35, 39, 22, 25, 39, 46, 3, 47, 39, 55, 23, 61, 25, 58, 47, 16, 38,
    39, 17, 2, 36, 4, 56, 5, 16, 15, 55, 18, 41, 7, 26, 51, 17, 18, 49, 10, 13, 24,
]


def synth_audio(fs=12000.0, start_s=2.037, sync_hz=1273.7, noise=0.002):
    rng = np.random.default_rng(7)
    boundaries = [int(round(i * 0.372 * fs)) for i in range(127)]
    offset = int(round(start_s * fs))
    audio = rng.normal(0.0, noise, offset + boundaries[-1] + int(2 * fs)).astype(np.float32)
    phase = 0.0
    data_index = 0
    for i, bit in enumerate(SYNC_PATTERN):
        if bit == 1:
            frequency = sync_hz
        else:
            frequency = sync_hz + (CHANNEL[data_index] + 2) * 2.6917
            data_index += 1
        begin = offset + boundaries[i]
        end = offset + boundaries[i + 1]
        count = end - begin
        audio[begin:end] += 0.2 * np.sin(phase + 2 * np.pi * frequency * np.arange(count) / fs)
        phase = (phase + 2 * np.pi * frequency * count / fs) % (2 * np.pi)
    return audio


def test_official_jt65_vector():
    assert encode_channel_symbols(PACKED) == CHANNEL
    decoded, errors = decode_channel_symbols(CHANNEL)
    assert decoded == PACKED and errors == []
    assert unpack_message(decoded) == "G3LTF DL9KR JO40"
    assert pack_message("G3LTF DL9KR JO40") == PACKED


def test_rs_corrects_errors_and_rejects_excess():
    codeword = rs_encode(PACKED)
    rng = np.random.default_rng(11)
    for count in (1, 5, 25):
        damaged = codeword[:]
        for position in rng.choice(63, count, replace=False):
            damaged[position] ^= int(rng.integers(1, 64))
        decoded, positions = rs_decode(damaged)
        assert decoded == PACKED
        assert len(positions) == count
    damaged = codeword[:]
    for position in rng.choice(63, 26, replace=False):
        damaged[position] ^= int(rng.integers(1, 64))
    try:
        rs_decode(damaged)
    except ValueError:
        pass
    else:
        raise AssertionError("26 erreurs RS doivent être rejetées")


def test_message_roundtrips():
    for text in ("CQ F1ABC JN18", "G3LTF DL9KR -12", "G3LTF DL9KR RO", "HELLO WORLD"):
        packed = pack_message(text)
        assert unpack_message(packed) == text
        decoded, _ = decode_channel_symbols(encode_channel_symbols(packed))
        assert unpack_message(decoded) == text


def test_audio_decode_and_stream():
    audio = synth_audio()
    direct = decode_jt65(audio)
    assert [item[0] for item in direct] == ["G3LTF DL9KR JO40"]
    output = []
    decoder = make_decoder("JT65", 12000.0, 1500.0, output.append)
    assert isinstance(decoder, JT65Decoder)
    for begin in range(0, len(audio), 4096):
        decoder.process(audio[begin:begin + 4096])
        decoder.on_timer()
    decoder.on_timer()
    assert output == ["G3LTF DL9KR JO40\n"]


def test_noise_carrier_and_short_inputs_are_silent():
    rng = np.random.default_rng(22)
    noise = rng.normal(0.0, 0.2, int(52 * 12000)).astype(np.float32)
    assert decode_jt65(noise) == []
    carrier = (0.2 * np.sin(2 * np.pi * 1270.5 * np.arange(len(noise)) / 12000.0)).astype(np.float32)
    assert decode_jt65(carrier) == []
    decoder = JT65Decoder(12000.0)
    for count in (0, 100, 1000, 4464, 10000):
        assert decoder.process(np.zeros(count, dtype=np.float32)) == []
        assert decoder.flush() == []
