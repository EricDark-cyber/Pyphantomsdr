"""Tests unitaires synthétiques des décodeurs Olivia et Contestia.

Les signaux fabriqués ici servent uniquement à vérifier l'algorithme. Ils ne
sont pas des captures radio et ne constituent pas une validation over-the-air.
"""
import numpy as np
import pytest

from radiolab.dsp.hfdigi import make_decoder
from radiolab.dsp.olivia import ContestiaDecoder, OliviaDecoder


_OLIVIA_CODE = 0xE257E6D0291574EC
_CONTESTIA_CODE = 0xEDB88320


def _ifht(values):
    a = np.asarray(values, dtype=np.float64).copy()
    step = len(a) // 2
    while step:
        for start in range(0, len(a), 2 * step):
            for pos in range(start, start + step):
                left, right = a[pos], a[pos + step]
                a[pos] = left - right
                a[pos + step] = left + right
        step //= 2
    return a


def _character(value, contestia):
    value = ord(value)
    if not contestia:
        return value & 127
    value = ord(chr(value).upper())
    if value == 32:
        return 59
    if value == 13:
        return 60
    if value == 10:
        return 0
    if 33 <= value <= 90:
        return value - 32
    if value == 8:
        return 61
    if value == 0:
        return 0
    return ord("?") - 32


def _encode_block(chars, contestia):
    bits = 4
    size = 32 if contestia else 64
    code = _CONTESTIA_CODE if contestia else _OLIVIA_CODE
    shift = 5 if contestia else 13
    output = np.zeros(size, dtype=np.uint8)
    for freq_bit in range(bits):
        value = _character(chars[freq_bit], contestia)
        spectrum = np.zeros(size)
        if value < size:
            spectrum[value] = 1
        else:
            spectrum[value - size] = -1
        spectrum = _ifht(spectrum)
        code_bit = (freq_bit * shift) & (size - 1)
        for time_bit in range(size):
            if (code >> code_bit) & 1:
                spectrum[time_bit] = -spectrum[time_bit]
            code_bit = (code_bit + 1) & (size - 1)
            if spectrum[time_bit] < 0:
                output[time_bit] |= 1 << ((freq_bit + time_bit) % bits)
    return output


def _encode(text, contestia):
    result = []
    for start in range(0, len(text), 4):
        block = list(text[start:start + 4])
        block += ["\x00"] * (4 - len(block))
        result.extend(_encode_block(block, contestia))
    return np.asarray(result, dtype=np.uint8)


def _modulate(symbols, fs=12000, center=1500, bandwidth=1500):
    """Modulation MFSK de référence, avec impulsions cosinuelles chevauchantes."""
    tones = 16
    baud = bandwidth / tones
    n = round(fs / baud)
    length = 2 * n
    first = center - (bandwidth - baud) / 2
    first_bin = round(first / (fs / length))
    tap = np.zeros(length)
    pointer = 0
    phase = 0
    shape = 1 - np.cos(2 * np.pi * np.arange(length) / length)
    rng = np.random.default_rng(123)
    output = []
    for symbol in symbols:
        tone = int(symbol) ^ (int(symbol) >> 1)
        frequency = first_bin + 2 * tone
        phase = (phase + frequency * (n // 2 - length // 2)) % length
        for t in range(length):
            tap[(pointer + t) % length] += np.cos(2 * np.pi * phase / length) * shape[t]
            phase = (phase + frequency) % length
        phase = (phase + frequency * (n // 2 + length // 2)) % length
        phase = (phase + (length // 4 if rng.integers(2) else -length // 4)) % length
        for _ in range(n):
            output.append(tap[pointer])
            tap[pointer] = 0
            pointer = (pointer + 1) % length
    return np.asarray(output, dtype=np.float32)


def _audio(contestia, text="CQ TEST 123"):
    symbols = _encode(text, contestia)
    audio = _modulate(symbols)
    return np.pad(audio, (0, 4 * 128)).astype(np.float32)


@pytest.mark.parametrize("kind,contestia", [("OLIVIA", False), ("CONTESTIA", True)])
def test_reference_text_and_audio_fragmentation(kind, contestia):
    text = "cq test 123" if contestia else "CQ TEST 123"
    expected = "CQ TEST 123"
    audio = _audio(contestia, text)
    outputs = []
    for chunk in (len(audio), 997, 512, 128):
        seen = []
        decoder = make_decoder(kind, 12000, 1500, seen.append)
        assert isinstance(decoder, ContestiaDecoder if contestia else OliviaDecoder)
        for start in range(0, len(audio), chunk):
            decoder.process(audio[start:start + chunk])
        outputs.append("".join(seen))
    assert outputs == [expected] * len(outputs)


@pytest.mark.parametrize("kind", ["OLIVIA", "CONTESTIA"])
@pytest.mark.parametrize("signal", ["noise", "silence", "carrier"])
def test_no_invented_text_on_unmodulated_signals(kind, signal):
    rng = np.random.default_rng(4)
    fs = 12000
    n = 2 * fs
    t = np.arange(n) / fs
    if signal == "noise":
        audio = (0.2 * rng.standard_normal(n)).astype(np.float32)
    elif signal == "silence":
        audio = np.zeros(n, dtype=np.float32)
    else:
        audio = (0.3 * np.sin(2 * np.pi * 1000 * t)
                 + 0.003 * rng.standard_normal(n)).astype(np.float32)
    seen = []
    decoder = make_decoder(kind, fs, 1500, seen.append)
    for start in range(0, n, 1000):
        decoder.process(audio[start:start + 1000])
    assert seen == []


def test_rejects_non_power_of_two_tone_count():
    with pytest.raises(ValueError):
        OliviaDecoder(tones=15)
    with pytest.raises(ValueError):
        ContestiaDecoder(bandwidth=0)
