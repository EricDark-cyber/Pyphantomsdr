"""VDL2 : salves fabriquées ici d'après la description du format (OACI, annexe 10), puis émises et relues."""
import math

import numpy as np
import pytest

from radiolab.dsp import vdl2 as v2
from radiolab.dsp.acars import _char_bits, crc_block

GROUND, PLANE = 0x2D4917, 0x39A123
METAR = "METAR LFML 311200Z 32018G30KT 9999 FEW040 08/M01 Q1016 NOSIG="


# ------------------------------------------------------------------ fabrication
def address(kind, ident, flag=0, last=False):
    v = int(format(flag << 27 | kind << 24 | ident, "028b")[::-1], 2)
    out = [(v >> 7 * k & 0x7F) << 1 for k in range(4)]
    out[3] |= last
    return bytes(out)


def frame(to, by, control, body):
    data = address(*to) + address(*by, last=True) + bytes([control]) + body
    crc = v2.check(data) ^ 0xFFFF
    return data + bytes([crc & 0xFF, crc >> 8])


def signalling(tags):
    part = b"".join(bytes([t, len(v)]) + v for t, v in tags)
    return b"\x82\xF0" + len(part).to_bytes(2, "big") + part


def twelve(lat, lon):
    return ((int(round(lat * 10)) & 0xFFF) << 12 | int(round(lon * 10)) & 0xFFF).to_bytes(3, "big")


def acars(registration, label, block, text):
    chars = "2" + registration.rjust(7, ".") + "\x15" + label + block + "\x02" + text + "\x03"
    raw = bytes(sum(b << k for k, b in enumerate(_char_bits(ord(c)))) for c in chars)
    crc = crc_block(raw)
    return b"\xff\xff\x01" + raw + bytes([crc & 0xFF, crc >> 8, 0x7F])


def position(lat=43.9, lon=5.4, thousands=36):
    return frame((4, GROUND), (1, PLANE), 0xAF, signalling([(1, b"\x00"), (0x84, twelve(lat, lon) + bytes([thousands]))]))


def beacon():
    return frame((7, 0xFFFFFF), (4, GROUND), 0xAF, signalling([(0xC1, b"LFML"), (0xC8, twelve(43.4, 5.2))]))


def message(text, block="1", registration="F-GKXA", up=False, number=0):
    ends = ((1, PLANE), (4, GROUND)) if up else ((4, GROUND), (1, PLANE))
    return frame(*ends, number << 1, acars(registration, "H1", block, text))


def symbols(frames):
    """Trames -> rotations successives, mise en route comprise."""
    flag = "01111110"
    line = flag
    for f in frames:
        bits = "".join(format(b, "08b")[::-1] for b in f)
        line += bits.replace("11111", "111110") + flag
    length = len(line)
    octets, rows, spare = v2.layout(length)
    data = np.packbits(np.array([int(c) for c in line.ljust(8 * octets, "0")], dtype=np.uint8).reshape(-1, 8), axis=1, bitorder="little")[:, 0]
    blocks, checks, at = [], [], 0
    for n, s in zip(rows, spare):
        block = np.zeros(249, dtype=np.int64)
        block[:n] = data[at:at + n]
        at += n
        blocks.append(block)
        checks.append(v2.CODE.encode(block[::-1])[::-1][:s])
    sent = [int(b[c]) for c in range(max(rows)) for b, n in zip(blocks, rows) if c < n]
    sent += [k[c] for c in range(max(spare)) for k in checks if c < len(k)]
    head = int(format(length, "017b")[::-1], 2) << 5
    for k in range(5):
        head |= (bin(head & v2.CHECKS[k] & ~0x1F).count("1") & 1) << (4 - k)
    bits = np.array([int(c) for c in format(head, "025b") + "".join(format(b, "08b")[::-1] for b in sent)], dtype=np.uint8)
    bits = np.concatenate([bits ^ v2.SCRAMBLE[: len(bits)], np.zeros(-len(bits) % 3, np.uint8)]).reshape(-1, 3)
    turn = {int(g): k for k, g in enumerate(v2.GRAY)}
    return np.concatenate([[0, 4, 0, 4, 0], v2.TURNS, [turn[int(a) << 2 | int(b) << 1 | int(c)] for a, b, c in bits], [0, 0]])


def emit(frames, fs):
    """Impulsions en cosinus surélevé, comme un vrai émetteur."""
    phase = np.exp(1j * np.pi / 4 * np.cumsum(symbols(frames)))
    step = fs / v2.BAUD
    n = int((len(phase) + 12) * step)
    z = np.zeros(n, np.complex128)
    for k, p in enumerate(phase):
        a = int((k + 0.5) * step)
        t = (np.arange(a, a + int(11 * step)) - (k + 6) * step) / step
        t = np.where(np.abs(np.abs(1.2 * t) - 1) < 1e-6, t + 1e-4, t)
        z[a:a + len(t)] += p * np.sinc(t) * np.cos(0.6 * np.pi * t) / (1 - (1.2 * t) ** 2)
    return z


def scene(items, seconds, fs, center, noise=0.01, seed=2):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    z = noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
    for at, frames, freq, level in items:
        s = emit(frames, fs)
        i = int(at * fs)
        z[i:i + len(s)] += level * s * np.exp(2j * np.pi * (freq - center) / fs * np.arange(i, i + len(s)))
    return z.astype(np.complex64)


def listen(z, fs, center):
    lines = []
    listener = v2.Vdl2Listener(fs, center, lines.append)
    for i in range(0, len(z), 20_011):
        listener.process_iq(z[i:i + 20_011])
    listener.process_iq(np.zeros(int(0.1 * fs), np.complex64))
    return listener, "".join(lines)


FS, CENTER = 500_000.0, 136.8125e6


# ------------------------------------------------------------------ essais
def test_identity_position_and_stations_on_several_channels():
    z = scene([(0.10, [beacon()], 136.975e6, 0.3), (0.12, [position()], 136.725e6 + 300.0, 0.2),
               (0.30, [message("M01AAF1234" + "x" * 30), frame((4, GROUND), (1, PLANE), 0x01, b"")], 136.725e6 - 250.0, 0.1)], 0.6, FS, CENTER)
    listener, text = listen(z, FS, CENTER)
    assert listener.count == 4, listener.status()
    assert "Station au sol 2D4917 (LFML) : 43,4° 5,2°" in text
    assert "Avion 39A123 : 43,9° 5,4° à 36 000 pieds  [136,725 MHz]" in text
    assert "Avion F-GKXA (39A123), vol AF1234 : 43,9° 5,4° à 36 000 pieds" in text
    assert "1 avion(s), 1 station(s) au sol" in listener.status() and "136,725 (3)" in listener.status()


def test_message_text_is_never_shown_except_weather():
    secret = "M02AAF1234SECRET CREW PAX MESSAGE FOR SOMEBODY ELSE"
    long = "TEXTE PRIVE " + METAR + " AUTRE TEXTE PRIVE"
    z = scene([(0.1, [message(secret)], 136.975e6, 0.3), (0.3, [message(long, "A", up=True, number=1)], 136.975e6, 0.3)], 0.8, FS, CENTER)
    listener, text = listen(z, FS, CENTER)
    assert listener.count == 2
    assert "VDL2 météo  F-GKXA  METAR LFML 311200Z 32018G30KT 9999 FEW040 08/M01 Q1016 NOSIG=" in text
    kept = text + repr(listener.messages) + repr(listener.aircraft) + listener.status()
    for word in ("SECRET", "CREW", "PRIVE", "AUTRE", "SOMEBODY"):
        assert word not in kept


def test_weather_reaches_the_metar_list():
    from radiolab.dsp.metar import MetarCollector
    found = MetarCollector().feed("18:43:12  VDL2 météo  F-GKXA  %s\n" % METAR)
    assert len(found) == 1 and found[0]["source"] == "F-GKXA" and found[0]["icao"] == "LFML"


def test_long_burst_and_correction():
    """Plusieurs blocs de Reed-Solomon ; quelques symboles effacés par un parasite."""
    frames = [message("M03AAF1234" + "LONG TEXT 0123456789 " * 9, number=k % 8) for k in range(4)]
    s = scene([(0.05, frames, 136.875e6, 0.3)], 0.6, FS, CENTER)
    step = FS / v2.BAUD
    for k in (180, 420, 777):
        i = int(0.05 * FS + k * step)
        s[i:i + int(2 * step)] = 0
    listener, text = listen(s, FS, CENTER)
    assert listener.count == 4 and "vol AF1234" in text


def test_weak_and_distorted_signal():
    """Signal à 21 dB du bruit dans son canal, déformé par un écho : l'égaliseur le redresse."""
    clean = scene([(0.05 + 0.1 * k, [position(43.0 + k, 5.0)], 136.825e6, 1.0) for k in range(5)], 0.65, FS, CENTER, noise=0.0)
    late = int(20e-6 * FS)
    echo = clean + 0.35j * np.concatenate([np.zeros(late, np.complex64), clean[:-late]])
    rng = np.random.default_rng(6)
    level = math.sqrt(FS / 14e3) * 10 ** (-21 / 20)
    noisy = echo + level * (rng.standard_normal(len(echo)) + 1j * rng.standard_normal(len(echo))) / math.sqrt(2)
    listener, _ = listen(noisy.astype(np.complex64), FS, CENTER)
    assert listener.count >= 4


def test_nothing_on_noise_or_other_signals():
    rng = np.random.default_rng(3)
    n = int(20 * FS)
    noise = 0.1 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    am = (1 + 0.8 * np.sin(2 * np.pi * 900 / FS * np.arange(n))) * np.exp(2j * np.pi * 62_500 / FS * np.arange(n))
    random = np.exp(1j * np.pi / 4 * np.cumsum(np.repeat(rng.integers(0, 8, n // 48 + 1), 48)[:n] * (np.arange(n) % 48 == 0)))
    for z in (noise, noise + am, noise + random * np.exp(2j * np.pi * -37_500 / FS * np.arange(n))):
        listener, text = listen(z.astype(np.complex64), FS, CENTER)
        assert text == "" and listener.count == 0


def test_header_code_corrects_one_bit():
    turn = {int(g): k for k, g in enumerate(v2.GRAY)}
    assert len(turn) == 8
    for length in (104, 572, 9000):
        head = int(format(length, "017b")[::-1], 2) << 5
        for k in range(5):
            head |= (bin(head & v2.CHECKS[k] & ~0x1F).count("1") & 1) << (4 - k)
        bits = np.array([int(c) for c in format(head, "025b")])
        assert v2.header_length(bits) == length
        for k in range(3, 25):
            wrong = bits.copy()
            wrong[k] ^= 1
            assert v2.header_length(wrong) == length, k


def test_out_of_band_says_so():
    listener = v2.Vdl2Listener(2_500_000.0, 403e6)
    listener.process_iq(np.zeros(1000, np.complex64))
    assert listener.channels == [] and "accorder vers 136,690 MHz" in listener.status()
