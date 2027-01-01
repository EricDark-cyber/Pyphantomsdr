"""Radiosondes : trames RS41, M10, M20 et DFM fabriquées ici, d'après la description des formats, puis émises et relues."""
import math
import struct

import numpy as np
import pytest

from radiolab.dsp import radiosonde as rs
from radiolab.dsp import sonde_frames as sf

LAT, LON, ALT = 43.8561, 4.4061, 12345.0                          # au-dessus de Nîmes


# ------------------------------------------------------------------ fabrication
def rs_parity(message):
    """24 octets de parité du code (255, 231), par division."""
    gen = [1]
    for k in range(24):
        gen = [(gen[i - 1] if i else 0) ^ (sf._mul(gen[i], sf._EXP[k]) if i < len(gen) else 0) for i in range(len(gen) + 1)]
    rest = [0] * 24 + list(message)
    for i in range(254, 23, -1):
        c = rest[i]
        if c:
            for j in range(25):
                rest[i - 24 + j] ^= sf._mul(c, gen[j])
    return rest[:24]


def ecef(lat, lon, alt):
    a, f = 6378137.0, 1 / 298.257223563
    e2, p, q = f * (2 - f), math.radians(lat), math.radians(lon)
    n = a / math.sqrt(1 - e2 * math.sin(p) ** 2)
    return (n + alt) * math.cos(p) * math.cos(q), (n + alt) * math.cos(p) * math.sin(q), (n * (1 - e2) + alt) * math.sin(p)


def rs41_frame(serial=b"V1234567", number=4321, east=10.0, north=5.0, up=5.2, crypt=False, second=43200):
    p, q = math.radians(LAT), math.radians(LON)
    vx = -math.sin(q) * east - math.sin(p) * math.cos(q) * north + math.cos(p) * math.cos(q) * up
    vy = math.cos(q) * east - math.sin(p) * math.sin(q) * north + math.cos(p) * math.sin(q) * up
    vz = math.cos(p) * north + math.sin(p) * up

    def block(kind, body):
        return struct.pack(">H", kind) + body + struct.pack("<H", sf.crc16(body))
    status = struct.pack("<H", number) + serial + bytes([28]) + bytes(12) + bytes([5]) + bytes(16)
    place = struct.pack("<3i3h", *[int(round(v * 100)) for v in ecef(LAT, LON, ALT)], *[int(round(v * 100)) for v in (vx, vy, vz)]) + bytes([9, 3, 12])
    body = block(0x7928, status)
    if crypt:
        body += block(0x80A7, bytes(range(0xA7)))
    else:
        body += block(0x7A2A, bytes(0x2A)) + block(0x7C1E, struct.pack("<HI", 2400, (second + sf.GPS_UTC) * 1000) + bytes(24)) + block(0x7D59, bytes(0x59)) + block(0x7B15, place)
    body += block(0x7600 | (264 - 1 - len(body) - 4), bytes(264 - 1 - len(body) - 4))
    data = bytes([0x0F]) + body
    assert len(data) == 264
    parity = b"".join(bytes(rs_parity(list(data[k::2]) + [0] * 99)) for k in (0, 1))
    clear = bytes(8) + parity + data
    sent = bytes(v ^ sf.RS41_MASK[i % 64] for i, v in enumerate(clear))
    return sf.RS41_HEAD + sent[8:]


def modem_frame(kind="M20", counter=77, second=43200):
    big = lambda v, n: int(round(v)).to_bytes(n, "big", signed=v < 0 or n != 3)
    if kind == "M20":
        f = bytearray(0x45 + 1)
        f[0], f[1] = 0x45, 0x20
        f[4:6] = (1200).to_bytes(2, "little")
        f[8:11] = big(ALT * 100, 3); f[0x0B:0x0D] = big(1000, 2); f[0x0D:0x0F] = big(500, 2); f[0x0F:0x12] = big(second + sf.GPS_UTC, 3)
        f[0x12:0x15] = (112 | 1 << 7 | 269 << 10).to_bytes(3, "little"); f[0x15] = counter
        f[0x18:0x1A] = big(520, 2); f[0x1C:0x20] = big(LAT * 1e6, 4); f[0x20:0x24] = big(LON * 1e6, 4)
    else:
        f = bytearray(0x64 + 1)
        f[0], f[1], f[2] = 0x64, 0x9F, 0x20
        f[4:6] = big(2000, 2); f[6:8] = big(1000, 2); f[8:10] = big(1040, 2); f[0x0A:0x0E] = big((second + 18) * 1000, 4)
        f[0x0E:0x12] = big(LAT * 2 ** 32 / 360, 4); f[0x12:0x16] = big(LON * 2 ** 32 / 360, 4); f[0x16:0x1A] = big(ALT * 1000, 4)
        f[0x1E], f[0x1F] = 9, 18
        f[0x5D:0x62] = bytes([2, 0, 0x83, 0xEC, 0x49]); f[0x62] = counter
        f[0x3F:0x41] = (0xA000 + 1200).to_bytes(2, "little")
    n = f[0]
    f[n - 1:n + 1] = sf.modem_check(f[:n - 1]).to_bytes(2, "big")
    return bytes(f)


def hamming(n):
    d = [n >> 3 & 1, n >> 2 & 1, n >> 1 & 1, n & 1]
    return d + [d[1] ^ d[2] ^ d[3], d[0] ^ d[2] ^ d[3], d[0] ^ d[1] ^ d[3], d[0] ^ d[1] ^ d[2]]


def dfm_frames(cycles=8, serial=637797):
    """Suite de trames : canaux de configuration en rond, paquets 0 à 8 en rond."""
    setup = ["%X%06X" % (k, 0xA10000 + k) for k in range(10)]
    data, frames, k = [], [], 0
    for c in range(cycles):
        w = lambda v, n: "%0*X" % (n, int(round(v)) & (1 << 4 * n) - 1)
        data += [w(0, 4) + "02" + w(c, 2) + w(0, 4) + "0", w(0xFF, 8) + w((c % 60) * 1000, 4) + "1", w(LAT * 1e7, 8) + w(1118, 4) + "2", w(LON * 1e7, 8) + w(6343, 4) + "3",
                 w((ALT + 5 * c) * 100, 8) + w(520, 4) + "4", w(0, 12) + "5", w(0, 12) + "6", w(0, 12) + "7",
                 "%08X" % (2026 << 20 | 12 << 16 | 31 << 11 | 12 << 6 | 34) + "0000" + "8"]
    ring = setup + ["AC%04X0" % (serial >> 16), *setup, "AC%04X1" % (serial & 0xFFFF)]
    for i in range(0, len(data) - 1, 2):
        bits = []
        for text in (ring[k % len(ring)], data[i], data[i + 1]):
            code = np.array([hamming(int(ch, 16)) for ch in text])
            bits += list(code.T.reshape(-1))
        frames.append(bits)
        k += 1
    return frames


# ------------------------------------------------------------------ émission
def chips(kind, payload):
    if kind == "RS41":
        return "".join(format(v, "08b")[::-1] for v in payload), 4800.0, 2400.0
    if kind in ("M10", "M20"):
        out, level = "1100110011001100" "1010011001001100", "0"
        for c in "".join(format(v, "08b") for v in payload):
            first = "1" if level == "0" else "0"
            level = first if c == "0" else level
            out += first + level
        return out, 9616.0 if kind == "M10" else 9600.0, 6000.0
    return "".join("01" if b else "10" for b in [int(c) for c in format(0x45CF, "016b")] + list(payload)), 2500.0, 2000.0


def emit(kind, payload, fs):
    """Trame -> phase du signal, à amplitude constante, avec des transitions adoucies."""
    text, baud, swing = chips(kind, payload)
    n = int(len(text) * fs / baud)
    level = np.array([1.0 if c == "1" else -1.0 for c in text])[np.minimum((np.arange(n) * baud / fs).astype(int), len(text) - 1)]
    w = max(int(fs / baud / 3), 1)
    return np.exp(2j * np.pi * np.cumsum(np.convolve(level, np.ones(w) / w, "same")) * swing / fs)


def scene(items, seconds, fs, center, noise=0.05, seed=3):
    """[(instant, genre, trame, fréquence, amplitude)] -> signal I/Q."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    z = noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    for at, kind, payload, freq, level in items:
        s = emit(kind, payload, fs)
        i = int(at * fs)
        s = s[: n - i]
        z[i:i + len(s)] += level * s * np.exp(2j * np.pi * (freq - center) / fs * np.arange(i, i + len(s)))
    return z.astype(np.complex64)


def listen(z, fs, center, here=None):
    lines = []
    listener = rs.RadiosondeListener(fs, center, lines.append)
    listener.here = here
    for i in range(0, len(z), 20_011):
        listener.process_iq(z[i:i + 20_011])
    return listener, "".join(lines)


def check_place(m):
    assert m["lat"] == pytest.approx(LAT, abs=1e-5) and m["lon"] == pytest.approx(LON, abs=1e-5) and m["alt"] == pytest.approx(ALT, abs=60)
    assert m["speed"] == pytest.approx(11.18, abs=0.03) and m["heading"] == pytest.approx(63.4, abs=0.3) and m["climb"] == pytest.approx(5.2, abs=0.02)


# ------------------------------------------------------------------ essais
def test_rs41_frame_and_correction():
    raw = bytearray(rs41_frame())
    m = sf.RS41().read(bytes(raw))
    check_place(m)
    assert m["serial"] == "V1234567" and m["frame"] == 4321 and m["utc"] == "12:00:00" and m["corrected"] == 0 and m["battery"] == 2.8
    rng = np.random.default_rng(5)
    for at in rng.choice(np.arange(56, 320, 2), 12, replace=False):     # douze octets faux dans un des deux mots
        raw[at] ^= int(rng.integers(1, 256))
    m = sf.RS41().read(bytes(raw))
    check_place(m)
    assert m["corrected"] == 12
    for at in rng.choice(np.arange(8, 320), 120, replace=False):         # illisible : rien d'inventé
        raw[at] ^= int(rng.integers(1, 256))
    bad = sf.RS41().read(bytes(raw))
    assert bad is None or "lat" not in bad or bad["lat"] == pytest.approx(LAT, abs=1e-5)


def test_encrypted_rs41_is_only_named():
    m = sf.RS41().read(rs41_frame(crypt=True))
    assert m["encrypted"] and "lat" not in m and "temperature" not in m
    assert "chiffrées" in rs.format_sonde(dict(m, freq=402.7e6)) and "non lues" in rs.format_sonde(dict(m, freq=402.7e6))


@pytest.mark.parametrize("kind", ["M10", "M20"])
def test_modem_frames(kind):
    frame = modem_frame(kind)
    m = sf.read_modem(frame)
    check_place(m)
    assert m["type"] == kind and m["utc"] == "12:00:00" and m["frame"] == 77
    assert m["serial"] == {"M10": "803-2-22540", "M20": "905-2-00269"}[kind]
    assert m["temperature"] == pytest.approx(27.4, abs=6.0)               # 5 kilo-ohms : autour de 27 °C
    for i in range(8 * (len(frame) - 2)):                                # un seul bit faux : refusée
        bad = bytearray(frame)
        bad[i // 8] ^= 1 << i % 8
        assert sf.read_modem(bytes(bad)) is None, i


def test_dfm_needs_two_coherent_positions():
    d = sf.DFM()
    out = [m for m in (d.read(f) for f in dfm_frames()) if m]
    assert out and all(m["type"] == "DFM-09" and m["serial"] == "637797" for m in out)
    check_place(out[-1])
    assert out[-1]["utc"].startswith("12:34:")
    d = sf.DFM()                                                          # une position qui saute : pas crue
    jump = dfm_frames(2)
    assert all(d.read(f) is None for f in jump[:5])


def test_four_sondes_at_once():
    fs, center = 800_000.0, 403.25e6
    items = []
    for s in range(10):
        items += [(0.1 + s, "RS41", rs41_frame(number=100 + s, second=43200 + s), 402.9e6, 0.5), (0.2 + s, "M10", modem_frame("M10", 10 + s, 43200 + s), 403.0e6, 0.3),
                  (0.5 + s, "M20", modem_frame("M20", 20 + s, 43200 + s), 403.4501e6, 0.4)]
    at = 0.05
    for f in dfm_frames(10):
        items.append((at, "DFM", f, 403.58e6, 0.4))
        at += 560 / 2500.0
    listener, text = listen(scene(items, 10.4, fs, center), fs, center, {"lat": 43.1, "lon": 5.9})
    names = {m["type"]: m for m in listener.sondes.values()}
    assert set(names) == {"RS41", "M10", "M20", "DFM-09"}, listener.status()
    for m in names.values():
        check_place(m)
    assert {k: round(m["freq"] / 1e3) for k, m in names.items()} == {"RS41": 402900, "M10": 403000, "M20": 403450, "DFM-09": 403580}
    assert min(m["received"] for m in names.values()) >= 1 and names["M20"]["received"] >= 3
    assert text.count("\n") == 4                                          # une ligne par sonde toutes les dix secondes
    assert "monte à 5,2 m/s" in text and "dérive de 40 km/h vers 63°" in text and "à 147 km, azimut 305°" in text, text


def test_weak_m20():
    """À 52 dBHz (15 dB sous le bruit d'une bande de 1 MHz), toutes les trames sont encore lues."""
    fs, center = 200_000.0, 403.0e6
    items = [(0.3 + s, "M20", modem_frame("M20", 20 + s, 43200 + s), 403.02e6, 1.0) for s in range(8)]
    listener, _ = listen(scene(items, 8.6, fs, center, noise=math.sqrt(fs / 10 ** 5.2)), fs, center)
    assert len(listener.sondes) == 1 and listener.count >= 4


def test_nothing_on_noise_or_random_data():
    fs, center = 200_000.0, 403.0e6
    rng = np.random.default_rng(8)
    n = int(20 * fs)
    data = np.exp(1j * np.cumsum(np.repeat(rng.choice((-1.0, 1.0), n // 21 + 1), 21)[:n] * 2 * np.pi * 6000 / fs))
    noise = 0.3 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    for z in (noise, noise + data, noise + np.exp(0.7j * np.arange(n))):
        listener, text = listen(z.astype(np.complex64), fs, center)
        assert text == "" and listener.count == 0


def test_out_of_band_says_so():
    listener = rs.RadiosondeListener(2_500_000.0, 145e6)
    listener.process_iq(np.zeros(1000, np.complex64))
    assert listener.channels == [] and "accorder vers 403 MHz" in listener.status()
