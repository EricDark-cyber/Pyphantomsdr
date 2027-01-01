"""Packet AX.25 (APRS 1200 bauds en FM, packet HF 300 bauds en BLU), anti-fading, binaural, forme du filtre."""
import numpy as np
import pytest
from radiolab.dsp.receiver import Receiver
from radiolab.dsp.packet import crc16_x25, parse_ax25

FS = 250e3
OFF = 30e3


def test_crc_reference_value():
    assert crc16_x25(b"123456789") == 0x906E                 # valeur de contrôle publiée du CRC-16/X.25


def ax25_frame(src, dest, path, info):
    def addr(call, last):
        name, _, ssid = call.partition("-")
        return bytes((ord(c) << 1) for c in name.ljust(6)) + bytes([0x60 | (int(ssid or 0) << 1) | int(last)])
    calls = [dest, src] + path
    body = b"".join(addr(c, i == len(calls) - 1) for i, c in enumerate(calls)) + b"\x03\xf0" + info.encode()
    fcs = crc16_x25(body)
    return body + bytes([fcs & 0xFF, fcs >> 8])


def afsk_audio(frames, baud, f_mark, f_space, fs=FS):
    bits = []
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    for frame in frames:
        bits += flag * 30
        ones = 0
        for byte in frame:
            for k in range(8):
                b = (byte >> k) & 1
                bits.append(b)
                ones = ones + 1 if b else 0
                if ones == 5:
                    bits.append(0); ones = 0                 # bit de bourrage
        bits += flag * 4
    tone, level = [], 1
    for b in bits:                                           # NRZI : un 0 change de tonalité
        if b == 0:
            level ^= 1
        tone.append(level)
    n = int(len(tone) * fs / baud)
    idx = np.minimum((np.arange(n) * baud / fs).astype(np.int64), len(tone) - 1)
    f = np.where(np.array(tone)[idx] == 1, f_mark, f_space)
    return np.sin(2 * np.pi * np.cumsum(f) / fs)


def add_noise(x, snr_db, seed=0):
    r = np.random.default_rng(seed)
    sigma = np.sqrt(np.mean(np.abs(x) ** 2) * 10 ** (-snr_db / 10) * FS / 2500.0)
    return (x + sigma * (r.standard_normal(len(x)) + 1j * r.standard_normal(len(x))) / np.sqrt(2)).astype(np.complex64)


FRAMES = [ax25_frame("F4TEST-9", "APRS", ["WIDE1-1", "WIDE2-2"], "!4852.00N/00220.00E>RadioLab"),
          ax25_frame("F1ABC", "APDR16", [], ">Bonjour de Paris")]
EXPECTED = ["F4TEST-9>APRS,WIDE1-1,WIDE2-2:!4852.00N/00220.00E>RadioLab", "F1ABC>APDR16:>Bonjour de Paris"]


def test_parse_ax25():
    assert parse_ax25(FRAMES[0][:-2]) == EXPECTED[0] and parse_ax25(b"\x00" * 20) is None


@pytest.mark.parametrize("noise", [0.002, 0.02])
def test_aprs_1200_in_nfm(noise):
    audio = afsk_audio(FRAMES, 1200, 1200.0, 2200.0)
    audio = np.concatenate([np.zeros(int(FS * 0.3)), audio, np.zeros(int(FS * 0.3))])
    phase = 2 * np.pi * OFF * np.arange(len(audio)) / FS + 2 * np.pi * 3000 * np.cumsum(audio) / FS
    r = np.random.default_rng(2)
    iq = (0.1 * np.exp(1j * phase) + noise * (r.standard_normal(len(audio)) + 1j * r.standard_normal(len(audio)))).astype(np.complex64)
    rx = Receiver(FS); rx.set_mode("NFM"); rx.set_offset(OFF); rx.set_digi("APRS1200")
    assert rx.digi is not None
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768])
    assert "".join(rx.digi_text).splitlines() == EXPECTED
    rx.set_mode("USB"); assert rx.digi is None                # ce décodeur n'a de sens qu'en FM étroite


@pytest.mark.parametrize("mode", ["USB", "LSB"])
def test_packet_300_in_ssb(mode):
    audio = afsk_audio(FRAMES, 300, 1600.0, 1800.0)
    t = np.arange(len(audio)) / FS
    # émission BLU : chaque tonalité audio f devient une raie à (porteuse +/- f)
    sign = 1 if mode == "USB" else -1
    f = sign * tone_track(FRAMES)
    iq = 0.02 * np.exp(1j * (2 * np.pi * OFF * t + 2 * np.pi * np.cumsum(f) / FS))
    rx = Receiver(FS); rx.set_mode(mode); rx.set_offset(OFF); rx.set_digi("PACKET300", 1700.0)
    iq = add_noise(iq, 15)
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768])
    assert "".join(rx.digi_text).splitlines() == EXPECTED


def tone_track(frames, baud=300, f_mark=1600.0, f_space=1800.0):
    """Fréquence audio instantanée de l'émission packet (même codage que afsk_audio)."""
    probe = afsk_audio(frames, baud, 1.0, 2.0)               # on ne garde que la longueur
    bits, flag = [], [0, 1, 1, 1, 1, 1, 1, 0]
    for frame in frames:
        bits += flag * 30
        ones = 0
        for byte in frame:
            for k in range(8):
                b = (byte >> k) & 1
                bits.append(b); ones = ones + 1 if b else 0
                if ones == 5:
                    bits.append(0); ones = 0
        bits += flag * 4
    tone, level = [], 1
    for b in bits:
        if b == 0:
            level ^= 1
        tone.append(level)
    idx = np.minimum((np.arange(len(probe)) * baud / FS).astype(np.int64), len(tone) - 1)
    return np.where(np.array(tone)[idx] == 1, f_mark, f_space)


def test_packet_silent_on_noise():
    r = np.random.default_rng(5)
    n = int(FS * 6)
    iq = (0.01 * (r.standard_normal(n) + 1j * r.standard_normal(n))).astype(np.complex64)
    for mode, kind in (("NFM", "APRS1200"), ("USB", "PACKET300")):
        rx = Receiver(FS); rx.set_mode(mode); rx.set_offset(OFF); rx.set_digi(kind, 1700.0)
        for i in range(0, n, 32768):
            rx.process(iq[i:i + 32768])
        assert "".join(rx.digi_text) == ""


# ---------------------------------------------------------------- décodeur en flux
AUDIO_FS = 12500.0                                           # débit audio que le récepteur donne aux décodeurs


def beacon(i, baud=1200, rate=1.0):
    frame = ax25_frame("F4ABC-%d" % (i % 15), "APRS", ["WIDE1-1"], "!4925.00N/00105.00E-balise %d" % i)
    return np.asarray(afsk_audio([frame], baud * rate, 1200.0, 2200.0, fs=AUDIO_FS))


def decode_audio(x, block=1250, baud=1200.0):
    from radiolab.dsp.packet import AFSKDecoder
    out = []
    d = AFSKDecoder(AUDIO_FS, baud, 1200.0, 2200.0, out.append)
    for k in range(0, len(x), block):
        d.process(x[k:k + block].astype(np.float32))
    return [o.strip() for o in out], d


def numbers(lines):
    return [int(line.rsplit(" ", 1)[-1]) for line in lines]


def test_packet_stream_many_stations_constant_cost():
    """Deux minutes et demie d'écoute, une station toutes les 4 s, chacune avec sa propre horloge :
    tout est lu, et l'état du décodeur ne grossit pas (l'ancien décodeur redémodulait tout son tampon)."""
    r = np.random.default_rng(2)
    total = int(AUDIO_FS * 150)
    x = 0.01 * r.standard_normal(total)
    at, i = int(AUDIO_FS), 0
    while at + int(AUDIO_FS * 1.5) < total:
        p = 0.3 * beacon(i, rate=float(r.uniform(0.985, 1.015)))             # rythme à 1,5 % près
        start = at + int(r.integers(0, 10))                                   # phase d'horloge quelconque
        x[start:start + len(p)] += p
        at += int(AUDIO_FS * 4) + 3
        i += 1
    lines, d = decode_audio(x)
    assert numbers(lines) == list(range(i)) and d.frames == i >= 36
    assert all(len(s.d) == d._keep and (s.frame is None or len(s.frame) <= d.MAX_BYTES + 1) for s in d._slicers)
    assert d._tail.shape == (2, d.m) and len(d._recent) <= 16 and len(d.messages) == i


def test_packet_clock_and_tone_balance():
    """Horloge de l'émetteur décalée de 2 % ; note aiguë affaiblie ou renforcée de 6 dB (selon l'émetteur et le récepteur FM)."""
    r = np.random.default_rng(3)
    for k, rate in enumerate((0.98, 0.99, 1.01, 1.02)):
        x = np.concatenate([np.zeros(3000), 0.3 * beacon(k, rate=rate), np.zeros(3000)]) + 0.005 * r.standard_normal(6000 + len(beacon(k, rate=rate)))
        assert numbers(decode_audio(x)[0]) == [k], rate
    for k, tilt_db in enumerate((-6.0, 6.0)):
        a = beacon(k)
        spec, f = np.fft.rfft(a), np.fft.rfftfreq(len(a), 1 / AUDIO_FS)
        a = np.fft.irfft(spec * 10 ** (tilt_db / 20 * np.clip((f - 1200.0) / 1000.0, -0.5, 1.5)), len(a))
        x = np.concatenate([np.zeros(3000), 0.3 * a, np.zeros(3000)])
        x = x + 0.03 * r.standard_normal(len(x))
        assert numbers(decode_audio(x)[0]) == [k], tilt_db    # lu une seule fois, bien que trois trancheurs travaillent


def test_packet_block_size_repeats_and_300_bauds():
    r = np.random.default_rng(4)
    same = 0.3 * beacon(7)
    x = np.concatenate([np.zeros(2000), same, np.zeros(900), 0.2 * beacon(8, rate=1.01), np.zeros(6000), same, np.zeros(2000)])
    x = x + 0.005 * r.standard_normal(len(x))
    for block in (1, 97, 1250, len(x)):                      # même résultat quelle que soit la taille des blocs
        if block == 1 and len(x) > 60000:
            continue
        assert numbers(decode_audio(x, block)[0]) == [7, 8, 7], block       # une balise répétée est affichée à chaque réception
    frame = ax25_frame("F4ABC-1", "APRS", [], ">HF 300 bauds 9")
    hf = np.asarray(afsk_audio([frame], 300 * 1.01, 1200.0, 2200.0, fs=AUDIO_FS))
    lines, d = decode_audio(np.concatenate([np.zeros(3000), 0.3 * hf, np.zeros(3000)]), baud=300.0)
    assert lines == ["F4ABC-1>APRS:>HF 300 bauds 9"] and d.synced
    from radiolab.dsp.packet import AFSKDecoder
    with pytest.raises(ValueError):
        AFSKDecoder(3000.0, 1200.0)                          # moins de 3 échantillons par bit


def test_packet_rejects_damaged_and_endless_frames():
    """Un seul bit faux : le CRC écarte la trame.  Un flot de bits sans drapeau de fin : abandon, pas d'accumulation."""
    from radiolab.dsp.packet import AFSKDecoder
    frame = bytearray(ax25_frame("F4ABC-2", "APRS", [], ">intact"))
    good = np.asarray(afsk_audio([bytes(frame)], 1200, 1200.0, 2200.0, fs=AUDIO_FS))
    frame[20] ^= 0x04
    bad = np.asarray(afsk_audio([bytes(frame)], 1200, 1200.0, 2200.0, fs=AUDIO_FS))
    lines, d = decode_audio(np.concatenate([np.zeros(2000), 0.3 * bad, np.zeros(2000), 0.3 * good, np.zeros(2000)]))
    assert lines == ["F4ABC-2>APRS:>intact"] and d.frames == 1
    d = AFSKDecoder(AUDIO_FS, 1200.0, 1200.0, 2200.0, None)
    s = d._slicers[0]
    d._hdlc(s, [0, 1, 1, 1, 1, 1, 1, 0] + [1, 0] * 4000, np.zeros(8008))    # un drapeau, puis 1000 octets sans fin
    assert s.frame is None


def test_aprs_positions():
    """Positions APRS : en clair et compressée (exemples de la spécification APRS 1.0.1), avec ou sans heure."""
    from radiolab.dsp.packet import aprs_position
    assert aprs_position("!4903.50N/07201.75W-Test 001234") == (49.05833, -72.02917, "/-", "Test 001234")
    assert aprs_position("/092345z4903.50N/07201.75W>Test1234") == (49.05833, -72.02917, "/>", "Test1234")
    assert aprs_position("=/5L!!<*e7>7P[essai") == (49.5, -72.75, "/>", "essai")              # compressée : 49°30' N, 72°45' O
    assert aprs_position("@092345z/5L!!<*e7>{?!") == (49.5, -72.75, "/>", "")
    assert aprs_position("!4925.00S\\00105.00E-") == (-49.41667, 1.08333, "\\-", "")
    assert aprs_position("!49  .  N/001  .  E-") == (49.0, 1.0, "/-", "")                       # position floue : chiffres absents lus 0
    for info in ("", ">statut sans position", "!0000.00N/00000.00E-", "!4925.00X/00105.00E-", "!9925.00N/00105.00E-", "!4925,00N/00105.00E-",
                 "!4925.00N/00105.00E", "`(_fn\"Oj/", "=/5L!!<*e", "!/5L!!\x7f*e7>7P[", ":F4ABC    :message"):
        assert aprs_position(info) is None, info


def test_repeated_frame_names_the_relay_and_weather_is_translated():
    """Le relais que l'on entend porte une étoile, et la météo est écrite en clair sous la trame."""
    frame = bytearray(ax25_frame("F4WX-13", "APRS", ["F1ZZZ-3", "WIDE2-1"], "!4331.20N/00556.40E_220/004g005t045h65b10132")[:-2])
    frame[20] |= 0x80                                                                            # bit « déjà répétée » de F1ZZZ-3
    fcs = crc16_x25(bytes(frame))
    lines, d = decode_audio(np.concatenate([np.zeros(2000), 0.3 * np.asarray(afsk_audio([bytes(frame) + bytes([fcs & 0xFF, fcs >> 8])], 1200, 1200.0, 2200.0, fs=AUDIO_FS)), np.zeros(2000)]))
    assert lines == ["F4WX-13>APRS,F1ZZZ-3*,WIDE2-1:!4331.20N/00556.40E_220/004g005t045h65b10132\n"
                     "    météo : 7,2 °C, 65 % d'humidité, 1013,2 hPa, vent sud-ouest 6 km/h, rafales 8"]
    assert d.aprs_book.entries["F4WX-13"]["via"] == "F1ZZZ-3" and d.stations["F4WX-13"]["lat"] == 43.52


def test_aprs_stations_for_the_map():
    """Le décodeur retient la dernière position de chaque station ; un paquet sans position n'y change rien."""
    frames = [ax25_frame("F4ABC-9", "APRS", ["WIDE1-1"], "!4925.00N/00105.00E>en route"),
              ax25_frame("F1XYZ", "APRS", [], ">statut seul"),
              ax25_frame("F5KAA-2", "APRS", [], "=/5L!!<*e7>7P[relais"),
              ax25_frame("F4ABC-9", "APRS", ["WIDE1-1"], "!4926.50N/00106.00E>en route")]
    x = np.concatenate([np.concatenate([np.asarray(afsk_audio([f], 1200, 1200.0, 2200.0, fs=AUDIO_FS)), np.zeros(2000)]) for f in frames])
    lines, d = decode_audio(x)
    assert len(lines) == 4
    assert set(d.stations) == {"F4ABC-9", "F5KAA-2"}
    assert d.stations["F4ABC-9"] == {"call": "F4ABC-9", "lat": 49.44167, "lon": 1.1, "symbol": "/>", "comment": "en route"}
    assert (d.stations["F5KAA-2"]["lat"], d.stations["F5KAA-2"]["lon"]) == (49.5, -72.75)


def level_at(audio, f, fs=48000, skip=0.4):
    a = audio[int(skip * fs):]
    w = np.hanning(len(a))
    return 20 * np.log10(abs(np.sum(a * w * np.exp(-2j * np.pi * f * np.arange(len(a)) / fs))) / w.sum() * 2 + 1e-12)


def run(rx, iq):
    parts = [rx.process(iq[i:i + 32768]) for i in range(0, len(iq), 32768)]
    return np.concatenate([p for p in parts if len(p)])


def am_rx(**kw):
    rx = Receiver(FS); rx.set_mode("AM"); rx.set_offset(OFF); rx.set_agc(False); rx.volume = 1.0
    rx.set_am_sync(True, kw.get("anti_fading", False))
    return rx


def test_anti_fading_picks_the_surviving_sideband():
    n = int(FS * 1.5)
    t = np.arange(n) / FS
    carrier = np.exp(2j * np.pi * OFF * t)
    upper, lower = np.exp(2j * np.pi * (OFF + 1000) * t), np.exp(2j * np.pi * (OFF - 1000) * t)
    normal = (0.02 * (carrier + 0.25 * upper + 0.25 * lower)).astype(np.complex64)          # AM modulée à 50 %
    faded = (0.02 * (carrier + 0.25 * upper + 0.01 * lower)).astype(np.complex64)           # bande basse évanouie (-28 dB)
    ref = level_at(run(am_rx(), normal), 1000)
    rx = am_rx(anti_fading=True)
    assert abs(level_at(run(rx, normal), 1000) - ref) < 0.5 and rx.fade_choice == "les deux"
    rx = am_rx(anti_fading=True)
    kept = level_at(run(rx, faded), 1000)
    assert rx.fade_choice == "haute" and abs(kept - ref) < 0.7                              # niveau rétabli
    assert ref - level_at(run(am_rx(), faded), 1000) > 5                                    # sans anti-fading : -5,7 dB


def test_binaural_puts_quadrature_on_the_two_ears():
    n = int(FS * 1.2)
    iq = (0.01 * np.exp(2j * np.pi * (OFF + 1000) * np.arange(n) / FS)).astype(np.complex64)
    rx = Receiver(FS); rx.set_mode("USB"); rx.set_offset(OFF); rx.set_agc(False); rx.volume = 1.0; rx.set_binaural(True)
    out = run(rx, iq)
    assert out.ndim == 2
    seg = out[24000:48000]
    w = np.hanning(len(seg))
    ph = [np.angle(np.sum(seg[:, k] * w * np.exp(-2j * np.pi * 1000 * np.arange(len(seg)) / 48000))) for k in (0, 1)]
    assert abs(abs((ph[0] - ph[1] + np.pi) % (2 * np.pi) - np.pi) - np.pi / 2) < 0.05       # 90 degrés entre les oreilles
    assert abs(level_at(out[:, 0], 1000) - level_at(out[:, 1], 1000)) < 0.3


def test_filter_shape_changes_selectivity():
    n = int(FS * 1.0)
    inside = (0.01 * np.exp(2j * np.pi * (OFF + 1500) * np.arange(n) / FS)).astype(np.complex64)
    edge = (0.01 * np.exp(2j * np.pi * (OFF + 3100) * np.arange(n) / FS)).astype(np.complex64)   # 300 Hz hors du filtre

    def rejection(window, order):
        vals = []
        for sig, f in ((inside, 1500), (edge, 3100)):
            rx = Receiver(FS); rx.set_mode("USB"); rx.set_offset(OFF); rx.set_agc(False); rx.volume = 1.0
            rx.set_filter_shape(window, order)
            vals.append(level_at(run(rx, sig), f))
        return vals[0] - vals[1]
    assert rejection(None, None) > 60                          # réglage automatique
    assert rejection("Blackman-Harris", 31) < 20               # filtre court : flancs mous
    assert rejection("Blackman-Harris", 1001) > 60             # filtre long : flancs raides
    assert rejection("Hamming", 401) > rejection("Hamming", 101)
