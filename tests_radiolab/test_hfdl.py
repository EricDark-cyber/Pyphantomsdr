"""HFDL (liaison de données des avions en ondes courtes) : constantes, générateur, décodeur.

Le générateur de signaux de radiolab/dsp/hfdl.py a été contrôlé avec un décodeur indépendant :
dix salves fabriquées ici, dans les huit formats, ont été lues sans erreur par dumphfdl 1.7.0
(mêmes stations, adresse OACI, vol, position et texte ACARS).  L'essai
test_generator_is_the_one_checked_against_dumphfdl garde l'empreinte de ces signaux : si elle
change, ce contrôle est à refaire.  Aucun signal réel n'a encore été essayé.
"""
import hashlib

import numpy as np
import pytest

from radiolab.dsp import hfdl
from radiolab.dsp.hfdigi import KINDS, make_decoder
from radiolab.dsp.receiver import Receiver

FS = 12500.0
PERF = hfdl.build_performance("AFR066", 48.8566, -12.3456, 13 * 3600 + 37 * 60 + 42, gs=7, freq_id=2)
REPORT = hfdl.build_downlink(23, 7, [hfdl.build_lpdu(0x0D, PERF)])


def audio(pdu, index, fs=FS, offset=0.0, symbols=None, **kw):
    sym = hfdl.burst_symbols(pdu, index) if symbols is None else symbols
    return hfdl.modulate(sym, fs, carrier=hfdl.CARRIER_HZ + offset, **kw)


def noisy(x, snr_db, rng, fs=FS):
    """Bruit blanc réglé pour un rapport signal/bruit `snr_db` dans 3 kHz (le signal réel a une puissance de 1/2)."""
    sigma = np.sqrt(0.5) * 10 ** (-snr_db / 20) * np.sqrt(fs / 2 / 3000.0)
    return (x + sigma * rng.standard_normal(len(x))).astype(np.float32)


def decode(x, fs=FS, block=4096):
    d = hfdl.HFDLDecoder(fs, None, threaded=False)
    for i in range(0, len(x), block):
        d.process(x[i:i + block])
    d.flush()
    return d


def silence(seconds, fs=FS):
    return np.zeros(int(fs * seconds), dtype=np.float32)


# --------------------------------------------------------------------------------------------- constantes
def test_sequences_of_the_standard():
    """A et M sont des suites de longueur maximale : leur ressemblance avec elles-mêmes décalées vaut -1 partout.
    Une seule erreur de recopie casserait cette propriété."""
    for bits in (hfdl.A_BITS, hfdl.M_BITS):
        s = 1 - 2 * bits.astype(int)
        assert len(s) == 127 and {int(np.dot(s, np.roll(s, k))) for k in range(1, 127)} == {-1}
    assert int("".join(map(str, hfdl.T_BITS)), 2) == 0x9AF
    shifts = sorted(hfdl.M_SHIFTS)
    assert min(b - a for a, b in zip(shifts, shifts[1:])) >= 10                # les 8 formats ne se confondent pas, même avec des échos
    assert len(hfdl.SCRAMBLE) == 120 and "".join(map(str, hfdl.SCRAMBLE[:24])) == "000100110001101111000100"
    assert hfdl.PREAMBLE == 531 and [m.rate for m in hfdl.MODES] == [300, 600, 1200, 1800] * 2
    assert hfdl.capacity(0) == 66                                              # exactement une annonce de station (64 octets + contrôle)
    assert hfdl.crc16(b"123456789") == 0x906E


@pytest.mark.parametrize("index", range(8))
def test_interleaver_follows_the_table_rule(index):
    """La permutation calculée d'un coup est celle de l'automate : écriture ligne suivante / colonne reculée, lecture de 9 en 9 lignes."""
    mode = hfdl.MODES[index]
    cols = mode.frames * 30 * mode.bps // 40
    table = np.full((40, cols), -1)
    row = col = 0
    for n in range(40 * cols):
        table[row, col] = n
        row += 1
        if row == 40:
            row, col = 0, col + 1
        col = (col - mode.shift) % cols
    out, row, col = [], 0, 0
    for _ in range(40 * cols):
        out.append(table[row, col])
        row = (row + 9) % 40
        col += row == 0
    perm = hfdl.interleaver(mode)
    assert np.array_equal(perm, out) and sorted(perm.tolist()) == list(range(40 * cols))


def test_convolutional_code():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 600).astype(np.uint8)
    bits[-6:] = 0
    coded = hfdl.conv_encode(bits).astype(float)
    assert np.array_equal(hfdl.viterbi(2 * coded - 1), bits)
    llr = 4 * (2 * coded - 1) + 2.0 * rng.standard_normal(len(coded))          # environ 2 % de bits faux à l'entrée
    assert ((llr > 0) != (coded > 0)).sum() > 10 and np.array_equal(hfdl.viterbi(llr), bits)


def test_generator_is_the_one_checked_against_dumphfdl():
    expected = ["461efe1c356c0fb5", "0f9fd323eff1b8a9", "eabab957f546d101", "c383ed621e59b47f",
                "ae15037a0ea204f1", "a986a398277db33a", "6283b0b5bf5099b4", "c01cf4fc71b32fd4"]
    for index in range(8):
        s = hfdl.burst_symbols(REPORT, index)
        assert len(s) == 448 + 531 + 45 * hfdl.MODES[index].frames
        q = np.empty(2 * len(s), dtype=np.int8)
        q[0::2], q[1::2] = np.round(s.real * 100), np.round(s.imag * 100)
        assert hashlib.sha256(q.tobytes()).hexdigest()[:16] == expected[index], index


# --------------------------------------------------------------------------------------------- blocs
def test_parse_and_crc():
    spdu = hfdl.build_spdu(7, [(7, 0b00010100), (3, 0b0001100), (17, 0b010000)], frame=1234, slot=3)
    (m,) = hfdl.parse_pdu(spdu)
    assert m["kind"] == "annonce" and m["gs"] == 7 and m["frame"] == 1234 and m["slot"] == 3 and m["systable"] == 52
    assert [(s["gs"], s["freqs"]) for s in m["stations"]] == [(7, [8942, 6532]), (3, [11184, 8977]), (17, [8948])]
    assert "Shannon : 8942 6532 kHz" in hfdl.format_hfdl(m) and "Reykjavik : 11184 8977 kHz" in hfdl.format_hfdl(m)
    planes = {}
    (m,) = hfdl.parse_pdu(hfdl.build_uplink(7, [(23, [hfdl.build_logon(0x3944E8, assigned=23)])]), planes)
    assert m["dir"] == "up" and m["icao"] == "3944E8" and m["assigned"] == 23 and planes == {23: "3944E8"}
    (m,) = hfdl.parse_pdu(REPORT, planes)
    assert m["dir"] == "down" and m["gs"] == 7 and m["ac"] == 23 and m["icao"] == "3944E8" and m["flight"] == "AFR066"
    assert abs(m["lat"] - 48.8566) < 2e-4 and abs(m["lon"] + 12.3456) < 2e-4 and m["utc"] == "13:37:42"
    m.update(rate=600, snr=12.0)
    assert hfdl.format_hfdl(m).startswith("HFDL  avion 3944E8 → Shannon (Irlande)  compte rendu de performances  vol AFR066  48.8566°N 12.3456°O  13:37:42 UTC")
    down = hfdl.build_acars("F-GSQA", "H1", "#DFB POSITION REPORT 12345", msn="M42A", flight="AF0066")
    up = hfdl.build_acars("F-GSQA", "SA", "MESSAGE DU SOL", down=False)
    a, b = hfdl.parse_pdu(hfdl.build_downlink(23, 7, [hfdl.build_lpdu(0x0D, down), hfdl.build_lpdu(0x0D, PERF)]))
    assert a["acars"] and a["registration"] == "F-GSQA" and a["label"] == "H1" and a["flight"] == "AF0066" and a["text"] == "#DFB POSITION REPORT 12345"
    assert b["flight"] == "AFR066"
    x, y = hfdl.parse_pdu(hfdl.build_uplink(7, [(23, [hfdl.build_lpdu(0x0D, up)]), (41, [hfdl.build_lpdu(0x0D, up)])]))
    assert (x["ac"], y["ac"]) == (23, 41) and x["text"] == "MESSAGE DU SOL" and "flight" not in x
    # un seul bit faux : rien n'est rendu (en-tête), ou le bloc touché disparaît (contenu)
    for pdu in (spdu, REPORT):
        for at in (0, 3, len(pdu) - 4):
            bad = bytearray(pdu)
            bad[at] ^= 0x10
            assert all(m.get("type") is None and m["kind"] == "bloc" for m in hfdl.parse_pdu(bytes(bad))), at
    assert hfdl.parse_pdu(b"") == [] and hfdl.parse_pdu(bytes(200)) == []


# --------------------------------------------------------------------------------------------- décodeur
def test_all_eight_formats():
    rng = np.random.default_rng(1)
    parts = [silence(0.5)]
    for index in range(8):
        parts += [audio(REPORT if index else hfdl.build_spdu(7, [(7, 4), (3, 8), (17, 16)]), index), silence(0.3)]
    d = decode(noisy(np.concatenate(parts), 15, rng))
    assert d.bursts == 8 and d.good == 8
    assert [m["rate"] for m in d.messages] == [300, 600, 1200, 1800, 300, 600, 1200, 1800]
    assert d.messages[0]["kind"] == "annonce" and all(m["flight"] == "AFR066" for m in list(d.messages)[1:])
    assert all(abs(m["offset"]) < 0.3 and 8 < m["snr"] < 20 for m in d.messages)
    assert "8 salve(s), 8 au contrôle juste" in d.status()


def test_positions_for_the_map():
    """Les positions annoncées par les avions sont retenues (une par avion), ainsi que la station au sol entendue."""
    rng = np.random.default_rng(2)
    logon = hfdl.build_uplink(7, [(23, [hfdl.build_logon(0x3944E8, assigned=23)])])
    x = np.concatenate([silence(0.5), audio(logon, 1), silence(0.3), audio(REPORT, 1), silence(0.3), audio(REPORT, 2), silence(0.3)])
    d = decode(noisy(x, 15, rng))
    assert d.good == 3
    assert list(d.positions) == ["3944E8"]
    p = d.positions["3944E8"]
    assert p["flight"] == "AFR066" and abs(p["lat"] - 48.8566) < 2e-4 and abs(p["lon"] + 12.3456) < 2e-4 and p["utc"] == "13:37:42"
    assert list(d.ground) == [7] and d.ground[7]["name"].startswith("Station HFDL Shannon")
    assert abs(d.ground[7]["lat"] - hfdl.STATIONS[7][1]) < 1e-9
    empty = hfdl.HFDLDecoder(FS, None, threaded=False)
    for m in ({"dir": "down", "flight": "AFR066", "lat": 0.0, "lon": 0.0}, {"dir": "down", "flight": "AFR066", "lat": 95.0, "lon": 3.0},
              {"dir": "down", "lat": 48.0, "lon": 2.0}, {"dir": "down", "flight": "AFR066"}):
        empty._locate(m)
    assert empty.positions == {} and empty.ground == {}                 # position vide, impossible ou anonyme : rien


@pytest.mark.parametrize("offset", [-85.0, -12.3, 3.0, 37.0, 100.0])
def test_frequency_offset(offset):
    """Récepteur mal calé ou effet Doppler : le décalage est mesuré à 0,3 Hz près, de -100 à +100 Hz."""
    d = decode(noisy(np.concatenate([silence(0.4), audio(REPORT, 3, offset=offset), silence(0.4)]), 18, np.random.default_rng(2)))
    assert len(d.messages) == 1 and abs(d.last["offset"] - offset) < 0.3


@pytest.mark.parametrize("index,snr", [(0, -2.0), (1, 1.0), (2, 4.0), (3, 8.0)])
def test_weak_signal(index, snr):
    rng = np.random.default_rng(10 + index)
    x = np.concatenate([np.concatenate([silence(0.3), audio(REPORT, index)]) for _ in range(4)] + [silence(0.3)])
    d = decode(noisy(x, snr, rng))
    assert d.good >= 3, (d.status(), snr)


@pytest.mark.parametrize("fs", [8000.0, 625000 / 48, 48000.0])
def test_other_audio_rates(fs):
    d = decode(noisy(np.concatenate([silence(0.4, fs), audio(REPORT, 3, fs=fs), silence(0.4, fs)]), 18, np.random.default_rng(3), fs), fs)
    assert len(d.messages) == 1 and d.messages[0]["flight"] == "AFR066"


def two_paths(x, delay_ms, rng, fs=FS, spread_hz=0.0):
    """Deux trajets de même force ; avec spread_hz, chacun s'évanouit indépendamment (canal d'ondes courtes simulé)."""
    n, d = len(x), int(round(delay_ms * 1e-3 * fs))
    z = np.fft.ifft(np.where(np.fft.fftfreq(n) > 0, 2.0, 0.0) * np.fft.fft(x))            # signal analytique : la phase peut tourner
    out = np.zeros(n, dtype=complex)
    for shift in (0, d):
        if spread_hz:
            m = int(n / fs * 200) + 400
            w = np.fft.fft(rng.standard_normal(m) + 1j * rng.standard_normal(m)) * np.exp(-0.25 * (np.fft.fftfreq(m, 1 / 200.0) / (spread_hz / 2)) ** 2)
            g = np.fft.ifft(w)[200:-200]
            g /= np.sqrt(np.mean(np.abs(g) ** 2))
            t = np.arange(n) / fs * 200
            gain = np.interp(t, np.arange(len(g)), g.real) + 1j * np.interp(t, np.arange(len(g)), g.imag)
        else:
            gain = np.exp(2j * np.pi * rng.uniform())
        out += gain * np.concatenate([np.zeros(shift, dtype=complex), z[:n - shift]])
    return (out.real / np.sqrt(2)).astype(np.float32)


@pytest.mark.parametrize("index", range(4))
def test_two_equal_paths(index):
    """Écho de même force arrivé 2 ms plus tard (3,6 symboles) : sans égalisation, rien ne serait lisible."""
    rng = np.random.default_rng(20 + index)
    x = two_paths(np.concatenate([silence(0.4), audio(REPORT, index), silence(0.4)]), 2.0, rng)
    d = decode(noisy(x, 15, rng))
    assert len(d.messages) == 1 and d.last["taps"][1] - d.last["taps"][0] >= 9


def test_fading_channel():
    """Deux trajets à 1 ms qui s'évanouissent chacun de leur côté (0,5 Hz) : le canal est suivi trame par trame."""
    rng = np.random.default_rng(30)
    good = 0
    for k in range(8):
        x = two_paths(np.concatenate([silence(0.4), audio(REPORT, 1 + k % 2), silence(0.4)]), 1.0, rng, spread_hz=0.5)
        good += decode(noisy(x, 15, rng)).good
    assert good >= 7, good


def test_nothing_on_noise_or_carrier():
    rng = np.random.default_rng(4)
    d = decode(rng.standard_normal(int(FS * 120)).astype(np.float32))
    assert d.bursts == 0 and not d.messages
    tone = np.sin(2 * np.pi * 1440.0 * np.arange(int(FS * 20)) / FS) + 0.05 * rng.standard_normal(int(FS * 20))
    d = decode(tone.astype(np.float32))
    assert d.bursts == 0 and not d.messages
    assert "trop faible" in hfdl.HFDLDecoder(4000.0).status()


@pytest.mark.parametrize("signs", [(1, 1, 1), (-1, 1, 1), (1, -1, -1), (-1, -1, 1)])
def test_sequence_polarity_is_found(signs):
    """Le sens (retourné ou non) du second A, de M et de T est retrouvé, pas supposé."""
    sym = hfdl.burst_symbols(REPORT, 2)
    sym[hfdl.PREKEY:hfdl.PREKEY + hfdl.PREAMBLE] = hfdl.preamble_symbols(2, *signs)
    if signs[2] < 0:
        for f in range(72):
            k = hfdl.PREKEY + hfdl.PREAMBLE + 45 * f + 30
            sym[k:k + 15] *= -1
    x = np.concatenate([silence(0.4), audio(None, 2, offset=12.3, symbols=sym), silence(0.4)])
    d = decode(noisy(x, 15, np.random.default_rng(5)))
    assert len(d.messages) == 1 and d.last["signs"] == tuple(float(s) for s in signs)


def test_live_stream_in_a_thread():
    """Comme dans le logiciel : petits blocs, calcul dans un fil à part, salves collées dans leurs créneaux de 2,46 s."""
    assert "HFDL" in KINDS
    out = []
    d = make_decoder("HFDL", FS, 1000.0, out.append)
    parts = [silence(0.7)]
    for k, index in enumerate((0, 1, 7, 2, 3)):
        pdu = hfdl.build_spdu(7, [(7, 4), (3, 8), (17, 16)]) if index == 0 else hfdl.build_downlink(
            k, 7, [hfdl.build_lpdu(0x0D, hfdl.build_performance("SUI%03d" % k, 45.0, -10.0 - k, 7200 + 2 * k))])
        s = audio(pdu, index, lead=0.0, tail=0.0)
        slot = int(round(FS * 32 / 13 * (2 if index >= 4 else 1)))
        parts.append(np.concatenate([s, np.zeros(slot - len(s), dtype=np.float32)]))
    x = noisy(np.concatenate(parts), 15, np.random.default_rng(6))
    for i in range(0, len(x), 625):
        d.process(x[i:i + 625])
    d.flush()
    assert len(out) == 5 and all(line.startswith("HFDL  ") and line.endswith("\n") for line in out)
    assert "annonce" in out[0] and [("vol SUI%03d" % k) in out[k] for k in range(1, 5)] == [True] * 4
    assert [m["rate"] for m in d.messages] == [300, 600, 1800, 1200, 1800]


def test_through_receiver():
    """Signal I/Q -> récepteur en BLU supérieure -> décodeur : la fréquence affichée est celle des listes (porteuse supprimée)."""
    fs, dial = 250e3, 30e3
    rng = np.random.default_rng(7)
    s = hfdl.modulate(hfdl.burst_symbols(REPORT, 2), fs, carrier=dial + hfdl.CARRIER_HZ, complex_out=True, lead=0.6, tail=0.6)
    iq = 0.02 * s + 0.0004 * (rng.standard_normal(len(s)) + 1j * rng.standard_normal(len(s)))
    rx = Receiver(fs)
    rx.set_mode("USB")
    rx.set_offset(dial)
    rx.set_digi("HFDL", 1000.0)
    assert type(rx.digi).__name__ == "HFDLDecoder"
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768].astype(np.complex64))
    rx.digi.flush()
    text = "".join(rx.digi_text)
    assert "vol AFR066" in text and "48.8566°N" in text and "[1200 bit/s" in text, (text, rx.digi.status())
    rx.set_mode("LSB")
    assert rx.digi is None                                                     # le HFDL ne se décode qu'en bande latérale supérieure
