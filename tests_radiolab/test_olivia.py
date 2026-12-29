"""Olivia et Contestia : l'émetteur d'essai suit la description publiée par l'auteur (SP9VRC) ; il est écrit à part du
décodeur.  Aucun signal n'a été reçu à l'antenne : ce sont des signaux fabriqués."""
import difflib

import numpy as np
import pytest

from radiolab.dsp import olivia
from radiolab.dsp.hfdigi import make_decoder
from radiolab.dsp.olivia import FORMATS, USUAL, ContestiaDecoder, OliviaDecoder
from radiolab.dsp.receiver import Receiver

FS = 12500.0
TEXT = "CQ CQ de F4TEST Toulon, name Eric. pse k "


def encode(text, tones, contestia=False):
    """Suite des tonalités (0 = la plus basse) d'un texte."""
    bits, size = int(np.log2(tones)), 32 if contestia else 64
    word, shift = (0xEDB88320, 5) if contestia else (0xE257E6D0291574EC, 13)
    codes = [ord(c) for c in text]
    if contestia:                                             # 33 à 90 : valeur - 32 ; espace : 59 ; retour chariot : 60
        codes = [{32: 59, 13: 60, 8: 61, 0: 0}.get(c, c - 32) for c in (ord(c.upper()) for c in text)]
    codes += [0] * (-len(codes) % bits)
    out = []
    for i in range(0, len(codes), bits):
        symbols = [0] * size
        for b in range(bits):
            code, line, step = codes[i + b], [0] * size, size // 2
            line[code % size] = 1 if code < size else -1      # le dernier bit du caractère est le signe
            while step:                                       # transformée de Hadamard inverse
                for p in range(0, size, 2 * step):
                    for q in range(p, p + step):
                        line[q], line[q + step] = line[q] - line[q + step], line[q] + line[q + step]
                step //= 2
            turned = ((word >> (b * shift % size)) | (word << (size - b * shift % size))) & ((1 << size) - 1)      # rotation à droite
            for t in range(size):
                if (line[t] < 0) != bool(turned >> t & 1):
                    symbols[t] |= 1 << ((b + t) % bits)
        out += symbols
    return [s ^ (s >> 1) for s in out]


# formes de symbole : ancienne (deux symboles de long) et version d'avril 2006 (quatre)
SHAPES = {2: (1.0, 1.0), 4: (1.0, 2.1373197349, 1.1207588117, -0.0165609232)}


def modulate(tones_sent, tones, width, center=1500.0, fs=FS, shape=4, seed=0, start=0.5, tail=1.0, analytic=False):
    baud, r = width / tones, np.random.default_rng(seed)
    x = np.zeros(int((start + (len(tones_sent) + shape) / baud + tail) * fs), dtype=complex)
    for i, k in enumerate(tones_sent):
        mid = start + (i + 0.5 * shape) / baud
        n = np.arange(int(np.ceil((mid - 0.5 * shape / baud) * fs)), int((mid + 0.5 * shape / baud) * fs))
        t = n / fs - mid
        size = sum(c * np.cos(2 * np.pi * j * t * baud / shape) for j, c in enumerate(SHAPES[shape]))
        x[n] += size * np.exp(1j * (2 * np.pi * (center + (k - (tones - 1) / 2) * baud) * t + r.uniform(0, 2 * np.pi)))
    x /= np.sqrt(np.mean(np.abs(x[int(start * fs):len(x) - int(tail * fs)]) ** 2))
    return x if analytic else np.sqrt(2) * x.real


def noise(x, snr_db, seed=0, fs=FS):
    """Niveau moyen du signal sur le bruit dans 2,5 kHz."""
    return x + np.sqrt(10 ** (-snr_db / 10) * fs / 2 / 2500.0) * np.random.default_rng(100 + seed).standard_normal(len(x))


def read(decoder, x, out, block=1250):
    for i in range(0, len(x), block):
        decoder.process((0.05 * x[i:i + block]).astype(np.float32))
    return "".join(out)


def through(x, contestia=False, block=1250, **options):
    out = []
    d = (ContestiaDecoder if contestia else OliviaDecoder)(FS, 1500.0, out.append, **options)
    return read(d, x, out, block), d


def size_format(name):
    return tuple(map(int, name.split("/")))


@pytest.mark.parametrize("contestia", [False, True])
def test_codes_follow_the_published_description(contestia):
    """Les 128 (64) codes de chaque bit de symbole, comparés à ceux de l'émetteur."""
    size = 32 if contestia else 64
    codes = olivia._codes(contestia, 3)
    tone_bits = olivia._tone_bits(3)
    for character in ("A", "e", "5", " ", "~")[:4 if contestia else 5]:
        sent = np.array(encode(character * 3, 8, contestia))
        value = {" ": 59}.get(character, ord(character.upper()) - 32) if contestia else ord(character)
        for b in range(3):
            bit = tone_bits[sent, (b + np.arange(size)) % 3]
            assert np.array_equal(1 - 2 * bit, codes[b, value % size] * (1 if value < size else -1))
    assert [olivia._character(c, True) for c in (0, 1, 33, 58, 59, 60, 61)] == ["", "!", "A", "Z", " ", "\n", ""]


@pytest.mark.parametrize("contestia", [False, True])
@pytest.mark.parametrize("name", FORMATS)
def test_every_format(name, contestia):
    m, width = size_format(name)
    text = TEXT.upper() if contestia else TEXT
    out, d = through(noise(modulate(encode(text, m, contestia), m, width, center=1507.0), -3), contestia, tones=m, bandwidth=width)
    assert out == text, out


# plus petits rapports signal/bruit annoncés pour ces modes par MultiPSK
@pytest.mark.parametrize("name,contestia,snr", [("8/250", False, -14), ("16/500", False, -13), ("32/1000", False, -12), ("8/500", False, -11),
                                                ("8/250", True, -13), ("16/500", True, -12), ("8/500", True, -10)])
def test_weak_signals(name, contestia, snr):
    m, width = size_format(name)
    text = TEXT + "599 here, wx sunny 18C, antenna YouLoop"      # sans répétition : le comptage en serait faussé
    text = text.upper() if contestia else text
    right = 0
    for seed in range(3):
        x = modulate(encode(text, m, contestia), m, width, center=1480.0 + 13 * seed, seed=seed, shape=(4, 2)[seed % 2])
        out, _ = through(noise(x, snr, seed), contestia, tones=m, bandwidth=width)
        same = difflib.SequenceMatcher(None, text, out, autojunk=False).get_matching_blocks()
        right += sum(b.size for b in same if b.size >= 3) / len(text)
    assert right / 3 > 0.9, right / 3


@pytest.mark.parametrize("start", [0.0, 0.2, 1.03, 3.7])
@pytest.mark.parametrize("offset", [-90.0, 41.0])
def test_transmission_starting_at_any_time_and_off_tune(start, offset):
    """L'ancien décodeur ne lisait que si l'émission commençait en même temps que l'écoute."""
    out, d = through(noise(modulate(encode(TEXT, 8), 8, 500, center=1500 + offset, start=start), -5), tones=8, bandwidth=500)
    assert out == TEXT, out


def test_does_not_depend_on_block_size():
    x = noise(modulate(encode(TEXT, 16), 16, 1000), -7)
    assert {through(x, tones=16, bandwidth=1000, block=b)[0] for b in (300, 1250, 12500, len(x))} == {TEXT}


def test_automatic_format_and_answers():
    """Trois émissions, deux formats, deux notes : chacune est lue depuis son premier caractère."""
    a = modulate(encode("CQ de F4ABC k", 8), 8, 250, tail=0.3)
    b = 0.4 * modulate(encode("F4ABC de G3XYZ k", 8), 8, 250, center=1523.0, start=0.2, seed=3)
    c = modulate(encode("G3XYZ de F4ABC, 16/500", 16), 16, 500, center=1490.0)
    x = noise(np.concatenate([a, b, c]), -2)
    out = []
    d = make_decoder("OLIVIA", FS, 1500.0, out.append)
    assert "format automatique : recherche" in d.status() and [s.name for s in d.seekers] == list(USUAL)
    assert read(d, x, out) == "CQ de F4ABC kF4ABC de G3XYZ kG3XYZ de F4ABC, 16/500"
    assert "Olivia 16/500 : accroché" in d.status() and "-10 Hz" in d.status().replace("-9 ", "-10 ").replace("-8 ", "-10 ")
    assert abs(d.snr_db + 2) < 3
    only = make_decoder("CONTESTIA", FS, 1500.0, out.append, fmt="8/250")
    assert isinstance(only, ContestiaDecoder) and [s.name for s in only.seekers] == ["8/250"]


def test_steady_carrier_in_the_band():
    """Porteuse 10 dB plus forte que le signal, au milieu de ses tonalités."""
    x = modulate(encode(TEXT, 16), 16, 500)
    x = x + 10 ** 0.5 * np.sqrt(2) * np.cos(2 * np.pi * 1531.0 * np.arange(len(x)) / FS)
    assert through(noise(x, -9), tones=16, bandwidth=500)[0] == TEXT


@pytest.mark.parametrize("contestia", [False, True])
def test_writes_nothing_without_a_signal(contestia):
    n = int(40 * FS)
    t, r = np.arange(n) / FS, np.random.default_rng(3)
    white = r.standard_normal(n)
    clicks = white.copy()
    for i in r.integers(0, n - 2000, 40):
        clicks[i:i + r.integers(30, 2000)] *= r.uniform(5, 60)
    voice = 0.05 * white + sum(np.cos(2 * np.pi * np.cumsum(h * (140 + 30 * np.sin(2 * np.pi * 0.7 * t))) / FS) / h
                               for h in range(1, 20)) * (np.sin(2 * np.pi * 2.3 * t) > -0.3)
    other = np.repeat(r.integers(0, 16, n // 800 + 1), 800)[:n]                 # seize tonalités d'un autre mode
    cases = {"bruit": white, "silence": np.zeros(n), "claquements": clicks, "voix": voice,
             "porteuse": 0.1 * white + np.cos(2 * np.pi * 1511.0 * t),
             "autre mode": 0.1 * white + np.cos(2 * np.pi * np.cumsum(1383 + 15.625 * other) / FS)}
    for name, x in cases.items():
        assert through(x, contestia, formats=FORMATS)[0] == "", name


def test_through_the_receiver():
    """Du signal radio au texte, filtre et AGC compris."""
    fs, offset = 250_000.0, 30_000.0
    x = modulate(encode("CQ F4TEST", 8), 8, 500, fs=fs, analytic=True, start=1.0)
    r = np.random.default_rng(1)
    sigma = np.sqrt(10 ** 0.6 * fs / 2500.0 / 2)                                # -6 dB dans 2,5 kHz
    iq = 0.01 * (x * np.exp(2j * np.pi * offset * np.arange(len(x)) / fs) + sigma * (r.standard_normal(len(x)) + 1j * r.standard_normal(len(x))))
    rx = Receiver(fs)
    rx.set_mode("USB"); rx.set_offset(offset); rx.set_digi("OLIVIA", 1500.0, fmt="auto")
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768].astype(np.complex64))
    assert "".join(rx.digi_text) == "CQ F4TEST"
    rx.set_digi("OLIVIA", 1500.0, fmt="8/500")
    assert rx.digi.status() == "Olivia 8/500 : recherche"


def test_line_ends_and_returned_text():
    out, _ = through(noise(modulate(encode("un\r\ndeux\rtrois\nq", 8), 8, 500), 5), tones=8, bandwidth=500)
    assert out == "un\ndeux\ntrois\nq"
    d = OliviaDecoder(FS, 1500.0, tones=8, bandwidth=500)                      # sans `emit` : le texte est rendu
    x = noise(modulate(encode("CQ F4TEST", 8), 8, 500), 5)
    assert "".join(s for i in range(0, len(x), 1250) for s in d.process(x[i:i + 1250])) == "CQ F4TEST"


@pytest.mark.parametrize("cls,kind", [(OliviaDecoder, "OLIVIA"), (ContestiaDecoder, "CONTESTIA")])
def test_same_default_everywhere(cls, kind):
    """Constructeur, `make_decoder` et récepteur : les formats usuels, sauf demande contraire."""
    rx = Receiver(250_000.0)
    rx.set_mode("USB"); rx.set_digi(kind, 1500.0)
    for d in (cls(), cls(FS, 1500.0), make_decoder(kind, FS, 1500.0, print), rx.digi):
        assert [s.name for s in d.seekers] == list(USUAL)
    assert [s.name for s in cls(tones=16, bandwidth=1500).seekers] == ["16/1500"]                 # hors norme, mais possible


def test_rejects_impossible_formats():
    for options in (dict(tones=15, bandwidth=500), dict(tones=8, bandwidth=0), dict(tones=8), dict(bandwidth=500), dict(tones=8, bandwidth=250, formats=("8/500",))):
        for cls in (OliviaDecoder, ContestiaDecoder):
            with pytest.raises(ValueError):
                cls(**options)
    with pytest.raises(ValueError):
        OliviaDecoder(fs=0)
