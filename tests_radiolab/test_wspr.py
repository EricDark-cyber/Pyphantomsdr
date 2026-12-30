"""WSPR : le codage est comparé aux valeurs publiées par K1JT, puis des balises synthétiques sont lues à partir du son."""
import numpy as np
import pytest
from radiolab.dsp import wspr
from radiolab.dsp.hfdigi import make_decoder

FS = 12500.0


def beacon(call, loc, dbm, f_audio, start_s=1.0, total_s=120.0, drift=0.0, fs=FS):
    """Son d'une balise : 162 symboles à quatre tonalités, à partir de start_s."""
    sym = wspr.encode(call, loc, dbm)
    t = np.arange(int(total_s * fs)) / fs
    k = np.floor((t - start_s) / wspr.SYMBOL_S).astype(np.int64)
    on = (k >= 0) & (k < wspr.SYMBOLS)
    f = f_audio + (sym[np.clip(k, 0, wspr.SYMBOLS - 1)] - 1.5) * wspr.TONE_HZ + drift * np.clip((t - start_s) / 110.6 - 0.5, -0.5, 0.5)
    return np.where(on, np.cos(2 * np.pi * np.cumsum(f) / fs), 0.0)


def noise(n, snr_db, seed, fs=FS):
    """Bruit blanc tel qu'une balise d'amplitude 1 ait le rapport signal/bruit voulu dans 2,5 kHz (convention WSPR)."""
    return np.sqrt(0.5 * 10 ** (-snr_db / 10) * (fs / 2) / 2500.0) * np.random.default_rng(seed).standard_normal(n)


def receive(audio, t_start=0.0, fs=FS, block=4096):
    """Fait défiler le son dans le décodeur, l'horloge avançant au rythme des échantillons."""
    out, now = [], [t_start]
    d = wspr.WSPRDecoder(fs, out.append, clock=lambda: now[0])
    d.threaded = False
    audio = np.concatenate([audio, np.zeros(2 * block)]) * 0.05
    for i in range(0, len(audio), block):
        now[0] = t_start + (i + len(audio[i:i + block])) / fs
        d.process(audio[i:i + block])
    return d, "".join(out)


def test_published_example():
    """Guide de WSPR 2.0 (K1JT), annexe : « K1ABC FN42 37 ».  Ces valeurs ne viennent pas de notre codeur : sans elles, un
    protocole inventé passerait tous les autres essais."""
    bits = wspr.pack("K1ABC", "FN42", 37)
    assert "%014X" % (int("".join(map(str, bits)), 2) << 6) == "F70C238B0D1940"
    published = "330020001020131222100323133220200032012322002232"                    # les 48 premiers symboles
    assert "".join(map(str, wspr.symbols(bits)[:48])) == published
    assert len(wspr.SYNC) == 162 and wspr.POLY == (0xF2D05351, 0xE4613C47)
    assert list(wspr.INTERLEAVE[:16]) == [0, 128, 64, 32, 160, 96, 16, 144, 80, 48, 112, 8, 136, 72, 40, 104]
    assert sorted(wspr.INTERLEAVE) == list(range(162))
    # valeurs données par l'auteur de lookup3, dont WSPR se sert pour abréger les indicatifs
    text = b"Four score and seven years ago"
    assert (wspr.lookup3(text, 0), wspr.lookup3(text, 1)) == (0x17770551, 0xCD628161)


def test_messages():
    for m in (("F4ABC", "JN18", 23), ("K1JT", "FN20", 37), ("DL0XYZ", "JO62", 0), ("G4AB", "IO91", 60), ("EA8/F4ABC", "", 23),
              ("F/G4AB", "", 7), ("F4ABC/P", "", 30), ("F4ABC/7", "", 33), ("F4ABC/12", "", 10)):
        assert wspr.unpack(wspr.pack(*m)) == m
    hashes = {}
    precise = wspr.pack("<EA8/F4ABC>", "IL18AB", 23)
    assert wspr.unpack(precise, hashes) == ("<...>", "IL18ab", 23)                    # indicatif jamais entendu
    wspr.unpack(wspr.pack("EA8/F4ABC", "", 23), hashes)
    assert wspr.unpack(precise, hashes) == ("<EA8/F4ABC>", "IL18ab", 23)
    for bad in (("F4ABC", "JN18", 24), ("F4ABC", "ZZ18", 23), ("ABC", "JN18", 23), ("F4ABCDE", "JN18", 23)):
        with pytest.raises(ValueError):
            wspr.pack(*bad)
    # des bits au hasard donnent assez rarement un message ordinaire, plus souvent un indicatif composé : ceux-ci
    # doivent ressembler davantage au signal reçu
    rng = np.random.default_rng(0)
    got = [m for m in (wspr.unpack(list(rng.integers(0, 2, 50))) for _ in range(2000)) if m]
    assert sum("/" not in m[0] and "<" not in m[0] for m in got) < 300 and wspr.RARE_MATCH > wspr.MIN_MATCH


def test_code_corrects_errors_and_refuses_noise():
    bits = wspr.pack("F4ABC", "JN18", 23)
    clean = 2.0 * np.array(wspr.convolve(bits + [0] * 31)) - 1.0
    got, match = wspr.search(clean)
    assert got == bits and match > 0.999
    wrong = clean.copy(); wrong[np.random.default_rng(1).choice(162, 20, replace=False)] *= -1       # 20 bits faux sur 162
    assert wspr.search(wrong)[0] == bits
    rng = np.random.default_rng(2)
    assert max(wspr.search(rng.standard_normal(162), 4096)[1] for _ in range(40)) < wspr.MIN_MATCH
    assert wspr.search(np.zeros(162)) == (None, 0.0)


@pytest.mark.parametrize("fs,block", [(12500.0, 4096), (12000.0, 1200), (48000.0, 5000)])
def test_two_beacons_at_any_rate(fs, block):
    a = beacon("F4ABC", "JN18", 23, 1480.0, 1.0, fs=fs) + 0.7 * beacon("DL0XYZ", "JO62", 37, 1532.7, 1.6, fs=fs)
    d, out = receive(a + noise(len(a), -20, 1, fs), fs=fs, block=block)
    lines = out.strip().split("\n")
    assert len(lines) == 2 and d.decodes == 2 and "2 balises" in d.status(), out
    assert lines[0].startswith("00:00") and "1480.0 Hz" in lines[0] and lines[0].endswith("F4ABC  JN18 23 dBm")
    assert "1532.7 Hz" in lines[1] and lines[1].endswith("DL0XYZ JO62 37 dBm")
    level = float(lines[0].split()[1]); assert abs(level + 20) <= 1.5


def test_weak_beacons():
    """-28 dB dans 2500 Hz : inaudible, et invisible sur une cascade."""
    ok = 0
    for seed in range(4):
        x = beacon("F4ABC", "JN18", 23, 1440.0 + 31.3 * seed, 0.6 + 0.4 * seed, drift=0.5 * seed) + noise(int(120 * FS), -28, seed)
        ok += "F4ABC  JN18 23 dBm" in receive(x)[1]
    assert ok >= 3, ok


def test_weak_beacon_hidden_by_a_strong_one():
    x = beacon("F1ABC", "JN18", 37, 1500.0) + 0.1 * beacon("G4AB", "IO91", 10, 1503.0, 1.6) + noise(int(120 * FS), 0, 2)      # 3 Hz plus haut, 20 dB plus bas
    d, out = receive(x)
    assert "F1ABC  JN18 37 dBm" in out and "G4AB   IO91 10 dBm" in out and d.decodes == 2, out


@pytest.mark.parametrize("count", [1, 14])
def test_level_shown_on_a_quiet_and_on_a_crowded_band(count):
    """Le bruit se mesure entre les balises : sur 40 m, elles occupent la moitié de la bande, et le niveau affiché était
    6 dB trop bas (réception réelle du 30 décembre 2026)."""
    wanted = {}
    n = wspr.N_SLOT
    r = np.random.default_rng(4)
    x = r.standard_normal(n) + 1j * r.standard_normal(n)
    unit = np.sqrt(2 * 2500.0 / wspr.FS_D)                                              # amplitude d'une balise à 0 dB dans 2,5 kHz
    for i in range(count):
        call, snr, f = "F4AB" + chr(65 + i), -6.0 - i % 5, -97.0 + 14.0 * i
        sym = np.repeat(wspr.encode(call, "JN18", 23), wspr.SPS)
        x[375:375 + len(sym)] += unit * 10 ** (snr / 20) * np.exp(2j * np.pi * np.cumsum(f + (sym - 1.5) * wspr.TONE_HZ) / wspr.FS_D)
        wanted[call] = snr
    got = {m["call"]: m["snr"] for m in wspr.decode_slot(x)}
    assert set(got) == set(wanted)
    assert all(abs(got[c] - wanted[c]) < 1.5 for c in wanted), {c: round(got[c] - wanted[c], 1) for c in wanted}


def test_station_whose_clock_is_early():
    """Émission commencée 2,7 s avant la période, comme DJ5MO le 30 décembre 2026 : les quatre premiers symboles manquent."""
    x = beacon("F4ABC", "JN18", 10, 1541.0, 0.3)[int(3.0 * FS):]                       # début à -2,7 s
    x = np.concatenate([x, np.zeros(int(3.0 * FS))]) + noise(int(120 * FS), -20, 5)
    d, out = receive(x)
    assert "F4ABC  JN18 10 dBm" in out and d.decodes == 1, out


def test_periods_follow_the_clock():
    """Du bruit seul ne donne rien ; la période suivante est lue à son tour, avec son heure ; allumé en retard, on lit quand même."""
    quiet = noise(int(120 * FS), -20, 2)
    second = beacon("G4AB", "IO91", 10, 1555.0) + noise(int(120 * FS), -18, 3)
    d, out = receive(np.concatenate([quiet, second]))
    lines = out.strip().split("\n")
    assert len(lines) == 1 and "G4AB   IO91 10 dBm" in lines[0] and lines[0].startswith("00:02"), out
    d, out = receive(second[int(30 * FS):], t_start=150.0)
    assert "G4AB   IO91 10 dBm" in out and out.startswith("00:02")
    d, out = receive(second[int(80 * FS):], t_start=200.0)                              # le début manque : rien, et pas d'erreur
    assert out == "" and d.decodes == 0


@pytest.mark.parametrize("kind", ["bruit", "porteuses", "autre"])
def test_nothing_invented(kind):
    rng = np.random.default_rng(11); n = wspr.N_SLOT; t = np.arange(n) / wspr.FS_D
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    if kind == "porteuses":
        x += 2 * np.exp(2j * np.pi * 20.0 * t) + np.exp(2j * np.pi * (-40.0 * t + 0.01 * t * t)) * (np.sin(9 * t) > 0)
    elif kind == "autre":                                                              # bonne synchronisation, données au hasard
        sym = 2 * rng.integers(0, 2, 162) + wspr.SYNC
        x[375:375 + 162 * 256] += 2 * np.exp(2j * np.pi * np.cumsum(np.repeat(7.0 + (sym - 1.5) * wspr.TONE_HZ, 256)) / wspr.FS_D)
    assert wspr.decode_slot(x) == []
    assert wspr.decode_slot(np.zeros(n)) == [] and wspr.decode_slot(np.zeros(100)) == []


def test_wiring_and_thread():
    out = []
    d = make_decoder("WSPR", FS, 1000.0, out.append)
    assert type(d) is wspr.WSPRDecoder and d.fs_d == 375.0 and d.threaded
    now = [0.0]; d.clock = lambda: now[0]
    x = beacon("F4ABC", "JN18", 23, 1500.0) + noise(int(120 * FS), -15, 4)
    x = np.concatenate([x, np.zeros(25000)])
    lines = []
    for i in range(0, len(x), 12500):
        now[0] = (i + 12500) / FS; lines += d.process(x[i:i + 12500])
    d.wait()
    lines += d.process(np.zeros(100))
    assert len(out) == 1 and [out[0].strip()] == lines == d.messages and "calcul en cours" not in d.status()


def test_every_suffix_and_the_impossible_ones():
    """Suffixes du protocole : un signe, ou 10 à 99.  Les codes 60026 à 60035 sont /Q à /Z, pas /00 à /09."""
    for suffix in list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["%d" % n for n in range(10, 100)]:
        call = "F4ABC/" + suffix
        assert wspr.unpack(wspr.pack(call, "", 23)) == (call, "", 23)
    for prefix in ("3", "F", "TK", "9A", "EA8", "ZZZ"):
        assert wspr.unpack(wspr.pack(prefix + "/K1A", "", 37)) == (prefix + "/K1A", "", 37)
    for call in ["F4ABC/%02d" % n for n in range(10)] + ["F4ABC/AB", "F4ABC/1P", "F4ABC/-1", "F4ABC/", "/F4ABC", "ABCD/F4ABC", "F4ABC/123", "A/B/C"]:
        with pytest.raises(ValueError):
            wspr.pack(call, "", 23)
