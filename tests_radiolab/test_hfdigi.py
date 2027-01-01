"""RTTY, PSK31/63 et CW : émissions synthétiques reçues par la chaîne complète (I/Q -> BLU -> décodeur)."""
import numpy as np
import pytest
from radiolab.dsp.receiver import Receiver
from radiolab.dsp.hfdigi import VARICODE, MORSE, _LETTERS, _FIGURES, make_decoder

FS = 250e3
OFF = 30e3
LETTERS = {c: i for i, c in enumerate(_LETTERS)}
FIGURES = {c: i for i, c in enumerate(_FIGURES)}


def add_noise(x, snr_db, seed=0):
    """Bruit blanc tel que le rapport signal/bruit dans 2,5 kHz vaille snr_db."""
    r = np.random.default_rng(seed)
    p = np.mean(np.abs(x) ** 2)
    sigma = np.sqrt(p * 10 ** (-snr_db / 10) * FS / 2500.0)
    return (x + sigma * (r.standard_normal(len(x)) + 1j * r.standard_normal(len(x))) / np.sqrt(2)).astype(np.complex64)


def psk_signal(text, baud, f_audio):
    bits = [1] * 0 + [0] * 40                                    # préambule : inversions continues
    for ch in text:
        bits += [int(b) for b in VARICODE[ord(ch)]] + [0, 0]
    bits += [0] * 20
    levels = np.cumprod([1.0] + [1.0 if b else -1.0 for b in bits])           # 0 = inversion de phase
    sps = int(FS / baud)
    amp = np.repeat(levels, sps).astype(np.float64)
    k = np.hanning(sps); amp = np.convolve(amp, k / k.sum(), "same")          # transitions en cosinus
    t = np.arange(len(amp)) / FS
    return 0.02 * amp * np.exp(2j * np.pi * (OFF + f_audio) * t)


def rtty_signal(text, baud, f_audio, mark_high=True, shift=170.0, fs=FS, offset=OFF):
    """La fréquence de repos dure une seconde après le texte : le décodeur juge une lettre avec les quatre qui la suivent."""
    bits = [1] * 30
    figs = False
    for ch in text:
        if ch in LETTERS and ch not in "\x00\x0e\x0f":
            if figs and ch != " ": bits += [0] + [(31 >> i) & 1 for i in range(5)] + [1, 1]; figs = False
            code = LETTERS[ch]
        else:
            if not figs: bits += [0] + [(27 >> i) & 1 for i in range(5)] + [1, 1]; figs = True
            code = FIGURES[ch]
        if ch == " ": figs = False
        bits += [0] + [(code >> i) & 1 for i in range(5)] + [1, 1]            # départ, 5 bits, arrêt (2 bits)
    bits += [1] * int(1.2 * baud)
    n = int(len(bits) * fs / baud)
    b = np.array(bits)[np.minimum((np.arange(n) * baud / fs).astype(np.int64), len(bits) - 1)]
    dev = (shift / 2) * (2 * b - 1) * (1 if mark_high else -1)
    phase = 2 * np.pi * np.cumsum(offset + f_audio + dev) / fs
    return 0.02 * np.exp(1j * phase)


def cw_noise(x, snr_db, seed=0):
    """Bruit réglé sur le niveau touche enfoncée, et non sur la moyenne : les silences ne comptent pas."""
    r = np.random.default_rng(seed)
    sigma = 0.02 * np.sqrt(10 ** (-snr_db / 10) * FS / 2500.0 / 2)
    return (x + sigma * (r.standard_normal(len(x)) + 1j * r.standard_normal(len(x)))).astype(np.complex64)


def cw_signal(text, wpm, f_rf):
    inv = {v: k for k, v in MORSE.items()}
    dot = int(FS * 1.2 / wpm)
    key = [0] * (10 * dot)
    for word in text.split(" "):
        for ch in word:
            for el in inv[ch]:
                key += [1] * (dot if el == "." else 3 * dot) + [0] * dot
            key += [0] * (2 * dot)
        key += [0] * (4 * dot)
    key = np.array(key + [0] * int(1.6 * FS), dtype=np.float64)      # le décodeur juge un signe avec ce qui le suit : une seconde environ
    k = np.hanning(int(FS * 0.005)); key = np.convolve(key, k / k.sum(), "same")   # fronts adoucis (5 ms)
    return 0.02 * key * np.exp(2j * np.pi * f_rf * np.arange(len(key)) / FS)


def decode(iq, mode, kind, center=1000.0, reverse=False, chunk=32768, shift=None):
    rx = Receiver(FS); rx.set_mode(mode); rx.set_offset(OFF)
    rx.set_digi(kind, center, reverse, shift)
    for i in range(0, len(iq), chunk):
        rx.process(iq[i:i + chunk])
    return "".join(rx.digi_text)


@pytest.mark.parametrize("kind,baud,snr", [("PSK31", 31.25, 30), ("PSK31", 31.25, 3), ("PSK63", 62.5, 6)])
def test_psk(kind, baud, snr):
    text = "CQ CQ de F4TEST F4TEST pse k\n"
    out = decode(add_noise(psk_signal(text, baud, 1000.0), snr), "USB", kind)
    assert text.strip() in out, repr(out)


def test_psk_afc_and_lsb():
    text = "RadioLab PSK31 test 599 73"
    out = decode(add_noise(psk_signal(text, 31.25, 1006.0), 15), "USB", "PSK31")       # 6 Hz à côté
    assert text in out, repr(out)
    out = decode(add_noise(np.conj(psk_signal(text, 31.25, 1000.0)) * np.exp(4j * np.pi * OFF * np.arange(len(psk_signal(text, 31.25, 1000.0))) / FS), 15), "LSB", "PSK31")
    assert text in out, repr(out)                                                      # le PSK ne dépend pas de la bande latérale


@pytest.mark.parametrize("kind,baud,snr", [("RTTY45", 45.45, 30), ("RTTY45", 45.45, 8), ("RTTY50", 50.0, 12)])
def test_rtty(kind, baud, snr):
    text = "RYRYRY CQ CQ DE F4TEST F4TEST 599 73 K"
    out = decode(add_noise(rtty_signal(text, baud, 1000.0), snr), "USB", kind)
    assert "CQ CQ DE F4TEST F4TEST 599 73 K" in out, repr(out)      # les tout premiers caractères peuvent manquer


def test_rtty_custom_shift():
    text = "RYRY CQ CQ DE F4TEST 599 73 K"
    sig = rtty_signal(text, 50.0, 808.0, mark_high=False, shift=446.0)
    out = decode(add_noise(sig, 20), "USB", "RTTY50", center=808.0, reverse=True, shift=446.0)
    assert "CQ CQ DE F4TEST 599 73 K" in out, repr(out)


def test_rtty_large_shift_at_low_internal_rate():
    from radiolab.dsp.filters import StreamFIR, lowpass_taps, taps_for_transition
    text = "RYRYRY CQ CQ DE F4TEST 599 73 K"
    audio = rtty_signal(text, 50.0, 808.0, mark_high=False, shift=446.0, fs=48000.0, offset=0.0).real
    taps = lowpass_taps(5400.0, 48000.0, taps_for_transition(48000.0, 1000.0))
    audio = StreamFIR(taps).process(audio)[::4]
    out = []
    dec = make_decoder("RTTY50", 12000.0, 808.0, out.append, mark_high=False, shift=446.0)
    for i in range(0, len(audio), 300):
        dec.process(audio[i:i + 300])
    assert "CQ CQ DE F4TEST 599 73 K" in "".join(out)
    assert dec.bb.fs_out >= 1000.0


def test_rtty_tracks_clock_drift_over_repeated_messages():
    message = "RYRY CQ CQ DE F4TEST 599 73 K"
    fs = 12000.0
    audio = rtty_signal((message + " ") * 6, 50.0 * 1.0003, 808.0,
                        mark_high=False, shift=446.0, fs=fs, offset=0.0).real
    out = []
    dec = make_decoder("RTTY50", fs, 808.0, out.append, mark_high=False, shift=446.0)
    for i in range(0, len(audio), 2048):
        dec.process(audio[i:i + 2048].astype(np.float32))
    decoded = "".join(out)
    assert decoded.count(message) == 6, repr(decoded)


def test_rtty_shift_validation():
    dec = make_decoder("RTTY50", 8000, 808.0, lambda _: None, mark_high=False, shift=446.0)
    assert dec.shift == 446.0
    with pytest.raises(ValueError):
        make_decoder("RTTY50", 8000, 808.0, lambda _: None, shift=0)


def rtty_audio(text, baud=45.45, shift=170.0, center=1000.0, stop=1.5, pause=0.0, mark_high=True, unshift=True, fs=12500.0, seed=0):
    """Note audio RTTY.  `stop` : repos après chaque lettre, en bits ; `pause` : hésitation moyenne de l'opérateur, en bits ;
    `unshift` : l'espace ramène aux lettres (usage amateur) ou non (stations météo)."""
    rng = np.random.default_rng(seed)
    out, figs = [(1, 12)], False

    def put(code, idle=0.0):
        out.append((0, 1))
        out.extend(((code >> k) & 1, 1) for k in range(5))
        out.append((1, stop + idle))
    for ch in text:
        idle = rng.exponential(pause) if pause else 0.0
        if ch in LETTERS and ch not in "\x00\x0e\x0f":
            if figs and ch != " ":
                put(31); figs = False
            put(LETTERS[ch], idle)
            figs = figs and not (ch == " " and unshift)
        else:
            if not figs:
                put(27); figs = True
            put(FIGURES[ch], idle)
    out.append((1, 1.2 * baud))
    edges = np.cumsum([d for _, d in out]) * fs / baud
    level = np.array([v for v, _ in out])[np.minimum(np.searchsorted(edges, np.arange(int(edges[-1])), side="right"), len(out) - 1)]
    return np.sin(2 * np.pi * np.cumsum(center + (level - 0.5) * shift * (1 if mark_high else -1)) / fs)


def rtty_read(x, snr_db=None, kind="RTTY45", seed=0, fs=12500.0, **options):
    """Texte lu dans l'audio `x`, avec du bruit (rapport dans 2500 Hz)."""
    x = np.concatenate([np.zeros(int(0.7 * fs)), x])
    if snr_db is not None:
        x = x + np.sqrt(0.5 * 10 ** (-snr_db / 10) * (fs / 2) / 2500.0) * np.random.default_rng(seed).standard_normal(len(x))
    out = []
    dec = make_decoder(kind, fs, 1000.0, out.append, **options)
    for i in range(0, len(x), 1250):
        dec.process((0.1 * x[i:i + 1250]).astype(np.float32))
    return "".join(out), dec


QSO = "CQ CQ DE F4TEST F4TEST PSE K BONJOUR UR RST 599 599 QTH TOULON NAME ERIC HW CPY"


@pytest.mark.parametrize("name,options", [("un bit de repos", {"stop": 1.0}), ("un bit et demi", {}), ("deux bits", {"stop": 2.0}),
                                          ("tapé au clavier", {"pause": 4.0})])
def test_rtty_whatever_the_pause_between_letters(name, options):
    """L'ancien décodeur attendait une cadence fixe : rien n'était lu au clavier, ni avec un seul bit de repos."""
    assert QSO in rtty_read(rtty_audio(QSO, **options), 5)[0], name


def test_rtty_finds_frequency_and_direction_alone():
    for center in (930.0, 1080.0):
        for mark_high in (True, False):
            text, dec = rtty_read(rtty_audio(QSO, center=center, mark_high=mark_high), 3)
            assert QSO in text, (center, mark_high, text)
            assert ("sens inversé" in dec.status()) == (not mark_high)
            assert "à %.0f Hz" % center in dec.status() or abs(float(dec.status().split("à ")[1].split(" ")[0]) - center) < 4


def test_rtty_weak_signal():
    """À -7 dB, l'ancien décodeur laissait passer une lettre sur quatre de travers."""
    import difflib
    ratio = [difflib.SequenceMatcher(None, QSO, rtty_read(rtty_audio(QSO), -7, seed=k)[0], autojunk=False).ratio() for k in range(3)]
    assert np.mean(ratio) > 0.93, ratio


@pytest.mark.parametrize("baud,shift", [(45.45, 170.0), (50.0, 450.0), (75.0, 850.0)])
def test_rtty_automatic(baud, shift):
    text, dec = rtty_read(rtty_audio(QSO, baud=baud, shift=shift), 5, kind="RTTY")
    assert QSO in text and abs(dec.lane[0] - baud) < 0.1 and ("%g bauds" % baud).replace(".", ",") in dec.status()


def test_rtty_weather_groups_stay_in_figures():
    """Une station météo ne répète pas « chiffres » après chaque espace ; un amateur, si.  Les deux doivent être lus."""
    groups = "CQ DE DDH47 DDH9 SMVD01 EDZW 301800 AAXX 30181 10015 46582 72310 10056 20034 40089 GALE WARNING"
    text = rtty_read(rtty_audio(groups, baud=50.0, shift=450.0, unshift=False, mark_high=False), 5, kind="RTTY50", shift=450.0)[0]
    assert groups in text, text
    assert "599 599 14 14 TU" in rtty_read(rtty_audio("CQ TEST DE F4TEST F4TEST DL1ABC 599 599 14 14 TU"), 5)[0]


def test_rtty_writes_nothing_without_rtty():
    """Bruit, voix, morse, porteuse, PSK : rien, à vitesse fixe comme en automatique."""
    from audio_signals import morse, voice
    fs = 12500.0
    n = int(25 * fs)
    r = np.random.default_rng(1)
    t = np.arange(n) / fs
    scenes = {"bruit": r.standard_normal(n), "voix": voice(25, fs, 3) + 0.05 * r.standard_normal(n),
              "morse": morse(25, fs, 1085.0, 22, 2) + 0.1 * r.standard_normal(n),
              "porteuse": np.sin(2 * np.pi * 1085.0 * t) + 0.3 * r.standard_normal(n),
              "psk": psk_audio("CQ CQ DE F4TEST " * 6, 31.25, 1080.0) / 0.3}
    scenes["psk"] = scenes["psk"] + 0.1 * r.standard_normal(len(scenes["psk"]))
    for name, x in scenes.items():
        for kind in ("RTTY45", "RTTY"):
            assert rtty_read(x, kind=kind)[0] == "", (name, kind)


def test_rtty_gives_up_on_meaningless_bits():
    """Transmission synchrone (souvent chiffrée) : ni départ ni repos.  On ne cherche pas à la lire, et on le dit."""
    fs = 12500.0
    bits = np.random.default_rng(5).integers(0, 2, int(90 * 75))
    level = bits[np.minimum((np.arange(int(90 * fs)) * 75 / fs).astype(int), len(bits) - 1)]
    text, dec = rtty_read(np.sin(2 * np.pi * np.cumsum(1000.0 + (level - 0.5) * 850.0) / fs), 10, kind="RTTY75", shift=850.0)
    assert len(text) < 0.25 * len(bits) / 8 and dec.delay >= 15.0


def test_rtty_does_not_depend_on_block_size():
    x = rtty_audio(QSO)
    texts = []
    for block in (300, 1250, 9000):
        out = []
        dec = make_decoder("RTTY45", 12500.0, 1000.0, out.append)
        for i in range(0, len(x), block):
            dec.process((0.1 * x[i:i + block]).astype(np.float32))
        texts.append("".join(out))
    assert all(QSO[:-6] in t for t in texts), texts


def test_rtty_polarity():
    """Le sens est trouvé tout seul ; en BLI, celui d'un amateur est annoncé comme normal."""
    text = "CQ DE F4TEST 12345"
    sig = rtty_signal("RYRY " + text, 45.45, 1000.0, mark_high=False)
    assert text in decode(add_noise(sig, 20), "USB", "RTTY45")
    lsb = rtty_signal("RYRY " + text, 45.45, -1000.0)           # même émetteur (mark en haut), reçu 1 kHz sous la porteuse
    assert text in decode(add_noise(lsb, 20), "LSB", "RTTY45")


@pytest.mark.parametrize("wpm,snr", [(20, 30), (12, 15), (30, 12), (40, 12), (20, 6), (20, -3), (12, -6), (30, -3)])
def test_cw(wpm, snr):
    """À -3 dB dans 2,5 kHz (l'ancien décodeur demandait +3 dB), premier signe compris."""
    text = "CQ CQ DE F4TEST F4TEST K"
    out = decode(cw_noise(cw_signal(text, wpm, OFF), snr, seed=wpm), "CW", "CW")       # mode CW : note de 700 Hz
    assert out.strip() == text, repr(out)


def test_cw_in_usb_and_speed():
    rx = Receiver(FS); rx.set_mode("USB"); rx.set_offset(OFF); rx.set_digi("CW", 1200.0)
    iq = add_noise(cw_signal("PARIS PARIS PARIS PARIS", 25, OFF + 1200.0), 20)
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768])
    assert "PARIS PARIS PARIS" in "".join(rx.digi_text) and abs(rx.digi.wpm() - 25) < 3


@pytest.mark.parametrize("kind", ["PSK31", "PSK", "RTTY45", "RTTY", "CW"])
def test_silent_on_noise(kind):
    out = decode(add_noise(np.zeros(int(FS * 12), dtype=np.complex64) + 1e-9, -60), "USB", kind)
    assert len(out.replace(" ", "")) <= 3, repr(out)


def test_decoder_off_outside_ssb():
    rx = Receiver(FS); rx.set_digi("PSK31")
    assert rx.digi is not None
    rx.set_mode("NFM"); assert rx.digi is None
    rx.set_mode("LSB"); assert rx.digi is not None
    rx.set_digi(None); assert rx.digi is None


def test_cw_manual_speed_and_threshold():
    text = "CQ CQ DE F4TEST F4TEST K"
    iq = add_noise(cw_signal(text, 20, OFF), 20)
    rx = Receiver(FS); rx.set_mode("CW"); rx.set_offset(OFF); rx.set_digi("CW")
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768])
    auto_thr = rx.digi.thr_db
    assert auto_thr is not None and len(rx.digi.history) > 500 and max(rx.digi.history) > auto_thr > min(rx.digi.history)
    rx = Receiver(FS); rx.set_mode("CW"); rx.set_offset(OFF); rx.set_digi("CW")
    rx.set_cw_options(wpm=20, threshold_db=auto_thr)          # tout en manuel, avec les bonnes valeurs
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768])
    out = "".join(rx.digi_text)
    assert text in out and rx.digi.wpm() == 20 and abs(rx.digi.thr_db - auto_thr) < 0.01, repr(out)
    rx.set_mode("USB"); rx.set_mode("CW")                      # les réglages survivent à un changement de mode
    assert rx.digi.auto_speed is False and rx.digi.manual_thr is not None
    rx.set_cw_options(); assert rx.digi.auto_speed and rx.digi.manual_thr is None
    rx = Receiver(FS); rx.set_mode("CW"); rx.set_offset(OFF); rx.set_digi("CW")
    rx.set_cw_options(threshold_db=auto_thr + 40)              # seuil trop haut : plus rien n'est décodé
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768])
    assert "".join(rx.digi_text).strip() == ""


def test_cw_silent_between_transmissions():
    a = cw_signal("CQ CQ DE PE1NCP PE1NCP K", 25, OFF)
    gap = np.zeros(int(FS * 15), dtype=np.complex128)           # 15 s de bruit seul entre deux appels
    iq = add_noise(np.concatenate([a, gap, a]), 25)
    rx = Receiver(FS); rx.set_mode("CW"); rx.set_offset(OFF); rx.set_digi("CW")
    marks = {}
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768])
        t = i / FS
        if abs(t - (len(a) / FS + 1.0)) < 0.07: marks["start"] = len("".join(rx.digi_text))
        if abs(t - (len(a) / FS + 14.0)) < 0.07: marks["end"] = len("".join(rx.digi_text))
    out = "".join(rx.digi_text)
    assert out.count("PE1NCP PE1NCP K") == 2, repr(out)
    assert len(out[marks["start"]:marks["end"]].strip()) <= 1, repr(out[marks["start"]:marks["end"]])


def test_psk_constellation():
    """Signal propre : les points se regroupent en deux taches, à -1 et +1 sur l'axe horizontal."""
    rx = Receiver(FS); rx.set_mode("USB"); rx.set_offset(OFF); rx.set_digi("PSK31", 1000.0)
    iq = add_noise(psk_signal("CQ CQ de F4TEST constellation", 31.25, 1000.0), 25)
    for i in range(0, len(iq), 32768):
        rx.process(iq[i:i + 32768])
    pts = np.array(rx.digi.points)[-150:]
    assert len(pts) == 150 and np.mean(np.abs(np.abs(pts.real) - 1.0) < 0.35) > 0.9 and np.mean(np.abs(pts.imag)) < 0.2
    assert (pts.real > 0).any() and (pts.real < 0).any()


def psk_audio(text, baud, f_audio=1000.0, fs=12500.0):
    bits = [0] * 40
    for ch in text:
        bits += [int(b) for b in VARICODE[ord(ch)]] + [0, 0]
    bits += [0] * 20
    levels = np.cumprod([1.0] + [1.0 if b else -1.0 for b in bits])
    sps = fs / baud
    n = int(len(levels) * sps)
    amp = levels[np.minimum((np.arange(n) / sps).astype(np.int64), len(levels) - 1)]
    k = np.hanning(int(sps))
    return 0.3 * np.convolve(amp, k / k.sum(), "same") * np.cos(2 * np.pi * f_audio * np.arange(n) / fs)


@pytest.mark.parametrize("kind,baud,block", [("PSK31", 31.25, 600), ("PSK63", 62.5, 1200), ("PSK31", 31.25, 6000)])
def test_psk_squelch(kind, baud, block):
    """Sans signal PSK, rien n'est écrit (pas un caractère en trois minutes de bruit) ; le texte est lu dès qu'un
    signal arrive, et le décodeur se tait à nouveau quand il s'arrête."""
    from radiolab.dsp.hfdigi import make_decoder
    fs = 12500.0
    rng = np.random.default_rng(11)
    out = []
    d = make_decoder(kind, fs, 1000.0, out.append)

    def feed(x):
        for i in range(0, len(x), block):
            d.process(x[i:i + block].astype(np.float32))

    text = "cq cq de f4test f4test pse k"
    sig = psk_audio(text, baud)
    sigma = np.sqrt(np.mean(sig ** 2) / 10 ** (10 / 10) * (fs / 2) / baud)        # 10 dB dans la bande du signal
    feed(sigma * rng.standard_normal(int(180 * fs)))
    assert out == [] and not d.open and d.quality < d.OPEN
    feed(sig + sigma * rng.standard_normal(len(sig)))
    assert text in "".join(out) and d.open and d.quality > 0.6, ("".join(out), d.quality)
    seen = len("".join(out))
    feed(sigma * rng.standard_normal(int(120 * fs)))
    assert not d.open and len("".join(out)) - seen <= 3, "".join(out)[seen:]      # au plus la fin de la dernière lettre


def psk_read(x, kind="PSK31", snr_db=None, seed=0, center=1000.0, fs=12500.0):
    x = np.concatenate([np.zeros(int(fs)), x, np.zeros(int(2 * fs))])
    if snr_db is not None:
        x = x + 0.3 * np.sqrt(0.5 * 10 ** (-snr_db / 10) * (fs / 2) / 2500.0) * np.random.default_rng(seed).standard_normal(len(x))
    out = []
    dec = make_decoder(kind, fs, center, out.append)
    for i in range(0, len(x), 1250):
        dec.process(x[i:i + 1250].astype(np.float32))
    return "".join(out), dec


CHAT = "cq cq de f4test f4test pse k  bonjour cher ami ur rst 599 599 qth toulon name eric"


@pytest.mark.parametrize("kind,baud", [("PSK31", 31.25), ("PSK63", 62.5), ("PSK125", 125.0)])
@pytest.mark.parametrize("offset", [0.0, 10.0, -23.0, 55.0])
def test_psk_finds_the_frequency_alone(kind, baud, offset):
    """À 10 Hz d'écart, l'ancien décodeur lisait tous les bits à l'envers, en se croyant bien réglé."""
    text, dec = psk_read(psk_audio(CHAT, baud, 1000.0 + offset), kind, 3)
    assert CHAT in text, text
    text, dec = psk_read(psk_audio(CHAT, baud, 1000.0 + offset), "PSK", 3)           # la vitesse est trouvée aussi
    assert CHAT in text and dec.baud == baud and abs(dec.bb.center - 1000.0 - offset) < 1.0


def test_psk_keeps_to_its_contact():
    """Deux stations se répondent sur la même fréquence ; une troisième parle 62 Hz plus loin : elle n'est jamais écrite."""
    fs = 12500.0
    one, two = "f4test de dl1abc ur 599 599 name hans hw?", "dl1abc de f4test tnx hans ur 579 name eric btu"
    x = np.concatenate([psk_audio(one, 31.25, 1012.0), np.zeros(int(4 * fs)), 0.5 * psk_audio(two, 31.25, 1009.0), np.zeros(int(3 * fs)), psk_audio("73 tu", 31.25, 1012.0)])
    other = psk_audio("cq cq de voisin voisin pse k " * 8, 31.25, 950.0)[:len(x)]
    text, _ = psk_read(x + 0.7 * np.pad(other, (0, len(x) - len(other))), "PSK31", 8)
    assert one in text and two in text and "73 tu" in text and "voisin" not in text, text


def test_psk_writes_nothing_without_psk():
    """Morse et télétype donnent aussi des bits ; deux porteuses à 31 Hz l'une de l'autre imitent un PSK31 au repos."""
    from audio_signals import morse, voice
    fs = 12500.0
    n = int(40 * fs)
    r = np.random.default_rng(1)
    t = np.arange(n) / fs
    scenes = {"morse": 0.3 * morse(40, fs, 1000.0, 22, 2), "voix": 0.3 * voice(40, fs, 3), "télétype": 0.3 * rtty_audio(QSO * 2, center=1080.0),
              "porteuse": 0.3 * np.sin(2 * np.pi * 1010.0 * t), "deux porteuses": 0.3 * np.sin(2 * np.pi * 1000.0 * t) + 0.3 * np.sin(2 * np.pi * 1031.3 * t)}
    for name, x in scenes.items():
        for kind in ("PSK31", "PSK"):
            text, _ = psk_read(x + 0.03 * r.standard_normal(len(x)), kind)
            assert text == "", (name, kind, text)


# --------------------------------------------------------------------------------------------- morse, directement sur le son
CW_FS = 12500.0


def cw_audio(text, wpm, f=1000.0, hand=0.0, ratio=3.0, fade_db=0.0, seed=0, tail=2.0):
    """Son d'un manipulateur : `hand` = irrégularité (0,1 = 10 %), `ratio` = longueur d'un trait en points."""
    r = np.random.default_rng(seed)
    dot, inv = 1.2 / wpm, {v: k for k, v in MORSE.items()}
    uneven = lambda d: d * np.exp(hand * r.standard_normal())
    parts = [(0, 1.0)]
    for word in text.split(" "):
        for ch in word:
            for el in inv[ch]:
                parts += [(1, uneven(dot if el == "." else ratio * dot)), (0, uneven(dot))]
            parts.append((0, uneven(2 * dot)))
        parts.append((0, uneven(4 * dot)))
    parts.append((0, tail))
    key = np.concatenate([np.full(int(d * CW_FS), k, dtype=np.float64) for k, d in parts])
    k = np.hanning(64); key = np.convolve(key, k / k.sum(), "same")
    t = np.arange(len(key)) / CW_FS
    return key * 10 ** (-fade_db / 20 * (0.5 - 0.5 * np.cos(2 * np.pi * t / 7.0))) * np.cos(2 * np.pi * f * t)


def cw_read(x, snr_db=None, seed=0, block=1250, wpm=None, threshold_db=None):
    x = np.asarray(x, dtype=np.float64)
    if snr_db is not None:
        x = x + np.sqrt(0.5 * 10 ** (-snr_db / 10) * (CW_FS / 2) / 2500.0) * np.random.default_rng(seed).standard_normal(len(x))
    out = []
    d = make_decoder("CW", CW_FS, 1000.0, out.append)
    d.set_speed(wpm); d.set_threshold_db(threshold_db)
    for i in range(0, len(x), block):
        d.process((0.05 * x[i:i + block]).astype(np.float32))
    return "".join(out), d


@pytest.mark.parametrize("name,options,snr", [
    ("traits longs", dict(wpm=20, ratio=4.0), 3), ("traits courts", dict(wpm=20, ratio=2.5), 3), ("très lent", dict(wpm=7), 0),
    ("à la main", dict(wpm=18, hand=0.1), 5), ("mal calé de 30 Hz", dict(wpm=20, f=1030.0), 0), ("évanouissement de 15 dB", dict(wpm=20, fade_db=15.0), 12)])
def test_cw_as_people_send_it(name, options, snr):
    text = "CQ CQ DE F4TEST F4TEST PSE K"
    out, d = cw_read(cw_audio(text, **options), snr, seed=1)
    assert out.strip() == text, (name, out)
    assert abs(d.wpm() - options["wpm"]) < 0.25 * options["wpm"]


def test_cw_two_stations_answering_each_other():
    """Deux vitesses, deux notes, deux forces : chaque réponse est relue depuis son premier signe."""
    a = cw_audio("CQ DE F4ABC F4ABC K", 18, 1000.0, hand=0.05, seed=1)
    b = 0.5 * cw_audio("F4ABC DE G3XYZ G3XYZ K", 28, 1018.0, seed=2)
    out, _ = cw_read(np.concatenate([a, b]), 8, seed=1)
    assert "CQ DE F4ABC F4ABC K" in out and "F4ABC DE G3XYZ G3XYZ K" in out.split("K", 1)[1], out


def test_cw_with_another_signal_close_by():
    a, b = cw_audio("CQ CQ DE F4TEST F4TEST PSE K", 22), 0.5 * cw_audio("QRL DE DL1AA DL1AA", 26, 1040.0, seed=4)
    a[:len(b)] += b[:len(a)]
    out, _ = cw_read(a, 5, seed=2)
    assert out.strip() == "CQ CQ DE F4TEST F4TEST PSE K", out


def test_cw_writes_nothing_without_morse():
    n = int(60 * CW_FS); t = np.arange(n) / CW_FS
    r = np.random.default_rng(3)
    white = r.standard_normal(n)
    clicks = white.copy()
    for i in r.integers(0, n - 200, 60):
        clicks[i:i + 60] *= r.uniform(5, 60)
    swell = white * 10 ** (0.5 * np.sin(2 * np.pi * t / 5))
    voice = 0.02 * white + sum(np.cos(2 * np.pi * np.cumsum(h * (140 + 30 * np.sin(2 * np.pi * 0.7 * t))) / CW_FS) / h
                               for h in range(1, 15)) * (np.sin(2 * np.pi * 2.3 * t) > -0.3)
    for name, x in (("bruit", white), ("claquements", clicks), ("souffle variable", swell), ("voix", voice),
                    ("porteuse", white + 0.5 * np.cos(2 * np.pi * 1003 * t)), ("silence", np.zeros(n))):
        out, _ = cw_read(x)
        assert len(out.replace(" ", "")) <= 2, (name, out)


def test_cw_does_not_depend_on_block_size():
    x = cw_audio("CQ DE F4TEST K", 20)
    texts = {cw_read(x, 5, seed=5, block=b)[0] for b in (300, 1250, 12500)}
    assert texts == {"CQ DE F4TEST K "}


def test_cw_manual_settings():
    x = cw_audio("CQ CQ DE F4TEST F4TEST K", 20)
    out, d = cw_read(x, 15, wpm=20)
    assert out.strip() == "CQ CQ DE F4TEST F4TEST K" and d.wpm() == 20
    out, d = cw_read(x, 15, threshold_db=-38.0)                      # la note est à -32 dB : seuil 6 dB plus bas
    assert out.strip() == "CQ CQ DE F4TEST F4TEST K" and d.thr_db == pytest.approx(-38.0, abs=0.01)
    assert cw_read(x, 15, threshold_db=0.0)[0] == ""
