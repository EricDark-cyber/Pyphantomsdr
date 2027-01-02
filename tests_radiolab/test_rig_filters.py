"""Traitements repris de l'idée des postes HF récents : seuil d'AGC, morse posé sur une voix, notchs attachés à une fréquence."""
import numpy as np
import pytest

from radiolab.dsp.receiver import Receiver
from radiolab.radio import Radio
from test_parasites import FS, N, T, am, listen, near, noise, score, speech, ssb

MORSE = {"C": "-.-.", "Q": "--.-", "D": "-..", "E": ".", "K": "-.-", "R": ".-.", "A": ".-"}


def morse(hz, db, wpm=20, text="CQ DE RADAR K "):
    """Émission de morse, à `hz` de la fréquence d'accord, `db` au-dessus de la voix."""
    unit, parts, total = int(1.2 / wpm * FS), [], 0
    while total < N:
        for ch in text:
            bits = [np.zeros(4 * unit)] if ch == " " else [x for s in MORSE[ch] for x in (np.ones(unit * (3 if s == "-" else 1)), np.zeros(unit))] + [np.zeros(2 * unit)]
            parts += bits
            total += sum(len(b) for b in bits)
    w = np.hanning(int(0.01 * FS))
    return near(np.convolve(np.concatenate(parts)[:N], w / w.sum(), "same"), hz, db)


@pytest.fixture(scope="module")
def usb():
    s = ssb(speech())
    return s + noise(0.003), listen(s)[0]


def keyed(rx):
    rx.set_anf(False, True)


# ------------------------------------------------------------------------------------------------- seuil de l'AGC
def level(a):
    return 20 * np.log10(np.std(a) + 1e-12)


def talk_then_silence(snr_db, quiet_db, nr=False, scale=1.0, mode="USB"):
    """(niveau de la voix, niveau du souffle deux secondes après qu'elle s'est tue), en dB."""
    talking = T < 3.0
    if mode == "AM":
        a = am(speech())
        z = 1 + (a - 1) * talking + noise(10 ** (-snr_db / 10) * float(np.mean(np.abs(a - 1) ** 2)))
    else:
        z = ssb(speech()) * talking + noise(10 ** (-snr_db / 10))

    def setup(rx):
        rx.set_agc(True, "medium"); rx.set_agc_quiet(quiet_db); rx.set_nr(nr, "lsa", 18)
    out = listen(scale * z, mode, setup)[0]
    return level(out[24000:3 * 48000 - 4800]), level(out[5 * 48000:-4800])


def test_agc_keeps_band_noise_below_the_voice():
    """Sans seuil, le souffle remontait plus fort que la voix, et annulait la réduction de bruit."""
    voice, hiss = talk_then_silence(20, 0)
    assert hiss > voice
    voice10, hiss10 = talk_then_silence(20, 10)
    assert abs(voice10 - voice) < 1 and -11 < hiss10 - hiss < -6
    voice_nr, hiss_nr = talk_then_silence(20, 10, nr=True)
    assert abs(voice_nr - voice) < 1.5 and hiss_nr < hiss10 - 12
    assert talk_then_silence(20, 20)[1] < hiss10 - 7


def test_agc_threshold_follows_the_band_and_the_mode():
    ref = talk_then_silence(20, 10)
    for scale in (0.1, 30.0):                                    # bande calme ou très bruyante : même rendu
        voice, hiss = talk_then_silence(20, 10, scale=scale)
        assert abs(hiss - ref[1]) < 0.5 and abs(voice - ref[0]) < (5 if scale < 1 else 2)    # très faible : l'AGC met deux secondes à monter, au début
    (voice0, hiss0), (voice, hiss) = talk_then_silence(20, 0, mode="AM"), talk_then_silence(20, 10, mode="AM")
    assert abs(voice - voice0) < 0.5 and hiss < hiss0 - 4         # en AM aussi : même voix, souffle plus bas
    faint = talk_then_silence(5, 10)
    assert faint[0] > ref[0] - 4                                  # une station faible reste à un niveau confortable


def test_noise_floor_ignores_stations():
    """Le bruit mesuré à côté du canal ne dépend ni de la voix écoutée, ni des stations voisines."""
    found = []
    for extra in (0, ssb(speech()) * 30, near(am(speech(11)), 9000, 40) + near(ssb(speech(12)), -6000, 40)):
        rx = listen(noise(0.01) + extra, setup=lambda rx: rx.set_agc(True))[1]
        found.append(10 * np.log10(rx.floor.density / (1e-6 * 0.01 / 2400)))
    assert np.allclose(found, 0.0, atol=2.5)


# ------------------------------------------------------------------------------------------- morse posé sur une voix
@pytest.mark.parametrize("name, other", [("20 mots/min", [(1100, 10, 20)]), ("35 mots/min", [(1300, 10, 35)]), ("très fort", [(1100, 25, 20)]),
                                         ("deux stations", [(900, 8, 20), (1900, 8, 26)])])
def test_morse_over_a_voice_is_removed(usb, name, other):
    z, ref = usb
    z = z + sum(morse(*o) for o in other)
    out, rx = listen(z, setup=keyed)
    assert score(out, ref) > score(listen(z)[0], ref) + 10 and score(out, ref) > 5
    for hz, _, _ in other:
        assert any(abs(f - hz) < 3 for f in rx.anf.tones), (name, rx.anf.tones)


def test_a_voice_alone_is_not_taken_for_morse(usb):
    for seed in (3, 11, 12, 13):
        s = ssb(speech(seed))
        out, rx = listen(s + noise(0.003), setup=keyed)
        assert not rx.anf.tones and score(out, listen(s)[0]) > 17, seed


def test_morse_is_kept_when_it_is_what_one_listens_to():
    """En mode CW, le notch du morse reste hors service ; en BLU, il s'arrête et oublie dès qu'on le décoche."""
    rx = Receiver(FS)
    keyed(rx)
    for mode, on in (("USB", True), ("CW", False), ("AM", True), ("NFM", False), ("LSB", True)):
        rx.set_mode(mode)
        assert rx.anf.keyed is on and not rx.anf.enabled, mode
    rx.anf.keys = {90: [10, 1100.0]}
    rx.set_anf(True, False)
    assert rx.anf.enabled and not rx.anf.keyed and not rx.anf.keys


# --------------------------------------------------------------------------------- notchs attachés à une fréquence
def carrier_level(hz, notches=(), mode="USB"):
    def setup(rx):
        rx.set_rf_notches(notches)
    return level(listen(near(np.ones(N, complex), hz), mode, setup)[0][96000:])


def test_notch_is_deep_and_narrow():
    """Plus de 70 dB au centre, rien d'enlevé à côté."""
    plain = carrier_level(1400)
    for width, deep in ((50, 30), (100, 70), (300, 70)):
        cut = [(1400, width)]
        assert plain - carrier_level(1408, cut) > deep, width
        assert abs(plain - carrier_level(1400 + width / 2 + 90, cut)) < 1 and abs(plain - carrier_level(1400 - width / 2 - 90, cut)) < 1


def test_notches_work_before_the_agc_and_on_one_side_of_am(usb):
    z, ref = usb
    whistles = [(700, 100), (1400, 100), (2300, 100)]
    z = z + sum(near(1.0, f, 10) for f, _ in whistles)
    assert score(listen(z)[0], ref) < -8 and score(listen(z, setup=lambda rx: rx.set_rf_notches(whistles))[0], ref) > 8
    a = am(speech())
    ref = listen(a, "AM")[0]
    z = a + noise(0.0005) + near(1.0, 1400, 0)
    assert score(listen(z, "AM", lambda rx: rx.set_rf_notches([(1400, 100)]))[0], ref) > 15 > 0 > score(listen(z, "AM")[0], ref)


def test_overlapping_and_useless_notches():
    rx = Receiver(FS)
    rx.set_rf_notches([(1000, 100), (1060, 100), (9000, 100), (-500, 100)])
    assert rx._cuts() == [(1030.0, 160.0)]                        # réunis ; ceux hors du filtre ne comptent pas
    long = len(rx.chan.taps)
    rx.set_rf_notches([(9000, 100)])
    assert len(rx.chan.taps) < long
    rx.set_mode("CW")
    rx.set_rf_notches([(50, 60)])                                 # 50 Hz au-dessus de la fréquence d'accord : note de 750 Hz
    assert rx._cuts() == [(rx.cw_pitch + 50, 60.0)]
    rx.set_mode("NFM")                                            # sans objet en FM : rien ne casse
    rx.set_rf_notches([(0, 100)])


def test_radio_keeps_notches_on_their_frequency():
    """Le notch suit sa fréquence quand on change d'accord, et un second clic le retire."""
    class Source:
        kind, sample_rate, center_hz = "file", 250_000, 7_100_000.0
        def close(self): pass
    r = Radio()
    r.set_source(Source())
    r.tune(7_100_000.0)
    n = np.arange(1 << 17)
    rng = np.random.default_rng(1)
    r.last_block = (0.1 * np.exp(2j * np.pi * 1234.0 * n / 250e3) + 1e-3 * (rng.standard_normal(len(n)) + 1j * rng.standard_normal(len(n)))).astype(np.complex64)
    r.ring.append(r.last_block); r.ring_len = len(n)
    what, hz = r.toggle_notch(7_101_200.0, 100.0, 80.0)           # clic imprécis : calé sur la raie
    assert what == "posé" and abs(hz - 7_101_234.0) < 3
    assert r.rx.rf_notches == [(hz - 7_100_000.0, 100.0)]
    r.tune(7_100_500.0)
    assert r.rx.rf_notches[0][0] == pytest.approx(hz - 7_100_500.0)
    r.set_mode("LSB"); r.set_mode("USB")
    assert r.rx._cuts()
    assert r.toggle_notch(7_101_260.0, 100.0, 30.0)[0] == "retiré" and not r.notches and not r.rx._cuts()
