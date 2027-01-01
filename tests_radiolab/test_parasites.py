"""Bouffées de parasites du secteur, et stations qui débordent d'un seul côté d'une émission AM.

Les signaux sont fabriqués ici et passent par le récepteur complet.  On mesure, en dB, la part de la sortie qui ressemble à la voix
contre tout le reste."""
import numpy as np
import pytest

from audio_signals import sdr_db, voice
from radiolab.dsp.parasites import BurstBlanker, interpolate
from radiolab.dsp.receiver import Receiver

FA, FS, OFF, SEC = 12500.0, 250_000.0, 20_000.0, 6.0
N = int(FS * SEC)
T = np.arange(N) / FS


def speech(seed=3):
    v = voice(SEC, FA, seed)
    spec, f = np.fft.rfft(v), np.fft.rfftfreq(len(v), 1 / FA)
    spec[(f < 300) | (f > 2700)] = 0
    v = np.fft.irfft(spec, len(v))
    return v / np.std(v)


def up(a):
    """Signal complexe à 12,5 kHz -> 250 kHz."""
    A, h = np.fft.fft(a), len(a) // 2
    Z = np.zeros(N, complex)
    Z[:h], Z[-h:] = A[:h], A[-h:]
    return np.fft.ifft(Z) * (N // len(a))


def ssb(v):
    X = np.fft.fft(v)
    X[len(v) // 2:] = 0
    return up(np.fft.ifft(2 * X)) / np.sqrt(2)                    # puissance 1


def am(v):
    return up((1 + 0.9 * v / np.abs(v).max()).astype(complex))


def noise(power, seed=5):
    """Bruit blanc de puissance `power` dans 2,4 kHz."""
    r = np.random.default_rng(seed)
    return np.sqrt(power * FS / 2400 / 2) * (r.standard_normal(N) + 1j * r.standard_normal(N))


def bursts(level, width_s=0.0012, rate=100.0, seed=2):
    r = np.random.default_rng(seed)
    gate = np.zeros(N)
    for t in np.arange(0.004, SEC - 0.02, 1 / rate):
        i = int((t + r.normal(0, 2e-5)) * FS)
        gate[i:i + int(width_s * FS)] = 1
    return level * gate * (r.standard_normal(N) + 1j * r.standard_normal(N)) / np.sqrt(2)


def near(z, df, db=0.0):
    return 10 ** (db / 20) * z * np.exp(2j * np.pi * df * T)


def listen(z, mode="USB", setup=None, block=16384):
    rx = Receiver(FS)
    rx.set_mode(mode); rx.set_offset(OFF); rx.set_agc(False)
    if setup:
        setup(rx)
    z = (1e-3 * z * np.exp(2j * np.pi * OFF * T)).astype(np.complex64)
    return np.concatenate([rx.process(z[i:i + block]) for i in range(0, N, block)]).astype(float), rx


def score(out, ref):
    return sdr_db(out, ref, 48000.0, skip_s=2.0)[0]


@pytest.fixture(scope="module")
def usb():
    s = ssb(speech())
    return s + noise(0.003), listen(s)[0]


@pytest.fixture(scope="module")
def broadcast():
    a = am(speech())
    power = float(np.mean(np.abs(a - 1) ** 2))
    return a + noise(0.003 * power), listen(a, "AM")[0], power


def sector(rx):
    rx.set_bursts(True)


def clean(rx):
    rx.set_clean_side(True)


# --------------------------------------------------------------------------------------------------- bouffées du secteur
def test_interpolation_rebuilds_a_predictable_signal():
    """Le trou est rebouché à l'identique quand le signal est prévisible, qu'il y ait un seul trou ou plusieurs."""
    n = np.arange(900)
    x = np.exp(0.31j * n) + 0.5 * np.exp(-1.1j * n + 1j) + 0.2 * np.exp(2.0j * n)
    for gaps in ([(800, 820)], [(800, 812), (820, 826)]):
        y, holes = x.copy(), np.zeros(900, dtype=bool)
        for a, b in gaps:
            holes[a:b] = True
        y[holes] = 99.0
        assert interpolate(y, holes, 32, 700, loading=1e-9)
        assert np.max(np.abs(y - x)) < 0.02
    assert not interpolate(np.zeros(900, complex), holes, 32, 700)


@pytest.mark.parametrize("width, level, least", [(0.0003, 60, 17), (0.0012, 30, 14), (0.002, 20, 11)])
def test_bursts_are_removed(usb, width, level, least):
    """Le noise blanker ordinaire ne voit pas une bouffée d'une milliseconde ; celui-ci, si."""
    z, ref = usb
    z = z + bursts(level, width)
    before, (out, rx) = score(listen(z)[0], ref), listen(z, setup=sector)
    assert before < 3 and score(out, ref) > least and 0.05 < rx.bursts.share < 0.35
    both = listen(z, setup=lambda rx: (rx.set_bursts(True), rx.set_nb(True, 4.0)))[0]
    assert score(both, ref) > least


def test_bursts_in_am_and_beside_strong_stations(usb, broadcast):
    z, ref, power = broadcast
    z = z + bursts(30 * np.sqrt(power))
    assert score(listen(z, "AM")[0], ref) < 2 and score(listen(z, "AM", sector)[0], ref) > 8
    z, ref = usb
    z = z + bursts(30) + near(am(speech(11)), 9000, 40) + near(am(speech(12)), -9000, 40)
    assert score(listen(z)[0], ref) < 2 and score(listen(z, setup=sector)[0], ref) > 10


def test_stations_and_noise_are_left_alone(usb):
    """Sans bouffée, rien n'est effacé : ni sur du souffle, ni à côté de voix très fortes, ni sur une bande pleine."""
    z, ref = usb
    plain = listen(z)[0]
    crowd = [(4500, 30), (-6000, 35), (10000, 30), (-12000, 40), (16000, 30), (-18000, 35)]
    for other in (0, near(ssb(speech(11)), 4000, 40) + near(ssb(speech(12)), -5000, 40), near(am(speech(11)), 9000, 40),
                  sum(near(ssb(speech(30 + i)), df, db) for i, (df, db) in enumerate(crowd))):
        out, rx = listen(z + other, setup=sector)
        assert rx.bursts.share < 0.02
        assert score(out, plain) > 15, other                      # même son, seulement retardé


def test_burst_blanker_only_delays_when_idle():
    """Sans bouffée, la sortie est l'entrée retardée, à l'identique, quelle que soit la taille des blocs."""
    r = np.random.default_rng(1)
    z = (r.standard_normal(60_000) + 1j * r.standard_normal(60_000)).astype(np.complex64)
    b = BurstBlanker(50e3, 50e3, 100.0, 2800.0)
    out, i = [], 0
    while i < len(z):
        n = int(r.integers(1, 3000))
        x, m = b.mark(z[i:i + n])
        held = b.follow(m, 0, len(x))
        out.append(b.fill(b.cut(x, held), held))
        i += n
    out = np.concatenate(out)
    late = b.WINDOW + b.delay
    assert len(out) > 59_000 and np.array_equal(out[late:], z[:len(out) - late])
    assert not BurstBlanker(8e3, 8e3, -3000.0, 3000.0).usable     # rien à surveiller hors du canal : hors service


# ------------------------------------------------------------------------------------------------------- AM, côté propre
def test_clean_side_rejects_what_is_on_one_side(broadcast):
    z, ref, power = broadcast
    level = 10 * np.log10(power)
    for name, other in (("voix", near(ssb(speech(11)), 700, level + 10)), ("sifflement", near(1.0, 1400, level + 10)),
                        ("voix de l'autre côté", near(np.conj(ssb(speech(11))), -700, level + 10)), ("AM à 5 kHz", near(am(speech(12)), 5000, 10))):
        plain, (out, rx) = score(listen(z + other, "AM")[0], ref), listen(z + other, "AM", clean)
        assert score(out, ref) > max(plain + 12, 14), name
        assert rx.sync_locked and (rx.clean.excess_db > 2) == (name != "voix de l'autre côté"), name


def test_clean_side_leaves_a_clean_station_alone(broadcast):
    z, ref, _ = broadcast
    out, rx = listen(z, "AM", clean)
    assert score(out, ref) > 17 and abs(rx.clean.excess_db) < 1   # limité par le retard, qui n'est pas un nombre entier d'échantillons
    hiss = z + noise(0.05 * broadcast[2], 8)
    assert score(listen(hiss, "AM", clean)[0], ref) > score(listen(hiss, "AM")[0], ref) - 1
    out, rx = listen(noise(1.0), "AM", clean)                     # pas de porteuse : détection ordinaire, sans erreur
    assert not rx.sync_locked and np.isfinite(out).all() and np.std(out) > 0


# ------------------------------------------------------------------------------------------ réglages gardés partout
def test_settings_survive_a_mode_change():
    """Contour, APF et notch manuel se coupaient en silence au changement de mode, leur case restant cochée."""
    rx = Receiver(FS)
    rx.set_contour(True, 1200, -6, 500); rx.set_apf(True, 80, 9); rx.set_deep_notch(True, 900, 25); rx.set_bursts(True); rx.set_clean_side(True)
    for mode in ("LSB", "AM", "CW", "NFM", "USB"):
        rx.set_mode(mode)
        assert rx.contour.enabled and (rx.contour.freq, rx.contour.gain_db) == (1200.0, -6.0), mode
        assert rx.apf.enabled and rx.apf.center == rx.cw_pitch and rx.apf.width == 80.0, mode
        assert rx.deep_notch.enabled and rx.deep_notch.freq == 900.0, mode
        assert (rx.bursts is not None and rx.bursts.enabled) == (mode != "NFM"), mode
    rx.set_cw_pitch(600)
    assert rx.apf.center == 600.0
    rx.set_filter(200, 2400)
    assert rx.bursts.enabled and rx.deep_notch.enabled
    rx.set_bursts(False); rx.set_deep_notch(False)
    rx.set_mode("LSB")
    assert not rx.bursts.enabled and not rx.deep_notch.enabled and rx.contour.enabled
