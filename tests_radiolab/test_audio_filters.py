"""Filtres anti-parasites et confort d'écoute : noise blanker, notch automatique, notch profond, AGC.

Chaque filtre est jugé sur une voix de synthèse (voir audio_signals.py) : ce qu'il retire, et ce qu'il abîme.
La mesure est le rapport, en dB, entre la part de la sortie qui ressemble au signal voulu et tout le reste."""
import numpy as np
import pytest

from audio_signals import band_noise, morse, run, sdr_db, tone_level, voice
from radiolab.dsp.audiofx import DeepNotch
from radiolab.dsp.noise import AutoNotch, NoiseBlanker, SpectralNR
from radiolab.dsp.receiver import AGC, Receiver

FA = 12500.0                      # débit audio interne du récepteur
FS = 250_000.0                    # débit d'entrée des essais de bout en bout
OFF = 20_000.0
SEC = 6.0


# --------------------------------------------------------------------------------------------- noise blanker
def analytic(x):
    X = np.fft.fft(x)
    n = len(x)
    h = np.zeros(n)
    h[0], h[1:n // 2], h[n // 2] = 1, 2, 1
    return np.fft.ifft(X * h)


def ssb_scene(level=3e-4, noise=1.7e-4, pulses=None, neighbour=None, seed=0):
    """Voix en BLU supérieure à OFF (à -70 dB de la pleine échelle, 25 dB au-dessus du bruit dans 2,4 kHz), avec au
    choix des parasites (amplitude, cadence en Hz ; un échantillon chacun) et une station AM voisine (écart, amplitude)."""
    rng = np.random.default_rng(seed)
    v = voice(SEC, FA, 3)
    spec = np.fft.rfft(v)
    f = np.fft.rfftfreq(len(v), 1 / FA)
    spec[(f < 300) | (f > 2700)] = 0
    a = analytic(np.fft.irfft(spec, len(v)))
    up = int(FS / FA)
    n = len(a) * up
    A = np.fft.fft(a)
    Z = np.zeros(n, dtype=complex)
    h = len(A) // 2
    Z[:h], Z[-h:] = A[:h], A[-h:]
    t = np.arange(n) / FS
    x = (level * np.fft.ifft(Z) * up * np.exp(2j * np.pi * OFF * t)).astype(np.complex64)
    x += (noise / np.sqrt(2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
    if neighbour:
        df, amp = neighbour
        x += (amp * (1.0 + 0.5 * np.sin(2 * np.pi * 400.0 * t)) * np.exp(2j * np.pi * (OFF + df) * t)).astype(np.complex64)
    if pulses:
        amp, rate = pulses
        at = np.arange(0.02, SEC - 0.02, 1.0 / rate)
        at = ((at + rng.uniform(-0.001, 0.001, len(at))) * FS).astype(np.int64)
        x[at] += (amp * np.exp(2j * np.pi * rng.random(len(at)))).astype(np.complex64)
    return x


def listen(x, nb=None):
    rx = Receiver(FS)
    rx.set_mode("USB")
    rx.set_offset(OFF)
    rx.set_agc(False)
    if nb is not None:
        rx.set_nb(True, nb)
    out = np.concatenate([rx.process(x[i:i + 16384]) for i in range(0, len(x), 16384)])
    return out.astype(np.float64), rx


@pytest.fixture(scope="module")
def reference():
    return listen(ssb_scene(noise=0.0))[0]


def test_noise_blanker_leaves_a_voice_alone(reference):
    """Sans aucun parasite, le noise blanker ne doit rien changer, même sur une voix très forte et même au seuil le plus
    bas du réglage.  (L'ancienne version effaçait 7 % des échantillons d'une voix au réglage par défaut : 1 dB au lieu de 27.)"""
    plain = sdr_db(listen(ssb_scene())[0], reference, 48000.0)[0]
    assert 24 < plain < 30
    for threshold, loss, erased in ((4.0, 0.2, 0.0002), (2.5, 1.0, 0.02)):
        y, rx = listen(ssb_scene(), threshold)
        assert sdr_db(y, reference, 48000.0)[0] > plain - loss, threshold
        assert rx.nb.blanked < erased * SEC * rx.fs1
    y, rx = listen(ssb_scene(level=0.03), 2.5)                    # voix 40 dB plus forte : le bruit ne compte plus
    assert sdr_db(y, reference, 48000.0)[0] > 55 and rx.nb.blanked == 0


def test_noise_blanker_removes_pulses(reference):
    """Parasites brefs proches de la pleine échelle, 100 par seconde : la voix revient presque à son niveau sans
    parasite ; 1000 par seconde (la voix était inaudible, 14 dB sous les parasites) : elle repasse 10 dB au-dessus."""
    clean = sdr_db(listen(ssb_scene())[0], reference, 48000.0)[0]
    for rate, floor in ((100.0, clean - 3.5), (1000.0, 10.0)):
        x = ssb_scene(pulses=(0.3, rate))
        before = sdr_db(listen(x)[0], reference, 48000.0)[0]
        y, rx = listen(x, 4.0)
        after = sdr_db(y, reference, 48000.0)[0]
        assert before < 8 and after > floor and after > before + 20, (rate, before, after)
        assert rx.nb.blanked > 3 * rate * (SEC - 0.1)             # chaque parasite effacé, avec sa traîne


def test_noise_blanker_with_a_strong_station_nearby(reference):
    """Une station AM 30 dB plus forte, à 6 kHz : les parasites se cachent derrière elle.  On les retrouve dans l'erreur
    de prédiction, et le trou est rebouché par prédiction pour que la station voisine ne claque pas à son tour."""
    x = ssb_scene(pulses=(0.3, 100.0), neighbour=(6000.0, 0.01))
    before = sdr_db(listen(x)[0], reference, 48000.0)[0]
    after = sdr_db(listen(x, 4.0)[0], reference, 48000.0)[0]
    assert before < 8 and after > before + 9, (before, after)
    quiet = ssb_scene(neighbour=(6000.0, 0.01))                   # la même, sans parasite : rien n'est abîmé
    assert sdr_db(listen(quiet, 2.5)[0], reference, 48000.0)[0] > sdr_db(listen(quiet)[0], reference, 48000.0)[0] - 1.0


def test_noise_blanker_streaming_and_off():
    rng = np.random.default_rng(1)
    x = (0.01 * (rng.standard_normal(5000) + 1j * rng.standard_normal(5000))).astype(np.complex64)
    nb = NoiseBlanker()                                           # hors service : simple retard
    out = np.concatenate([nb.process(x[i:i + k]) for i, k in ((0, 7), (7, 993), (1000, 1), (1001, 3999))])
    assert len(x) - len(out) <= nb.hold + nb.SLICE and np.array_equal(out[nb.hold:], x[:len(out) - nb.hold])
    nb = NoiseBlanker()
    nb.enabled = True
    x[2500] += 5.0
    out = np.concatenate([nb.process(x[i:i + 613]) for i in range(0, len(x), 613)])
    assert np.abs(out).max() < 0.1 and nb.blanked >= 1
    nb = NoiseBlanker()                                           # un signal qui n'est que parasites : on n'y touche pas
    nb.enabled = True
    burst = (rng.standard_normal(4000) * (rng.random(4000) < 0.3) * 5 + 0.01 * rng.standard_normal(4000)).astype(np.complex64)
    nb.process(burst)
    assert nb.blanked == 0


# --------------------------------------------------------------------------------------------- notch automatique
@pytest.fixture(scope="module")
def speech():
    n = int(10 * FA)
    return voice(10.0, FA, 3) * 0.1, band_noise(n, FA) * 0.01


def make_anf():
    anf = AutoNotch(FA)
    anf.enabled = True
    return anf


def test_auto_notch_leaves_voice_and_morse_alone(speech):
    """Une voix ou de la télégraphie, sans porteuse parasite : le notch automatique ne doit rien retirer.
    (L'ancien, un filtre adaptatif LMS, apprenait les voyelles : il ne restait presque rien de la voix.)"""
    v, nz = speech
    anf = make_anf()
    y = run(anf, v + nz)
    assert sdr_db(y, v, FA)[0] > sdr_db(v + nz, v, FA)[0] - 0.5 and anf.carriers == []
    cw = morse(10.0, FA) * 0.1
    assert sdr_db(run(make_anf(), cw + nz), cw, FA)[0] > sdr_db(cw + nz, cw, FA)[0] - 0.5


def test_auto_notch_removes_carriers(speech):
    """Un sifflement 10 dB plus fort que la voix, puis deux, puis un qui glisse de 5 Hz par seconde."""
    v, nz = speech
    t = np.arange(len(v)) / FA
    amp = 0.1 * np.sqrt(2) * 10 ** 0.5
    one = amp * np.sin(2 * np.pi * 1000.0 * t)
    two = one + 0.1 * np.sqrt(2) * np.sin(2 * np.pi * 1730.0 * t)
    drift = amp * np.sin(2 * np.pi * np.cumsum(1000.0 + 5.0 * t) / FA)
    anf = make_anf()
    y = run(anf, v + nz + one)
    assert 20 * np.log10(tone_level(v + nz + one, 1000.0, FA) / tone_level(y, 1000.0, FA)) > 30
    assert sdr_db(v + nz + one, v, FA)[0] < -8 and sdr_db(y, v, FA)[0] > 11
    assert len(anf.carriers) == 1 and abs(anf.carriers[0] - 1000.0) < 13
    anf = make_anf()
    assert sdr_db(run(anf, v + nz + two), v, FA)[0] > 11 and len(anf.carriers) == 2
    assert sdr_db(run(make_anf(), v + nz + drift), v, FA)[0] > 11
    # la porteuse est retirée en moins d'une seconde, et le filtre la lâche dès qu'elle s'arrête
    stop = one.copy()
    stop[int(5 * FA):] = 0.0
    anf = make_anf()
    y = np.concatenate([anf.process((v + nz + stop)[i:i + 500].astype(np.float32)) for i in range(0, len(v), 500)])
    seg = y[int(1.0 * FA):int(1.5 * FA)]
    assert 2 * abs(np.mean(seg * np.exp(-2j * np.pi * 1000.0 * (np.arange(len(seg)) + int(FA)) / FA))) < amp / 10
    assert anf.carriers == []


def test_auto_notch_in_receiver():
    rx = Receiver(FS)
    rx.set_mode("USB")
    assert isinstance(rx.anf, AutoNotch) and not rx.anf.enabled
    rx.set_anf(True)
    assert rx.anf.enabled
    rx.set_mode("CW")
    assert not rx.anf.enabled                                    # en télégraphie, la porteuse EST le signal
    for name in ("kalman", "ekf", "neural_nr", "lms"):           # filtres retirés : ils dégradaient la voix (mesuré)
        assert not hasattr(rx, name), name
    rx.set_nr(True, "lms")                                       # ancien réglage enregistré : méthode recommandée
    assert rx.nr_method == "lsa" and rx.nr.method in SpectralNR.METHODS


# --------------------------------------------------------------------------------------------- notch profond
def test_deep_notch_is_narrow_and_deep():
    notch = DeepNotch(FA)
    notch.configure(True, 1000.0, 30.0)
    gain = {}
    for f in (1000.0, 1003.0, 1010.0, 1025.0, 1100.0, 500.0):
        x = 0.2 * np.sin(2 * np.pi * f * np.arange(int(3 * FA)) / FA)
        gain[f] = 20 * np.log10(tone_level(run(notch, x), f, FA) / 0.2 + 1e-12)
    assert gain[1000.0] < -80 and gain[1003.0] < -25 and gain[1010.0] < -9
    assert -4.0 < gain[1025.0] < -2.0 and gain[1100.0] > -0.5 and gain[500.0] > -0.1     # l'ancien retirait 6 dB à 1100 Hz
    notch.configure(False)
    x = np.ones(10, dtype=np.float32)
    assert notch.process(x) is x


# --------------------------------------------------------------------------------------------- AGC
def agc_gain_db(agc, x):
    y = run(agc, x)                                               # la sortie arrive 4 ms plus tard, mais échantillon pour échantillon
    m = min(len(y), len(x))
    ok = np.abs(x[:m]) > 1e-5
    g = np.full(m, np.nan)
    g[ok] = 20 * np.log10(np.abs(y[:m][ok]) / np.abs(x[:m][ok]))
    return g, y


def test_agc_does_not_pump_the_noise_between_words():
    """Voix faible et bruit de fond 25 dB dessous : entre deux mots, le gain ne doit presque pas remonter.
    (L'ancien AGC remontait de 14 dB dans les silences.)"""
    sec = 10.0
    n = int(sec * FA)
    v = voice(sec, FA, 3)
    env = np.convolve(np.abs(v), np.ones(250) / 250, "same")
    talking, silent = env > 0.3 * np.median(env[env > 0.05]), env < 0.02
    x = 0.01 * (v + band_noise(n, FA) * 10 ** (-25 / 20))
    rise = {}
    for speed in ("fast", "medium", "slow"):
        g, y = agc_gain_db(AGC(FA, speed=speed), x)
        late = np.arange(len(g)) > FA
        rise[speed] = np.nanpercentile(g[silent[:len(g)] & late], 90) - np.nanmedian(g[talking[:len(g)] & late])
        assert np.abs(y).max() <= 0.2501
    assert rise["medium"] < rise["fast"] < 12 and rise["medium"] < 6 and rise["slow"] < 7, rise


def test_agc_click_overshoot_and_level():
    sec = 8.0
    v = 0.01 * voice(sec, FA, 3)
    ref = run(AGC(FA), v)
    x = v.copy()
    k = int(5.0 * FA)
    x[k:k + 25] += 0.01 * 10 ** (30 / 20) * np.sign(np.sin(np.arange(25)))       # claquement de 2 ms, 30 dB plus fort
    y = run(AGC(FA), x)
    for dt in (0.05, 0.3):                                        # la voix retrouve aussitôt son niveau
        i, w = k + int(dt * FA), int(0.1 * FA)
        assert abs(10 * np.log10(np.mean(y[i:i + w] ** 2) / np.mean(ref[i:i + w] ** 2))) < 1.0, dt
    assert np.abs(y).max() <= 0.2501                              # et le claquement lui-même est écrêté à la cible
    t = np.arange(int(2 * FA)) / FA
    step = 0.003 * np.sin(2 * np.pi * 800 * t)
    step[int(FA):] *= 10 ** (30 / 20)                             # montée brutale de 30 dB : aucun dépassement
    y = run(AGC(FA), step)
    assert np.abs(y).max() <= 0.2501 and abs(np.abs(y[-2000:]).max() - 0.25) < 0.005
    assert np.abs(y[int(0.5 * FA):int(0.9 * FA)]).max() > 0.02    # le signal faible du début est remonté peu à peu


def test_agc_streaming_speeds_and_off():
    rng = np.random.default_rng(2)
    x = (0.05 * rng.standard_normal(20000) * (1 + np.sin(np.arange(20000) / 900.0))).astype(np.float32)
    whole = AGC(FA).process(x)
    a = AGC(FA)
    parts = np.concatenate([a.process(x[i:i + k]) for i, k in ((0, 3), (3, 1000), (1003, 49), (1052, 7001), (8053, 11947))])
    assert len(whole) == len(parts) and len(x) - len(whole) <= 2 * a.step and np.allclose(whole, parts, atol=1e-6)
    a = AGC(FA, speed="nimporte")
    assert a.speed == "medium"
    a.set_speed("slow")
    assert a.speed == "slow" and a.hang_steps > AGC(FA, speed="fast").hang_steps
    a.enabled = False
    assert a.process(x) is x
    rx = Receiver(FS)
    rx.set_mode("USB")
    rx.set_agc(True, "fast")
    assert rx.agc.speed == "fast" and rx.agc_speed == "fast" and rx.agc.enabled
    rx.set_mode("LSB")                                            # le réglage survit à un changement de mode
    assert rx.agc.speed == "fast"
    rx.set_agc(False)
    assert not rx.agc.enabled and rx.agc_speed == "fast"
