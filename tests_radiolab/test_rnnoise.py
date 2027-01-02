"""Réduction de bruit neuronale (RNNoise, récrit en NumPy)."""
import os

import numpy as np
import pytest

from radiolab.dsp import rnnoise
from radiolab.dsp.receiver import Receiver
from radiolab.dsp.rnnoise import NeuralNR
from audio_signals import voice
from test_parasites import FS, am, listen, near, noise, speech, ssb


def level(a):
    return 20 * np.log10(np.std(a) + 1e-12)


def hiss(power, seconds=5.0, seed=1):
    """Souffle tel qu'il sort d'un récepteur : rien au-dessus de 3 kHz."""
    n = int(48000 * seconds)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec[int(3000 * seconds):] = 0
    out = np.fft.irfft(spec, n)
    return power * out / np.std(out)


@pytest.fixture(scope="module")
def talk():
    v = voice(5.0, 48000.0, 3)
    return 0.056 * v / np.std(v)


def test_hiss_goes_and_voice_stays(talk):
    noise_ = hiss(0.056 * 10 ** (-10 / 20))
    alone, with_voice = NeuralNR(18.0), NeuralNR(18.0)
    out = alone.process(noise_, 0.056)
    assert level(out[96000:]) < level(noise_) - 14 and alone.voice < 0.5
    out = with_voice.process(talk + noise_, 0.056)
    assert abs(level(out[96000:]) - level(talk[96000:])) < 3 and with_voice.voice > 0.8


def test_reduction_setting_is_a_limit():
    noise_ = hiss(0.02, 3.0, 2)
    drop = [level(noise_) - level(NeuralNR(db).process(noise_, 0.056)[96000:]) for db in (6.0, 12.0, 30.0)]
    assert drop[0] < 7.5 and drop[0] < drop[1] < drop[2]


def test_any_block_size_and_silence(talk):
    """Même résultat quelle que soit la taille des blocs ; du silence, même exact, ne casse rien."""
    whole = NeuralNR().process(talk, 0.056)
    n, parts, i, sizes = NeuralNR(), [], 0, np.random.default_rng(3)
    while i < len(talk):
        k = int(sizes.integers(1, 4000))
        parts.append(n.process(talk[i:i + k], 0.056))
        i += k
    assert np.allclose(np.concatenate(parts), whole, atol=1e-6)
    quiet = NeuralNR()
    for level_ in (0.056, None):
        assert np.array_equal(quiet.process(np.zeros(9600), level_), np.zeros(9600, np.float32))


def test_it_follows_an_unknown_level(talk):
    """AGC coupée : le niveau est suivi, un son cent fois plus faible donne la même chose cent fois plus faible."""
    a, b = NeuralNR().process(talk, None), NeuralNR().process(talk * 0.01, None)
    assert np.allclose(a[48000:], 100 * b[48000:], atol=1e-3)


def test_licence_goes_with_the_weights():
    folder = os.path.dirname(rnnoise.WEIGHTS)
    assert os.path.getsize(rnnoise.WEIGHTS) < 200_000
    with open(os.path.join(folder, "RNNOISE-COPYING.txt"), encoding="utf-8") as f:
        text = f.read()
    assert "Xiph.Org Foundation" in text and "Redistributions in binary form must reproduce" in text


def test_receiver_uses_it_for_voices_only():
    """Le réseau n'a appris que la voix : en CW et en large bande, la méthode classique prend le relais, avec sa réduction entière."""
    rx = Receiver(FS)
    rx.set_nr(True, "rnn", 20)
    for mode, on in (("USB", True), ("CW", False), ("AM", True), ("NFM", True), ("LSB", True)):
        rx.set_mode(mode)
        assert (rx.neural is not None) is on and rx.nr.enabled and rx.nr.method == "lsa", mode
        assert rx.nr.reduction_db == (rx.NEURAL_FIRST_DB if on else 20.0), mode
    rx.set_nr(True, "rnn", 6)
    assert rx.nr.reduction_db == 6 and rx.neural.reduction_db == 6
    rx.set_nr(True, "lsa", 18)
    assert rx.neural is None and rx.nr.reduction_db == 18
    rx.set_nr(False, "rnn", 18)
    assert rx.neural is None and not rx.nr.enabled


@pytest.mark.parametrize("agc", [True, False])
def test_receiver_silences_hiss_and_obeys_volume(agc):
    def setup(rx, method="rnn", volume=0.5):
        rx.set_agc(agc, "medium"); rx.set_nr(True, method, 24); rx.volume = volume
    lsa, rnn = (level(listen(noise(1.0), setup=lambda rx: setup(rx, k))[0][4 * 48000:]) for k in ("lsa", "rnn"))
    assert rnn < lsa - 3
    z = ssb(speech()) + noise(0.05)
    loud, soft = listen(z, setup=setup)[0], listen(z, setup=lambda rx: setup(rx, volume=0.05))[0]
    assert len(loud) == len(soft) and np.allclose(loud, 10 * soft, atol=1e-3) and np.max(np.abs(loud)) <= 1.0


@pytest.mark.parametrize("mode", ["USB", "AM"])
def test_a_new_station_is_heard_at_once(mode):
    """À l'ouverture et au changement de station, l'AGC montait de 25 dB par seconde en partant de trop bas (en AM, parce qu'elle
    prenait la porteuse pour un son très fort) : la voix restait inaudible deux secondes."""
    make = ssb if mode == "USB" else am
    strong, weak = make(speech()), 10 ** (-45 / 20) * near(make(speech(11)), 30_000)

    def setup(rx):
        rx.set_agc(True, "medium")
    out = listen(strong, mode, setup)[0]
    assert level(out[14400:62400]) > level(out[4 * 48000:]) - 6   # de 0,3 à 1,3 seconde
    rx = Receiver(FS)
    rx.set_mode(mode); rx.set_offset(0.0); setup(rx)
    z = (1e-2 * (strong + weak)).astype(np.complex64)
    parts = []
    for i in range(0, len(z), 16384):
        if i == 16384 * 30:                                       # au bout de deux secondes : station 45 dB plus faible, à 30 kHz
            rx.set_offset(30_000.0)
            at = sum(map(len, parts))
        parts.append(rx.process(z[i:i + 16384]))
    out = np.concatenate(parts)
    assert level(out[at + 19200:at + 67200]) > level(out[:at][24000:]) - 9
