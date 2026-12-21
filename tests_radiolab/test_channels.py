"""Banc de canaux : AIS sur ses deux canaux et ACARS sur plusieurs fréquences à la fois, à partir du flux I/Q.

Signaux fabriqués par les générateurs des décodeurs (ais.modulate, acars.encode / modulate), placés sur
leurs fréquences dans une bande large, comme les reçoit le récepteur.
"""
import numpy as np
import pytest

from radiolab.dsp import acars, ais
from radiolab.dsp.channels import ACARS_CHANNELS, AIS_CHANNELS, MAX_CHANNELS, ChannelBank
from radiolab.dsp.receiver import Receiver

FS = 2_500_000.0


def ais_payload(mmsi, lat=49.48, lon=0.10):
    """Message AIS de type 1 (position) : 168 bits."""
    bits = format(1, "06b") + "00" + format(mmsi, "030b") + "0000" + "00000000" + format(123, "010b") + "0"
    bits += format(int(lon * 600000) & ((1 << 28) - 1), "028b") + format(int(lat * 600000) & ((1 << 27) - 1), "027b")
    bits += format(900, "012b") + format(90, "09b") + format(30, "06b") + "00" + "000" + "0" + format(0, "019b")
    assert len(bits) == 168
    return int(bits, 2).to_bytes(21, "big")


def ais_burst(mmsi, fs, f_off, amp=0.3):
    f = ais.modulate(ais_payload(mmsi), fs, deviation=2400.0).astype(np.float64)        # fréquence instantanée, en Hz
    return (amp * np.exp(2j * np.pi * np.cumsum(f + f_off) / fs)).astype(np.complex64)


def acars_burst(reg, text, fs, f_off, amp=0.3):
    audio = acars.modulate(acars.encode(reg, "H1", "3", text), fs).astype(np.float64)
    lead = np.zeros(int(0.004 * fs))
    env = 1.0 + 0.8 * np.concatenate([lead, audio, lead])                              # porteuse modulée en amplitude
    return (amp * env * np.exp(2j * np.pi * f_off * np.arange(len(env)) / fs)).astype(np.complex64)


def scene(fs, bursts, seconds, seed=1, noise=0.01):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * noise
    for t0, b in bursts:
        a = int(t0 * fs)
        x[a:a + len(b)] += b[:n - a]
    return x


def ais_scene(fs=FS, center=162.000e6, ships=12, seed=1):
    """`ships` navires, alternativement sur A et B, deux par deux AU MÊME INSTANT (un sur chaque canal)."""
    rng = np.random.default_rng(seed)
    bursts = []
    for k in range(ships):
        f = AIS_CHANNELS[k % 2][0]
        bursts.append((0.03 + 0.04 * (k // 2), ais_burst(227000000 + k, fs, f - center + rng.uniform(-300, 300))))
    return scene(fs, bursts, 0.03 + 0.04 * ((ships + 1) // 2) + 0.03, seed)


def run(bank, x, block=65536):
    for i in range(0, len(x), block):
        bank.process_iq(x[i:i + block])
    return bank


def test_ais_both_channels_at_once():
    x = ais_scene()
    out = []
    bank = run(ChannelBank("AIS", FS, 162.000e6, out.append), x)
    assert [c.label for c in bank.channels] == ["A", "B"] and bank.outside == []
    assert sorted(bank.vessels) == [227000000 + k for k in range(12)] and bank.count == 12
    assert [c.count for c in bank.channels] == [6, 6]
    assert sum("[A]" in line for line in out) == 6 and sum("[B]" in line for line in out) == 6
    assert out[0].startswith("AIS  1  MMSI 227000000  49.4800°N 0.1000°E") and out[0].endswith("[A]\n")
    assert bank.messages[0]["channel"] == "A" and bank.messages[1]["channel"] == "B"
    assert "AIS sur 2 canaux à la fois : A (161,975 MHz) et B (162,025 MHz). 12 message(s), 12 navire(s)" == bank.status()
    # l'ancienne façon, pour mémoire : le récepteur accordé sur un seul canal n'entend qu'un navire sur deux
    rx = Receiver(FS)
    rx.set_mode("NFM")
    rx.set_offset(-25e3)
    rx.set_digi("AIS")
    for i in range(0, len(x), 65536):
        rx.process(x[i:i + 65536])
    assert sorted(rx.digi.vessels) == [227000000 + k for k in range(0, 12, 2)]


@pytest.mark.parametrize("fs, center", [(250_000.0, 162.010e6), (10_000_000.0, 161.5e6), (2_500_000.0, 162.9e6)])
def test_ais_other_rates_and_off_centre(fs, center):
    bank = run(ChannelBank("AIS", fs, center), ais_scene(fs, center, ships=8, seed=2))
    assert len(bank.vessels) == 8 and 38_000 < bank.fs_ch < 97_000


def test_acars_four_channels_at_once():
    center, chans = 131.700e6, (131.525e6, 131.725e6, 131.825e6, 131.850e6)
    rng = np.random.default_rng(3)
    bursts = [(0.03 + 0.25 * (k // 4), acars_burst("F-GK%02d" % k, "ESSAI %02d" % k, FS, chans[k % 4] - center + rng.uniform(-200, 200)))
              for k in range(8)]                                 # quatre messages en même temps, deux fois
    out = []
    bank = run(ChannelBank("ACARS", FS, center, out.append), scene(FS, bursts, 0.6, 3))
    assert bank.count == 8 and sorted(line.split("ESSAI ")[1][:2] for line in out) == ["%02d" % k for k in range(8)]
    assert sum("[131,525 MHz]" in line for line in out) == 2 and sum("[131,850 MHz]" in line for line in out) == 2
    labels = [c.label for c in bank.channels]
    assert {"131,525", "131,725", "131,825", "131,850", "131,550"} <= set(labels) and len(labels) <= MAX_CHANNELS
    assert "ACARS sur %d canaux à la fois" % len(labels) in bank.status() and "131,725 : 2" in bank.status()


def test_which_channels_are_listened_to():
    assert AIS_CHANNELS == ((161.975e6, "A"), (162.025e6, "B")) and (131.725e6, "131,725") in ACARS_CHANNELS
    none = ChannelBank("AIS", FS, 145.0e6)                       # rien dans la bande : pas de banc
    assert none.channels == [] and "aucun canal connu" in none.status()
    none.process_iq(np.ones(1000, dtype=np.complex64))
    none.start()                                                 # sans canal : ni fil ni file d'attente
    assert none._thread is None and none.count == 0
    half = ChannelBank("AIS", 100_000.0, 162.050e6)              # bande étroite : seul le canal B y tient
    assert [c.label for c in half.channels] == ["B"] and half.outside == ["A"]
    assert "AIS sur 1 canal : B (162,025 MHz)" in half.status() and "canal A hors de la bande reçue" in half.status()
    europe = ChannelBank("ACARS", 500_000.0, 131.700e6)
    assert [c.label for c in europe.channels] == ["131,475", "131,525", "131,550", "131,725", "131,825", "131,850"]
    extra = ChannelBank("ACARS", 500_000.0, 131.700e6, extra_hz=131.600e6)      # fréquence affichée hors liste : écoutée aussi
    assert "131,600" in [c.label for c in extra.channels] and len(extra.channels) == 7
    same = ChannelBank("ACARS", 500_000.0, 131.700e6, extra_hz=131.727e6)       # ... mais pas en double d'un canal connu
    assert len(same.channels) == 6
    wide = ChannelBank("ACARS", 10_000_000.0, 132.5e6, extra_hz=133.3e6)        # 17 canaux dans la bande : on se limite
    assert len(wide.channels) == MAX_CHANNELS and wide.skipped == 10 and "non écouté" in wide.status()
    assert "133,300" in [c.label for c in wide.channels]                         # la fréquence affichée passe d'abord
    with pytest.raises(ValueError):
        ChannelBank("RTTY", FS, 14e6)


def test_threaded_bank_and_noise():
    x = ais_scene(ships=6, seed=4)
    bank = ChannelBank("AIS", FS, 162.000e6)
    bank.start()
    for i in range(0, len(x), 32768):
        bank.feed(x[i:i + 32768])
    bank.wait()
    bank.stop()
    assert len(bank.vessels) == 6 and bank.dropped == 0 and len(bank.history) > 3
    assert bank.process(np.zeros(100, dtype=np.float32)) == []   # le son du récepteur n'est pas utilisé
    rng = np.random.default_rng(5)
    for kind, center in (("AIS", 162.0e6), ("ACARS", 131.7e6)):  # du bruit seul : rien
        out = []
        bank = ChannelBank(kind, FS, center, out.append)
        for _ in range(30):
            bank.process_iq((0.1 * (rng.standard_normal(65536) + 1j * rng.standard_normal(65536))).astype(np.complex64))
        assert out == [] and bank.count == 0 and not bank.vessels


def test_receiver_uses_the_bank_whatever_the_mode():
    rx = Receiver(FS)
    bank = ChannelBank("AIS", FS, 162.000e6, rx.digi_text.append)
    rx.external_digi = bank
    for mode in ("USB", "NFM", "AM", "WFM"):
        rx.set_mode(mode)
        rx.set_digi("AIS")
        assert rx.digi is bank, mode
    x = ais_scene(ships=4, seed=6)
    for i in range(0, len(x), 65536):
        bank.process_iq(x[i:i + 65536])                           # (dans l'interface : radio.iq_taps)
        rx.process(x[i:i + 65536])
    assert len(bank.vessels) == 4 and "".join(rx.digi_text).count("AIS  1  MMSI") == 4 and rx.digi_error == ""
    rx.set_digi("RTTY45")                                         # autre décodeur : le banc ne s'impose pas
    assert rx.digi is not bank
    rx.set_digi("AIS")
    rx.external_digi = None
    rx.set_mode("NFM")
    assert type(rx.digi).__name__ == "AISDecoder"
