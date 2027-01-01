"""Un décodeur ne doit jamais abîmer la réception : s'il lève une erreur ou s'il est trop lent, lui seul est arrêté,
un message le dit, et le son continue."""
import numpy as np

from radiolab.dsp import receiver as receiver_module
from radiolab.dsp.receiver import Receiver

FS = 250e3


def block(seed, n=32768):
    r = np.random.default_rng(seed)
    return (0.05 * (r.standard_normal(n) + 1j * r.standard_normal(n))).astype(np.complex64)


class Broken:
    def __init__(self):
        self.calls = 0

    def process(self, x):
        self.calls += 1
        if self.calls >= 3:
            raise ValueError("panne d'essai")


def test_decoder_error_stops_only_the_decoder():
    for mode, kind in (("USB", "RTTY45"), ("NFM", "APRS1200"), ("AM", "ACARS"), ("NFM", "AIS")):
        rx = Receiver(FS)
        rx.set_mode(mode)
        rx.set_digi(kind)
        assert rx.digi is not None and rx.digi_error == ""
        broken = rx.digi = Broken()
        audio = [rx.process(block(i)) for i in range(8)]
        assert broken.calls == 3 and rx.digi is None, (mode, kind)
        assert "arrêté" in rx.digi_error and "panne d'essai" in rx.digi_error and kind in rx.digi_error
        assert "".join(rx.digi_text).count("panne d'essai") == 1          # dit une fois, pas à chaque bloc
        assert all(len(a) > 0 and np.isfinite(a).all() for a in audio)     # le son a continué
        rx.set_digi(kind)                                                  # resélectionner le décodeur le relance
        assert rx.digi is not None and rx.digi_error == ""


def test_slow_decoder_is_stopped(monkeypatch):
    """Charge mesurée sur 10 s de signal : au-delà de 1,5 fois le temps réel, le décodeur est arrêté."""
    clock = [0.0]
    monkeypatch.setattr(receiver_module.time, "perf_counter", lambda: clock[0])

    class Slow:
        cost = 2.0                                           # secondes de calcul par seconde de signal

        def process(self, x):
            clock[0] += self.cost * len(x) / rx.fs2

    rx = Receiver(FS)
    rx.set_mode("USB")
    rx.set_digi("RTTY45")
    rx.digi = Slow()
    n = 0
    while rx.digi is not None and n < 200:
        rx.process(block(n))
        n += 1
    assert rx.digi is None and "trop lent" in rx.digi_error and "200 %" in rx.digi_error
    assert 10.0 <= n * 32768 / FS < 10.5                     # arrêté dès la première mesure de 10 s
    rx.set_digi("RTTY45")
    fine = rx.digi = Slow()
    fine.cost = 1.2                                          # lourd mais tenable : on le laisse travailler
    for i in range(200):
        rx.process(block(i))
    assert rx.digi is fine and rx.digi_error == ""


def test_draft_modes_do_not_trip_the_guard():
    rx = Receiver(2_500_000.0)
    for mode in ("VDL2", "ADSB978"):
        rx.set_mode(mode)
        for i in range(4):
            out = rx.process(block(i, 65536))
        assert rx.digi is not None and rx.digi_error == "" and not np.any(out)
        assert getattr(rx.digi, "draft", False) == (mode == "ADSB978")
