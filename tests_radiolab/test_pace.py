"""Cadence de l'affichage et diagnostic de lenteur."""
import sys
import threading
import time

from radiolab import pace


def run(p, seconds, cost, base=0.05, start=(0.0, 0.0)):
    """Simule l'interface : 20 passages par seconde, `cost` seconde de calcul par image tracée, `base` de fond.  Rend (images, temps, calcul)."""
    now, used = start
    drawn = 0
    for _ in range(int(20 * seconds)):
        now += 0.05
        used += 0.05 * base
        if p.tick(now, used):
            drawn += 1
            used += cost
    return drawn, (now, used)


def test_a_fast_computer_keeps_twenty_images_per_second():
    p = pace.Pace()
    drawn, _ = run(p, 20, 0.012)
    assert drawn == 400 and p.every == 1 and p.status() == ""


def test_display_slows_down_then_recovers():
    p = pace.Pace()
    _, at = run(p, 10, 0.045)                                     # tracé trop cher : 90 % du temps
    assert p.every >= 2 and p.busy <= 0.5 and "affichage ralenti à" in p.status()
    steady = []
    for _ in range(20):
        _, at = run(p, 2, 0.045, start=at)
        steady.append(p.every)
    assert len(set(steady)) == 1                                  # pas d'aller-retour
    run(p, 20, 0.005, start=at)                                   # la fenêtre est redevenue légère
    assert p.every == 1


def test_very_slow_display_is_bounded_and_can_be_left_alone():
    p = pace.Pace()
    run(p, 30, 2.0)
    assert p.every == p.SLOWEST
    p.enabled = False
    drawn, _ = run(p, 10, 2.0, start=(1000.0, 1000.0))
    assert p.every == 1 and drawn > 150


def test_sampler_names_the_busy_function():
    stop = []

    def grind_the_coffee():
        while not stop:
            sum(range(500))
    worker = threading.Thread(target=grind_the_coffee, name="moulin", daemon=True)
    worker.start()
    s = pace.Sampler(0.4, 0.005)
    s.start()
    s.join(5.0)
    stop.append(1)
    assert s.finished and s.looks > 10 and any("grind_the_coffee" in k for k in s.seen["moulin"])
    text = pace.report(s, [("Charge affichée", "63 %")])
    assert "Charge affichée" in text and "Fil « moulin »" in text and "grind_the_coffee" in text


def test_favour_radio_is_harmless():
    before = sys.getswitchinterval()
    try:
        pace.favour_radio()
        assert sys.getswitchinterval() < 0.001
    finally:
        sys.setswitchinterval(before)
    assert pace.memory_mb() is None or pace.memory_mb() > 1
