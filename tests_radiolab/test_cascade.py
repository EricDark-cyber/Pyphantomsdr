"""Cascade : le passé reste net quand on zoome ou qu'on déplace la vue (mémoire fine + retraçage)."""
import time

import numpy as np

from radiolab.dsp.cascade import EMPTY_DB, Cascade, FineMemory, memory_bins
from radiolab.dsp.spectrum import power_spectrum_db, zoom_spectrum

FS = 250_000.0
CENTER = 14_100_000.0
W = 512
FULL = (CENTER - FS / 2, CENTER + FS / 2)
N = memory_bins(FS)                                   # 32 768 points : 7,6 Hz par point


def scene(seconds, tones, noise=0.01, seed=1, fs=FS, center=CENTER):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    x = noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    t = np.arange(n) / fs
    for f, a in tones:
        x = x + a * np.exp(2j * np.pi * (f - center) * t)
    return x.astype(np.complex64)


def live(iq, lo, hi, nfft=1024, fs=FS, center=CENTER):
    """Ligne en direct, comme la calcule le récepteur pour une vue large : (fréquences, dB, finesse)."""
    f, db = zoom_spectrum(iq, fs, center, lo, hi, W, nfft)
    return f, db, fs / nfft


def col(hz, view):
    return int((hz - view[0]) / (view[1] - view[0]) * W)


def history(cascade, x, view, count, memory=None, nfft=1024):
    """Trace `count` lignes de la vue `view`, une toutes les 50 ms de signal."""
    step = int(0.05 * FS)
    for k in range(count):
        iq = x[:len(x) - (count - 1 - k) * step]
        f, db, rbw = live(iq, view[0], view[1], nfft)
        seq = memory.push(iq[-N:], FS, CENTER) if memory is not None else -1
        cascade.add_line(view[0], view[1], f, db, rbw, seq)


def finish(cascade):
    if cascade.memory is not None:
        cascade.memory.wait()
    for _ in range(200):
        if not cascade.refine(0.01) and cascade.pending >= cascade.rows and not cascade.retry:
            break


def test_memory_size_follows_the_sample_rate():
    assert memory_bins(2_500_000) == 262_144 and memory_bins(10_000_000) == 262_144      # 9,5 Hz et 38 Hz par point
    assert memory_bins(250_000) == 32_768 and memory_bins(48_000) == 8_192 and memory_bins(1_000) == 4_096
    m = FineMemory(300, threaded=False)
    assert m.megabytes() == 0.0                                   # rien n'est réservé avant la première ligne
    m.push(np.zeros(memory_bins(2_500_000), dtype=np.complex64), 2_500_000.0, CENTER)
    assert 80 < m.megabytes() < 90


def test_render_places_signals_and_matches_live_levels():
    """Une ligne de la mémoire, rendue pour une vue quelconque : signaux à la bonne fréquence, et même niveau de
    bruit qu'une analyse en direct de même finesse (c'est ce qui évite une marche de teinte dans la cascade)."""
    x = scene(1.0, [(CENTER + 30_000.0, 0.05), (CENTER - 50_020.0, 0.02)])
    m = FineMemory(8, threaded=False)
    seq = m.push(x[-N:], FS, CENTER)
    assert m.state(seq) == "ready" and abs(m.bin_hz(seq) - FS / N) < 1e-9 and m.state(seq + 1) == "gone" and m.state(-1) == "gone"
    for nfft in (1024, 4096):                                     # vue entière : paquets additionnés (copie réduite, puis points)
        f, db, rbw = live(x, FULL[0], FULL[1], nfft)
        ref = np.interp(FULL[0] + (np.arange(W) + 0.5) * FS / W, f, db)
        line = m.render(seq, FULL[0], FULL[1], W, rbw)
        assert not np.isnan(line).any()
        assert abs(np.median(line) - np.median(ref)) < 2.5, (nfft, np.median(line), np.median(ref))     # le reste est mesuré et retranché
        for hz, amp in ((CENTER + 30_000.0, 0.05), (CENTER - 50_020.0, 0.02)):
            k = col(hz, FULL)
            assert abs(int(np.argmax(line[k - 3:k + 4])) - 3) <= 1
            assert abs(line[k - 1:k + 2].max() - 20 * np.log10(amp)) < 5 and abs(line[k - 1:k + 2].max() - ref[k - 1:k + 2].max()) < 5
    view = (CENTER + 29_000.0, CENTER + 31_000.0)                 # zoom sur 2 kHz : 3,9 Hz par point d'écran, plus fin que la mémoire
    line = m.render(seq, view[0], view[1], W, 2.0)
    k = int(np.argmax(line))
    assert abs(view[0] + (k + 0.5) * 2000.0 / W - (CENTER + 30_000.0)) < FS / N       # à un point de mémoire près
    assert line.max() > np.median(line) + 30 and not np.isnan(line).any()
    # le fond baisse comme celui d'une analyse plus fine : 10 dB pour une finesse dix fois plus grande
    a, b = m.render(seq, view[0], view[1], W, 7.0), m.render(seq, view[0], view[1], W, 0.7)
    assert abs((np.median(a) - np.median(b)) - 10.0) < 0.2
    # vue qui dépasse de la bande reçue : rien d'inventé au-delà
    edge = m.render(seq, FULL[1] - 1000.0, FULL[1] + 1000.0, W, 5.0)
    assert not np.isnan(edge[:W // 2 - 4]).any() and np.isnan(edge[W // 2 + 4:]).all()
    assert np.isnan(m.render(seq, FULL[1] + 5000.0, FULL[1] + 9000.0, W, 5.0)).all()
    assert m.render(seq + 1, view[0], view[1], W, 5.0) is None and m.bin_hz(seq + 1) is None


def test_past_is_redrawn_sharp_after_zoom():
    """Deux porteuses à 60 Hz l'une de l'autre, tracées vue entière (488 Hz par point), puis zoom sur 2 kHz.
    Sans mémoire, le passé est un pavé uniforme ; avec, les deux porteuses sont séparées."""
    f1, f2 = CENTER + 30_000.0, CENTER + 30_060.0
    x = scene(2.0, [(f1, 0.05), (f2, 0.05)])
    view = (f1 - 900.0, f1 + 1100.0)
    result = {}
    for name, memory in (("sans", None), ("avec", FineMemory(40, threaded=False))):
        c = Cascade(40, W, memory)
        history(c, x, FULL, 12, memory)
        assert c.refine(0.01) is False                            # la vue n'a pas changé : rien à retracer
        f, db = zoom_spectrum(x, FS, CENTER, view[0], view[1], W, 32768)
        seq = memory.push(x[-N:], FS, CENTER) if memory else -1
        c.add_line(view[0], view[1], f, db, FS / 32768, seq)
        assert len(np.unique(c.image[5])) <= 5                    # tout de suite : anciennes lignes étirées (réponse immédiate)
        finish(c)
        result[name] = c
    old = result["sans"].image[5]
    assert len(np.unique(old)) <= 5 and result["sans"].redrawn == 0
    c = result["avec"]
    assert c.redrawn == 12 and c.pending == c.rows
    for i in (1, 5, 12):
        old = c.image[i]
        a, b, dip = old[col(f1, view) - 2:col(f1, view) + 3].max(), old[col(f2, view) - 2:col(f2, view) + 3].max(), old[col(f1 + 30, view)]
        assert a > dip + 20 and b > dip + 20, (i, a, b, dip)
    # même teinte de fond que la ligne en direct (une ligne seule varie d'un bon décibel : on juge sur l'ensemble)
    assert abs(np.mean([np.median(c.image[i]) for i in range(1, 13)]) - np.median(c.image[0])) < 1.5 and abs(c.offset) < 4
    assert (c.image[13:] == EMPTY_DB).all()                       # lignes jamais tracées : toujours vides


def test_pan_and_zoom_out_show_what_was_out_of_view():
    """On regardait 20 kHz ; on déplace puis on élargit la vue : le passé apparaît aussi là où l'on ne regardait pas."""
    f_in, f_out = CENTER + 10_000.0, CENTER + 60_000.0
    x = scene(2.0, [(f_in, 0.05), (f_out, 0.05)])
    first = (CENTER, CENTER + 20_000.0)
    moved = (CENTER + 45_000.0, CENTER + 65_000.0)
    for memory in (None, FineMemory(40, threaded=False)):
        c = Cascade(40, W, memory)
        history(c, x, first, 10, memory, nfft=8192)
        f, db, rbw = live(x, moved[0], moved[1], 8192)
        c.add_line(moved[0], moved[1], f, db, rbw, memory.push(x[-N:], FS, CENTER) if memory else -1)
        finish(c)
        k = col(f_out, moved)
        if memory is None:
            assert (c.image[1:11] == EMPTY_DB).all()              # avant : le passé hors de la vue est noir
        else:
            assert (c.image[1:11, k - 2:k + 3].max(axis=1) > -35).all() and (c.image[1:11] > EMPTY_DB).all()
            f, db, rbw = live(x, FULL[0], FULL[1], 1024)          # puis vue entière : tout le passé, les deux porteuses
            c.add_line(FULL[0], FULL[1], f, db, rbw, memory.push(x[-N:], FS, CENTER))
            finish(c)
            for hz in (f_in, f_out):
                assert (c.image[1:12, col(hz, FULL) - 2:col(hz, FULL) + 3].max(axis=1) > -35).all()
            assert abs(np.mean([np.median(c.image[i]) for i in range(1, 12)]) - np.median(c.image[0])) < 1 and abs(c.offset) < 4


def test_tight_zoom_keeps_what_was_drawn_live():
    """Zoom plus serré que la mémoire (ici 1 Hz par point d'écran, mémoire à 7,6 Hz) : ce qui a été tracé en direct est
    plus fin et reste tel quel quand on déplace la vue ; la mémoire ne remplit que la partie découverte."""
    x = scene(1.0, [(CENTER + 30_000.0, 0.05)])
    memory = FineMemory(20, threaded=False)
    c = Cascade(20, W, memory)
    view = (CENTER + 29_800.0, CENTER + 29_800.0 + W)             # 1 Hz par point
    freqs = view[0] + np.arange(W) + 0.5
    for k in range(6):
        comb = -100.0 + 30.0 * ((np.arange(W) + k) % 4 == 0)      # motif fin, impossible à tirer de la mémoire
        c.add_line(view[0], view[1], freqs, comb, 1.0, memory.push(x[-N:], FS, CENTER))
    before = c.image.copy()
    moved = (view[0] + 100.0, view[1] + 100.0)
    c.add_line(moved[0], moved[1], freqs + 100.0, np.full(W, -100.0), 1.0, memory.push(x[-N:], FS, CENTER))
    finish(c)
    assert c.redrawn == 6
    assert np.array_equal(c.image[1:7, :W - 100], before[0:6, 100:])        # partie commune : identique, décalée de 100 points
    exposed = c.image[1:7, W - 100:]
    assert (exposed > EMPTY_DB).all() and len(np.unique(exposed[0])) > 20   # partie découverte : remplie par la mémoire
    assert np.allclose(c.live_hi[1:7], view[1]) and np.allclose(c.live_lo[1:7], moved[0])
    # on revient à une vue large : la mémoire suffit, tout est retracé depuis elle
    f, db, rbw = live(x, FULL[0], FULL[1], 1024)
    c.add_line(FULL[0], FULL[1], f, db, rbw, memory.push(x[-N:], FS, CENTER))
    finish(c)
    assert np.isnan(c.live_lo[1:8]).all() and (c.image[1:8, col(CENTER + 30_000.0, FULL)] > -40).all()


def test_zoom_out_without_memory_keeps_peaks():
    """Recalage immédiat (et seul recalage sans mémoire) : en élargissant la vue, une raie d'un seul point ne disparaît pas."""
    c = Cascade(4, W)
    view = (1000.0, 1000.0 + W)
    line = np.full(W, -100.0)
    line[301] = -20.0
    c.add_line(view[0], view[1], view[0] + np.arange(W) + 0.5, line)
    wide = (0.0, 4.0 * W)
    c.add_line(wide[0], wide[1], wide[0] + (np.arange(W) + 0.5) * 4, np.full(W, -100.0))
    k = col(1000.0 + 301.5, wide)
    assert c.image[1, k] == -20.0 and (c.image[1] == -20.0).sum() == 1
    assert (c.image[1, :col(1000.0, wide)] == EMPTY_DB).all() and (c.image[1, col(1000.0 + W, wide) + 1:] == EMPTY_DB).all()
    assert c.refine() is False


def test_lines_keep_their_own_centre_frequency():
    """Après un changement de fréquence centrale, les anciennes lignes restent placées à leurs fréquences."""
    x = scene(1.0, [(CENTER + 30_000.0, 0.05)])
    memory = FineMemory(10, threaded=False)
    c = Cascade(10, W, memory)
    history(c, x, FULL, 4, memory)
    shifted = (FULL[0] + 100_000.0, FULL[1] + 100_000.0)          # la bande reçue a glissé de 100 kHz
    y = scene(1.0, [], center=CENTER + 100_000.0)
    f, db = zoom_spectrum(y, FS, CENTER + 100_000.0, shifted[0], shifted[1], W, 1024)
    c.add_line(shifted[0], shifted[1], f, db, FS / 1024, memory.push(y[-N:], FS, CENTER + 100_000.0))
    finish(c)
    k = col(CENTER + 30_000.0, shifted)
    assert (c.image[1:5, k - 1:k + 2].max(axis=1) > -35).all()                    # la porteuse est restée à 14,130 MHz
    assert (c.image[1:5, col(FULL[1], shifted) + 2:] == EMPTY_DB).all()           # au-delà de l'ancienne bande : pas de donnée
    assert c.image[0].max() < -50


def test_slow_computer_never_blocks_or_crashes():
    """Fil d'exécution à part : si les calculs ne suivent pas, des lignes sont abandonnées (comptées) et restent
    simplement étirées ; celles en cours de calcul sont retracées dès qu'elles sont prêtes."""
    x = scene(2.5, [(CENTER + 30_000.0, 0.05), (CENTER + 30_060.0, 0.05)])
    memory = FineMemory(40)
    compute = memory._compute
    memory._compute = lambda job: (time.sleep(0.03), compute(job))[1]         # ordinateur lent : 30 ms de plus par ligne
    c = Cascade(40, W, memory)
    began = time.perf_counter()
    history(c, x, FULL, 30, memory)                               # 30 lignes d'un coup, bien plus vite que le calcul
    view = (CENTER + 29_100.0, CENTER + 31_100.0)
    f, db = zoom_spectrum(x, FS, CENTER, view[0], view[1], W, 32768)
    c.add_line(view[0], view[1], f, db, FS / 32768, memory.push(x[-N:], FS, CENTER))
    c.refine(0.01)                                                # certaines lignes ne sont pas prêtes : mises en attente
    finish(c)
    assert memory.error is None and not memory._waiting
    ready = [int(s) for s in c.seq[:31] if memory.state(int(s)) == "ready"]
    assert memory.dropped + len(ready) == 31 and memory.dropped >= 5 and len(ready) >= 3 and c.redrawn >= len(ready) - 1
    newest = int(np.flatnonzero(c.seq == ready[1])[0]) if c.seq[0] == ready[0] else int(np.flatnonzero(c.seq == ready[0])[0])
    line = c.image[newest]
    assert line[col(CENTER + 30_000.0, view) - 2:col(CENTER + 30_000.0, view) + 3].max() > line[col(CENTER + 30_030.0, view)] + 20
    memory.close()
    seq = memory.push(x[-N:], FS, CENTER)                         # après fermeture : sans effet, sans erreur
    assert memory.state(seq) == "gone" and memory.render(seq, view[0], view[1], W, 5.0) is None
    assert time.perf_counter() - began < 20


def test_rate_change_and_short_blocks():
    memory = FineMemory(6, threaded=False)
    x = scene(0.5, [(CENTER + 30_000.0, 0.05)])
    a = memory.push(x[-N:], FS, CENTER)
    b = memory.push(x[:100], FS, CENTER)                          # pas assez d'échantillons : ligne vide
    assert memory.state(a) == "ready" and memory.state(b) == "gone"
    c = memory.push(np.zeros(memory_bins(48_000.0), dtype=np.complex64), 48_000.0, CENTER)     # autre débit : mémoire refaite
    assert memory.state(a) == "gone" and memory.state(c) == "ready" and memory.n == 8192
    for _ in range(8):                                            # plus de lignes que de places : les plus anciennes sortent
        last = memory.push(np.zeros(8192, dtype=np.complex64), 48_000.0, CENTER)
    assert memory.state(c) == "gone" and memory.state(last) == "ready" and memory.state(last - 5) == "ready"
    cas = Cascade(6, W, memory)
    cas.add_line(0.0, 1.0, np.array([0.0, 1.0]), np.array([-50.0, -50.0]), None, last)
    cas.clear()
    assert cas.range is None and (cas.image == EMPTY_DB).all() and (cas.seq == -1).all()


def test_level_reference_is_full_scale_sine():
    """Même convention que le spectre en direct : une sinusoïde pleine échelle vaut 0 dB."""
    t = np.arange(N) / FS
    tone = np.exp(2j * np.pi * (FS / N * 1000) * t).astype(np.complex64)      # pile sur un point de la grande FFT
    memory = FineMemory(2, threaded=False)
    seq = memory.push(tone, FS, CENTER)
    line = memory.render(seq, CENTER + 7000.0, CENTER + 8200.0, W, 1.0)       # points bruts, sans regroupement
    assert abs(line.max() - 10 * np.log10(1.0 / (FS / N))) < 0.5              # 0 dB, ramené à 1 Hz de finesse
    assert abs(power_spectrum_db(tone, N).max()) < 0.01
