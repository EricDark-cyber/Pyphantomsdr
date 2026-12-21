"""Compteurs (wireless M-Bus, modes T1 et C1) : démodulateur, filtre sur MON compteur, interprétation.

Tous les signaux sont fabriqués par le générateur du module, avec des compteurs FICTIFS.  Ce
générateur a été contrôlé à part avec un décodeur indépendant (rtl_wmbus) : il relit à
l'identique les trames T1, C1 format A et C1 format B produites ici.  La lecture des données en
clair a été comparée à l'analyse de wmbusmeters (mêmes valeurs pour la trame connue ci-dessous).
"""
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from radiolab import wmbus as meters
from radiolab.dsp import wmbus as w

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import make_wmbus_demo as demo                               # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "wmbus_essai_868950000Hz_IQ.wav")
FS = 2_500_000
# Trame connue : compteur d'eau chaude fictif 12345678, données en clair, index 64,123 m³
KNOWN = "284482497856341201067A2A0000000C1323410600046D1E0ED12C4C1380050600426CBF2B023B2A00"
EVERYONE = lambda header: True                               # réservé aux essais sur signaux fabriqués


def burst(frame, mode="T1", fs=FS, snr_db=None, rng=None, lead=0.004, tail=0.004, **kw):
    chips = w.chips_t1(frame) if mode == "T1" else w.chips_c1(frame, mode[-1])
    sig = w.modulate(chips, fs, lead=lead, tail=tail, **kw)
    if snr_db is not None:                                   # bruit rapporté à la bande du canal (300 kHz)
        sigma = np.sqrt(fs / 300e3 / 10 ** (snr_db / 10) / 2)
        sig = sig + (rng.normal(size=len(sig)) + 1j * rng.normal(size=len(sig))).astype(np.complex64) * sigma
    return sig.astype(np.complex64)


def receive(sig, fs=FS, center=w.F_TC, accept=EVERYONE, block=65536):
    got = []
    d = w.WMBusDecoder(fs, center, accept, got.append)
    for i in range(0, len(sig), block):
        d.process(sig[i:i + block])
    d.flush()
    return got, d


def some_frame(rng, n=30, manufacturer="RLB"):
    return w.build_frame(manufacturer, bytes(rng.integers(0, 256, 6, dtype=np.uint8)), bytes(rng.integers(0, 256, n, dtype=np.uint8)))


# ------------------------------------------------------------- les briques
def test_crc_and_code():
    assert w.crc16(b"123456789") == 0xC2B7                   # valeur de contrôle publiée pour le CRC EN 13757
    assert len(set(w.CODE_3OF6)) == 16 and all(bin(c).count("1") == 3 and c < 64 for c in w.CODE_3OF6)
    chips = "".join(str(int(c)) for c in w.encode_3of6(b"\x19\x44"))
    assert chips == "001101" "100101" "011100" "011100"      # 1, 9, 4, 4
    assert w.manufacturer_code("SAP") == bytes.fromhex("304C") and meters.manufacturer_letters(bytes.fromhex("1944304C")) == "SAP"


def test_frame_formats():
    for L, total in ((0, 3), (9, 12), (10, 15), (25, 30), (26, 33), (41, 48), (42, 51), (255, 290)):
        assert w.length_a(L) == total
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        w.add_crc_b(some_frame(rng, 245))                    # le format B ne peut pas porter autant d'octets
    for n in (1, 15, 16, 17, 100, 115, 116, 117, 200, 242):
        frame = some_frame(rng, n)
        a, b = w.add_crc_a(frame), w.add_crc_b(frame)
        assert len(a) == w.length_a(frame[0]) and len(b) == b[0] + 1
        assert w.strip_crc_a(a) == (frame, True) and w.strip_crc_b(b) == (frame, True)
        for raw, strip in ((a, w.strip_crc_a), (b, w.strip_crc_b)):
            damaged = bytearray(raw)
            damaged[len(raw) // 2] ^= 0x10
            assert strip(bytes(damaged))[1] is False


def test_chips_layout():
    frame = some_frame(np.random.default_rng(2), 10)
    t1 = "".join(map(str, w.chips_t1(frame)))
    assert t1.startswith("01" * 19 + "0000111101") and len(t1) == 38 + 10 + 12 * w.length_a(frame[0]) + 4
    for fmt, word in (("A", "0101010011001101"), ("B", "0101010000111101")):
        c1 = "".join(map(str, w.chips_c1(frame, fmt)))
        assert c1.startswith("01" * 16 + "0101010000111101" + word)


# -------------------------------------------------------------- réception
@pytest.mark.parametrize("fs", [2_500_000, 1_600_000, 10_000_000, 500_000])
@pytest.mark.parametrize("mode", ["T1", "C1A", "C1B"])
def test_decodes_each_mode(fs, mode):
    rng = np.random.default_rng(int(fs) % 97 + len(mode))
    frame = some_frame(rng, 40)
    got, d = receive(burst(frame, mode, fs, snr_db=14, rng=rng, offset_hz=12e3), fs)
    assert len(got) == 1 and got[0]["crc_ok"] and got[0]["frame"] == frame
    assert got[0]["mode"] == mode[:2] and got[0]["format"] == (mode[2:] or "A")
    assert abs(got[0]["offset_hz"] - 12e3) < 2500 and abs(got[0]["chip_rate"] - 100e3) < 500
    assert 30e3 < got[0]["deviation_hz"] < 60e3 and not got[0]["inverted"]
    assert d.count == 1 and d.damaged == 0 and d.others == 0


def test_sensitivity():
    """Toutes les salves sont lues à 12 dB de rapport signal/bruit (dans 300 kHz)."""
    rng = np.random.default_rng(3)
    for mode in ("T1", "C1A", "C1B"):
        ok = 0
        for _ in range(12):
            frame = some_frame(rng, 40)
            got, _ = receive(burst(frame, mode, snr_db=12, rng=rng))
            ok += any(g["crc_ok"] and g["frame"] == frame for g in got)
        assert ok == 12, (mode, ok)


def test_tolerances():
    """Décalage de fréquence, rythme des chips (T1 : jusqu'à 10 %), excursion, polarité inversée."""
    rng = np.random.default_rng(4)
    cases = [("T1", dict(offset_hz=-40e3)), ("C1A", dict(offset_hz=40e3)), ("C1B", dict(offset_hz=-25e3)),
             ("T1", dict(chip_rate=92e3)), ("T1", dict(chip_rate=109e3)), ("T1", dict(chip_rate=101.2e3)),
             ("C1A", dict(chip_rate=100.02e3)), ("T1", dict(deviation=40e3)), ("C1B", dict(deviation=80e3)),
             ("T1", dict(invert=True)), ("C1A", dict(invert=True)), ("C1B", dict(invert=True))]
    for mode, kw in cases:
        frame = some_frame(rng, 40)
        got, _ = receive(burst(frame, mode, snr_db=20, rng=rng, **kw))
        assert len(got) == 1 and got[0]["crc_ok"] and got[0]["frame"] == frame, (mode, kw)
        assert got[0]["inverted"] == bool(kw.get("invert"))
        if "chip_rate" in kw:
            assert abs(got[0]["chip_rate"] - kw["chip_rate"]) < 600


def test_c1_long_runs():
    """Mode C1 : de longues suites de chips identiques (800 de suite) ne font pas glisser l'horloge."""
    rng = np.random.default_rng(5)
    for payload in (bytes(100), b"\xff" * 100, bytes(200)):
        frame = w.build_frame("RLB", bytes(6), payload)
        for fmt in "AB":
            got, _ = receive(burst(frame, "C1" + fmt, snr_db=16, rng=rng, offset_hz=15e3))
            assert len(got) == 1 and got[0]["crc_ok"] and got[0]["frame"] == frame, (len(payload), fmt)


def test_block_size_and_back_to_back():
    """Même résultat quelle que soit la taille des blocs ; salves rapprochées, préambules longs."""
    rng = np.random.default_rng(6)
    f1, f2, f3 = some_frame(rng, 30), some_frame(rng, 50), some_frame(rng, 20)
    sig = np.concatenate([w.modulate(w.chips_t1(f1, preamble=300), FS, lead=0.004, tail=0.0006),
                          w.modulate(w.chips_c1(f2, "A", preamble=120), FS, tail=0.0006, offset_hz=20e3) * 0.3,
                          w.modulate(w.chips_t1(f3), FS, tail=0.004, offset_hz=-20e3) * 2])
    sig = (sig + (rng.normal(size=len(sig)) + 1j * rng.normal(size=len(sig))) * 0.01).astype(np.complex64)
    for block in (700, 4096, 65536, len(sig)):
        got, _ = receive(sig, block=block)
        assert [g["frame"] for g in got] == [f1, f2, f3] and all(g["crc_ok"] for g in got), block


def test_noise_and_carrier_give_nothing():
    rng = np.random.default_rng(7)
    d = w.WMBusDecoder(FS, w.F_TC, EVERYONE)
    for _ in range(60):                                      # 1,6 s de bruit
        d.process((rng.normal(size=65536) + 1j * rng.normal(size=65536)).astype(np.complex64) * 0.05)
    tone = np.exp(2j * np.pi * 30e3 * np.arange(FS // 2) / FS).astype(np.complex64)        # porteuse fixe de 0,5 s, puis salves
    tone[:5000] = 0
    d.process(tone + (rng.normal(size=len(tone)) + 1j * rng.normal(size=len(tone))).astype(np.complex64) * 0.01)
    for k in range(3):                                       # émissions trop brèves, ou sans préambule
        junk = np.exp(2j * np.pi * np.cumsum(rng.choice([-50e3, 50e3], 30000).repeat(1)) / FS).astype(np.complex64)
        d.process(np.concatenate([np.zeros(20000, np.complex64), junk[:2000 + 9000 * k], np.zeros(20000, np.complex64)])
                  + (rng.normal(size=42000 + 9000 * k) + 1j * rng.normal(size=42000 + 9000 * k)).astype(np.complex64) * 0.01)
    d.flush()
    assert d.count == 0 and d.damaged == 0 and d.others == 0 and not d.take()


def test_receiver_not_centred():
    rng = np.random.default_rng(8)
    frame = some_frame(rng)
    sig = burst(frame, "T1", snr_db=20, rng=rng, offset_hz=325e3)           # récepteur accordé sur 868,625 MHz
    got, _ = receive(sig, center=868.625e6)
    assert len(got) == 1 and got[0]["frame"] == frame and abs(got[0]["offset_hz"]) < 3000
    with pytest.raises(ValueError):
        w.WMBusDecoder(FS, 867.5e6, EVERYONE)                # 868,95 MHz hors de la bande reçue
    with pytest.raises(ValueError):
        w.WMBusDecoder(250_000, w.F_TC, EVERYONE)            # débit insuffisant
    for fs, fs2 in ((2_500_000, 500e3), (10_000_000, 500e3), (1_600_000, 1.6e6 / 3), (2_400_000, 480e3), (750_000, 750e3), (400_000, 400e3)):
        assert w.WMBusDecoder(fs, w.F_TC, EVERYONE).fs2 == pytest.approx(fs2)
    got, _ = receive(burst(frame, "C1A", 750_000, snr_db=20, rng=rng), fs=750_000)
    assert len(got) == 1 and got[0]["frame"] == frame


def test_unexpected_error_does_not_stall(monkeypatch):
    """Une erreur imprévue sur une salve : elle est comptée « illisible », et la suivante est lue normalement."""
    rng = np.random.default_rng(12)
    f1, f2 = some_frame(rng), some_frame(rng)
    sig = np.concatenate([burst(f1, "T1"), burst(f2, "T1")])
    got = []
    d = w.PyWMBusDecoder(FS, w.F_TC, EVERYONE, got.append)
    original, calls = d._demodulate, []

    def flaky(x, i0, i1):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("panne d'essai")
        return original(x, i0, i1)

    monkeypatch.setattr(d, "_demodulate", flaky)
    for i in range(0, len(sig), 20000):
        d.process(sig[i:i + 20000])
    d.flush()
    assert [g["frame"] for g in got] == [f2] and d.unreadable == 1 and len(d.buf) < 20000


def test_threaded_decoder():
    rng = np.random.default_rng(9)
    frames = [some_frame(rng) for _ in range(4)]
    sig = np.concatenate([burst(f, m, snr_db=20, rng=rng) for f, m in zip(frames, ("T1", "C1A", "C1B", "T1"))])
    d = w.WMBusDecoder(FS, w.F_TC, EVERYONE)
    d.start()
    for i in range(0, len(sig), 32768):
        d.feed(sig[i:i + 32768])
    d.feed(np.zeros(65536, dtype=np.complex64))
    d.wait()
    d.stop()
    assert [m["frame"] for m in d.take()] == frames and d.dropped == 0


# ------------------------------------------------ le filtre : MON compteur seul
def test_other_meters_stop_at_header(monkeypatch):
    """Une trame refusée par le filtre n'est lue que jusqu'à son premier bloc : 12 octets, pas un de plus."""
    rng = np.random.default_rng(10)
    sig = np.concatenate([burst(some_frame(rng, 60), m, snr_db=25, rng=rng) for m in ("T1", "C1A", "C1B", "T1")])
    asked, seen = [], []
    for name in ("_read_t1", "_read_c1"):
        original = getattr(w.PyWMBusDecoder, name)
        monkeypatch.setattr(w.PyWMBusDecoder, name, staticmethod(lambda chips, start, n, f=original: asked.append(n) or f(chips, start, n)))
    emitted = []
    d = w.PyWMBusDecoder(FS, w.F_TC, lambda header: seen.append(len(header)) or False, emitted.append)
    d.process(sig)
    d.flush()
    assert d.others == 4 and d.count == 0 and d.damaged == 0
    assert emitted == [] and not d.take() and seen == [10, 10, 10, 10]
    assert asked and max(asked) <= 12                        # jamais plus que l'en-tête et son CRC


def test_label_and_address():
    # Correspondance inscription <-> adresse radio : exemples publiés dans la documentation de wmbusmeters
    for label, address, radio_id in (("H19CA 159196", "9c5824210c04", "2124589c"), ("C19UA 145842", "72242421d401", "21242472"),
                                     ("C15SA 007710", "deffe420cc01", "20e4ffde")):
        got, mask = meters.label_address(label)
        assert got.hex() == address and mask.hex() == "ffffffe3ff0f"
        assert meters.address_label(bytes.fromhex(address)) == label
        assert meters.Meter(label).radio_id == radio_id
    m = meters.Meter(" k24mb-004711 ")
    assert m.kind == "inscription" and m.name == "K24MB 004711" and "K24MB 004711" in m.describe()
    assert meters.Meter("1234 5678").kind == "identifiant" and meters.Meter("21a4ffde").radio_id == "21a4ffde"
    for wrong in ("", "004711", "K24MB", "K24MB 00471", "123456789", "compteur"):
        with pytest.raises(ValueError):
            meters.Meter(wrong)


def test_meter_filter():
    mine, other = meters.Meter("K24MB 004711"), meters.Meter("K24MB 004712")
    frame = w.build_frame("SAP", mine.address, b"\xA2" + bytes(14))
    assert mine.matches_header(frame[:10]) and mine.matches_frame(frame)
    assert not other.matches_header(frame[:10]) and not mine.matches_header(frame[:9])
    unknown_bits = bytearray(frame)
    unknown_bits[7] |= 0x1C                                  # bits de l'adresse dont on ignore l'usage : sans effet
    unknown_bits[9] |= 0xF0
    assert mine.matches_header(bytes(unknown_bits[:10]))
    assert meters.interpret(frame)["label"] == "K24MB 004711" and meters.frame_id(frame) == mine.radio_id
    # identifiant radio : place ordinaire (octets 4 à 7) ...
    std = w.build_frame("RLB", bytes.fromhex("785634120106"), b"\x7A" + bytes(8))
    assert meters.Meter("12345678").matches_header(std[:10]) and meters.Meter("12345678").matches_frame(std)
    assert not meters.Meter("12345679").matches_header(std[:10])
    # ... ou adresse permutée des trames Diehl PRIOS (version et type d'abord)
    swapped = w.build_frame("DME", bytes.fromhex("780779194820"), b"\xA1" + bytes(14))
    assert meters.diehl_layout(swapped) == "PRIOS" and meters.frame_id(swapped) == "20481979"
    assert meters.Meter("20481979").matches_header(swapped[:10]) and meters.Meter("20481979").matches_frame(swapped)
    # une trame Diehl ordinaire dont les octets 6 à 9 imitent mon identifiant : écartée au contrôle exact
    lookalike = w.build_frame("DME", bytes.fromhex("000079194820"), b"\x78" + bytes(8))
    assert meters.Meter("20481979").matches_header(lookalike[:10]) and not meters.Meter("20481979").matches_frame(lookalike)
    got = []
    reader = meters.MeterReader(FS, w.F_TC, meters.Meter("20481979"), live=False)
    reader.process(burst(lookalike, "T1"))
    reader.flush()
    assert reader.take() == [] and reader.others == 1 and not reader.readings and got == []
    with pytest.raises(TypeError):
        meters.MeterReader(FS, w.F_TC, None)                 # pas de lecteur sans identité de compteur


# ------------------------------------- numéro inconnu : le signal le plus fort
def scene(levels, repeats=4, noise=0.004, seed=20):
    """Les quatre compteurs fictifs de la démonstration, chacun à son amplitude (0 : absent), `repeats` fois.

    Un tour des quatre dure 25 ms : les essais raccourcissent donc la durée d'écoute (90 s en vrai).
    """
    rng = np.random.default_rng(seed)
    parts = [np.zeros(5000, dtype=np.complex64)]
    for _ in range(repeats):
        for (mode, frame, _, offset), amplitude in zip(demo.frames(), levels):
            if amplitude:
                chips = w.chips_t1(frame) if mode == "T1" else w.chips_c1(frame, mode[-1])
                parts.append(w.modulate(chips, FS, offset_hz=offset, amplitude=amplitude, tail=0.002))
    sig = np.concatenate(parts)
    return (sig + (rng.normal(size=len(sig)) + 1j * rng.normal(size=len(sig))) * noise).astype(np.complex64)


def search(sig, listen_s=0.03):
    finder = meters.MeterFinder(FS, w.F_TC, listen_s)
    for i in range(0, len(sig), 65536):
        finder.process(sig[i:i + 65536])
    finder.flush()
    return finder


def test_finder_announces_only_a_clear_winner():
    others = [meters.frame_id(f) for _, f, _, _ in demo.frames()[1:]] + [demo.NEIGHBOUR, "C19XA"]
    f = search(scene((0.5, 0.05, 0.03, 0.04)))               # mon compteur, antenne tout contre : 20 dB au-dessus des autres
    assert f.found["identity"] == demo.MINE and f.found["id"] == "416e4867" and f.found["count"] == 3
    assert f.found["margin_db"] == pytest.approx(20.0, abs=1.0) and f.found["snr_db"] > 40 and f.found["content"] == "propriétaire"
    assert demo.MINE in f.describe() and "20 dB au-dessus de tout autre" in f.describe() and f.status() == f.describe()
    assert meters.Meter(f.found["identity"]).radio_id == "416e4867"            # utilisable tel quel comme identité
    kept = repr(vars(f)) + f.status() + repr(f.decoder.take())
    assert not any(o in kept for o in others)                # des autres émetteurs, seul un niveau est resté
    assert f.other_db == pytest.approx(-26.0, abs=1.0) and f.key == demo.frames()[0][1][2:10]

    f = search(scene((0.25, 0.06, 0.12, 0.10)))              # écart de 6 dB seulement : rien n'est annoncé
    assert f.found is None and f.describe() == "" and "presque aussi fort" in f.status() and "6 dB" in f.status()
    assert demo.MINE not in f.status() and "416e4867" not in f.status() and not any(o in f.status() for o in others)
    f = search(scene((0.99, 0.0, 0.7, 0.0)))                 # tout sature : conseil de réduire le gain
    assert f.found is None and "réduire le gain" in f.status()

    f = search(scene((0.0, 0.05, 0.0, 0.0), repeats=8, noise=0.02))          # un seul émetteur, faible (un voisin lointain) : rien non plus
    assert f.found is None and "trop faible" in f.status() and len(f.levels) == 8 and not any(o in f.status() for o in others)

    f = search(scene((0.3, 0.0, 0.0, 0.0), repeats=2))       # entendu deux fois seulement : on attend
    assert f.found is None and "3 fois" in f.status()
    f.levels.append(f.levels[-1]); f.snrs.append(f.snrs[-1]); f.listen_s = 0.0     # prêt, mais sa trame entière n'est pas encore lue
    assert f.found is None and "prochaine émission" in f.status() and demo.MINE not in f.status()
    f = search(scene((0.3, 0.0, 0.0, 0.0), repeats=8))       # seul et fort, assez longtemps : annoncé, mais sans comparaison possible
    assert f.found["identity"] == demo.MINE and f.found["margin_db"] is None and "sans point de comparaison" in f.describe()

    rng = np.random.default_rng(23)
    f = search((rng.normal(size=300000) + 1j * rng.normal(size=300000)).astype(np.complex64) * 0.01)
    assert f.found is None and "aucun compteur entendu" in f.status()


def test_finder_waits_before_announcing():
    """Sans durée d'écoute, le premier compteur entendu passerait pour le plus fort : d'où 90 secondes d'attente."""
    assert meters.MeterFinder(FS, w.F_TC).listen_s == 90.0
    sig = scene((0.5, 0.05, 0.03, 0.04))
    f = search(sig, listen_s=None)                           # réglage normal, capture de 0,1 s : bien trop tôt pour conclure
    assert f.found is None and len(f.levels) == 4 and "encore 90 s d'écoute" in f.status() and demo.MINE not in f.status()
    assert 0.08 < f.elapsed < 0.12
    # un voisin entendu plusieurs fois AVANT la première émission de mon compteur, bien plus fort que lui
    first = scene((0.0, 0.05, 0.0, 0.0), repeats=5, seed=21)
    later = scene((0.5, 0.05, 0.0, 0.0), repeats=4, seed=22)
    f = search(np.concatenate([first, later]), listen_s=0.045)
    assert f.found["identity"] == demo.MINE and f.found["margin_db"] == pytest.approx(20.0, abs=1.0)
    assert f.key == demo.frames()[0][1][2:10] and demo.NEIGHBOUR not in f.describe()
    # mon compteur muet pendant toute l'écoute, un voisin seul : il faut qu'il soit très fort (30 dB) pour être proposé...
    f = search(first, listen_s=0.01)
    assert f.found is None and 26 < float(np.mean(f.snrs)) < 30 and "trop faible" in f.status() and demo.NEIGHBOUR not in f.status()
    # ... limite connue : un voisin seul ET très fort est proposé ; d'où la vérification demandée à l'utilisateur
    f = search(scene((0.0, 0.2, 0.0, 0.0), repeats=5, seed=21), listen_s=0.01)
    assert f.found["identity"] == demo.NEIGHBOUR and "sans point de comparaison" in f.describe()


def test_finder_other_kinds():
    f = search(scene((0.02, 0.02, 0.5, 0.03)))               # un compteur à identifiant ordinaire, données en clair
    assert f.found["identity"] == "12345678" and f.found["label"] == "" and f.found["content"] == "clair"
    assert "identifiant radio 12345678" in f.describe() and "données en clair" in f.describe()
    f = search(scene((0.02, 0.02, 0.03, 0.5)))               # chiffré : l'adresse reste en clair, on sait au moins qui il est
    assert f.found["identity"] == "87654321" and f.found["content"] == "chiffré" and "trames chiffrées" in f.describe()


def test_finder_reads_headers_only(monkeypatch):
    """Pendant la recherche : 12 octets au plus par salve, sauf LA trame de l'émetteur qui se détache."""
    monkeypatch.setattr(meters, "WMBusDecoder", w.PyWMBusDecoder)
    asked = []
    for name in ("_read_t1", "_read_c1"):
        original = getattr(w.PyWMBusDecoder, name)
        monkeypatch.setattr(w.PyWMBusDecoder, name, staticmethod(lambda chips, start, n, f=original: asked.append(n) or f(chips, start, n)))
    f = search(scene((0.25, 0.06, 0.12, 0.10)))              # personne ne se détache : en-têtes seulement
    assert f.found is None and f.heard == 16 and max(asked) <= 12
    asked.clear()
    f = search(scene((0.5, 0.05, 0.03, 0.04), repeats=6))
    full = w.length_a(demo.frames()[0][1][0])
    assert f.found is not None and sorted(set(asked)) == [10, 12, full] and asked.count(full) == 1
    assert f.heard == 9                                      # deux tours de quatre, puis mon compteur une troisième fois


def test_find_in_file_and_command(tmp_path, capsys):
    from radiolab.audio import WavWriter
    path = tmp_path / "contre_mon_compteur_868950000Hz_IQ.wav"
    wav = WavWriter(str(path), FS, iq=True)
    wav.write(scene((0.5, 0.05, 0.03, 0.04)))
    wav.close()
    assert meters.find_in_file(str(path), listen_s=0.03).found["identity"] == demo.MINE
    assert meters.find_in_file(str(path)).found is None      # 0,1 s d'enregistrement : pas assez pour conclure
    assert meters.main(["chercher", str(path), "--ecoute", "0.03"]) == 0
    out = capsys.readouterr().out
    assert "Émetteur le plus fort : K24MB 004711" in out and '--compteur "K24MB 004711"' in out and "12345678" not in out
    assert meters.main(["chercher", DATA, "--ecoute", "0"]) == 0             # fichier de démonstration : personne ne se détache
    out = capsys.readouterr().out
    assert "Pas encore annoncée" in out and "K24MB" not in out and "--compteur" not in out


# ------------------------------------------------------- interprétation
def test_known_clear_frame():
    frame = bytes.fromhex(KNOWN)
    assert frame == dict((f.hex().upper(), f) for _, f, _, _ in demo.frames())[KNOWN]
    info = meters.interpret(frame)
    assert info["content"] == "clair" and info["manufacturer"] == "RLB" and info["id"] == "12345678"
    assert info["type_name"].startswith("eau chaude") and info["layout"] == "ordinaire"
    assert info["index_m3"] == pytest.approx(64.123)
    texts = [r["text"] for r in info["records"]]
    assert texts == ["volume : 64.123 m³", "date : 2022-12-17 14:30", "volume (mémoire 1) : 60.58 m³",
                     "date (mémoire 1) : 2021-11-31", "débit : 0.042 m³/h"]
    assert meters.wmbusmeters_command(frame) == "wmbusmeters --format=json %s MonCompteur auto 12345678 NOKEY" % KNOWN


def test_records_variants():
    rec = meters.parse_records(bytes.fromhex("2F2F 0413 E8030000 0B3B 451200 8410 13 0A000000 0F 0102".replace(" ", "")))
    assert rec[0]["quantity"] == "volume" and rec[0]["value"] == pytest.approx(1.0) and rec[0]["plain"]
    assert rec[1]["quantity"] == "débit" and rec[1]["value"] == pytest.approx(1.245)
    assert rec[2]["quantity"] == "volume" and rec[2]["tariff"] == 1 and rec[2]["storage"] == 0
    assert rec[3]["quantity"] == "données du fabricant" and len(rec) == 4
    assert meters.parse_records(b"\x04") == [] and meters.parse_records(bytes.fromhex("0413FF")) == []    # tronqué : rien d'inventé
    short = meters.interpret(bytes.fromhex("0944824978563412"))
    assert short["content"] == "inconnu" and short["index_m3"] is None and set(short) == set(meters.interpret(bytes.fromhex(KNOWN)))
    # l'index retenu est le volume actuel, pas celui d'un tarif ou d'une mémoire
    frame = w.build_frame("RLB", bytes.fromhex("785634120107"), bytes.fromhex("78 4413 01000000 841013 02000000 0413 39300000".replace(" ", "")))
    assert meters.interpret(frame)["index_m3"] == pytest.approx(12.345)


def test_encrypted_frame_stops(monkeypatch):
    """Trame chiffrée : on le dit et on s'arrête.  Ni index, ni commande, ni appel d'un autre logiciel."""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("aucun logiciel ne doit être lancé sur une trame chiffrée"))
    rng = np.random.default_rng(11)
    cases = {"mode 5": bytes.fromhex("7A01002005") + bytes(rng.integers(0, 256, 32, dtype=np.uint8)),
             "mode 7": bytes.fromhex("72785634128249010701002007") + bytes(16),
             "liaison": bytes.fromhex("8D2001") + (1 << 29 | 77).to_bytes(4, "little") + bytes(20)}
    for name, payload in cases.items():
        frame = w.build_frame("RLB", bytes.fromhex("214365870107"), payload)
        info = meters.interpret(frame)
        assert info["content"] == "chiffré" and info["index_m3"] is None and info["records"] == [] and "arrête" in info["note"], name
        with pytest.raises(ValueError):
            meters.run_wmbusmeters("wmbusmeters", frame)
        reader = meters.MeterReader(FS, w.F_TC, meters.Meter("87654321"), program="wmbusmeters", live=False)
        reader.process(burst(frame, "C1B"))
        reader.flush()
        (reading,) = reader.take()
        assert reading["content"] == "chiffré" and reading["command"] == "" and reading["index_m3"] is None
    # liaison étendue sans chiffrement puis données en clair : lues normalement
    plain = w.build_frame("RLB", bytes.fromhex("214365870107"), bytes.fromhex("8C2001") + bytes.fromhex("7A01000000") + bytes.fromhex("0413E8030000"))
    assert meters.interpret(plain)["index_m3"] == pytest.approx(1.0)


def test_diehl_frame_is_handed_over_not_decoded():
    mine = meters.Meter("K24MB 004711")
    frame = w.build_frame("SAP", mine.address, b"\xA2" + bytes(range(14)))
    info = meters.interpret(frame)
    assert info["content"] == "propriétaire" and info["layout"] == "SAP PRIOS" and info["index_m3"] is None
    assert info["records"] == [] and "wmbusmeters" in info["note"] and info["id"] == mine.radio_id
    assert meters.wmbusmeters_command(frame, "wsl wmbusmeters").startswith("wsl wmbusmeters --format=json 1844304C")
    assert meters.wmbusmeters_command(frame).endswith(" MonCompteur izarv2 %s NOKEY" % mine.radio_id)   # Diehl -> pilote izarv2, pas auto
    for ci, layout in ((0xA1, "PRIOS"), (0xB2, "PRIOS SCR")):
        other = w.build_frame("HYD", bytes.fromhex("850712345678"), bytes((ci,)) + bytes(14))
        assert meters.diehl_layout(other) == layout and meters.frame_id(other) == "78563412"
    assert meters.diehl_layout(w.build_frame("RLB", bytes(6), b"\xA2" + bytes(14))) == ""


def test_external_interpreter(tmp_path):
    """Appel facultatif de wmbusmeters (ici remplacé par un petit programme) : l'index vient de sa réponse."""
    fake = tmp_path / "faux_wmbusmeters.py"
    fake.write_text(textwrap.dedent('''
        import json, sys
        args = sys.argv[1:]
        assert args[0] == "--format=json" and args[2:] == ["MonCompteur", "izarv2", "416e4867", "NOKEY"], args   # trame Diehl -> izarv2
        print("(avertissement sans importance)")
        print(json.dumps({"_": "telegram", "driver": "izarv2", "id": args[4], "total_m3": 64.25, "hex_len": len(args[1])}))
    '''))
    mine = meters.Meter("K24MB 004711")
    frame = w.build_frame("SAP", mine.address, b"\xA2" + bytes(range(14)))
    answer = meters.run_wmbusmeters([sys.executable, str(fake)], frame)
    assert answer["total_m3"] == 64.25 and answer["hex_len"] == 2 * len(frame)
    reader = meters.MeterReader(FS, w.F_TC, mine, program=[sys.executable, str(fake)], live=False)
    sig = burst(frame, "T1")
    reader.process(np.concatenate([sig, sig]))
    reader.flush()
    readings = reader.take()
    assert len(readings) == 2
    import time
    end = time.time() + 20
    while time.time() < end and any(r["index_m3"] is None for r in readings):
        time.sleep(0.05)
    reader.stop()
    assert [r["index_m3"] for r in readings] == [64.25, 64.25] and readings[0]["source"] == "wmbusmeters"
    assert "total_m3 = 64.25" in readings[0]["note"]
    broken = meters.MeterReader(FS, w.F_TC, mine, program=[sys.executable, "-c", "print('rien')"], live=False)
    broken.process(sig)
    broken.flush()
    (r,) = broken.take()
    end = time.time() + 20
    while time.time() < end and not r["note"].startswith("wmbusmeters"):
        time.sleep(0.05)
    broken.stop()
    assert r["index_m3"] is None and r["note"].startswith("wmbusmeters :")


def test_external_interpreter_autodetected(tmp_path, monkeypatch):
    """Champ « wmbusmeters » laissé vide : dès qu'un binaire est détecté, il est appelé
    automatiquement et la colonne Index se remplit avec sa réponse (ex. total_m3 d'un PRIOS)."""
    fake = tmp_path / "faux_wmbusmeters.py"
    fake.write_text(textwrap.dedent('''
        import json, sys
        args = sys.argv[1:]
        assert args[0] == "--format=json" and args[2:] == ["MonCompteur", "izarv2", "416e4867", "NOKEY"], args   # trame Diehl -> izarv2
        print(json.dumps({"_": "telegram", "driver": "izar", "id": "217ddf8b", "total_m3": 64.365,
                          "serial_number": "026443"}))
    '''))
    monkeypatch.setattr(meters, "find_wmbusmeters",
                        lambda program="": " ".join([sys.executable, str(fake)]))
    mine = meters.Meter("K24MB 004711")
    frame = w.build_frame("SAP", mine.address, b"\xA2" + bytes(range(14)))
    reader = meters.MeterReader(FS, w.F_TC, mine, program="", live=False)     # champ vide -> détection auto
    sig = burst(frame, "T1")
    reader.process(sig)
    reader.flush()
    (r,) = reader.take()
    assert r["content"] == "propriétaire" and r["index_m3"] is None and r["source"] == ""
    assert sys.executable in r["command"]                                     # commande affichée = binaire détecté
    end = time.time() + 20
    while time.time() < end and r["index_m3"] is None:                        # la réponse arrive après coup
        time.sleep(0.05)
    reader.stop()
    assert r["index_m3"] == pytest.approx(64.365) and r["source"] == "wmbusmeters"
    assert "total_m3 = 64.365" in r["note"] and "serial_number = 026443" in r["note"]


# ------------------------------------------- fichier de référence et outils
def test_reference_file_only_my_meter():
    frames = dict((name, f) for name, (_, f, _, _) in zip(("mine", "neighbour", "clear", "encrypted"), demo.frames()))
    readings, reader = meters.read_file(DATA, meters.Meter(demo.MINE))
    assert len(readings) == 1 and reader.others == 3
    r = readings[0]
    assert r["hex"] == frames["mine"].hex().upper() and r["label"] == demo.MINE and r["mode"] == "T1" and r["crc_ok"]
    assert r["content"] == "propriétaire" and r["index_m3"] is None and r["command"].endswith("izarv2 416e4867 NOKEY")   # trame Diehl -> pilote izarv2 forcé
    assert -14 < r["level_db"] < -10 and r["snr_db"] > 30 and abs(r["offset_hz"] - 9e3) < 2500
    everything = repr(readings) + repr(list(reader.readings)) + reader.status() + repr(reader.decoder.take())
    for name in ("neighbour", "clear", "encrypted"):         # rien des autres émetteurs n'est gardé
        assert frames[name].hex().upper() not in everything.upper() and meters.frame_id(frames[name]) not in everything
    assert demo.NEIGHBOUR not in everything
    clear, reader = meters.read_file(DATA, meters.Meter("12345678"))
    assert len(clear) == 1 and clear[0]["index_m3"] == pytest.approx(64.123) and clear[0]["source"] == "RadioLab"
    assert clear[0]["mode"] == "C1" and clear[0]["format"] == "A" and reader.others == 3
    locked, reader = meters.read_file(DATA, meters.Meter("87654321"))
    assert len(locked) == 1 and locked[0]["content"] == "chiffré" and locked[0]["command"] == ""
    nobody, reader = meters.read_file(DATA, meters.Meter("00000001"))
    assert nobody == [] and reader.others == 4 and reader.decoder.count == 0
    assert "vérifier" not in reader.status()
    reader.decoder.others = 20                               # beaucoup d'émetteurs, jamais le mien : un conseil s'affiche
    assert "vérifier l'inscription" in reader.status()


def test_damaged_frame_of_my_meter():
    """Une trame de mon compteur abîmée en route : signalée, mais rien n'en est tiré."""
    mine = meters.Meter("K24MB 004711")
    frame = w.build_frame("SAP", mine.address, b"\xA2" + bytes(range(40)))
    chips = w.chips_t1(frame)
    chips[48 + 12 * 20:48 + 12 * 20 + 30] ^= 1               # 30 chips faux, après le premier bloc
    reader = meters.MeterReader(FS, w.F_TC, mine, live=False)
    reader.process(w.modulate(chips, FS, lead=0.004, tail=0.004))
    reader.flush()
    (r,) = reader.take()
    assert not r["crc_ok"] and r["content"] == "abîmée" and r["hex"] == "" and r["command"] == "" and r["index_m3"] is None
    assert "abîmée" in reader.status()


def test_resampler():
    for fs_in in (2_500_000, 10_000_000, 2_400_000):
        x = np.exp(2j * np.pi * 123e3 * np.arange(fs_in // 25) / fs_in).astype(np.complex64)
        whole = meters.Resampler(fs_in, 1_600_000).process(x)
        r = meters.Resampler(fs_in, 1_600_000)
        parts = np.concatenate([r.process(x[i:i + 7777]) for i in range(0, len(x), 7777)])
        assert len(whole) == len(parts) == len(x) * 16 // (fs_in // 100_000) and np.allclose(whole, parts)
        core = whole[2000:-2000]
        ref = np.exp(2j * np.pi * 123e3 * np.arange(len(core)) / 1.6e6)
        assert abs(abs(np.vdot(ref, core)) / len(core) - 1) < 0.01                 # niveau conservé
        out_of_band = np.exp(2j * np.pi * 950e3 * np.arange(fs_in // 50) / fs_in).astype(np.complex64)
        assert np.abs(meters.Resampler(fs_in, 1_600_000).process(out_of_band)[2000:-2000]).max() < 0.004   # repli éteint (-48 dB)


def test_convert_to_rtlsdr_format(tmp_path):
    """Conversion vers le format de rtl_sdr (1,6 MS/s, 8 bits) : les trames y sont toujours lisibles."""
    out = tmp_path / "essai.cu8"
    text = meters.to_rtlsdr(DATA, str(out))
    raw = np.fromfile(str(out), dtype=np.uint8)
    n_in = (os.path.getsize(DATA) - 44) // 4
    assert "1,6 MS/s" in text and abs(len(raw) // 2 - n_in * 16 // 25) <= 1
    assert raw.max() > 240 and raw.min() < 15 and abs(float(raw.mean()) - 127.5) < 1.0     # les 8 bits sont bien remplis
    iq = ((raw.astype(np.float32) - 127.5) / 127.5).view(np.complex64)
    got, _ = receive(iq, fs=1_600_000)                       # signaux fabriqués : tout lire est permis ici
    assert [g["frame"] for g in got] == [f for _, f, _, _ in demo.frames()] and all(g["crc_ok"] for g in got)
    shifted = tmp_path / "decale_868625000Hz_IQ.wav"         # même capture, récepteur accordé 325 kHz plus bas
    from radiolab.audio import WavWriter
    sig = demo.capture(1)
    wav = WavWriter(str(shifted), FS, iq=True)
    wav.write((sig * np.exp(2j * np.pi * 325e3 * np.arange(len(sig)) / FS)).astype(np.complex64))
    wav.close()
    meters.to_rtlsdr(str(shifted), str(out))
    raw = np.fromfile(str(out), dtype=np.uint8)
    got, _ = receive(((raw.astype(np.float32) - 127.5) / 127.5).view(np.complex64), fs=1_600_000)
    assert len(got) == 4 and all(g["crc_ok"] and abs(g["offset_hz"]) < 20e3 for g in got)
    readings, reader = meters.read_file(str(shifted), meters.Meter(demo.MINE))       # et lecture directe, centre lu dans le nom
    assert len(readings) == 1 and reader.others == 3
    far = tmp_path / "loin_867000000Hz_IQ.wav"
    os.replace(str(shifted), str(far))
    with pytest.raises(ValueError):
        meters.to_rtlsdr(str(far), str(out))


def test_command_line(capsys, tmp_path):
    frames = [f.hex().upper() for _, f, _, _ in demo.frames()]
    assert meters.main(["identifiant", "K24MB 004711"]) == 0
    out = capsys.readouterr().out
    assert "416e4867" in out and "67 48 6E 41 B4 05" in out
    assert meters.main(["lire", DATA, "--compteur", "K24MB 004711"]) == 0
    out = capsys.readouterr().out
    assert frames[0] in out and "1 trame(s) de mon compteur ; 3 d'autres émetteurs ignorée(s)" in out
    assert not any(f in out for f in frames[1:]) and "12345678" not in out and "87654321" not in out
    assert meters.main(["lire", DATA, "--compteur", "12345678"]) == 0
    assert "index 64.123 m³ (RadioLab)" in capsys.readouterr().out
    assert meters.main(["lire", DATA, "--compteur", "pas un compteur"]) == 2
    assert meters.main(["convertir", DATA, str(tmp_path / "x.cu8")]) == 0 and os.path.getsize(str(tmp_path / "x.cu8")) > 80000
    with pytest.raises(SystemExit):
        meters.main(["lire", DATA])                          # l'identité du compteur est obligatoire


def test_radio_feeds_the_meter_reader():
    """Dans la radio : le lecteur reçoit les blocs I/Q par une prise à part, à côté de l'ADS-B."""
    import time
    from radiolab.radio import Radio
    from radiolab.sources.iqfile import IQFileSource
    radio = Radio()
    radio.set_source(IQFileSource(DATA, loop=False, realtime=True))
    assert radio.center_hz == 868_950_000.0 and radio.sample_rate == FS
    reader = meters.MeterReader(radio.sample_rate, radio.center_hz, meters.Meter(demo.MINE))
    seen = []
    radio.iq_tap = lambda block: seen.append(len(block))     # la prise de l'ADS-B reste servie
    radio.iq_taps.append(reader.feed)
    reader.start()
    radio.start()
    total, end = (os.path.getsize(DATA) - 44) // 4, time.time() + 20
    while sum(seen) < total and time.time() < end:           # le fichier dure 27 ms ; on laisse le temps à une machine lente
        time.sleep(0.05)
    radio.stop()
    reader.decoder.wait()
    reader.stop()
    reader.flush()
    radio.close()
    readings = reader.take()
    assert sum(seen) == total and radio.error is None
    assert len(readings) == 1 and readings[0]["label"] == demo.MINE and reader.others == 3
    assert len(readings[0]["time"]) == 8 and readings[0]["time"][2] == ":"       # heure de réception
