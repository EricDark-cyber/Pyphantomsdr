"""Capteurs météo en 433,92 MHz : messages fabriqués ici, bit par bit, d'après la description des formats."""
import numpy as np
import pytest

from radiolab.dsp import sensors433 as s4

FS = 1_000_000.0


# ------------------------------------------------------------------ fabrication : bits -> durées (impulsion, silence)
def b(value, n):
    return format(value & (1 << n) - 1, "0%db" % n)


def by_gap(bits, short, long, sync, times, pulse=500):
    return ([(pulse, long if c == "1" else short) for c in bits] + [(pulse, sync)]) * times


def by_width(bits, one, zero, gap=None, period=None, end=30000):
    out = [(one if c == "1" else zero, gap or period - (one if c == "1" else zero)) for c in bits]
    return out[:-1] + [(out[-1][0], end)]


def half_bits(levels, half, end=11000):
    """Suite de niveaux (un par demi-bit) -> durées."""
    runs = [(c, len(r)) for c, r in ((r[0], r) for r in levels.replace("01", "0 1").replace("10", "1 0").split())]
    if runs[0][0] == "0":
        runs = runs[1:]
    if runs[-1][0] == "1":
        runs.append(("0", 1))
    out = [(runs[i][1] * half, runs[i + 1][1] * half) for i in range(0, len(runs) - 1, 2)]
    return out[:-1] + [(out[-1][0], end)]


def octets(values):
    return "".join(b(v, 8) for v in values)


def nexus(ident=201, channel=3, t=29.4, h=30):
    return by_gap(b(ident, 8) + "10" + b(channel - 1, 2) + b(int(round(t * 10)), 12) + "1111" + b(h, 8), 1000, 2000, 4000, 12)


def rubicson(ident=126, channel=1, t=-7.1):
    head = b(ident, 8) + "10" + b(channel - 1, 2) + b(int(round(t * 10)), 12)
    crc = s4.crc8([int(head[i:i + 8], 2) for i in (0, 8, 16)] + [0xF0], 0x31, 0x6C)
    return by_gap(head + "1111" + b(crc, 8), 1000, 2000, 4000, 10)


def prologue(ident=242, channel=1, t=-7.6, h=40):
    return by_gap("0101" + b(ident, 8) + "10" + b(channel - 1, 2) + b(int(round(t * 10)), 12) + b(h, 8), 2000, 4000, 9000, 7)


def alecto(ident=77, t=12.3, h=68):
    bits = b(ident, 8)[::-1] + "0000" + b(int(round(t * 10)), 12)[::-1] + b(h % 10, 4)[::-1] + b(h // 10, 4)[::-1]
    quads = sum(int(bits[i:i + 4][::-1], 2) for i in range(0, 32, 4))
    return by_gap(bits + b(0xF - quads, 4)[::-1], 2000, 4000, 9000, 7)


def tx141th(ident=67, channel=1, t=9.3, h=73):
    data = [ident, (channel - 1) << 4 | (int(round(t * 10)) + 500) >> 8, (int(round(t * 10)) + 500) & 0xFF, h]
    bits = octets(data + [s4.digest(data, 0x31, 0xF4)])
    one = [(833, 833)] * 4 + [(417, 208) if c == "1" else (208, 417) for c in bits]
    return one * 12 + [(833, 833)]


def wh2(ident=151, t=-3.4, h=62):
    raw = 0x800 | int(round(-t * 10)) if t < 0 else int(round(t * 10))
    data = [0x40 | ident >> 4, (ident & 0xF) << 4 | raw >> 8, raw & 0xFF, h]
    return by_width("11111111" + octets(data + [s4.crc8(data)]), 500, 1500, gap=1000)


def wh1080(ident=136, t=22.9, h=41, wind=3.4, gust=5.1, rain=12.6, turn=14):
    raw, tips = int(round((t + 40) * 10)), int(round(rain / 0.3))
    data = [0xA0 | ident >> 4, (ident & 0xF) << 4 | raw >> 8, raw & 0xFF, h, int(round(wind / 0.34)), int(round(gust / 0.34)), tips >> 8, tips & 0xFF, turn]
    return by_width("11111111" + octets(data + [s4.crc8(data)]), 500, 1500, gap=1000)


def oregon_quads(ident, channel, code, body):
    q = [int(c, 16) for c in ident] + [channel, code & 0xF, code >> 4, 0] + body
    total = sum(q) & 0xFF
    return "".join(b(v, 4)[::-1] for v in [0xA] + q + [total & 0xF, total >> 4, 0, 0])


def thgr122(code=231, channel=4, t=18.7, h=45):
    v = int(round(abs(t) * 10))
    bits = oregon_quads("1D20", channel, code, [v % 10, v // 10 % 10, v // 100, 8 if t < 0 else 0, h % 10, h // 10, 0])
    bits = "1" * 16 + bits
    doubled = "".join(c + ("0" if c == "1" else "1") for c in bits)       # version 2.1 : chaque bit suivi de son contraire
    return half_bits("".join("10" if c == "1" else "01" for c in doubled), 488) * 2


def wgr800(code=90, wind=2.4, gust=4.1, turn=5):
    w, g = int(round(wind * 10)), int(round(gust * 10))
    bits = "1" * 24 + oregon_quads("1984", 1, code, [turn, 0, 0, g % 10, g // 10 % 10, g // 100, w % 10, w // 10 % 10, w // 100])
    return half_bits("".join("10" if c == "1" else "01" for c in bits), 488)


def hideki(code=12, channel=1, t=18.9, h=56):
    v = int(round(abs(t) * 10))
    data = [(channel << 5) | code, 0xCE, 0x5E, (v // 10 % 10) << 4 | v % 10, 0x40 | (0x80 if t >= 0 else 0) | v // 100, (h // 10) << 4 | h % 10, 0xFF]
    x = 0
    for value in data:
        x ^= value
    data.append(x)
    turned = [int(b(value, 8)[::-1], 2) for value in data]
    raw = [int("11111001", 2)] + turned + [s4.crc8(turned, 0x07)]
    bits = "".join(b(value, 8) + str(b(value, 8).count("1") % 2) for value in raw)
    level, out = "1", ""
    for c in bits:                                            # « 1 » : pas de transition au milieu du bit ; « 0 » : une transition
        out += level * 2 if c == "1" else level + ("0" if level == "1" else "1")
        level = "0" if out[-1] == "1" else "1"
    return half_bits(out, 520) * 2


CASES = [
    (nexus, {}, {"model": "Nexus", "id": 201, "channel": 3, "battery_ok": True, "temperature": 29.4, "humidity": 30}),
    (nexus, {"t": -12.5}, {"model": "Nexus", "temperature": -12.5}),
    (rubicson, {}, {"model": "Rubicson", "id": 126, "temperature": -7.1}),
    (prologue, {}, {"model": "Prologue", "id": 242, "channel": 1, "temperature": -7.6, "humidity": 40}),
    (alecto, {}, {"model": "Alecto", "id": 77, "temperature": 12.3, "humidity": 68}),
    (tx141th, {}, {"model": "LaCrosse TX141TH", "id": 67, "channel": 1, "temperature": 9.3, "humidity": 73}),
    (wh2, {}, {"model": "Fine Offset", "id": 151, "temperature": -3.4, "humidity": 62}),
    (wh1080, {}, {"model": "Station WH1080", "id": 136, "temperature": 22.9, "humidity": 41, "wind": 3.4, "gust": 5.1, "rain": 12.6, "direction": 315.0}),
    (thgr122, {}, {"model": "Oregon THGR122N", "id": 231, "channel": 3, "temperature": 18.7, "humidity": 45}),
    (thgr122, {"t": -4.2}, {"model": "Oregon THGR122N", "temperature": -4.2}),
    (wgr800, {}, {"model": "Oregon WGR800", "id": 90, "wind": 2.4, "gust": 4.1, "direction": 112.5}),
    (hideki, {}, {"model": "Hideki", "id": 12, "channel": 1, "temperature": 18.9, "humidity": 56}),
]


def matches(found, want):
    return all(found.get(k) == (pytest.approx(v) if isinstance(v, float) else v) for k, v in want.items())


@pytest.mark.parametrize("make,args,want", CASES, ids=lambda v: getattr(v, "__name__", None))
def test_formats(make, args, want):
    pulses = [(float(w), float(g)) for w, g in make(**args)]
    found = s4.read_pulses(pulses)
    assert len(found) == 1 and matches(found[0], want), found
    # un défaut de 8 % sur les durées (émetteurs bon marché, pile froide) ne gêne pas
    for scale in (0.92, 1.08):
        assert s4.read_pulses([(w * scale, g * scale) for w, g in pulses]) == found


@pytest.mark.parametrize("make", [rubicson, alecto, tx141th, wh2, wh1080, thgr122, wgr800, hideki], ids=lambda f: f.__name__)
def test_damaged_message_is_never_shown(make):
    """Un seul bit faux, le même dans toutes les répétitions : la somme de contrôle le voit."""
    good = s4.read_pulses([(float(w), float(g)) for w, g in make()])
    assert good
    if make in (rubicson, alecto):
        short, long = (1000, 2000) if make is rubicson else (2000, 4000)
        for at in range(36):
            pulses = [(w, (long + short - g) if i % 37 == at else g) for i, (w, g) in enumerate(make())]
            for m in s4.read_pulses(pulses):                  # il peut rester un modèle sans contrôle, jamais le même
                assert m["model"] not in (good[0]["model"],), (at, m)
    elif make in (wh2, wh1080):
        for at in range(8, len(make())):
            pulses = [((2000 - w) if i == at else w, g) for i, (w, g) in enumerate(make())]
            assert s4.read_pulses(pulses) == [], at


def signal(scenes, seconds, noise=0.02, seed=1, center=433.5e6):
    """[(début s, durées, décalage par rapport à 433,92 MHz, amplitude)] -> signal I/Q."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    z = noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    for start, pulses, offset, level in scenes:
        at = np.cumsum([0.0] + [v for p in pulses for v in p]) * 1e-6 + start
        gate = np.zeros(n)
        for i in range(0, len(at) - 1, 2):
            gate[int(at[i] * FS):int(at[i + 1] * FS)] = level
        z += gate * np.exp(2j * np.pi * (s4.CENTER_HZ - center + offset) / FS * np.arange(n))
    return z.astype(np.complex64)


def listen(z, center=433.5e6, size=30_011):
    lines = []
    listener = s4.SensorListener(FS, center, lines.append)
    for i in range(0, len(z), size):
        listener.process_iq(z[i:i + size])
    return listener, "".join(lines)


def test_listening_to_the_whole_band():
    """Deux capteurs en même temps sur des fréquences voisines, un troisième plus tard, faible et décalé."""
    z = signal([(0.3, nexus(), 12e3, 0.3), (0.5, thgr122(), -60e3, 0.1), (2.5, wh2(), 90e3, 0.08), (6.0, nexus(t=29.5), 12e3, 0.3)], 7.0)
    listener, text = listen(z)
    assert text.count("\n") == 3 and listener.count == 3 and len(listener.sensors) == 3, text
    assert "Nexus n° 201, canal 3 : 29,5 °C, 30 % d'humidité" in text                      # montré à sa deuxième émission
    assert "Oregon THGR122N n° 231, canal 3 : 18,7 °C, 45 % d'humidité" in text
    assert "Fine Offset n° 151 : -3,4 °C, 62 % d'humidité" in text
    where = {m["model"]: m["offset_hz"] for m in listener.messages}
    assert abs(where["Nexus"] - 12e3) < 2e3 and abs(where["Oregon THGR122N"] + 60e3) < 2e3 and abs(where["Fine Offset"] - 90e3) < 2e3
    assert listener.status() == "3 capteur(s), 3 mesure(s)" and listener.sensors[("Nexus", 201, 3)]["received"] == 2


def test_busy_band():
    """En ville, il y a toujours quelqu'un qui émet : la bande n'est jamais silencieuse, et chaque capteur est lu quand même."""
    remote = [(350, 1050) if c == "0" else (1050, 350) for c in b(0x5A3C71, 24)] + [(350, 10850)]
    others = [(0.15 + 0.5 * k, remote * 11, (-150e3, 130e3)[k % 2], 0.4) for k in range(13)]
    sent = [(0.4, wh2(1, 5.0, 50), -60e3, 0.2), (0.9, wh2(2, 6.0, 51), 20e3, 0.1), (1.4, thgr122(), 60e3, 0.15), (2.1, tx141th(), -30e3, 0.1),
            (2.9, rubicson(), 10e3, 0.1), (3.4, wh1080(), -60e3, 0.2), (4.1, hideki(), 40e3, 0.2), (4.8, wgr800(), 0.0, 0.1)]
    listener = s4.SensorListener(FS, 433.5e6)
    longest, read = [0.0], listener._read

    def spy(burst):
        longest[0] = max(longest[0], (burst.last - burst.first) * listener.span)
        read(burst)
    listener._read = spy
    z = signal(others + sent, 6.5)
    for i in range(0, len(z), 30_011):
        listener.process_iq(z[i:i + 30_011])
    assert len(listener.sensors) == len(sent), [s4.format_sensor(m) for m in listener.sensors.values()]
    assert longest[0] < 1.5                                       # aucune émission n'est allongée par ses voisines


def test_whole_band_rising_is_not_an_emission():
    """Parasite ou gain changé : toute la bande monte de 12 dB pendant 4 s.  Autrefois, chaque tranche était lue comme une émission
    (des secondes de calcul, du signal perdu).  Les capteurs sont lus avant, et de nouveau après."""
    z = signal([(0.3, wh2(1, 5.0, 50), 20e3, 0.2), (6.0, wh2(2, 6.0, 51), -40e3, 0.2)], 7.5)
    g, i, j = np.random.default_rng(4), int(1.2 * FS), int(5.2 * FS)
    z[i:j] += 0.08 * (g.standard_normal(j - i) + 1j * g.standard_normal(j - i)) / np.sqrt(2)
    listener = s4.SensorListener(FS, 433.5e6)
    tries, decode = [], listener._decode
    listener._decode = lambda burst: (tries.append(listener.now), decode(burst))
    for k in range(0, len(z), 30_011):
        listener.process_iq(z[k:k + 30_011].astype(np.complex64))
    assert sorted(m["id"] for m in listener.messages) == [1, 2] and len(tries) <= 6, tries


def test_reading_never_starves_the_rest_of_the_program():
    """Écoute réelle : quand le temps de calcul accordé est épuisé, les émissions sont laissées de côté, et c'est dit."""
    listener = s4.SensorListener(FS, 433.5e6)
    listener._queue, listener.credit = object(), -1.0                    # comme dans un fil à part, crédit épuisé
    z = signal([(0.3, wh2(), 20e3, 0.2), (4.2, wh2(3, 8.0, 60), 20e3, 0.2)], 5.0)
    for k in range(0, len(z), 30_011):
        listener.process_iq(z[k:k + 30_011].astype(np.complex64))
    assert [m["id"] for m in listener.messages] == [3] and listener.unread == 1       # le crédit revient avec le temps
    assert "1 émission(s) laissée(s) de côté" in listener.status()


def test_noise_is_given_up_quickly():
    """Des impulsions au hasard, plus serrées que celles de tout capteur : aucune lecture n'est tentée."""
    g = np.random.default_rng(5)
    pulses = [(float(w), float(p)) for w, p in zip(g.uniform(70, 300, 6000), g.uniform(100, 300, 6000))]
    assert s4.read_pulses(pulses) == [] and len(s4.by_gap(pulses, 1000, 2000)) < 6000
    assert s4.read_pulses([(200.0, 100.0)] * 23) == []


@pytest.mark.parametrize("fs, center", [(312_500.0, 433.88e6), (625_000.0, 433.82e6), (1_250_000.0, 433.5e6), (2_500_000.0, 433.2e6)])
def test_every_received_width(fs, center):
    """Débit bas : aucun filtre d'entrée, les fréquences sont décalées ; débit haut : filtre et décimation.  Même mesure, même fréquence."""
    t = np.arange(int(1.6 * fs)) / fs
    x, at = np.zeros(len(t)), 0.3
    for width, gap in wh2():
        x[int(at * fs):int((at + width * 1e-6) * fs)] = 0.2
        at += (width + gap) * 1e-6
    z = x * np.exp(2j * np.pi * (433.92e6 + 25e3 - center) * t) + 0.01 * np.random.default_rng(6).standard_normal((len(t), 2)).view(complex)[:, 0]
    listener = s4.SensorListener(fs, center)
    for k in range(0, len(z), 16_384):
        listener.process_iq(z[k:k + 16_384].astype(np.complex64))
    assert [m["id"] for m in listener.messages] == [151] and abs(listener.messages[0]["offset_hz"] - 25e3) < 2e3, listener.status()


def heard(listener, at, model="Nexus", ident=165, channel=2, unsure=True, **values):
    """Fait comme si une émission venait d'être lue à l'instant `at`."""
    listener.now = at
    listener._found(dict({"model": model, "id": ident, "channel": channel}, **(dict(values, unsure=True) if unsure else values)), 20.0, 0.0)
    return {k: v.get("temperature") for k, v in listener.sensors.items()}


def test_model_without_checksum_waits_for_a_second_emission():
    key = ("Nexus", 165, 2)
    listener = s4.SensorListener(FS, 433.5e6)
    assert heard(listener, 10.0, temperature=7.3, humidity=25) == {} and "1 à confirmer" in listener.status()
    assert heard(listener, 10.4, temperature=7.3, humidity=25) == {}                       # répétition de la même émission
    assert heard(listener, 30.0, temperature=19.4, humidity=19) == {}                      # autre chose : toujours rien
    assert heard(listener, 67.0, temperature=7.4, humidity=25) == {key: 7.4}               # confirmé
    m = listener.sensors[key]
    assert m["received"] == 2 and list(m["gaps"]) == [57.0] and [t for _, t in m["past"]] == [7.3, 7.4]
    # un second capteur porte le même numéro (vu sur une vraie bande) : il a sa propre ligne
    assert heard(listener, 90.0, temperature=19.5, humidity=19) == {key: 7.4, key + (2,): 19.5}
    assert heard(listener, 124.0, temperature=7.4, humidity=26) == {key: 7.4, key + (2,): 19.5}
    assert "n° 165 (2), canal 2 : 19,5 °C" in s4.format_sensor(listener.sensors[key + (2,)]) and "confirmer" not in listener.status()


def test_sudden_jump_is_followed_but_a_single_odd_value_is_not():
    key = ("Fine Offset", 9, None)
    listener = s4.SensorListener(FS, 433.5e6)
    say = lambda at, t: heard(listener, at, "Fine Offset", 9, None, False, temperature=t)
    assert say(5.0, 21.0) == {key: 21.0}                                                   # somme de contrôle : montré tout de suite
    assert say(53.0, 4.0) == {key: 21.0}                                                   # sorti dehors, ou lecture fausse ?  attendre
    assert say(101.0, 3.5) == {key: 3.5}                                                   # confirmé, et l'ancien s'est tu : c'est le même
    assert say(149.0, 60.0) == {key: 3.5} and say(197.0, 3.4) == {key: 3.4} and len(listener.sensors) == 1


def test_one_emission_read_as_two_models_or_heard_twice_gives_one_line():
    """Vu sur une vraie bande : « Nexus 166 » et « Bresser 3CH 166 » pour une seule sonde, et un émetteur très fort entendu aussi à côté."""
    listener = s4.SensorListener(FS, 433.5e6)
    for at in (5.0, 62.0):
        heard(listener, at, "Nexus", 166, 1, temperature=16.1, humidity=56)
    for at in (119.0, 176.0):
        heard(listener, at, "Bresser 3CH", 166, 1, temperature=16.1, humidity=56)
    assert list(listener.sensors) == [("Nexus", 166, 1)] and not listener.waiting
    for at in (233.0, 290.0):                                                              # même numéro, autre mesure : un autre capteur
        heard(listener, at, "Bresser 3CH", 166, 1, temperature=3.0, humidity=90)
    assert len(listener.sensors) == 2
    strong = {"model": "Fine Offset", "id": 9, "channel": None, "temperature": 11.4}
    listener.now = 300.0
    listener._found(strong, 43.0, 159e3)
    listener._found(strong, 12.0, 82e3)
    m = listener.sensors[("Fine Offset", 9, None)]
    assert (m["level_db"], m["offset_hz"], m["received"]) == (43.0, 159e3, 1)


def test_temperature_and_humidity_sent_in_turn_share_one_line():
    listener = s4.SensorListener(FS, 433.5e6)
    heard(listener, 5.0, "LaCrosse TX", 65, None, False, temperature=17.2)
    heard(listener, 5.2, "LaCrosse TX", 65, None, False, humidity=48)
    assert len(listener.sensors) == 1
    m = listener.sensors[("LaCrosse TX", 65, None)]
    assert (m["temperature"], m["humidity"]) == (17.2, 48)


def test_another_frequency_keeps_the_sensors():
    old = s4.SensorListener(FS, 433.5e6)
    heard(old, 50.0, "Fine Offset", 9, None, False, temperature=21.0)
    new = s4.SensorListener(2_500_000.0, 433.9e6)
    new.carry(old)
    assert new.count == 1 and heard(new, new.now + 48.0, "Fine Offset", 9, None, False, temperature=21.1) == {("Fine Offset", 9, None): 21.1}
    new.clear()
    assert new.sensors == {} and new.count == 0 and len(old.sensors) == 1


def test_a_repeated_measure_is_written_once():
    z = signal([(0.3 + 0.35 * k, wh1080(), 0.0, 0.2) for k in range(3)], 1.6)
    listener, text = listen(z)
    assert text.count("\n") == 1 and "vent 3,4 m/s, rafales 5,1 m/s, de 315°" in text and "compteur de pluie à 12,6 mm" in text
    assert listener.sensors[("Station WH1080", 136, None)]["received"] == 1 and listener.count == 1


def test_nothing_on_noise_carrier_or_other_devices():
    rng = np.random.default_rng(4)
    n = int(6 * FS)
    noise = (0.1 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
    tone = np.exp(2j * np.pi * 0.42 * np.arange(n)) * (np.arange(n) > 2e6)
    # télécommande ordinaire : 24 bits et une synchronisation, répétés
    remote = [(350, 1050) if c == "0" else (1050, 350) for c in b(0x5A3C71, 24)] + [(350, 10850)]
    alarm = by_gap(b(0x9C31A5, 24), 1000, 2000, 9000, 10)
    for z in (noise, (noise + tone).astype(np.complex64), signal([(0.3, remote * 12, 0.0, 0.5), (3.0, alarm, 5e3, 0.5)], 5.0)):
        listener, text = listen(z)
        assert text == "" and listener.count == 0


def test_out_of_band_says_so():
    listener = s4.SensorListener(2_500_000.0, 868e6)
    listener.process_iq(np.zeros(1000, np.complex64))
    assert listener.channels == [] and "433,92 MHz n'est pas dans la bande" in listener.status()


def test_thread_and_long_carrier():
    """Une porteuse qui s'installe devient le nouveau bruit de fond : les capteurs suivants sont encore lus."""
    z = signal([(0.2, [(12e6, 1.0)], 40e3, 0.3), (7.0, wh2(), -20e3, 0.2), (7.5, wh2(3, 8.0, 60), 40e3, 0.9)], 9.0)
    listener = s4.SensorListener(FS, 433.5e6)
    listener.start()
    for i in range(0, len(z), 200_000):
        listener.feed(z[i:i + 200_000])
        listener.wait()
    listener.stop()
    assert [m["id"] for m in listener.messages] == [151, 3] and listener.dropped == listener.failed == 0
