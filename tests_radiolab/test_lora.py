"""LoRa : symboles relevés sur de vrais émetteurs, sensibilité, dérives, charge de calcul, bruit."""
import time

import numpy as np
import pytest

from radiolab.dsp import lora
from radiolab.dsp.receiver import Receiver

# Symboles tels qu'ils ont été REÇUS (et non calculés par notre émetteur d'essai) :
#  - puce Microchip RN2483, trace d'exemple de gr-lora (Pieter Robyns, CC0) ;
#  - émetteur du banc de l'EPFL, jeu LoRaIQ (J. Tapparel, CC BY 4.0, zenodo.org/records/17708397) ;
#  - émetteur logiciel gr-lora_sdr (livethisdream/sdr-flex, CC0).
REAL = [
    (bytes.fromhex("deadbeef"), 4, [29, 1, 97, 125, 37, 109, 1, 97, 119, 51, 20, 1, 22, 82, 37, 58, 2, 48, 12, 126, 120, 100, 110, 58]),
    (b"0000967", 1, [109, 9, 125, 13, 25, 97, 1, 5, 2, 125, 75, 86, 57, 84, 57, 43, 84, 127, 53, 71, 109, 28, 94]),
    (b"sdrflex lora fixture", 1, [89, 49, 97, 1, 105, 17, 97, 73, 16, 52, 40, 86, 27, 122, 33, 125, 85, 122, 71, 27, 46, 52, 59, 102, 30, 77,
                                  59, 5, 53, 20, 1, 87, 54, 111, 100, 55, 41, 100, 2, 0, 0, 33, 16]),
]


def listen(x, fs, block=4096, **kw):
    d = lora.LoRaDecoder(fs, **kw)
    out = []
    for i in range(0, len(x), block):
        out += d.process(x[i:i + block])
    out += d.flush()
    return d, out


def received(wave, fs, bandwidth, snr_db, seed=0, offset_hz=0.0, lead=5000, tail=9000):
    """La trame dans du bruit, avec un écart de fréquence ; `snr_db` : dans la bande du canal."""
    rng = np.random.default_rng(seed)
    n = lead + len(wave) + tail
    x = np.zeros(n, dtype=complex)
    x[lead:lead + len(wave)] = wave * np.exp(2j * np.pi * offset_hz / fs * np.arange(len(wave)))
    s = np.sqrt(fs / bandwidth / 10 ** (snr_db / 10) / 2)
    return (0.01 * (x + s * (rng.standard_normal(n) + 1j * rng.standard_normal(n)))).astype(np.complex64)


@pytest.mark.parametrize("payload,cr,symbols", REAL)
def test_symbols_received_from_real_transmitters(payload, cr, symbols):
    """Le décodeur lit ce que de vrais émetteurs envoient, et notre émetteur d'essai produit les mêmes symboles
    (sauf le remplissage du dernier bloc, que chaque puce fait à sa façon)."""
    x = received(lora.modulate_symbols(symbols, 250e3, 125000, 7, sync_word=0x34), 250e3, 125000, 10.0, offset_hz=-3000.0)
    d, out = listen(x, 250e3)
    assert [e["payload"] for e in d.events] == [payload] and len(out) == 1
    e = d.events[0]
    assert e["crc_ok"] is True and e["cr"] == cr and e["corrected"] == 0 and e["sync_word"] == 0x34 and abs(e["offset_hz"] + 3000.0) < 60
    ours = lora.lora_symbols(payload, 7, cr)
    sure = 8 + (len(symbols) - 8) // (4 + cr) * (4 + cr) - (4 + cr)
    assert len(ours) == len(symbols) and ours[:sure] == symbols[:sure]


def test_codes():
    assert lora.crc16_lora(b"123456789") == 0x31C3
    assert lora._whitening()[:9] == (0xFF, 0xFE, 0xFC, 0xF8, 0xF0, 0xE1, 0xC2, 0x85, 0x0B) and len(set(lora._whitening())) == 255
    for cr in (1, 2, 3, 4):                                   # distance entre mots : 2, 2, 3, 4
        book = [lora._codeword(v, cr) for v in range(16)]
        gap = min(sum(a != b for a, b in zip(p, q)) for i, p in enumerate(book) for q in book[:i])
        assert gap == {1: 2, 2: 2, 3: 3, 4: 4}[cr]


@pytest.mark.parametrize("sf", range(7, 13))
@pytest.mark.parametrize("cr", (1, 2, 3, 4))
def test_all_supported_configurations(sf, cr):
    payload = b"LoRa test"
    x = received(lora.encode_lora_packet(payload, spreading_factor=sf, cr=cr, has_crc=True), 125e3, 125000, 0.0, seed=sf)
    d, _ = listen(x, 125e3, spreading_factor=sf)
    assert [(e["payload"], e["crc_ok"], e["cr"]) for e in d.events] == [(payload, True, cr)]


def test_below_the_noise_with_crystal_errors():
    """SF8 / 62,5 kHz, 9 dB SOUS le bruit, avec 5 ppm d'écart (fréquence et horloge ensemble) : au moins 8 trames sur 10."""
    fs, good = 312500.0, 0
    for seed in range(10):
        ppm = 5.0 if seed % 2 else -5.0
        want = bytes(np.random.default_rng(seed).integers(0, 256, 41, dtype=np.uint8))
        w = lora.encode_lora_packet(want, fs * (1 + ppm * 1e-6), 62500, 8, 8, True, 32)
        d, _ = listen(received(w, fs, 62500, -9.0, seed, ppm * 869.618), fs, bandwidth=62500, spreading_factor=8)
        assert all(e["payload"] == want for e in d.events)
        good += len(d.events)
    assert good >= 8


@pytest.mark.parametrize("ppm", (-10.0, 10.0))
def test_longest_packet_follows_the_transmitter_clock(ppm):
    """255 octets (2,2 s) à 10 ppm : l'horloge glisse de plus d'un chip ; le décodeur doit la suivre."""
    fs, want = 312500.0, bytes(range(255))
    w = lora.encode_lora_packet(want, fs * (1 + ppm * 1e-6), 62500, 8, 8, True, 32)
    d, _ = listen(received(w, fs, 62500, 5.0, 1, ppm * 869.618), fs, bandwidth=62500, spreading_factor=8)
    assert [e["payload"] for e in d.events] == [want]


def test_block_size_does_not_matter():
    w = lora.encode_lora_packet(b"chunk test", fs=250e3, has_crc=True)
    x = np.concatenate([received(w, 250e3, 125000, 6.0, s) for s in range(3)])
    ref = [m for m in listen(x, 250e3)[1]]
    assert len(ref) == 3
    for block in (97, 997, 65536, len(x)):
        assert listen(x, 250e3, block)[1] == ref, block


@pytest.mark.parametrize("rate", (2.5e6, 10e6))
def test_through_the_receiver(rate):
    """Chaîne complète ; à 10 MS/s le débit du canal n'est pas un multiple de la bande (303,03 kHz)."""
    w = lora.encode_lora_packet(b"rx test", fs=rate, has_crc=True)
    x = received(w, rate, 125000, 5.0, offset_hz=200e3, lead=int(0.02 * rate), tail=int(0.1 * rate))
    rx = Receiver(rate)
    rx.set_mode("LORA")
    rx.set_offset(200e3)
    for i in range(0, len(x), 65536):
        rx.process(x[i:i + 65536])
    assert [e["payload"] for e in rx.digi.events] == [b"rx test"] and "rx test" in "".join(rx.digi_text)


def test_damaged_packets_are_counted_not_shown():
    w = lora.encode_lora_packet(b"damaged packet", has_crc=True, cr=1).copy()
    w[24 * 128:36 * 128] = 0
    d, out = listen(received(w, 125e3, 125000, 10.0), 125e3)
    assert out == [] and d.events == [] and d.damaged == 1 and "1 abîmée" in d.status()
    w = lora.encode_lora_packet(b"no crc", has_crc=False)          # sans CRC : affiché seulement si tout est net, et signalé
    d, out = listen(received(w, 125e3, 125000, 10.0), 125e3)
    assert [e["crc_ok"] for e in d.events] == [None] and "(sans CRC)" in out[0]
    assert listen(received(w, 125e3, 125000, 10.0), 125e3, meshcore=True)[1] == []


def test_nothing_on_noise_carrier_and_pulses_and_light_load():
    """Aucun message, et une charge très inférieure au temps réel : l'ancienne version relisait à chaque symbole les 4
    dernières secondes (83 % d'un cœur sur du bruit, 123 % avec une porteuse)."""
    fs, rng = 312500.0, np.random.default_rng(44)
    n = int(12 * fs)
    noise = 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    pulses = noise.copy()
    pulses[rng.integers(0, n, 3000)] += 5.0
    for x in (noise, noise + 0.05 * np.exp(2j * np.pi * 3000.0 / fs * np.arange(n)), pulses, np.zeros(n)):
        t = time.perf_counter()
        d, out = listen(x.astype(np.complex64), fs, 8192, bandwidth=62500, spreading_factor=8)
        assert out == [] and d.damaged == 0
        assert time.perf_counter() - t < 0.35 * 12                # 2 % mesurés ; large marge pour une machine chargée
        assert len(d.buf) < 90 * d.step                           # la mémoire ne grossit pas (48 symboles gardés, purge par 32)


def test_invalid_settings():
    for kw in ({"implicit": True}, {"spreading_factor": 6}, {"spreading_factor": 13}, {"cr": 9}, {"preamble": "x"}, {"preamble": -1}):
        with pytest.raises(ValueError):
            lora.LoRaDecoder(125000, **kw)
    with pytest.raises(ValueError):
        lora.LoRaDecoder(100000)
    d = lora.LoRaDecoder(125000)
    assert d.process(None) == [] and d.process([]) == [] and d.status().startswith("LoRa : SF7, 125 kHz ; 0 trame lue")


def test_pyphantom_exposes_complex_analysis_channel():
    from pyphantom.dsp import Demodulator
    demod = Demodulator(250000, mode="LORA")
    wave = lora.encode_lora_packet(b"pyphantom", fs=250000, has_crc=True)
    audio = demod.process(np.concatenate([wave, np.zeros(2000, dtype=np.complex64)]))
    assert demod.analysis_iq is not None and demod.analysis_rate == demod.fs_demod
    assert np.all(audio == 0)
    d, _ = listen(demod.analysis_iq, demod.analysis_rate)
    assert [e["payload"] for e in d.events] == [b"pyphantom"]


@pytest.mark.parametrize("snr", (-5, 5, 20, 40))
def test_displayed_level(snr):
    """Le niveau affiché est le vrai, signal faible ou fort (il plafonnait vers 20 dB)."""
    w = lora.encode_lora_packet(bytes(range(41)), 312500.0, 62500, 8, 8, True, 32)
    d, _ = listen(received(w, 312500.0, 62500, snr, 3, 1200.0, lead=60000), 312500.0, bandwidth=62500, spreading_factor=8)
    assert len(d.events) == 1 and abs(d.events[0]["snr_db"] - snr) < 1.0


def test_level_after_digital_silence_stays_sensible():
    w = lora.encode_lora_packet(b"after zeros", 125000, has_crc=True)
    d, _ = listen(np.concatenate([np.zeros(60000, np.complex64), w, np.zeros(9000, np.complex64)]), 125e3)
    assert 10 < d.events[0]["snr_db"] < 100              # signal sans aucun bruit : grand, mais pas 289 dB


def _mix(first, second, delay, gain_db, seed=0, fs=312500.0, bandwidth=62500):
    """Deux trames sur le même canal : la seconde commence `delay` échantillons après la première."""
    rng = np.random.default_rng(seed)
    n = 6000 + max(len(first), delay + len(second)) + 20000
    x = np.zeros(n, dtype=complex)
    x[6000:6000 + len(first)] += first
    k = np.arange(len(second))
    x[6000 + delay:6000 + delay + len(second)] += 10 ** (gain_db / 20) * second * np.exp(2j * np.pi * (700.0 / fs * k + 0.3))
    s = np.sqrt(fs / bandwidth / 10 ** (10 / 10) / 2)          # la première est à 10 dB au-dessus du bruit
    return (0.01 * (x + s * (rng.standard_normal(n) + 1j * rng.standard_normal(n)))).astype(np.complex64)


def test_two_frames_at_the_same_time_are_both_read():
    """Deux relais qui émettent en même temps : la trame la plus forte est lue, effacée du signal, puis l'autre est lue
    à son tour — qu'elle ait commencé avant ou après, et rien de faux ne sort."""
    fs = 312500.0
    one = lora.encode_lora_packet(bytes(range(60)), fs, 62500, 8, 8, True, 32)
    two = lora.encode_lora_packet(b"la seconde, plus forte", fs, 62500, 8, 8, True, 32)
    d, _ = listen(_mix(one, two, len(one) // 3, 8.0), fs, bandwidth=62500, spreading_factor=8)
    assert [e["payload"] for e in d.events] == [b"la seconde, plus forte", bytes(range(60))]
    assert d.events[0]["overlap"] is True and [f["state"] for f in d.frames] == ["lue", "lue"] and d.damaged == 0
    assert d.detected == 2 and d.packets == []                                 # chaque trame n'est comptée qu'une fois
    # l'inverse : une trame dix fois plus faible par-dessus, dont même le préambule est couvert
    for delay in (len(one) // 3, len(one) * 9 // 10):
        d, _ = listen(_mix(one, two, delay, -10.0), fs, bandwidth=62500, spreading_factor=8)
        assert [e["payload"] for e in d.events] == [bytes(range(60)), b"la seconde, plus forte"], delay
        assert d.detected == 2 and d.damaged == 0
    # et deux trames qui se suivent sans se toucher sont lues toutes les deux
    d, _ = listen(_mix(one, two, len(one) + 4000, 0.0), fs, bandwidth=62500, spreading_factor=8)
    assert [e["payload"] for e in d.events] == [bytes(range(60)), b"la seconde, plus forte"]
    assert [f["state"] for f in d.frames] == ["lue", "lue"] and not any(f["overlap"] for f in d.frames)


def test_padding_of_a_real_transmitter_is_erased_too():
    """Un vrai émetteur complète le dernier bloc avec des bits quelconques.  Refabriqué avec des zéros, ce bloc restait
    dans le signal et couvrait la trame faible : symboles mesurés sur une vraie capture (RN2483)."""
    payload, cr, symbols = REAL[0]
    assert symbols[-8:] != lora.lora_symbols(payload, 7, cr, True)[-8:]
    fs = 312500.0
    strong = lora.modulate_symbols(symbols, fs, 62500, 7, 32, 0x12)
    weak = lora.encode_lora_packet(b"dessous", fs, 62500, 7, 8, True, 32)
    read = 0
    for seed in range(5):
        d, _ = listen(_mix(strong, weak, int(18.3 * 128 / 62500 * fs), -13.0, seed=seed), fs, bandwidth=62500, spreading_factor=7)
        got = [e["payload"] for e in d.events]
        assert got[0] == payload and set(got) <= {payload, b"dessous"}
        read += b"dessous" in got
    assert read >= 4


def test_strong_signal_is_aligned_on_its_own_line():
    """Un signal très fort fait dépasser le seuil à toute une série de points voisins : c'est bien la raie du
    préambule qui doit servir à l'alignement (SF12 : 16 symboles de préambule seulement pour se rattraper)."""
    for sf, bw, snr in ((12, 125000, 10.0), (8, 62500, 45.0), (7, 62500, 45.0)):
        w = lora.encode_lora_packet(b"signal fort", 312500.0, bw, sf, 8, True, 16)
        d, _ = listen(received(w, 312500.0, bw, snr, offset_hz=900.0), 312500.0, bandwidth=bw, spreading_factor=sf)
        assert [e["payload"] for e in d.events] == [b"signal fort"] and d.events[0]["corrected"] == 0, sf


@pytest.mark.parametrize("size,drift", [(40, 1.5), (140, 4.0), (140, -4.0)])
def test_frequency_gliding_during_the_frame(size, drift):
    """Un quartz qui chauffe pendant l'émission : la fréquence glisse de plusieurs points de FFT (244 Hz chacun)
    entre le début et la fin de la trame.  Le suivi doit la rattraper, et le dire (`drift_hz`)."""
    fs, sf, bw = 312500.0, 8, 62500
    payload = bytes(np.random.default_rng(size).integers(0, 256, size, dtype=np.uint8))
    w = lora.encode_lora_packet(payload, fs, bw, sf, 8, True, 32)
    hz = drift * bw / (1 << sf) * np.arange(len(w)) / len(w)
    w = w * np.exp(2j * np.pi * np.cumsum(1300.0 + hz) / fs)
    d, _ = listen(received(w, fs, bw, 0.0, lead=20000, tail=30000), fs, bandwidth=bw, spreading_factor=sf)
    assert [e["payload"] for e in d.events] == [payload]
    seen = d.events[0]["drift_hz"] / (bw / (1 << sf))            # du début de l'en-tête à la fin : une partie du glissement
    assert 0.4 * abs(drift) < abs(seen) < abs(drift) and seen * drift > 0


def test_crc_does_not_vouch_for_a_tail_full_of_corrections():
    """Le CRC LoRa ne couvre pas vraiment les deux derniers octets (ils y sont seulement ajoutés) : une trame dont
    la fin a dû être corrigée partout — une autre émission par-dessus — n'est pas donnée pour juste."""
    d = lora.LoRaDecoder(312500.0, bandwidth=62500, spreading_factor=8)
    payload = bytes(range(30))
    symbols = lora.lora_symbols(payload, 8, 4, True)

    def body(values):
        m = np.full((len(values), 256), 0.1)
        m[np.arange(len(values)), values] = 10.0
        extra = d._nibbles(d._soft_block(m[:8], 6), 4)[0][5:]
        return d._decode_body({"length": 30, "cr": 4, "has_crc": True, "wrong": 0, "extra": extra}, m)

    assert body(symbols)[::3] == (payload, True)
    def nudged(values, places):
        """Un bit (le plus faible du code de Gray) changé dans chacun de ces symboles : chacun touche un mot différent."""
        out = list(values)
        for k in places:
            gray = (out[k] - 1) % 256
            gray = (gray ^ (gray >> 1)) ^ 1
            value = 0
            while gray:
                value ^= gray
                gray >>= 1
            out[k] = (value + 1) % 256
        return out

    one = body(nudged(symbols, [-6]))                         # un bit faux, corrigé : la trame reste juste
    assert one[::3] == (payload, True) and one[2] == 1
    many = body(nudged(symbols, [-7, -6, -5, -4, -3]))        # cinq mots corrigés sur les huit derniers
    assert many[0] == payload and many[2] == 5 and many[3] is False
    early = body(nudged(symbols, [9, 10, 11, 12, 13]))        # autant de corrections, mais au début : le CRC fait foi
    assert early[::3] == (payload, True) and early[2] == 5


def test_frames_seen_and_channel_occupancy():
    fs = 312500.0
    w = lora.encode_lora_packet(bytes(range(50)), fs, 62500, 8, 8, True, 32)
    x = received(w, fs, 62500, 5.0, lead=200000, tail=200000)
    d, _ = listen(x, fs, bandwidth=62500, spreading_factor=8)
    (frame,) = d.frames
    assert frame["state"] == "lue" and frame["sf"] == 8 and abs(frame["snr"] - 5.0) < 1.5
    air = len(w) / fs
    assert abs(frame["start"] - 200000 / fs) < 0.03 and abs(frame["end"] - (200000 / fs + air)) < 0.01    # début : à quelques symboles près
    assert abs(d.now_s - len(x) / fs) < 0.05
    assert abs(d.occupancy(60.0) - air / d.now_s) < 0.02       # écoute plus courte que la minute : rapportée au temps écouté
    assert d.occupancy(0.3) == 0.0                             # la trame est finie depuis plus de 0,3 s
