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
        assert len(d.buf) < 60 * d.step                           # la mémoire ne grossit pas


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
    assert 10 < d.events[0]["snr_db"] < 60
