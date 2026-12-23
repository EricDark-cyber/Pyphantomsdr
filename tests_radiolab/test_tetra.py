"""TETRA, premier étage : démodulation pi/4-DQPSK et repérage des salves, sur un signal fabriqué."""
import glob
import os
import numpy as np
import pytest
from radiolab.dsp.receiver import Receiver
from radiolab.sources.iqfile import IQFileSource
from radiolab.dsp.tetra import (PyTetraDecoder, TetraDecoder, rrc_taps, bits_to_phase_steps, TRAIN_NORMAL_1, TRAIN_NORMAL_2,
                                TRAIN_SYNC, NORMAL_TRAIN_START, SYNC_TRAIN_START, BURST_BITS, MAX_MISSED_BURSTS, BSCH_SCRAMBLING,
                                BSCH_ORDER, decode_bsch, decode_bsch_soft, crc16_ok)

SPS = 16
FS = 18000 * SPS                      # 288 kHz
OFF = 40e3


def encode_bsch(mcc, mnc, colour, timeslot, frame, multiframe):
    """Fabrique les 120 bits du bloc de synchronisation, par les opérations inverses du décodeur."""
    def put(value, n):
        return [(value >> (n - 1 - k)) & 1 for k in range(n)]
    info = put(0, 4) + put(colour, 6) + put(timeslot - 1, 2) + put(frame, 5) + put(multiframe, 6) + [0] * 8 \
        + put(mcc, 10) + put(mnc, 14) + [1, 1, 0, 0, 1]
    crc = 0xFFFF
    for b in info:
        x = ((crc >> 15) & 1) ^ b
        crc = (crc << 1) & 0xFFFF
        if x:
            crc ^= 0x1021
    crc ^= 0xFFFF
    bits = info + put(crc, 16) + [0, 0, 0, 0]
    assert crc16_ok(bits[:76])
    mother, hist = [], [0, 0, 0, 0]
    for b in bits:
        g1 = b ^ hist[0] ^ hist[3]
        g2 = b ^ hist[1] ^ hist[2] ^ hist[3]
        g3 = b ^ hist[0] ^ hist[1] ^ hist[3]
        g4 = b ^ hist[0] ^ hist[2] ^ hist[3]
        mother.extend((g1, g2, g3, g4))
        hist = [b] + hist[:3]
    puncture = (0, 1, 2, 5)
    type3 = []
    for j in range(1, 121):
        k = 8 * ((j - 1) // 3) + puncture[j - 3 * ((j - 1) // 3)]
        type3.append(mother[k - 1])
    block = np.zeros(120, dtype=np.int8)
    block[BSCH_ORDER] = type3
    return block ^ BSCH_SCRAMBLING


def tetra_bits(n_bursts, seed=0, cell=None):
    """Suite de salves descendantes : contenu aléatoire, vraies séquences d'apprentissage à leur place."""
    r = np.random.default_rng(seed)
    out, kinds = [], []
    for k in range(n_bursts):
        b = r.integers(0, 2, BURST_BITS)
        if k % 18 == 17:                                       # de temps en temps, une salve de synchronisation
            b[SYNC_TRAIN_START:SYNC_TRAIN_START + 38] = TRAIN_SYNC; kinds.append("synchro")
            if cell:
                b[94:214] = encode_bsch(*cell, timeslot=1 + k % 4, frame=1 + (k // 4) % 18, multiframe=1 + (k // 72) % 60)
        elif k % 3 == 0:
            b[NORMAL_TRAIN_START:NORMAL_TRAIN_START + 22] = TRAIN_NORMAL_2; kinds.append("normale 2")
        else:
            b[NORMAL_TRAIN_START:NORMAL_TRAIN_START + 22] = TRAIN_NORMAL_1; kinds.append("normale 1")
        out.append(b)
    return np.concatenate(out), kinds


def modulate(bits, freq_hz, snr_db=25.0, seed=1, drift_hz_s=0.0, rotation=0.0):
    phase = np.cumsum(bits_to_phase_steps(bits) + rotation)
    up = np.zeros(len(phase) * SPS, dtype=np.complex128)
    up[::SPS] = np.exp(1j * phase)
    x = np.convolve(up, rrc_taps(SPS) * SPS, "same")
    t = np.arange(len(x)) / FS
    x = 0.05 * x * np.exp(2j * np.pi * (freq_hz * t + 0.5 * drift_hz_s * t * t))
    r = np.random.default_rng(seed)
    sigma = np.sqrt(np.mean(np.abs(x) ** 2) * 10 ** (-snr_db / 10) * FS / 25000.0)   # SNR dans 25 kHz
    return (x + sigma * (r.standard_normal(len(x)) + 1j * r.standard_normal(len(x))) / np.sqrt(2)).astype(np.complex64)


def modulate_sps(bits, sps, freq_hz):
    phase = np.cumsum(bits_to_phase_steps(bits))
    up = np.zeros(len(phase) * sps, dtype=np.complex128)
    up[::sps] = np.exp(1j * phase)
    samples = np.convolve(up, rrc_taps(sps) * sps, "same")
    t = np.arange(len(samples)) / (18000 * sps)
    return (0.05 * samples * np.exp(2j * np.pi * freq_hz * t)).astype(np.complex64)


def run(rx, iq, block=20000):
    for i in range(0, len(iq), block):
        rx.process(iq[i:i + block])


def test_rrc_pair_has_no_intersymbol_interference():
    h = np.convolve(rrc_taps(SPS), rrc_taps(SPS))
    centre = len(h) // 2
    others = h[centre % SPS::SPS]
    assert np.sort(np.abs(others))[-2] < 0.02 * abs(h[centre])            # quasi nul aux instants des autres symboles


@pytest.mark.parametrize("snr_db,offset_hz", [(30.0, 0.0), (18.0, 350.0), (14.0, -900.0)])
def test_demodulated_bits_match(snr_db, offset_hz):
    bits, _ = tetra_bits(40)
    got = []
    rx = Receiver(FS); rx.set_mode("TETRA"); rx.set_offset(OFF)
    dec = rx.digi
    original = dec._bits
    dec._bits = lambda new: (got.append(new.copy()), original(new))[1]
    run(rx, modulate(bits, OFF + offset_hz, snr_db))
    out = np.concatenate(got)
    assert abs(dec.freq_error_hz - offset_hz) < 25 and dec.quality > 0.6
    ref = bits[2000:12000]                                                # on cherche ce passage dans la sortie
    best = max(np.mean(out[s:s + len(ref)] == ref) for s in range(0, 6000, 2))
    assert best > 0.999 if snr_db >= 18 else best > 0.99                  # moins d'un bit faux sur 1000


@pytest.mark.parametrize("rotation", [0.0, np.pi / 2, np.pi, -np.pi / 2])
def test_phase_rotation_is_automatic(rotation):
    from radiolab.dsp import tetra as tetra_module
    bits, _ = tetra_bits(100, cell=(208, 74, 43))
    iq = modulate(bits, 250.0, snr_db=30.0, drift_hz_s=25.0, rotation=rotation)
    decoders = [PyTetraDecoder(FS)]
    if tetra_module._CppTetraDemod is not None:
        decoders.append(TetraDecoder(FS))
    outputs = []
    for dec in decoders:
        chunks = []
        original = dec._bits

        def collect(value, original=original, chunks=chunks):
            chunks.append(value.copy())
            original(value)

        dec._bits = collect
        run(dec, iq)
        outputs.append(np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int8))
        assert dec.locked
        assert dec.bsch_ok >= 3
        assert (dec.cell["mcc"], dec.cell["mnc"], dec.cell["colour"]) == (208, 74, 43)
    if len(outputs) == 2:
        assert np.array_equal(outputs[0], outputs[1])



def test_python_burst_start_is_absolute_after_buffer_drop():
    dec = PyTetraDecoder(FS)
    dec._all_bits = np.zeros(600000, dtype=np.int8)
    dec._soft_all = np.zeros(600000, dtype=np.float32)
    dec._next_burst = 0
    dec._on_bits(np.ones(100, dtype=np.int8))
    dec._next_burst = 0
    dec._all_bits[NORMAL_TRAIN_START:NORMAL_TRAIN_START + 22] = TRAIN_NORMAL_1
    dec._scan_bursts()
    events = dec.take_bursts()
    assert events
    assert events[0]["start"] == 100
    assert events[0]["bsch_valid"] is False


def test_lock_is_released_after_missed_bursts():
    dec = PyTetraDecoder(FS)
    dec.locked = True
    dec._next_burst = 0
    dec._all_bits = np.zeros(BURST_BITS, dtype=np.int8)
    dec._soft_all = np.zeros(BURST_BITS, dtype=np.float32)
    dec._missed = MAX_MISSED_BURSTS - 1
    dec._scan_bursts()
    assert not dec.locked
    assert dec._next_burst is None
    assert len(dec._all_bits) == 0
    assert dec._total_bits_dropped >= BURST_BITS
    assert any("Perte de porteuse" in message for message in dec.messages)


def test_bursts_are_found_and_counted():
    bits, kinds = tetra_bits(180)                                          # 2,55 s de signal
    rx = Receiver(FS); rx.set_mode("TETRA"); rx.set_offset(OFF)
    run(rx, modulate(bits, OFF + 200.0, 20.0))
    dec = rx.digi
    assert dec.locked and dec.slot_phase is not None
    for name in ("normale 1", "normale 2", "synchro"):
        assert abs(dec.counts[name] - kinds.count(name)) <= 0.08 * kinds.count(name) + 2, (name, dec.counts)
    assert "Porteuse TETRA" in dec.status() and "Porteuse TETRA" in "".join(rx.digi_text)
    assert sum(dec.slot_counts.values()) == sum(dec.counts.values()) and dec.current_slot in (1, 2, 3, 4)
    assert len(dec.points) > 8
    assert np.allclose(np.abs(dec.points), 1.0, atol=1e-4)
    assert len(rx.process(np.zeros(20000, dtype=np.complex64))) > 0        # le flux audio (muet) continue


def test_no_false_lock_on_noise_or_fm():
    r = np.random.default_rng(3)
    n = int(FS * 3)
    noise = (0.01 * (r.standard_normal(n) + 1j * r.standard_normal(n))).astype(np.complex64)
    t = np.arange(n) / FS
    fm = (0.05 * np.exp(1j * (2 * np.pi * OFF * t + 2.5 * np.sin(2 * np.pi * 1000 * t)))).astype(np.complex64)
    for sig in (noise, fm + noise):
        rx = Receiver(FS); rx.set_mode("TETRA"); rx.set_offset(OFF)
        run(rx, sig)
        assert not rx.digi.locked and "".join(rx.digi_text) == "" and "Pas de porteuse" in rx.digi.status()


def test_tetra_mode_needs_enough_bandwidth():
    rx = Receiver(48000.0)
    with pytest.raises(ValueError):
        rx.set_mode("TETRA")
    rx = Receiver(2.5e6); rx.set_mode("TETRA")
    assert rx.fs1 > 80e3 and isinstance(rx.digi, TetraDecoder)
    rx.set_mode("USB"); assert rx.digi is None


def test_bsch_block_roundtrip_and_error_correction():
    block = encode_bsch(208, 1234, 43, timeslot=3, frame=17, multiframe=42)
    info = decode_bsch(block)
    assert (info["mcc"], info["mnc"], info["colour"], info["timeslot"], info["frame"], info["multiframe"]) == (208, 1234, 43, 3, 17, 42)
    assert info["system_code"] == 0
    assert info["sharing_mode"] == 0
    assert info["ts_reserved_frames"] == 0
    assert info["uplane_dtx"] == 0
    assert info["frame18_extension"] == 0
    assert info["neighbour_cell_broadcast"] == 3
    assert info["cell_service_level"] == 0
    assert info["late_entry_info"] == 1
    assert info["corrected"] == 0
    noisy = block.copy(); noisy[[5, 47, 99]] ^= 1                # trois bits faux : le code les corrige
    info = decode_bsch(noisy)
    assert info is not None and info["mnc"] == 1234 and info["corrected"] == 3
    r = np.random.default_rng(0)
    assert all(decode_bsch(r.integers(0, 2, 120)) is None for _ in range(200))   # du hasard ne passe pas le CRC


def test_cell_identity_is_read_from_the_signal():
    bits, _ = tetra_bits(200, cell=(262, 1001, 17))
    rx = Receiver(FS); rx.set_mode("TETRA"); rx.set_offset(OFF)
    run(rx, modulate(bits, OFF - 400.0, 18.0))
    dec = rx.digi
    assert dec.locked and dec.bsch_ok >= 3 and dec.bsch_bad == 0
    assert (dec.cell["mcc"], dec.cell["mnc"], dec.cell["colour"]) == (262, 1001, 17)
    text = "".join(rx.digi_text)
    assert "Cellule TETRA identifiée : pays 262, réseau 1001, code couleur 17" in text
    assert "réseau 1001" in dec.status() and "trame" in dec.status()
    r = dec.burst_rates()
    assert 55 < r["normale 1"] + r["normale 2"] + r["synchro"] < 75      # environ 70 salves par seconde


def test_resync_after_missed_bursts():
    """Si quelques salves perdent leur mire, le décodeur doit se resynchroniser."""
    bits, kinds = tetra_bits(140)
    b = bits.copy()
    for k in (12, 13, 14, 55, 56, 90, 91):
        st = k * BURST_BITS
        b[st + NORMAL_TRAIN_START:st + NORMAL_TRAIN_START + 38] = 0
    rx = Receiver(FS); rx.set_mode("TETRA"); rx.set_offset(OFF)
    run(rx, modulate(b, OFF + 150.0, 20.0))
    dec = rx.digi
    assert dec.locked
    total = sum(dec.counts.values())
    assert total >= 0.8 * len(kinds), (total, len(kinds))


def test_survives_slow_frequency_drift():
    bits, _ = tetra_bits(120)
    rx = Receiver(FS); rx.set_mode("TETRA"); rx.set_offset(OFF)
    run(rx, modulate(bits, OFF + 250.0, 18.0, drift_hz_s=25.0))
    dec = rx.digi
    assert dec.locked and dec.quality > 0.5 and abs(dec.freq_error_hz - (250.0 + 25.0 * (len(bits) / BURST_BITS * BURST_BITS / 18000.0 / 2))) < 120


def test_real_tetra_recordings():
    """Facultatif : TETRA_IQ_DIR=... TETRA_IQ_OFF=... (Hz) ; au moins un fichier doit verrouiller."""
    folder = os.environ.get("TETRA_IQ_DIR")
    if not folder:
        pytest.skip("TETRA_IQ_DIR non défini")
    paths = sorted(glob.glob(os.path.join(folder, "*.cf32")) + glob.glob(os.path.join(folder, "*.wav")))
    if not paths:
        pytest.skip("aucun enregistrement dans TETRA_IQ_DIR")
    off = float(os.environ.get("TETRA_IQ_OFF", "0"))
    locked = 0
    for path in paths[:5]:
        src = IQFileSource(path, loop=False, realtime=False)
        try:
            rx = Receiver(float(src.sample_rate)); rx.set_mode("TETRA"); rx.set_offset(off)
        except ValueError:
            src.close(); continue
        while True:
            blk = src.read(65536)
            if blk is None or len(blk) == 0:
                break
            rx.process(blk)
        if rx.digi is not None and rx.digi.locked:
            locked += 1
        src.close()
    assert locked >= 1, "aucun verrou TETRA sur les enregistrements fournis"


def test_soft_bsch_corrects_errors():
    block = encode_bsch(208, 1234, 43, timeslot=3, frame=17, multiframe=42)
    llr = (1.0 - 2.0 * block.astype(np.float64)) * 4.0     # positif = bit 0
    noisy = llr.copy()
    for i in (5, 47, 99):
        noisy[i] = -noisy[i]                                 # 3 symboles faux
    info = decode_bsch_soft(noisy)
    assert info is not None and info["mnc"] == 1234 and info["mcc"] == 208


def test_training_sequences_are_en300392():
    assert NORMAL_TRAIN_START == 244
    assert SYNC_TRAIN_START == 214
    assert TRAIN_NORMAL_1.tolist() == [1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0]
    assert TRAIN_NORMAL_2.tolist() == [0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0]
    assert TRAIN_SYNC.tolist() == [1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1]


def test_receiver_uses_standard_tetra_decoder():
    rx = Receiver(FS)
    rx.set_mode("TETRA")
    assert type(rx.digi).__module__ == "radiolab.dsp.tetra"


def test_cpp_decoder_matches_python_on_same_signal():
    from radiolab.dsp import tetra as tetra_module

    if tetra_module._CppTetraDemod is None:
        pytest.skip("extension C++ TETRA indisponible")
    bits, _ = tetra_bits(180, cell=(262, 1001, 17))
    iq = modulate(bits, 200.0, snr_db=30.0, seed=7)
    python_decoder = tetra_module.PyTetraDecoder(FS)
    cpp_decoder = tetra_module.TetraDecoder(FS)
    python_chunks = []
    cpp_chunks = []
    original = python_decoder._bits
    python_decoder._bits = lambda b: (python_chunks.append(b.copy()), original(b))[1]
    cpp_decoder._bits = lambda b: cpp_chunks.append(b.copy())
    for start in range(0, len(iq), 20000):
        block = iq[start:start + 20000]
        python_decoder.process(block)
        cpp_decoder.process(block)
    python_bits = np.concatenate(python_chunks)
    cpp_bits = np.concatenate(cpp_chunks)
    assert np.array_equal(cpp_bits, python_bits)
    assert cpp_decoder.counts == python_decoder.counts
    assert cpp_decoder.slot_counts == python_decoder.slot_counts
    assert cpp_decoder.bsch_ok == python_decoder.bsch_ok
    assert cpp_decoder.bsch_bad == python_decoder.bsch_bad
    assert cpp_decoder.cell == python_decoder.cell
    assert cpp_decoder.locked == python_decoder.locked
    assert abs(cpp_decoder.quality - python_decoder.quality) < 1e-6
    assert abs(cpp_decoder.freq_error_hz - python_decoder.freq_error_hz) < 1e-6
    assert cpp_decoder.status() == python_decoder.status()
    python_events = python_decoder.take_bursts()
    cpp_events = cpp_decoder.take_bursts()
    assert len(cpp_events) == len(python_events)
    for python_event, cpp_event in zip(python_events, cpp_events):
        assert cpp_event["kind"] == python_event["kind"]
        assert cpp_event["start"] == python_event["start"]
        assert cpp_event["bsch_valid"] == python_event["bsch_valid"]


def test_cpp_burst_start_is_monotonic_after_buffer_truncation():
    from radiolab.dsp import tetra as tetra_module

    if tetra_module._CppTetraDemod is None:
        pytest.skip("extension C++ TETRA indisponible")
    sps = 4
    fs = 18000 * sps
    bits, _ = tetra_bits(1250, cell=(208, 74, 43))
    samples = modulate_sps(bits, sps, 1000.0)
    decoder = tetra_module._CppTetraDemod(fs)
    for start in range(0, len(samples), 20000):
        decoder.process(samples[start:start + 20000])
    starts = [event["start"] for event in decoder.take_bursts()]
    assert starts
    assert starts[-1] > 600000
    assert all(later > earlier for earlier, later in zip(starts, starts[1:]))


def test_cpp_lock_is_released_on_noise():
    from radiolab.dsp import tetra as tetra_module

    if tetra_module._CppTetraDemod is None:
        pytest.skip("extension C++ TETRA indisponible")
    sps = 4
    fs = 18000 * sps
    bits, _ = tetra_bits(100, cell=(208, 74, 43))
    samples = modulate_sps(bits, sps, 1000.0)
    rng = np.random.default_rng(4)
    noise = (0.001 * (rng.standard_normal(len(samples)) + 1j * rng.standard_normal(len(samples)))).astype(np.complex64)
    decoder = tetra_module._CppTetraDemod(fs)
    for start in range(0, len(samples), 20000):
        decoder.process(samples[start:start + 20000])
    assert decoder.locked
    for start in range(0, len(noise), 20000):
        decoder.process(noise[start:start + 20000])
    assert not decoder.locked
    assert any("Perte de porteuse" in message for message in decoder.messages)
