import numpy as np
import pytest

from radiolab.dsp import lora
from radiolab.dsp.receiver import Receiver


def _bins(wave, sf, bandwidth=125000):
    size = 1 << sf
    return [lora._demodulate_symbol(wave[index * size:(index + 1) * size], sf, bandwidth)[0]
            for index in range(len(wave) // size)]


def test_known_answer_bins_and_crc():
    wave = lora.encode_lora_packet(b"hello", spreading_factor=7, cr=4)
    assert _bins(wave, 7) == [0, 0, 0, 0, 0, 0, 0, 0, 26, 26,
                              12, 0, 124, 124, 0, 16, 8, 4,
                              53, 124, 32, 70, 107, 50, 15, 127,
                              10, 17, 103, 83, 84, 105, 102, 12]
    assert lora.crc16_lora(b"123456789") == 0x31C3
    decoder = lora.LoRaDecoder(125000, spreading_factor=7)
    decoder.process(lora.encode_lora_packet(b"hello", spreading_factor=7, cr=4, has_crc=True))
    assert len(decoder.events) == 1
    assert decoder.events[0]["payload"] == b"hello"
    assert decoder.events[0]["crc_ok"] is True


@pytest.mark.parametrize("sf", range(7, 13))
@pytest.mark.parametrize("cr", (1, 2, 3, 4))
def test_all_supported_configurations(sf, cr):
    payload = b"LoRa test"
    wave = lora.encode_lora_packet(payload, spreading_factor=sf, cr=cr, has_crc=True)
    decoder = lora.LoRaDecoder(125000, spreading_factor=sf)
    decoder.process(wave)
    assert any(event["payload"] == payload and event["crc_ok"] for event in decoder.events), (sf, cr)


def test_arbitrary_chunks_and_high_rate_receiver():
    wave = lora.encode_lora_packet(b"chunk test", fs=250000, spreading_factor=7, cr=4, has_crc=True)
    decoder = lora.LoRaDecoder(250000, spreading_factor=7)
    output = []
    for position in range(0, len(wave), 997):
        output.extend(decoder.process(wave[position:position + 997]))
    assert len(output) == 1 and decoder.events[0]["payload"] == b"chunk test"
    rx = Receiver(2500000)
    rx.set_mode("LORA")
    wave = lora.encode_lora_packet(b"rx test", fs=2500000, spreading_factor=7, cr=4, has_crc=True)
    for position in range(0, len(wave), 5000):
        rx.process(wave[position:position + 5000])
    assert any(event["payload"] == b"rx test" and event["crc_ok"] for event in rx.digi.events)


def test_noise_and_implicit_header_are_rejected():
    rng = np.random.default_rng(44)
    decoder = lora.LoRaDecoder(125000, spreading_factor=7)
    noise = (rng.standard_normal(250000) + 1j * rng.standard_normal(250000)) * 0.2
    assert decoder.process(noise.astype(np.complex64)) == []
    with pytest.raises(ValueError):
        lora.LoRaDecoder(125000, spreading_factor=7, implicit=True)


def test_pyphantom_exposes_complex_analysis_channel():
    from pyphantom.dsp import Demodulator
    demod = Demodulator(250000, mode="LORA")
    wave = lora.encode_lora_packet(b"pyphantom", fs=250000, spreading_factor=7, cr=4, has_crc=True)
    audio = demod.process(wave)
    assert demod.analysis_iq is not None and demod.analysis_rate == demod.fs_demod
    assert np.all(audio == 0)
    decoder = lora.LoRaDecoder(demod.analysis_rate, spreading_factor=7)
    decoder.process(demod.analysis_iq)
    assert any(event["payload"] == b"pyphantom" for event in decoder.events)


def test_invalid_candidate_stops_after_preamble(monkeypatch):
    decoder = lora.LoRaDecoder(125000, spreading_factor=7)
    decoder.buf = np.zeros(4096, dtype=np.complex64)
    calls = []
    original = lora._demodulate_symbol

    def counted(symbol, sf, bandwidth):
        calls.append(1)
        return original(symbol, sf, bandwidth)

    monkeypatch.setattr(lora, "_demodulate_symbol", counted)
    assert decoder._decode_from_start(0, 1.0, 8) is None
    assert len(calls) == 8


def test_integer_resampling_matches_interpolation():
    rng = np.random.default_rng(81)
    buffer = (rng.standard_normal(8192) + 1j * rng.standard_normal(8192)).astype(np.complex64)
    fs, sf, bandwidth, start = 312500, 8, 62500, 6
    size = 1 << sf
    duration = fs * size / bandwidth
    positions = start + np.arange(size) * duration / size
    axis = np.arange(len(buffer))
    expected = np.interp(positions, axis, buffer.real) + 1j * np.interp(positions, axis, buffer.imag)
    assert np.array_equal(lora._resample_symbol(buffer, start, fs, sf, bandwidth), expected)


def test_invalid_header_does_not_demodulate_the_whole_buffer(monkeypatch):
    wave = lora.encode_lora_packet(b"x" * 100, spreading_factor=7, cr=4, preamble=8).copy()
    size = 128
    wave[10 * size:18 * size] = 0
    decoder = lora.LoRaDecoder(125000, spreading_factor=7)
    decoder.buf = wave
    calls = []
    original = lora._demodulate_symbol

    def counted(symbol, sf, bandwidth):
        calls.append(1)
        return original(symbol, sf, bandwidth)

    monkeypatch.setattr(lora, "_demodulate_symbol", counted)
    assert decoder._decode_from_start(0, 1.0, 8) is None
    assert len(calls) == 22
    assert len(calls) < len(wave) // size


def test_failed_preamble_waits_for_more_samples(monkeypatch):
    decoder = lora.LoRaDecoder(125000, spreading_factor=7, meshcore=True)
    duration = 128
    decoder.buf = np.zeros(100 * duration, dtype=np.complex64)
    monkeypatch.setattr(lora, "_find_preamble", lambda *args: (0, 1.0))
    monkeypatch.setattr(lora, "_refine_symbol_start", lambda *args: 0)
    calls = []
    monkeypatch.setattr(decoder, "_decode_from_start", lambda *args: calls.append(1))
    assert decoder._scan() == []
    first = len(calls)
    assert first > 0
    assert decoder._scan() == []
    assert len(calls) == first
    decoder.buf = np.concatenate([decoder.buf, np.zeros(4 * duration, dtype=np.complex64)])
    assert decoder._scan() == []
    assert len(calls) > first


def test_preamble_scan_is_reused_until_a_symbol_arrives(monkeypatch):
    decoder = lora.LoRaDecoder(125000, spreading_factor=7, meshcore=True)
    decoder.buf = np.zeros(100 * 128, dtype=np.complex64)
    scans = []
    monkeypatch.setattr(lora, "_find_preamble", lambda *args: scans.append(1) or (0, 1.0))
    monkeypatch.setattr(lora, "_refine_symbol_start", lambda *args: 0)
    monkeypatch.setattr(decoder, "_decode_from_start", lambda *args: None)
    decoder._scan()
    assert len(scans) == 1
    decoder._scan()
    assert len(scans) == 1
    decoder.buf = np.concatenate([decoder.buf, np.zeros(128, dtype=np.complex64)])
    decoder._scan()
    assert len(scans) == 2
