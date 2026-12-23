import hashlib

import numpy as np

from radiolab.dsp.tetra_channel import (
    TrafficChannelDecoder,
    aach_usage,
    decode_aach,
    decode_tch_half,
    decode_tch_slot,
    scrambler_sequence,
)
from radiolab.dsp.tetra_voice_pipeline import AUTO_TIMESLOT_TIMEOUT, TetraVoicePipeline

CELL = {"mcc": 208, "mnc": 74, "colour": 43, "timeslot": 4, "frame": 1, "multiframe": 1}
FULL_TYPE4 = bytes.fromhex(
    "f613b1f670a1fc3001fc52a02e41b12862f1c57d41c52f107e12a03c69437515b3745202"
    "d061b1d00940917c2190c763b0a6f3b069b1"
)
FULL_A_HASH = "832f40a6e9c15f0842af8f2b2b294ce04223d6df32d3c4fcafe7b3889bdbf27e"
FULL_B_HASH = "fde7b3e0b7020e6ccc325ef9ef270cd5217e726e66e79ff018deb6802439768b"
HALF_TYPE4 = bytes.fromhex("4bb3e96d2d342eceb4ce49a1f53fa49c588dd9212db8ea8ff6e22d")
HALF_HASH = "8e4fe0fa15353807cba959eb69e8757589dbdd1055906d7a05b2e25c87646eb6"


def _soft(packed):
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))
    return (bits.astype(np.float64) * 2.0 - 1.0) * 64.0


def _hash(frame):
    return hashlib.sha256(frame["bits"].tobytes()).hexdigest()


def _sync_event():
    return {
        "bits": np.zeros(510, dtype=np.int8),
        "soft": np.zeros(510, dtype=np.float32),
        "kind": "synchro",
        "start": 0,
        "bsch_valid": True,
        "cell": CELL,
        "frame": CELL["frame"],
        "multiframe": CELL["multiframe"],
    }


def _burst_event(type4, half=False, aach_codeword=0x11C3A7AB):
    payload = np.unpackbits(np.frombuffer(type4, dtype=np.uint8)).astype(np.int8)
    sequence = scrambler_sequence(CELL, n=432)
    bits = np.random.default_rng(123).integers(0, 2, 510, dtype=np.int8)
    if half:
        bits[282:498] = payload ^ sequence[:216].astype(np.int8)
    else:
        bits[14:230] = payload[:216] ^ sequence[:216].astype(np.int8)
        bits[282:498] = payload[216:] ^ sequence[216:].astype(np.int8)
    aach = np.asarray([(aach_codeword >> (29 - i)) & 1 for i in range(30)], dtype=np.int8)
    aach ^= sequence[:30].astype(np.int8)
    bits[230:244] = aach[:14]
    bits[266:282] = aach[14:]
    bits[244:266] = np.asarray(
        [1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0],
        dtype=np.int8,
    )
    return {
        "bits": bits,
        "soft": (1.0 - 2.0 * bits.astype(np.float64)) * 4.0,
        "kind": "normale 2" if half else "normale 1",
        "start": 510,
        "bsch_valid": False,
        "cell": CELL,
    }


def test_full_tchs_vector_and_error_correction():
    soft = _soft(FULL_TYPE4)
    frames = decode_tch_slot(soft, soft=True)
    assert [_hash(frame) for frame in frames] == [FULL_A_HASH, FULL_B_HASH]
    assert not any(frame["bfi"] for frame in frames)
    for m in range(109, 432, 41):
        position = (m % 18) * 24 + m // 18
        soft[position] *= -1
    corrected = decode_tch_slot(soft, soft=True)
    assert [_hash(frame) for frame in corrected] == [FULL_A_HASH, FULL_B_HASH]
    assert not any(frame["bfi"] for frame in corrected)


def test_full_tchs_bad_crc_sets_bfi():
    soft = _soft(FULL_TYPE4)
    for m in range(270, 432, 2):
        position = (m % 18) * 24 + m // 18
        soft[position] *= -1
    frames = decode_tch_slot(soft, soft=True)
    assert all(frame["bfi"] for frame in frames)


def test_half_tchs_vector():
    frame = decode_tch_half(_soft(HALF_TYPE4), soft=True)
    assert _hash(frame) == HALF_HASH
    assert not frame["bfi"]


def test_scrambler_and_aach_vectors():
    sequence = scrambler_sequence(CELL, n=32)
    assert int.from_bytes(np.packbits(sequence).tobytes(), "big") == 0xC80146A8
    codeword = 0x11C3A7AB
    bits = np.asarray([(codeword >> (29 - i)) & 1 for i in range(30)], dtype=np.int8)
    bits ^= scrambler_sequence(CELL, n=30).astype(np.int8)
    data = decode_aach(bits, CELL)
    assert data == 0x11C3
    assert aach_usage(data, frame=2) == 7
    common = 0xC3DE7D
    bits = np.asarray([(common >> (29 - i)) & 1 for i in range(30)], dtype=np.int8)
    bits ^= scrambler_sequence(CELL, n=30).astype(np.int8)
    assert aach_usage(decode_aach(bits, CELL), frame=2) == 2


def test_sync_aach_updates_usage_only_when_bsch_is_valid():
    decoder = TrafficChannelDecoder()
    event = _sync_event()
    codeword = 0x11C3A7AB
    aach = np.asarray([(codeword >> (29 - i)) & 1 for i in range(30)], dtype=np.int8)
    event["bits"][252:282] = aach ^ scrambler_sequence(CELL, n=30).astype(np.int8)
    decoder.feed_burst(event)
    expected = aach_usage(0x11C3, decoder.frame)
    assert decoder.aach_ok == 1
    assert decoder._usage[decoder.timeslot] == expected

    previous_slot = decoder.timeslot
    previous = decoder._usage[previous_slot]
    invalid = _sync_event()
    invalid["start"] = 510
    invalid["bsch_valid"] = False
    decoder.feed_burst(invalid)
    assert decoder._usage[previous_slot] == previous


def test_burst_extraction_full_and_half_slots():
    decoder = TrafficChannelDecoder()
    assert decoder.feed_burst(_sync_event()) == []
    frames = decoder.feed_burst(_burst_event(FULL_TYPE4))
    assert [_hash(frame) for frame in frames] == [FULL_A_HASH, FULL_B_HASH]
    assert [frame["timeslot"] for frame in frames] == [1, 1]
    assert decoder.timeslot == 1 and decoder.frame == 2

    half_decoder = TrafficChannelDecoder()
    half_decoder.feed_burst(_sync_event())
    half_frames = half_decoder.feed_burst(_burst_event(HALF_TYPE4, half=True))
    assert half_frames[0]["bfi"]
    assert not half_frames[1]["bfi"]
    assert _hash(half_frames[1]) == HALF_HASH


def test_common_control_aach_does_not_emit_speech():
    decoder = TrafficChannelDecoder()
    decoder.feed_burst(_sync_event())
    assert decoder.feed_burst(_burst_event(FULL_TYPE4, aach_codeword=0xC3DE7D)) == []
    assert decoder.crc_ok == 0


class _FakeVoice:
    available = True
    last_error = None

    def __init__(self):
        self.enabled = False
        self.close_calls = 0

    def set_enabled(self, enabled):
        self.enabled = enabled

    def process_frames(self, frames, timeslot=1):
        if not frames:
            return np.zeros(0, dtype=np.float32)
        return np.full(240 * len(frames), timeslot, dtype=np.float32)

    def close(self):
        self.close_calls += 1


def test_voice_pipeline_routes_one_timeslot():
    pipeline = TetraVoicePipeline(_FakeVoice(), timeslot=1)
    pipeline.set_enabled(True)
    pipeline.process_burst(_sync_event())
    pipeline.process_burst(_burst_event(FULL_TYPE4))
    audio = pipeline.read_audio(480)
    assert audio.shape == (480,)
    assert np.all(audio == 1)


def test_voice_pipeline_disabled_skips_traffic_decoding():
    pipeline = TetraVoicePipeline(_FakeVoice())
    assert pipeline.process_burst(_sync_event()) == []
    assert pipeline.process_burst(_burst_event(FULL_TYPE4)) == []
    assert pipeline.traffic.cell is None
    assert pipeline.traffic.crc_ok == 0
    assert pipeline.traffic.crc_bad == 0


def test_voice_pipeline_auto_selects_crc_valid_timeslot():
    pipeline = TetraVoicePipeline(_FakeVoice())
    pipeline.set_enabled(True)
    pipeline.process_burst(_sync_event())
    pipeline.process_burst(_burst_event(FULL_TYPE4))
    assert pipeline._auto_timeslot == 1
    pipeline.set_timeslot(0)
    assert pipeline._auto_timeslot == 1
    assert np.all(pipeline.read_audio(480) == 1)


def test_voice_pipeline_auto_timeslot_changes_after_inactivity():
    pipeline = TetraVoicePipeline(_FakeVoice())
    pipeline._auto_timeslot = 1
    for _ in range(AUTO_TIMESLOT_TIMEOUT - 1):
        assert pipeline._selected_timeslot([]) == 1
    assert pipeline._selected_timeslot([{"timeslot": 3, "bfi": False}]) == 3
    assert pipeline._auto_timeslot == 3

    pipeline._auto_timeslot = 2
    pipeline._auto_idle = 0
    for _ in range(AUTO_TIMESLOT_TIMEOUT):
        pipeline._selected_timeslot([])
    assert pipeline._auto_timeslot is None


def test_sync_event_refreshes_timeslot_frame_and_multiframe():
    decoder = TrafficChannelDecoder()
    decoder.feed_burst(_sync_event())
    event = _sync_event()
    event["cell"] = dict(CELL, timeslot=2, frame=7, multiframe=3)
    event["frame"] = 7
    event["multiframe"] = 3
    decoder.feed_burst(event)
    assert decoder.timeslot == 2
    assert decoder.frame == 7
    assert decoder.multiframe == 3


def test_invalid_sync_advances_without_restoring_stale_cell():
    decoder = TrafficChannelDecoder()
    decoder.feed_burst(_sync_event())
    invalid = _sync_event()
    invalid["start"] = 510
    invalid["bsch_valid"] = False
    invalid["cell"] = dict(CELL, timeslot=2, frame=99, multiframe=99)
    invalid["frame"] = 99
    invalid["multiframe"] = 99
    decoder.feed_burst(invalid)
    assert decoder.timeslot == 1
    assert decoder.frame == 2
    assert decoder.cell["timeslot"] == CELL["timeslot"]
    assert decoder.frame != 99


def test_absolute_start_preserves_delta_across_buffer_truncation():
    decoder = TrafficChannelDecoder()
    decoder.cell = dict(CELL)
    decoder.timeslot = 1
    decoder.frame = 1
    decoder._last_start = 599490
    first = _burst_event(FULL_TYPE4)
    first["start"] = 600000
    decoder.feed_burst(first)
    assert decoder.timeslot == 2
    second = _burst_event(FULL_TYPE4)
    second["start"] = 600510
    decoder.feed_burst(second)
    assert decoder.timeslot == 3


def test_voice_pipeline_waits_for_valid_sync():
    voice = _FakeVoice()
    pipeline = TetraVoicePipeline(voice, timeslot=1)
    pipeline.set_enabled(True)
    assert pipeline.process_burst(_burst_event(FULL_TYPE4)) == []
    assert pipeline.traffic.cell is None
    pipeline.process_burst(_sync_event())
    assert pipeline._synchronized
    frames = pipeline.process_burst(_burst_event(FULL_TYPE4))
    assert len(frames) == 2
    assert not any(frame["bfi"] for frame in frames)


def test_voice_pipeline_timeslot_change_preserves_control_sync():
    voice = _FakeVoice()
    pipeline = TetraVoicePipeline(voice, timeslot=1)
    pipeline.set_enabled(True)
    pipeline.process_burst(_sync_event())
    pipeline.process_burst(_burst_event(FULL_TYPE4))
    assert pipeline._audio[1]

    pipeline.set_timeslot(2)
    assert pipeline._synchronized
    assert pipeline.traffic.cell is not None
    assert voice.close_calls >= 2
    assert np.all(pipeline.read_audio(480) == 0)
    frames = pipeline.process_burst(_burst_event(FULL_TYPE4))
    assert len(frames) == 2
    assert all(frame["timeslot"] == 2 for frame in frames)
    assert np.all(pipeline.read_audio(480) == 2)

    pipeline.set_enabled(False)
    pipeline.set_enabled(True)
    assert not pipeline._synchronized
    assert pipeline.process_burst(_burst_event(FULL_TYPE4)) == []


def test_traffic_reset_clears_statistics():
    decoder = TrafficChannelDecoder()
    decoder.feed_burst(_sync_event())
    decoder.feed_burst(_burst_event(FULL_TYPE4))
    assert decoder.aach_ok > 0
    assert decoder.crc_ok > 0
    decoder.reset()
    assert decoder.aach_ok == 0
    assert decoder.aach_bad == 0
    assert decoder.crc_ok == 0
    assert decoder.crc_bad == 0
