import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sdr_dsp_hfdl_decoder
import sdr_dsp_ldpc
import sdr_dsp_pictures


def assert_releases_gil(call):
    done = threading.Event()
    errors = []

    def work():
        try:
            call()
        except Exception as error:
            errors.append(error)
        finally:
            done.set()

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    time.sleep(0.05)
    ticks = 0
    deadline = time.monotonic() + 30
    while not done.is_set() and time.monotonic() < deadline:
        ticks += 1
        time.sleep(0.001)
    worker.join(timeout=1)
    assert done.is_set()
    assert not errors
    assert ticks > 0


def test_pictures_process_releases_gil():
    track = sdr_dsp_pictures.FrequencyTrack(12500.0, 1700.0, 800.0)
    audio = np.zeros(6000000, dtype=np.float32)
    assert_releases_gil(lambda: track.process(audio))


def test_hfdl_process_releases_gil():
    decoder = sdr_dsp_hfdl_decoder.HFDLDemodulator(12500.0)
    audio = np.zeros(6000000, dtype=np.float32)
    assert_releases_gil(lambda: decoder.process(audio))


def test_ldpc_decode_releases_gil():
    decoder = sdr_dsp_ldpc.LDPCDecoder()
    llr = np.random.default_rng(4).standard_normal((1024, 174))
    assert_releases_gil(lambda: decoder.decode(llr, 100))
