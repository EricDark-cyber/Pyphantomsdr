"""Outils de comparaison FT8 (tools/replay_ft8_wav.py, tools/compare_ft8_logs.py) :
un WAV synthétique est rejoué hors-ligne et décodé, deux petits logs sont comparés.

CI = numpy + pytest uniquement (pas de Qt)."""
import importlib.util
import os
import sys
import wave

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from radiolab.dsp import ft8 as F  # noqa: E402
from pyphantom.ft8.ft8_unpack import pack_standard  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "tools", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synth_wav(path, fs=12_500):
    """WAV 16 bits stéréo 48... non : fs donné, une trame FT8 à 1500 Hz + bruit + silence."""
    m77 = pack_standard("CQ", "F1ABC", grid="JN18")
    sig = F.synth(F.encode_tones(m77), fs, 1500.0, mode="FT8", gfsk=True)
    rng = np.random.default_rng(4)
    sig_p = float(np.mean(sig ** 2))
    noise_p = sig_p / 100.0 * (2500.0 / (fs / 2))
    frame = sig + np.sqrt(noise_p / 2) * rng.standard_normal(len(sig))
    audio = np.concatenate([np.zeros(int(fs)), frame, np.zeros(int(fs * 6))]).astype(np.float32)
    stereo = np.repeat((audio * 32767).astype(np.int16)[:, None], 2, axis=1)
    w = wave.open(str(path), "wb")
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(fs)
    w.writeframes(stereo.tobytes())
    w.close()


def test_replay_ft8_wav(tmp_path, capsys):
    replay = _load("replay_ft8_wav")
    wav = tmp_path / "essai_AF.wav"
    _synth_wav(wav)
    rc = replay.main([str(wav), "--t0", "16:13:00"])
    assert rc == 0
    out, err = capsys.readouterr()
    assert "CQ F1ABC JN18" in out and "dB" in out and "Hz" in out
    assert "16:13:0" in out                      # --t0 appliqué
    assert "décodage" in err and "perdues=0" in err


def test_compare_ft8_logs(tmp_path, capsys):
    compare = _load("compare_ft8_logs")
    pp = tmp_path / "FT8_20261219.log"
    pp.write_text("2026-12-19 16:00:13  7.074 MHz  FT8  CQ F1ABC JN18  -13dB   779Hz  [JN18 640 km]\n", encoding="utf-8")
    wx = tmp_path / "ALL.TXT"
    wx.write_text("261219_160000     7.074 Rx FT8    -14  0.1  779 CQ F1ABC JN18\n"
                  "261219_160015     7.074 Rx FT8    -20  0.0 1234 R1BGR IZ3KLB JN55\n", encoding="utf-8")
    rc = compare.main([str(pp), str(wx), "--win", "25"])
    assert rc == 0
    out, _ = capsys.readouterr()
    assert "PyPhantomSDR : 1 décodages" in out and "WSJT-X : 2 décodages" in out
    assert "appariés (même message) : 1" in out
    assert "seulement PyPhantom : 0" in out and "seulement WSJT-X : 1" in out
    assert "R1BGR IZ3KLB JN55" in out            # exemple du côté WSJT-X seul


def test_compare_freq_filter(tmp_path, capsys):
    """--freq ne garde que la fréquence demandée (les logs contiennent souvent plusieurs bandes)."""
    compare = _load("compare_ft8_logs")
    pp = tmp_path / "FT8.log"
    pp.write_text("2026-12-19 16:00:13  7.074 MHz  FT8  CQ F1ABC JN18  -13dB   779Hz\n"
                  "2026-12-19 17:35:01  3.573 MHz  FT8  CQ IQ0AK JN40  -12dB  1618Hz\n", encoding="utf-8")
    wx = tmp_path / "ALL.TXT"
    wx.write_text("261219_160000     7.074 Rx FT8    -14  0.1  779 CQ F1ABC JN18\n"
                  "261219_173500     3.573 Rx FT8    -12  0.2 1618 CQ IQ0AK JN40\n", encoding="utf-8")
    compare.main([str(pp), str(wx), "--freq", "3.573"])
    out, _ = capsys.readouterr()
    assert "PyPhantomSDR : 1 décodages" in out and "WSJT-X : 1 décodages" in out
    assert "appariés (même message) : 1" in out and "seulement PyPhantom : 0" in out and "seulement WSJT-X : 0" in out
    assert "F1ABC" not in out                                     # la ligne 7.074 a été filtrée
