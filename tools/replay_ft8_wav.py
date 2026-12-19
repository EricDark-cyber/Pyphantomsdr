#!/usr/bin/env python3
"""Rejoue un WAV audio de PyPhantomSDR (ex. RadioLab_PyPhantom_20261219_161300Z_7074000Hz_AF.wav)
dans le décodeur FT8/FT4, hors-ligne, et affiche les messages décodés.

Usage :
    python tools/replay_ft8_wav.py fichier_AF.wav [--mode FT8|FT4] [--center 1500] [--t0 16:13:00]

--t0 : heure de début du WAV (celle du nom de fichier) pour avoir des heures absolues en sortie.
Sans --t0, les instants sont relatifs au début du fichier (en secondes).

Sortie (stdout) :  HH:MM:SS  message  +SNRdB  DFHz     (une ligne par décodage)
Résumé (stderr) : nombre de décodages, passes, analyses perdues.
"""
import argparse
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from radiolab.dsp import ft8 as F  # noqa: E402


def read_wav_mono(path):
    """WAV 16 bits (mono ou stéréo) -> (audio float32 mono, rate)."""
    w = wave.open(path, "rb")
    try:
        fs, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        if sw != 2:
            raise SystemExit("WAV attendu en 16 bits (sampwidth=2), reçu sampwidth=%d" % sw)
        raw = np.frombuffer(w.readframes(n), dtype=np.int16)
        audio = raw.reshape(-1, ch)[:, 0].astype(np.float32) / 32768.0
        return audio, fs
    finally:
        w.close()


def replay(path, mode="FT8", center=1500.0):
    """Décode tout le WAV -> liste de (texte, snr, freq Hz, start en s)."""
    audio, fs = read_wav_mono(path)
    dec = F.FT8Decoder(fs, emit=None, mode=mode, center=center)
    step = int(fs * 0.1)
    for i in range(0, len(audio), step):
        dec.process(audio[i:i + step])
        dec.try_decode()                       # vide la file : pas de perte en rejoue hors-ligne
    dec.flush()
    return sorted(dec.decodes, key=lambda d: d[3]), dec, fs, len(audio) / fs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--mode", default="FT8", choices=("FT8", "FT4"))
    ap.add_argument("--center", type=float, default=1500.0)
    ap.add_argument("--t0", default="", help="heure de début du WAV, ex. 16:13:00")
    args = ap.parse_args(argv)
    decodes, dec, fs, duree = replay(args.wav, args.mode, args.center)
    t0 = 0.0
    if args.t0:
        h, m, s = (int(x) for x in args.t0.split(":"))
        t0 = 3600 * h + 60 * m + s
    for text, snr, freq, start in decodes:
        t = t0 + start
        hh = "%02d:%02d:%02d" % (int(t // 3600) % 24, int(t // 60) % 60, int(t) % 60) if args.t0 else "%8.1f s" % start
        print("%s  %-30s %+3ddB  %4.0fHz" % (hh, text, snr, freq))
    dropped = getattr(dec, "dropped", 0)       # attribut présent depuis la PR « analyses perdues »
    print("# %d décodage(s) | fs=%d Hz, %.1f s de audio | passes=%d, analyses perdues=%d"
          % (len(decodes), fs, duree, dec.passes, dropped), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
