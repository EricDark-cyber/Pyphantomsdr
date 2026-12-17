"""Fabrique une capture I/Q de démonstration pour le volet « Compteurs » : des compteurs FICTIFS.

    python tools/make_wmbus_demo.py [sortie_868950000Hz_IQ.wav] [répétitions]

Quatre émetteurs inventés, comme on en capterait autour de 868,95 MHz dans un immeuble :
    K24MB 004711    « mon » compteur d'eau (module Diehl IZAR, mode T1, contenu au format du fabricant)
    C19XA 765432    le compteur d'un voisin, du même genre : il doit être ignoré
    12345678        un compteur d'eau chaude dont les données sont en clair (mode C1, format A) : index 64,123 m³
    87654321        un compteur chiffré en AES (mode C1, format B) : RadioLab doit s'arrêter

Puis, sans récepteur :
    python -m radiolab.wmbus lire sortie_868950000Hz_IQ.wav --compteur "K24MB 004711"
ou ouvrir le fichier dans RadioLab, section « Compteurs », et indiquer K24MB 004711 (ou 12345678).
Le fichier de référence des tests (tests_radiolab/data/wmbus_essai_868950000Hz_IQ.wav) est produit ainsi.
"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from radiolab import wmbus as meters                        # noqa: E402
from radiolab.audio import WavWriter                        # noqa: E402
from radiolab.dsp import wmbus as w                         # noqa: E402

FS = 2_500_000
MINE, NEIGHBOUR = "K24MB 004711", "C19XA 765432"
CLEAR = bytes.fromhex("7A2A0000000C1323410600046D1E0ED12C4C1380050600426CBF2B023B2A00")     # en-tête court, mode 0, volume 64 123 litres


def frames():
    """(mode, trame sans CRC, amplitude, décalage de fréquence en Hz) des quatre émetteurs fictifs."""
    blob = lambda name, n: hashlib.sha256(name.encode()).digest()[:n]      # contenu sans signification, toujours le même
    return [
        ("T1", w.build_frame("SAP", meters.Meter(MINE).address, b"\xA2" + blob("mon compteur", 14)), 0.25, 9e3),
        ("T1", w.build_frame("SAP", meters.Meter(NEIGHBOUR).address, b"\xA2" + blob("voisin", 14)), 0.06, -14e3),
        ("C1A", w.build_frame("RLB", bytes.fromhex("785634120106"), CLEAR), 0.12, 4e3),
        ("C1B", w.build_frame("RLB", bytes.fromhex("214365870107"), bytes.fromhex("7A01002005") + blob("chiffré", 32)), 0.10, -3e3),
    ]


def capture(repeats=1, gap_s=0.002, noise=0.004):
    """Signal I/Q : les quatre salves à la suite, `repeats` fois, dans un bruit de fond."""
    rng = np.random.default_rng(2026)
    parts = [np.zeros(int(gap_s * FS), dtype=np.complex64)]
    for _ in range(repeats):
        for mode, frame, amplitude, offset in frames():
            chips = w.chips_t1(frame) if mode == "T1" else w.chips_c1(frame, mode[-1])
            parts.append(w.modulate(chips, FS, offset_hz=offset, amplitude=amplitude, tail=gap_s))
    sig = np.concatenate(parts)
    sig = sig + (rng.normal(size=len(sig)) + 1j * rng.normal(size=len(sig))) * noise
    return sig.astype(np.complex64)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "wmbus_demo_868950000Hz_IQ.wav"
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    sig = capture(repeats)
    wav = WavWriter(out, FS, iq=True)
    wav.write(sig)
    wav.close()
    print("%s : %.3f s à 2,5 MS/s, %d salves de compteurs fictifs (mon compteur : %s)" % (out, len(sig) / FS, 4 * repeats, MINE))


if __name__ == "__main__":
    main()
