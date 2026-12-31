"""Point d'entrée de PyPhantom SDR : lance l'interface graphique de RadioLab 0.15
(interface d'origine, préférée) par défaut.

Lancer depuis la racine du dépôt :
    python -m pyphantom                 # interface RadioLab (défaut)
    python -m pyphantom --ui pyphantom  # interface PyPhantom moderne (thème OpenWebRX)
    python -m pyphantom --iq fichier.wav|.cf32 [--rate S/s]

Le récepteur Airspy R2 est piloté en ctypes sur airspy.dll (fourni à la racine du dépôt,
avec libusb-1.0.dll et pthreadVC2.dll) : aucune installation de PothosSDR/SoapySDR
n'est requise. Un fichier I/Q (.cf32 de SDR# ou WAV) peut être ouvert au lancement
avec --iq, ou depuis le menu « Ouvrir un fichier I/Q… ».
"""
import sys


def main() -> int:
    argv = sys.argv[1:]
    if argv[:1] == ["--carte"]:                       # fenêtre de carte lancée par PyPhantom.exe lui-même
        from radiolab.mapwindow import run

        return run("".join(argv[1:2]))
    if argv[:1] == ["--verifier"]:                    # PyPhantom.exe --verifier rapport.txt : que contient cet exe ?
        from radiolab.selfcheck import main as check

        return check(["--complet"] + argv[1:2])
    ui, rest = "radiolab", []
    i = 0
    while i < len(argv):
        if argv[i] == "--ui" and i + 1 < len(argv):
            ui = argv[i + 1]
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    if ui == "pyphantom":
        from pyphantom.gui import main as gui_main

        return gui_main(rest)
    # interface RadioLab 0.15 (défaut)
    from radiolab.gui import main as rl_main

    sys.argv = [sys.argv[0]] + rest
    return rl_main()


if __name__ == "__main__":
    sys.exit(main())
