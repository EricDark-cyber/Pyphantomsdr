"""Contrôle d'une fabrication : tout ce dont le programme a besoin est-il là, et chargé ?

Quand un module C++ manque, le programme le remplace par sa version Python SANS RIEN DIRE : tout marche, mais plus
lentement.  Un .exe incomplet passe donc inaperçu.  Ce contrôle le dit.

    python -m radiolab.selfcheck                 modules C++ du dossier de compilation (lancé par fabriquer_exe.bat)
    PyPhantom.exe --verifier rapport.txt         contrôle complet, fait par l'exe lui-même

"""
import importlib
import os
import sys

# module C++ -> (à quoi il sert, module Python qui l'emploie, nom qui prouve que c'est bien lui qui sert)
CPP_MODULES = {
    "sdr_dsp_poly": ("filtrage de la bande reçue", "cpp_dsp.python_wrapper", "_HAVE_POLY"),
    "sdr_dsp_spectrum": ("spectre", "radiolab.dsp.spectrum", "_cpp_spectrum"),
    "sdr_dsp_cascade": ("cascade", "radiolab.dsp.cascade", "_cascade_cpp"),
    "sdr_dsp_audiofx": ("effets audio", "cpp_dsp.python_wrapper", "_HAVE_AUDIOFX"),
    "sdr_dsp_ft8": ("FT8 / FT4 : codage", "radiolab.dsp.ft8", "_ft8_cpp"),
    "sdr_dsp_ft8_decoder": ("FT8 / FT4 : lecture", "radiolab.dsp.ft8", "_ft8_decoder_cpp"),
    "sdr_dsp_ldpc": ("FT8 / FT4 : correction d'erreurs", "cpp_dsp.python_wrapper", "_HAVE_LDPC"),
    "sdr_dsp_tetra": ("TETRA : demodulation et canaux", "cpp_dsp.python_wrapper", "_HAVE_TETRA"),
    "sdr_dsp_adsb": ("ADS-B", "cpp_dsp.python_wrapper", "_HAVE_ADSB"),
    "sdr_dsp_ais": ("AIS", "cpp_dsp.python_wrapper", "_HAVE_AIS"),
    "sdr_dsp_acars": ("ACARS", "cpp_dsp.python_wrapper", "_HAVE_ACARS"),
    "sdr_dsp_packet": ("packet, APRS", "cpp_dsp.python_wrapper", "_HAVE_PACKET"),
    "sdr_dsp_hfdl": ("HFDL : codage", "radiolab.dsp.hfdl", "_hfdl_cpp"),
    "sdr_dsp_hfdl_decoder": ("HFDL : lecture", "radiolab.dsp.hfdl", "_hfdl_decoder_cpp"),
    "sdr_dsp_pictures": ("fax, SSTV", "radiolab.dsp.pictures", "_pictures_cpp"),
    "sdr_dsp_wmbus": ("compteurs : codage", "radiolab.dsp.wmbus", "_wmbus_cpp"),
    "sdr_dsp_wmbus_decoder": ("compteurs : lecture", "radiolab.dsp.wmbus", "_CppWMBusDecoder"),
}
UNUSED = ("sdr_dsp_lora",)                     # compilé, mais plus appelé : le décodeur LoRa en Python est plus rapide

# décodeurs qui ne passent pas par le menu « Décodeurs numériques »
DECODERS = (
    ("ADS-B", "cpp_dsp.python_wrapper", "ADSBDecoder"), ("Mode S", "radiolab.dsp.modes", "ModeSDecoder"),
    ("TETRA", "radiolab.dsp.tetra", "TetraDecoder"),
    ("LoRa", "radiolab.dsp.lora", "LoRaDecoder"), ("MeshCore", "radiolab.dsp.meshcore", "parse_packet"),
    ("MeshCore, canaux", "radiolab.dsp.meshcore_channels", None), ("Compteurs wM-Bus", "radiolab.dsp.wmbus", "WMBusDecoder"),
    ("RDS", "radiolab.dsp.fmradio", "RDSDecoder"), ("CTCSS", "radiolab.dsp.fmradio", "ToneDetector"),
    ("DCS", "radiolab.dsp.digital", "DCSDetector"), ("POCSAG", "radiolab.dsp.digital", "Pocsag"),
    ("AIS et ACARS, tous canaux", "radiolab.dsp.channels", "ChannelBank"), ("METAR", "radiolab.dsp.metar", "MetarCollector"),
    ("SIGMET", "radiolab.dsp.sigmet", "SigmetCollector"), ("Capteurs météo 433 MHz", "radiolab.dsp.sensors433", "SensorListener"),
    ("Radiosondes", "radiolab.dsp.radiosonde", "RadiosondeListener"), ("VDL2", "radiolab.dsp.vdl2", "Vdl2Listener"),
)
ASSETS = ("mesh_map.html", "adsb_map.html", "leaflet.js", "leaflet.css", "images/marker-icon.png")


def _reason(error):
    return "%s : %s" % (type(error).__name__, str(error).splitlines()[0] if str(error) else "sans détail")


def check_cpp(folder=None):
    """[(module, usage, défaut ou None)].  `folder` : le module doit venir de ce dossier (sinon, une copie égarée)."""
    out = []
    for name, (use, user, proof) in CPP_MODULES.items():
        try:
            module = importlib.import_module(name)
            origin = os.path.abspath(getattr(module, "__file__", None) or "")
            if folder and not os.path.normcase(origin).startswith(os.path.normcase(os.path.abspath(folder))):
                fault = "chargé depuis un autre dossier : %s" % origin
            elif not getattr(importlib.import_module(user), proof, None):
                fault = "présent, mais %s ne s'en sert pas" % user
            else:
                fault = None
        except Exception as error:                                       # absent, mauvaise version de Python, DLL manquante...
            fault = _reason(error)
        out.append((name, use, fault))
    return out


def check_work():
    """[(module, défaut ou None)] : les modules C++ les plus employés calculent vraiment, fils de calcul compris."""
    import numpy as np
    iq = np.exp(2j * np.pi * 0.1 * np.arange(1 << 17)).astype(np.complex64)
    out = []

    def ddc():
        from cpp_dsp.python_wrapper import PolyDDC
        ddc = PolyDDC(2_500_000.0, 10, 100_000.0)
        ddc.set_offset(250_000.0)
        level = float(np.abs(ddc.process(iq)[-100:]).mean())
        return None if 0.9 < level < 1.1 else "niveau de sortie %.2f au lieu de 1" % level

    def spectrum():
        from radiolab.dsp.spectrum import DEFAULT_WINDOW, zoom_spectrum
        freqs, level = zoom_spectrum(iq, 2.5e6, 0.0, -1.25e6, 1.25e6, 1024, 65536, DEFAULT_WINDOW)[:2]
        peak = float(np.asarray(freqs)[int(np.argmax(level))]) if np.size(freqs) == np.size(level) else 0.25e6
        return None if abs(peak - 0.25e6) < 5e3 else "raie trouvée à %.0f Hz au lieu de 250000" % peak

    def cascade():
        from radiolab.dsp.cascade import FineMemory
        memory = FineMemory(8)
        for _ in range(3):
            memory.push(iq, 2.5e6, 0.0)
        return None

    for label, action in (("filtrage", ddc), ("spectre", spectrum), ("cascade, avec son fil de calcul", cascade)):
        try:
            out.append((label, action()))
        except Exception as error:
            out.append((label, _reason(error)))
    return out


def check_decoders():
    """[(décodeur, défaut ou None)] : chaque décodeur est construit, et ceux du menu avalent un peu de silence."""
    out = []
    try:
        import numpy as np
        from radiolab.dsp.hfdigi import DRAFTS, KINDS, make_decoder
    except Exception as error:
        return [("Décodeurs numériques", _reason(error))]
    for kind in KINDS:
        if kind in DRAFTS:
            continue
        try:
            decoder = make_decoder(kind, 48000.0, 1500.0, lambda *_: None)
            decoder.process(np.zeros(4800, dtype=np.float32))
            out.append((kind, None))
        except Exception as error:
            out.append((kind, _reason(error)))
    for label, module, name in DECODERS:
        try:
            found = importlib.import_module(module)
            out.append((label, None if name is None or hasattr(found, name) else "%s absent de %s" % (name, module)))
        except Exception as error:
            out.append((label, _reason(error)))
    return out


def check_rest():
    """[(élément, défaut ou None)] : interface, son, cartes, pilote Airspy."""
    out = []

    def attempt(label, action):
        try:
            out.append((label, action()))
        except Exception as error:
            out.append((label, _reason(error)))

    def gui():
        importlib.import_module("radiolab.gui")

    def neural():
        import numpy as np
        from radiolab.dsp.rnnoise import NeuralNR
        hiss = np.convolve(np.random.default_rng(1).standard_normal(72000), np.hanning(32), "same") * 0.01     # grave, comme un souffle de radio
        left = float(np.std(NeuralNR().process(hiss, 0.056)[48000:]) / np.std(hiss))
        return None if 0 < left < 0.3 else "ne réduit pas le bruit (%.2f)" % left

    def maps():
        from radiolab import mapwindow
        folder = os.path.join(mapwindow.PACKAGE, "assets")
        lost = [a for a in ASSETS if not os.path.isfile(os.path.join(folder, *a.split("/")))]
        return "fichiers absents : " + ", ".join(lost) if lost else None

    def web():
        importlib.import_module("PySide6.QtWebEngineWidgets")

    def sound():
        importlib.import_module("sounddevice").query_devices()

    def airspy():
        from radiolab.sources.airspy import load_library
        if not hasattr(load_library(), "airspy_open"):
            return "airspy.dll ne contient pas airspy_open"

    attempt("Interface", gui)
    attempt("Réduction de bruit neuronale", neural)
    attempt("Cartes : pages", maps)
    attempt("Cartes : navigateur Qt", web)
    attempt("Son (PortAudio)", sound)
    attempt("Pilote Airspy (airspy.dll et ses dépendances)", airspy)
    return out


def _section(title, rows):
    lines = ["", "%s : %d sur %d" % (title, sum(fault is None for *_, fault in rows), len(rows))]
    for *names, fault in rows:
        lines.append("  %-7s %s%s" % ("ok" if fault is None else "MANQUE", " - ".join(names), "" if fault is None else " -> " + fault))
    return lines


def report(full=True):
    """(texte, nombre de défauts)"""
    bundle = getattr(sys, "_MEIPASS", None)
    rest = check_rest() if full else None              # Qt d'abord, comme dans le programme : il apporte ses propres DLL
    parts = [("Modules C++", check_cpp(bundle))]
    if full:
        parts += [("Calculs", check_work()), ("Décodeurs", check_decoders()), ("Le reste", rest)]
    faults = sum(fault is not None for _, rows in parts for *_, fault in rows)
    lines = ["Contrôle de PyPhantom, Python %s, %s" % (sys.version.split()[0], "exe" if bundle else "sources")]
    for title, rows in parts:
        lines += _section(title, rows)
    lines += ["", "RÉSULTAT : " + ("tout est là." if not faults else "%d élément(s) en défaut." % faults)]
    return "\n".join(lines) + "\n", faults


def main(argv=None):
    """`--complet` : tout contrôler ; un nom de fichier : y écrire le rapport (un .exe sans console n'a pas d'écran)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    full = "--complet" in argv
    text, faults = report(full)
    path = next((a for a in argv if not a.startswith("--")), None)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    if sys.stdout is not None:
        try:
            print(text)
        except (OSError, UnicodeEncodeError):
            print(text.encode("ascii", "replace").decode())
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
