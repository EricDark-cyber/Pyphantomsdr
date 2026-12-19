"""Audit : TOUS les decodeurs de radiolab/dsp/ doivent etre actifs dans l'interface.

Chaque module de radiolab/dsp/ possedant une classe *Decoder / *Collector doit :
- etre reference dans l'interface (radiolab/gui.py, pyphantom/gui/main_window.py),
  ou dans la fabrique de decodeurs (radiolab/dsp/hfdigi.py : KINDS/make_decoder),
  ou dans le récepteur (radiolab/dsp/receiver.py : modes I/Q, CTCSS/DCS/POCSAG, RDS...),
- ou figurer dans EXCLUDED_INTERNAL avec la raison (brique interne / variante).

CI = numpy + pytest, sans Qt.
"""
import os
import re

from radiolab.dsp.hfdigi import KINDS, make_decoder
from radiolab.dsp.receiver import MODES, IQ_ANALYSIS_MODES

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DSP = os.path.join(REPO, "radiolab", "dsp")

# modules internes (pas des decodeurs d'interface) ou variantes non retenues
EXCLUDED_INTERNAL = {
    "ft8_crc": "interne de ft8 (CRC-14)",
    "ft8_ldpc": "interne de ft8 (LDPC)",
    "ft8_unpack": "interne de ft8 (unpack)",
    "fec": "interne (FEC)",
    "fec_advanced": "interne (Viterbi/BM/turbo, utilise par d'autres decodeurs)",
    "adsb_cpr": "interne de adsb (CPR)",
    "adsb_cpr_improved": "variante interne de adsb_cpr",
    "adsb_cpr_real": "variante interne de adsb_cpr",
    "ais_improved": "variante de ais",
    "ais_real": "variante de ais",
    "ais_pos": "interne de ais (position)",
    "contestia_complete": "variante de contestia",
    "dmr_improved": "variante de dmr",
    "dstar_complete": "variante de dstar",
    "pocsag_complete": "variante de pocsag",
    "pocsag_real": "variante de pocsag",
    "flex_real": "variante de flex_decoder",
    "lora_real": "variante de lora_decoder",
    "subghz_ook_complete": "variante de subghz_ook",
    "vdl2_complete": "variante de vdl2",
    "vdl2_real": "variante de vdl2",
    "wmbus_improved": "variante de wmbus",
    "wmbus_s1": "mode S1 interne de wmbus (T1/C1 = panneau Compteurs)",
    "tetra_acelp": "interne de tetra (voix ACELP)",
    "tetra_channel": "interne de tetra (TCH)",
    "tetra_demod": "interne de tetra (enhanceur)",
    "tetra_viterbi": "interne de tetra (Viterbi)",
    "decoder_utils": "helpers communs (metriques, dedup)",
    "sstv_color": "interne de sstv (couleur)",
    "crc16": "fonctions CRC seules",
    "crc24": "fonctions CRC seules",
    "psk31": "variante fine de PSK31 ; la GUI utilise hfdigi.PSKDecoder (kind PSK31)",
    "rtty": "variante de RTTY ; la GUI utilise hfdigi.RTTYDecoder (kinds RTTY45/50)",
    "sstv": "variante de SSTV ; la GUI utilise pictures.SSTVDecoder (kind SSTV)",
}


def _read(*parts):
    with open(os.path.join(REPO, *parts), encoding="utf-8") as f:
        return f.read()


def test_every_dsp_decoder_is_wired_or_documented():
    gui = _read("radiolab", "gui.py")
    hfdigi = _read("radiolab", "dsp", "hfdigi.py")
    receiver = _read("radiolab", "dsp", "receiver.py")
    pygui = _read("pyphantom", "gui", "main_window.py")
    referenced = gui + hfdigi + receiver + pygui
    decoder_modules = []
    for fn in sorted(os.listdir(DSP)):
        if not fn.endswith(".py"):
            continue
        mod = fn[:-3]
        src = open(os.path.join(DSP, fn), encoding="utf-8").read()
        if re.search(r"class \w*(Decoder|Collector)\b", src):
            decoder_modules.append(mod)
    assert decoder_modules, "aucun decodeur trouve dans radiolab/dsp ?"
    missing = []
    for mod in decoder_modules:
        if mod in EXCLUDED_INTERNAL:
            continue
        if mod in referenced or mod.replace("_decoder", "") in referenced:
            continue
        missing.append(mod)
    assert not missing, f"decodeurs de dsp/ absents de l'interface: {missing}"


def test_all_kinds_build_and_new_modes_wired():
    # tous les kinds de la fabrique produisent un decodeur fonctionnel
    for kind in KINDS:
        dec = make_decoder(kind, 48_000, 1000.0, lambda s: None)
        assert dec is not None and hasattr(dec, "process"), kind
    # les modes d'analyse I/Q existent dans le récepteur ET dans les boutons de la GUI
    gui = _read("radiolab", "gui.py")
    for m in IQ_ANALYSIS_MODES:
        assert m in MODES, m
        assert f'"{m}"' in gui, m          # bouton de mode dans l'interface
    for kind in ("FLEX", "SUBGHZ"):
        assert kind in KINDS and f'"{kind}"' in gui
