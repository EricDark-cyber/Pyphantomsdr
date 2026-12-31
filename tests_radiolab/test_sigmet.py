"""SIGMET et AIRMET : messages d'essai écrits selon la forme de l'annexe 3 de l'OACI."""
import random
import string

import pytest

from radiolab.dsp.acars import format_acars
from radiolab.dsp.metar import MetarCollector
from radiolab.dsp.sigmet import SigmetCollector, format_sigmet, parse_sigmet

TURB = ("LFMM SIGMET 3 VALID 311600/312000 LFPW-\r\nLFMM MARSEILLE FIR/UIR SEV TURB FCST WI N4430 E00400 - N4330 E00800 - "
        "N4200 E00700 - N4430 E00400 SFC/FL100 STNR NC=")
CASES = {
    # message : (région, phénomène, altitude, déplacement, évolution)
    TURB: ("LFMM", "Turbulence forte", "du sol au FL100", "stationnaire", "sans changement"),
    "LIMM SIGMET T01 VALID 311500/311700 LIIB- LIMM MILANO FIR EMBD TSGR OBS WI N4500 E00800 - N4400 E01000 - N4500 E00800 TOP FL360 MOV NE 15KT INTSF=":
        ("LIMM", "Orages noyés dans les nuages, avec grêle", "sommet au FL360", "vers le nord-est à 15 kt", "se renforce"),
    "LSAS SIGMET 1 VALID 310900/311300 LSZH- LSAS SWITZERLAND FIR/UIR SEV ICE (FZRA) OBS AND FCST N OF N46 FL050/120 MOV E 10KT WKN=":
        ("LSAS", "Givrage fort (pluie verglaçante)", "du FL050 au FL120", "vers l'est à 10 kt", "s'affaiblit"),
    "LICC SIGMET 2 VALID 310600/311200 LIIB- LIBB BRINDISI FIR VA ERUPTION MT ETNA PSN N3745 E01500 VA CLD OBS AT 0550Z SFC/FL180 NC=":
        ("LIBB", "Cendres volcaniques (Etna)", "du sol au FL180", None, "sans changement"),
    # « VALENCIA » n'est pas une cendre volcanique, « PASSES » n'est pas une tempête de sable
    "LECM SIGMET 6 VALID 311000/311400 LEMM- LECM MADRID FIR SEV MTW FCST NEAR VALENCIA AND W PASSES FL080/200 NC=":
        ("LECM", "Ondes de relief fortes", "du FL080 au FL200", None, "sans changement"),
    "LFMM AIRMET 2 VALID 311200/311600 LFPW- LFMM MARSEILLE FIR MOD TURB FCST BLW FL090 STNR NC=":
        ("LFMM", "Turbulence modérée", "sous le FL090", "stationnaire", "sans changement"),
    "EGTT AIRMET 5 VALID 311000/311400 EGRR- EGTT LONDON FIR SFC VIS 1500M (BR) FCST WI 30NM OF LINE N5100 W00100 - N5200 E00000 NC=":
        ("EGTT", "Visibilité au sol 1500 m (brume)", None, None, "sans changement"),
    "LFMM AIRMET 4 VALID 311200/311600 LFPW- LFMM MARSEILLE FIR SFC WIND 320/45KT OBS W OF E006 STNR NC=":
        ("LFMM", "Vent au sol 45 kt du 320°", None, "stationnaire", "sans changement"),
    "LFMM AIRMET 5 VALID 311200/311600 LFPW- LFMM MARSEILLE FIR ISOL CB FCST E OF E007 TOP ABV FL250 MOV SSE 12KT NC=":
        ("LFMM", "Cumulonimbus isolés", "sommet au-dessus du FL250", "vers le sud-sud-est à 12 kt", "sans changement"),
}


@pytest.mark.parametrize("text", CASES)
def test_fields(text):
    p = parse_sigmet(text)
    assert (p["fir"], ", ".join(p["hazards"]), p["flight_level"], p["movement"], p["change"]) == CASES[text]
    assert p["complete"] and not p["test"] and p["cancels"] is None


def test_region_is_not_the_issuing_office():
    """L'ancien décodeur affichait « FIR : LFPW », qui est le centre météo émetteur."""
    p = parse_sigmet(TURB)
    assert (p["fir"], p["fir_name"], p["office"]) == ("LFMM", "Marseille", "LFPW")
    text = format_sigmet(p)
    assert "SIGMET 3  LFMM Marseille" in text and "le 31 de 16:00 à 20:00 UTC" in text and "Zone : WI N4430 E00400" in text


def test_validity_over_midnight():
    assert "du 31 à 22:00 au 1 à 02:00 UTC" in format_sigmet(parse_sigmet(TURB.replace("311600/312000", "312200/010200")))


def test_cancellation_and_exercise():
    p = parse_sigmet("LFMM SIGMET 4 VALID 311700/312000 LFPW- LFMM MARSEILLE FIR/UIR CNL SIGMET 3 311600/312000=")
    assert p["cancels"] == {"kind": "SIGMET", "number": "3", "valid": "311600/312000"} and p["hazards"] == []
    assert "ANNULE le SIGMET 3" in format_sigmet(p)
    assert "ESSAI" in format_sigmet(parse_sigmet("LFMM SIGMET Z99 VALID 311700/311710 LFPW- THIS IS A TEST SIGMET, PLEASE DISREGARD="))


@pytest.mark.parametrize("step", [1, 5, 37, 5000])
def test_one_entry_per_message(step):
    """Lettre par lettre, l'ancien décodeur en affichait 98 pour un seul message."""
    text = "ZCZC\r\n" + TURB + "\r\n" + list(CASES)[1] + "\r\n" + TURB + "\r\nNNNN\r\n"
    collector = SigmetCollector()
    found = [m for i in range(0, len(text), step) for m in collector.feed(text[i:i + step], now=0.0)] + collector.poll(now=1e6)
    assert [m["fir"] for m in found] == ["LFMM", "LIMM"]


def _acars(registration, block, text):
    return format_acars({"crc_ok": True, "registration": registration, "label": "H1", "block": block, "text": text.strip()}) + "  [131,725 MHz]\n"


@pytest.mark.parametrize("text", [TURB, list(CASES)[1], list(CASES)[3]])
def test_message_cut_in_two_acars_blocks(text):
    """Coupé n'importe où, même au milieu d'un mot, pendant qu'un autre avion parle."""
    flat = " ".join(text.split())
    for pad in range(0, 200, 3):
        full = "QU ABCDEFG " + "X" * pad + " " + flat
        collector, found = SigmetCollector(), []
        for n, k in enumerate(range(0, len(full), 220)):
            found += collector.feed(_acars("F-GXXX", str(n), full[k:k + 220]), now=5.0 * n)
            found += collector.feed(_acars("D-ABCD", "7", "POS N4312 E00530 FL350"), now=5.0 * n + 1)
        found += collector.poll(now=1e6)
        assert len(found) == 1 and found[0]["complete"] and found[0]["body"] == parse_sigmet(text)["body"], pad
        assert found[0]["source"] == "F-GXXX"


def test_missing_end_is_said():
    collector = SigmetCollector()
    assert collector.feed(TURB[:120], now=0.0) == []
    found = collector.poll(now=60.0)
    assert len(found) == 1 and "la fin du message n'a pas été reçue" in format_sigmet(found[0])
    assert len(collector.feed(TURB, now=70.0)) == 1                  # la version entière arrive ensuite : elle est montrée


def test_unverified_acars_is_ignored():
    text = format_acars({"crc_ok": False, "registration": "F-GXXX", "label": "H1", "block": "1", "text": " ".join(TURB.split())}) + "\n"
    collector = SigmetCollector()
    assert text.startswith("? ") and collector.feed(text, now=0.0) + collector.poll(now=1e6) == []


def test_nothing_in_other_texts():
    r = random.Random(1)
    letters = string.ascii_uppercase + string.digits + "    /-=\n"
    texts = ["".join(r.choice(letters) for _ in range(60000)), "WE RECEIVED SIGMET 3 FOR LFMM, NOTHING VALID SINCE 311200\n",
             "GAMET LFMM VALID 311200/311800 LFPW-\n", "ZCZC WA42 311530 UTC DEC GALE WARNING NR 345 LION PROVENCE NW 8 TO 9 NNNN\n"]
    for collector in (SigmetCollector(), MetarCollector()):
        found = [m for t in texts for i in range(0, len(t), 7) for m in collector.feed(t[i:i + 7], now=0.0)]
        assert found + collector.poll(now=1e6) == []


def test_hfdl_lines_are_understood():
    from radiolab.dsp.hfdl import format_hfdl
    line = format_hfdl({"kind": "données", "gs": 7, "ac": 12, "icao": "3944E8", "dir": "up", "acars": True, "registration": "F-GXXX", "label": "H1",
                        "flight": "AF1234", "content": "ACARS", "what": "", "rate": 600, "snr": 12.0,
                        "text": "METAR LFML 311700Z 32025KT 9999 -RA FEW040 08/M02 Q1012= " + " ".join(TURB.split())}) + "\n"
    assert [(m["icao"], m["source"]) for m in MetarCollector().feed(line, now=0.0)] == [("LFML", "F-GXXX")]
    assert [(m["fir"], m["source"]) for m in SigmetCollector().feed(line, now=0.0)] == [("LFMM", "F-GXXX")]
