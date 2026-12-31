import pytest

from radiolab.dsp.metar import MetarCollector, format_metar, parse_metar


@pytest.mark.parametrize(
    "body, expected",
    [
        ("27008KT 9999 FEW030 12/07 Q1013", "9999"),
        ("27008KT FEW030 12/07 Q1013", None),
        ("VRB03KT CAVOK", "CAVOK"),
        ("27008KT 10SM", "10SM"),
        ("27008KT 1 1/2SM", "1 1/2SM"),
        ("27008KT 1/2SM", "1/2SM"),
        ("27008KT P6SM", "P6SM"),
        ("VRB03KT 0800 R27/0400D FG", "0800"),
    ],
)
def test_visibility_uses_a_complete_metar_field(body, expected):
    parsed = parse_metar(f"METAR LFPG 251200Z {body}")

    assert parsed is not None
    assert parsed["visibility"] == expected


def test_collector_does_not_readd_an_older_duplicate():
    collector = MetarCollector()
    first = "METAR LFPG 251200Z 27008KT 9999 FEW030 12/07 Q1013"
    messages = [first] + [
        f"METAR EGKK 2512{i:02d}Z 27008KT 9999 FEW030 12/07 Q1013"
        for i in range(6)
    ]

    for message in messages:
        assert len(collector.feed(message + "\n")) == 1

    assert collector.feed(first + "\n") == []
    assert len(collector.messages) == len(messages)

    collector.clear()
    assert len(collector.feed(first + "\n")) == 1


# ------------------------------------------------------------------ repérage du message dans le texte des autres décodeurs
FORMS = {
    "LFML 311700Z 32025G38KT 9999 FEW040 08/M02 Q1012 NOSIG": ("9999", "08°C", "-02°C", "1012 hPa"),
    "LFMN 311730Z 10008KT 060V130 9999 -SHRA SCT030 BKN060 12/09 Q1015 TEMPO 4000 +RA": ("9999", "12°C", "09°C", "1015 hPa"),
    "LFLB 311700Z 00000KT 0800 R18/1200U FG VV001 M02/M03 Q1020": ("0800", "-02°C", "-03°C", "1020 hPa"),
    "LFTH 311700Z AUTO 29015KT CAVOK 11/03 Q1014 NOSIG": ("CAVOK", "11°C", "03°C", "1014 hPa"),
    "KJFK 311651Z 31015G25KT 10SM FEW050 BKN250 02/M08 A3012 RMK AO2 SLP199 T00171083": ("10SM", "02°C", "-08°C", "30.12 inHg"),
}


def _values(m):
    return m["visibility"], m["temperature"], m["dewpoint"], m["qnh"]


def _read(pieces):
    """Tous les METAR trouvés, y compris ceux dont la fin n'arrive jamais."""
    collector = MetarCollector()
    found = []
    for i, piece in enumerate(pieces):
        found += collector.feed(piece, now=0.1 * i)
    return found + collector.poll(now=1e6)


@pytest.mark.parametrize("body", FORMS)
@pytest.mark.parametrize("head", ["METAR ", "METAR COR ", "SPECI ", "", "SAFR31 LFPW 311700\r\nMETAR\r\n"])
@pytest.mark.parametrize("tail", ["=", " =", "", "=\r\nNNNN", "\r\n\r\nTAF LFML 311700Z 3118/0124 32025KT 9999="])
def test_each_message_is_read_once_however_it_arrives(body, head, tail):
    text = head + body + tail
    cut = text.index(" ", len(text) // 2)
    acars = "ACARS  F-GXXX  étiquette H1  bloc 1  %s  [131,725 MHz]\n" % " ".join(text.split())
    for name, pieces in (("lettre par lettre", list(text)), ("un bloc", [acars]), ("deux lignes", [text[:cut] + "\r\n", text[cut + 1:] + "\r\n"])):
        found = _read(pieces)
        assert [(m["icao"], _values(m)) for m in found] == [(body[:4], FORMS[body])], name


def test_bulletin_with_several_airfields():
    text = "METAR\r\n" + "=\r\n".join(FORMS) + "=\r\n"
    assert [m["icao"] for m in _read([text])] == [b[:4] for b in FORMS]


def test_runway_visual_range_is_not_a_temperature():
    assert parse_metar("METAR LFPG 251200Z VRB03KT 0800 R27/0400D FG")["temperature"] is None


def test_weather_is_explained():
    text = format_metar(parse_metar("METAR LFMN 311730Z 10008KT 9999 -SHRA VCTS BKN060CB 12/09 Q1015 NOSIG="))
    assert "averses de pluie (faible) ; orage (à proximité)" in text
    assert "fragmentés à 6000 ft (cumulonimbus)" in text and "10 km ou plus" in text and "pas de changement notable" in text


@pytest.mark.parametrize("text", [
    "TAF LFML 311700Z 3118/0124 32025G38KT 9999 FEW040 BECMG 3122/3124 30015KT=", "METAR REQUEST LFML LFMN LFTH",
    "METAR LFTH 311700Z NIL=", "AAXX 31181 10015 46582 72310 10056 20034 40089", "CQ CQ DE F4XYZ F4XYZ PSE K UR RST 599 599"])
def test_other_texts_are_not_metar(text):
    assert _read([text + "\n"]) == [] and _read(list(text)) == []
