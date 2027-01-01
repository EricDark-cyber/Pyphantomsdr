"""APRS : météo, télémétrie, objets, positions des portatifs, et tableau des stations."""
import numpy as np
import pytest

from radiolab import aprs_view as view
from radiolab.dsp import aprs

WX = "220/004g005t045r000p000P000h65b10132"


def test_weather_report_in_metric_units():
    w, rest = aprs.weather(WX + "wRSW")
    assert w == {"wind": 1.8, "direction": 220.0, "gust": 2.2, "temperature": 7.2, "humidity": 65.0, "pressure": 1013.2, "rain_1h": 0.0, "rain_24h": 0.0, "rain_day": 0.0}
    assert rest == "" and aprs.weather_text(w) == "7,2 °C, 65 % d'humidité, 1013,2 hPa, vent sud-ouest 6 km/h, rafales 8, pluie 0 mm"
    w, rest = aprs.weather(".../...g...t-04r012p100P050h00b.....L456 Station du col")           # mesures absentes, gel, 00 % = 100 %, pouces
    assert w == {"temperature": -20.0, "humidity": 100, "rain_1h": 3.0, "rain_24h": 25.4, "rain_day": 12.7, "light": 456.0} and rest == "Station du col"
    assert aprs.rain_text(w) == "3,0 mm en 1 h, 12,7 mm depuis minuit, 25,4 mm en 24 h"
    assert aprs.weather("090/010t300h50b50062")[0] == {"wind": 4.5, "direction": 90.0, "humidity": 50.0}      # valeurs impossibles : tues
    assert aprs.weather("Relais de la vallée") == ({}, "Relais de la vallée")


@pytest.mark.parametrize("info, name, where", [
    ("!4903.50N/07201.75W_" + WX, "N0CALL", True),
    ("@092345z4903.50N/07201.75W_" + WX, "N0CALL", True),
    (";BRENDA   *092345z4903.50N/07201.75W_" + WX, "BRENDA", True),                                 # annoncée par une autre station
    (")COL!4903.50N/07201.75W_" + WX, "COL", True),
    ("_10090556c220s004g005t045r000p000P000h65b10132wRSW", "N0CALL", False)])                       # sans position
def test_every_kind_of_weather_report(info, name, where):
    book = aprs.StationBook()
    st = book.add("N0CALL>APRS,WIDE2-1:" + info)
    assert st["call"] == name and st["weather"]["temperature"] == 7.2 and st["weather"]["direction"] == 220.0 and st["weather"]["pressure"] == 1013.2
    assert ("lat" in st) == where and (not where or (st["lat"], st["lon"]) == (49.05833, -72.02917))
    assert book.kind(st) == "station météo" and book.explain(st).startswith("    météo : 7,2 °C, 65 % d'humidité") and st.get("sender", "N0CALL") == "N0CALL"


def test_compressed_weather_report():
    m = aprs.parse("N0CALL>APRS:=/5L!!<*e7_7P[g005t077r000p000P000h50b09900wRSW")                    # vent compressé : 88°, 36,2 nœuds
    assert (m["lat"], m["lon"], m["symbol"]) == (49.5, -72.75, "/_")
    assert m["weather"]["direction"] == 88 and m["weather"]["wind"] == 18.6 and m["weather"]["temperature"] == 25.0


def test_telemetry_then_its_notice():
    """Trame réelle d'un relais, puis la notice qui dit ce que mesurent ses voies."""
    book, frame = aprs.StationBook(), "F1ABC-3>APFD09,F1XYZ-3*,WIDE2:T#004,128,071,000,000,128,10000000"
    st = book.add(frame)
    assert st["telemetry"] == {"number": "004", "values": [128.0, 71.0, 0.0, 0.0, 128.0], "bits": "10000000"} and st["via"] == "F1XYZ-3"
    assert book.explain(st) == "    télémétrie : voies 128 ; 71 ; 0 ; 0 ; 128 (la station n'a pas encore dit ce qu'elle mesure)\n"
    for text in ("PARM.Batterie,Temp,,,,Secteur", "UNIT.V,°C", "EQNS.0,0.1,0,0,1,-50"):
        assert book.add("F1ABC-3>APFD09::F1ABC-3  :" + text)["call"] == "F1ABC-3"
    assert book.telemetry(book.add(frame)) == "Batterie 12,8 V, Temp 21 °C, Secteur"
    assert len(book.entries) == 1 and book.entries["F1ABC-3"]["received"] == 5
    packed, rest = aprs.telemetry_91("en vol |#B>@\"v90!+|")                                         # tassée dans un commentaire (base 91)
    assert packed["number"] == "215" and packed["values"] == [2670.0, 176.0, 2199.0, 10.0] and rest == "en vol"
    assert aprs.telemetry("T#004") is None and aprs.telemetry("Tout va bien") is None


def test_mic_e_position():
    """Exemple de la spécification : 112°07,74' ouest, 20 nœuds, cap 251°, et une altitude de 61 m."""
    m = aprs.parse('N0CALL>S32UVT,WIDE1-1:`(_fn"Oj/"4T}bonjour')
    assert (m["lat"], m["lon"]) == (33.42733, -112.129) and (m["speed"], m["course"], m["symbol"], m["altitude"], m["comment"]) == (37, 251, "/j", 61, "bonjour")
    for dest, info in (("APRS", '`(_fn"Oj/'), ("S32UVT", "`(_f"), ("S99UVT", '`(_fn"Oj/'), ("S32UVT", "`\x1c\x1b\x1c\x1c\x1c\x1cj/")):
        assert aprs.mic_e(dest, info) is None, (dest, info)


def test_compressed_course_speed_and_altitude():
    """Exemples de la spécification : 88° à 36,2 nœuds ; 10004 pieds quand la source est une trame GGA."""
    m = aprs.parse("N0CALL>APRS:=/5L!!<*e7>7P[bonjour")
    assert (m["course"], m["speed"], m["comment"]) == (88, 67, "bonjour") and "altitude" not in m
    m = aprs.parse("N0CALL>APRS:=/5L!!<*e7OS]Sbonjour")
    assert m["altitude"] == 3049 and "speed" not in m
    assert "speed" not in aprs.parse("N0CALL>APRS:=/5L!!<*e7>{?!")                                 # portée annoncée, pas une vitesse


def lora_frames(messages, snr_db, fs=250_000.0, offset_hz=2500.0, seed=3):
    from radiolab.dsp.lora import LoRaDecoder, encode_lora_packet
    x = np.concatenate([np.concatenate([np.zeros(int(0.5 * fs)), encode_lora_packet(m, fs, 125_000, 12, 1, True, 8)]) for m in messages] + [np.zeros(int(0.5 * fs))])
    g = np.random.default_rng(seed)
    x = 10 ** (snr_db / 20) * (125e3 / fs) ** 0.5 * x * np.exp(2j * np.pi * offset_hz / fs * np.arange(len(x))) + (g.standard_normal(len(x)) + 1j * g.standard_normal(len(x))) / 2 ** 0.5
    lines = []
    d = LoRaDecoder(fs, 125_000, 12, aprs=True, emit=lines.append)
    for i in range(0, len(x), 8192):
        d.process(x[i:i + 8192].astype(np.complex64))
    d.flush()
    return d, "".join(lines)


def test_lora_aprs_far_below_the_noise():
    """SF12 : les trames sont lues 18 dB sous le bruit, position compressée à surimpression, accents compris."""
    d, text = lora_frames([b"<\xff\x01F1XYZ-10>APLRG1:!L5L!!<*e7a xGPasserelle 12\xc2\xb0C", b"<\xff\x01F4WX-13>APLRG1,F1XYZ-10*:_10090556c220s004g005t045h65b10132"], -18.0)
    assert d.status().startswith("LoRa : SF12, 125 kHz, APRS ; 2 trames lues") and "F1XYZ-10>APLRG1:!L5L!!<*e7a xGPasserelle 12°C  (-18 dB)" in text
    assert "météo : 7,2 °C, 65 % d'humidité" in text
    st = d.aprs_book.entries["F1XYZ-10"]
    assert d.aprs_book.kind(st) == "passerelle LoRa" and st["comment"] == "Passerelle 12°C" and abs(st["snr"] + 18) < 2 and set(d.stations) == {"F1XYZ-10"}
    assert d.aprs_book.entries["F4WX-13"]["via"] == "F1XYZ-10"


def test_lora_frame_that_is_not_aprs_stays_raw():
    d, text = lora_frames([b"\x01\x02\x03autre chose", b"bonjour: pas une trame"], -5.0)
    assert d.aprs_book.entries == {} and text.count("[LoRa] SF12") == 2


def test_moving_station_altitude_and_removed_object():
    book = aprs.StationBook()
    st = book.add("F4ABC-9>APRS,F1AAA*,F1BBB-3*,WIDE2*:!4925.00N/00105.00E>088/036/A=001000 en route")
    assert (st["speed"], st["course"], st["altitude"], st["comment"], st["via"]) == (67, 88, 305, "en route", "F1BBB-3") and book.kind(st) == "voiture"
    st = book.add("F4ABC-9>APRS:!4925.00N/00105.00E>arrivé")
    assert "speed" not in st and st["direct"] and st["via"] is None and st["received"] == 2
    book.add("F4ABC>APRS:;PIQUENIQ *092345z4903.50N/07201.75W-")
    assert "PIQUENIQ" in book.entries
    book.add("F4ABC>APRS:;PIQUENIQ _092345z4903.50N/07201.75W-")
    assert "PIQUENIQ" not in book.entries


def test_odd_frames_do_no_harm():
    book = aprs.StationBook()
    for info in ("", ":", "!", "@", ";", ")", "_", "T", "T#", ">", "`", "'abc", "!4925.00N/00105.00E", "=/5L!!<*e7", "=/5L!!<*e7_7P[", "=/5L!!<*e7_", ";OBJET    *", "{{truc", "\x00\xff"):
        for dest in ("APRS", "S32UVT"):
            book.add("F4ABC>%s:%s" % (dest, info))
    for text in ("", "F4ABC", "F4ABC>APRS", ":!4925.00N/00105.00E>"):
        assert book.add(text) is None
    assert set(book.entries) <= {"F4ABC"} and view.aprs_rows(book)


def test_book_is_bounded():
    book = aprs.StationBook()
    for k in range(book.LIMIT + 20):
        book.add("F4A%03d>APRS:>ici" % k, now=float(k))
    assert len(book.entries) == book.LIMIT and "F4A000" not in book.entries
    book.clear()
    assert book.entries == {}


def test_table_of_stations():
    book, here = aprs.StationBook(), {"lat": 43.52, "lon": 6.94}
    book.add("F4WX-13>APRS,F1ZZZ-3*:!4331.20N/00556.40E_" + WX, now=1000.0)
    book.add("F4ABC-9>APRS:!4925.00N/00105.00E>en route", now=1010.0)
    book.add("F1ABC-3>APRS:T#004,1,2,3,4,5,00000000", now=5000.0)
    row = dict(zip(view.APRS_COLUMNS, view.aprs_rows(book, here, now=5012.0)[0][0]))
    assert row == {"Station": "F4WX-13", "Type": "station météo", "Distance": "81 km", "Azimut": "270°", "Température": "7,2 °C", "Humidité": "65 %", "Point de rosée": "1,1 °C",
                   "Pression": "1013,2 hPa", "Vent": "sud-ouest 6 km/h, rafales 8", "Pluie": "0 mm", "Télémétrie, texte": "", "Niveau": "", "Reçue par": "F1ZZZ-3", "Vu il y a": "1 h 06", "Reçues": "1"}
    order = lambda *k: [r[0][0] for r in view.aprs_rows(book, here, *k, now=5012.0)]
    far = view.APRS_COLUMNS.index("Distance")
    assert order() == ["F4WX-13", "F4ABC-9", "F1ABC-3"] and order(far) == ["F4WX-13", "F4ABC-9", "F1ABC-3"] and order(far, True) == ["F4ABC-9", "F4WX-13", "F1ABC-3"]
    assert [r[2] for r in view.aprs_rows(book, here, now=5012.0)] == [True, True, False]
    assert view.aprs_rows(book, None, now=5012.0)[0][0][far] == ""                                # sans « Ma position » : aucune distance
