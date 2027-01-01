"""Tableau et journal des capteurs météo 433 MHz."""
import collections
import time

from radiolab import sensors_view as view


def sensor(model="Nexus", ident=165, clock=10_000.0, **more):
    m = {"model": model, "id": ident, "channel": 2, "temperature": 7.3, "humidity": 65, "battery_ok": True, "level_db": 23.4, "offset_hz": 5_000.0,
         "clock": clock, "first": clock, "received": 3, "gaps": collections.deque([114.0, 57.0]), "past": collections.deque([(0.0, 7.3)])}
    m.update(more)
    return {k: v for k, v in m.items() if v is not None}


def cells(m, now=10_000.0):
    return dict(zip(view.SENSOR_COLUMNS, view.sensor_rows([m], now=now)[0][0]))


def test_one_line_per_sensor():
    assert cells(sensor(twin=2), 10_012.0) == {
        "Modèle": "Nexus", "N°": "165 (2)", "Canal": "2", "Température": "7,3 °C", "Tendance": "", "Mini / maxi": "", "Humidité": "65 %", "Point de rosée": "1,1 °C",
        "Pluie, vent, divers": "", "Pile": "bonne", "Niveau": "23 dB", "Fréquence": "433,925", "Émet toutes les": "57 s", "Vu il y a": "12 s", "Reçus": "3"}
    station = cells(sensor("Station WH1080", 5, channel=None, battery_ok=False, rain=183.9, rain_first=183.0, wind=0.3, gust=10.0, direction=315, gaps=collections.deque()))
    assert station["Pluie, vent, divers"] == "pluie 183,9 mm (+0,9), vent 1 km/h, rafales 36 km/h, de NO (315°)"
    assert station["Pile"] == "FAIBLE" and station["Canal"] == "" and station["Émet toutes les"] == ""
    bare = cells(sensor(temperature=None, humidity=None, battery_ok=None, past=collections.deque()))
    assert bare["Température"] == bare["Humidité"] == bare["Point de rosée"] == bare["Pile"] == ""


def test_dew_point_and_durations():
    assert abs(view.dew_point(20.0, 50) - 9.3) < 0.1 and abs(view.dew_point(8.0, 100) - 8.0) < 0.01 and view.dew_point(20.0, 0) is None and view.dew_point(None, 50) is None
    assert [view.since(s) for s in (-3, 77.9, 120, 3599, 3600, 7500)] == ["0 s", "77 s", "2 min", "59 min", "1 h 00", "2 h 05"]
    assert view.period([]) is None and view.period([114.0, 57.0]) == 57.0 and view.period([12.0, 57.0, 57.2, 114.0, 57.1, 171.0, 56.9, 57.0]) == 57.0


def test_trend_needs_a_quarter_of_an_hour():
    rising = [(60.0 * k, 5.0 + 0.03 * k) for k in range(90)]                # 1,8 °C par heure
    assert view.trend(rising[:10]) is None and abs(view.trend(rising) - 1.8) < 0.05
    shown = lambda past: cells(sensor(past=collections.deque(past)))
    assert shown(rising)["Tendance"] == "↗ +1,8 °C/h" and shown(rising)["Mini / maxi"] == "5,0 / 7,7"
    assert shown([(60.0 * k, 5.0) for k in range(40)])["Tendance"] == "→ stable"
    assert shown([(60.0 * k, 9.0 - 0.05 * k) for k in range(40)])["Tendance"].startswith("↘ −3,0")


def test_sort_and_warnings():
    a, c, d = sensor(ident=1, temperature=12.0, first=1.0), sensor(ident=2, temperature=-3.0, first=2.0, battery_ok=False), sensor(ident=3, temperature=None, first=3.0, clock=9_000.0)
    order = lambda *k: [row[0][1] for row in view.sensor_rows([d, c, a], *k, now=10_000.0)]
    at = view.SENSOR_COLUMNS.index("Température")
    assert order() == ["1", "2", "3"] and order(at) == ["2", "1", "3"] and order(at, True) == ["1", "2", "3"]      # sans valeur : toujours à la fin
    assert [row[1:] for row in view.sensor_rows([a, c, d], now=10_000.0)] == [(False, False), (True, False), (False, True)]


def test_log_writes_changes_and_a_line_every_ten_minutes():
    log, start = view.SensorLog(), time.mktime((2027, 1, 1, 23, 50, 0, 0, 0, -1))
    m = sensor(clock=start)
    days = log.lines([m, dict(m, clock=start + 57.0)])
    assert list(days) == ["20270101"] and days["20270101"] == "01/01/2027;23:50:00;Nexus;165;2;7,3;65;1,1;;;;;;;bonne;23;433,925\n"
    assert len(days["20270101"].split(";")) == len(view.LOG_COLUMNS) == len(view.SensorLog.HEADER.split(";"))
    after = log.lines([dict(m, clock=start + 120.0, temperature=7.4), dict(m, clock=start + 300.0, temperature=7.4), dict(m, clock=start + 721.0, temperature=7.4)])
    assert after["20270101"].count("\n") == 1 and after["20270102"].startswith("02/01/2027;00:02:01;Nexus;165;2;7,4;")      # minuit : autre fichier
