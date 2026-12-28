"""Annuaire public des relais MeshCore : lecture, tri par distance, liens de contact."""
import gzip
import io
import json

import pytest

from radiolab import meshdirectory as md

HERE = {"lat": 43.146, "lon": 6.042}


def card(key, name="Relais", kind=2, lat=43.15, lon=5.94, **k):
    return dict({"public_key": (key + "0" * 64)[:64], "adv_name": name, "type": kind, "adv_lat": lat, "adv_lon": lon, "last_advert": "2026-12-01T00:00:00Z"}, **k)


def test_only_near_fixed_installations_are_kept():
    nodes = [card("5066", "Faron"), card("5066ff", "Loin", lat=48.85, lon=2.35), card("aa", "Mobile", kind=1), card("bb", "Salon", kind=3), card("cc", ""),
             card("dd", "Nul", lat=0, lon=0), card("ee", "Faux", lat=95), card("ff", "Sans position", lat=None), {"n": "incomplet"}, "texte", None,
             dict(card("zz"), public_key="pas une clé"), card("11", "Nom\x07 sur\n deux  lignes")]
    got = {n["id"]: n for n in md.parse(json.dumps(nodes), HERE)}
    full = lambda start: (start + "0" * 64)[:64]                 # la clé entière : quatre octets peuvent être les mêmes
    assert set(got) == {full("5066"), full("bb"), full("11")}
    assert got[full("5066")] == {"id": full("5066"), "name": "Faron", "type": "répéteur", "lat": 43.15, "lon": 5.94} and got[full("bb")]["type"] == "serveur de salon"
    assert got[full("11")]["name"] == "Nom sur deux lignes"
    twins = [card("50660000" + "11" * 28, "Un"), card("50660000" + "22" * 28, "Deux")]
    assert {n["name"] for n in md.parse(json.dumps(twins), HERE)} == {"Un", "Deux"}
    # autres écritures de la même liste : clés courtes, liste rangée dans un objet
    short = {"nodes": [{"pk": "5066" + "0" * 60, "t": 2, "n": "Court", "lat": 43.1, "lon": 6.0}]}
    assert md.parse(json.dumps(short), HERE)[0]["name"] == "Court"
    for bad in ('{"error": "x"}', '"texte"', "<html>"):
        with pytest.raises(ValueError):
            md.parse(bad, HERE)
    assert abs(md.distance_km(43.12, 5.93, 48.85, 2.35) - 695) < 10


def answer(body, encoding=None):
    stream = io.BytesIO(body)
    stream.headers = {"Content-Encoding": encoding} if encoding else {}
    return stream


def test_download_identifies_itself_and_tries_the_second_address():
    seen, body = [], json.dumps([card("5066", "Faron")]).encode()

    def opener(request, timeout):
        seen.append((request.full_url, request.get_header("User-agent")))
        if len(seen) == 1:
            raise OSError("injoignable")
        return answer(gzip.compress(body), "gzip")
    assert [n["name"] for n in md.download(HERE, opener=opener)] == ["Faron"]
    assert [u for u, _ in seen] == list(md.URLS) and all("PyPhantomSDR" in ua and "Mozilla" not in ua for _, ua in seen)
    assert md.download(HERE, opener=lambda r, timeout: answer(body))[0]["id"] == "5066" + "0" * 60
    with pytest.raises(OSError):
        md.download(HERE, opener=lambda r, timeout: (_ for _ in ()).throw(OSError("coupé")))
    with pytest.raises(ValueError):
        md.download(HERE, opener=lambda r, timeout: answer(b"<html>entretien</html>"))


def test_contact_link_or_plain_name():
    key = "5066" + "ab" * 30
    assert md.read_contact("meshcore://contact/add?name=Relais+du+Faron&public_key=%s&type=2" % key) == {"id": key, "name": "Relais du Faron", "type": "répéteur"}
    assert md.read_contact("  Relais  à moi ") == {"name": "Relais à moi"} and md.read_contact("") == {"name": ""}
    for bad in ("meshcore://contact/add?name=x&public_key=1234", "meshcore://channel/add?name=x&secret=00", "meshcore://contact/add?public_key=" + key,
                "meshcore://channel/add?name=x&public_key=" + key, "meshcore://contact/remove?name=x&public_key=" + key, "meshcore://?name=x&public_key=" + key):
        with pytest.raises(ValueError):
            md.read_contact(bad)


def test_distance_since_the_list_was_read():
    toulon, paris = {"lat": 43.146, "lon": 6.042}, {"lat": 48.85, "lon": 2.35}
    assert md.moved_km(toulon, toulon) == 0 and md.moved_km(toulon, {"lat": 43.12, "lon": 5.93, "note": ""}) < 10 < md.MOVED_KM < md.moved_km(toulon, paris)
    for unknown in (None, {}, {"lat": "x", "lon": 1}, {"lat": 43.0}):                  # inconnu : pas une raison de l'écarter
        assert md.moved_km(unknown, paris) == 0
    assert md.moved_km(toulon, None) == 0
