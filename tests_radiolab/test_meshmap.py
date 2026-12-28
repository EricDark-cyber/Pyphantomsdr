"""Carte MeshCore : positions gardées ou non, et page Leaflet."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "fakes"))
import fakeqt

fakeqt.install()
from radiolab import meshmap

NOW = 1_798_400_000.0


def node(ident, kind="répéteur", lat=43.1, lon=5.9, **k):
    return dict({"id": ident, "name": "Nom " + ident, "type": kind, "lat": lat, "lon": lon, "snr": None, "hops": 2, "count": 1,
                 "last": NOW, "signed": True}, **k)


def test_places_follow_the_announcements():
    places = meshmap.MeshPlaces()
    entries = {"aa": node("aa"), "bb": node("bb", "appareil"), "cc": node("cc", "relais", None, None), "dd": node("dd", lat=None, lon=None)}
    assert places.update(entries, NOW) and set(places.places) == {"aa", "bb"}      # ni les relais inconnus, ni les nœuds sans position
    assert not places.update(entries, NOW)                                         # rien de neuf
    assert set(places.points()[0]) == set(meshmap.FIELDS)
    entries["aa"] = node("aa", lat=43.2)
    assert places.update(entries, NOW) and places.places["aa"]["lat"] == 43.2
    entries["aa"] = node("aa", lat=None, lon=None)                                  # le propriétaire a retiré sa position
    assert places.update(entries, NOW) and set(places.places) == {"bb"}
    assert places.update({}, NOW) is False and set(places.places) == {"bb"}        # décodeur recréé : la carte garde ses nœuds


def test_only_fixed_nodes_are_saved_and_old_ones_leave():
    places = meshmap.MeshPlaces()
    places.update({"aa": node("aa"), "bb": node("bb", "appareil"), "ee": node("ee", "capteur"), "ff": node("ff", "serveur de salon"),
                   "gg": node("gg", "type 9")}, NOW)
    saved = places.saved()
    assert [p["id"] for p in saved] == ["aa", "ee", "ff"]                          # jamais un appareil porté par quelqu'un
    assert set(saved[0]) == {"id", "name", "type", "lat", "lon", "last"}
    places.prune(NOW + 2 * meshmap.DAY)
    assert set(places.places) == {"aa", "ee", "ff"}
    places.prune(NOW + 31 * meshmap.DAY)
    assert places.places == {}


def test_saved_places_come_back_and_bad_ones_are_ignored(monkeypatch):
    monkeypatch.setattr(meshmap.time, "time", lambda: NOW)
    good = {"id": "aa", "name": "Relais", "type": "répéteur", "lat": 43.1, "lon": 5.9, "last": NOW - 3600}
    bad = [dict(good, id="1", lat="x"), dict(good, id="2", lat=95), dict(good, id="3", lon=float("nan")), dict(good, id="4", type="appareil"),
           {"id": "5"}, "texte", None, dict(good, id="6", last=NOW - 40 * meshmap.DAY)]
    places = meshmap.MeshPlaces([good] + bad)
    assert list(places.places) == ["aa"] and places.places["aa"]["hops"] is None   # reçu lors d'une session précédente
    assert places.saved() == [good]
    assert meshmap.MeshPlaces({"pas": "une liste"}).places == {} and meshmap.MeshPlaces(None).places == {}
    many = {"%04x" % i: node("%04x" % i, last=NOW + i) for i in range(meshmap.MeshPlaces.LIMIT + 30)}
    places.update(many, NOW)
    assert len(places.places) == meshmap.MeshPlaces.LIMIT and "aa" not in places.places and "0000" not in places.places


def test_map_pages_respect_openstreetmap_rules():
    """Adresse imposée, crédit visible, logiciel nommé ; et aucun nom reçu par radio ne passe par du HTML."""
    assert re.match(r"PyPhantomSDR/\d", meshmap.USER_AGENT) and "github.com" in meshmap.USER_AGENT and "Mozilla" not in meshmap.USER_AGENT
    for name in ("mesh_map.html", "adsb_map.html"):
        with open(os.path.join(meshmap.ASSETS, name), encoding="utf-8") as f:
            page = f.read()
        assert "'https://tile.openstreetmap.org/{z}/{x}/{y}.png'" in page and "openstreetmap.org/copyright" in page, name
    with open(os.path.join(meshmap.ASSETS, "mesh_map.html"), encoding="utf-8") as f:
        page = f.read()
    assert "innerHTML" not in page and 'src="leaflet.js"' in page and "unpkg" not in page
    for name in ("leaflet.js", "leaflet.css"):
        assert os.path.exists(os.path.join(meshmap.ASSETS, name))


def test_a_broken_map_never_stops_the_receiver(monkeypatch, capsys):
    assert meshmap.web_view("mesh_map.html") is None                               # pas de WebEngine ici

    def broken(path, on_loaded):
        raise AttributeError("version de Qt sans ce réglage")
    monkeypatch.setattr(meshmap, "_web_view", broken)
    assert meshmap.web_view("mesh_map.html") is None and "Carte désactivée" in capsys.readouterr().err
