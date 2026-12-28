"""Carte MeshCore : positions gardées ou non."""
from radiolab import meshmap

NOW = 1_798_400_000.0


def node(ident, kind="répéteur", lat=43.1, lon=5.9, **k):
    return dict({"id": ident, "name": "Nom " + ident, "type": kind, "lat": lat, "lon": lon, "snr": None, "hops": 2, "count": 1,
                 "last": NOW, "signed": True}, **k)


def test_places_follow_the_announcements():
    places = meshmap.MeshPlaces()
    entries = {"aa": node("aa"), "bb": node("bb", "appareil"), "cc": node("cc", "relais", None, None), "dd": node("dd", lat=None, lon=None)}
    assert places.update(entries, NOW) and set(places.places) == {"aa", "bb", "dd"}       # un relais jamais annoncé n'a rien à montrer
    assert [p["id"] for p in places.points()] == ["aa", "bb"]                      # sans position : connu par son nom, pas sur la carte
    del entries["dd"], places.places["dd"]
    assert not places.update(entries, NOW)                                         # rien de neuf
    assert set(places.points()[0]) == set(meshmap.FIELDS) | {"origin"}
    entries["aa"] = node("aa", lat=43.2)
    assert places.update(entries, NOW) and places.places["aa"]["lat"] == 43.2
    entries["aa"] = node("aa", lat=None, lon=None)                                  # le propriétaire a retiré sa position
    assert places.update(entries, NOW) and [p["id"] for p in places.points()] == ["bb"]
    entries["bb"] = node("bb", "appareil", lat=None, lon=None)
    assert places.update(entries, NOW) and set(places.places) == {"aa"}            # un appareil sans position n'est pas retenu du tout
    entries["bb"] = node("bb", "appareil"); places.update(entries, NOW)
    assert places.update({}, NOW) is False and set(places.places) == {"aa", "bb"}        # décodeur recréé : la carte garde ses nœuds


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


def test_relay_codes_become_names():
    places = meshmap.MeshPlaces()
    places.update({i: node(i, k, name=n, **p) for i, k, n, p in (
        ("50661122", "répéteur", "Relais Faron", {}), ("65a40000", "répéteur", "Relais Coudon", {"lat": None, "lon": None}),
        ("a1b20000", "répéteur", "Un", {}), ("a1b2ffff", "capteur", "Deux", {}), ("77880000", "appareil", "Mobile", {}))}, NOW)
    assert places.label("5066") == "Relais Faron" and places.label("5066", code=True) == "Relais Faron (5066)"
    assert places.label("50") == "Relais Faron ?"                                  # un seul octet : confusion possible, signalée
    assert places.label("a1b2") == "a1b2" and places.label("1234") == "1234"       # deux candidats, ou aucun : le code reste
    assert places.label("7788") == "7788"                                          # un appareil n'est pas un relais
    entries = {"5066": node("5066", "relais", None, None, snr=-4.0), "bb": node("bb")}
    full = places.complete(entries)
    assert (full["5066"]["name"], full["5066"]["type"], full["5066"]["full"], full["5066"]["snr"]) == ("Relais Faron", "répéteur", "50661122", -4.0)
    assert full["bb"] is entries["bb"] and entries["5066"]["name"] == "Nom 5066"   # l'original n'est pas touché
    again = meshmap.MeshPlaces([dict(p, last=p["last"]) for p in places.saved()])
    assert {p["id"] for p in places.saved()} == {"50661122", "65a40000", "a1b20000", "a1b2ffff"} and again is not None


def test_route_of_a_message():
    places = meshmap.MeshPlaces()
    places.update({"50661122": node("50661122", name="Relais Faron"), "65a40000": node("65a40000", name="Coudon", lat=None, lon=None)}, NOW)
    entry = {"channel": "#var", "author": "4EUB", "text": "x" * 200, "receptions": [
        {"hops": ["65a4", "9999", "5066"], "snr": -1.0, "time": NOW}, {"hops": [], "snr": 44.0, "time": NOW}, {"hops": ["50"], "snr": 2.0, "time": NOW}]}
    r = meshmap.route(entry, places, {"lat": 43.15, "lon": 6.04})
    assert r["title"].startswith("#var, 4EUB : xxx") and len(r["title"]) < 110
    first, direct, short = r["paths"]
    assert [s["name"] for s in first["stops"]] == ["Coudon", "9999", "Relais Faron", "moi"]
    assert [s["lat"] for s in first["stops"]] == [None, None, 43.1, 43.15]          # nom connu sans position, inconnu, placé, moi
    assert direct == {"stops": [{"name": "moi", "lat": 43.15, "lon": 6.04}], "direct": True, "snr": 44.0}
    assert short["stops"][0] == {"name": "Relais Faron ?", "lat": None, "lon": None}      # un octet : trop ambigu pour être placé
    assert meshmap.route(dict(entry, author=""), places)["paths"][1]["stops"] == []


def test_link_history():
    h = meshmap.LinkHistory()
    assert h.stats("5066") is None
    for i, v in enumerate((-6.0, -4.0, -5.0)):
        h.add(NOW + i, "5066", v)
    h.mark = NOW + 10
    h.add(NOW + 20, "50661122", 1.0)                             # il vient de s'annoncer : une seule courbe
    h.add(NOW + 21, "5066", 3.0)                                 # et son code la rejoint
    h.add(NOW + 22, "65a4", -9.0)
    assert h.busiest() == ["50661122", "65a4"] and len(h.series["50661122"]) == 5
    s = h.stats("50661122")
    assert (s["count"], s["median"], s["low"], s["high"]) == (5, -4.0, -6.0, 3.0)
    assert s["before"] == (3, -5.0) and s["after"] == (2, 2.0) and h.stats("65a4")["before"] == (0, None)
    h.add(NOW + 2 * meshmap.DAY, "77", 0.0)                      # plus d'un jour sans nouvelle : oublié
    assert list(h.series) == ["77"]
    for i in range(80):
        h.add(NOW + 3 * meshmap.DAY + i, "%04x" % (i + 0x8000), 0.0)
    assert len(h.series) == h.NODES


def test_directory_and_given_names():
    card = lambda i, name, **k: dict({"id": i, "name": name, "type": "répéteur", "lat": 43.2, "lon": 6.0}, **k)
    places = meshmap.MeshPlaces(None, [card("5066abcd", "Annuaire A"), card("65a40000", "Annuaire B"), card("99990001", "x"), card("99990002", "y"),
                                       {"id": "abîmée"}, card("11110000", "Mobile", type="appareil")])
    assert set(places.directory) == {"5066abcd", "65a40000", "99990001", "99990002"}      # jamais un appareil
    assert places.label("5066") == "Annuaire A" and places.relay("5066")["origin"] == "carte" and places.label("9999") == "9999"
    # sur la carte : seulement les relais par lesquels un paquet est passé, pas tout l'annuaire
    assert places.points() == []
    assert places.update({}, NOW, codes={"5066": NOW - 5, "9999": NOW, "50": NOW, "7777": NOW}) and not places.update({}, NOW, codes={"5066": NOW - 5})
    (point,) = places.points()
    assert (point["id"], point["origin"], point["last"], point["hops"]) == ("5066abcd", "carte", NOW - 5, None)
    assert places.saved() == []                                                   # l'annuaire est gardé à part
    # une vraie annonce l'emporte sur l'annuaire
    places.update({"5066abcd": node("5066abcd", name="Annoncé", lat=43.3)}, NOW)
    assert places.relay("5066")["origin"] == "annonce" and places.label("5066") == "Annoncé"
    assert [(p["name"], p["origin"], p["lat"]) for p in places.points()] == [("Annoncé", "annonce", 43.3)]
    # annoncé sans position : celle de l'annuaire complète
    places.update({"65a40000": node("65a40000", name="B annoncé", lat=None, lon=None)}, NOW)
    assert (places.relay("65a4")["name"], places.relay("65a4")["lat"]) == ("B annoncé", 43.2)
    # et un nom donné à la main l'emporte sur tout ; vide, il s'efface
    places.rename("5066", "Mon relais"); places.rename("7777", "Inconnu nommé")
    assert places.label("5066") == places.label("5066abcd") == "Mon relais" and places.points()[0]["name"] == "Mon relais"
    assert places.relay("7777")["lat"] is None and places.label("7777", code=True) == "Inconnu nommé (7777)"
    assert places.complete({"5066abcd": node("5066abcd")})["5066abcd"]["name"] == "Mon relais"
    assert meshmap.MeshPlaces(None, None, dict(places.names)).label("5066") == "Mon relais"
    places.rename("5066", ""); assert places.label("5066") == "Annoncé"
    assert meshmap.MeshPlaces(None, "abîmé", ["abîmé"]).directory == {}
