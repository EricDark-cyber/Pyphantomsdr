"""Ce que l'on sait des nœuds MeshCore : noms, positions, niveaux dans le temps.  Rien de Qt ici."""
from __future__ import annotations

import math
import statistics
import time

DAY = 86400.0
FIXED = ("répéteur", "serveur de salon", "capteur")          # installations fixes : gardées d'une session à l'autre si on le veut
FIELDS = ("id", "name", "type", "lat", "lon", "snr", "hops", "last", "count")


def same(a, b):
    """Vrai si ces deux identifiants peuvent être ceux du même nœud : l'un est le début de l'autre.  Un paquet ne donne que
    1 à 3 octets de la clé, une annonce la donne entière, et les anciens réglages en gardaient 4."""
    return a.startswith(b) or b.startswith(a)


class MeshPlaces:
    """Dernière annonce de chaque nœud MeshCore : son nom, et sa position s'il la donne.

    Un relais lointain ne s'annonce à travers le réseau que tous les deux jours environ (47 h d'usine) : les
    installations FIXES sont donc gardées 30 jours, et peuvent l'être d'une session à l'autre.  Un appareil porté par
    quelqu'un n'est montré que 24 h et n'est jamais enregistré.  Un nœud qui s'annonce de nouveau SANS position
    (son propriétaire l'a retirée) quitte la carte aussitôt.  Une installation fixe y revient si un paquet passe par elle
    et que l'annuaire public donne sa position : la carte dit alors que c'est l'annuaire qui parle."""

    LIMIT = 500

    def __init__(self, saved=None, directory=None, names=None):
        self.places = {}
        self.changes = 0
        self.directory = {}                                  # annuaire public (meshdirectory.py) : identifiant -> fiche
        self.names = {}                                      # noms donnés à la main : code (2 octets au moins) ou clé -> nom
        self.passed = {}                                     # relais de l'annuaire vus dans un trajet : identifiant -> dernière fois
        self.set_directory(directory)
        for code, name in names.items() if isinstance(names, dict) else []:
            if name and len(str(code)) >= 4:
                self.names[str(code)[:64]] = str(name)[:60]
        for item in saved if isinstance(saved, list) else []:
            try:
                located = item.get("lat") is not None
                place = {"id": str(item["id"])[:64], "name": str(item["name"])[:60], "type": str(item["type"]),
                         "lat": float(item["lat"]) if located else None, "lon": float(item["lon"]) if located else None,
                         "snr": None, "hops": None, "last": float(item["last"]), "count": 0}
                valid = math.isfinite(place["last"]) and (not located or (abs(place["lat"]) <= 90 and abs(place["lon"]) <= 180))
            except (AttributeError, KeyError, TypeError, ValueError):
                continue                                     # fichier de réglages modifié à la main ou abîmé
            if valid and place["type"] in FIXED:
                self.places[place["id"]] = place
        self.prune()

    def set_directory(self, nodes):
        """Remplace l'annuaire (liste de fiches : id, name, type, lat, lon)."""
        self.directory = {}
        for n in nodes if isinstance(nodes, list) else []:
            try:
                lat, lon = float(n["lat"]), float(n["lon"])
                if n["type"] in FIXED and abs(lat) <= 90 and abs(lon) <= 180:
                    ident = str(n["id"])[:64]
                    self.directory[ident] = {"id": ident, "name": str(n["name"])[:60], "type": n["type"], "lat": lat, "lon": lon}
            except (KeyError, TypeError, ValueError):
                continue
        self.passed = {i: t for i, t in self.passed.items() if i in self.directory}
        self.changes += 1

    def rename(self, code, name):
        """Nom donné à la main à un relais (vide : on revient au nom connu, ou au code).

        Il remplace celui que le relais portait, même donné sous une autre écriture : `5066` avant de connaître sa clé,
        la clé entière ensuite.  Sans cela, les deux noms se contrediraient et l'ancien reviendrait."""
        longer = [k for k in self.names if len(k) > len(code) and k.startswith(code)]
        for old in [k for k in self.names if code.startswith(k)] + (longer if len(longer) == 1 else []):
            del self.names[old]
        if name and len(code) >= 4:                          # un seul octet désignerait des dizaines de relais
            self.names[code] = name
        self.changes += 1

    def _listed(self, ident):
        """La fiche de l'annuaire pour ce nœud, ou None."""
        if ident in self.directory:
            return self.directory[ident]
        found = [card for i, card in self.directory.items() if same(i, ident)]
        return found[0] if len(found) == 1 else None

    def update(self, entries, now=None, codes=None):
        """Reprend les nœuds du décodeur (`NodeBook.entries`), et les codes des relais vus dans les trajets
        (`NodeBook.codes`) ; vrai si quelque chose a changé."""
        before = self.changes
        now = time.time() if now is None else now
        for code, when in list((codes or {}).items()):         # copie : le décodeur y ajoute depuis son propre fil
            place = self.relay(code) if len(code) >= 4 and now - when <= 30 * DAY else None
            if place is not None and place["listed"] and when > self.passed.get(place["listed"], 0.0):
                self.passed[place["listed"]] = when
                self.changes += 1
        for e in list(entries.values()):
            if e["type"] == "relais":
                continue                                     # relais jamais annoncé : ni nom, ni position
            if e["lat"] is None and e["type"] not in FIXED:
                self.changes += self.places.pop(e["id"], None) is not None
                continue
            place = {k: e[k] for k in FIELDS}
            if e["id"] not in self.places:                   # enregistré par une version qui coupait les clés : c'est lui
                for old in [i for i in self.places if e["id"].startswith(i)]:
                    del self.places[old]
            if self.places.get(e["id"]) != place:
                self.places[e["id"]] = place
                self.changes += 1
        self.prune(now)
        return self.changes != before

    def prune(self, now=None):
        now = time.time() if now is None else now
        old = [i for i, p in self.places.items() if now - p["last"] > (30 * DAY if p["type"] in FIXED else DAY)]
        extra = sorted(self.places, key=lambda i: self.places[i]["last"])[:max(len(self.places) - self.LIMIT, 0)]
        for ident in set(old + extra):
            del self.places[ident]
            self.changes += 1
        kept = sorted((i for i, when in self.passed.items() if now - when <= 30 * DAY), key=self.passed.get)[-self.LIMIT:]
        if len(kept) != len(self.passed):
            self.passed = {i: self.passed[i] for i in kept}
            self.changes += 1

    def points(self):
        """Les nœuds à placer sur la carte : ceux qui ont annoncé leur position, et les relais de l'annuaire par
        lesquels un paquet reçu est passé (pas tout l'annuaire)."""
        out = [dict(p, name=self.given_name(p["id"]) or p["name"], origin="annonce") for p in self.places.values() if p["lat"] is not None]
        for ident, when in self.passed.items():
            place = self.relay(ident)
            if place is not None and place["listed"] == ident:       # sinon il a annoncé sa position : il est déjà là
                out.append({"id": ident, "name": place["name"], "type": place["type"], "lat": place["lat"], "lon": place["lon"],
                            "snr": None, "hops": None, "last": when, "count": 0, "origin": "carte"})
        return out

    def saved(self):
        """Ce qui peut être enregistré : les installations fixes, et seulement ce qu'elles annoncent."""
        return [{k: p[k] for k in ("id", "name", "type", "lat", "lon", "last")} for p in self.places.values() if p["type"] in FIXED]

    # ------------------------------------------------------------ d'un code de relais à son nom
    def given_name(self, code):
        """Nom donné à la main à ce relais, ou None.  Le plus précis l'emporte : celui de sa clé, puis celui de son code."""
        if len(code) < 4:
            return None
        shorter = [k for k in self.names if code.startswith(k)]
        if shorter:
            return self.names[max(shorter, key=len)]
        longer = {n for k, n in self.names.items() if k.startswith(code)}
        return longer.pop() if len(longer) == 1 else None

    def relay(self, short):
        """L'installation fixe dont l'identifiant commence par ce code, s'il n'y en a qu'une ; sinon None.
        On cherche parmi celles qu'on a entendues s'annoncer, puis dans l'annuaire ; un nom donné à la main l'emporte.
        `origin` dit d'où vient le NOM (annonce, carte, main) ; `listed`, quelle fiche de l'annuaire donne la POSITION,
        ou None si c'est le relais lui-même, ou personne.

        Un paquet ne nomme ses relais que par le début de leur clé (1 à 3 octets).  Avec 2 octets, une confusion
        est très improbable ; avec 1 seul (256 codes possibles), elle ne l'est pas : `label` le signale."""
        place = None
        for origin, known in (("annonce", self.places), ("carte", self.directory)):
            found = [p for i, p in known.items() if p["type"] in FIXED and same(i, short)]
            if found:
                place = dict(found[0], origin=origin, listed=found[0]["id"] if origin == "carte" else None) if len(found) == 1 else None
                break
        if place is not None and place["lat"] is None:       # annoncé sans position : celle de l'annuaire, s'il l'a
            card = self._listed(place["id"])
            if card is not None:
                place.update(lat=card["lat"], lon=card["lon"], listed=card["id"])
        name = self.given_name(place["id"] if place else short)
        if name:
            place = dict(place or {"id": short, "type": "répéteur", "lat": None, "lon": None, "listed": None}, name=name, origin="main")
        return place

    def label(self, short, code=False):
        """« Relais Faron » pour 5066 si on le connaît, sinon le code ; `code` : garde aussi le code."""
        place = self.relay(short)
        if place is None:
            return short[:8]
        name = place["name"] + (" ?" if len(short) < 4 else "")
        return "%s (%s)" % (name, short[:8]) if code else name

    def complete(self, entries):
        """Les nœuds du décodeur, où un relais seulement connu par son code reçoit le nom et la position qu'il a
        annoncés à une autre occasion (session précédente, par exemple)."""
        out = {}
        for ident, e in list(entries.items()):
            if e["type"] != "relais":
                name = self.given_name(ident)
                out[ident] = dict(e, name=name) if name else e
                continue
            place = self.relay(ident) if len(ident) >= 4 else None
            out[ident] = e if place is None else dict(e, name=place["name"], type=place["type"], lat=place["lat"], lon=place["lon"], full=place["id"],
                                                            origin=place["origin"])
        return out


def route(entry, places, here=None):
    """Trajets d'un message pour la carte : pour chaque réception, les relais traversés, du premier au dernier, puis moi.

    L'émetteur n'y est pas : le message ne dit pas où il est.  Un relais inconnu (ou désigné par un seul octet, trop
    ambigu pour être placé) reste dans la liste sans position : la carte trace alors un pointillé par-dessus le trou."""
    paths = []
    for r in entry["receptions"][:8]:
        stops = []
        for short in r["hops"]:
            place = places.relay(short) if len(short) >= 4 else None
            stops.append({"name": places.label(short), "lat": place["lat"] if place else None, "lon": place["lon"] if place else None})
        if here is not None:
            stops.append({"name": "moi", "lat": here["lat"], "lon": here["lon"]})
        paths.append({"stops": stops, "direct": not r["hops"], "snr": r["snr"]})
    who = entry["author"] or "auteur inconnu"
    return {"title": "%s, %s : %s" % (entry["channel"], who, entry["text"][:80]), "paths": paths}


class LinkHistory:
    """Niveau de chaque nœud entendu EN DIRECT, au fil du temps : de quoi comparer deux antennes ou deux emplacements.
    En mémoire seulement, 24 heures au plus."""

    POINTS, NODES = 2000, 60

    def __init__(self):
        self.series = {}                                     # identifiant -> liste de (instant, niveau en dB)
        self.mark = None                                     # instant du repère (changement d'antenne...)
        self.changes = 0

    def add(self, when, ident, snr):
        if ident not in self.series:
            longer = [k for k in self.series if k.startswith(ident) and len(ident) >= 4]
            shorter = [k for k in self.series if ident.startswith(k) and len(k) >= 4]
            if len(longer) == 1:                             # même relais, déjà connu par son identifiant complet
                ident = longer[0]
            elif shorter:                                    # il vient de s'annoncer : son code devient un identifiant
                self.series[ident] = sorted(sum((self.series.pop(k) for k in shorter), []))
        points = self.series.setdefault(ident, [])
        points.append((when, float(snr)))
        del points[:-self.POINTS]
        for k in [k for k, v in self.series.items() if when - v[-1][0] > DAY]:
            del self.series[k]
        while len(self.series) > self.NODES:
            del self.series[min(self.series, key=lambda k: self.series[k][-1][0])]
        self.changes += 1

    def busiest(self, count=6):
        return sorted(self.series, key=lambda k: -len(self.series[k]))[:count]

    def stats(self, ident):
        """(nombre, médiane, minimum, maximum) en tout, puis (nombre, médiane) avant et après le repère."""
        points = self.series.get(ident, [])
        levels = [v for _, v in points]
        if not levels:
            return None
        out = {"count": len(levels), "median": statistics.median(levels), "low": min(levels), "high": max(levels), "before": None, "after": None}
        if self.mark is not None:
            for key, part in (("before", [v for t, v in points if t < self.mark]), ("after", [v for t, v in points if t >= self.mark])):
                out[key] = (len(part), statistics.median(part) if part else None)
        return out
