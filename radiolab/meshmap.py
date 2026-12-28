"""Ce que l'on sait des nœuds MeshCore : noms, positions, niveaux dans le temps.  Rien de Qt ici."""
from __future__ import annotations

import math
import statistics
import time

DAY = 86400.0
FIXED = ("répéteur", "serveur de salon", "capteur")          # installations fixes : gardées d'une session à l'autre si on le veut
FIELDS = ("id", "name", "type", "lat", "lon", "snr", "hops", "last", "count")


class MeshPlaces:
    """Dernière annonce de chaque nœud MeshCore : son nom, et sa position s'il la donne.

    Un relais lointain ne s'annonce à travers le réseau que tous les deux jours environ (47 h d'usine) : les
    installations FIXES sont donc gardées 30 jours, et peuvent l'être d'une session à l'autre.  Un appareil porté par
    quelqu'un n'est montré que 24 h et n'est jamais enregistré.  Un nœud qui s'annonce de nouveau SANS position
    (son propriétaire l'a retirée) quitte la carte aussitôt."""

    LIMIT = 500

    def __init__(self, saved=None):
        self.places = {}
        self.changes = 0
        for item in saved if isinstance(saved, list) else []:
            try:
                located = item.get("lat") is not None
                place = {"id": str(item["id"])[:16], "name": str(item["name"])[:60], "type": str(item["type"]),
                         "lat": float(item["lat"]) if located else None, "lon": float(item["lon"]) if located else None,
                         "snr": None, "hops": None, "last": float(item["last"]), "count": 0}
                valid = math.isfinite(place["last"]) and (not located or (abs(place["lat"]) <= 90 and abs(place["lon"]) <= 180))
            except (AttributeError, KeyError, TypeError, ValueError):
                continue                                     # fichier de réglages modifié à la main ou abîmé
            if valid and place["type"] in FIXED:
                self.places[place["id"]] = place
        self.prune()

    def update(self, entries, now=None):
        """Reprend les nœuds du décodeur (`NodeBook.entries`) ; vrai si quelque chose a changé."""
        before = self.changes
        for e in list(entries.values()):
            if e["type"] == "relais":
                continue                                     # relais jamais annoncé : ni nom, ni position
            if e["lat"] is None and e["type"] not in FIXED:
                self.changes += self.places.pop(e["id"], None) is not None
                continue
            place = {k: e[k] for k in FIELDS}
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

    def points(self):
        """Les nœuds à placer sur la carte."""
        return [dict(p) for p in self.places.values() if p["lat"] is not None]

    def saved(self):
        """Ce qui peut être enregistré : les installations fixes, et seulement ce qu'elles annoncent."""
        return [{k: p[k] for k in ("id", "name", "type", "lat", "lon", "last")} for p in self.places.values() if p["type"] in FIXED]

    # ------------------------------------------------------------ d'un code de relais à son nom
    def relay(self, short):
        """L'installation fixe dont l'identifiant commence par ce code, s'il n'y en a qu'une ; sinon None.

        Un paquet ne nomme ses relais que par le début de leur clé (1 à 3 octets).  Avec 2 octets, une confusion
        est très improbable ; avec 1 seul (256 codes possibles), elle ne l'est pas : `label` le signale."""
        found = [p for i, p in self.places.items() if p["type"] in FIXED and i.startswith(short)]
        return found[0] if len(found) == 1 else None

    def label(self, short, code=False):
        """« Relais Faron » pour 5066 si on le connaît, sinon le code ; `code` : garde aussi le code."""
        place = self.relay(short)
        if place is None:
            return short
        name = place["name"] + (" ?" if len(short) < 4 else "")
        return "%s (%s)" % (name, short) if code else name

    def complete(self, entries):
        """Les nœuds du décodeur, où un relais seulement connu par son code reçoit le nom et la position qu'il a
        annoncés à une autre occasion (session précédente, par exemple)."""
        out = {}
        for ident, e in entries.items():
            place = self.relay(ident) if e["type"] == "relais" and len(ident) >= 4 else None
            out[ident] = e if place is None else dict(e, name=place["name"], type=place["type"], lat=place["lat"], lon=place["lon"], full=place["id"])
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
