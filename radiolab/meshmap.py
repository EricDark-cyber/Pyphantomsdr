"""Positions des nœuds MeshCore, pour la carte (`mapwindow.py`).  Rien de Qt ici."""
from __future__ import annotations

import math
import time

DAY = 86400.0
FIXED = ("répéteur", "serveur de salon", "capteur")          # installations fixes : gardées d'une session à l'autre si on le veut
FIELDS = ("id", "name", "type", "lat", "lon", "snr", "hops", "last", "count")


class MeshPlaces:
    """Dernière position annoncée par chaque nœud MeshCore.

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
                place = {"id": str(item["id"])[:16], "name": str(item["name"])[:60], "type": str(item["type"]), "lat": float(item["lat"]),
                         "lon": float(item["lon"]), "snr": None, "hops": None, "last": float(item["last"]), "count": 0}
            except (KeyError, TypeError, ValueError):
                continue                                     # fichier de réglages modifié à la main ou abîmé
            if place["type"] in FIXED and all(map(math.isfinite, (place["lat"], place["lon"], place["last"]))) \
                    and abs(place["lat"]) <= 90 and abs(place["lon"]) <= 180:
                self.places[place["id"]] = place
        self.prune()

    def update(self, entries, now=None):
        """Reprend les nœuds du décodeur (`NodeBook.entries`) ; vrai si la carte doit être refaite."""
        before = self.changes
        for e in list(entries.values()):
            if e["type"] == "relais":
                continue                                     # relais jamais annoncé : ni nom, ni position
            if e["lat"] is None:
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
        return [dict(p) for p in self.places.values()]

    def saved(self):
        """Ce qui peut être enregistré : les installations fixes, et seulement ce qu'elles annoncent."""
        return [{k: p[k] for k in ("id", "name", "type", "lat", "lon", "last")} for p in self.places.values() if p["type"] in FIXED]
