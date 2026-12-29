"""Annuaire des relais MeshCore : la liste publique de la carte officielle (https://map.meshcore.io).

Un paquet ne nomme ses relais que par le début de leur clé, et un relais lointain ne s'annonce que tous les deux jours
environ.  Cette liste, remplie par les propriétaires et par des stations volontaires, donne leurs noms tout de suite.

Elle n'est lue que lorsque l'utilisateur le demande, une fois, puis gardée.  On n'en retient que les installations
FIXES (répéteurs, salons, capteurs) proches de lui : les appareils portés par des personnes sont ignorés, et la
proximité évite les confusions (deux relais du monde entier peuvent commencer par les deux mêmes octets).
"""
from __future__ import annotations

import gzip
import json
import math
import re
import urllib.parse
import urllib.request

URLS = ("https://map.meshcore.io/api/v1/nodes", "https://map.meshcore.dev/api/v1/nodes")
USER_AGENT = "PyPhantomSDR/1.0 (+https://github.com/EricDark-cyber/Pyphantomsdr)"
MAX_BYTES = 120 * 1024 * 1024
RADIUS_KM = 200.0
MOVED_KM = 50.0                                              # au-delà, la liste lue ne couvre plus assez les alentours
TYPES = {2: "répéteur", 3: "serveur de salon", 4: "capteur"}


def distance_km(lat1, lon1, lat2, lon2):
    a, b = math.radians(lat1), math.radians(lat2)
    h = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(min(h, 1.0)))


def moved_km(there, here):
    """Distance entre l'endroit où l'annuaire a été lu et ma position ; 0 si l'un des deux n'est pas connu."""
    try:
        return distance_km(float(there["lat"]), float(there["lon"]), here["lat"], here["lon"])
    except (KeyError, TypeError, ValueError):
        return 0.0


def _first(node, *names):
    return next((node[n] for n in names if node.get(n) is not None), None)


def clean_name(name):
    return " ".join("".join(ch if ch.isprintable() else " " for ch in str(name)).split())[:60]


def parse(data, here, radius_km=RADIUS_KM):
    """Les installations fixes à moins de `radius_km` de `here`, d'après le JSON de la carte."""
    nodes = json.loads(data)
    if isinstance(nodes, dict):
        nodes = _first(nodes, "nodes", "data", "contacts")
    if not isinstance(nodes, list):
        raise ValueError("réponse inattendue de la carte MeshCore")
    out = {}
    for node in nodes:
        try:
            key = str(_first(node, "public_key", "pk")).lower()
            kind = TYPES[int(_first(node, "type", "t"))]
            name = clean_name(_first(node, "adv_name", "n", "name") or "")
            lat, lon = float(_first(node, "lat", "adv_lat", "latitude")), float(_first(node, "lon", "adv_lon", "longitude"))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue                                         # appareil porté par quelqu'un, ou fiche incomplète
        if not re.fullmatch(r"[0-9a-f]{64}", key) or not name or not (abs(lat) <= 90 and abs(lon) <= 180) or (lat == 0 and lon == 0):
            continue
        if distance_km(here["lat"], here["lon"], lat, lon) <= radius_km:
            out[key] = {"id": key, "name": name, "type": kind, "lat": round(lat, 6), "lon": round(lon, 6)}
    return list(out.values())


def download(here, urls=URLS, opener=None):
    """Lit la liste et rend les relais proches.  Lève OSError ou ValueError si aucune adresse ne répond comme prévu."""
    opener = opener or urllib.request.urlopen
    error = None
    for url in urls:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "gzip"})
            with opener(request, timeout=60) as answer:
                stream = gzip.GzipFile(fileobj=answer) if (answer.headers.get("Content-Encoding") or "").lower() == "gzip" else answer
                data = stream.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("liste trop longue")
            return parse(data, here)
        except (OSError, EOFError, ValueError) as e:         # (URLError et HTTPError sont des OSError)
            error = e
    raise error if isinstance(error, (OSError, ValueError)) else ValueError(str(error))


def read_contact(text):
    """Ce que l'utilisateur a saisi pour nommer un relais : un nom, ou un lien meshcore://contact/add?... (QR code de
    l'application).  Rend {name} ou {id, name, type}."""
    text = str(text).strip()
    if not text.lower().startswith("meshcore://"):
        return {"name": clean_name(text)}
    url = urllib.parse.urlsplit(text)
    if (url.netloc.lower(), url.path.lower().rstrip("/")) != ("contact", "/add"):
        raise ValueError("ce lien MeshCore n'est pas un contact")
    query = urllib.parse.parse_qs(url.query)
    key, name = query.get("public_key", [""])[0].lower(), clean_name(query.get("name", [""])[0])
    if not re.fullmatch(r"[0-9a-f]{64}", key) or not name:
        raise ValueError("lien de contact MeshCore incomplet")
    kind = query.get("type", ["2"])[0]
    return {"id": key, "name": name, "type": TYPES.get(int(kind) if kind.isdigit() else 2, "répéteur")}
