"""Lecture des paquets MeshCore transportés par la couche LoRa.

Le parseur s'arrête avant le chiffrement : il expose les hashes et la charge
chiffrée, sans inventer de message en clair.
"""
from __future__ import annotations

import struct
import time

from . import ed25519


ROUTE_TYPES = {
    0: "TRANSPORT_FLOOD",
    1: "FLOOD",
    2: "DIRECT",
    3: "TRANSPORT_DIRECT",
}
PAYLOAD_TYPES = {
    0x00: "REQ",
    0x01: "RESPONSE",
    0x02: "TXT_MSG",
    0x03: "ACK",
    0x04: "ADVERT",
    0x05: "GRP_TXT",
    0x06: "GRP_DATA",
    0x07: "ANON_REQ",
    0x08: "PATH",
    0x09: "TRACE",
    0x0A: "MULTIPART",
    0x0B: "CONTROL",
    0x0F: "RAW_CUSTOM",
}
WRAPPED_TYPES = {0x00, 0x01, 0x02, 0x08}
MAX_PAYLOAD = 184
MAX_PATH = 64
MESH_CORE_RADIO_PRESET = {
    "frequency_hz": 869_618_000,
    "bandwidth": 62_500,
    "spreading_factor": 8,
    "also": (7,),                       # écouté en même temps : réglage de plusieurs réseaux voisins (Portugal, par exemple)
    "cr": 8,
    "preamble": 32,                     # 32 jusqu'à SF8, 16 au-delà (code source de MeshCore)
    "path_hash_size": 2,
    "max_path_hops": 32,
}


# Réglages radio des réseaux MeshCore : nom, fréquence (Hz), largeur (Hz), SF, codage, SF écoutés en plus.
# Seul le premier a été vérifié sur l'air (Var, Airspy R2) ; les autres viennent des listes publiées par MeshCore
# et par les fabricants, et se vérifient dans l'application (Réglages radio).  Le codage n'a pas besoin d'être
# juste : il est lu dans l'en-tête de chaque trame.
RADIO_PRESETS = (
    ("Europe / Royaume-Uni, bande étroite (France)", 869_618_000, 62_500, 8, 8, (7,)),
    ("Europe / Royaume-Uni, longue portée", 869_525_000, 250_000, 11, 5, ()),
    ("Portugal", 869_618_000, 62_500, 7, 6, (8,)),
    ("États-Unis / Canada", 910_525_000, 62_500, 7, 5, ()),
    ("Australie", 916_575_000, 62_500, 7, 7, ()),
    ("Nouvelle-Zélande", 917_375_000, 62_500, 7, 5, ()),
)


def radio_preset(name):
    """Réglage radio de ce nom : dictionnaire (frequency_hz, bandwidth, spreading_factor, cr, preamble, also), ou None."""
    for label, frequency, bandwidth, sf, cr, also in RADIO_PRESETS:
        if label == name:
            return {"name": label, "frequency_hz": frequency, "bandwidth": bandwidth, "spreading_factor": sf, "cr": cr,
                    "preamble": 32 if sf <= 8 else 16, "also": tuple(also)}
    return None


def parse_packet(raw):
    """Retourne la structure d'un paquet MeshCore v1, ou None s'il est invalide."""
    data = bytes(raw)
    if len(data) < 2:
        return None
    header = data[0]
    version = (header >> 6) & 0x03
    if version != 0:
        return None
    route = header & 0x03
    payload_type = (header >> 2) & 0x0F
    offset = 1
    transport_codes = (0, 0)
    if route in (0, 3):
        if len(data) < offset + 4:
            return None
        transport_codes = struct.unpack_from("<HH", data, offset)
        offset += 4
    if offset >= len(data):
        return None
    path_length = data[offset]
    offset += 1
    hash_size = (path_length >> 6) + 1
    hash_count = path_length & 0x3F
    if hash_size == 4:
        return None
    path_bytes = hash_size * hash_count
    if path_bytes > MAX_PATH or offset + path_bytes >= len(data):
        return None
    path = data[offset:offset + path_bytes]
    offset += path_bytes
    payload = data[offset:]
    if not payload or len(payload) > MAX_PAYLOAD:
        return None
    packet = {
        "raw": data,
        "header": header,
        "version": version,
        "route": route,
        "route_name": ROUTE_TYPES[route],
        "payload_type": payload_type,
        "payload_type_name": PAYLOAD_TYPES.get(payload_type, "TYPE_%02X" % payload_type),
        "transport_codes": transport_codes,
        "path_length": path_length,
        "path_hash_size": hash_size,
        "path_hash_count": hash_count,
        "path": path,
        "payload": payload,
        "error": None,
    }
    if payload_type in WRAPPED_TYPES:
        if len(payload) < 4:
            packet["error"] = "payload trop court pour les hashes et le MAC"
        else:
            packet.update({
                "destination_hash": payload[0],
                "source_hash": payload[1],
                "cipher_mac": payload[2:4],
                "ciphertext": payload[4:],
                "encrypted": True,
            })
    elif payload_type in (0x05, 0x06):                       # groupe : 1 octet de canal, 2 de MAC, puis le message chiffré
        if len(payload) < 4:
            packet["error"] = "message de groupe incomplet"
        else:
            packet.update({"channel_hash": payload[0], "cipher_mac": payload[1:3], "ciphertext": payload[3:], "encrypted": True})
    elif payload_type == 0x07:                               # requête anonyme : destinataire, clé publique de l'émetteur, MAC
        if len(payload) < 36:
            packet["error"] = "requête anonyme incomplète"
        else:
            packet.update({"destination_hash": payload[0], "sender_key": payload[1:33], "cipher_mac": payload[33:35],
                           "ciphertext": payload[35:], "encrypted": True})
    elif payload_type == 0x04:
        packet["advert"] = parse_advert(payload)
        if packet["advert"] is None:
            packet["error"] = "annonce incomplète"
    elif payload_type == 0x03 and len(payload) < 4:
        packet["error"] = "ACK incomplet"
    elif payload_type == 0x09:
        packet["trace"] = parse_trace(packet)
        if packet["trace"] is None:
            packet["error"] = "trace incomplète"
    elif payload_type == 0x0B:
        packet["control"] = parse_control(payload)
    return packet


def _snr(byte):
    """Niveau noté par un nœud dans un paquet : un octet signé, en quarts de dB."""
    return (byte - 256 if byte > 127 else byte) / 4.0


def parse_trace(packet):
    """Trace de route (en clair) : le demandeur fixe la suite de relais à parcourir ; chaque relais qui la fait suivre
    y note le niveau auquel il l'a reçue.  Dans ce paquet, le « chemin » contient donc des niveaux, pas des relais."""
    payload = packet["payload"]
    if len(payload) < 9:
        return None
    tag, auth = struct.unpack_from("<II", payload, 0)
    size = 1 << (payload[8] & 0x03)
    route = [payload[i:i + size].hex() for i in range(9, len(payload) - size + 1, size)]
    return {"tag": tag, "auth": auth, "flags": payload[8], "route": route, "snr": [_snr(v) for v in packet["path"]][:len(route)]}


def parse_control(payload):
    """Paquet de contrôle en clair (jamais relayé) : recherche des répéteurs voisins, et leurs réponses."""
    kind = payload[0] & 0xF0
    if kind == 0x80 and len(payload) >= 6:
        return {"kind": "discover_req", "types": [NODE_TYPES[t] for t in range(1, 5) if payload[1] & (1 << t)],
                "tag": payload[2:6].hex()}
    if kind == 0x90 and len(payload) >= 14:
        node = payload[0] & 0x0F
        return {"kind": "discover_resp", "type_name": NODE_TYPES.get(node, "type %d" % node), "snr": _snr(payload[1]),
                "tag": payload[2:6].hex(), "key": payload[6:38]}
    return None


NODE_TYPES = {0: "nœud", 1: "appareil", 2: "répéteur", 3: "serveur de salon", 4: "capteur"}


def parse_advert(payload):
    """Annonce d'un nœud, émise en clair : clé publique (32 octets), date, signature (64), puis type, position et nom.

    La signature (Ed25519) porte sur la clé, la date et les 32 premiers octets de la suite ; `advert_signed` la
    vérifie.  `signed` vaut None tant que ce n'est pas fait."""
    if len(payload) < 100:
        return None
    advert = {"key": payload[:32], "timestamp": struct.unpack_from("<I", payload, 32)[0], "type": 0, "type_name": NODE_TYPES[0],
              "name": "", "lat": None, "lon": None, "signature": payload[36:100], "signed_data": payload[:36] + payload[100:132],
              "signed": None}
    data = payload[100:]
    if not data:
        return advert
    flags, at = data[0], 1
    advert["type"] = flags & 0x0F
    advert["type_name"] = NODE_TYPES.get(flags & 0x0F, "type %d" % (flags & 0x0F))
    if flags & 0x10:
        if len(data) < at + 8:
            return None
        lat, lon = struct.unpack_from("<ii", data, at)
        at += 8
        if (lat or lon) and abs(lat) <= 90_000_000 and abs(lon) <= 180_000_000:
            advert["lat"], advert["lon"] = lat / 1e6, lon / 1e6
    at += 2 * bool(flags & 0x20) + 2 * bool(flags & 0x40)
    if len(data) < at:
        return None
    if flags & 0x80:
        name = data[at:].split(b"\0")[0].decode("utf-8", "replace")
        advert["name"] = "".join(ch for ch in name if ch.isprintable())
    return advert


def advert_signed(advert):
    """Vrai si l'annonce est bien signée par la clé qu'elle annonce.  Une annonce contrefaite (un autre nom ou une
    autre position sous la clé de quelqu'un) ne passe pas ; une annonce RÉÉMISE telle quelle passe, c'est normal."""
    return ed25519.verify(advert["key"], advert["signed_data"], advert["signature"])


def packet_key(packet):
    """Ce qui identifie un paquet quel que soit le chemin suivi : chaque relais le réémet en allongeant le chemin."""
    trace = bytes([packet["path_length"]]) if packet["payload_type"] == 0x09 else b""
    return bytes([packet["payload_type"]]) + trace + packet["payload"]


def path_hops(packet):
    """Relais traversés, du premier au dernier : début (1 à 3 octets) de la clé publique de chacun, en hexadécimal."""
    size = packet["path_hash_size"]
    return [packet["path"][i:i + size].hex() for i in range(0, len(packet["path"]), size)]


class NodeBook:
    """Les nœuds entendus, en mémoire seulement : ceux qui s'ANNONCENT, et les relais qui répètent les paquets.

    Dans un paquet diffusé (« flood »), chaque relais ajoute son identifiant à la fin du chemin : le dernier est
    donc celui que l'on vient d'entendre.  Sans relais, c'est l'émetteur lui-même.  Le niveau reçu appartient à
    celui qu'on entend, jamais au nœud annoncé à travers un relais.  Les auteurs des messages ne sont pas relevés.

    Un nœud annoncé est désigné par sa clé publique ENTIÈRE : on peut fabriquer une clé qui commence comme celle d'un
    autre, et une annonce bien signée par cette clé prendrait sa place.  Un paquet dont l'annonce est mal signée est
    ignoré en entier.  Cela ne protège pas les chemins : MeshCore ne les signe dans aucun paquet."""

    LIMIT = 500
    NEAR = 3600.0                                            # une réception proche reste celle du tableau pendant une heure

    def __init__(self):
        self.entries = {}                                    # identifiant -> dictionnaire
        self.forged = 0                                      # annonces à la signature fausse, écartées
        self.codes = {}                                      # relais vus dans les trajets : code -> dernière fois
        self.levels = []                                     # réceptions directes : (instant, identifiant, niveau), à reprendre
        self.changes = 0                                     # augmente à chaque réception (pour rafraîchir l'affichage)

    def _touch(self, ident, now, **values):
        entry = self.entries.pop(ident, None) or {"id": ident, "name": ident, "type": "relais", "lat": None, "lon": None,
                                                  "snr": None, "hops": None, "near": now, "count": 0, "last": now, "signed": None}
        entry.update(values, last=now, count=entry["count"] + 1)
        self.entries[ident] = entry                          # remis à la fin : le plus récent est le dernier
        while len(self.entries) > self.LIMIT:
            self.entries.pop(next(iter(self.entries)))
        self.changes += 1

    def _relay(self, short):
        """Identifiant complet d'un relais, si un seul nœud annoncé commence ainsi ; sinon son identifiant court."""
        full = [i for i, e in self.entries.items() if e["type"] != "relais" and i.startswith(short)]
        return full[0] if len(full) == 1 else short

    def hear(self, packet, snr_db, now):
        if packet["route"] not in (0, 1) or packet["payload_type"] == 0x09 or packet["error"]:
            return                                           # route imposée ou trace : le chemin a un autre sens
        advert = packet.get("advert")
        if advert and advert.get("signed") is False:
            self.forged += 1                                 # signature fausse : rien n'en est retenu, pas même son chemin
            self.changes += 1
            return
        hops = path_hops(packet)
        for code in hops:
            self.codes.pop(code, None)
            self.codes[code] = now
        while len(self.codes) > self.LIMIT:
            self.codes.pop(next(iter(self.codes)))
        if advert:
            ident = advert["key"].hex()
            values = {"name": advert["name"] or ident[:8], "type": advert["type_name"], "lat": advert["lat"], "lon": advert["lon"],
                      "signed": advert.get("signed")}
            for short in [i for i, e in self.entries.items() if e["type"] == "relais" and len(i) >= 4 and ident.startswith(i)]:
                old = self.entries.pop(short)                # relais déjà entendu : on connaît maintenant son nom
                self.entries.setdefault(ident, dict(old, id=ident))
            # Niveau et distance décrivent la même réception : la plus proche de la dernière heure.  Un nœud entendu en
            # direct l'est encore une seconde plus tard, quand un relais répète son annonce.
            known = self.entries.get(ident)
            if known is None or known["hops"] is None or len(hops) <= known["hops"] or now - known["near"] > self.NEAR:
                values.update(hops=len(hops), snr=None if hops else snr_db, near=now)
            self._touch(ident, now, **values)
            if not hops:
                self._level(now, ident, snr_db)
        if hops:
            relay = self._relay(hops[-1])
            self._touch(relay, now, snr=snr_db, hops=0, near=now)
            self._level(now, relay, snr_db)

    def _level(self, now, ident, snr_db):
        if snr_db is not None:
            self.levels.append((now, ident, snr_db))
            del self.levels[:-2000]


def format_packet(packet, snr_db=None, copies=1, region="", note=""):
    """Une ligne par paquet : ce qui est en clair (en-tête, chemin, annonces), jamais le contenu chiffré."""
    if not packet:
        return ""
    parts = ["[MeshCore]", packet["payload_type_name"], packet["route_name"]]
    if snr_db is not None:
        parts.append("%+.0f dB" % snr_db)
    if copies > 1:
        parts.append("(%de réception du même paquet)" % copies)
    if note:
        parts.append(note)
    if region:
        parts.append("région=" + region)
    elif packet["route"] in (0, 3):
        parts.append("transport=%04X/%04X" % packet["transport_codes"])
    if packet["path_hash_count"]:
        size, hops = packet["path_hash_size"], path_hops(packet)
        shown = ">".join(hops[:8]) + (">…" if len(hops) > 8 else "")
        parts.append("path=%d x %d octet(s) %s" % (packet["path_hash_count"], size, shown))
    if packet["error"]:
        parts.append(packet["error"])
    elif packet.get("advert"):
        advert = packet["advert"]
        parts.append("%s « %s »" % (advert["type_name"], advert["name"] or advert["key"][:4].hex()))
        if advert["lat"] is not None:
            parts.append("%.5f, %.5f" % (advert["lat"], advert["lon"]))
        if advert.get("signed") is not None:
            parts.append("signature vérifiée" if advert["signed"] else "SIGNATURE FAUSSE : annonce contrefaite ou abîmée, écartée")
    elif packet.get("trace"):
        trace = packet["trace"]
        steps = ["%s (%+.0f dB)" % (hop, trace["snr"][i]) if i < len(trace["snr"]) else hop for i, hop in enumerate(trace["route"])]
        done = len(trace["snr"])
        parts.append("trace n° %08x : %s — %s" % (trace["tag"], " > ".join(steps[:12]) + (" > …" if len(steps) > 12 else ""),
                                                   "arrivée au bout" if done >= len(steps) else "%d relais passé%s sur %d" % (done, "s" if done > 1 else "", len(steps))))
    elif packet.get("control"):
        control = packet["control"]
        if control["kind"] == "discover_req":
            parts.append("recherche des voisins (%s) n° %s" % (", ".join(control["types"]) or "aucun type", control["tag"]))
        else:
            parts.append("réponse de %s %s à la recherche n° %s : il a reçu la demande à %+.0f dB" % (
                control["type_name"], control["key"][:4].hex(), control["tag"], control["snr"]))
    elif packet["payload_type"] in (0x05, 0x06):
        parts.append("canal=%02X message chiffré (%d octets)" % (packet["channel_hash"], len(packet["ciphertext"])))
    elif packet["payload_type"] == 0x07:
        parts.append("de=%s dst=%02X chiffré" % (packet["sender_key"][:4].hex(), packet["destination_hash"]))
    elif packet.get("encrypted"):
        parts.append("src=%02X dst=%02X" % (packet["source_hash"], packet["destination_hash"]))
        parts.append("message chiffré" if packet["payload_type"] == 0x02 else "chiffré (%d octets)" % len(packet["ciphertext"]))
    elif packet["payload_type"] == 0x03:
        parts.append("accusé de réception, code %s (le message concerné, privé, n'est pas lu)" % packet["payload"][:4].hex())
    else:
        parts.append("%d octets de payload" % len(packet["payload"]))
    return " ".join(parts) + "\n"


class ChatLog:
    """Les messages de canal lus, pour la liste de l'interface : un message par ligne, ses répétitions par les relais
    regroupées dessous.  En mémoire seulement (le journal sur disque est tenu à part, si on le demande)."""

    LIMIT = 300

    def __init__(self):
        self.entries = {}                                    # clé du paquet -> dictionnaire, le plus récent en dernier
        self.changes = 0
        self.serial = 0

    def add(self, key, message, packet, snr_db, region="", now=None):
        """Note une réception ; rend l'entrée, et True si c'est la première fois que ce message est entendu."""
        now = time.time() if now is None else now
        hops = path_hops(packet)
        entry = self.entries.get(key)
        first = entry is None
        if first:
            author, colon, text = message["text"].partition(": ")
            if not colon:
                author, text = "", message["text"]
            self.serial += 1
            entry = {"serial": self.serial, "heard": now, "sent": message["timestamp"], "channel": message["channel"],
                     "author": author, "text": text, "region": region, "receptions": []}
            self.entries[key] = entry
            while len(self.entries) > self.LIMIT:
                self.entries.pop(next(iter(self.entries)))
        entry["receptions"].append({"hops": hops, "snr": snr_db, "time": now})
        del entry["receptions"][:-20]
        self.changes += 1
        return entry, first

    def channels(self):
        """Noms des canaux qui ont des messages, dans l'ordre de leur première apparition."""
        return list(dict.fromkeys(e["channel"] for e in self.entries.values()))
