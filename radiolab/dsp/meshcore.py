"""Lecture des paquets MeshCore transportés par la couche LoRa.

Le parseur s'arrête avant le chiffrement : il expose les hashes et la charge
chiffrée, sans inventer de message en clair.
"""
from __future__ import annotations

import struct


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
    return packet


NODE_TYPES = {0: "nœud", 1: "appareil", 2: "répéteur", 3: "serveur de salon", 4: "capteur"}


def parse_advert(payload):
    """Annonce d'un nœud, émise en clair : clé publique (32 octets), date, signature (64), puis type, position et nom.

    La signature (Ed25519) n'est pas vérifiée : une annonce peut donc être contrefaite."""
    if len(payload) < 100:
        return None
    advert = {"key": payload[:32], "timestamp": struct.unpack_from("<I", payload, 32)[0], "type": 0, "type_name": NODE_TYPES[0],
              "name": "", "lat": None, "lon": None}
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
    celui qu'on entend, jamais au nœud annoncé à travers un relais.  Les auteurs des messages ne sont pas relevés."""

    LIMIT = 500

    def __init__(self):
        self.entries = {}                                    # identifiant -> dictionnaire
        self.changes = 0                                     # augmente à chaque réception (pour rafraîchir l'affichage)

    def _touch(self, ident, now, **values):
        entry = self.entries.pop(ident, None) or {"id": ident, "name": ident, "type": "relais", "lat": None, "lon": None,
                                                  "snr": None, "hops": None, "count": 0, "last": now}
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
        hops = path_hops(packet)
        advert = packet.get("advert")
        if advert:
            ident = advert["key"][:4].hex()
            values = {"name": advert["name"] or ident, "type": advert["type_name"], "lat": advert["lat"], "lon": advert["lon"], "hops": len(hops)}
            if not hops:
                values["snr"] = snr_db
            for short in [i for i, e in self.entries.items() if e["type"] == "relais" and len(i) >= 4 and ident.startswith(i)]:
                old = self.entries.pop(short)                # relais déjà entendu : on connaît maintenant son nom
                values.setdefault("snr", old["snr"])
                self.entries.setdefault(ident, dict(old, id=ident))
            self._touch(ident, now, **values)
        if hops:
            self._touch(self._relay(hops[-1]), now, snr=snr_db, hops=0)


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
    elif packet["payload_type"] in (0x05, 0x06):
        parts.append("canal=%02X message chiffré (%d octets)" % (packet["channel_hash"], len(packet["ciphertext"])))
    elif packet["payload_type"] == 0x07:
        parts.append("de=%s dst=%02X chiffré" % (packet["sender_key"][:4].hex(), packet["destination_hash"]))
    elif packet.get("encrypted"):
        parts.append("src=%02X dst=%02X" % (packet["source_hash"], packet["destination_hash"]))
        parts.append("message chiffré" if packet["payload_type"] == 0x02 else "chiffré (%d octets)" % len(packet["ciphertext"]))
    elif packet["payload_type"] == 0x03:
        parts.append("checksum=%s" % packet["payload"][:4].hex())
    else:
        parts.append("%d octets de payload" % len(packet["payload"]))
    return " ".join(parts) + "\n"
