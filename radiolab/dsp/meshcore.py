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
    "cr": 8,
    "preamble": 32,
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
    elif payload_type == 0x03 and len(payload) < 4:
        packet["error"] = "ACK incomplet"
    return packet


def format_packet(packet):
    """Formate les métadonnées sans prétendre déchiffrer le contenu."""
    if not packet:
        return ""
    parts = ["[MeshCore]", packet["payload_type_name"], packet["route_name"]]
    if packet["route"] in (0, 3):
        parts.append("transport=%04X/%04X" % packet["transport_codes"])
    if packet["path_hash_count"]:
        parts.append("path=%d x %d octet(s)" % (packet["path_hash_count"], packet["path_hash_size"]))
    if packet.get("encrypted"):
        parts.append("src=%02X dst=%02X" % (packet["source_hash"], packet["destination_hash"]))
    if packet["error"]:
        parts.append(packet["error"])
    elif packet["payload_type"] == 0x02:
        parts.append("message chiffré" if packet.get("encrypted") else "message")
    elif packet["payload_type"] == 0x03:
        parts.append("checksum=%s" % packet["payload"][:4].hex())
    else:
        parts.append("%d octets de payload" % len(packet["payload"]))
    return " ".join(parts) + "\n"
