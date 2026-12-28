"""Canaux de groupe MeshCore : lecture des messages avec une clé que l'on POSSÈDE.

Un message de groupe est chiffré (AES-128) avec la clé du canal, et porte deux octets de contrôle (HMAC-SHA256).
Trois sortes de canaux :

  - « Public » : sa clé est publiée dans la documentation de MeshCore et installée dans tous les appareils ;
  - « #nom » : la clé se calcule à partir du nom (SHA-256), que l'on doit connaître ; la documentation prévient
    qu'un tel canal n'est pas privé ;
  - privé : la clé est donnée par celui qui a créé le canal.

Rien n'est deviné ni essayé au hasard : seuls les canaux indiqués par l'utilisateur sont lus.  Les messages
directs (d'une personne à une autre) ne sont pas traités : ils demandent la clé privée d'un des deux appareils.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import struct
import time
from functools import lru_cache
from urllib.parse import parse_qsl, urlsplit

# canaux publics du guide de démarrage MeshCore Var / Toulon (région fr-pac), dans son ordre
GUIDE_HASHTAGS = ("#emergency", "#info", "#meteo", "#test", "#paca", "#var", "#toulon")
# régions du même guide, puis les autres régions françaises (codes ISO 3166-2 en minuscules)
REGIONS = ("eu", "fr", "fr-est", "fr-sud", "fr-sudest", "fr-pac", "fr-83", "tln", "fr-nord", "fr-ouest", "fr-nordest", "fr-nordouest",
           "fr-sudouest", "fr-centre", "fr-ara", "fr-bfc", "fr-bre", "fr-cvl", "fr-20r", "fr-ges", "fr-hdf", "fr-idf", "fr-nor", "fr-naq",
           "fr-occ", "fr-pdl")
PUBLIC_KEY = bytes.fromhex("8b3387e9c5cdea6ac9e5edbaa115cd72")     # clé publiée : docs/faq.md de MeshCore


# --------------------------------------------------------------------------------------------- AES-128 (FIPS 197)
def _xtime(a):
    return ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else a << 1


def _mul(a, b):
    out = 0
    while b:
        if b & 1:
            out ^= a
        a, b = _xtime(a), b >> 1
    return out


@lru_cache(maxsize=1)
def _tables():
    """Table de substitution, son inverse, et les produits utiles au déchiffrement."""
    sbox = [0] * 256
    p = q = 1
    while True:                                              # p parcourt le corps, q est son inverse
        p = p ^ _xtime(p)
        q ^= (q << 1) & 0xFF
        q ^= (q << 2) & 0xFF
        q ^= (q << 4) & 0xFF
        if q & 0x80:
            q ^= 0x09
        x = q
        for shift in (1, 2, 3, 4):
            x ^= ((q << shift) | (q >> (8 - shift))) & 0xFF
        sbox[p] = x ^ 0x63
        if p == 1:
            break
    sbox[0] = 0x63
    inverse = [0] * 256
    for i, v in enumerate(sbox):
        inverse[v] = i
    return sbox, inverse, {k: [_mul(v, k) for v in range(256)] for k in (9, 11, 13, 14)}


@lru_cache(maxsize=32)
def _round_keys(key):
    sbox = _tables()[0]
    words = [list(key[i:i + 4]) for i in range(0, 16, 4)]
    rcon = 1
    for i in range(4, 44):
        word = list(words[-1])
        if i % 4 == 0:
            word = [sbox[v] for v in word[1:] + word[:1]]
            word[0] ^= rcon
            rcon = _xtime(rcon)
        words.append([a ^ b for a, b in zip(words[i - 4], word)])
    return [sum(words[i:i + 4], []) for i in range(0, 44, 4)]


def aes128_decrypt(key, data):
    """Déchiffre des blocs de 16 octets indépendants (mode ECB, celui de MeshCore)."""
    if len(key) != 16 or len(data) % 16:
        raise ValueError("clé de 16 octets et données par blocs de 16 octets")
    _, inverse, mul = _tables()
    m9, m11, m13, m14 = (mul[k] for k in (9, 11, 13, 14))
    keys = _round_keys(bytes(key))
    out = bytearray()
    for at in range(0, len(data), 16):
        s = [a ^ b for a, b in zip(data[at:at + 16], keys[10])]
        for r in range(9, -1, -1):
            s = [inverse[s[(i - 4 * (i % 4)) % 16]] ^ keys[r][i] for i in range(16)]     # décalage des lignes, substitution, clé
            if r:
                mixed = []
                for c in range(0, 16, 4):
                    a, b, d, e = s[c:c + 4]
                    mixed += [m14[a] ^ m11[b] ^ m13[d] ^ m9[e], m9[a] ^ m14[b] ^ m11[d] ^ m13[e],
                              m13[a] ^ m9[b] ^ m14[d] ^ m11[e], m11[a] ^ m13[b] ^ m9[d] ^ m14[e]]
                s = mixed
        out += bytes(s)
    return bytes(out)


# --------------------------------------------------------------------------------------------- canaux
class Channel:
    def __init__(self, name, key):
        key = bytes(key)
        if len(key) not in (16, 32):
            raise ValueError("une clé de canal fait 16 ou 32 octets")
        self.name, self.key = str(name), key
        self.hash = hashlib.sha256(key).digest()[0]          # octet annoncé en clair devant chaque message

    def open(self, mac, ciphertext):
        """Texte en clair (octets), ou None si le message n'a pas été écrit avec cette clé."""
        if not ciphertext or len(ciphertext) % 16:
            return None
        check = hmac.new(self.key.ljust(32, b"\0"), ciphertext, hashlib.sha256).digest()[:2]
        return aes128_decrypt(self.key[:16], ciphertext) if hmac.compare_digest(check, bytes(mac)) else None


def public_channel():
    return Channel("Public", PUBLIC_KEY)


def hashtag_channel(name):
    """Canal « #nom » : la clé est le début du SHA-256 du nom, dièse compris."""
    name = "#" + name.strip().lstrip("#")
    return Channel(name, hashlib.sha256(name.encode("utf-8")).digest()[:16])


def parse_key(text):
    """Clé en hexadécimal (32 ou 64 caractères) ou en base64, comme l'affichent les applications MeshCore."""
    text = text.strip()
    try:
        key = bytes.fromhex(text)
    except ValueError:
        try:
            key = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            key = b""
    if len(key) not in (16, 32):
        raise ValueError("clé illisible : 32 caractères hexadécimaux, ou base64")
    return key


def parse_channels(public=True, hashtags="", private=""):
    """Réglages de l'interface -> (canaux, erreurs).  `hashtags` : « #un, #deux » ; `private` : « nom=clé ; nom=clé »,
    ou des liens de partage « meshcore://channel/add?... »."""
    channels, errors = [public_channel()] if public else [], []
    for name in hashtags.replace(";", ",").replace(" ", ",").split(","):
        if name.strip("# "):
            channels.append(hashtag_channel(name))
    for item in private.replace("\n", ";").split(";"):
        if not item.strip():
            continue
        if item.strip().lower().startswith("meshcore://"):   # lien de partage (contenu du QR code) : ...?name=...&secret=...
            fields = dict(parse_qsl(urlsplit(item.strip()).query))
            item = "%s=%s" % (fields.get("name", "").replace("=", " "), fields.get("secret", ""))
        name, sep, key = item.partition("=")
        try:
            if not sep:
                raise ValueError("écrire nom=clé")
            channels.append(Channel(name.strip() or "privé", parse_key(key)))
        except ValueError as e:
            errors.append("%s : %s" % (name.strip()[:20] if sep else "canal privé", e))
    # un canal écrit deux fois (bouton du guide puis saisie à la main) n'est gardé qu'une fois
    kept = {}
    for c in channels:
        kept.setdefault((c.name, c.key), c)
    return list(kept.values()), errors


def region_code(name, packet):
    """Code de région que porterait ce paquet s'il était limité à la région `name` : deux octets de contrôle du
    contenu, calculés avec une clé tirée du nom (public) de la région."""
    key = hashlib.sha256(("#" + name.strip().lstrip("#")).encode("utf-8")).digest()[:16]
    code = struct.unpack("<H", hmac.new(key, bytes([packet["payload_type"]]) + packet["payload"], hashlib.sha256).digest()[:2])[0]
    return {0x0000: 0x0001, 0xFFFF: 0xFFFE}.get(code, code)                # deux valeurs réservées


def packet_region(packet, names=REGIONS):
    """Région d'un paquet : son nom s'il est parmi `names`, « inconnue (code) » sinon, "" si le paquet n'en a pas."""
    if packet["route"] not in (0, 3) or not packet["transport_codes"][0]:
        return ""
    code = packet["transport_codes"][0]
    for name in names:
        if region_code(name, packet) == code:
            return name
    return "inconnue (%04X)" % code


def parse_regions(text):
    """Régions connues, précédées de celles ajoutées par l'utilisateur (séparées par des virgules)."""
    mine = [n.strip("# ").lower() for n in text.replace(";", ",").replace(" ", ",").split(",") if n.strip("# ")]
    return tuple(dict.fromkeys(mine + list(REGIONS)))


def open_group_text(packet, channels):
    """Message de groupe lisible avec l'un des `channels` : dictionnaire (canal, date, texte), ou None."""
    if packet.get("payload_type") != 0x05 or not packet.get("encrypted"):
        return None
    for channel in channels:
        if channel.hash != packet["channel_hash"]:
            continue
        plain = channel.open(packet["cipher_mac"], packet["ciphertext"])
        if plain is None or len(plain) < 5 or plain[4] >> 2:           # autre clé, ou autre chose que du texte simple
            continue
        text = plain[5:].split(b"\0")[0].decode("utf-8", "replace")
        text = "".join(ch if ch.isprintable() else " " for ch in text).strip()
        return {"channel": channel.name, "timestamp": struct.unpack_from("<I", plain)[0], "text": text}
    return None


# Types de données de groupe réservés par des applications (liste publiée par MeshCore, docs/number_allocations.md).
DATA_APPS = ((0x0100, 0x0100, "MeshCore Open"), (0x0110, 0x011F, "Ripple"), (0x0120, 0x0120, "MCO Advanced"), (0x0130, 0x013F, "StreamSensor"),
             (0x0140, 0x0140, "Nelos"), (0x0150, 0x0150, "Road Events"), (0x0160, 0x0160, "Knit"), (0x0170, 0x0170, "MeshTrax"),
             (0x0180, 0x0180, "meshseq"), (0x0190, 0x0190, "Meshage"), (0xFF00, 0xFFFF, "essais"))


def open_group_data(packet, channels):
    """Données de groupe (GRP_DATA) d'un de mes canaux : dictionnaire (canal, type, application, données), ou None.
    Le contenu a le format de l'application qui l'émet : il est montré tel quel."""
    if packet.get("payload_type") != 0x06 or not packet.get("encrypted"):
        return None
    for channel in channels:
        plain = channel.open(packet["cipher_mac"], packet["ciphertext"]) if channel.hash == packet["channel_hash"] else None
        if plain is None or len(plain) < 3 or plain[2] > len(plain) - 3:
            continue
        kind = plain[0] | plain[1] << 8
        app = next((name for low, high, name in DATA_APPS if low <= kind <= high), "")
        return {"channel": channel.name, "type": kind, "app": app, "data": plain[3:3 + plain[2]]}
    return None


def format_group_data(data, packet, snr_db=None, copies=1, region="", note=""):
    text = "données de groupe, type %04x%s, %d octets : %s" % (data["type"], " (%s)" % data["app"] if data["app"] else "", len(data["data"]), data["data"].hex(" "))
    return format_group_text({"channel": data["channel"], "timestamp": None, "text": text}, packet, snr_db, copies, region, note)


def format_group_text(message, packet, snr_db=None, copies=1, region="", note=""):
    """Une ligne lisible ; les répétitions du même message par les relais tiennent en une ligne courte."""
    level = "" if snr_db is None else "%+.0f dB" % snr_db
    size, path = packet["path_hash_size"], packet["path"]
    hops = [path[i:i + size].hex() for i in range(0, len(path), size)]
    route = "reçu en direct" if not hops else "relayé par " + " > ".join(hops[:8]) + (" …" if len(hops) > 8 else "")
    if copies > 1:
        return "    ↳ même message, %de réception, %s\n" % (copies, ", ".join(p for p in (route, level, note) if p))
    region = "région " + region if region else "sans région"
    sent = "" if message["timestamp"] is None else time.strftime("%H:%M:%S  ", time.localtime(message["timestamp"]))
    return "[%s] %s%s   (%s)\n" % (message["channel"], sent, message["text"], ", ".join(p for p in (region, route, level, note) if p))
