import hashlib
import struct

import numpy as np

from radiolab.dsp import ed25519, lora
from radiolab.dsp import meshcore
from radiolab.dsp.meshcore import MESH_CORE_RADIO_PRESET, NodeBook, format_packet, parse_packet
from radiolab.dsp.receiver import Receiver


def _packet(route=1, payload_type=2, path=b"", hash_size=1, payload=b"\x01\x02\x03\x04"):
    header = (payload_type << 2) | route
    raw = bytes([header])
    if route in (0, 3):
        raw += struct.pack("<HH", 0x1234, 0x5678)
    count = len(path) // hash_size
    raw += bytes([((hash_size - 1) << 6) | count]) + path + payload
    return raw


def test_parse_meshcore_packet_and_encrypted_text():
    payload = bytes([0x11, 0x22, 0x33, 0x44]) + b"ciphertext"
    raw = _packet(path=b"\xaa\xbb\xcc\xdd", hash_size=2, payload=payload)
    packet = parse_packet(raw)
    assert packet is not None
    assert packet["payload_type_name"] == "TXT_MSG"
    assert packet["route_name"] == "FLOOD"
    assert packet["path_hash_size"] == 2 and packet["path_hash_count"] == 2
    assert packet["path"] == b"\xaa\xbb\xcc\xdd"
    assert packet["source_hash"] == 0x22 and packet["destination_hash"] == 0x11
    assert packet["ciphertext"] == b"ciphertext" and packet["encrypted"]
    text = format_packet(packet)
    assert "MeshCore" in text and "TXT_MSG" in text and "chiffré" in text
    assert "src=22 dst=11" in text


def test_transport_codes_and_invalid_packets():
    packet = parse_packet(_packet(route=0, payload=b"\x01\x02\x03\x04"))
    assert packet["transport_codes"] == (0x1234, 0x5678)
    assert parse_packet(bytes([0x40, 0, 1])) is None
    assert parse_packet(bytes([0x09, 0xC0, 1])) is None
    assert parse_packet(_packet(path=b"\x00" * 66, hash_size=2)) is None
    assert parse_packet(b"\x09") is None


def test_radiolib_coding_rate_and_automatic_preamble():
    wave = lora.encode_lora_packet(b"hello", spreading_factor=7, cr=8, has_crc=True, preamble=32)
    decoder = lora.LoRaDecoder(125000, spreading_factor=7, cr=8, preamble="auto")
    decoder.process(wave)
    decoder.flush()
    assert len(decoder.events) == 1
    assert decoder.events[0]["payload"] == b"hello"
    assert decoder.events[0]["cr"] == 4 and decoder.events[0]["crc_ok"] is True


def test_meshcore_receiver_preset_decodes_packet():
    payload = bytes([0x11, 0x22, 0x33, 0x44]) + b"test"
    raw = _packet(path=b"\xaa\xbb\xcc\xdd", hash_size=2, payload=payload)
    receiver = Receiver(2_500_000)
    receiver.set_mode("LORA_MESH")
    decoder = receiver.digi
    assert decoder.sf == MESH_CORE_RADIO_PRESET["spreading_factor"]
    assert decoder.bw == MESH_CORE_RADIO_PRESET["bandwidth"]
    assert decoder.cr == 4 and decoder.preamble == 32 and decoder.meshcore
    wave = lora.encode_lora_packet(raw, fs=receiver.fs_in, bandwidth=62_500,
                                   spreading_factor=8, cr=8, has_crc=True, preamble=32)
    wave = np.concatenate([wave, np.zeros(int(receiver.fs_in * 0.05), dtype=np.complex64)])
    for position in range(0, len(wave), 5000):
        receiver.process(wave[position:position + 5000])
    assert len(decoder.events) == 1
    event = decoder.events[0]
    assert event["payload"] == raw and event["crc_ok"] is True
    assert event["meshcore"]["payload_type_name"] == "TXT_MSG"
    assert event["meshcore"]["path_hash_size"] == 2
    assert "[MeshCore]" in event["message"] and "chiffré" in event["message"]


def test_pyphantom_meshcore_mode_exposes_iq():
    from pyphantom.dsp import Demodulator
    demod = Demodulator(250000, mode="LORA_MESH")
    assert demod.bw == 62_500
    demod.process(np.zeros(2048, dtype=np.complex64))
    assert demod.analysis_iq is not None
    assert demod.analysis_rate == demod.fs_demod
    assert np.all(demod.analysis_iq == 0)


def sign(seed, message):
    """Clé publique et signature Ed25519 (RFC 8032) : pour fabriquer les annonces d'essai.  Le logiciel, lui, ne sait
    que vérifier."""
    h = hashlib.sha512(seed).digest()
    a = (int.from_bytes(h[:32], "little") & ((1 << 254) - 8)) | (1 << 254)
    public = ed25519._bytes(ed25519._mul(a, ed25519.BASE))
    r = int.from_bytes(hashlib.sha512(h[32:] + message).digest(), "little") % ed25519.ORDER
    point = ed25519._bytes(ed25519._mul(r, ed25519.BASE))
    k = int.from_bytes(hashlib.sha512(point + public + message).digest(), "little") % ed25519.ORDER
    return public, point + ((r + k * a) % ed25519.ORDER).to_bytes(32, "little")


SEED = bytes(range(32))
NODE = sign(SEED, b"")[0].hex()                               # identifiant du nœud d'essai : sa clé publique


def advert(name="Relais d'essai", kind=2, lat=49.44, lon=1.1, flags=0x90, seed=SEED):
    """Annonce signée, comme en émet un vrai nœud."""
    data = bytes([flags | kind])
    if flags & 0x10:
        data += struct.pack("<ii", round(lat * 1e6), round(lon * 1e6))
    if flags & 0x80:
        data += name.encode()
    stamp = struct.pack("<I", 1_798_000_000)
    public = sign(seed, b"")[0]
    return public + stamp + sign(seed, public + stamp + data[:32])[1] + data


def test_advert_group_and_anonymous_request():
    packet = parse_packet(_packet(payload_type=4, payload=advert()))
    assert packet["advert"]["name"] == "Relais d'essai" and packet["advert"]["type_name"] == "répéteur"
    assert abs(packet["advert"]["lat"] - 49.44) < 1e-6 and abs(packet["advert"]["lon"] - 1.1) < 1e-6
    assert "répéteur « Relais d'essai » 49.44000, 1.10000" in format_packet(packet, snr_db=-3.2) and "-3 dB" in format_packet(packet, snr_db=-3.2)
    bare = parse_packet(_packet(payload_type=4, payload=advert(flags=0x80, kind=1)))["advert"]
    assert bare["lat"] is None and bare["type_name"] == "appareil"
    assert parse_packet(_packet(payload_type=4, payload=advert(lat=0.0, lon=0.0)))["advert"]["lat"] is None      # position vide
    assert parse_packet(_packet(payload_type=4, payload=advert(lat=120.0)))["advert"]["lat"] is None             # impossible
    assert parse_packet(_packet(payload_type=4, payload=advert()[:80]))["error"] == "annonce incomplète"
    assert "\n" not in parse_packet(_packet(payload_type=4, payload=advert(name="a\nb\x1b[31m")))["advert"]["name"]
    group = parse_packet(_packet(payload_type=5, payload=b"\x11\xaa\xbb" + bytes(32)))
    assert group["channel_hash"] == 0x11 and "canal=11 message chiffré (32 octets)" in format_packet(group)
    anon = parse_packet(_packet(payload_type=7, payload=b"\x42" + bytes(range(32)) + b"\x01\x02" + bytes(16)))
    assert anon["destination_hash"] == 0x42 and "de=00010203 dst=42" in format_packet(anon)
    assert packet["advert"]["signed"] is None and "signature" not in format_packet(packet)      # pas encore vérifiée : rien n'est dit


def test_relayed_copies_and_nodes():
    """Le même paquet répété par deux relais : reconnu comme une copie, bien que son chemin s'allonge."""
    decoder = lora.LoRaDecoder(125000, bandwidth=62500, spreading_factor=8, meshcore=True)
    out = []
    for path in (b"", b"\xaa", b"\xaa\xbb"):
        raw = _packet(payload_type=4, path=path, payload=advert())
        out += decoder.process(lora.encode_lora_packet(raw, fs=125000, bandwidth=62500, spreading_factor=8, cr=8, has_crc=True, preamble=32))
        out += decoder.process(np.zeros(20000, dtype=np.complex64))
    assert [e["copies"] for e in decoder.events] == [1, 2, 3] and len(out) == 3
    assert "réception du même paquet" not in out[0] and "(3e réception du même paquet)" in out[2] and "aa>bb" in out[2]
    nodes = decoder.nodes
    assert set(nodes) == {NODE, "aa", "bb"} and nodes[NODE]["name"] == "Relais d'essai" and nodes[NODE]["signed"] is True
    assert nodes[NODE]["count"] == 3 and nodes[NODE]["hops"] == 0 and nodes[NODE]["snr"] is not None and nodes["aa"]["type"] == nodes["bb"]["type"] == "relais"
    assert "signature vérifiée" in out[0] and len(decoder.signatures) == 1      # vérifiée une fois, pas à chaque copie


def test_node_book():
    """Le niveau appartient à celui qu'on entend ; un relais prend son nom quand il s'annonce."""
    book = NodeBook()
    text = lambda path, route=1: parse_packet(_packet(route=route, payload_type=5, path=path, hash_size=2, payload=b"\x11" + bytes(34)))
    book.hear(text(b""), 17.0, 100.0)                            # message reçu en direct : son auteur n'est pas relevé
    assert book.entries == {}
    book.hear(text(b"\x50\x66"), -4.0, 101.0)
    book.hear(text(b"\x12\x34\x50\x66"), -6.0, 102.0)           # seul le DERNIER relais est celui qu'on entend
    assert list(book.entries) == ["5066"] and book.entries["5066"]["snr"] == -6.0 and book.entries["5066"]["count"] == 2
    book.hear(text(b"\x77\x88", route=2), 3.0, 103.0)            # route imposée : le chemin reste à faire
    assert list(book.entries) == ["5066"]
    key = b"\x50\x66" + bytes(30)
    data = key + advert(name="Relais du Faron")[32:]
    book.hear(parse_packet(_packet(payload_type=4, path=b"\x12\x34", hash_size=2, payload=data)), 5.0, 104.0)
    assert set(book.entries) == {key.hex(), "1234"}
    node = book.entries[key.hex()]
    assert (node["name"], node["type"], node["hops"], node["snr"], node["count"]) == ("Relais du Faron", "répéteur", 0, -6.0, 3)      # entendu en direct, bien que son annonce soit venue par un autre
    book.hear(text(b"\x50\x66"), -3.0, 105.0)                    # désormais reconnu par son nom
    assert set(book.entries) == {key.hex(), "1234"} and node is not None
    assert book.entries[key.hex()]["snr"] == -3.0 and book.entries[key.hex()]["hops"] == 0
    for i in range(NodeBook.LIMIT + 50):
        book.hear(text(struct.pack(">H", i)), 0.0, 200.0 + i)
    assert len(book.entries) == NodeBook.LIMIT


def test_sf7_and_sf8_at_the_same_time():
    raw = _packet(payload_type=5, path=b"\xaa\xbb", hash_size=2, payload=b"\x11" + bytes(34))
    receiver = Receiver(2_500_000)
    receiver.set_mode("LORA_MESH")
    assert receiver.digi.status().startswith("LoRa : SF7 et SF8, 62.5 kHz, MeshCore")
    decoder = lora.LoRaDecoder(125000, bandwidth=62500, spreading_factor=8, meshcore=True, also=(7, 8))
    rng = np.random.default_rng(5)
    parts = [np.zeros(30000, dtype=np.complex64)]
    for sf, cr in ((8, 8), (7, 5), (8, 8), (7, 5)):
        parts += [lora.encode_lora_packet(raw, 125000, 62500, sf, cr, True, 32), np.zeros(9000, dtype=np.complex64)]
    x = np.concatenate(parts)
    x = x + 0.7 * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    out = []
    for i in range(0, len(x), 5000):
        out += decoder.process(x[i:i + 5000].astype(np.complex64))
    out += decoder.flush()
    assert sorted(e["sf"] for e in decoder.events) == [7, 7, 8, 8] and len(out) == 4 and decoder.damaged == 0
    assert sorted(e["copies"] for e in decoder.events) == [1, 2, 3, 4]       # une seule mémoire pour les deux
    assert sum("SF7" in m for m in out) == 2 and not any("SF8" in m for m in out)


def _torsion():
    """Un point d'ordre 8 : un point quelconque de la courbe, multiplié par l'ordre premier."""
    for y in range(2, 200):
        point = ed25519._point(y.to_bytes(32, "little"))
        if point is not None:
            t = ed25519._mul(ed25519.ORDER, point)
            if not ed25519._same(ed25519._mul(4, t), ed25519.ZERO):
                return t


def _challenge(r, public, message):
    return int.from_bytes(hashlib.sha512(r + public + message).digest(), "little") % ed25519.ORDER


def test_keys_that_nobody_owns_sign_nothing():
    """Les 8 points d'ordre petit, donnés comme clé publique, laissaient passer des signatures fabriquées sans secret :
    toujours pour l'identité, une fois sur 2 à 8 pour les autres."""
    t = _torsion()
    small = [ed25519._bytes(ed25519._mul(k, t)) for k in range(8)]
    assert len(set(small)) == 8 and small[0] == b"\x01" + bytes(31)
    for public in small:
        for n in range(1, 25):
            message, r = b"annonce %d" % n, ed25519._bytes(ed25519._mul(n, ed25519.BASE))
            assert not ed25519.verify(public, message, r + n.to_bytes(32, "little"))
            assert not any(ed25519.verify(public, message, point + bytes(32)) for point in small[:3])


def test_keys_and_points_outside_the_prime_subgroup_are_refused():
    t, add, mul, write, base = _torsion(), ed25519._add, ed25519._mul, ed25519._bytes, ed25519.BASE
    a, r, message = 123456789, 987654321, b"annonce"
    scalar = lambda k: ((r + k * a) % ed25519.ORDER).to_bytes(32, "little")
    clean, point = write(mul(a, base)), write(mul(r, base))
    assert ed25519.verify(clean, message, point + scalar(_challenge(point, clean, message)))
    # clé juste, plus un point d'ordre 8 : passait une fois sur huit
    mixed = write(add(mul(a, base), t))
    for n in range(24):
        text = b"annonce %d" % n
        assert not ed25519.verify(mixed, text, point + scalar(_challenge(point, mixed, text)))
    # R décalé de même : l'équation « avec facteur 8 » l'accepterait, celle-ci non, comme le firmware
    shifted = write(add(mul(r, base), t))
    assert not ed25519.verify(clean, message, shifted + scalar(_challenge(shifted, clean, message)))
    # R nul : aucun signataire normal ne le produit (il livrerait sa clé secrète)
    zero = write(ed25519.ZERO)
    assert not ed25519.verify(clean, message, zero + (_challenge(zero, clean, message) * a % ed25519.ORDER).to_bytes(32, "little"))


def test_only_one_way_to_write_a_signature():
    public, signature = sign(SEED, b"annonce")
    assert ed25519.verify(public, b"annonce", signature) and not ed25519.verify(public, b"annonce.", signature)
    s = int.from_bytes(signature[32:], "little")
    assert not ed25519.verify(public, b"annonce", signature[:32] + (s + ed25519.ORDER).to_bytes(32, "little"))      # même nombre, écrit autrement
    assert ed25519._point((ed25519.P + 1).to_bytes(32, "little")) is None                                          # y au-delà de p
    assert ed25519._point((1 | 1 << 255).to_bytes(32, "little")) is None                                           # « moins zéro »
    assert ed25519._point((2).to_bytes(32, "little")) is None                                                      # hors de la courbe
    for bad in ((ed25519.P + 1).to_bytes(32, "little"), (2).to_bytes(32, "little"), b"\xff" * 32):
        assert not ed25519.verify(bad, b"annonce", signature) and not ed25519.verify(public, b"annonce", bad + signature[32:])


def test_ed25519_official_vectors():
    """RFC 8032, section 7.1 : clé secrète, clé publique, message, signature."""
    vectors = (
        ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
         "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
        ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
         "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
        ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7", "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
         "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"))
    for secret, public, message, signature in vectors:
        public, message, signature = (bytes.fromhex(v) for v in (public, message, signature))
        assert sign(bytes.fromhex(secret), message) == (public, signature)
        assert ed25519.verify(public, message, signature)
        assert not ed25519.verify(public, message + b"x", signature)
        assert not ed25519.verify(public, message, signature[:32] + bytes([signature[32] ^ 1]) + signature[33:])
        assert not ed25519.verify(public, message, bytes([signature[0] ^ 4]) + signature[1:])
        assert not ed25519.verify(bytes([public[0] ^ 1]) + public[1:], message, signature)
    assert not ed25519.verify(bytes(32), b"", bytes(64)) and not ed25519.verify(b"court", b"", bytes(64))
    assert not ed25519.verify(vectors and bytes.fromhex(vectors[0][1]), b"", b"\xff" * 64)      # nombre hors limites


def test_forged_advert_is_set_aside():
    """Une annonce qui porte la clé d'un nœud mais un autre nom (ou une autre position) : la signature ne colle
    plus.  Elle est signalée, et n'entre ni dans la liste des nœuds ni sur la carte."""
    good = advert(name="Relais du Faron")
    forged = good[:100] + advert(name="Relais du Baou")[100:]              # la signature de l'un, le contenu de l'autre
    assert meshcore.advert_signed(parse_packet(_packet(payload_type=4, payload=good))["advert"]) is True
    assert meshcore.advert_signed(parse_packet(_packet(payload_type=4, payload=forged))["advert"]) is False
    long = advert(name="Un nom de relais vraiment très long, plus de trente-deux octets")      # signé sur ses 32 premiers octets
    assert meshcore.advert_signed(parse_packet(_packet(payload_type=4, payload=long))["advert"]) is True
    decoder = lora.LoRaDecoder(125000, bandwidth=62500, spreading_factor=8, meshcore=True)
    out = []
    for payload in (forged, good, forged):
        raw = _packet(payload_type=4, payload=payload)
        out += decoder.process(lora.encode_lora_packet(raw, fs=125000, bandwidth=62500, spreading_factor=8, cr=8, has_crc=True, preamble=32))
        out += decoder.process(np.zeros(20000, dtype=np.complex64))
    assert "SIGNATURE FAUSSE" in out[0] and "Relais du Baou" in out[0] and "signature vérifiée" in out[1] and "SIGNATURE FAUSSE" in out[2]
    assert list(decoder.nodes) == [NODE] and decoder.nodes[NODE]["name"] == "Relais du Faron" and decoder.nodes[NODE]["signed"] is True
    assert decoder.book.forged == 2 and "2 annonces à la signature fausse" in decoder.status()


def test_trace_control_and_ack_are_shown_in_clear():
    # trace : le demandeur veut passer par a1, b2 puis c3 ; deux relais l'ont déjà fait suivre et ont noté leur niveau
    payload = struct.pack("<II", 0x1A2B3C4D, 0) + b"\x00" + bytes.fromhex("a1b2c3")
    packet = parse_packet(_packet(route=2, payload_type=9, path=struct.pack("bb", 22, -13), payload=payload))
    assert packet["trace"] == {"tag": 0x1A2B3C4D, "auth": 0, "flags": 0, "route": ["a1", "b2", "c3"], "snr": [5.5, -3.25]}
    line = format_packet(packet, snr_db=4.0)
    assert "TRACE DIRECT +4 dB" in line and "trace n° 1a2b3c4d : a1 (+6 dB) > b2 (-3 dB) > c3 — 2 relais passés sur 3" in line
    done = parse_packet(_packet(route=2, payload_type=9, path=struct.pack("bbb", 22, -13, 8), payload=payload))
    assert "c3 (+2 dB) — arrivée au bout" in format_packet(done)
    wide = struct.pack("<II", 7, 0) + b"\x01" + bytes.fromhex("a1b2c3d4")                   # identifiants de 2 octets
    assert parse_packet(_packet(route=2, payload_type=9, payload=wide))["trace"]["route"] == ["a1b2", "c3d4"]
    assert parse_packet(_packet(route=2, payload_type=9, payload=b"\x01\x02\x03"))["error"] == "trace incomplète"
    book = NodeBook()
    book.hear(packet, 4.0, 1.0)                                  # les niveaux d'une trace ne sont pas des relais
    assert book.entries == {}
    # contrôle : recherche des répéteurs voisins, puis la réponse de l'un d'eux
    ask = parse_packet(_packet(route=2, payload_type=11, payload=bytes([0x81, 1 << 2]) + bytes.fromhex("0badcafe") + bytes(4)))
    assert ask["control"] == {"kind": "discover_req", "types": ["répéteur"], "tag": "0badcafe"}
    assert "recherche des voisins (répéteur) n° 0badcafe" in format_packet(ask)
    answer = parse_packet(_packet(route=2, payload_type=11, payload=bytes([0x92, 0xF4]) + bytes.fromhex("0badcafe") + bytes(range(0x50, 0x58))))
    assert answer["control"]["snr"] == -3.0 and answer["control"]["key"][:4].hex() == "50515253"
    assert "réponse de répéteur 50515253 à la recherche n° 0badcafe : il a reçu la demande à -3 dB" in format_packet(answer)
    other = parse_packet(_packet(route=2, payload_type=11, payload=b"\x10\x00\x01"))
    assert other["control"] is None and "3 octets de payload" in format_packet(other)
    # accusé de réception : un code, rien d'autre (il renvoie à un message privé, que l'on ne lit pas)
    ack = parse_packet(_packet(payload_type=3, payload=bytes.fromhex("deadbeef")))
    assert "accusé de réception, code deadbeef" in format_packet(ack)


def test_radio_presets():
    names = [p[0] for p in meshcore.RADIO_PRESETS]
    assert len(set(names)) == len(names) and names[0].endswith("(France)")
    france = meshcore.radio_preset(names[0])
    assert {k: france[k] for k in ("frequency_hz", "bandwidth", "spreading_factor", "cr", "preamble", "also")} == {
        k: MESH_CORE_RADIO_PRESET[k] for k in ("frequency_hz", "bandwidth", "spreading_factor", "cr", "preamble", "also")}
    wide = meshcore.radio_preset("Europe / Royaume-Uni, longue portée")
    assert (wide["frequency_hz"], wide["bandwidth"], wide["spreading_factor"], wide["preamble"]) == (869_525_000, 250_000, 11, 16)
    assert meshcore.radio_preset("inconnu") is None
    for name in names:                                           # chaque réglage se règle vraiment sur le récepteur
        preset = meshcore.radio_preset(name)
        receiver = Receiver(2_500_000)
        receiver.set_mode("LORA_MESH")
        receiver.set_lora_config("LORA_MESH", preset["bandwidth"], preset["spreading_factor"], preset["cr"], preset["preamble"], True, also=preset["also"])
        d = receiver.digi
        assert (d.bw, d.sf, sorted(o.sf for o in d.others)) == (preset["bandwidth"], preset["spreading_factor"], sorted(preset["also"])), name
        assert receiver.hi - receiver.lo >= preset["bandwidth"]


def test_chat_log_folds_the_relayed_copies():
    from radiolab.dsp.meshcore import ChatLog
    log = ChatLog()
    packet = lambda path: parse_packet(_packet(payload_type=5, path=path, hash_size=2, payload=b"\x11" + bytes(34)))
    message = {"channel": "#test", "timestamp": 1_798_392_432, "text": "FR83-Eric-T-Deck: essai : un, deux"}
    entry, first = log.add(b"k1", message, packet(b""), 17.0, "fr-pac", now=100.0)
    assert first and (entry["channel"], entry["author"], entry["text"], entry["region"]) == ("#test", "FR83-Eric-T-Deck", "essai : un, deux", "fr-pac")
    again, first = log.add(b"k1", message, packet(b"\x50\x66"), -4.0, "fr-pac", now=101.0)
    assert not first and again is entry and [r["hops"] for r in entry["receptions"]] == [[], ["5066"]]
    other, first = log.add(b"k2", {"channel": "Public", "timestamp": 5, "text": "sans auteur"}, packet(b""), 3.0, now=102.0)
    assert first and other["author"] == "" and other["text"] == "sans auteur" and other["serial"] == entry["serial"] + 1
    assert log.channels() == ["#test", "Public"] and log.changes == 3
    for i in range(ChatLog.LIMIT + 20):
        log.add(b"n%d" % i, message, packet(b""), 0.0, now=200.0 + i)
    assert len(log.entries) == ChatLog.LIMIT and b"k1" not in log.entries


def _advert_packet(key, path=b"", signed=True, **k):
    packet = parse_packet(_packet(payload_type=4, path=path, hash_size=2, payload=key + advert(**k)[32:]))
    packet["advert"]["signed"] = signed
    return packet


def test_nothing_is_kept_from_a_forged_advert():
    """Signature fausse : ni le nœud, ni le chemin, ni le niveau du dernier relais."""
    book = NodeBook()
    book.hear(_advert_packet(b"\xaa" * 32, b"\x12\x34\x50\x66", signed=False), -5.0, 100.0)
    assert (book.forged, book.entries, book.codes, book.levels) == (1, {}, {}, []) and book.changes == 1
    book.hear(_advert_packet(b"\xaa" * 32, b"\x12\x34\x50\x66"), -5.0, 101.0)           # la même, bien signée
    assert book.forged == 1 and set(book.codes) == {"1234", "5066"} and set(book.entries) == {"aa" * 32, "5066"} and len(book.levels) == 1


def test_a_key_made_to_look_like_another_does_not_replace_it():
    book = NodeBook()
    real, twin = b"\x50\x66\x12\x34" + b"\x01" * 28, b"\x50\x66\x12\x34" + b"\x02" * 28
    book.hear(_advert_packet(real, name="Vrai", lat=43.1), 1.0, 100.0)
    book.hear(_advert_packet(twin, name="Faux", lat=48.8), 1.0, 101.0)
    assert book.entries[real.hex()]["name"] == "Vrai" and abs(book.entries[real.hex()]["lat"] - 43.1) < 1e-6 and len(book.entries) == 2


def test_level_and_distance_describe_the_same_reception():
    """Un T-Echo entendu en direct à +17 dB, puis répété par un relais : « +17 dB, en direct », et non « +17 dB, 1 relais »."""
    book, key = NodeBook(), b"\xca\xeb" * 16
    shown = lambda: tuple(book.entries[key.hex()][k] for k in ("snr", "hops"))
    book.hear(_advert_packet(key), 17.0, 1000.0)
    book.hear(_advert_packet(key, b"\x50\x66"), -2.0, 1001.3)
    assert shown() == (17.0, 0) and book.entries["5066"]["snr"] == -2.0 and book.entries[key.hex()]["last"] == 1001.3
    book.hear(_advert_packet(key, b"\x50\x66"), -2.0, 1001.3 + NodeBook.NEAR)            # il s'est éloigné : l'ancien niveau ne vaut plus
    assert shown() == (None, 1)
    book.hear(_advert_packet(key, b"\x12\x34\x50\x66"), -3.0, 5000.0)
    assert shown() == (None, 1)                                                          # une copie plus longue ne compte pas
    book.hear(_advert_packet(key), 12.0, 5001.0)
    assert shown() == (12.0, 0)
