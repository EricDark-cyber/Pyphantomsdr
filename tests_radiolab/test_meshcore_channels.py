"""Canaux de groupe MeshCore : lecture avec une clé possédée, et rien d'autre."""
import hashlib
import hmac
import struct

import numpy as np
import pytest

from radiolab.dsp import lora
from radiolab.dsp import meshcore_channels as mc
from radiolab.dsp.meshcore import parse_packet


def aes128_encrypt(key, data):
    """Chiffrement (pour fabriquer les messages d'essai), avec les tables du module vérifiées par les vecteurs officiels."""
    sbox, keys, out = mc._tables()[0], mc._round_keys(key), b""
    for at in range(0, len(data), 16):
        s = [a ^ b for a, b in zip(data[at:at + 16], keys[0])]
        for r in range(1, 11):
            s = [sbox[s[(i + 4 * (i % 4)) % 16]] for i in range(16)]
            if r < 10:
                s = sum(([mc._mul(c[0], 2) ^ mc._mul(c[1], 3) ^ c[2] ^ c[3], c[0] ^ mc._mul(c[1], 2) ^ mc._mul(c[2], 3) ^ c[3],
                          c[0] ^ c[1] ^ mc._mul(c[2], 2) ^ mc._mul(c[3], 3), mc._mul(c[0], 3) ^ c[1] ^ c[2] ^ mc._mul(c[3], 2)]
                         for c in (s[i:i + 4] for i in range(0, 16, 4))), [])
            s = [a ^ b for a, b in zip(s, keys[r])]
        out += bytes(s)
    return out


def group_packet(channel, text, path=b"", stamp=1_798_392_432, kind=0):
    plain = struct.pack("<IB", stamp, kind << 2) + text.encode()
    plain += bytes(-len(plain) % 16)
    body = aes128_encrypt(channel.key[:16], plain)
    mac = hmac.new(channel.key.ljust(32, b"\0"), body, hashlib.sha256).digest()[:2]
    return bytes([(5 << 2) | 1, 0x40 | len(path) // 2]) + path + bytes([channel.hash]) + mac + body


def test_official_vectors():
    assert mc.aes128_decrypt(bytes(range(16)), bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")).hex() == "00112233445566778899aabbccddeeff"   # FIPS 197
    assert aes128_encrypt(bytes(range(16)), bytes.fromhex("00112233445566778899aabbccddeeff")).hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
    assert mc.hashtag_channel("test").key.hex() == mc.hashtag_channel("#test").key.hex() == "9cd8fcf22a47333b591d96a2b848b73f"      # doc MeshCore
    assert mc.parse_key("izOH6cXN6mrJ5e26oRXNcg==") == mc.parse_key("8b3387e9c5cdea6ac9e5edbaa115cd72") == mc.PUBLIC_KEY          # doc MeshCore
    assert mc.public_channel().hash == 0x11


@pytest.mark.parametrize("channel", (mc.public_channel(), mc.hashtag_channel("#rouen"), mc.Channel("Club", bytes(range(32)))))
def test_message_opens_only_with_its_key(channel):
    text = "F4ABC: bonjour à tous, ça marche !"
    packet = parse_packet(group_packet(channel, text, b"\x50\x66"))
    others = [mc.Channel("x", hashlib.sha256(bytes([i])).digest()[:16]) for i in range(20)]
    got = mc.open_group_text(packet, others + [channel])
    assert got == {"channel": channel.name, "timestamp": 1_798_392_432, "text": text}
    line = mc.format_group_text(got, packet, snr_db=16.6)
    assert line.startswith("[%s] " % channel.name) and text in line and "relayé par 5066, +17 dB" in line
    again = mc.format_group_text(got, packet, snr_db=-4, copies=2)
    assert "2e réception" in again and "relayé par 5066, -4 dB" in again and text not in again
    assert mc.open_group_text(packet, others) is None and mc.open_group_text(packet, []) is None
    forged = mc.Channel("faux", bytes(16))                    # même empreinte, autre clé : le contrôle l'écarte
    forged.hash = channel.hash
    assert mc.open_group_text(packet, [forged]) is None


def test_odd_messages():
    public = mc.public_channel()
    raw = bytearray(group_packet(public, "abc"))
    raw[-1] ^= 1
    assert mc.open_group_text(parse_packet(bytes(raw)), [public]) is None                               # contenu altéré
    assert mc.open_group_text(parse_packet(group_packet(public, "abc")[:-3]), [public]) is None         # blocs incomplets
    assert mc.open_group_text(parse_packet(group_packet(public, "abc", kind=1)), [public]) is None      # autre chose que du texte
    got = mc.open_group_text(parse_packet(group_packet(public, "a\nb\x1b[31mc")), [public])             # caractères de commande
    assert "\n" not in got["text"] and "\x1b" not in got["text"]
    direct = parse_packet(bytes([(2 << 2) | 1, 0, 0x11, 0x22]) + bytes(18))                             # message direct : jamais ouvert
    assert mc.open_group_text(direct, [public]) is None


def with_region(raw, code):
    return bytes([raw[0] & ~3]) + struct.pack("<HH", code, 0) + raw[1:]


def test_region():
    """Le code d'un paquet dépend de son contenu : la même région donne un code différent à chaque message."""
    codes = set()
    for text in ("un", "deux"):
        plain = parse_packet(group_packet(mc.public_channel(), text))
        assert mc.packet_region(plain) == ""
        for name in ("fr-pac", "fr-83", "tln"):
            code = mc.region_code(name, plain)
            codes.add(code)
            packet = parse_packet(with_region(group_packet(mc.public_channel(), text), code))
            assert mc.packet_region(packet) == name
            assert mc.packet_region(packet, ("eu",)) == "inconnue (%04X)" % code
            got = mc.open_group_text(packet, [mc.public_channel()])
            assert "région " + name in mc.format_group_text(got, packet, region=mc.packet_region(packet))
    assert len(codes) == 6
    assert mc.parse_regions("#FR-76, ma-ville")[:2] == ("fr-76", "ma-ville") and "fr-pac" in mc.parse_regions("")


def test_settings():
    channels, errors = mc.parse_channels(True, "#test, rouen;#test2 ", "Club=" + "00" * 16 + " ; Cave = izOH6cXN6mrJ5e26oRXNcg==")
    assert [c.name for c in channels] == ["Public", "#test", "#rouen", "#test2", "Club", "Cave"] and errors == []
    link = "meshcore://channel/add?name=Mon%20club&secret=8b3387e9c5cdea6ac9e5edbaa115cd72&region_scope=fr-pac"
    channels, errors = mc.parse_channels(False, "", link)
    assert [(c.name, c.key) for c in channels] == [("Mon club", mc.PUBLIC_KEY)] and errors == []
    assert mc.parse_channels(False, "", "meshcore://channel/add?name=x")[0] == []
    channels, errors = mc.parse_channels(False, " # ", "Club=1234; 00112233445566778899aabbccddeeff")
    assert channels == [] and len(errors) == 2 and not any("0011" in e or "1234" in e for e in errors)   # la clé n'est pas répétée


def test_decoder_shows_the_message_then_its_relayed_copy():
    public = mc.public_channel()
    for channels, shown in (([public], True), ([], False)):
        d = lora.LoRaDecoder(125000, bandwidth=62500, spreading_factor=8, meshcore=True)
        d.channels = channels
        out = []
        for path in (b"", b"\x50\x66"):
            raw = group_packet(public, "F4ABC: essai", path)
            out += d.process(lora.encode_lora_packet(raw, 125000, 62500, 8, 8, True, 32))
            out += d.process(np.zeros(20000, dtype=np.complex64))
        assert len(out) == 2
        if shown:
            assert "F4ABC: essai" in out[0] and "reçu en direct" in out[0] and "même message, 2e réception, relayé par 5066" in out[1]
        else:
            assert "canal=11 message chiffré" in out[0] and "essai" not in "".join(out)


def test_channel_written_twice_is_kept_once():
    channels, errors = mc.parse_channels(True, "#test, #toulon,#bot,#toulon, #test", "Club=" + "ab" * 16 + " ; Club=" + "ab" * 16)
    assert [c.name for c in channels] == ["Public", "#test", "#toulon", "#bot", "Club"] and errors == []


def test_group_data_of_my_channels():
    """Données de groupe (GRP_DATA) : lues sur mes canaux, montrées telles quelles ; fermées sur les autres."""
    channel = mc.hashtag_channel("#test")
    plain = struct.pack("<HB", 0x0112, 5) + b"\x01\x02abc" + b"\xEE" * 8          # la longueur dit ce qui est utile
    text = group_packet(channel, "gabarit")                                          # même enveloppe que les messages
    cipher = aes128_encrypt(channel.key, plain)
    mac = hmac.new(channel.key.ljust(32, b"\0"), cipher, hashlib.sha256).digest()[:2]
    packet = parse_packet(bytes([(6 << 2) | 1, text[1]]) + bytes([channel.hash]) + mac + cipher)
    data = mc.open_group_data(packet, [channel])
    assert data == {"channel": "#test", "type": 0x0112, "app": "Ripple", "data": b"\x01\x02abc"}
    line = mc.format_group_data(data, packet, snr_db=3.0)
    assert line.startswith("[#test] données de groupe, type 0112 (Ripple), 5 octets : 01 02 61 62 63 ") and "+3 dB" in line
    assert mc.open_group_data(packet, [mc.hashtag_channel("#autre")]) is None and mc.open_group_text(packet, [channel]) is None
    assert mc.open_group_data(parse_packet(text), [channel]) is None
