import struct

import numpy as np

from radiolab.dsp import lora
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


def advert(name="Relais d'essai", kind=2, lat=49.44, lon=1.1, flags=0x90):
    data = bytes([flags | kind])
    if flags & 0x10:
        data += struct.pack("<ii", round(lat * 1e6), round(lon * 1e6))
    if flags & 0x80:
        data += name.encode()
    return bytes(range(32)) + struct.pack("<I", 1_798_000_000) + bytes(64) + data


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
    assert set(nodes) == {"00010203", "aa", "bb"} and nodes["00010203"]["name"] == "Relais d'essai"
    assert nodes["00010203"]["count"] == 3 and nodes["00010203"]["hops"] == 2 and nodes["aa"]["type"] == nodes["bb"]["type"] == "relais"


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
    assert set(book.entries) == {"50660000", "1234"}
    node = book.entries["50660000"]
    assert (node["name"], node["type"], node["hops"], node["snr"], node["count"]) == ("Relais du Faron", "répéteur", 1, -6.0, 3)
    book.hear(text(b"\x50\x66"), -3.0, 105.0)                    # désormais reconnu par son nom
    assert set(book.entries) == {"50660000", "1234"} and book.entries["50660000"]["snr"] == -3.0 and book.entries["50660000"]["hops"] == 0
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
