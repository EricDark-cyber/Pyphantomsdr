import numpy as np

from radiolab.dsp import tetra_control as control

CELL = {"mcc": 208, "mnc": 56, "colour": 43}
SYNC_RAW = "d8c4bacf05483dd96a5befc2bdf8ce40461d327fe9d0088699a7ed"
PAIR_RAW = (
    "a42f9f5b883ec5772df7b30f219eba9a7c483613021579d6a78094f87fa12db00dab601cd9ca3d8864f003ef81ffa5abcdc06b08aede"
)
GRANT_RAW = "651a840b732f55a09bb400d7d2c66c46d3bf0e7c7504e9b5359c90"


def _raw(hex_string):
    return np.unpackbits(np.frombuffer(bytes.fromhex(hex_string), dtype=np.uint8)).astype(np.int8)


def _packed(values, widths):
    output = []
    for value, width in zip(values, widths):
        output.extend((value >> shift) & 1 for shift in range(width - 1, -1, -1))
    return output


def _bits(values):
    return np.asarray(values, dtype=np.int8)


def test_sync_broadcast_system_info_and_python_cpp_equivalence():
    raw = _raw(SYNC_RAW)
    decoded = control.decode_block(raw, CELL)
    assert decoded is not None and len(decoded) == 124
    python_decoded = control.decode_block_python(raw, CELL)
    assert python_decoded is not None
    assert np.array_equal(decoded, python_decoded[:-16])
    result = control.parse_mac(decoded)
    assert result["mac_type"] == 2
    assert result["broadcast_subtype"] == 0
    assert result["location_area"] == 16
    assert result["main_carrier"] == 1121
    assert result["frequency_band"] == 4
    assert result["frequency_offset"] == 3
    assert control.TetraControlDecoder._frequency(result) == 428037500


def test_pair_decodes_setup_call():
    raw = _raw(PAIR_RAW)
    decoded = control.decode_block(raw, CELL, pair=True)
    assert decoded is not None and len(decoded) == 268
    result = control.parse_mac(decoded)
    assert result["cmce_name"] == "D_Setup"
    assert result["call_identifier"] == 192
    assert result["calling_party_address_ssi"] == 37056
    assert result["timeslot_assigned"] == 4
    assert result["llc_type"] == 2


def test_single_block_decodes_tx_granted():
    decoded = control.decode_block(_raw(GRANT_RAW), CELL)
    assert decoded is not None
    result = control.parse_mac(decoded)
    assert result["cmce_name"] == "D_TX_Granted"
    assert result["call_identifier"] == 192
    assert result["transmitting_party_address_ssi"] == 26031


def test_control_crc_rejects_damaged_block():
    raw = _raw(SYNC_RAW)
    raw[:40] ^= 1
    assert control.decode_block(raw, CELL) is None


def test_control_tail_bit_errors_preserve_payload():
    for hex_string, paired in ((SYNC_RAW, False), (PAIR_RAW, True), (GRANT_RAW, False)):
        raw = _raw(hex_string)
        for decoder in (control.decode_block, control.decode_block_python):
            expected = decoder(raw, CELL, paired)
            assert expected is not None
            for position in range(len(raw) - 12, len(raw)):
                damaged = raw.copy()
                damaged[position] ^= 1
                decoded = decoder(damaged, CELL, paired)
                assert decoded is not None
                assert np.array_equal(decoded, expected)


def test_control_decoder_updates_system_and_call_state():
    decoder = control.TetraControlDecoder()
    sync = np.zeros(510, dtype=np.int8)
    sync[282:498] = _raw(SYNC_RAW)
    decoder.process_burst({"kind": "synchro", "bits": sync, "cell": CELL, "slot": 1})
    assert decoder.system_info["location_area"] == 16
    assert decoder.system_info["main_frequency"] == 428037500

    pair = _raw(PAIR_RAW)
    normal = np.zeros(510, dtype=np.int8)
    normal[14:230] = pair[:216]
    normal[282:498] = pair[216:]
    decoder.process_burst({"kind": "normale 1", "bits": normal, "cell": CELL, "slot": 4})
    assert decoder.calls[192]["from"] == 37056
    assert decoder.calls[192]["to"] == 27900
    assert decoder.slots()[1]["call_id"] == 192
    assert any("D_Setup" in message["text"] for message in decoder.messages)


def test_invalid_sync_preserves_previous_control_cell():
    decoder = control.TetraControlDecoder()
    sync = np.zeros(510, dtype=np.int8)
    sync[282:498] = _raw(SYNC_RAW)
    decoder.process_burst({"kind": "synchro", "bits": sync, "cell": CELL, "slot": 1,
                           "bsch_valid": True})
    previous = dict(decoder.sync_info)
    invalid = np.zeros(510, dtype=np.int8)
    decoder.process_burst({"kind": "synchro", "bits": invalid,
                           "cell": dict(CELL, timeslot=2, frame=99, multiframe=99),
                           "slot": 1, "bsch_valid": False})
    assert decoder.sync_info == previous
    assert decoder.cell == previous


def test_fragmented_llc_is_reassembled_before_cmce_parsing():
    llc = _packed([2, 2, 9, 0x1234, 0, 0], [4, 3, 5, 14, 1, 1])
    first_header = _packed(
        [0, 0, 0, 0, 0, 63, 1, 123, 0, 0, 0],
        [2, 1, 1, 2, 1, 6, 3, 24, 1, 1, 1],
    )
    first = _bits(first_header + llc[:9])
    fragments = {}
    started = control.parse_mac(first, fragments=fragments, timeslot=1)
    assert started["fragment_start"]
    assert len(fragments[1]["bits"]) == 9

    end_header = _packed([1, 1, 0, 0, 4, 0, 0], [2, 1, 1, 1, 6, 1, 1])
    ended = control.parse_mac(_bits(end_header + llc[9:]), fragments=fragments, timeslot=1)
    assert ended["reassembled"]
    assert ended["cmce_name"] == "D_TX_Ceased"
    assert ended["call_identifier"] == 0x1234
    assert ended["ssi"] == 123
    assert not fragments


def test_llc_fcs_is_checked_before_cmce():
    header = _packed([5, 0], [4, 1])
    body = _packed([2, 9, 0x1234, 0, 0], [3, 5, 14, 1, 1])
    crc = 0xFFFFFFFF
    for bit in body:
        value = bit ^ (crc & 1)
        crc >>= 1
        if value:
            crc ^= 0xEDB88320
    fcs = crc ^ 0xFFFFFFFF
    frame = header + body + [(fcs >> shift) & 1 for shift in range(32)]
    result = {}
    assert control.parse_llc(control.Reader(_bits(frame)), result)
    assert result["fcs_ok"]
    assert result["cmce_name"] == "D_TX_Ceased"

    damaged = list(frame)
    damaged[10] ^= 1
    result = {}
    assert not control.parse_llc(control.Reader(_bits(damaged)), result)
    assert not result["fcs_ok"]
    assert "cmce_name" not in result


def test_sds_text_and_location_fields():
    values = _packed([2, 0, 1], [8, 1, 7])
    values += [int(bit) for byte in b"OK" for bit in f"{byte:08b}"]
    result = {}
    control.parse_sds(_bits(values), result)
    assert result["sds_protocol"] == 2
    assert result["text"] == "OK"

    values = _packed([10, 0, 0], [8, 2, 2])
    values += _packed([1000, 2000, 1, 4, 2, 1], [25, 24, 3, 7, 4, 1])
    values += _packed([3, 4], [8, 8])
    result = {}
    control.parse_sds(_bits(values), result)
    assert result["location_pdu_type"] == 0
    assert result["latitude_deg"] == result["latitude"] * 1.07288360595703e-05
    assert result["longitude_deg"] == result["longitude"] * 1.07288360595703e-05


def _fields(items):
    return [bit for value, width in items for bit in _packed([value], [width])]


def test_network_broadcast_decodes_neighbour_cells_and_decoder_state():
    values = _fields([
        (2, 3), (0x1234, 16), (1, 2), (1, 1),
        (1, 1), (123, 24), (0, 1), (456, 23),
        (1, 1), (1, 3),
        (7, 5), (1, 2), (1, 1), (2, 2), (1162, 12), (1, 1),
        (1, 1), (2, 10), (1, 1), (208, 10), (1, 1), (56, 14),
        (1, 1), (16, 14), (1, 1), (5, 3), (1, 1), (3, 4),
        (1, 1), (4095, 16), (0, 1), (0, 1), (0, 1),
    ])
    result = {}
    assert control.parse_mle_primitive(control.Reader(_bits(values)), result)
    assert result["network_info"]["cell_reselect_parameters"] == 0x1234
    assert result["network_info"]["network_time"] == 123
    assert result["network_info"]["number_of_neighbour_cells_element"] == 1
    neighbour = result["neighbours"][0]
    assert neighbour["cell_identifier"] == 7
    assert neighbour["main_carrier_number"] == 1162
    assert neighbour["neighbour_mcc"] == 208
    assert neighbour["neighbour_mnc"] == 56
    assert neighbour["neighbour_la"] == 16

    decoder = control.TetraControlDecoder()
    decoder._handle_result(result, {"slot": 1})
    assert decoder.neighbours == result["neighbours"]
    assert decoder.current_cell_info()["network_number_of_neighbour_cells_element"] == 1
    assert any("D_NWRK_BROADCAST" in message["text"] for message in decoder.raw_messages)

    partial = {}
    assert not control.parse_mle_primitive(control.Reader(_bits(values[:-10])), partial)
    assert partial["out_of_buffer"]
    assert partial["neighbours"][0]["cell_identifier"] == 7


def test_d_info_decodes_optional_call_state():
    values = _fields([
        (5, 5), (192, 14), (1, 1), (1, 1), (1, 1), (1, 1), (1, 14),
        (1, 1), (9, 4), (1, 1), (4, 3), (1, 1), (1, 1),
        (1, 1), (0x12, 9), (1, 1), (2, 3), (1, 1), (0x123456, 24),
        (1, 1), (7, 6), (1, 1), (50, 6), (1, 1), (3, 6), (1, 1),
    ])
    result = {}
    assert control.parse_cmce(control.Reader(_bits(values)), result)
    assert result["cmce_name"] == "D_Info"
    assert result["call_identifier"] == 192
    assert result["new_call_identifier"] == 1
    assert result["call_time_out"] == 9
    assert result["call_status"] == 2
    assert result["temporary_address"] == 0x123456
    assert result["poll_response_percentage"] == 50
    assert result["poll_response_number"] == 3

    decoder = control.TetraControlDecoder()
    decoder._handle_result(result, {"slot": 2})
    assert decoder.calls[192]["status"] == 2
    assert decoder.calls[192]["assigned_slot"] == 0
    decoder._handle_result(dict(result, slot_granting_element=1, ssi=123, timeslot_assigned=4), {"slot": 2})
    assert decoder.calls[192]["from"] == 123
    assert decoder.calls[192]["assigned_slot"] == 4


def test_sds_tl_text_and_forwarding_are_distinguished():
    for protocol in (130, 137):
        values = _fields([(protocol, 8), (2, 4), (0, 1), (1, 7)])
        values += [int(bit) for byte in b"OK" for bit in f"{byte:08b}"]
        result = {}
        assert control.parse_sds(_bits(values), result)
        assert result["sds_tl_message_type"] == 2
        assert result["text"] == "OK"

    values = _fields([(130, 8), (0, 4)])
    values += [int(bit) for byte in b"NO" for bit in f"{byte:08b}"]
    result = {}
    assert control.parse_sds(_bits(values), result)
    assert result["sds_tl_forward_report"]
    assert "text" not in result

    values = _fields([(131, 8), (2, 4), (0, 8), (0, 1), (1, 7)])
    values += [int(bit) for byte in b"OK" for bit in f"{byte:08b}"]
    result = {}
    assert control.parse_sds(_bits(values), result)
    assert result["location_system_coding"] == 0
    assert result["text"] == "OK"
