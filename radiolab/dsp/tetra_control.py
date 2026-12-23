"""TETRA control-channel decoding and MAC/LLC/CMCE/SDS parsers."""
from __future__ import annotations

import collections

import numpy as np

try:
    from sdr_dsp_tetra import decode_control_block_cpp as _cpp_decode_control
except ImportError:
    _cpp_decode_control = None

_GENERATORS = (0x19, 0x17, 0x1D, 0x1B)
_PUNCTURE = (0, 1, 2, 5)


def _parity(value):
    return bin(int(value)).count("1") & 1


def scrambler_ref(bits, sequence):
    state = int(sequence) & 0xFFFFFFFF
    out = np.zeros(len(bits), dtype=np.int8)
    for i, value in enumerate(bits):
        bit = _parity(state & 0xDB710641)
        state = (state >> 1) | (bit << 31)
        out[i] = int(value) ^ bit
    return out


def scrambler_code(cell):
    return ((int(cell["mcc"]) & 0x3FF) << 22) | ((int(cell["mnc"]) & 0x3FFF) << 8) | ((int(cell["colour"]) & 0x3F) << 2) | 3


def deinterleave(src, n, a):
    src = np.asarray(src, dtype=np.int8).flatten()
    indices = (a * np.arange(1, n + 1)) % n
    return src[indices]


def depuncture(src):
    src = np.asarray(src, dtype=np.int8).flatten()
    n = len(src)
    out = np.zeros(n * 8 // 3, dtype=np.int8)
    for i in range(1, n + 1):
        q = (i - 1) // 3
        pos = 8 * q + _PUNCTURE[i - 3 * q] - 1
        out[pos] = 1 if src[i - 1] else -1
    return out


def crc16_ref(bits):
    crc = 0xFFFF
    for bit in bits:
        value = int(bit) ^ (crc & 1)
        crc >>= 1
        if value:
            crc ^= 33800
    return crc


def _make_hamming_table():
    table = np.zeros((81, 32), dtype=np.int16)
    expected = np.asarray([[_parity(j & generator) for generator in _GENERATORS] for j in range(32)])
    for code in range(81):
        values = np.asarray((code // 27 - 1, (code // 9) % 3 - 1,
                             (code // 3) % 3 - 1, code % 3 - 1), dtype=np.int8)
        for j in range(32):
            cost = 0
            for g in range(4):
                if values[g] == 0:
                    cost += 1
                elif values[g] != (1 if expected[j, g] else -1):
                    cost += 2
            table[code, j] = cost
    return table


_HAMMING_TABLE = _make_hamming_table()
_LOW_STATES = np.arange(0, 32, 2)
_HIGH_STATES = _LOW_STATES + 1


def mother_decode(src):
    src = np.asarray(src, dtype=np.int8).flatten()
    count = len(src) // 4 - 4
    previous = np.zeros(32, dtype=np.int32)
    decisions = np.zeros((count, 16), dtype=np.int16)
    for k in range(count):
        values = src[4 * k:4 * k + 4]
        code = int((values[0] + 1) * 27 + (values[1] + 1) * 9 + (values[2] + 1) * 3 + values[3] + 1)
        hamming = _HAMMING_TABLE[code]
        low_metric = hamming[_LOW_STATES] + previous[_LOW_STATES]
        high_metric = hamming[_HIGH_STATES] + previous[_HIGH_STATES]
        take_low = high_metric > low_metric
        current = np.where(take_low, low_metric, high_metric)
        decisions[k] = np.where(take_low, _LOW_STATES, _HIGH_STATES)
        previous[:16] = current
        previous[16:] = current
    state = int(np.argmin(current))
    output = np.zeros(count, dtype=np.int8)
    for k in range(count - 1, -1, -1):
        output[k] = 0 if state < 8 else 1
        state = int(decisions[k, state]) & 15
    return output


def decode_block_python(raw, cell, pair=False):
    raw = np.asarray(raw, dtype=np.int8).flatten()
    expected = 432 if pair else 216
    if len(raw) != expected:
        return None
    raw = scrambler_ref(raw, scrambler_code(cell))
    raw = deinterleave(raw, expected, 103 if pair else 101)
    decoded = mother_decode(depuncture(raw))
    if crc16_ref(decoded) != 0xF0B8:
        return None
    return decoded


def decode_block(raw, cell, pair=False):
    values = np.asarray(raw, dtype=np.int8).flatten()
    if _cpp_decode_control is not None:
        decoded = _cpp_decode_control(values, int(cell["mcc"]), int(cell["mnc"]), int(cell["colour"]), bool(pair))
        if decoded is not None:
            return np.asarray(decoded, dtype=np.int8)
        return None
    decoded = decode_block_python(values, cell, pair)
    return None if decoded is None else decoded[:-16]


def bits_int(bits, offset, length):
    value = 0
    for bit in bits[offset:offset + length]:
        value = (value << 1) | int(bit)
    return value

class Reader:
    def __init__(self, bits):
        self.bits = np.asarray(bits, dtype=np.int8).flatten()
        self.offset = 0
    def get(self, n):
        if self.offset + n > len(self.bits):
            raise ValueError('out of buffer')
        value = bits_int(self.bits, self.offset, n)
        self.offset += n
        return value
    def remaining(self):
        return len(self.bits) - self.offset

DIRECT = 'direct'; SWITCH = 'switch'; SWITCH_NOT = 'switch_not'; PRESENCE = 'presence'; OPTIONS = 'options'; MORE = 'more'; JAMP = 'jamp'; JAMP_NOT = 'jamp_not'

def parse_rules(reader, rules, result, strict=False):
    skip = 0
    for rule in rules:
        name, length, kind, *ext = rule
        if skip:
            skip -= 1
            continue
        if reader.offset >= len(reader.bits) or (strict and length and reader.offset + length > len(reader.bits)):
            result['out_of_buffer'] = 1
            reader.offset = len(reader.bits)
            return reader.offset
        value = bits_int(reader.bits, reader.offset, length) if reader.offset + length <= len(reader.bits) else 0
        if kind == DIRECT:
            if name != 'reserved': result[name] = value
            reader.offset += length
        elif kind == SWITCH:
            if result.get(ext[0]) == ext[1]:
                if name != 'reserved': result[name] = value
                reader.offset += length
        elif kind == SWITCH_NOT:
            if result.get(ext[0]) != ext[1]:
                if name != 'reserved': result[name] = value
                reader.offset += length
        elif kind == PRESENCE:
            if value == 0: skip = ext[0]
            reader.offset += length
        elif kind == OPTIONS:
            reader.offset += length
            if value == 0: return reader.offset
        elif kind == MORE:
            reader.offset += length
            return reader.offset
        elif kind == JAMP:
            if result.get(ext[0]) == ext[1]: skip = ext[2]
        elif kind == JAMP_NOT:
            if result.get(ext[0]) != ext[1]: skip = ext[2]
        elif kind == 'reserved':
            reader.offset += length
    return reader.offset

SYS_INFO_RULES = [
    ('main_carrier',12,DIRECT),('frequency_band',4,DIRECT),('frequency_offset',2,DIRECT),
    ('duplex_spacing',3,DIRECT),('reverse_operation',1,DIRECT),('number_common_sc',2,DIRECT),
    ('ms_txpow_max_cell',3,DIRECT),('rxlevel_access_min',4,DIRECT),('access_parameter',4,DIRECT),
    ('radio_downlink_timeout',4,DIRECT),('hyperframe_or_cipher_key_flag',1,DIRECT),
    ('hyperframe',16,SWITCH,'hyperframe_or_cipher_key_flag',0),
    ('cipher_key',16,SWITCH,'hyperframe_or_cipher_key_flag',1),
    ('optional_field_flag',2,DIRECT),
    ('optional_field_value',20,SWITCH,'optional_field_flag',0),
    ('optional_field_value',20,SWITCH,'optional_field_flag',1),
    ('optional_field_value',20,SWITCH,'optional_field_flag',2),
    ('authentication_required',1,SWITCH,'optional_field_flag',3),
    ('security_class_1',1,SWITCH,'optional_field_flag',3),
    ('security_class_3',1,SWITCH,'optional_field_flag',3),
    ('optional_field_value',17,SWITCH,'optional_field_flag',3),
    ('location_area',14,DIRECT),('subscriber_class',16,DIRECT),('registration_required',1,DIRECT),
    ('de_registration_required',1,DIRECT),('priority_cell',1,DIRECT),('cell_never_uses_minimum_mode',1,DIRECT),
    ('migration_supported',1,DIRECT),('system_wide_services',1,DIRECT),('tetra_voice_service',1,DIRECT),
    ('circuit_mode_data_service',1,DIRECT),('reserved',1,DIRECT),('sndcp_service',1,DIRECT),
    ('air_interface_encryption',1,DIRECT),('advanced_link_supported',1,DIRECT),
]

MAC_RESOURCE_RULES = [
    ('fill_bit',1,DIRECT),('position_of_grant',1,DIRECT),('encryption_mode',2,DIRECT),
    ('random_access_flag',1,DIRECT),('length_indication',6,DIRECT),('address_type',3,DIRECT),
    ('ssi',24,SWITCH,'address_type',1),('event_label',10,SWITCH,'address_type',2),
    ('ussi',24,SWITCH,'address_type',3),('smi',24,SWITCH,'address_type',4),
    ('ssi',24,SWITCH,'address_type',5),('event_label',10,SWITCH,'address_type',5),
    ('ssi',24,SWITCH,'address_type',6),('usage',6,SWITCH,'address_type',6),
    ('smi',24,SWITCH,'address_type',7),('event_label',10,SWITCH,'address_type',7),
    ('power_control_flag',1,PRESENCE,1),('power_control_element',4,DIRECT),
    ('slot_granting_flag',1,PRESENCE,1),('slot_granting_element',8,DIRECT),
]

CHANNEL_ALLOCATION_RULES = [
    ('channel_allocation_flag',1,OPTIONS),('allocation_type',2,DIRECT),('timeslot_assigned',4,DIRECT),
    ('uplink_downlink_assigned',2,DIRECT),('clch_permission',1,DIRECT),('cell_change_flag',1,DIRECT),
    ('carrier_number',12,DIRECT),('extended_carrier_numbering_flag',1,PRESENCE,4),
    ('extended_frequency_band',4,DIRECT),('extended_offset',2,DIRECT),('extended_duplex_spacing',3,DIRECT),
    ('extended_reverse_operation',1,DIRECT),('monitoring_pattern',2,DIRECT),
    ('frame_18_monitoring_pattern',2,SWITCH,'monitoring_pattern',0),
    ('reserved',0,JAMP_NOT,'uplink_downlink_assigned',0,99),
    ('up_downlink_assigned_for_augmented_ch_alloc',2,DIRECT),('bandwidth_of_allocated_channel',3,DIRECT),
    ('modulation_mode_of_allocated_channel',3,DIRECT),('maximum_uplink_qam_modulation_level',3,DIRECT),
    ('conforming_channel_status',3,DIRECT),('bs_link_imbalance',4,DIRECT),
    ('bs_transmit_power_relative_to_main_carrier',5,DIRECT),('napping_status',2,DIRECT),
    ('napping_information',11,SWITCH,'napping_status',1),('reserved',4,DIRECT),
    ('conditional_element_a_flag',1,PRESENCE,1),('conditional_element_a',16,DIRECT),
    ('conditional_element_b_flag',1,PRESENCE,1),('conditional_element_b',16,DIRECT),
    ('further_augmentation_flag',1,DIRECT),
]

LLC_TYPES = {0:'BL_ADATA',1:'BL_DATA',2:'BL_UDATA',3:'BL_ACK',4:'BL_ADATA_FCS',5:'BL_DATA_FCS',6:'BL_UDATA_FCS',7:'BL_ACK_FCS'}

def llc_fcs_ok(bits, offset):
    lsfr = 0xFFFFFFFF
    for bit in bits[offset:]:
        value = int(bit) ^ (lsfr & 1)
        lsfr >>= 1
        if value: lsfr ^= 0xEDB88320
    return lsfr == 0xDEBB20E3

def parse_llc(reader, result):
    llc_type = reader.get(4)
    result['llc_type'] = llc_type
    result['llc_name'] = LLC_TYPES.get(llc_type, str(llc_type))
    if llc_type in (0,4): reader.get(1); reader.get(1)
    elif llc_type in (1,5): reader.get(1)
    elif llc_type == 3: reader.get(1)
    elif llc_type == 7: reader.get(1)
    elif llc_type not in (2,6): return False
    if llc_type in (4,5,6,7) and not llc_fcs_ok(reader.bits, reader.offset):
        result['fcs_ok'] = False
        return False
    result['fcs_ok'] = True
    return parse_mle(reader, result)

def parse_mle(reader, result):
    protocol = reader.get(3)
    result['mle_protocol'] = protocol
    if protocol == 2:
        return parse_cmce(reader, result)
    if protocol == 5:
        return parse_mle_primitive(reader, result)
    return False

CMCE_NAMES = {0:'D_Alert',1:'D_Call_Proceeding',2:'D_Connect',3:'D_Connect_Acknowledge',4:'D_Disconnect',5:'D_Info',6:'D_Release',7:'D_Setup',8:'D_Status',9:'D_TX_Ceased',10:'D_TX_Continue',11:'D_TX_Granted',12:'D_TX_Wait',13:'D_TX_Interrupt',14:'D_Call_Restore',15:'D_SDS_Data',16:'D_Facility'}
SDS_PROTOCOL_NAMES = {2: 'Simple_text_msg', 3: 'Simple_location_system', 9: 'Simple_immediate_text',
                      10: 'Location_information_protokol', 130: 'Text_Messaging_TL',
                      131: 'Location_System_TL', 137: 'Immediate_text_messaging_TL'}

D_CONNECT_RULES = [
    ('call_identifier',14,DIRECT),('call_time_out',4,DIRECT),('hook_method',1,DIRECT),('simplex_duplex',1,DIRECT),
    ('transmission_grant',2,DIRECT),('transmission_request_permission',1,DIRECT),('call_ownership',1,DIRECT),
    ('options_bit',1,OPTIONS),('presence_bit',1,PRESENCE,1),('call_priority',4,DIRECT),
    ('presence_bit',1,PRESENCE,5),('basic_service_circuit_mode_type',3,DIRECT),
    ('basic_service_encryption_flag',1,DIRECT),('basic_service_communication_type',2,DIRECT),
    ('basic_service_slots_per_frame',2,SWITCH_NOT,'basic_service_circuit_mode_type',0),
    ('basic_service_speech_service',2,SWITCH,'basic_service_circuit_mode_type',0),
    ('presence_bit',1,PRESENCE,1),('temporary_address',24,DIRECT),('presence_bit',1,PRESENCE,1),
    ('notification_indicator',6,DIRECT),('more_bit',1,MORE),
]
D_SETUP_RULES = [
    ('call_identifier',14,DIRECT),('call_time_out',4,DIRECT),('hook_method',1,DIRECT),('simplex_duplex',1,DIRECT),
    ('basic_service_circuit_mode_type',3,DIRECT),('basic_service_encryption_flag',1,DIRECT),
    ('basic_service_communication_type',2,DIRECT),('basic_service_slots_per_frame',2,SWITCH_NOT,'basic_service_circuit_mode_type',0),
    ('basic_service_speech_service',2,SWITCH,'basic_service_circuit_mode_type',0),('transmission_grant',2,DIRECT),
    ('transmission_request_permission',1,DIRECT),('call_priority',4,DIRECT),('options_bit',1,OPTIONS),
    ('presence_bit',1,PRESENCE,1),('notification_indicator',6,DIRECT),('presence_bit',1,PRESENCE,1),
    ('temporary_address',24,DIRECT),('presence_bit',1,PRESENCE,3),('calling_party_type_identifier',2,DIRECT),
    ('calling_party_address_ssi',24,DIRECT),('calling_party_extension',24,SWITCH,'calling_party_type_identifier',2),
    ('more_bit',1,MORE),
]
D_TX_GRANTED_RULES = [
    ('call_identifier',14,DIRECT),('transmission_grant',2,DIRECT),('transmission_request_permission',1,DIRECT),
    ('encryption_control',1,DIRECT),('reserved',1,DIRECT),('options_bit',1,OPTIONS),
    ('presence_bit',1,PRESENCE,1),('notification_indicator',6,DIRECT),('presence_bit',1,PRESENCE,3),
    ('transmitting_party_type_identifier',2,DIRECT),('transmitting_party_address_ssi',24,DIRECT),
    ('transmitting_party_extension',24,SWITCH,'transmitting_party_type_identifier',2),('more_bit',1,MORE),
]
D_TX_CEASED_RULES = [
    ('call_identifier',14,DIRECT),('transmission_request_permission',1,DIRECT),
    ('options_bit',1,OPTIONS),('presence_bit',1,PRESENCE,1),('notification_indicator',6,DIRECT),
    ('more_bit',1,MORE),
]
D_RELEASE_RULES = [
    ('call_identifier',14,DIRECT),('advanced_link_supported',1,DIRECT),
    ('presence_bit',1,PRESENCE,1),('timeshare_cell_and_ai_encryption',5,DIRECT),
    ('presence_bit',1,PRESENCE,1),('tdma_frame_offset',6,DIRECT),
]
D_SDS_DATA_RULES = [
    ('calling_party_type_identifier',2,DIRECT),('calling_party_address_ssi',24,DIRECT),
    ('calling_party_extension',24,SWITCH,'calling_party_type_identifier',2),
    ('short_data_type_identifier',2,DIRECT),('user_defined_data_16',16,SWITCH,'short_data_type_identifier',0),
    ('user_defined_data_32',32,SWITCH,'short_data_type_identifier',1),
    ('user_defined_data_64_1',32,SWITCH,'short_data_type_identifier',2),
    ('user_defined_data_64_2',32,SWITCH,'short_data_type_identifier',2),
    ('user_defined_data4_length',11,SWITCH,'short_data_type_identifier',3),
]

D_INFO_RULES = [
    ('call_identifier',14,DIRECT),('reset_call_time_out',1,DIRECT),('poll_request',1,DIRECT),
    ('options_bit',1,OPTIONS),('presence_bit',1,PRESENCE,1),('new_call_identifier',14,DIRECT),
    ('presence_bit',1,PRESENCE,1),('call_time_out',4,DIRECT),
    ('presence_bit',1,PRESENCE,1),('call_time_out_setup_phase',3,DIRECT),
    ('presence_bit',1,PRESENCE,1),('call_ownership',1,DIRECT),
    ('presence_bit',1,PRESENCE,1),('modify',9,DIRECT),
    ('presence_bit',1,PRESENCE,1),('call_status',3,DIRECT),
    ('presence_bit',1,PRESENCE,1),('temporary_address',24,DIRECT),
    ('presence_bit',1,PRESENCE,1),('notification_indicator',6,DIRECT),
    ('presence_bit',1,PRESENCE,1),('poll_response_percentage',6,DIRECT),
    ('presence_bit',1,PRESENCE,1),('poll_response_number',6,DIRECT),('more_bit',1,MORE),
]

D_NWRK_BROADCAST_RULES = [
    ('cell_reselect_parameters',16,DIRECT),('cell_service_level',2,DIRECT),('options_bit',1,OPTIONS),
    ('presence_bit',1,PRESENCE,3),('network_time',24,DIRECT),('local_time_offset_sign',1,DIRECT),
    ('local_time_offset',23,DIRECT),('presence_bit',1,PRESENCE,1),
    ('number_of_neighbour_cells_element',3,DIRECT),
]

NEIGHBOUR_CELL_RULES = [
    ('cell_identifier',5,DIRECT),('cell_reselection_types_supported',2,DIRECT),
    ('neighbour_cell_synchronised',1,DIRECT),('neighbour_cell_service_level',2,DIRECT),
    ('main_carrier_number',12,DIRECT),('options_bit',1,OPTIONS),
    ('presence_bit',1,PRESENCE,1),('main_carrier_number_extension',10,DIRECT),
    ('presence_bit',1,PRESENCE,1),('neighbour_mcc',10,DIRECT),
    ('presence_bit',1,PRESENCE,1),('neighbour_mnc',14,DIRECT),
    ('presence_bit',1,PRESENCE,1),('neighbour_la',14,DIRECT),
    ('presence_bit',1,PRESENCE,1),('maximum_ms_transmit_power',3,DIRECT),
    ('presence_bit',1,PRESENCE,1),('minimum_rx_access_level',4,DIRECT),
    ('presence_bit',1,PRESENCE,1),('subscriber_class',16,DIRECT),
    ('presence_bit',1,PRESENCE,12),('registration_required',1,DIRECT),
    ('de_registration_required',1,DIRECT),('priority_cell',1,DIRECT),
    ('cell_never_uses_minimum_mode',1,DIRECT),('migration_supported',1,DIRECT),
    ('system_wide_services',1,DIRECT),('tetra_voice_service',1,DIRECT),
    ('circuit_mode_data_service',1,DIRECT),('reserved',1,DIRECT),('sndcp_service',1,DIRECT),
    ('air_interface_encryption',1,DIRECT),('advanced_link_supported',1,DIRECT),
    ('presence_bit',1,PRESENCE,1),('timeshare_cell_and_ai_encryption',5,DIRECT),
    ('presence_bit',1,PRESENCE,1),('tdma_frame_offset',6,DIRECT),
]


def parse_cmce(reader, result):
    cmce_type = reader.get(5)
    result['cmce_type'] = cmce_type
    result['cmce_name'] = CMCE_NAMES.get(cmce_type, str(cmce_type))
    if cmce_type == 2:
        parse_rules(reader, D_CONNECT_RULES, result)
    elif cmce_type == 5:
        parse_rules(reader, D_INFO_RULES, result, strict=True)
    elif cmce_type == 6:
        parse_rules(reader, D_RELEASE_RULES, result)
    elif cmce_type == 7:
        parse_rules(reader, D_SETUP_RULES, result)
    elif cmce_type == 9:
        parse_rules(reader, D_TX_CEASED_RULES, result)
    elif cmce_type == 11:
        parse_rules(reader, D_TX_GRANTED_RULES, result)
    elif cmce_type == 15:
        parse_rules(reader, D_SDS_DATA_RULES, result)
        if 'user_defined_data4_length' in result:
            length = result['user_defined_data4_length']
            if length <= reader.remaining():
                sds_bits = reader.bits[reader.offset:reader.offset + length]
                reader.offset += length
                parse_sds(sds_bits, result)
    return True

def parse_mle_primitive(reader, result):
    primitive = reader.get(3)
    result['mle_primitive'] = primitive
    result['mle_primitive_name'] = 'D_NWRK_BROADCAST' if primitive == 2 else str(primitive)
    if primitive != 2:
        return False
    network = {}
    parse_rules(reader, D_NWRK_BROADCAST_RULES, network, strict=True)
    result['network_info'] = network
    result['neighbours'] = []
    if network.get('out_of_buffer'):
        result['out_of_buffer'] = 1
        return False
    count = network.get('number_of_neighbour_cells_element', 0)
    neighbours = []
    for _ in range(min(count, 32)):
        neighbour = {}
        parse_rules(reader, NEIGHBOUR_CELL_RULES, neighbour, strict=True)
        if 'cell_identifier' in neighbour:
            neighbours.append(neighbour)
        if neighbour.get('out_of_buffer'):
            result['out_of_buffer'] = 1
            result['neighbours'] = neighbours
            return False
    if count > 32:
        result['neighbours_truncated'] = True
    result['neighbours'] = neighbours
    return True

def _text_bytes(reader):
    count = reader.remaining() // 8
    return bytes(bits_int(reader.bits, reader.offset + i * 8, 8) for i in range(count))


def _location_degrees(result):
    if "latitude" in result:
        latitude = result["latitude"] * 1.07288360595703e-05
        result["latitude_deg"] = latitude - 180.0 if latitude >= 90.0 else latitude
    if "longitude" in result:
        longitude = result["longitude"] * 1.07288360595703e-05
        result["longitude_deg"] = longitude - 360.0 if longitude >= 180.0 else longitude


SDS_TEXT_RULES = [
    ("time_stamp_used", 1, DIRECT), ("text_coding_scheme", 7, DIRECT),
    ("timeframe_type", 2, SWITCH, "time_stamp_used", 1),
    ("reserved", 2, SWITCH, "time_stamp_used", 1),
    ("month", 4, SWITCH, "time_stamp_used", 1),
    ("day", 5, SWITCH, "time_stamp_used", 1),
    ("hour", 5, SWITCH, "time_stamp_used", 1),
    ("minute", 6, SWITCH, "time_stamp_used", 1),
]

SDS_ENCODINGS = {
    1: "iso-8859-1", 2: "iso-8859-2", 3: "iso-8859-3", 4: "iso-8859-4",
    5: "iso-8859-5", 6: "iso-8859-6", 7: "iso-8859-7", 8: "iso-8859-8",
    9: "iso-8859-9", 10: "iso-8859-10", 11: "iso-8859-13", 12: "iso-8859-14",
    13: "iso-8859-15",
}


def _parse_sds_text(reader, result):
    parse_rules(reader, SDS_TEXT_RULES, result, strict=True)
    if result.get("out_of_buffer"):
        return
    raw = _text_bytes(reader)
    if not raw:
        return
    encoding = SDS_ENCODINGS.get(result.get("text_coding_scheme", 1))
    if encoding is None:
        result["text_encoding_unknown"] = True
        return
    result["text"] = raw.decode(encoding, errors="replace").rstrip("\x00")


def _parse_sds_tl_header(reader, result):
    if reader.remaining() < 4:
        result["out_of_buffer"] = 1
        return False
    message_type = reader.get(4)
    result["sds_tl_message_type"] = message_type
    if message_type in (0, 1):
        result["sds_tl_forward_report"] = True
        return False
    if message_type not in (2, 3):
        result["sds_tl_unsupported"] = True
        return False
    return True


def parse_sds(bits, result):
    reader = Reader(bits)
    if reader.remaining() < 8:
        result["out_of_buffer"] = 1
        return False
    protocol = reader.get(8)
    result["sds_protocol"] = protocol
    if protocol > 127 and not _parse_sds_tl_header(reader, result):
        return True
    if protocol in (2, 9, 130, 137):
        _parse_sds_text(reader, result)
    elif protocol in (3, 131):
        if reader.remaining() < 8:
            result["out_of_buffer"] = 1
            return False
        coding = reader.get(8)
        result["location_system_coding"] = coding
        if coding == 0:
            result["text_coding_scheme"] = 1
            _parse_sds_text(reader, result)
        else:
            result["location_system_unsupported"] = True
    elif protocol == 10:
        if reader.remaining() < 2:
            result["out_of_buffer"] = 1
            return False
        pdu_type = reader.get(2)
        result["location_pdu_type"] = pdu_type
        if pdu_type == 0:
            parse_rules(reader, [("time_elapsed", 2, DIRECT), ("longitude", 25, DIRECT),
                                 ("latitude", 24, DIRECT), ("position_error", 3, DIRECT),
                                 ("horizontal_velocity", 7, DIRECT), ("direction_of_travel", 4, DIRECT),
                                 ("options_bit", 1, OPTIONS), ("reason_for_sending", 8, DIRECT),
                                 ("user_defined_data", 8, DIRECT)], result)
            if not result.get("out_of_buffer"):
                _location_degrees(result)
    return True

MAC_END_RULES = [
    ("fill_bit", 1, DIRECT), ("position_of_grant", 1, DIRECT), ("length_indication", 6, DIRECT),
    ("slot_granting_flag", 1, PRESENCE, 1), ("slot_granting_element", 8, DIRECT),
]


def _real_length(bits, offset, length):
    if length <= 0:
        return length
    position = offset + length - 1
    while position > offset and bits[position] == 0:
        position -= 1
    return position - offset


def _store_fragment(fragments, timeslot, payload, header):
    if fragments is not None:
        fragments[timeslot] = {"bits": np.asarray(payload, dtype=np.int8).copy(), "header": dict(header)}


def _append_fragment(fragments, timeslot, payload):
    if fragments is None or timeslot not in fragments:
        return None
    fragment = fragments[timeslot]
    fragment["bits"] = np.concatenate((fragment["bits"], np.asarray(payload, dtype=np.int8)))
    return fragment


def _finish_fragment(fragments, timeslot, result):
    fragment = _append_fragment(fragments, timeslot, result.pop("_fragment_payload", np.zeros(0, dtype=np.int8)))
    if fragment is None:
        result["fragment_error"] = True
        result["pdu_end"] = True
        return
    fragments.pop(timeslot, None)
    for key in ("encryption_mode", "address_type", "ssi"):
        if key in fragment["header"]:
            result[key] = fragment["header"][key]
    result["reassembled"] = True
    parse_llc(Reader(fragment["bits"]), result)


def parse_mac(dec, result=None, fragments=None, timeslot=1):
    if result is None:
        result = {}
    values = np.asarray(dec, dtype=np.int8).flatten()
    if len(values) in (140, 284):
        values = values[:-16]
    reader = Reader(values)
    result["pdu_end"] = False
    try:
        pdu_type = reader.get(2)
        result["mac_type"] = pdu_type
        if pdu_type == 2:
            subtype = reader.get(2)
            result["broadcast_subtype"] = subtype
            if subtype == 0:
                parse_rules(reader, SYS_INFO_RULES, result)
            elif subtype == 1:
                parse_rules(reader, [("common_or_assigned", 1, DIRECT), ("access_code", 2, DIRECT),
                                     ("imm", 4, DIRECT), ("wt", 4, DIRECT), ("nu", 4, DIRECT),
                                     ("frame_length_factor", 1, DIRECT), ("timeslot_pointer", 4, DIRECT),
                                     ("minimum_priority", 3, DIRECT), ("optional_field_flag", 2, DIRECT)], result)
        elif pdu_type == 0:
            parse_rules(reader, MAC_RESOURCE_RULES, result)
            length = result.get("length_indication", 0)
            address_type = result.get("address_type", 0)
            if length == 0 or 59 <= length <= 61 or address_type == 0:
                result["null_pdu"] = True
                result["null_or_encrypted"] = True
                result["pdu_end"] = True
            elif result.get("encryption_mode", 0) != 0:
                result["encrypted"] = True
            else:
                parse_rules(reader, CHANNEL_ALLOCATION_RULES, result)
                if length == 63:
                    real_length = min(length * 8 - reader.offset, len(values) - reader.offset)
                    if result.get("fill_bit", 0):
                        real_length = _real_length(values, reader.offset, real_length)
                    result["fragment_start"] = True
                    if real_length >= 0:
                        payload = values[reader.offset:reader.offset + real_length]
                        _store_fragment(fragments, timeslot, payload, result)
                        if fragments is not None:
                            result["_fragment_payload"] = payload
                else:
                    parse_llc(reader, result)
        elif pdu_type == 1:
            is_end = reader.get(1)
            if is_end == 0:
                fill = reader.get(1)
                real_length = len(values) - reader.offset
                if fill:
                    real_length = _real_length(values, reader.offset, real_length)
                if real_length >= 0 and fragments is not None and timeslot in fragments:
                    _append_fragment(fragments, timeslot, values[reader.offset:reader.offset + real_length])
                    result["fragment_continuation"] = True
                else:
                    result["fragment_error"] = True
                result["pdu_end"] = True
            else:
                parse_rules(reader, MAC_END_RULES, result)
                length = result.get("length_indication", 0)
                if length > 58:
                    result["null_pdu"] = True
                    result["pdu_end"] = True
                elif fragments is None or timeslot not in fragments:
                    result["fragment_error"] = True
                    result["pdu_end"] = True
                else:
                    parse_rules(reader, CHANNEL_ALLOCATION_RULES, result)
                    real_length = min(length * 8 - reader.offset, len(values) - reader.offset)
                    if result.get("fill_bit", 0):
                        real_length = _real_length(values, reader.offset, real_length)
                    if real_length >= 0:
                        result["_fragment_payload"] = values[reader.offset:reader.offset + real_length]
                        _finish_fragment(fragments, timeslot, result)
                    else:
                        result["fragment_error"] = True
                    result["pdu_end"] = True
        elif pdu_type == 3:
            result["u_signal"] = True
            result["pdu_end"] = True
    except (ValueError, IndexError) as exc:
        result["parse_error"] = str(exc)
    result["parse_offset"] = reader.offset
    result.pop("_fragment_payload", None)
    return result


def parse_mac_pdus(dec, timeslot=1, fragments=None):
    values = np.asarray(dec, dtype=np.int8).flatten()
    if len(values) in (140, 284):
        values = values[:-16]
    results = []
    block_offset = 0
    for _ in range(5):
        if block_offset >= len(values) - 16:
            break
        result = parse_mac(values[block_offset:], fragments=fragments, timeslot=timeslot)
        results.append(result)
        if result.get("pdu_end") or result.get("null_pdu") or result.get("parse_error"):
            break
        if result.get("mac_type") == 0 and result.get("length_indication"):
            next_offset = block_offset + result["length_indication"] * 8
        else:
            next_offset = block_offset + result.get("parse_offset", 0)
        if next_offset <= block_offset:
            break
        block_offset = next_offset
    return results


class TetraControlDecoder:
    def __init__(self):
        self.reset()

    def reset(self):
        self.cell = {}
        self.sync_info = {}
        self.system_info = {}
        self.network_info = {}
        self.neighbours = []
        self.calls = {}
        self.messages = collections.deque(maxlen=200)
        self.raw_messages = collections.deque(maxlen=300)
        self.counts = collections.Counter()
        self._call_signatures = {}
        self._system_signature = None
        self._fragments = {}
        self._sequence = 0

    @staticmethod
    def _frequency(info):
        if not all(key in info for key in ("frequency_band", "main_carrier", "frequency_offset")):
            return None
        adjustment = {0: 0, 1: 6250, 2: -6250, 3: 12500}.get(info["frequency_offset"])
        if adjustment is None:
            return None
        return info["frequency_band"] * 100000000 + info["main_carrier"] * 25000 + adjustment

    def current_cell_info(self):
        info = {}
        for source in (self.cell, self.sync_info, self.system_info):
            info.update(source)
        for key, value in self.network_info.items():
            info['network_' + key] = value
        frequency = self._frequency(info)
        if frequency is not None:
            info['main_frequency'] = frequency
        return info

    def groups(self):
        grouped = {}
        for call_id, call in self.calls.items():
            if call.get('type') != 1:
                continue
            ssi = call.get('to')
            if not ssi:
                continue
            group = grouped.setdefault(ssi, {
                'ssi': ssi,
                'name': call.get('to_name') or call.get('group_name') or '',
                'priority': call.get('group_priority'),
                'calls': [],
            })
            group['calls'].append(call_id)
        return [grouped[ssi] for ssi in sorted(grouped)]

    def _add_raw(self, result):
        if result.get('cmce_name'):
            text = result['cmce_name']
            if 'call_identifier' in result:
                text += ' appel %s' % result['call_identifier']
            if result.get('text'):
                text += ' : ' + result['text']
            elif result.get('sds_protocol') is not None:
                protocol = result['sds_protocol']
                text += ' : SDS ' + SDS_PROTOCOL_NAMES.get(protocol, str(protocol))
                if result.get('sds_tl_message_type') is not None:
                    text += ' TL type %s' % result['sds_tl_message_type']
                if 'latitude_deg' in result and 'longitude_deg' in result:
                    text += ' : position %.6f, %.6f' % (result['latitude_deg'], result['longitude_deg'])
            elif result.get('network_info') is not None:
                text += ' : diffusion réseau'
        elif result.get('sds_protocol') is not None:
            protocol = result['sds_protocol']
            text = 'SDS ' + SDS_PROTOCOL_NAMES.get(protocol, str(protocol))
            if result.get('text'):
                text += ' : ' + result['text']
            elif 'latitude_deg' in result and 'longitude_deg' in result:
                text += ' : position %.6f, %.6f' % (result['latitude_deg'], result['longitude_deg'])
        elif result.get('mle_primitive_name') is not None:
            text = result['mle_primitive_name']
            if result.get('network_info') is not None:
                text += ' : %d cellule(s) voisine(s)' % len(result.get('neighbours', []))
                if result.get('out_of_buffer'):
                    text += ' (incomplet)'
        else:
            return
        self.raw_messages.append({'text': text, 'kind': 'raw'})

    def _add_message(self, text, **fields):
        entry = {"text": text}
        entry.update(fields)
        self.messages.append(entry)

    def _update_call(self, result, burst):
        if "call_identifier" not in result:
            return
        call_id = result["call_identifier"]
        call = self.calls.setdefault(call_id, {"call_id": call_id, "from": 0, "to": 0,
                                               "assigned_slot": 0, "updated": 0})
        self._sequence += 1
        call["updated"] = self._sequence
        if "ssi" in result:
            call["to"] = result["ssi"]
        if "basic_service_communication_type" in result:
            call["type"] = result["basic_service_communication_type"]
        if "carrier_number" in result:
            call["carrier"] = result["carrier_number"]
        if "call_priority" in result:
            call["priority"] = result["call_priority"]
        if "call_status" in result:
            call["status"] = result["call_status"]
        cmce = result.get("cmce_name")
        if cmce in ("D_Connect", "D_Setup", "D_TX_Granted"):
            if "transmitting_party_address_ssi" in result:
                call["from"] = result["transmitting_party_address_ssi"]
            elif "calling_party_address_ssi" in result:
                call["from"] = result["calling_party_address_ssi"]
            encrypted = any(result.get(key, 0) for key in ("encryption_mode", "encryption_control",
                                                           "basic_service_encryption_flag"))
            call["encrypted"] = bool(encrypted)
            if "simplex_duplex" in result:
                call["duplex"] = result["simplex_duplex"]
        if cmce in ("D_Release", "D_Disconnect"):
            call["from"] = 0
            call["assigned_slot"] = 0
        elif cmce == "D_TX_Ceased":
            call["from"] = 0
        elif cmce == "D_Info":
            if "slot_granting_element" in result or "timeslot_assigned" in result:
                if "ssi" in result:
                    call["from"] = result["ssi"]
                if "timeslot_assigned" in result:
                    call["assigned_slot"] = result["timeslot_assigned"]
                else:
                    slot = int(burst.get("slot") or 0)
                    if slot in (1, 2, 3, 4):
                        call["assigned_slot"] = 0x10 >> slot
        elif cmce in ("D_Connect", "D_Setup", "D_TX_Granted") or "timeslot_assigned" in result:
            if "timeslot_assigned" in result:
                call["assigned_slot"] = result["timeslot_assigned"]
            else:
                slot = int(burst.get("slot") or 0)
                if slot in (1, 2, 3, 4):
                    call["assigned_slot"] = 0x10 >> slot
        signature = (cmce, call.get("from"), call.get("to"), call.get("assigned_slot"),
                     call.get("encrypted"), call.get("duplex"), call.get("status"), call.get("priority"))
        if self._call_signatures.get(call_id) != signature:
            self._call_signatures[call_id] = signature
            self._add_message(
                "%s appel %s : From %s, To %s, TS %s" % (
                    cmce or "CMCE", call_id, call.get("from") or "—", call.get("to") or "—",
                    self._slot_names(call.get("assigned_slot", 0))),
                kind="call", call_id=call_id,
            )

    @staticmethod
    def _slot_names(mask):
        names = [str(index + 1) for index, bit in enumerate((8, 4, 2, 1)) if mask & bit]
        return ",".join(names) if names else "—"

    def _handle_result(self, result, burst):
        if result.get("parse_error"):
            return
        if result.get("out_of_buffer") and result.get("network_info") is None:
            return
        if result.get("mac_type") == 2 and result.get("broadcast_subtype") == 0:
            if "location_area" in result and "main_carrier" in result:
                frequency = self._frequency(result)
                signature = (result["location_area"], result["main_carrier"],
                             result.get("frequency_band"), result.get("frequency_offset"), frequency)
                self.system_info.update(result)
                self.system_info["main_frequency"] = frequency
                if signature != self._system_signature:
                    self._system_signature = signature
                    self._add_message("Informations système : LA %s, porteuse principale %s Hz" % (
                        result["location_area"], frequency if frequency is not None else "—"), kind="system")
        if result.get("network_info") is not None:
            self.network_info.update(result["network_info"])
            self.neighbours = [dict(item) for item in result.get("neighbours", [])]
            suffix = " incomplète" if result.get("out_of_buffer") else ""
            self._add_message("Diffusion réseau%s : %d cellule(s) voisine(s)" % (suffix, len(self.neighbours)), kind="network")
        if "cmce_name" in result:
            self._update_call(result, burst)
        if result.get("text"):
            self._add_message("SDS texte : %s" % result["text"], kind="sds")
        elif "latitude_deg" in result and "longitude_deg" in result:
            self._add_message("SDS position : %.6f, %.6f" % (
                result["latitude_deg"], result["longitude_deg"]), kind="sds")
        elif result.get("sds_protocol") is not None and not result.get("cmce_name"):
            if result.get("sds_tl_forward_report"):
                self._add_message("SDS TL forwarding/reporting : texte non décodé", kind="sds")
            else:
                self._add_message("SDS protocole %s" % result["sds_protocol"], kind="sds")
        self._add_raw(result)

    def process_burst(self, burst):
        if not isinstance(burst, dict):
            return
        bits = np.asarray(burst.get("bits", []), dtype=np.int8).flatten()
        if len(bits) < 510:
            return
        cell = burst.get("cell") or self.cell
        if not cell or not all(key in cell for key in ("mcc", "mnc", "colour")):
            return
        kind = burst.get("kind")
        bsch_valid = bool(burst.get("bsch_valid", True))
        if kind == "synchro" and not bsch_valid:
            cell = self.cell or cell
        self.cell = dict(cell)
        if kind == "synchro":
            if bsch_valid:
                self.sync_info = dict(cell)
            candidates = (("bkn2", bits[282:498], False),)
        else:
            candidates = (
                ("pair", np.concatenate((bits[14:230], bits[282:498])), True),
                ("bkn1", bits[14:230], False),
                ("bkn2", bits[282:498], False),
            )
        for name, raw, paired in candidates:
            decoded = decode_block(raw, self.cell, paired)
            if decoded is None:
                self.counts[name + "_bad"] += 1
                continue
            self.counts[name + "_ok"] += 1
            timeslot = int(burst.get("slot") or self.cell.get("timeslot") or 1)
            for result in parse_mac_pdus(decoded, timeslot=timeslot, fragments=self._fragments):
                self._handle_result(result, burst)

    def slots(self):
        selected = [None, None, None, None]
        for call in sorted(self.calls.values(), key=lambda item: item.get("updated", 0)):
            mask = call.get("assigned_slot", 0)
            for index, bit in enumerate((8, 4, 2, 1)):
                if mask & bit and call.get("from"):
                    selected[index] = call
        return selected
