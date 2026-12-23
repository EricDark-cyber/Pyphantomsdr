"""Codec des trames JS8Call Normal et de leur couche Varicode."""
import numpy as np

from .js8_ldpc import encode_codeword
from .js8_jsc import decompress as jsc_decompress

ALPHABET72 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-+"
ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ /@"
NBASECALL = 37 * 36 * 10 * 27 * 27 * 27
NBASEGRID = 180 * 180
NUSERGRID = NBASEGRID + 10
NMAXGRID = (1 << 15) - 1

CQ = ["CQ CQ CQ", "CQ DX", "CQ QRP", "CQ CONTEST", "CQ FIELD", "CQ FD", "CQ CQ", "CQ"]
HB = ["HB"] * 8

COMMANDS = {
    " SNR?": 0, "?": 0, " DIT DIT": 1, "NACK": 2, " HEARING?": 3,
    " GRID?": 4, ">": 5, " STATUS?": 6, " STATUS": 7, " HEARING": 8,
    " MSG": 9, " MSG TO:": 10, " QUERY": 11, " QUERY MSGS": 12,
    " QUERY MSGS?": 12, " QUERY CALL": 13, "ACK": 14, " GRID": 15,
    " INFO?": 16, " INFO": 17, " FB": 18, " HW CPY?": 19, " SK": 20,
    " RR": 21, " QSL?": 22, " QSL": 23, " CMD": 24, " SNR": 25,
    " NO": 26, " YES": 27, " 73": 28, " HEARTBEAT SNR": 29, " AGN?": 30,
    " ": 31,
}
COMMAND_BY_VALUE = {}
for _name, _value in sorted(COMMANDS.items()):
    COMMAND_BY_VALUE.setdefault(_value, _name)

HUFFMAN = {
    " ": "01", "E": "100", "T": "1101", "A": "0011", "O": "11111",
    "I": "11100", "N": "10111", "S": "10100", "H": "00011", "R": "00000",
    "D": "111011", "L": "110011", "C": "110001", "U": "101101", "M": "101011",
    "W": "001011", "F": "001001", "G": "000101", "Y": "000011", "P": "1111011",
    "B": "1111001", ".": "1110100", "V": "1100101", "K": "1100100", "-": "1100001",
    "+": "1100000", "?": "1011001", "!": "1011000", '"': "1010101", "X": "1010100",
    "0": "0010101", "J": "0010100", "1": "0010001", "Q": "0010000", "2": "0001001",
    "Z": "0001000", "3": "0000101", "5": "0000100", "4": "11110101", "9": "11110100",
    "8": "11110001", "6": "11110000", "7": "11101011", "/": "11101010",
}

BASE_CALLS = {
    NBASECALL + 1: "<....>", NBASECALL + 2: "@ALLCALL", NBASECALL + 3: "@JS8NET",
    NBASECALL + 4: "@DX/NA", NBASECALL + 5: "@DX/SA", NBASECALL + 6: "@DX/EU",
    NBASECALL + 7: "@DX/AS", NBASECALL + 8: "@DX/AF", NBASECALL + 9: "@DX/OC",
    NBASECALL + 10: "@DX/AN", NBASECALL + 11: "@REGION/1", NBASECALL + 12: "@REGION/2",
    NBASECALL + 13: "@REGION/3", NBASECALL + 24: "@COMMAND", NBASECALL + 25: "@CONTROL",
    NBASECALL + 26: "@NET", NBASECALL + 27: "@NTS", NBASECALL + 33: "@APRSIS",
    NBASECALL + 34: "@RAGCHEW", NBASECALL + 35: "@JS8", NBASECALL + 36: "@EMCOMM",
    NBASECALL + 37: "@ARES", NBASECALL + 38: "@MARS", NBASECALL + 39: "@AMRRON",
    NBASECALL + 40: "@RACES", NBASECALL + 41: "@RAYNET", NBASECALL + 42: "@RADAR",
    NBASECALL + 43: "@SKYWARN", NBASECALL + 44: "@CQ", NBASECALL + 45: "@HB",
    NBASECALL + 46: "@QSO", NBASECALL + 47: "@QSOPARTY", NBASECALL + 48: "@CONTEST",
    NBASECALL + 49: "@FIELDDAY", NBASECALL + 50: "@SOTA", NBASECALL + 51: "@IOTA",
    NBASECALL + 52: "@POTA", NBASECALL + 53: "@QRP", NBASECALL + 54: "@QRO",
}
for _i in range(10):
    BASE_CALLS[NBASECALL + 14 + _i] = "@GROUP/%d" % _i
for _i in range(5):
    BASE_CALLS[NBASECALL + 28 + _i] = "@RESERVE/%d" % _i


def crc12(data):
    """CRC-12 augmented, polynôme 0xC06, bits de poids fort d'abord."""
    remainder = 0
    for byte in data:
        for shift in range(7, -1, -1):
            quotient = (remainder >> 11) & 1
            remainder = ((remainder << 1) & 0xFFF) | ((byte >> shift) & 1)
            if quotient:
                remainder ^= 0xC06
    return remainder


def _bits72(frame):
    if len(frame) != 12:
        raise ValueError("A JS8 frame contains exactly 12 characters")
    try:
        words = [ALPHABET72.index(char) for char in frame]
    except ValueError as exc:
        raise ValueError("Invalid character in JS8 frame") from exc
    return "".join(format(word, "06b") for word in words)


def _frame_from_bits(bits):
    if len(bits) != 72 or any(bit not in "01" for bit in bits):
        raise ValueError("Invalid JS8 frame bits")
    return "".join(ALPHABET72[int(bits[i:i + 6], 2)] for i in range(0, 72, 6))


def encode_message(frame, transmission_type=0):
    """Construit les 87 bits utiles (72 bits de trame, 3 bits de type, CRC-12)."""
    if not 0 <= int(transmission_type) <= 7:
        raise ValueError("JS8 transmission type must fit on three bits")
    header = _bits72(frame) + format(int(transmission_type), "03b")
    prefix = int(header, 2)
    crc_bytes = (prefix << 13).to_bytes(11, "big")
    checksum = crc12(crc_bytes) ^ 42
    return format((prefix << 12) | checksum, "087b")


def decode_message(bits87):
    """Vérifie le CRC-12 et retourne (trame 12 caractères, type sur 3 bits)."""
    bits = "".join(str(int(bit)) for bit in bits87)
    if len(bits) != 87:
        return None
    prefix = int(bits[:75], 2)
    received = int(bits[75:], 2)
    crc_bytes = (prefix << 13).to_bytes(11, "big")
    if received != (crc12(crc_bytes) ^ 42):
        return None
    try:
        return _frame_from_bits(bits[:72]), int(bits[72:75], 2)
    except ValueError:
        return None


def encode_codeword_for_frame(frame, transmission_type=0):
    return encode_codeword([int(bit) for bit in encode_message(frame, transmission_type)])


def decode_codeword(bits174):
    bits = [int(bit) for bit in bits174]
    if len(bits) != 174:
        return None
    return decode_message(bits[87:])


def unpack72(frame):
    bits = _bits72(frame)
    return int(bits[:64], 2), int(bits[64:], 2), bits


def pack72(value, remainder):
    bits = format(value & ((1 << 64) - 1), "064b") + format(remainder & 0xFF, "08b")
    return _frame_from_bits(bits)


def _alnum(index):
    return ALNUM[index] if 0 <= index < len(ALNUM) else "?"


def unpack_callsign(value, portable=False):
    value = int(value)
    if value in BASE_CALLS:
        return BASE_CALLS[value]
    if value >= NBASECALL + 55:
        return ""
    chars = [""] * 6
    value, tmp = divmod(value, 27)
    chars[5] = _alnum(tmp + 10)
    value, tmp = divmod(value, 27)
    chars[4] = _alnum(tmp + 10)
    value, tmp = divmod(value, 27)
    chars[3] = _alnum(tmp + 10)
    value, tmp = divmod(value, 10)
    chars[2] = _alnum(tmp)
    value, tmp = divmod(value, 36)
    chars[1] = _alnum(tmp)
    chars[0] = _alnum(value)
    result = "".join(chars)
    if result.startswith("3D0"):
        result = "3DA0" + result[3:]
    if result.startswith("Q") and len(result) > 1 and "A" <= result[1] <= "Z":
        result = "3X" + result[1:]
    result = result.strip()
    return result + "/P" if portable else result


def unpack_alpha_numeric50(packed):
    packed = int(packed)
    word = [""] * 11
    try:
        packed, tmp = divmod(packed, 38)
        word[10] = _alnum(tmp)
        packed, tmp = divmod(packed, 38)
        word[9] = _alnum(tmp)
        packed, tmp = divmod(packed, 38)
        word[8] = _alnum(tmp)
        packed, tmp = divmod(packed, 2)
        word[7] = "/" if tmp else " "
        for index in (6, 5, 4):
            packed, tmp = divmod(packed, 38)
            word[index] = _alnum(tmp)
        packed, tmp = divmod(packed, 2)
        word[3] = "/" if tmp else " "
        for index in (2, 1):
            packed, tmp = divmod(packed, 38)
            word[index] = _alnum(tmp)
        packed, tmp = divmod(packed, 39)
        word[0] = _alnum(tmp)
    except (IndexError, ValueError):
        return ""
    return "".join(word).replace(" ", "")


def _deg2grid(longitude, latitude):
    longitude = float(longitude)
    latitude = float(latitude)
    if longitude < -180:
        longitude += 360
    if longitude > 180:
        longitude -= 360
    nlong = int(60.0 * (180.0 - longitude) / 5)
    n1, nlong = divmod(nlong, 240)
    n2, n3 = divmod(nlong, 24)
    grid = [chr(ord("A") + n1), "", chr(ord("0") + n2), "", chr(ord("a") + n3), ""]
    nlat = int(60.0 * (latitude + 90) / 2.5)
    n1, nlat = divmod(nlat, 240)
    n2, n3 = divmod(nlat, 24)
    grid[1] = chr(ord("A") + n1)
    grid[3] = chr(ord("0") + n2)
    grid[5] = chr(ord("a") + n3)
    return "".join(grid)


def unpack_grid(value):
    value = int(value)
    if value > NBASEGRID:
        return ""
    latitude = value % 180 - 90
    longitude = (value // 180) * 2 - 180 + 2
    return _deg2grid(longitude, latitude)[:4]


def _format_snr(value):
    if value < -60 or value > 60:
        return ""
    return ("+" if value >= 0 else "") + ( "%02d" % value if value >= 0 else "%03d" % value)


def _unpack_compound_frame(frame):
    _, remainder, bits = unpack72(frame)
    flag = int(bits[:3], 2)
    if flag >= 3:
        return None
    callsign = unpack_alpha_numeric50(int(bits[3:53], 2))
    number = (int(bits[53:64], 2) << 5) | (remainder >> 3)
    return flag, callsign, number, remainder & 7


def _unpack_directed(frame):
    _, extra, bits = unpack72(frame)
    if int(bits[:3], 2) != 3:
        return None
    source = unpack_callsign(int(bits[3:31], 2), bool((extra >> 7) & 1))
    destination = unpack_callsign(int(bits[31:59], 2), bool((extra >> 6) & 1))
    command = COMMAND_BY_VALUE.get(int(bits[59:64], 2) % 32, "")
    extra %= 64
    parts = [source, destination, command]
    if extra:
        if command in (" SNR", " HEARTBEAT SNR"):
            parts.append(_format_snr(extra - 31))
        else:
            parts.append(str(extra - 31))
    return parts


def _huffman_decode(bits):
    output = []
    while bits:
        for char, code in HUFFMAN.items():
            if bits.startswith(code):
                output.append(char)
                bits = bits[len(code):]
                break
        else:
            break
    return "".join(output)


def _data_decode(frame, transmission_type):
    _, _, bits = unpack72(frame)
    if transmission_type & 4:
        end = bits.rfind("0")
        if end < 0:
            return None
        return jsc_decompress(bits[:end]) or None
    if not bits.startswith("1"):
        return None
    compressed = bits[1] == "1"
    end = bits.rfind("0")
    if end < 2:
        return None
    payload = bits[2:end]
    if compressed:
        return jsc_decompress(payload) or None
    return _huffman_decode(payload) or None


def decode_varicode(frame, transmission_type=0):
    """Traduit une trame JS8Call en texte, ou retourne None si elle est dense non lue."""
    try:
        if transmission_type & 4:
            return _data_decode(frame, transmission_type)
        if _bits72(frame).startswith("1"):
            text = _data_decode(frame, transmission_type)
            if text:
                return text
        compound = _unpack_compound_frame(frame)
        if compound is not None:
            flag, callsign, number, bits3 = compound
            if flag == 0:
                alternate = bool(number & (1 << 15))
                grid = unpack_grid(number & 0x7FFF)
                if alternate:
                    kind = CQ[bits3]
                    prefix = "@ALLCALL "
                else:
                    kind = "HEARTBEAT" if HB[bits3] == "HB" else HB[bits3]
                    prefix = "@HB "
                return "%s: %s%s %s" % (callsign, prefix, kind, grid)
            if flag in (1, 2):
                if number <= NBASEGRID:
                    extra = " " + unpack_grid(number)
                elif NUSERGRID <= number < NMAXGRID:
                    value = number - NUSERGRID
                    if value & 0x80:
                        command = " HEARTBEAT SNR" if value & 0x40 else " SNR"
                        extra = " " + command + " " + _format_snr((value & 0x3F) - 31)
                    else:
                        extra = " " + COMMAND_BY_VALUE.get(value & 0x7F, "")
                else:
                    extra = ""
                if flag == 1:
                    return "%s: %s" % (callsign, extra)
                return "%s %s" % (callsign, extra)
        directed = _unpack_directed(frame)
        if directed is not None:
            if len(directed) >= 3:
                return "%s: %s%s " % (directed[0], directed[1], " ".join(directed[2:]))
            return "".join(directed)
    except (ValueError, IndexError, TypeError):
        return None
    return frame


def decode_frame(frame, transmission_type=0):
    """Alias public utilisé par le décodeur audio."""
    return decode_varicode(frame, transmission_type)
