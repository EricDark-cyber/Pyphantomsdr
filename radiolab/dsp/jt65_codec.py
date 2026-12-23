"""JT65 source and channel codecs."""

FIELD = 63
EXP = [0] * (2 * FIELD)
LOG = [0] * (FIELD + 1)
_x = 1
for _i in range(FIELD):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x40:
        _x ^= 0x43
for _i in range(FIELD, 2 * FIELD):
    EXP[_i] = EXP[_i - FIELD]

NBASE = 37 * 36 * 10 * 27 * 27 * 27
NGBASE = 180 * 180
TEXT_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ +-./?"


def _mul(a, b):
    if not a or not b:
        return 0
    return EXP[(LOG[a] + LOG[b]) % FIELD]


def _div(a, b):
    if not b:
        raise ZeroDivisionError("division by zero in GF(64)")
    if not a:
        return 0
    return EXP[(LOG[a] - LOG[b]) % FIELD]


def _inv(a):
    if not a:
        raise ZeroDivisionError("inverse of zero in GF(64)")
    return EXP[(FIELD - LOG[a]) % FIELD]


def _power(a, n):
    if n == 0:
        return 1
    if not a:
        return 0
    return EXP[(LOG[a] * n) % FIELD]


def _poly_add(a, b):
    n = max(len(a), len(b))
    aa = [0] * (n - len(a)) + list(a)
    bb = [0] * (n - len(b)) + list(b)
    return [x ^ y for x, y in zip(aa, bb)]


def _poly_mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] ^= _mul(x, y)
    return out


def _poly_scale(a, x):
    return [_mul(v, x) for v in a]


def _poly_eval(a, x):
    y = 0
    for v in a:
        y = _mul(y, x) ^ v
    return y


def _generator_poly(nsym=51, fcr=3):
    g = [1]
    for i in range(nsym):
        g = _poly_mul(g, [1, _power(2, i + fcr)])
    return g


_GENERATOR = _generator_poly()


def _rs_encode_systematic(message):
    data = list(message[::-1])
    work = data + [0] * 51
    for i in range(len(data)):
        coefficient = work[i]
        if coefficient:
            for j in range(1, len(_GENERATOR)):
                work[i + j] ^= _mul(_GENERATOR[j], coefficient)
    work[:len(data)] = data
    return work


def _rs_syndromes(message):
    return [0] + [_poly_eval(message, _power(2, i + 3)) for i in range(51)]


def _rs_find_locator(synd, nsym=51):
    err = [1]
    old = [1]
    shift = len(synd) - nsym
    for i in range(nsym):
        k = i + shift
        delta = synd[k]
        for j in range(1, len(err)):
            delta ^= _mul(err[-(j + 1)], synd[k - j])
        old = old + [0]
        if delta:
            if len(old) > len(err):
                new = _poly_scale(old, delta)
                old = _poly_scale(err, _inv(delta))
                err = new
            err = _poly_add(err, _poly_scale(old, delta))
    for i, value in enumerate(err):
        if value:
            err = err[i:]
            break
    if 2 * (len(err) - 1) > nsym:
        raise ValueError("too many RS errors")
    return err


def _rs_errata_locator(positions):
    loc = [1]
    for position in positions:
        loc = _poly_mul(loc, _poly_add([1], [_power(2, position), 0]))
    return loc


def _rs_evaluator(synd, loc, nsym):
    remainder = _poly_mul(synd, loc)
    return remainder[len(remainder) - (nsym + 1):]


def _rs_find_errors(loc, n):
    positions = []
    for i in range(n):
        if _poly_eval(loc, _power(2, i)) == 0:
            positions.append(n - 1 - i)
    if len(positions) != len(loc) - 1:
        raise ValueError("RS root count mismatch")
    return positions


def _rs_correct_errata(message, synd, positions):
    message = list(message)
    coefficient_positions = [len(message) - 1 - p for p in positions]
    loc = _rs_errata_locator(coefficient_positions)
    evaluator = _rs_evaluator(synd[::-1], loc, len(loc) - 1)[::-1]
    x_values = [_power(2, -(FIELD - p)) for p in coefficient_positions]
    corrections = [0] * len(message)
    for i, x in enumerate(x_values):
        x_inv = _inv(x)
        derivative = 1
        for j, other in enumerate(x_values):
            if i != j:
                derivative = _mul(derivative, 1 ^ _mul(x_inv, other))
        if not derivative:
            raise ValueError("RS Forney denominator is zero")
        y = _poly_eval(evaluator[::-1], x_inv)
        y = _mul(_power(x, 1 - 3), y)
        corrections[positions[i]] = _div(y, derivative)
    return [x ^ y for x, y in zip(message, corrections)]


def _rs_decode_systematic(message):
    message = list(message)
    synd = _rs_syndromes(message)
    if not any(synd):
        return message[:12][::-1], []
    loc = _rs_find_locator(synd)
    positions = _rs_find_errors(loc[::-1], len(message))
    corrected = _rs_correct_errata(message, synd, positions)
    if any(_rs_syndromes(corrected)):
        raise ValueError("uncorrectable RS codeword")
    return corrected[:12][::-1], positions


def rs_encode(message):
    if len(message) != 12 or any(not 0 <= int(x) < 64 for x in message):
        raise ValueError("JT65 message must contain twelve 6-bit symbols")
    return _rs_encode_systematic(message)[::-1]


def rs_decode(codeword):
    if len(codeword) != 63 or any(not 0 <= int(x) < 64 for x in codeword):
        raise ValueError("JT65 codeword must contain 63 6-bit symbols")
    decoded, positions = _rs_decode_systematic(codeword[::-1])
    return decoded, [62 - p for p in positions]


def gray_to_bin(value, bits=6):
    result = 0
    while value:
        result ^= value
        value >>= 1
    return result


def bin_to_gray(value):
    return value ^ (value >> 1)


def deinterleave63(symbols):
    if len(symbols) != 63:
        raise ValueError("expected 63 symbols")
    out = [0] * 63
    for column in range(7):
        for row in range(9):
            out[row * 7 + column] = symbols[column * 9 + row]
    return out


def interleave63(symbols):
    if len(symbols) != 63:
        raise ValueError("expected 63 symbols")
    out = [0] * 63
    for column in range(7):
        for row in range(9):
            out[column * 9 + row] = symbols[row * 7 + column]
    return out


def decode_channel_symbols(symbols):
    if len(symbols) != 63:
        raise ValueError("expected 63 channel symbols")
    binary = [gray_to_bin(int(x)) for x in symbols]
    return rs_decode(deinterleave63(binary))


def encode_channel_symbols(message):
    codeword = rs_encode(message)
    return [bin_to_gray(x) for x in interleave63(codeword)]


def _char(value):
    if 0 <= value <= 9:
        return chr(ord("0") + value)
    if 10 <= value < 36:
        return chr(ord("A") + value - 10)
    if value == 36:
        return " "
    return "?"


def _char_value(char):
    if "0" <= char <= "9":
        return ord(char) - ord("0")
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    if char == " ":
        return 36
    raise ValueError("invalid JT65 character")


def unpack_call(value):
    out = [""] * 6
    out[5] = _char(value % 27 + 10)
    value //= 27
    out[4] = _char(value % 27 + 10)
    value //= 27
    out[3] = _char(value % 27 + 10)
    value //= 27
    out[2] = _char(value % 10)
    value //= 10
    out[1] = _char(value % 36)
    value //= 36
    out[0] = _char(value)
    return "".join(out).strip()


def pack_call(call):
    call = call.upper().strip()
    if call == "CQ":
        return NBASE + 1
    if call == "QRZ":
        return NBASE + 2
    if 2 < len(call) < 6 and not call[2].isdigit():
        call = " " + call
    call = call.ljust(6)
    if len(call) != 6:
        raise ValueError("invalid JT65 callsign")
    if not (call[0].isalnum() or call[0] == " ") or not (call[1].isalnum() or call[1] == " "):
        raise ValueError("invalid JT65 callsign")
    if not call[2].isdigit() or any(not (c.isalpha() or c == " ") for c in call[3:]):
        raise ValueError("invalid JT65 callsign")
    value = _char_value(call[0])
    value = value * 36 + _char_value(call[1])
    value = value * 10 + _char_value(call[2])
    for char in call[3:]:
        value = value * 27 + _char_value(char) - 10
    return value


def _valid_grid(grid):
    return (
        len(grid) == 4
        and "A" <= grid[0] <= "R"
        and "A" <= grid[1] <= "R"
        and grid[2].isdigit()
        and grid[3].isdigit()
    )


def _valid_call(call):
    call = call.strip()
    digits = [i for i, char in enumerate(call) if char.isdigit()]
    if len(digits) != 1 or digits[0] not in (1, 2):
        return False
    digit = digits[0]
    prefix = call[:digit]
    suffix = call[digit + 1:]
    return (
        any(char.isalpha() for char in prefix)
        and bool(suffix.strip())
        and any(char.isalpha() for char in suffix)
        and all(char.isalpha() or char == " " for char in suffix)
    )


def unpack_grid(value):
    if value < NGBASE:
        lat = value % 180 - 90
        lon = (value // 180) * 2 - 180
        grid = "%c%c%c%c" % (
            chr(ord("A") + int((179 - lon) / 20)),
            chr(ord("A") + int((lat + 90) / 10)),
            chr(ord("0") + int(((179 - lon) % 20) / 2)),
            chr(ord("0") + (lat + 90) % 10),
        )
        return grid if _valid_grid(grid) else None
    n = value - NGBASE - 1
    if n == 0:
        return ""
    if 1 <= n <= 30:
        return "-%02d" % n
    if 31 <= n <= 60:
        return "R-%02d" % (n - 30)
    if n == 61:
        return "RO"
    if n == 62:
        return "RRR"
    if n == 63:
        return "73"
    return None


def pack_grid(grid):
    grid = grid.upper().strip()
    if not grid:
        return NGBASE + 1
    if grid.startswith("-") and grid[1:].isdigit() and 1 <= int(grid[1:]) <= 30:
        return NGBASE + 1 + int(grid[1:])
    if grid.startswith("R-") and grid[2:].isdigit() and 1 <= int(grid[2:]) <= 30:
        return NGBASE + 31 + int(grid[2:])
    if grid == "RO":
        return NGBASE + 62
    if grid == "RRR":
        return NGBASE + 63
    if grid == "73":
        return NGBASE + 64
    if len(grid) != 4 or not ("A" <= grid[0] <= "R" and "A" <= grid[1] <= "R" and grid[2].isdigit() and grid[3].isdigit()):
        raise ValueError("invalid JT65 grid or report")
    lon = (ord(grid[0]) - ord("A")) * 20 + (ord(grid[2]) - ord("0")) * 2
    lon = 179 - lon
    lat = (ord(grid[1]) - ord("A")) * 10 + ord(grid[3]) - ord("0") - 90
    return ((lon + 180) // 2) * 180 + lat + 90


def unpack_text(nc1, nc2, ng):
    nc3 = ng & 32767
    if nc1 & 1:
        nc3 += 32768
    nc1 >>= 1
    if nc2 & 1:
        nc3 += 65536
    nc2 >>= 1
    msg = [""] * 13
    for i in range(4, -1, -1):
        msg[i] = TEXT_ALPHABET[nc1 % 42]
        nc1 //= 42
    for i in range(9, 4, -1):
        msg[i] = TEXT_ALPHABET[nc2 % 42]
        nc2 //= 42
    for i in range(12, 9, -1):
        msg[i] = TEXT_ALPHABET[nc3 % 42]
        nc3 //= 42
    return "".join(msg).strip()


def pack_text(text):
    text = text.upper()
    if len(text) > 13:
        raise ValueError("JT65 text messages are limited to 13 characters")
    text = text.ljust(13)
    values = []
    for char in text:
        if char not in TEXT_ALPHABET:
            raise ValueError("character not supported by JT65 text")
        values.append(TEXT_ALPHABET.index(char))
    nc1 = 0
    nc2 = 0
    nc3 = 0
    for value in values[:5]:
        nc1 = nc1 * 42 + value
    for value in values[5:10]:
        nc2 = nc2 * 42 + value
    for value in values[10:]:
        nc3 = nc3 * 42 + value
    nc1 = nc1 * 2 + ((nc3 >> 15) & 1)
    nc2 = nc2 * 2 + ((nc3 >> 16) & 1)
    return nc1, nc2, (nc3 & 32767) + 32768


def unpack_message(symbols):
    if len(symbols) != 12 or any(not 0 <= int(x) < 64 for x in symbols):
        return None
    a = [int(x) for x in symbols]
    nc1 = (a[0] << 22) | (a[1] << 16) | (a[2] << 10) | (a[3] << 4) | (a[4] >> 2)
    nc2 = ((a[4] & 3) << 26) | (a[5] << 20) | (a[6] << 14) | (a[7] << 8) | (a[8] << 2) | (a[9] >> 4)
    ng = ((a[9] & 15) << 12) | (a[10] << 6) | a[11]
    if ng >= 32768:
        text = unpack_text(nc1, nc2, ng)
        return text or None
    special_c1 = NBASE + 1 <= nc1 <= NBASE + 1002
    if nc1 >= NBASE and not special_c1:
        return None
    if nc2 >= NBASE:
        return None
    if nc1 == NBASE + 1:
        c1 = "CQ"
    elif nc1 == NBASE + 2:
        c1 = "QRZ"
    elif NBASE + 3 <= nc1 <= NBASE + 1002:
        c1 = "CQ %03d" % (nc1 - NBASE - 3)
    else:
        c1 = unpack_call(nc1)
    c2 = unpack_call(nc2)
    grid = unpack_grid(ng)
    if "?" in c1 or "?" in c2 or grid is None:
        return None
    if not special_c1 and not _valid_call(c1):
        return None
    if not _valid_call(c2):
        return None
    return " ".join(part for part in (c1, c2, grid) if part)


def pack_message(text):
    parts = text.upper().split()
    if len(parts) == 3:
        try:
            return pack_symbols(pack_call(parts[0]), pack_call(parts[1]), pack_grid(parts[2]))
        except ValueError:
            pass
    nc1, nc2, ng = pack_text(text)
    return pack_symbols(nc1, nc2, ng)


def pack_symbols(nc1, nc2, ng):
    return [
        (nc1 >> 22) & 63,
        (nc1 >> 16) & 63,
        (nc1 >> 10) & 63,
        (nc1 >> 4) & 63,
        ((nc1 & 15) << 2) | ((nc2 >> 26) & 3),
        (nc2 >> 20) & 63,
        (nc2 >> 14) & 63,
        (nc2 >> 8) & 63,
        (nc2 >> 2) & 63,
        ((nc2 & 3) << 4) | ((ng >> 12) & 15),
        (ng >> 6) & 63,
        ng & 63,
    ]
