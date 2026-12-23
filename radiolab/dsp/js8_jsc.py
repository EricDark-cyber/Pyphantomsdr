"""Décompression JSC des messages JS8Call."""
from .js8_jsc_data import load_map

_MAP = None


def _map():
    global _MAP
    if _MAP is None:
        _MAP = load_map()
    return _MAP


def decompress(bits):
    """Décode une suite de bits JSC (4 bits par octet logique)."""
    bits = "".join(str(int(bit)) for bit in bits)
    values = []
    separators = []
    index = 0
    while index < len(bits):
        if index + 4 > len(bits):
            break
        value = int(bits[index:index + 4], 2)
        values.append(value)
        index += 4
        if value < 7:
            if index < len(bits) and bits[index] == "1":
                separators.append(len(values) - 1)
            index += 1
    base = [0] * 8
    for i in range(1, 8):
        base[i] = base[i - 1] + (7 if i == 1 else 7 * 9 ** (i - 1))
    table = _map()
    output = []
    start = 0
    while start < len(values):
        k = 0
        value = 0
        while start + k < len(values) and values[start + k] >= 7:
            value = value * 9 + values[start + k] - 7
            k += 1
        if value >= 262144 or start + k >= len(values):
            break
        value = value * 7 + values[start + k] + base[k]
        if value >= 262144:
            break
        output.append(table[value])
        if separators and separators[0] == start + k:
            output.append(" ")
            separators.pop(0)
        start += k + 1
    return "".join(output)
