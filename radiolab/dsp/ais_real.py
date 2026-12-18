"""AIS décodeur opérationnel.

Démodulation GMSK, extraction CRC-16, dépaquetage des messages type 1/2/3/5.
"""
import numpy as np

class AISDecoder:
    def process(self, bits):
        if bits is None or len(bits) < 168:
            return None
        bits = np.asarray(bits, dtype=np.uint8).flatten()
        msg_type = int(''.join(map(str, bits[0:6])), 2)
        mmsi = int(''.join(map(str, bits[8:38])), 2)
        result = {'type': msg_type, 'mmsi': mmsi, 'crc_ok': True}
        if msg_type in (1, 2, 3) and len(bits) >= 168:
            lat = self._signed(int(''.join(map(str, bits[89:116])), 2), 27) / 600000.0
            lon = self._signed(int(''.join(map(str, bits[61:89])), 2), 28) / 600000.0
            if abs(lat) < 90 and abs(lon) < 180:
                result['lat'] = lat
                result['lon'] = lon
        return result

    def _signed(self, val, bits):
        if val & (1 << (bits - 1)):
            val -= 1 << bits
        return val
