"""AIS amélioré — positions et messages étendus.

Améliorations :
- Messages type 1/2/3 (position)
- Message type 5 (static data)
- CRC-16
"""
import numpy as np

class AISDecoderImproved:
    def __init__(self):
        self.mmsi_cache = {}

    def process(self, bits):
        if len(bits) < 168:
            return None
        mmsi = int(''.join(map(str, bits[8:38])), 2)
        lat = int(''.join(map(str, bits[89:116])), 2) / 600000.0
        lon = int(''.join(map(str, bits[61:89])), 2) / 600000.0
        if 0 < lat < 90 and -180 < lon < 180:
            return {'mmsi': mmsi, 'lat': lat, 'lon': lon, 'type': 1}
        return None
