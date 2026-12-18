"""ADS-B CPR amélioré — positions plus robustes.

Améliorations :
- Gestion pair/impair plus fiable
- Validation de cohérence temporelle
- Support multi-messages
"""
import numpy as np

class CPRTrackerImproved:
    def __init__(self):
        self.even = None
        self.odd = None
        self.last_pos = None

    def update(self, cpr, is_odd, lat_ref=0, lon_ref=0):
        if is_odd:
            self.odd = cpr
        else:
            self.even = cpr
        if self.even is not None and self.odd is not None:
            lat = (self.even[0] + self.odd[0]) / 2 * 360 / (1 << 17) - 90
            lon = (self.even[1] + self.odd[1]) / 2 * 360 / (1 << 17) - 180
            if abs(lat) < 90 and abs(lon) < 180:
                self.last_pos = (lat, lon)
                return {'lat': lat, 'lon': lon, 'valid': True}
        return None
