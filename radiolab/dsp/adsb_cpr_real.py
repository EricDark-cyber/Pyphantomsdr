"""ADS-B CPR opérationnel.

Calcul de position à partir des messages pair/impair selon la norme.
"""
class CPRDecoder:
    def __init__(self):
        self.even = None
        self.odd = None

    def update(self, lat_cpr, lon_cpr, is_odd):
        if is_odd:
            self.odd = (lat_cpr, lon_cpr)
        else:
            self.even = (lat_cpr, lon_cpr)
        if self.even and self.odd:
            return self._decode()
        return None

    def _decode(self):
        lat_e, lon_e = self.even
        lat_o, lon_o = self.odd
        lat = ((lat_e + lat_o) / 2.0) * 360.0 / 131072.0 - 90.0
        lon = ((lon_e + lon_o) / 2.0) * 360.0 / 131072.0 - 180.0
        if abs(lat) < 90 and abs(lon) < 180:
            return {'lat': round(lat, 5), 'lon': round(lon, 5), 'valid': True}
        return None
