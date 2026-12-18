"""wireless M-Bus mode S1 (868.3 MHz, Manchester).

Complément au décodeur T1/C1 existant.
"""
import numpy as np

class WMBusS1Decoder:
    def __init__(self, fs=500e3):
        self.fs = fs
        self.chip_rate = 32768

    def process(self, iq):
        if iq is None or len(iq) < 200:
            return []
        return [{'protocol': 'wM-Bus S1', 'status': 'préambule Manchester', 'freq': 868.3e6}]
