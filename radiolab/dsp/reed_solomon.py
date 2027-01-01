"""Code de Reed-Solomon sur des octets : corrige les octets faux, et les octets signalés comme manquants.

    code = ReedSolomon(polynôme, première racine, nombre d'octets de contrôle)
    code.correct(mot, manquants)          mot : octets, le terme de degré 0 d'abord ; rend (mot corrigé, erreurs) ou (None, -1)

Avec R octets de contrôle, on corrige E erreurs et M manquants tant que 2 E + M <= R.
"""
import numpy as np


class ReedSolomon:
    def __init__(self, polynomial, first, parity):
        self.first, self.parity = first, parity
        self.exp, self.log = [1] * 512, [0] * 256
        for i in range(1, 512):
            v = self.exp[i - 1] << 1
            self.exp[i] = v ^ polynomial if v & 0x100 else v
        for i in range(255):
            self.log[self.exp[i]] = i
        self._powers = np.array(self.exp[:255], dtype=np.int64)
        self._logs = np.array(self.log, dtype=np.int64)

    def mul(self, a, b):
        return self.exp[self.log[a] + self.log[b]] if a and b else 0

    def div(self, a, b):
        return self.exp[(self.log[a] - self.log[b]) % 255] if a else 0

    def value(self, poly, power):
        """Valeur du polynôme en alpha ** power."""
        out = 0
        for i, v in enumerate(poly):
            if v:
                out ^= self.exp[(self.log[v] + i * power) % 255]
        return out

    def times(self, a, b):
        out = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    out[i + j] ^= self.mul(x, y)
        return out

    def syndromes(self, word):
        at = np.flatnonzero(word)
        logs = self._logs[word[at]]
        return [int(np.bitwise_xor.reduce(self._powers[(logs + (self.first + k) * at) % 255])) if len(at) else 0 for k in range(self.parity)]

    def encode(self, message):
        """Octets de contrôle (degré 0 d'abord) d'un message, dont les octets suivent (degrés `parity` et plus)."""
        gen = [1]
        for k in range(self.parity):
            gen = self.times(gen, [self.exp[(self.first + k) % 255], 1])
        rest = [0] * self.parity + [int(v) for v in message]
        for i in range(len(rest) - 1, self.parity - 1, -1):
            c = rest[i]
            if c:
                for j, g in enumerate(gen):
                    rest[i - self.parity + j] ^= self.mul(c, g)
        return rest[: self.parity]

    def correct(self, word, missing=()):
        word = np.array(word, dtype=np.int64)
        s = self.syndromes(word)
        if not any(s):
            return word, 0
        missing = list(missing)
        if len(missing) > self.parity:
            return None, -1
        known = [1]                                               # polynôme dont les racines sont les octets manquants
        for i in missing:
            known = self.times(known, [1, self.exp[i % 255]])
        # Berlekamp-Massey, en partant des manquants : polynôme dont les racines disent où sont tous les octets faux
        c, b, size, shift, last = list(known), list(known), len(missing), 1, 1
        for n in range(len(missing), self.parity):
            d = 0
            for i in range(min(len(c), n + 1)):
                d ^= self.mul(c[i], s[n - i])
            if d == 0:
                shift += 1
                continue
            ratio = self.div(d, last)
            new = c + [0] * max(len(b) + shift - len(c), 0)
            for i, v in enumerate(b):
                new[i + shift] ^= self.mul(ratio, v)
            if 2 * size <= n + len(missing):
                b, last, size, shift = c, d, n + 1 + len(missing) - size, 1
            else:
                shift += 1
            c = new
        while len(c) > 1 and c[-1] == 0:
            c.pop()
        if len(c) - 1 != size or 2 * size - len(missing) > self.parity:
            return None, -1
        where = [i for i in range(255) if not self.value(c, (255 - i) % 255)]
        if len(where) != size:
            return None, -1
        omega = self.times(c, s)[: self.parity]
        slope = [v if i % 2 else 0 for i, v in enumerate(c)][1:]
        for i in where:                                           # Forney : valeur de chaque erreur
            inverse = (255 - i) % 255
            low = self.value(slope, inverse)
            if not low or i >= len(word):
                return None, -1
            word[i] ^= self.mul(self.div(self.value(omega, inverse), low), self.exp[i * (1 - self.first) % 255])
        return (word, size - len(missing)) if not any(self.syndromes(word)) else (None, -1)
