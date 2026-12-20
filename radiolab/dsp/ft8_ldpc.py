"""Decodeur LDPC(174,91) FT8 : matrice H canonique WSJT-X (83 x 174) + belief propagation.

Matrice : ldpc_174_91_c_reordered_parity de WSJT-X (forme systematique :
les 91 premiers bits du mot de code sont le message + CRC-14, les 83 derniers
la parite). BP sum-product (tanh) avec decision dure et arret sur syndrome nul.
"""
import numpy as np

# Nm : 83 equations de parite, indices 1-origin (0 = padding)
# Source : WSJT-X ldpc_174_91_c_reordered_parity.f90
NM = [
    [4, 31, 59, 91, 92, 96, 153],
    [5, 32, 60, 93, 115, 146, 0],
    [6, 24, 61, 94, 122, 151, 0],
    [7, 33, 62, 95, 96, 143, 0],
    [8, 25, 63, 83, 93, 96, 148],
    [6, 32, 64, 97, 126, 138, 0],
    [5, 34, 65, 78, 98, 107, 154],
    [9, 35, 66, 99, 139, 146, 0],
    [10, 36, 67, 100, 107, 126, 0],
    [11, 37, 67, 87, 101, 139, 158],
    [12, 38, 68, 102, 105, 155, 0],
    [13, 39, 69, 103, 149, 162, 0],
    [8, 40, 70, 82, 104, 114, 145],
    [14, 41, 71, 88, 102, 123, 156],
    [15, 42, 59, 106, 123, 159, 0],
    [1, 33, 72, 106, 107, 157, 0],
    [16, 43, 73, 108, 141, 160, 0],
    [17, 37, 74, 81, 109, 131, 154],
    [11, 44, 75, 110, 121, 166, 0],
    [45, 55, 64, 111, 130, 161, 173],
    [8, 46, 71, 112, 119, 166, 0],
    [18, 36, 76, 89, 113, 114, 143],
    [19, 38, 77, 104, 116, 163, 0],
    [20, 47, 70, 92, 138, 165, 0],
    [2, 48, 74, 113, 128, 160, 0],
    [21, 45, 78, 83, 117, 121, 151],
    [22, 47, 58, 118, 127, 164, 0],
    [16, 39, 62, 112, 134, 158, 0],
    [23, 43, 79, 120, 131, 145, 0],
    [19, 35, 59, 73, 110, 125, 161],
    [20, 36, 63, 94, 136, 161, 0],
    [14, 31, 79, 98, 132, 164, 0],
    [3, 44, 80, 124, 127, 169, 0],
    [19, 46, 81, 117, 135, 167, 0],
    [7, 49, 58, 90, 100, 105, 168],
    [12, 50, 61, 118, 119, 144, 0],
    [13, 51, 64, 114, 118, 157, 0],
    [24, 52, 76, 129, 148, 149, 0],
    [25, 53, 69, 90, 101, 130, 156],
    [20, 46, 65, 80, 120, 140, 170],
    [21, 54, 77, 100, 140, 171, 0],
    [35, 82, 133, 142, 171, 174, 0],
    [14, 30, 83, 113, 125, 170, 0],
    [4, 29, 68, 120, 134, 173, 0],
    [1, 4, 52, 57, 86, 136, 152],
    [26, 51, 56, 91, 122, 137, 168],
    [52, 84, 110, 115, 145, 168, 0],
    [7, 50, 81, 99, 132, 173, 0],
    [23, 55, 67, 95, 172, 174, 0],
    [26, 41, 77, 109, 141, 148, 0],
    [2, 27, 41, 61, 62, 115, 133],
    [27, 40, 56, 124, 125, 126, 0],
    [18, 49, 55, 124, 141, 167, 0],
    [6, 33, 85, 108, 116, 156, 0],
    [28, 48, 70, 85, 105, 129, 158],
    [9, 54, 63, 131, 147, 155, 0],
    [22, 53, 68, 109, 121, 174, 0],
    [3, 13, 48, 78, 95, 123, 0],
    [31, 69, 133, 150, 155, 169, 0],
    [12, 43, 66, 89, 97, 135, 159],
    [5, 39, 75, 102, 136, 167, 0],
    [2, 54, 86, 101, 135, 164, 0],
    [15, 56, 87, 108, 119, 171, 0],
    [10, 44, 82, 91, 111, 144, 149],
    [23, 34, 71, 94, 127, 153, 0],
    [11, 49, 88, 92, 142, 157, 0],
    [29, 34, 87, 97, 147, 162, 0],
    [30, 50, 60, 86, 137, 142, 162],
    [10, 53, 66, 84, 112, 128, 165],
    [22, 57, 85, 93, 140, 159, 0],
    [28, 32, 72, 103, 132, 166, 0],
    [28, 29, 84, 88, 117, 143, 150],
    [1, 26, 45, 80, 128, 147, 0],
    [17, 27, 89, 103, 116, 153, 0],
    [51, 57, 98, 163, 165, 172, 0],
    [21, 37, 73, 138, 152, 169, 0],
    [16, 47, 76, 130, 137, 154, 0],
    [3, 24, 30, 72, 104, 139, 0],
    [9, 40, 90, 106, 134, 151, 0],
    [15, 58, 60, 74, 111, 150, 163],
    [18, 42, 79, 144, 146, 152, 0],
    [25, 38, 65, 99, 122, 160, 0],
    [17, 42, 75, 129, 170, 172, 0],
]


def build_H():
    """Construit la matrice H (83 x 174)."""
    m, n = 83, 174
    H = np.zeros((m, n), dtype=np.uint8)
    for i, row in enumerate(NM):
        for idx in row:
            if 0 < idx <= n:
                H[i, idx - 1] = 1
    return H


class LDPCDecoder:
    """Propagation de croyance (somme-produit) VECTORISEE par lots, plusieurs mots a la fois.

    Chaque equation de parite relie 6 ou 7 bits ; chaque bit figure dans 3 equations.  A chaque
    tour, chaque equation dit a chacun de ses bits ce qu'il devrait valoir d'apres les autres ;
    on s'arrete des que toutes les equations sont satisfaites.

    Convention d'entree : LLR > 0 => bit 1 (comme dans ft8.py).  decode() rend (reussi (B,), bits (B, 174)).
    """

    def __init__(self, H=None):
        H = build_H() if H is None else H
        self.H = H
        self.M, self.N = H.shape
        rows = [np.flatnonzero(H[i]) for i in range(self.M)]
        self.W = max(len(r) for r in rows)
        self.idx = np.full((self.M, self.W), self.N, dtype=np.int64)      # N = bit fictif (cases vides)
        self.mask = np.zeros((self.M, self.W), dtype=bool)
        for i, r in enumerate(rows):
            self.idx[i, :len(r)] = r
            self.mask[i, :len(r)] = True
        flat = self.idx.ravel()
        self.edges = np.array([np.flatnonzero(flat == n) for n in range(self.N)])    # (N, 3)

    def decode(self, llr, iters=30):
        """llr : (B, 174), positif = bit a 1.  Retourne (reussi (B,), bits (B, 174))."""
        llr = -np.atleast_2d(np.asarray(llr, dtype=np.float64))      # en interne : log(P0 / P1)
        B = llr.shape[0]
        c2v = np.zeros((B, self.M * self.W))
        done = np.zeros(B, dtype=bool)
        out = np.zeros((B, self.N), dtype=np.uint8)
        pad_l = np.full((B, 1), 1e3)
        pad_b = np.zeros((B, 1), dtype=np.int64)
        for _ in range(iters):
            tot = llr + c2v[:, self.edges].sum(axis=2)
            hard = (tot < 0).astype(np.int64)
            synd = np.concatenate([hard, pad_b], axis=1)[:, self.idx].sum(axis=2) & 1
            ok = ~synd.any(axis=1)
            new = ok & ~done
            out[new] = hard[new]
            done |= ok
            if done.all():
                break
            v2c = np.concatenate([tot, pad_l], axis=1)[:, self.idx] - c2v.reshape(B, self.M, self.W)
            t = np.tanh(np.clip(v2c, -40.0, 40.0) / 2.0)
            t = np.where(self.mask, t, 1.0)
            t = np.where(np.abs(t) < 1e-12, 1e-12, t)
            ex = np.clip(t.prod(axis=2, keepdims=True) / t, -0.999999999999, 0.999999999999)
            c2v = (2.0 * np.arctanh(ex) * self.mask).reshape(B, self.M * self.W)
        return done, out


class FT8LDPC:
    """Decodeur LDPC(174,91) par propagation de croyance.

    ANCIENNE convention conservee pour compatibilite : decode() prend 174 LLR avec
    signe >0 => bit 0 et retourne les 174 bits durs.  Le calcul reel est le
    LDPCDecoder vectorise ci-dessus (beaucoup plus rapide que l'ancienne boucle Python).
    """

    def __init__(self):
        self.H = build_H()
        self.m, self.n = self.H.shape
        self.k = 91
        self.max_iter = 100
        self._dec = LDPCDecoder(self.H)

    def decode(self, soft_bits, iters=None):
        """Decode 174 LLR (signe : >0 => bit 0). Retourne les 174 bits durs."""
        llr = -np.asarray(soft_bits[:self.n], dtype=np.float64)   # >0 => bit 1 pour LDPCDecoder
        ok, bits = self._dec.decode(llr[None, :], iters=iters or self.max_iter)
        return bits[0]

    def check(self, bits):
        """Vrai si le syndrome est nul (mot de code valide)."""
        if len(bits) < self.n:
            return False
        hard = np.asarray(bits[:self.n], dtype=np.uint8)
        return bool(np.all((self.H @ hard) % 2 == 0))
