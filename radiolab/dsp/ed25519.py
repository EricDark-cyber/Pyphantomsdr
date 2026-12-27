"""Vérification d'une signature Ed25519 (RFC 8032), en Python pur.

Sert à contrôler qu'une annonce MeshCore a bien été signée par la clé qu'elle annonce : on ne fait que
VÉRIFIER, avec la clé publique contenue dans l'annonce elle-même.  Aucune clé privée n'intervient ici.

Arithmétique : la courbe −x² + y² = 1 + d·x²·y² sur les entiers modulo p = 2²⁵⁵ − 19, points en coordonnées
étendues (X, Y, Z, T) avec x = X/Z, y = Y/Z, x·y = T/Z.  Une vérification demande deux multiplications d'un
point par un nombre de 253 bits : quelques millisecondes, faites une seule fois par annonce.
"""
from __future__ import annotations

import hashlib

P = 2 ** 255 - 19
ORDER = 2 ** 252 + 27742317777372353535851937790883648493        # nombre de points du sous-groupe
D = -121665 * pow(121666, P - 2, P) % P
ROOT = pow(2, (P - 1) // 4, P)                                    # racine carrée de −1
ZERO = (0, 1, 1, 0)


def _add(a, b):
    x1, y1, z1, t1 = a
    x2, y2, z2, t2 = b
    e = (y1 - x1) * (y2 - x2) % P
    f = (y1 + x1) * (y2 + x2) % P
    g = 2 * D * t1 * t2 % P
    h = 2 * z1 * z2 % P
    u, v, w, s = f - e, h - g, h + g, f + e
    return u * v % P, w * s % P, v * w % P, u * s % P


def _mul(k, point):
    out = ZERO
    while k:
        if k & 1:
            out = _add(out, point)
        point = _add(point, point)
        k >>= 1
    return out


def _same(a, b):
    return (a[0] * b[2] - b[0] * a[2]) % P == 0 and (a[1] * b[2] - b[1] * a[2]) % P == 0


def _point(data):
    """Point écrit sur 32 octets (y, et le signe de x dans le dernier bit), ou None s'il n'est pas sur la courbe."""
    y = int.from_bytes(data, "little")
    sign, y = y >> 255, y & ((1 << 255) - 1)
    if y >= P:
        return None
    square = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    x = pow(square, (P + 3) // 8, P)
    if (x * x - square) % P:
        x = x * ROOT % P
    if (x * x - square) % P or (x == 0 and sign):
        return None
    if x & 1 != sign:
        x = P - x
    return x, y, 1, x * y % P


def _bytes(point):
    x, y, z, _ = point
    inverse = pow(z, P - 2, P)
    x, y = x * inverse % P, y * inverse % P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


BASE = _point((4 * pow(5, P - 2, P) % P).to_bytes(32, "little"))


def verify(public_key, message, signature):
    """Vrai si `signature` (64 octets) est celle de `message` par la clé publique donnée (32 octets)."""
    public_key, message, signature = bytes(public_key), bytes(message), bytes(signature)
    if len(public_key) != 32 or len(signature) != 64:
        return False
    key, r = _point(public_key), _point(signature[:32])
    s = int.from_bytes(signature[32:], "little")
    if key is None or r is None or s >= ORDER:
        return False
    h = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % ORDER
    return _same(_mul(s, BASE), _add(r, _mul(h, key)))
