"""Vérification d'une signature Ed25519 (RFC 8032), en Python pur.

Sert à contrôler qu'une annonce MeshCore a bien été signée par la clé qu'elle annonce : on ne fait que
VÉRIFIER, avec la clé publique contenue dans l'annonce elle-même.  Aucune clé privée n'intervient ici.

Arithmétique : la courbe −x² + y² = 1 + d·x²·y² sur les entiers modulo p = 2²⁵⁵ − 19, points en coordonnées
étendues (X, Y, Z, T) avec x = X/Z, y = Y/Z, x·y = T/Z.  Une vérification demande deux multiplications d'un
point par un nombre de 253 bits : quelques millisecondes, faites une seule fois par annonce.

Plus strict que la RFC, exprès.  La courbe a 8 × ORDER points ; toute vraie clé est dans le sous-groupe d'ordre ORDER.
Huit points n'y sont pas ou n'ont pas de clé secrète (ordre 1, 2, 4, 8) : l'un d'eux donné comme clé publique fait
passer des signatures fabriquées sans rien connaître.  Les bibliothèques courantes les acceptent ; ici une clé hors du
sous-groupe est refusée, ce qu'aucun vrai nœud ne peut remarquer.  Les deux équations admises par la RFC, avec ou
sans le facteur 8, donnent alors la même réponse : on garde la seconde, celle du firmware MeshCore.
"""
from __future__ import annotations

import functools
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


@functools.lru_cache(maxsize=512)
def _public(data):
    """Le point d'une clé publique, ou None si elle est mal écrite ou hors du sous-groupe d'ordre premier.  Ce contrôle
    coûte une troisième multiplication : le résultat est gardé, les mêmes nœuds s'annoncent sans cesse."""
    point = _point(data)
    if point is None or _same(point, ZERO) or not _same(_mul(ORDER, point), ZERO):
        return None
    return point


def verify(public_key, message, signature):
    """Vrai si `signature` (64 octets) est celle de `message` par la clé publique donnée (32 octets)."""
    public_key, message, signature = bytes(public_key), bytes(message), bytes(signature)
    if len(public_key) != 32 or len(signature) != 64:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= ORDER:
        return False
    key, r = _public(public_key), _point(signature[:32])
    if key is None or r is None or _same(r, ZERO):
        return False
    h = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % ORDER
    # La clé et BASE étant dans le sous-groupe, un R qui n'y serait pas ne peut pas satisfaire l'égalité.
    return _same(_mul(s, BASE), _add(r, _mul(h, key)))
