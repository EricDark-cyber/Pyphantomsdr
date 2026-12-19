#!/usr/bin/env python3
"""Compare deux logs de décodage FT8 sur la même période :
  - un log PyPhantomSDR   : 2026-12-19 16:00:00  7.074 MHz  FT8  CQ F1ABC JN18  -13dB   779Hz  [...]
  - un ALL.TXT de WSJT-X  : 261219_160000     7.074 Rx FT8  -13  0.1  779 CQ F1ABC JN18

Appariement : même message (texte normalisé) à ± --win secondes (les stations FT8 répètent
leur message d'une tranche à l'autre ; l'appariement glouton au plus proche voisin gère ça).

Usage :
    python tools/compare_ft8_logs.py pyphantom_FT8.log WSJT-X_ALL.TXT [--date 2026-12-19] [--win 25]

Affiche : nombre de décodages de chaque côté, appariés, unilatéraux de chaque côté,
écarts SNR et DF sur les appariés, et quelques exemples de chaque côté.
"""
import argparse
import datetime
import re
import sys

PP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2}):(\d{2})\s+([\d.]+) MHz\s+FT8\s+(.*?)\s+(-?\d+)dB\s+(\d+)Hz")
WX_RE = re.compile(r"^(\d{6})_(\d{2})(\d{2})(\d{2})\s+([\d.]+)\s+Rx\s+FT8\s+(-?\d+)\s+-?[\d.]+\s+(\d+)\s+(.*)$")

norm = lambda m: re.sub(r"\s+", " ", m.strip().upper())


def parse_pyphantom(path, day, freq=""):
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = PP_RE.match(line)
        if m and (not freq or m.group(5) == freq):
            d = datetime.date.fromisoformat(m.group(1))
            t = datetime.datetime.combine(d, datetime.time(int(m.group(2)), int(m.group(3)), int(m.group(4))))
            out.append(dict(t=t.timestamp(), msg=norm(m.group(6)), snr=int(m.group(7)), df=int(m.group(8)), raw=line.strip()))
    return out, day


def parse_wsjt_x(path, day, freq=""):
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = WX_RE.match(line)
        if m and (not freq or m.group(5) == freq):
            yy, mo, dd = 2000 + int(m.group(1)[:2]), int(m.group(1)[2:4]), int(m.group(1)[4:6])
            t = datetime.datetime(yy, mo, dd, int(m.group(2)), int(m.group(3)), int(m.group(4)))
            out.append(dict(t=t.timestamp(), msg=norm(m.group(8)), snr=int(m.group(6)), df=int(m.group(7)), raw=line.strip()))
    return out


def match(a_list, b_list, win):
    """Appariement glouton : même message, |dt| <= win, plus proche voisin d'abord."""
    used, pairs = set(), []
    for a in sorted(a_list, key=lambda d: d["t"]):
        best, bd = None, 1e18
        for j, b in enumerate(b_list):
            if j in used or b["msg"] != a["msg"]:
                continue
            d = abs(a["t"] - b["t"])
            if d <= win and d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            pairs.append((a, b_list[best]))
    rest_b = [b for j, b in enumerate(b_list) if j not in used]
    rest_a = [a for a in a_list if not any(a is pa for pa, _ in pairs)]
    return pairs, rest_a, rest_b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_pyphantom")
    ap.add_argument("all_txt")
    ap.add_argument("--date", default="", help="date du jour (AAAA-MM-JJ) si le log PyPhantom n'en a pas")
    ap.add_argument("--win", type=float, default=25.0, help="fenêtre d'appariement en secondes (défaut 25)")
    ap.add_argument("--freq", default="", help="ne comparer que cette fréquence en MHz (ex. --freq 3.573)")
    args = ap.parse_args(argv)

    pp, day = parse_pyphantom(args.log_pyphantom, None, args.freq)
    if not pp and args.date:
        day = datetime.date.fromisoformat(args.date)
        pp, _ = parse_pyphantom(args.log_pyphantom, day, args.freq)
    if not pp:
        first = open(args.log_pyphantom, encoding="utf-8", errors="replace").readline()
        m = re.match(r"^(\d{4}-\d{2}-\d{2})", first)
        if not m:
            raise SystemExit("log PyPhantom non reconnu (ni date en ligne 1, ni --date)")
    wx = parse_wsjt_x(args.all_txt, None, args.freq)
    if not wx:
        raise SystemExit("ALL.TXT non reconnu (format attendu : 261219_160000  7.074 Rx FT8 ...)")

    pairs, only_pp, only_wx = match(pp, wx, args.win)
    import statistics
    ds = [a["snr"] - b["snr"] for a, b in pairs]
    dd = [a["df"] - b["df"] for a, b in pairs]
    print("PyPhantomSDR : %d décodages   |   WSJT-X : %d décodages   (fenêtre ±%.0f s)" % (len(pp), len(wx), args.win))
    print("appariés (même message) : %d  (%.0f%% de WSJT-X)" % (len(pairs), 100.0 * len(pairs) / max(1, len(wx))))
    if ds:
        print("  sur les appariés : ΔDF moyen %+.2f Hz (|max| %d Hz)   ΔSNR moyen %+.1f dB (min %+d, max %+d)"
              % (statistics.mean(dd), max(map(abs, dd)), statistics.mean(ds), min(ds), max(ds)))
    print("  seulement PyPhantom : %d      seulement WSJT-X : %d" % (len(only_pp), len(only_wx)))
    if only_wx:
        print("    SNR des ratés WSJT-X : min %d dB, moyenne %.1f dB" % (min(w["snr"] for w in only_wx), statistics.mean(w["snr"] for w in only_wx)))
    print("\nExemples seulement PyPhantom :")
    for a in only_pp[:10]:
        print("  PP  " + a["raw"])
    print("\nExemples seulement WSJT-X :")
    for b in only_wx[:10]:
        print("  WX  " + b["raw"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
