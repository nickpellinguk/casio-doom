#!/usr/bin/env python3
"""Run-length floor (Python model). The view snaps to multiples of 30 degrees; by the hex
symmetry (60-degree rotations about a hex centre) every view is one of two canonical directions,
0 or 30 degrees. For each, offline:
  * the floor slice across the view (one lattice period L_lat long) at 16 depth phases, as the
    positions where the line crosses an edge (each becomes one lit pixel), and
  * for each phase, the edge pieces lying along the slice inside that phase's depth band
    (lit runs, for the edges parallel to the rows);
  * per row, the pixel length of one lattice period, S(y) (pre-scaled: no multiplies at run time).
Per frame and row: depth phase = frac(forward position + row depth) -> slice; the sideways
start = frac(sideways position + row constant) -> first crossing; then step crossing offsets
(pre-scaled) across the row, one lit pixel each, and OR in the along-row runs of the phases the
row's depth band covers. Clipped below the walls.
"""
import math, os, sys
from PIL import Image
import hexlines as X, runstrips as R, zones as Z, floorcmp as C

W, H, HOR, K = 95, 63, 31, 46
PLANE = math.tan(math.radians(66) / 2)
SIZE = 0.375; SIDE = SIZE / math.sqrt(3)
PH = 64; FAR = 3.0
DIRS = {0: (SIZE, math.sqrt(3) * SIZE), 1: (math.sqrt(3) * SIZE, SIZE)}   # canonical: (L_fwd, L_lat)


def cell(x, y): return X.hexcell(x, y, SIZE)


def axes(k):                               # canonical direction k (0: 0 deg, 1: 30 deg)
    a = math.radians(30 * k); return (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))


def fam(r):                                # family r: normal n, along tau (pointy-top: vertical edges)
    th = r * math.pi / 3
    return (math.cos(th), math.sin(th)), (-math.sin(th), math.cos(th))


def build():
    """Offline: per direction and phase, the crossings (u in [0,1) of a period, family r)."""
    T = {}; DV = SIZE / 2
    for k, (Lf, Ll) in DIRS.items():
        fwd, rgt = axes(k); ph = []
        for p in range(PH):
            d = (p + 0.5) / PH * Lf; p0 = (fwd[0] * d, fwd[1] * d); cr = []
            for r in range(3):
                n, tau = fam(r); a = n[0] * p0[0] + n[1] * p0[1]; b = Ll * (n[0] * rgt[0] + n[1] * rgt[1])
                if abs(b) < 1e-9: continue                  # parallel to the slice: the along-row case
                lo, hi = sorted((a, a + b))
                for m in range(math.ceil(lo / DV), math.floor(hi / DV) + 1):
                    u = (m * DV - a) / b
                    if not 0 <= u < 1: continue
                    q = (p0[0] + u * Ll * rgt[0], p0[1] + u * Ll * rgt[1])
                    t = tau[0] * q[0] + tau[1] * q[1]
                    cr.append((u, r, (t / SIDE + (0.5 if m & 1 else 2.0)) % 3))   # every crossing, dash phase
            ph.append((sorted(cr), []))
        T[k] = ph
    return T


def vanish(k, r):                          # family r's vanishing column in canonical view k (None: parallel)
    fwd, rgt = axes(k); n, tau = fam(r)
    tf, tr = tau[0] * fwd[0] + tau[1] * fwd[1], tau[0] * rgt[0] + tau[1] * rgt[1]
    if abs(tf) < 1e-9: return None
    return (W - 1) / 2 + (W / 2 / PLANE) * tr / tf


TABLES = None


def canon(px, py, ang_k):
    """View direction ang_k * 30 deg -> canonical (k, position) by a hex-centre rotation."""
    rot = -math.radians(60 * (ang_k // 2))
    c, s = math.cos(rot), math.sin(rot)
    return ang_k % 2, (px * c - py * s, px * s + py * c)


def floor(px, py, ang_k, wb, img, stats):
    global TABLES
    if TABLES is None: TABLES = build()
    k, (cx, cy) = canon(px, py, ang_k % 12)
    Lf, Ll = DIRS[k]; fwd, rgt = axes(k)
    pf = (cx * fwd[0] + cy * fwd[1]) / Lf                  # forward position, in periods
    pr = (cx * rgt[0] + cy * rgt[1]) / Ll                  # sideways position, in periods
    def plot(x, y):
        if 0 <= x < W and y >= wb[x] and img[y][x]: img[y][x] = 0; stats["px"] += 1
    for y in range(HOR + 1, H):
        d = K / (2 * (y - HOR))
        if d > FAR: continue
        S = Ll * W / (2 * d * PLANE)                       # pixels per period on this row (table)
        u0 = pr + d * (1 / W - 1) * PLANE / Ll             # lattice position at the centre of column 0
        stats["rows"] += 1
        phase = int(((pf + d / Lf) % 1) * PH) % PH
        cr, _ = TABLES[k][phase]
        # first crossing at or after u0, then step across the row (pre-scaled offsets)
        base = math.floor(u0); f0 = u0 - base
        if not cr: continue                                   # (a phase may cross no edge at all)
        i = next((j for j, c in enumerate(cr) if c[0] >= f0), len(cr))
        X0 = [vanish(k, r) for r in range(3)]
        while True:
            if i == len(cr): i = 0; base += 1
            u, r, gc = cr[i]; x = (base + u - u0) * S
            if x > W - 0.5: break
            stats["runs"] += 1
            wdt = abs(x - X0[r]) / (y - HOR)                  # the line's sideways travel across this row
            if wdt <= 1:
                if gc < 1: plot(round(x), y)
            else:                                             # clip the run to the lit part of the dash
                n_, tau = fam(r); tf = tau[0] * fwd[0] + tau[1] * fwd[1]
                rate = -K / (2 * (y - HOR) * (x - X0[r]) * SIDE * tf)     # dash phase per pixel (a table)
                for xx in range(round(x - wdt / 2), round(x + wdt / 2) + 1):
                    if (gc + (xx - x) * rate) % 3 < 1: plot(xx, y)
            i += 1
        # along-row edges (0 degrees only): the edge lines at fixed depth inside this row's band;
        # each is lit for a third of every period (side s of 3s), phase by line parity
        if k == 0:
            dn, df = K / (2 * (y + 0.5 - HOR)), K / (2 * (y - 0.5 - HOR))
            DV = SIZE / 2; xw = cx                            # lines x = m DV; depth = m DV - x
            for m in range(math.ceil((xw + dn) / DV), math.floor((xw + df) / DV) + 1):
                stats["bands"] += 1
                # dash along the line (world y = u L_lat): on while (y / s + off) mod 3 < 1
                off = 0.5 if m & 1 else 2.0
                a = ((-off) % 3) / 3                           # start of the lit third, in periods
                for rep in range(math.floor(u0) - 1, math.floor(u0 + W / S) + 2):
                    xa, xb = (rep + a - u0) * S, (rep + a + 1 / 3 - u0) * S
                    if xb < 0 or xa > W: continue
                    stats["runs"] += 1
                    for x in range(max(0, round(xa)), min(W - 1, round(xb)) + 1): plot(x, y)


def render(px, py, ang_k):
    img, wb = C.base(px, py, math.radians(30 * ang_k))
    st = dict(px=0, runs=0, rows=0, bands=0)
    floor(px, py, ang_k, wb, img, st)
    C.FAR = FAR; C.grey(img, wb)
    return img, st


def cycles(st):                            # measured prices: per row ~1000 (phase, start multiply),
    return st["rows"] * 1000 + st["bands"] * 150 + st["runs"] * 150 + st["px"] * 60   # per run ~150, per pixel ~60


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    views = [(2.0, 3.5, 0), (3.5, 1.6, 1), (8.5, 2.5, 0), (4.5, 6.5, 9), (5.0, 7.5, 0), (13.5, 3.5, 6), (6.0, 3.0, 1)]
    s, g = 3, 8
    sheet = Image.new("L", (2 * W * s + g, len(views) * (H * s + g)), 255)
    for i, (x, y, k) in enumerate(views):
        img, st = render(x, y, k)
        C.FAR = FAR; ref = C.reference(x, y, math.radians(30 * k))
        diff = sum(img[r][c] != ref[r][c] for r in range(H) for c in range(W))
        print(f"view {i} ({30 * k} deg): ~{cycles(st):6d} cycles  {st}  {diff} px off the exact floor")
        for c, im_ in enumerate((ref, img)):
            im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in im_ for p in row])
            sheet.paste(im.resize((W * s, H * s), Image.NEAREST), (c * (W * s + g), i * (H * s + g)))
    sheet.save(os.path.join(out, "floorrl.png"))
    n = sum(len(cr) for ph in TABLES.values() for cr, rn in ph)
    print(f"tables: {n} crossing/run entries over 2 directions x {PH} phases")
