#!/usr/bin/env python3
"""Per-column ray casting for 16 view directions: the integer model of the native wall front end.

With 16 directions, everything about a column's ray that does not depend on the position comes
from ROM tables (per base direction k & 3, rotated by quarter turns k >> 2):
  DD[axis][x]  depth per cell crossed along the axis (8.8)
  SL[axis][x]  advance along the other axis per cell crossed (signed 8.8) - for the texture position
  BAND[axis][x] the panel's angle band seen along this ray (recess.py)
Per column: two 8 x 16 products start the DDA (side distances and the along positions at the first
crossings), then each cell crossed is two 24-bit adds. At the hit: the height from a normalised
reciprocal table, the texel from the along position, the column type from the band's texel map.
Output: per column (type, height), as native.CV; the existing column render draws it.
"""
import math, os
import recess as RC, zones as Z, oct as O, zfix as M

W, H, HOR, K = O.W, O.H, O.HOR, O.K
DIRS = 16
MAP = Z.MAP
DCAP = 0x3FFF                                     # depth per cell, capped (8.8)
SCAP = 0x3FFF                                     # slope, capped (signed 8.8)
FRAME, PLATE, SIDE, RECESS, EDGE = range(5)       # column types (recess.py's distinct columns, sorted)
TYPES = sorted({tuple(c) for band in RC.PAN for c in band})
TYPEMAP = [[TYPES.index(tuple(c)) for c in band] for band in RC.PAN]   # band -> 32 texels -> type
assert TYPES[SIDE][10] == 8 and TYPES[EDGE][10] == 16


def base_tables():
    """For k = 0..3 and each column: (dX, dY) and the derived tables (both axes)."""
    T = []
    for kc in range(4):
        a = kc * math.pi / 8; f = (math.cos(a), math.sin(a)); r = (-f[1], f[0]); cols = []
        for c in O.C:
            d = (f[0] + c * r[0], f[1] + c * r[1]); cols.append(d)
        T.append(cols)
    return T


BASE = base_tables()


def ray(k, x):
    """The ray (dX, dY) for direction k: the base one turned by quarter turns."""
    dx, dy = BASE[k & 3][x]
    for _ in range(k >> 2): dx, dy = -dy, dx
    return dx, dy


def band_of(t):
    a = math.degrees(math.atan(abs(t)))
    return next(i for i in range(len(RC.BANDS) - 1) if a < RC.BANDS[i + 1])


def tables(k):
    """Per column: (DDX, DDY, SLX, SLY, BANDX, BANDY) as the native code would read them."""
    out = []
    for x in range(W):
        dx, dy = ray(k, x)
        ddx = min(DCAP, round(256 / abs(dx))) if abs(dx) > 1e-9 else DCAP
        ddy = min(DCAP, round(256 / abs(dy))) if abs(dy) > 1e-9 else DCAP
        slx = max(-SCAP, min(SCAP, round(256 * dy / abs(dx)))) if abs(dx) > 1e-9 else (SCAP if dy > 0 else -SCAP)
        sly = max(-SCAP, min(SCAP, round(256 * dx / abs(dy)))) if abs(dy) > 1e-9 else (SCAP if dx > 0 else -SCAP)
        out.append((ddx, ddy, slx, sly, band_of(slx / 256), band_of(sly / 256), 1 if dx > 0 else -1, 1 if dy > 0 else -1))
    return out


# reciprocal: h = K / z, z (8.16) normalised to m (128..255) * 2^e
RECIP = [round(K * 32768 / m) for m in range(128, 256)]                  # K * 2^15 / m


def height(z24):
    """z in 1/65536 cell -> wall height in pixels (0..255)."""
    if z24 <= 0: return 255
    e = 0; m = z24
    while m >= 256: m >>= 1; e += 1                       # m = z24 >> e, 128..255 (for z24 >= 128)
    while m < 128: m <<= 1; e -= 1
    # z = m * 2^e / 65536 cells; h = K / z = K * 65536 / (m * 2^e) = RECIP[m] * 2^(16 - 8 - 7 - e) / ...
    h = RECIP[m - 128]                                    # K * 2^15 / m; h = K * 2^16 / (m 2^e) = RECIP * 2^(1 - e)
    v = h << (1 - e) if e <= 1 else h >> (e - 1)
    return min(255, v)


LCAP = 4095                                      # log of a ray (almost) parallel to an axis


def log_tables(k):
    """Per column: (LDX, LDY, LSX, LSY, BX, BY, sx, sy): LDX = log2(1 / |dX|) and LSX = log2|dY / dX|
    (8.8, signed), the bands, the signs."""
    out = []
    for x in range(W):
        dx, dy = ray(k, x)
        def lg(v): return max(-LCAP, min(LCAP, round(256 * math.log2(v)))) if v > 1e-12 else -LCAP
        ldx = lg(1 / abs(dx)) if abs(dx) > 1e-12 else LCAP
        ldy = lg(1 / abs(dy)) if abs(dy) > 1e-12 else LCAP
        lsx = lg(abs(dy) / abs(dx)) if abs(dx) > 1e-12 else LCAP
        lsy = lg(abs(dx) / abs(dy)) if abs(dy) > 1e-12 else LCAP
        out.append((ldx, ldy, lsx, lsy, band_of(dy / dx if abs(dx) > 1e-12 else 1e9),
                    band_of(dx / dy if abs(dy) > 1e-12 else 1e9), 1 if dx > 0 else -1, 1 if dy > 0 else -1))
    return out


LKH = round(256 * math.log2(256 * K))
NEG = -32768                                      # log 0


def lgi(v): return NEG if v <= 0 else M.ilog(v)


def cast(px, py, k, T):
    """Log-domain DDA. Distances to the n-th x-line crossed: log2(a + 256 n) + LDX, a = the cell
    fraction to the first line (per frame: LA tables); compares and adds only. At the hit: height =
    EXP(LKH - L); the along position = p + EXP(log2(a + 256 n) + LSX) by the slope's sign."""
    fx, fy = px & 255, py & 255
    LA = {1: [lgi(256 - fx + 256 * n) for n in range(18)], -1: [lgi(fx + 256 * n) for n in range(18)]}
    LB = {1: [lgi(256 - fy + 256 * n) for n in range(18)], -1: [lgi(fy + 256 * n) for n in range(18)]}
    out = []
    for x in range(W):
        ldx, ldy, lsx, lsy, bx, by, sx, sy = T[x]
        mx, my = px >> 8, py >> 8; n = m = 0
        while True:
            Lx, Ly = LA[sx][n] + ldx, LB[sy][m] + ldy
            if Lx <= Ly:
                mx += sx
                if MAP[my][mx] == "#": L, la, ls, sa, sb, p, axis = Lx, LA[sx][n], lsx, sx, sy, py, 0; break
                n += 1
            else:
                my += sy
                if MAP[my][mx] == "#": L, la, ls, sa, sb, p, axis = Ly, LB[sy][m], lsy, sy, sx, px, 1; break
                m += 1
        h = 255 if L < -2048 else min(255, M.iexp(LKH - L))
        off = 0 if la == NEG else M.iexp(la + ls)
        al = p + off * sb
        u = (al >> 3) & 31
        if sa < 0: u = 31 - u                              # the panel reads the same way from either side
        side = sb * (-1 if sa < 0 else 1)
        band = bx if axis == 0 else by
        t = u if side > 0 else 31 - u
        out.append((TYPEMAP[band][t], h, axis, L))
    return out


def check(n=30, seed=4):
    """Against recess.py's float walls: height within a pixel, type agreement."""
    import random
    rnd = random.Random(seed); opens = [(x, y) for y in range(len(MAP)) for x in range(len(MAP[0])) if MAP[y][x] != "#"]
    cols = hbad = tbad = 0
    for _ in range(n):
        cx, cy = rnd.choice(opens); px, py = cx + rnd.uniform(0.25, 0.75), cy + rnd.uniform(0.25, 0.75)
        for k in range(DIRS):
            T = log_tables(k); got = cast(round(px * 256), round(py * 256), k, T)
            ref = RC.walls(round(px * 256) / 256, round(py * 256) / 256, k * 2 * math.pi / DIRS)
            for (ty, h, axis, z), hit in zip(got, ref):
                zr, u, ax_, rb = hit; cols += 1
                hr = min(255, K / zr)
                hbad += abs(h - int(hr)) > 1
                col = RC.column_texture(RC.band_of(rb), u, 1 if rb >= 0 else -1)
                tbad += TYPES.index(tuple(col)) != ty
    return cols, hbad, tbad


if __name__ == "__main__":
    print("columns, height off by > 1, type differs:", check())
