#!/usr/bin/env python3
"""Eight view directions, smooth movement: the floor from small symmetric tables (Python prototype).

Square floor tiles, drawn as one-pixel grid lines. With the view at 0 or 45 degrees, a floor row
at depth d meets each family of grid lines at evenly spaced columns, and where they fall depends
on one sub-tile phase. So per row there is one table of crossing bitmaps indexed by phase:
  0 deg:  lines along the view   -> T[row][phase(py)]           lines across it -> whole row or nothing
  45 deg: the two families are mirror images -> T45[row][phase] OR mirror(T45[row][phase'])
The other six directions are the same tables with the phases swapped or negated. Checked against
a per-pixel reference (pixel lit where its tile differs from the tile right of or below it).
"""
import math, os
from PIL import Image

W, H, HOR, K = 95, 63, 31, 46.0
PLANE = math.tan(math.radians(66) / 2)
Y0, PH, TILE = 35, 32, 1.0                   # first floor row, phases per tile, tile size (cells)
C = [((2 * x + 1) / W - 1) * PLANE for x in range(W)]
S2 = math.sqrt(0.5)


def depth(y): return K / (2 * (y + 0.5 - HOR))


def axes(k):
    a = k * math.pi / 4; f = (math.cos(a), math.sin(a)); return f, (-f[1], f[0])


def reference(px, py, k):
    f, r = axes(k); img = [[0] * W for _ in range(H)]
    def tile(x, y):
        d = depth(y); wx = px + d * (f[0] + C[x] * r[0]); wy = py + d * (f[1] + C[x] * r[1])
        return math.floor(wx / TILE), math.floor(wy / TILE)
    for y in range(Y0, H - 1):
        for x in range(W - 1):
            t = tile(x, y); img[y][x] = int(t != tile(x + 1, y) or t != tile(x, y + 1))
    return img


def crossings(y, phase, slope, drift):
    """Columns x where the family's coordinate v crosses an integer between x and x+1 or between
    rows y and y+1. v(y, x) = phase + slope*d(y)*C[x]; row y+1 adds drift*(d(y+1) - d(y)), so the
    whole pattern still depends on the one phase."""
    d, d1 = depth(y), depth(y + 1)
    v = [phase + slope * d * c for c in C]
    w = [phase + drift * (d1 - d) + slope * d1 * c for c in C]
    f = math.floor
    return sum(1 << x for x in range(W - 1) if f(v[x]) != f(v[x + 1]) or f(v[x]) != f(w[x]))


def build_tables():
    """T0[y][p]: lines along the view (slope 1); T45[y][p]: one diagonal family (slope -sqrt(1/2))."""
    T0 = {y: [crossings(y, (p + 0.5) / PH, 1.0, 0.0) for p in range(PH)] for y in range(Y0, H - 1)}
    T45 = {y: [crossings(y, (p + 0.5) / PH, -S2, S2) for p in range(PH)] for y in range(Y0, H - 1)}
    return T0, T45


def mirror(b): return sum(1 << (W - 2 - x) for x in range(W - 1) if b >> x & 1)


def ph(v): return int((v % 1) * PH) % PH


def tabled(px, py, k, T0, T45):
    """Per row: at most two table bitmaps ORed, plus a whole-row test. (Only k = 0 and 1 shown;
    the rest swap/negate px, py.)"""
    img = [[0] * W for _ in range(H)]
    for y in range(Y0, H - 1):
        d, d1 = depth(y), depth(y + 1)
        if k == 0:
            bits = T0[y][ph(py)]                                       # lines along the view
            if math.floor(px + d) != math.floor(px + d1): bits = (1 << (W - 1)) - 1   # line across
        else:                                                          # 45 deg: x = px + d(1-c)/sqrt2, y = py + d(1+c)/sqrt2
            bx = T45[y][ph(px + d * S2)]
            by = mirror(T45[y][ph(py + d * S2)])
            bits = bx | by
            # rows where the centre crosses: the two families meet near the vanishing point - already in bx/by
        for x in range(W - 1): img[y][x] = bits >> x & 1
    return img


def save(imgs, path, s=4):
    im = Image.new("L", (len(imgs) * (W + 2) * s, H * s), 128)
    for i, img in enumerate(imgs):
        one = Image.new("L", (W, H)); one.putdata([30 if v else 220 for r in img for v in r])
        im.paste(one.resize((W * s, H * s), Image.NEAREST), (i * (W + 2) * s, 0))
    im.save(path)


if __name__ == "__main__":
    T0, T45 = build_tables()
    rows = len(T0); rowbytes = 12
    print(f"tables: 2 x {rows} rows x {PH} phases x {rowbytes} bytes = {2 * rows * PH * rowbytes} bytes")
    pics = []
    for k, (px, py) in [(0, (2.3, 3.7)), (1, (2.3, 3.7)), (0, (2.31, 3.95)), (1, (5.1, 1.2))]:
        ref, tab = reference(px, py, k), tabled(px, py, k, T0, T45)
        diff = sum(ref[y][x] != tab[y][x] for y in range(H) for x in range(W))
        lit = sum(map(sum, ref))
        print(f"k={k} pos=({px},{py}): {diff} pixels differ of {lit} lit")
        pics += [ref, tab]
    save(pics, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "oct-floor.png"))


# ============================================================ walls, all 8 directions
# A wall face lies on a grid line, x = Wx (or y = Wy), one cell long. For the view ray f + c r
# (perpendicular depth 1 per unit), with D = Wx - px:
#   depth z = D / G(c),  G = f.x + c r.x       ->  height K/z = K * G(c) / D: linear in the column
#   along   = py + D * R(c),  R = (f.y + c r.y) / (f.x + c r.x)
# Over the 8 directions G is one of 1, +-c, sqrt(1/2)(1 -+ c) and R one of +-c, +-1/c,
# +-(1+c)/(1-c) or its mirror: three column tables, each (anti)symmetric about the centre. A face is
# drawn on the columns where along falls inside it - that is also its clip, no corner projection.
import zones as Z
MAP = Z.MAP


def raycast(px, py, k):
    """Reference: per column, the nearest wall (perpendicular depth, texture position along it)."""
    f, r = axes(k); out = []
    for c in C:
        dx, dy = f[0] + c * r[0], f[1] + c * r[1]
        mx, my = int(px), int(py); sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        ddx = abs(1 / dx) if abs(dx) > 1e-12 else 1e30; ddy = abs(1 / dy) if abs(dy) > 1e-12 else 1e30
        tx = ((mx + 1 - px) if dx > 0 else (px - mx)) * ddx; ty = ((my + 1 - py) if dy > 0 else (py - my)) * ddy
        while True:
            if tx < ty: mx += sx; t = tx; tx += ddx; side = 0
            else: my += sy; t = ty; ty += ddy; side = 1
            if MAP[my][mx] == "#": break
        out.append((t, (py + t * dy) if side == 0 else (px + t * dx)))
    return out


def faces():
    """Wall faces: (axis, line coordinate, cell start, facing sign). axis 0: x = line."""
    fs = []
    for y in range(len(MAP)):
        for x in range(len(MAP[0])):
            if MAP[y][x] != "#": continue
            if x + 1 < len(MAP[0]) and MAP[y][x + 1] != "#": fs.append((0, x + 1, y, +1))
            if x > 0 and MAP[y][x - 1] != "#": fs.append((0, x, y, -1))
            if y + 1 < len(MAP) and MAP[y + 1][x] != "#": fs.append((1, y + 1, x, +1))
            if y > 0 and MAP[y - 1][x] != "#": fs.append((1, y, x, -1))
    return fs


def tabled_walls(px, py, k):
    """Per face: one reciprocal of D, then per column G[x] * (K/D) and D * R[x] (table x table)."""
    f, r = axes(k); best = [(math.inf, 0.0)] * W
    for axis, line, cell, facing in faces():
        a, b = (0, 1) if axis == 0 else (1, 0)
        D = line - (px, py)[a]
        if D * facing >= 0: continue                         # back face
        p_along = (px, py)[b]
        for x, c in enumerate(C):                            # natively: G and R are column tables
            G = f[a] + c * r[a]
            if G * D <= 0: continue
            z = D / G; along = p_along + z * (f[b] + c * r[b])
            if cell <= along < cell + 1 and z < best[x][0]: best[x] = (z, along)
    return best


def kinds():
    """Which table each (direction, axis) uses: shows that 3 tables cover all 16 cases."""
    out = {}
    for k in range(8):
        f, r = axes(k)
        for a in (0, 1):
            g = (round(f[a], 3), round(r[a], 3)); out[(k, a)] = g
    return out


def check_walls(n=40, seed=1):
    import random
    rnd = random.Random(seed); worst = 0; bad = 0; cols = 0
    opens = [(x, y) for y in range(len(MAP)) for x in range(len(MAP[0])) if MAP[y][x] != "#"]
    for _ in range(n):
        cx, cy = rnd.choice(opens); px, py = cx + rnd.uniform(0.2, 0.8), cy + rnd.uniform(0.2, 0.8)
        for k in range(8):
            ref, tab = raycast(px, py, k), tabled_walls(px, py, k)
            for (z0, u0), (z1, u1) in zip(ref, tab):
                cols += 1; e = abs(K / z0 - K / z1)
                worst = max(worst, e); bad += e > 0.01 or abs((u0 - u1)) > 1e-6
    return cols, bad, worst


def check_floor(n=20, seed=2):
    """All 8 directions from the two tables: phases swapped / negated, rows mirrored."""
    import random
    T0, T45 = build_tables(); rnd = random.Random(seed); tot = diff = 0
    for _ in range(n):
        px, py = rnd.uniform(0, 8), rnd.uniform(0, 8)
        for k in range(8):
            ref = reference(px, py, k); img = floor8(px, py, k, T0, T45)
            tot += sum(map(sum, ref)); diff += sum(ref[y][x] != img[y][x] for y in range(H) for x in range(W))
    return tot, diff


def floor8(px, py, k, T0, T45):
    """Rotate the problem to k = 0 or 1: a quarter turn maps (px, py) -> (py, -px)."""
    q, odd = divmod(k, 2)
    for _ in range(q): px, py = py, -px
    return tabled(px, py, odd, T0, T45)


if __name__ == "__main__" and os.environ.get("WALLS", "1") == "1":
    print("walls: columns, mismatches, worst height error =", check_walls())
    t, d = check_floor(); print(f"floor, all 8 directions: {d} of {t} lit pixels differ ({100 * d / t:.1f}%)")
