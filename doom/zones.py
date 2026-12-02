#!/usr/bin/env python3
"""Walls without ray casting: visibility zones with precomputed draw lists (Python prototype).

The map is a grid; every wall face is one map cell wide (one panel). The open area is split by
hand into rectangular (so convex) zones. For each zone, offline:
  * its list holds the faces visible from anywhere in the zone (found by sampling); faces
    pointing away from the zone are never in it, so there is no back-face test at run time;
  * the list is ordered nearest first: face A goes before B if, from some point in the zone,
    A covers part of B. A cycle would mean the zone must be split.
Each frame: find the player's zone, walk its list, project each face's two corners, clip the
face's column range against the columns still uncovered, draw it, stop when the screen is full.
The result is checked against the ray-cast model column by column.
"""
import math, os, random, sys
from PIL import Image
import runstrips as R, floors as F, hexlines as X

W, H, HOR, K = R.W, R.H, R.HOR, R.K
FOV = math.radians(66); PLANE = math.tan(FOV / 2)

MAP = [
    "################",
    "#......#.......#",
    "#......#..##...#",
    "#..............#",
    "#......#..##...#",
    "####.#####.#####",
    "####.#####.#####",
    "####.......#####",
    "################",
]
ZONES = [  # (x0, y0, x1, y1) inclusive cell rectangles of open cells
    (1, 1, 6, 4), (7, 3, 7, 3), (8, 1, 9, 4), (12, 1, 14, 4), (10, 1, 11, 1), (10, 3, 11, 3),
    (4, 5, 4, 6), (10, 5, 10, 6), (4, 7, 10, 7),
]


def solid(x, y): return MAP[y][x] == "#"


# ---- faces: (wall cell x, y, which face) ; W/E faces are at x = mx / mx+1, N/S at y = my / my+1
def face_ends(f):
    mx, my, k = f
    return {"W": ((mx, my), (mx, my + 1)), "E": ((mx + 1, my), (mx + 1, my + 1)),
            "N": ((mx, my), (mx + 1, my)), "S": ((mx, my + 1), (mx + 1, my + 1))}[k]


def cast(px, py, a):
    """DDA (as the ray-cast model): (face, perpendicular-free distance along the ray, u, along, across)."""
    dx, dy = math.cos(a), math.sin(a); mx, my = int(px), int(py)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ddx = abs(1 / dx) if dx else 1e30; ddy = abs(1 / dy) if dy else 1e30
    tx = ((mx + 1 - px) if dx > 0 else (px - mx)) * ddx; ty = ((my + 1 - py) if dy > 0 else (py - my)) * ddy
    while True:
        if tx < ty: mx += sx; d = tx; tx += ddx; side = 0
        else: my += sy; d = ty; ty += ddy; side = 1
        if solid(mx, my): break
    if side == 0: f = (mx, my, "W" if dx > 0 else "E")
    else: f = (mx, my, "N" if dy > 0 else "S")
    return f, d


def hit(f, px, py, a):
    """Ray against one face: (distance along the ray, u, along, across) or None."""
    (x0, y0), (x1, y1) = face_ends(f); dx, dy = math.cos(a), math.sin(a)
    mx, my, k = f
    if (k == "W" and dx <= 0) or (k == "E" and dx >= 0) or (k == "N" and dy <= 0) or (k == "S" and dy >= 0):
        return None                                      # seen from behind
    if k in "WE":
        if abs(dx) < 1e-12: return None
        t = (x0 - px) / dx; y = py + t * dy
        if t <= 0 or not (y0 <= y < y1): return None
        u = y - y0 if k == "W" else 1 - (y - y0); along = dy if k == "W" else -dy; across = abs(dx)
    else:
        if abs(dy) < 1e-12: return None
        t = (y0 - py) / dy; x = px + t * dx
        if t <= 0 or not (x0 <= x < x1): return None
        u = x - x0 if k == "S" else 1 - (x - x0); along = dx if k == "S" else -dx; across = abs(dy)
    return t, min(u, 0.999999), along, across


# ---- offline: visible sets and orders
def zone_points(z, n):
    x0, y0, x1, y1 = z
    return [(cx + (i + 0.5) / n, cy + (j + 0.5) / n)
            for cx in range(x0, x1 + 1) for cy in range(y0, y1 + 1) for i in range(n) for j in range(n)]


def build_zone(z, n=6, rays=1440):
    pts = zone_points(z, n); vis = set()
    for (px, py) in pts:
        for r in range(rays): vis.add(cast(px, py, 2 * math.pi * (r + 0.5) / rays)[0])
    vis = sorted(vis)
    before = {f: set() for f in vis}                     # before[b] = faces that must come before b
    for (px, py) in zone_points(z, 4):
        for i, A in enumerate(vis):
            for B in vis[i + 1:]:
                for P, Q in ((A, B), (B, A)):            # rays at P's (nudged) corners: do they hit Q too?
                    (ax, ay), (bx, by) = face_ends(P); mx_, my_ = (ax + bx) / 2, (ay + by) / 2
                    for ex, ey in ((ax, ay), (bx, by)):
                        tx, ty = ex + (mx_ - ex) * 0.02, ey + (my_ - ey) * 0.02
                        a = math.atan2(ty - py, tx - px)
                        hp, hq = hit(P, px, py, a), hit(Q, px, py, a)
                        if hp and hq and abs(hp[0] - hq[0]) > 1e-6:
                            near, far = (P, Q) if hp[0] < hq[0] else (Q, P)
                            before[far].add(near)
    order, done = [], set()                              # topological sort (nearest first)
    while len(order) < len(vis):
        ready = [f for f in vis if f not in done and before[f] <= done]
        if not ready: raise SystemExit(f"zone {z}: no order exists (cycle) - split it")
        order.append(ready[0]); done.add(ready[0])
    return order


def straddles(z, f):
    (x0, y0), (x1, y1) = face_ends(f); zx0, zy0, zx1, zy1 = z
    if x0 == x1: return zx0 < x0 < zx1 + 1
    return zy0 < y0 < zy1 + 1


def front(f, px, py):
    (x0, y0), _ = face_ends(f); k = f[2]
    return {"W": px < x0, "E": px > x0, "N": py < y0, "S": py > y0}[k]


def zone_of(px, py):
    cx, cy = int(px), int(py)
    for i, (x0, y0, x1, y1) in enumerate(ZONES):
        if x0 <= cx <= x1 and y0 <= cy <= y1: return i
    return None


# ---- run time
def columns(px, py, ang, lists, stats=None):
    """Per column (face, perpendicular distance, u, along, across), from the zone's list."""
    out = [None] * W; left = [(0, W)]                    # uncovered column ranges
    rgt, fwd = (-math.sin(ang), math.cos(ang)), (math.cos(ang), math.sin(ang))
    projected = drawn = 0
    zi = zone_of(px, py)
    for f in lists[zi]:
        if not left: break
        if f in STRADDLE[zi] and not front(f, px, py): continue      # (only faces whose line cuts the zone)
        ends = []
        for (ex, ey) in face_ends(f):
            vx, vy = ex - px, ey - py
            ends.append((vx * rgt[0] + vy * rgt[1], vx * fwd[0] + vy * fwd[1]))
        projected += 1
        (c0, z0), (c1, z1) = ends; near = 0.02
        if z0 < near and z1 < near: continue
        if z0 < near: s = (near - z0) / (z1 - z0); c0, z0 = c0 + s * (c1 - c0), near
        if z1 < near: s = (near - z1) / (z0 - z1); c1, z1 = c1 + s * (c0 - c1), near
        s0, s1 = sorted((c0 / z0 / PLANE, c1 / z1 / PLANE))      # screen coordinates in [-1, 1]
        xa = max(0, math.ceil((s0 + 1) * W / 2 - 0.5)); xb = min(W, math.ceil((s1 + 1) * W / 2 - 0.5))
        if xa >= xb: continue
        nl = []
        for (l, r) in left:                              # clip to the uncovered ranges
            a_, b_ = max(l, xa), min(r, xb)
            if a_ < b_:
                drawn += 1 if a_ == max(l, xa) else 0
                for x in range(a_, b_):
                    a = ang + math.atan(((2 * x + 1) / W - 1) * PLANE)
                    h = hit(f, px, py, a)
                    if h is None: h = hit(f, px, py, a + 1e-9) or hit(f, px, py, a - 1e-9)
                    if h: out[x] = (f, h[0] * math.cos(a - ang), h[1], h[2], h[3])
                if l < a_: nl.append((l, a_))
                if b_ < r: nl.append((b_, r))
            else: nl.append((l, r))
        left = nl
    if stats is not None: stats.append((projected, drawn))
    return out


def paint(cols, px, py, ang):
    """Walls (inverted, view-dependent recesses), hex-line floor, ceiling lights, from per-column data."""
    img = [[0] * W for _ in range(H)]
    gc = F.matched_grey(F.sparse_patches); far = 5.5
    for x, c in enumerate(cols):
        if c is None: continue
        f, d, u, along, across = c
        h = K / max(d, 1e-3); top = HOR + 0.5 - h / 2
        t0, b0 = round(top), round(top + h)
        if h < R.GREY_BELOW:
            for y in range(max(0, t0), min(H, b0)): img[y][x] = 1 - R.GREY[y % 4][x % 4]
        else:
            R.LAST[0] = (along, across); col, st = [0] * H, 0
            for t in R.strip_for(u):
                y = round(top + t * h / R.TH)
                if y < 0: st ^= 1
                elif y < H: col[y] ^= 1
            for y in range(H):
                st ^= col[y]
                if t0 <= y < b0: img[y][x] = 1 - st
        a = ang + math.atan(((2 * x + 1) / W - 1) * PLANE)
        for y in list(range(0, min(t0, HOR + 1))) + list(range(max(b0, HOR + 1), H)):
            pd = K / (2 * abs(y + 0.5 - (HOR + 0.5))); dist = pd / math.cos(a - ang)
            wx, wy = px + math.cos(a) * dist, py + math.sin(a) * dist
            if y <= HOR:
                img[y][x] = gc[y % 4][x % 4] if pd > far else F.sparse_patches(wx, wy)
            elif pd > far: img[y][x] = 1 if (R.BAYER[y % 4][x % 4] >= 2) else 0
            else:
                def cell(xx, yy):
                    aa = ang + math.atan(((2 * min(xx, W) + 1) / W - 1) * PLANE)
                    pp = K / (2 * (yy + 0.5 - (HOR + 0.5))); dd = pp / math.cos(aa - ang)
                    return X.hexcell(px + math.cos(aa) * dd, py + math.sin(aa) * dd, 0.375)
                cc = cell(x, y); img[y][x] = 0 if (cc != cell(x + 1, y) or cc != cell(x, y + 1)) else 1
    return img


STRADDLE = []


def open_point(rng, margin=0.2):
    while True:
        px, py = rng.uniform(1, len(MAP[0]) - 1), rng.uniform(1, len(MAP) - 1)
        if solid(int(px), int(py)) or zone_of(px, py) is None: continue
        if all(not solid(int(px + ox), int(py + oy)) for ox in (-margin, 0, margin) for oy in (-margin, 0, margin)):
            return px, py


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    lists = [build_zone(z) for z in ZONES]
    STRADDLE[:] = [{f for f in l if straddles(z, f)} for z, l in zip(ZONES, lists)]
    for z, l, st in zip(ZONES, lists, STRADDLE): print(f"zone {z}: {len(l)} faces in its list, {len(st)} need a facing test")
    nfaces = len({f for l in lists for f in l})
    print(f"{nfaces} distinct faces; lists total {sum(map(len, lists))} entries")
    rng = random.Random(1); bad = 0; tot = 0; stats = []
    for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 1500):
        px, py = open_point(rng); ang = rng.uniform(0, 2 * math.pi)
        cols = columns(px, py, ang, lists, stats)
        for x in range(W):
            a = ang + math.atan(((2 * x + 1) / W - 1) * PLANE); f, d = cast(px, py, a)
            tot += 1
            if cols[x] is None or cols[x][0] != f: bad += 1
    pr = [s[0] for s in stats]
    print(f"check against the ray caster: {tot - bad}/{tot} columns pick the same face ({bad} differ)")
    print(f"faces projected per frame: mean {sum(pr) / len(pr):.1f}, max {max(pr)}")
    views = [(2.0, 3.5, 0.0), (3.5, 1.6, math.radians(20)), (8.5, 2.5, 0.0),
             (4.5, 6.5, -math.pi / 2), (5.0, 7.5, 0.0), (13.5, 3.5, math.pi)]
    s, g = 3, 8
    sheet = Image.new("L", (3 * W * s + 2 * g, 2 * H * s + g), 255)
    for i, v in enumerate(views):
        img = paint(columns(*v, lists), *v)
        im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
        sheet.paste(im.resize((W * s, H * s), Image.NEAREST), ((i % 3) * (W * s + g), (i // 3) * (H * s + g)))
    sheet.save(os.path.join(out, "zones.png"))
    mp = Image.new("RGB", (len(MAP[0]) * 16, len(MAP) * 16), (40, 40, 40))
    from PIL import ImageDraw
    dr = ImageDraw.Draw(mp); cols_ = [(200, 120, 120), (120, 200, 120), (120, 120, 220), (200, 200, 120), (120, 200, 200),
                                       (200, 120, 200), (220, 160, 90), (150, 150, 150), (90, 160, 220)]
    for i, (x0, y0, x1, y1) in enumerate(ZONES):
        dr.rectangle([x0 * 16, y0 * 16, x1 * 16 + 15, y1 * 16 + 15], fill=cols_[i % len(cols_)])
        dr.text((x0 * 16 + 3, y0 * 16 + 2), str(i), fill=(0, 0, 0))
    mp.save(os.path.join(out, "zones_map.png"))


def sector_lists(lists, nsec=8, n=6, step_deg=0.5, margin_deg=6):
    """Split each zone's ordered list by heading sector (angle units: 256 per turn)."""
    out = []
    half = math.degrees(FOV) / 2 + margin_deg
    for z, order in zip(ZONES, lists):
        pts = zone_points(z, n); per = []
        for s in range(nsec):
            a0 = 360 * s / nsec - half; a1 = 360 * (s + 1) / nsec + half
            seen = set(); k = 0
            while a0 + k * step_deg <= a1:
                a = math.radians(a0 + k * step_deg); k += 1
                for (px, py) in pts: seen.add(cast(px, py, a)[0])
            per.append([f for f in order if f in seen])
        out.append(per)
    return out
