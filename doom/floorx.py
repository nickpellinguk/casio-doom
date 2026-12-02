#!/usr/bin/env python3
"""Hex floor by line crossings (float prototype of the native method).

The honeycomb's edges lie on three families of parallel lines (one family and its rotations by
60 and 120 degrees). Along a floor row the world point is linear in x, so each family is crossed
at evenly spaced x: per row and family, a start and a step; per crossing, one add for the next
x and one for the position along the line, which decides edge or gap (edge 1 side long, gap 2).
RUNS: a crossing also fills towards where the same line crosses the next row, so shallow lines
stay solid instead of dotted.
"""
import math, os, sys
from PIL import Image
import runstrips as R, zones as Z, zfix as M

W, H, HOR, K = 95, 63, 31, 46
PLANE = math.tan(math.radians(66) / 2)
SIDE = 0.375 / math.sqrt(3)            # hexes 0.375 cells across the flats (as hexlines.py)
D = SIDE * math.sqrt(3) / 2            # line spacing
FAR = 5.5


def floor_rows(px, py, ang):
    """Per row y > HOR: (A, B) with the floor point at column x = A + x B."""
    fx, fy = math.cos(ang), math.sin(ang); rx, ry = -fy, fx
    rows = {}
    for y in range(HOR + 1, H):
        pd = K / (2 * (y - HOR))
        if pd > FAR: continue
        s0 = (1 / W - 1) * PLANE; ds = 2 * PLANE / W
        A = (px + pd * (fx + s0 * rx), py + pd * (fy + s0 * ry)); B = (pd * ds * rx, pd * ds * ry)
        rows[y] = (A, B)
    return rows


def crossings(A, B, r):
    """Family r: list of (x, line index m, g) where the row crosses a line, x continuous."""
    c, s = math.cos(-r * math.pi / 3), math.sin(-r * math.pi / 3)
    rot = lambda p: (p[0] * c - p[1] * s, p[0] * s + p[1] * c)
    a, b = rot(A), rot(B)
    f0, df = a[0] / D, b[0] / D; g0, dg = a[1] / SIDE, b[1] / SIDE      # (pointy-top: vertical edges)
    out = []
    if abs(df) < 1e-9: return out
    lo, hi = sorted((f0, f0 + W * df))
    for m in range(math.ceil(lo), math.floor(hi) + 1):
        x = (m - f0) / df
        if 0 <= x < W:
            g = g0 + x * dg
            if (g + (0.5 if m & 1 else 2.0)) % 3 < 1: out.append((x, m))
    return out


def render(px, py, ang, runs=True):
    lists = [Z.build_zone(z) for z in Z.ZONES] if not hasattr(render, "L") else render.L
    render.L = lists
    if not Z.STRADDLE: Z.STRADDLE[:] = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    cols = Z.columns(px, py, ang, lists)
    img = [[1] * W for _ in range(H)]                      # black background
    wb = [H] * W
    for x, c in enumerate(cols):
        if c is None: continue
        h = K / max(c[1], 1e-3); top = HOR + 0.5 - h / 2
        t0, b0 = round(top), round(top + h); wb[x] = max(b0, HOR + 1)
        for y in range(max(0, t0), min(H, b0)): img[y][x] = 0 if (y in (t0, b0 - 1) or x in (0,)) else 1
    rows = floor_rows(px, py, ang); lit = 0
    for y, (A, B) in rows.items():
        nxt = rows.get(y + 1)
        for r in range(3):
            here = crossings(A, B, r)
            there = {m: x for x, m in crossings(*nxt, r)} if (runs and nxt) else {}
            for x, m in here:
                x0 = int(x); x1 = x0
                if m in there:                              # fill towards the next row's crossing
                    xn = there[m]; x1 = int(xn)
                    x0, x1 = min(x0, x1), max(x0, x1)
                    x1 = max(x0, x1 - 1) if x1 > x0 else x1
                for xx in range(x0, x1 + 1):
                    if 0 <= xx < W and y >= wb[xx]: img[y][xx] = 0; lit += 1
    for y in range(HOR + 1, H):                            # far floor: dark grey
        pd = K / (2 * (y - HOR))
        if pd > FAR:
            for x in range(W):
                if y >= wb[x]: img[y][x] = 0 if R.BAYER[y % 4][x % 4] < 2 else 1
    return img, lit


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    views = [(2.0, 3.5, 0.0), (3.5, 1.6, math.radians(20)), (8.5, 2.5, 0.0),
             (4.5, 6.5, -math.pi / 2), (5.0, 7.5, 0.0), (13.5, 3.5, math.pi)]
    s, g = 3, 8
    for runs in (False, True):
        sheet = Image.new("L", (3 * W * s + 2 * g, 2 * H * s + g), 255); lits = []
        for i, v in enumerate(views):
            img, lit = render(*v, runs=runs); lits.append(lit)
            im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
            sheet.paste(im.resize((W * s, H * s), Image.NEAREST), ((i % 3) * (W * s + g), (i // 3) * (H * s + g)))
        sheet.save(os.path.join(out, f"floorx_{'runs' if runs else 'dots'}.png"))
        print("runs" if runs else "dots", "lit pixels", lits)
