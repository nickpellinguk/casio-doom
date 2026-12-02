#!/usr/bin/env python3
"""Hex floor as vector lines (float prototype of the native method).

Each family of parallel edge lines meets at a vanishing point (X0) on the horizon; line m is
the screen line x = X0 + k_m (y - HOR) with k_m linear in m. Along a world line, the edge
segments (1 side on, 2 off) start and stop at depths that are evenly spaced, and a depth maps
to a screen row through one table (y = HOR + K / 2pd). So: per family a few numbers a frame,
per line a slope, per edge segment two row lookups, then a 1-pixel line (runs when shallow),
clipped below each column's wall.
"""
import math, os, sys
from PIL import Image
import runstrips as R, zones as Z

W, H, HOR, K = 95, 63, 31, 46
PLANE = math.tan(math.radians(66) / 2)
SIZE = 0.375; SIDE = SIZE / math.sqrt(3); DV = SIZE / 2
FAR = 3.0


def line2d(x0, y0, x1, y1, plot):
    """1-pixel line (Bresenham) between screen points."""
    x0, y0, x1, y1 = round(x0), round(y0), round(x1), round(y1)
    dx, dy = abs(x1 - x0), -abs(y1 - y0); sx = 1 if x0 < x1 else -1; sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        plot(x0, y0)
        if x0 == x1 and y0 == y1: break
        e2 = 2 * err
        if e2 >= dy: err += dy; x0 += sx
        if e2 <= dx: err += dx; y0 += sy


def floor_lines(px, py, ang, wb, img, far=None):
    far = far or FAR
    f = (math.cos(ang), math.sin(ang)); rgt = (-f[1], f[0])
    focal = W / 2 / PLANE
    stats = dict(lit=0, segs=0)
    def plot(x, y):
        if 0 <= x < W and HOR < y < H and y >= wb[x] and img[y][x]: img[y][x] = 0; stats["lit"] += 1
    def proj(c, z): return (W - 1) / 2 + focal * c / z, HOR + K / (2 * z)
    near = 0.15
    for r in range(3):
        th = r * math.pi / 3
        n = (math.cos(th), math.sin(th)); tau = (-math.sin(th), math.cos(th))
        nf, nr = n[0] * f[0] + n[1] * f[1], n[0] * rgt[0] + n[1] * rgt[1]
        tf, tr = tau[0] * f[0] + tau[1] * f[1], tau[0] * rgt[0] + tau[1] * rgt[1]
        pn = px * n[0] + py * n[1]; pt = px * tau[0] + py * tau[1]
        for m in range(math.floor((pn - far) / DV) - 1, math.ceil((pn + far) / DV) + 2):
            off = 0.5 if m & 1 else 2.0; e = m * DV - pn
            jlo = math.floor((pt - far) / SIDE / 3) - 1; jhi = math.ceil((pt + far) / SIDE / 3) + 1
            for j in range(jlo, jhi + 1):
                g0 = 3 * j - off; ta, tb = g0 * SIDE, (g0 + 1) * SIDE
                za, zb = e * nf + (ta - pt) * tf, e * nf + (tb - pt) * tf
                ca, cb = e * nr + (ta - pt) * tr, e * nr + (tb - pt) * tr
                if max(za, zb) < near or min(za, zb) > far: continue
                # clip to near / far depth
                def clipz(c0, z0, c1, z1, zz):
                    t = (zz - z0) / (z1 - z0); return c0 + t * (c1 - c0), zz
                if za < near: ca, za = clipz(ca, za, cb, zb, near)
                if zb < near: cb, zb = clipz(cb, zb, ca, za, near)
                if za > far: ca, za = clipz(ca, za, cb, zb, far)
                if zb > far: cb, zb = clipz(cb, zb, ca, za, far)
                (xa, ya), (xb, yb) = proj(ca, za), proj(cb, zb)
                if (xa < 0 and xb < 0) or (xa >= W and xb >= W) or (ya >= H and yb >= H): continue
                stats["segs"] += 1
                line2d(max(-200, min(300, xa)), min(ya, 200), max(-200, min(300, xb)), min(yb, 200), plot)
    return stats


def render(px, py, ang):
    if not hasattr(render, "L"):
        render.L = [Z.build_zone(z) for z in Z.ZONES]
        Z.STRADDLE[:] = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, render.L)]
    cols = Z.columns(px, py, ang, render.L)
    img = [[1] * W for _ in range(H)]; wb = [H] * W
    for x, c in enumerate(cols):
        if c is None: continue
        h = K / max(c[1], 1e-3); top = HOR + 0.5 - h / 2
        t0, b0 = round(top), round(top + h); wb[x] = max(b0, HOR + 1)
        for y in (t0, b0 - 1):
            if 0 <= y < H: img[y][x] = 0
    st = floor_lines(px, py, ang, wb, img); lit = (st['lit'], st['segs'])
    for y in range(HOR + 1, H):
        if K / (2 * (y - HOR)) > FAR:
            for x in range(W):
                if y >= wb[x]: img[y][x] = 0 if R.BAYER[y % 4][x % 4] < 2 else 1
    return img, lit


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    views = [(2.0, 3.5, 0.0), (3.5, 1.6, math.radians(20)), (8.5, 2.5, 0.0),
             (4.5, 6.5, -math.pi / 2), (5.0, 7.5, 0.0), (13.5, 3.5, math.pi)]
    s, g = 3, 8; lits = []
    sheet = Image.new("L", (3 * W * s + 2 * g, 2 * H * s + g), 255)
    for i, v in enumerate(views):
        img, lit = render(*v); lits.append(lit)
        im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
        sheet.paste(im.resize((W * s, H * s), Image.NEAREST), ((i % 3) * (W * s + g), (i // 3) * (H * s + g)))
    sheet.save(os.path.join(out, "floorv.png")); print("lit pixels", lits)
