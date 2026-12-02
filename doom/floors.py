#!/usr/bin/env python3
"""Look-only prototypes of three floor styles under the run-length walls (95x63, 1-bit):
checkerboard, elliptical patches, hexagonal edge grid. The floor is sampled per pixel at the
pixel centre (no cost model yet); beyond FAR cells it becomes a light grey dither.
"""
import math, os, sys
from PIL import Image
import runstrips as R

W, H, HOR, K = R.W, R.H, R.HOR, R.K
FAR = 5.5                                     # floor beyond this distance: light grey
LIGHT = [[1 if R.BAYER[y % 4][x % 4] < 3 else 0 for x in range(4)] for y in range(4)]   # ~19%
SQ3 = math.sqrt(3)


def checker(wx, wy, c=0.25):                 # squares a quarter of a map cell across
    return (math.floor(wx / c) + math.floor(wy / c)) & 1


def patches(wx, wy, r=0.07, c=0.25):         # a dark ellipse (circle on the floor) every quarter cell
    fx, fy = wx % c - c / 2, wy % c - c / 2
    return 0 if fx * fx + fy * fy < r * r else 1        # (inverted: white patches on black)


def hexgrid(wx, wy, size=0.25, edge=0.025):    # hexagon edges, pointy-top, cell 'size' across flats
    s = size / SQ3                            # hexagon side
    q = (SQ3 / 3 * wx - wy / 3) / s; r = (2 / 3 * wy) / s
    x, z = q, r; y = -x - z                   # cube round to the nearest hex centre
    rx, ry, rz = round(x), round(y), round(z)
    dx, dy, dz = abs(rx - x), abs(ry - y), abs(rz - z)
    if dx > dy and dx > dz: rx = -ry - rz
    elif dy > dz: ry = -rx - rz
    else: rz = -rx - ry
    cx = s * SQ3 * (rx + rz / 2); cy = s * 1.5 * rz
    px, py = wx - cx, wy - cy                 # distance from the centre to the nearest edge
    d = max(abs(px), abs(px) * 0.5 + abs(py) * SQ3 / 2)
    return 0 if d > size / 2 - edge else 1              # (inverted: white edges, black tiles)


STYLES = [("checkerboard", checker), ("elliptical patches", patches), ("hexagonal edges", hexgrid)]


def frame(px, py, ang, style, fov=math.radians(66)):
    img, _ = R.render(px, py, ang, fov)
    plane = math.tan(fov / 2)
    for x in range(W):
        cam = (2 * x + 1) / W - 1; a = ang + math.atan(cam * plane)
        d, _ = R.cast(px, py, a); d *= math.cos(a - ang)
        bottom = round(HOR + 0.5 + K / max(d, 1e-3) / 2)     # first row below the wall
        for y in range(max(bottom, HOR + 1), H):
            pd = K / (2 * (y + 0.5 - (HOR + 0.5)))           # perpendicular distance of this row
            if pd > FAR: img[y][x] = LIGHT[y % 4][x % 4]; continue
            dist = pd / math.cos(a - ang)
            img[y][x] = style(px + math.cos(a) * dist, py + math.sin(a) * dist)
    return img


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    views = [(1.5, 4.5, -math.pi / 2), (6.5, 1.6, math.pi), (3.0, 7.2, -math.radians(70))]
    s, g = 3, 8
    sheet = Image.new("L", (3 * W * s + 2 * g, 3 * H * s + 2 * g), 255)
    for r, (name, fn) in enumerate(STYLES):
        for c, v in enumerate(views):
            img = frame(*v, fn)
            im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
            sheet.paste(im.resize((W * s, H * s), Image.NEAREST), (c * (W * s + g), r * (H * s + g)))
            if c == 0: im.resize((W * 4, H * 4), Image.NEAREST).save(os.path.join(out, f"floor_{r}.png"))
    sheet.save(os.path.join(out, "floors.png"))
    print("rows: " + ", ".join(n for n, _ in STYLES))


def matched_grey(style, n=200):
    """A Bayer dither at the pattern's average darkness (for the far floor or ceiling)."""
    dark = sum(style((i + 0.5) / n * 2, (j + 0.37) / n * 2) for i in range(n) for j in range(n)) / (n * n)
    lv = round(16 * dark)
    return [[1 if R.BAYER[y % 4][x % 4] < lv else 0 for x in range(4)] for y in range(4)]


def sparse_patches(wx, wy): return patches(wx, wy, r=0.07, c=0.5)     # same lights, twice the spacing


def room(px, py, ang, floor=hexgrid, ceiling=sparse_patches, invert_walls=True, fov=math.radians(66)):
    """Floor and ceiling both cast per pixel (the ceiling mirrors the floor about the horizon)."""
    img, _ = R.render(px, py, ang, fov)
    plane = math.tan(fov / 2); gf, gc = matched_grey(floor), matched_grey(ceiling)
    for x in range(W):
        cam = (2 * x + 1) / W - 1; a = ang + math.atan(cam * plane)
        d, _ = R.cast(px, py, a); d *= math.cos(a - ang); h = K / max(d, 1e-3)
        top, bottom = round(HOR + 0.5 - h / 2), round(HOR + 0.5 + h / 2)
        if invert_walls:
            for y in range(max(0, top), min(H, bottom)): img[y][x] ^= 1
        for y in list(range(0, min(top, HOR + 1))) + list(range(max(bottom, HOR + 1), H)):
            pd = K / (2 * abs(y + 0.5 - (HOR + 0.5)))
            fn, grey = (ceiling, gc) if y <= HOR else (floor, gf)
            if pd > FAR: img[y][x] = grey[y % 4][x % 4]; continue
            dist = pd / math.cos(a - ang)
            img[y][x] = fn(px + math.cos(a) * dist, py + math.sin(a) * dist)
    return img


def room_sheet(out):
    views = [(1.5, 4.5, -math.pi / 2), (6.5, 1.6, math.pi), (1.6, 1.6, math.radians(30)),
             (3.0, 7.2, -math.radians(70)), (8.5, 3.5, math.radians(200)), (4.5, 1.3, math.radians(90))]
    s, g = 3, 8
    sheet = Image.new("L", (3 * W * s + 2 * g, 2 * H * s + g), 255)
    for i, v in enumerate(views):
        img = room(*v)
        im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
        sheet.paste(im.resize((W * s, H * s), Image.NEAREST), ((i % 3) * (W * s + g), (i // 3) * (H * s + g)))
    sheet.save(os.path.join(out, "room.png"))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "room":
    room_sheet(sys.argv[1])
