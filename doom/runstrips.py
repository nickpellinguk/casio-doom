#!/usr/bin/env python3
"""Run-length wall strips for a 95x63 1-bit Doom-style view (Python model).

Walls are tech panels: each texture column is stored as its colour-change rows ("flips") in
texture space (32 texels tall). A column is drawn by XORing one bit into a flip buffer per
flip (scaled by a shared row table), then the fill pass turns flips into pixels: each pixel
= its flip bit XOR the pixel above. Distant walls (short) are a light grey dither instead,
at the panel's overall darkness. Floor and ceiling are left white.
"""
import math, os, sys
from PIL import Image

W, H, HOR = 95, 63, 31            # screen, horizon row
TH = 32                           # texture height (texels)
K = 46.0                          # wall height = K / distance
GREY_BELOW = 12                   # walls shorter than this are drawn as grey dither

# ---- the tech panel (16 texels wide, 32 tall): x black, . white
PANEL = [  # a recessed panel at low resolution: heavy shadow top and right, thin lit edges
    "xxxxxxxxxxxxxxxx",
    "xxxxxxxxxxxxxxxx",
    "xx..............",
    "xx..............",
    "xx.xxxxxxxxxxx..",
    "xx.xxxxxxxxxxx..",
    "xx.xxxxxxxxxxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.x.......xxx..",
    "xx.xxxxxxxxxxx..",
    "xx..............",
    "xx..............",
    "xxxxxxxxxxxxxxxx",
    "xxxxxxxxxxxxxxxx",
]
PW = len(PANEL[0])


def flips_of(col):                 # texel colours (top to bottom) -> rows where the colour changes
    out, prev = [], 0
    for t, c in enumerate(col):
        if c != prev: out.append(t); prev = c
    if prev: out.append(TH)        # back to white below the panel
    return out


def make_panel(w, side):
    """The recess with its inner side wall (w texels) showing on the left (side -1) or right (+1):
    the reveal you see is always on the side of the panel away from you. As on the BBC Master,
    only the far side and the underside of the top show: no near or bottom edge."""
    g = [["." for _ in range(PW)] for _ in range(TH)]
    for t in range(TH):
        for u in range(PW):
            if t < 2 or t >= 30 or (u < 2 and not 2 <= t < 4): g[t][u] = "x"   # seams (a dot in line with the top line)
            elif 4 <= t <= 27 and 3 <= u <= 13:
                if t <= 6: g[t][u] = "x"                                 # the top reveal
                elif side > 0 and u > 13 - w: g[t][u] = "x"              # far reveal, right
                elif side < 0 and u < 3 + w: g[t][u] = "x"               # far reveal, left
    return ["".join(r) for r in g]


REVEAL_DEPTH = 2.0                 # how deep the recess is, in texels (reveal = depth * tan(angle))
MAXW = 4
STRIPS, VARIANTS = [], {}          # unique strips; (w, side) -> the panel as strip ids
for w in range(MAXW + 1):
    for side in (-1, 1):
        rows = make_panel(w, side); seq = []
        for u in range(PW):
            f = flips_of([1 if rows[t][u] == "x" else 0 for t in range(TH)])
            if f not in STRIPS: STRIPS.append(f)
            seq.append(STRIPS.index(f))
        VARIANTS[(w, side)] = seq
PANEL = make_panel(2, 1)
COLS = [[1 if PANEL[t][u] == "x" else 0 for t in range(TH)] for u in range(PW)]
SEQ = VARIANTS[(2, 1)]
DENSITY = sum(map(sum, COLS)) / (PW * TH)

BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]
GREY = [[1 if BAYER[y % 4][x % 4] < round(16 * DENSITY) else 0 for x in range(4)] for y in range(4)]

# ---- the map
MAP = [
    "##########",
    "#........#",
    "#..##....#",
    "#..##....#",
    "#........#",
    "#....#####",
    "#....#",
    "#....#",
    "######",
]


def cast(px, py, ang):
    """DDA: (perpendicular distance, texture u in [0, 1))."""
    dx, dy = math.cos(ang), math.sin(ang)
    mx, my = int(px), int(py)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ddx = abs(1 / dx) if dx else 1e30; ddy = abs(1 / dy) if dy else 1e30
    tx = ((mx + 1 - px) if dx > 0 else (px - mx)) * ddx
    ty = ((my + 1 - py) if dy > 0 else (py - my)) * ddy
    while True:
        if tx < ty: mx += sx; d = tx; tx += ddx; side = 0
        else: my += sy; d = ty; ty += ddy; side = 1
        if MAP[my][mx] == "#": break
    u = (py + d * dy) % 1 if side == 0 else (px + d * dx) % 1
    if (side == 0 and dx < 0) or (side == 1 and dy > 0): u = 1 - u
    # the ray's direction along the wall, in texture u terms, and across it
    if side == 0: along, across = (dy if dx >= 0 else -dy), abs(dx)
    else: along, across = (dx if dy <= 0 else -dx), abs(dy)
    LAST[0] = (along, across)
    return d, u


LAST = [None]
DYNAMIC = [True]                   # pick the reveal from the view angle (False: fixed right reveal)


def strip_for(u):
    if not DYNAMIC[0]: return STRIPS[SEQ[min(PW - 1, int(u * PW))]]
    along, across = LAST[0]
    w = max(1, min(MAXW, round(REVEAL_DEPTH * abs(along) / max(across, 1e-6))))   # (always a sliver)
    return STRIPS[VARIANTS[(w, 1 if along > 0 else -1)][min(PW - 1, int(u * PW))]]


def render(px, py, ang, fov=math.radians(66)):
    flip = [[0] * W for _ in range(H)]; grey = [None] * W; start = [0] * W
    stats = dict(flips=0, grey=0)
    plane = math.tan(fov / 2)
    for x in range(W):
        cam = (2 * x + 1) / W - 1
        a = ang + math.atan(cam * plane)
        d, u = cast(px, py, a)
        d *= math.cos(a - ang)
        h = K / max(d, 1e-3)
        top = HOR + 0.5 - h / 2
        if h < GREY_BELOW:                                   # grey: one span, no flips
            grey[x] = (max(0, round(top)), min(H, round(top + h))); stats["grey"] += 1; continue
        for t in strip_for(u):
            y = round(top + t * h / TH)                      # (native: a per-height row table)
            if y < 0: start[x] ^= 1                          # above the screen: the starting colour
            elif y < H: flip[y][x] ^= 1; stats["flips"] += 1
    # fill: pixel = flip XOR pixel above (native: per byte, a table lookup + a carried bit)
    img = [[0] * W for _ in range(H)]
    for x in range(W):
        c = start[x]
        for y in range(H):
            c ^= flip[y][x]; img[y][x] = c
        if grey[x]:
            for y in range(*grey[x]): img[y][x] = GREY[y % 4][x % 4]
    return img, stats


def direct(px, py, ang, fov=math.radians(66)):
    """Reference: sample the texture per pixel (to check the flip/fill renderer)."""
    img = [[0] * W for _ in range(H)]; plane = math.tan(fov / 2)
    for x in range(W):
        cam = (2 * x + 1) / W - 1; a = ang + math.atan(cam * plane)
        d, u = cast(px, py, a); d *= math.cos(a - ang); h = K / max(d, 1e-3); top = HOR + 0.5 - h / 2
        if h < GREY_BELOW:
            for y in range(max(0, round(top)), min(H, round(top + h))): img[y][x] = GREY[y % 4][x % 4]
            continue
        f = strip_for(u)
        rows = [round(top + t * h / TH) for t in f]
        for y in range(H):
            img[y][x] = sum(1 for r in rows if r <= y) & 1
    return img


def save(img, path, s=4):
    im = Image.new("L", (W, H))
    im.putdata([0 if v else 200 for row in img for v in row])
    im.resize((W * s, H * s), Image.NEAREST).save(path)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    views = [(1.5, 4.5, -math.pi / 2), (6.5, 1.6, math.pi), (1.6, 1.6, math.radians(30)),
             (3.0, 7.2, -math.radians(70)), (8.5, 3.5, math.radians(200)), (4.5, 1.3, math.radians(90))]
    tiles, tot = [], dict(flips=0, grey=0)
    for i, v in enumerate(views):
        img, st = render(*v)
        assert img == direct(*v), f"view {i}: fill renderer differs from per-pixel reference"
        tiles.append(img); tot = {k: tot[k] + st[k] for k in tot}
        print(f"view {i}: {st['flips']} flips, {st['grey']} grey columns")
    s = 4; g = 8
    sheet = Image.new("L", (3 * W * s + 2 * g, 2 * H * s + g), 255)
    for i, img in enumerate(tiles):
        im = Image.new("L", (W, H)); im.putdata([0 if v else 200 for row in img for v in row])
        sheet.paste(im.resize((W * s, H * s), Image.NEAREST), ((i % 3) * (W * s + g), (i // 3) * (H * s + g)))
    sheet.save(os.path.join(out, "runstrips.png"))
    tex = Image.new("L", (PW, TH)); tex.putdata([0 if c == "x" else 200 for r in PANEL for c in r])
    tex.resize((PW * 8, TH * 8), Image.NEAREST).save(os.path.join(out, "panel.png"))
    nf = sum(len(f) for f in STRIPS)
    print(f"panel {PW}x{TH}: {len(STRIPS)} unique strips, {nf} flip bytes in all; darkness {DENSITY:.2f}")
    print(f"average {tot['flips'] / len(views):.0f} flips a frame; row table for heights {GREY_BELOW}..63: "
          f"{(64 - GREY_BELOW) * TH} bytes")
