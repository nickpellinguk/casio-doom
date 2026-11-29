"""Top-down procedural city test renderer.

The camera hangs straight above the streets. The city is a grid of blocks
(period 24: a 16-unit block and an 8-unit street); each block's building
height comes from a hash of its grid position, so the city is a formula
with no map. Each pixel's ray runs from the camera down to the ground; for
the few blocks around it, the part of the ray inside the building's box is
a z-interval found from the x and y slabs, and the highest point of it is
what you see: the roof if the ray is still inside at roof height,
otherwise a wall. Tall buildings near the edges lean outwards and show
their walls, which is the classic top-down city look.

Crisp black and white: roofs white with a dark rim, walls dark, streets
light with dark kerbs and dashed centre lines, plazas dark.
"""
import math
from PIL import Image, ImageDraw

PER, BLOCK = 24.0, 16.0        # grid period, block size (street = PER - BLOCK)
CAM = (72.6, 60.0, 110.0)   # in the right-hand lane of a street lined with buildings        # camera x, y, height (looking straight down)
SCALE = 1.25                   # ground units per pixel at street level
FLOOR = 3.0                    # floor height (wall stripes)

def hgt(i, j):
    v = math.sin(i * 12.9898 + j * 78.233) * 43758.5453
    v -= math.floor(v)
    return 0.0 if v < .15 else 4 + 26 * v * v          # some plazas, mostly low, a few towers

def shade(gx, gy):
    cx, cy, H = CAM
    best = None
    bi, bj = math.floor(gx / PER), math.floor(gy / PER)
    for i in range(bi - 1, bi + 2):
        for j in range(bj - 1, bj + 2):
            h = hgt(i, j)
            if h <= 0: continue
            lo = [i * PER + (PER - BLOCK) / 2, j * PER + (PER - BLOCK) / 2]
            za, zb, ax = 0.0, h, None
            for k, (g, c) in enumerate(((gx, cx), (gy, cy))):
                # x(z) = g + (c - g) z / H must be within [lo, lo + BLOCK]
                dv = (c - g) / H
                if abs(dv) < 1e-12:
                    if not lo[k] <= g <= lo[k] + BLOCK: za, zb = 1, 0
                    continue
                z1, z2 = (lo[k] - g) / dv, (lo[k] + BLOCK - g) / dv
                if z1 > z2: z1, z2 = z2, z1
                za = max(za, z1)
                if z2 < zb: zb, ax = z2, k
            if za <= zb and (best is None or zb > best[0]):
                best = (zb, zb >= h - 1e-9, ax, i, j)
    if best:
        z, roof, ax, i, j = best
        x, y = gx + (cx - gx) * z / CAM[2], gy + (cy - gy) * z / CAM[2]
        if roof:
            lo = [i * PER + (PER - BLOCK) / 2, j * PER + (PER - BLOCK) / 2]
            rim = min(x - lo[0], lo[0] + BLOCK - x, y - lo[1], lo[1] + BLOCK - y) < 1.0
            return 0 if rim else 1
        return 0                                           # wall: dark
    # ground: light streets with dark dashed centre lines and dark kerbs;
    # plazas dark
    u, v = gx % PER, gy % PER
    s = (PER - BLOCK) / 2
    inx, iny = s <= u <= PER - s, s <= v <= PER - s
    if inx and iny: return 0                               # a plaza (block with no building)
    if inx and (min(v, PER - v) < .5 and gx % 6 < 3 or abs(min(v, PER - v) - s) < .5): return 0
    if iny and (min(u, PER - u) < .5 and gy % 6 < 3 or abs(min(u, PER - u) - s) < .5): return 0
    return 1

def render(w=95, h=63, ss=1, scale=None):
    sc = scale or SCALE
    img = Image.new('L', (w, h)); px = img.load()
    for i in range(w):
        for j in range(h):
            acc = 0
            for a in range(ss):
                for b in range(ss):
                    gx = CAM[0] + (i + (a + .5) / ss - w / 2) * sc
                    gy = CAM[1] + (h / 2 - (j + (b + .5) / ss)) * sc
                    acc += shade(gx, gy)
            px[i, j] = int(255 * acc / ss / ss)
    return img

def car(img, s=1):
    # a car in the middle of the screen, heading up the street: a dark body,
    # light windscreen and rear window
    w, h = img.size; d = ImageDraw.Draw(img); cx, cy = w // 2, h // 2
    d.rectangle([cx - 1 * s, cy - 3 * s, cx + 2 * s - 1, cy + 4 * s - 1], fill=0)   # 3 x 7 body
    d.rectangle([cx, cy - 2 * s, cx + 1 * s - 1, cy - 1 * s - 1], fill=255)        # windscreen
    d.rectangle([cx, cy + 2 * s, cx + 1 * s - 1, cy + 3 * s - 1], fill=255)        # rear window
    return img

if __name__ == '__main__':
    car(render(570, 378, 2, SCALE / 6), 6).save('city.png')
    car(render()).resize((380, 252), Image.NEAREST).save('city-casio.png')
