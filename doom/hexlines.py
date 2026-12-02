#!/usr/bin/env python3
"""The hex floor as one-pixel lines (look prototype).

The honeycomb's edges lie on three families of parallel lines, so in perspective every floor
row crosses each family at evenly spaced screen positions: natively those runs can be stepped
row by row with no tables, at any view angle. Here the look is reproduced per pixel: a floor
pixel is lit when the hex cell under it differs from the cell under the pixel to its right or
below (a one-pixel line on one side of each edge). Walls inverted, sparse ceiling lights.
"""
import math, os, sys
from PIL import Image
import runstrips as R, floors as F

W, H, HOR, K = R.W, R.H, R.HOR, R.K
SQ3 = math.sqrt(3)


def hexcell(wx, wy, size):
    s = size / SQ3
    x = (SQ3 / 3 * wx - wy / 3) / s; z = (2 / 3 * wy) / s; y = -x - z
    rx, ry, rz = round(x), round(y), round(z)
    dx, dy, dz = abs(rx - x), abs(ry - y), abs(rz - z)
    if dx > dy and dx > dz: rx = -ry - rz
    elif dy > dz: ry = -rx - rz
    else: rz = -rx - ry
    return rx, rz


def frame(px, py, ang, size=0.25, far=5.5, grey_level=2, fov=math.radians(66)):
    img = F.room(px, py, ang, fov=fov)                     # walls (inverted) + ceiling lights
    plane = math.tan(fov / 2)
    grey = [[1 if R.BAYER[y % 4][x % 4] < grey_level else 0 for x in range(4)] for y in range(4)]
    rays = []
    for x in range(W + 1):
        cam = (2 * min(x, W - 1) + 1 + (2 if x == W else 0)) / W - 1
        a = ang + math.atan(cam * plane); rays.append(a)
    def cell(x, y):                                        # the cell under pixel centre (x, y)
        pd = K / (2 * (y + 0.5 - (HOR + 0.5))); a = rays[x]; dist = pd / math.cos(a - ang)
        return hexcell(px + math.cos(a) * dist, py + math.sin(a) * dist, size)
    lit = 0
    for x in range(W):
        d, _ = R.cast(px, py, rays[x]); d *= math.cos(rays[x] - ang)
        bottom = round(HOR + 0.5 + K / max(d, 1e-3) / 2)
        for y in range(max(bottom, HOR + 1), H):
            pd = K / (2 * (y + 0.5 - (HOR + 0.5)))
            if pd > far: img[y][x] = 1 - grey[y % 4][x % 4]; continue    # (inverted: mostly black)
            c = cell(x, y)
            e = c != cell(x + 1, y) or c != cell(x, y + 1)
            img[y][x] = 0 if e else 1; lit += e                # white line on a black floor
    return img, lit


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    views = [(1.5, 4.5, -math.pi / 2), (6.5, 1.6, math.pi), (1.6, 1.6, math.radians(30)),
             (3.0, 7.2, -math.radians(70)), (8.5, 3.5, math.radians(200)), (4.5, 1.3, math.radians(90))]
    s, g = 3, 8
    for size in (0.25, 0.5):
        sheet = Image.new("L", (3 * W * s + 2 * g, 2 * H * s + g), 255); counts = []
        for i, v in enumerate(views):
            img, lit = frame(*v, size=size); counts.append(lit)
            im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
            sheet.paste(im.resize((W * s, H * s), Image.NEAREST), ((i % 3) * (W * s + g), (i // 3) * (H * s + g)))
        sheet.save(os.path.join(out, f"hexlines_{size}.png"))
        print(f"hex size {size}: line pixels per frame {counts}, mean {sum(counts) / len(counts):.0f}")
