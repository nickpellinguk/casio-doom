"""Isometric marble run across two screens (192 x 64), steered with the diagonal keys 7 9 1 3.

Stage 1: the level and its pre-rendered background. The track is a set of cells on an isometric grid,
each with a height and a kind:
  floor  - flat; roll anywhere
  ramp   - a smooth slope of one unit; roll up or down it
  stairs - a drop of one unit in steps; roll down only (it reads as steps, so it reads as one-way)
  tube   - a covered stretch; the marble is hidden inside (drawn under a mask)

Keys move along the grid axes: 9 = +x (up-right on screen), 1 = -x, 3 = +y (down-right), 7 = -y.
"""
import os
import numpy as np

TW, TH, HU = 8, 4, 3          # tile half-width, half-height, pixels per height unit
SW, SH = 192, 64              # two screens of 96
X0, Y0 = 4, 26                # screen position of cell (0, 0) at height 0

# the track: (x, y) -> (height, kind). Built from runs along the axes.
CELLS = {}


def run(start, d, n, h, kind="floor", dh=0):
    """n cells from start along d, starting at height h, changing by dh per cell (ramp/stairs)."""
    x, y = start
    for i in range(n):
        CELLS[(x, y)] = (h, kind if (dh and i) or kind == "tube" else ("floor" if dh else kind))
        if dh and i: CELLS[(x, y)] = (h, kind)
        x += d[0]; y += d[1]; h += dh if dh and i < n - 1 else 0
    return (x - d[0], y - d[1]), h


def level():
    """Zig-zags right: +x runs head down-right, -y runs up-right, so the track stays on a 64-row screen."""
    CELLS.clear()
    E, N = (1, 0), (0, -1)
    p, h = run((0, 0), E, 2, 5)                              # start, top left
    p, h = run((p[0] + 1, p[1]), E, 3, h, "stairs", -1)      # steps down: no way back
    p, h = run((p[0], p[1] - 1), N, 3, h)                    # up-right along the back
    p, h = run((p[0] + 1, p[1]), E, 3, h, "tube")            # through a tube
    p, h = run((p[0], p[1] - 1), N, 2, h, "ramp", 1)         # a ramp back up: either way
    p, h = run((p[0], p[1] - 1), N, 1, h)
    p, h = run((p[0] + 1, p[1]), E, 3, h, "stairs", -1)
    p, h = run((p[0], p[1] - 1), N, 3, h)                    # the run to the goal
    p, h = run((p[0] + 1, p[1]), E, 1, h)
    return dict(CELLS)


def iso(x, y, h):
    """Top centre of a cell on screen."""
    return X0 + (x - y)*TW + TW, Y0 + (x + y)*TH - h*HU


def render(cells, W=SW, H=SH):
    """Painter's algorithm, back to front. 1 = black. Top faces white (stairs: lined),
    left faces dithered, right faces black, all edged in black."""
    img = np.ones((H, W), dtype=int)                # black space
    rng = np.random.default_rng(7)
    for _ in range(60): img[rng.integers(0, H), rng.integers(0, W)] = 0
    def put(x, y, v):
        if 0 <= x < W and 0 <= y < H: img[y, x] = v
    for (x, y) in sorted(cells, key=lambda c: (c[0] + c[1], cells[c][0])):
        h, kind = cells[(x, y)]
        cx, cy = iso(x, y, h)
        depth = h*HU + 6                             # draw the column down to well below the floor
        for dx in range(-TW, TW):
            half = TH - abs(dx + 0.5)*TH/TW          # diamond half-height at this column
            top, mid = cy - half + TH, cy + TH       # top face spans [top, bottom of diamond]
            bot = cy + TH + half
            for yy in range(int(round(top)), int(round(bot))):
                v = 0
                if kind == "stairs" and (yy - int(round(top))) % 2 == 1: v = 1
                if yy == int(round(top)) or yy == int(round(bot)) - 1: v = 1
                put(cx + dx, yy, v)
            for yy in range(int(round(bot)), int(round(bot)) + depth):
                if dx < 0: v = (cx + dx + yy) & 1 if dx > -TW else 1
                else: v = 1
                put(cx + dx, yy, v)
        if kind == "tube":                           # an arched cover over the cell
            for dx in range(-TW, TW):
                ar = int(round(5*np.sqrt(max(0, 1 - ((dx + 0.5)/TW)**2))))
                for yy in range(cy + TH - 6 - ar, cy + TH - ar):
                    put(cx + dx, yy, 0 if yy > cy + TH - 6 - ar else 1)
    return img


def previs(path):
    from PIL import Image
    img = render(level())
    im = Image.new("L", (SW, SH)); im.putdata([30 if v else 210 for r in img for v in r])
    im = im.resize((SW*4, SH*4), Image.NEAREST)
    out = Image.new("L", (SW*4 + 8, SH*4), 128)
    out.paste(im.crop((0, 0, 96*4, SH*4)), (0, 0)); out.paste(im.crop((96*4, 0, SW*4, SH*4)), (96*4 + 8, 0))
    out.save(path)


if __name__ == "__main__":
    previs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "out", "marble-previs.png"))
