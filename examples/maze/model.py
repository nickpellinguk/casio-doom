"""Step maze: a grid maze seen from the middle of a cell, facing one of four ways, drawn from pre-rendered pieces.

Because the viewer only ever stands at a cell's centre and faces north, east, south or west, every wall it can see
sits in one of a few fixed places on the screen (a "slot"): the face across the corridor dz cells ahead and dx to
the side, or a side wall k cells out at depth dz. Each slot is rendered once, lit by a lantern at the viewer and
fading into the dark, then turned to 1 bit with one screen-wide dither so pieces join without seams. A view is the
floor and ceiling backdrop with the slots that have a wall painted from far to near.

    python3 examples/maze/model.py [walk.gif]
"""
import os, sys
import numpy as np
from PIL import Image

W, H = 96, 64
F = 48.0                    # focal length in px: a 90 degree view, the cell's own corners on the screen edges
HW = 1 / 3                  # half the wall height (cell = 1): the face ahead fills the screen
DEPTH = 5                   # cells ahead that can be seen
SS = 4                      # supersampling per axis
HERE = os.path.dirname(os.path.abspath(__file__))

_ys, _xs = np.mgrid[0:H * SS, 0:W * SS]
RX = ((_xs + 0.5) / SS - W / 2) / F
RY = (H / 2 - (_ys + 0.5) / SS) / F
RN = np.sqrt(RX * RX + RY * RY + 1)

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32
THRESH = np.tile(BAYER, (H // 4, W // 4))
LEVELS = 17                 # tones the dither is posterised to: black, three clean patterns, white


def light(d, cosi):
    return (0.45 + 0.55 * cosi) * np.exp(-(d / 3.2) ** 2)


def stone(u, v, seed):
    """Wall albedo at face coordinates u (along, 0..1) and v (up, -HW..HW): three courses of blocks, mortar."""
    rows = 3
    r = np.floor((v + HW) / (2 * HW) * rows)
    fr = (v + HW) / (2 * HW) * rows - r
    uu = u * 2 + 0.5 * (r % 2)
    c = np.floor(uu)
    fc = uu - c
    tone = 0.75 + 0.2 * np.sin(c * 12.9898 + r * 78.233 + seed * 3.7) ** 2
    mort = (fr < 0.09) | (fr > 0.97) | (fc < 0.04) | (fc > 0.98) | (u < 0.025) | (u > 0.975)
    bevel = np.clip(np.minimum(np.minimum(fr, 1 - fr) * 6, np.minimum(fc, 1 - fc) * 10), 0, 1)
    return np.where(mort, 0.12, tone * (0.6 + 0.4 * bevel))


def backdrop():
    t = np.where(RY < 0, -HW / np.minimum(RY, -1e-9), HW / np.maximum(RY, 1e-9))
    x, z = t * RX, t
    d = t * RN
    fx, fz = (2 * x + 0.5) % 1, (2 * z + 1) % 1                # flagstones half a cell square
    grid = np.minimum(np.minimum(fx, 1 - fx), np.minimum(fz, 1 - fz))
    px = t / F                                          # one screen pixel in floor units here
    line = grid < 1.2 * px
    fade = np.exp(-(d / 3.2) ** 2)
    return np.where(RY < 0, line * 0.9 * fade, 0.0)       # floor: lit joints on black; ceiling lost in the dark


def slots():
    """Every place a wall can be: ('f', dx, dz) the face ahead of cell (dx, dz); ('s', k, dz) the side wall
    between cells (k, dz) and (k + 1, dz), k >= 0 on the right; negative k marks the mirror on the left."""
    out = []
    for dz in range(DEPTH, -1, -1):
        for dx in sorted(range(-dz - 1, dz + 2), key=abs, reverse=True):
            out.append(("f", dx, dz))
        for k in range(dz - 1, -1, -1):
            out += [("s", k, dz), ("s", -k - 1, dz)]
    return out


def render_slot(s):
    kind, a, dz = s
    if kind == "f":
        t = np.full(RX.shape, dz + 0.5)
        x, y = t * RX, t * RY
        hit = (np.abs(x - a) <= 0.5) & (np.abs(y) <= HW)
        u, cosi = x - a + 0.5, 1 / RN
    else:
        sx = a + 0.5 if a >= 0 else a + 0.5         # right: x = k + .5; left (a = -k-1): x = -k - .5
        with np.errstate(divide="ignore", invalid="ignore"):
            t = sx / RX
        y = t * RY
        hit = (t > 0) & (np.abs(t - dz) <= 0.5) & (np.abs(y) <= HW)
        u, cosi = (t - dz + 0.5) if a >= 0 else (dz + 0.5 - t), np.abs(RX) / RN
    t = np.where(hit, t, 1)
    lit = light(t * RN, cosi)
    g = stone(u, np.where(hit, y, 0), hash(s) % 97) * lit
    px = 1 / (F / t)                                    # one screen pixel in face units here
    edge = (np.minimum(u, 1 - u) < 0.9 * px) | (HW - np.abs(y) < 0.9 * px)
    g = np.where(edge, np.maximum(g, 1.4 * lit / (0.45 + 0.55 * cosi)), g)
    cov = hit.reshape(H, SS, W, SS).mean((1, 3))
    grey = (g * hit).reshape(H, SS, W, SS).sum((1, 3)) / np.maximum(hit.reshape(H, SS, W, SS).sum((1, 3)), 1)
    return cov >= 0.5, grey


def ink(grey):
    q = np.floor(np.clip(grey, 0, 1) ** 0.8 * (LEVELS - 1)) / (LEVELS - 1)
    return q < THRESH          # True = dark pixel


def build():
    bg = ink(backdrop().reshape(H, SS, W, SS).mean((1, 3)))
    pieces = {}
    for s in slots():
        m, g = render_slot(s)
        if m.any():
            pieces[s] = (m, ink(g))
    return bg, pieces


# ---------------------------------------------------------------- the maze
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]         # N E S W as (dx, dy) on the map, y down


def make_maze(w=10, h=10, seed=3, loops=8):
    rng = np.random.default_rng(seed)
    open_ = set()
    seen = {(0, 0)}; stack = [(0, 0)]
    while stack:
        x, y = stack[-1]
        nb = [(x + dx, y + dy) for dx, dy in DIRS if 0 <= x + dx < w and 0 <= y + dy < h and (x + dx, y + dy) not in seen]
        if not nb: stack.pop(); continue
        n = nb[rng.integers(len(nb))]
        open_.add(frozenset(((x, y), n))); seen.add(n); stack.append(n)
    while loops:
        x, y = rng.integers(w), rng.integers(h); dx, dy = DIRS[rng.integers(4)]
        if 0 <= x + dx < w and 0 <= y + dy < h:
            e = frozenset(((x, y), (x + dx, y + dy)))
            if e not in open_: open_.add(e); loops -= 1
    return w, h, open_


def wall(mz, a, b):
    w, h, open_ = mz
    return not (0 <= b[0] < w and 0 <= b[1] < h) or frozenset((a, b)) not in open_


def view(mz, pos, facing, bg, pieces):
    fx, fy = DIRS[facing]; rx, ry = DIRS[(facing + 1) % 4]
    cell = lambda dx, dz: (pos[0] + fx * dz + rx * dx, pos[1] + fy * dz + ry * dx)
    img = bg.copy()
    for s, (m, p) in pieces.items():
        kind, a, dz = s
        if kind == "f": on = wall(mz, cell(a, dz), cell(a, dz + 1))
        elif a >= 0: on = wall(mz, cell(a, dz), cell(a + 1, dz))
        else: on = wall(mz, cell(a + 1, dz), cell(a, dz))
        if on: img = np.where(m, p, img)
    return img


def walk(mz, start=(0, 0), facing=2, steps=60):
    """Follow the left wall: the frames as (pos, facing)."""
    pos, out = start, [(start, facing)]
    for _ in range(steps):
        left = (facing + 3) % 4
        for turn in (left, facing, (facing + 1) % 4, (facing + 2) % 4):
            dx, dy = DIRS[turn]
            if not wall(mz, pos, (pos[0] + dx, pos[1] + dy)): break
        while facing != turn:
            facing = (facing + (1 if (turn - facing) % 4 != 3 else 3)) % 4
            out.append((pos, facing))
        dx, dy = DIRS[facing]; pos = (pos[0] + dx, pos[1] + dy); out.append((pos, facing))
    return out


def gif(frames, path, k=4, ms=250):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)


if __name__ == "__main__":
    bg, pieces = build()
    mz = make_maze()
    fr = [view(mz, p, f, bg, pieces) for p, f in walk(mz)]
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "walk.gif")
    gif(fr, out)
    print(f"{len(pieces)} pieces; wrote {out}: {len(fr)} frames")
