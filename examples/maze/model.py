"""Step maze: a grid maze seen from a cell's middle (or a third or two thirds of a step on), facing one of four ways, drawn from
pre-rendered pieces.

The viewer only stands at a cell's centre or a third or two thirds of the way to the next, and faces north, east, south or west, so every
wall it can see sits in one of a few fixed places on the screen (a "slot"): the face across the corridor dz cells
ahead and dx to the side, or a side wall k cells out at depth dz. Each slot is rendered once at 6x the screen
size, as carved Aztec stone lit by a lantern at the viewer and fading into the dark, and turned to 1 bit with the
CLD converter (examples/onebit/cld_reduce.py). A view is the floor-and-ceiling backdrop with the slots that have a
wall painted from far to near. Three sets of pieces: standing (c = 0), and a third and two thirds of a step on.

    python3 examples/maze/model.py [walk.gif] [--force]    (pieces are cached in out/maze_pieces.npz)
"""
import os, sys
import numpy as np
import cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "onebit"))
W, H = 95, 63
UP = 6                      # render scale: the converter works from a ~512 px wide picture
F = W / 2                   # focal length in px: a 90 degree view, the cell's own corners on the screen edges
HW = (H / 2) * 0.5 / F      # half the wall height (cell = 1): the face just ahead fills the screen
DEPTH = 5                   # cells ahead that can be seen
STEPS = (0.0, 1 / 3, 2 / 3)  # standing, a third and two thirds of a step on
CACHE = os.path.join(HERE, os.pardir, os.pardir, "out", "maze_pieces.npz")

_ys, _xs = np.mgrid[0:H * UP, 0:W * UP]
RX = ((_xs + 0.5) / UP - W / 2) / F
RY = (H / 2 - (_ys + 0.5) / UP) / F
RN = np.sqrt(RX * RX + RY * RY + 1)


# ---------------------------------------------------------------- the carving
def _tile(rows):
    return np.array([[c == "#" for c in r] for r in rows], float)

FRET = _tile([                       # stepped fret (xicalcoliuhqui), one repeat; '#' stands proud
    "################",
    "#..............#",
    "#.######.......#",
    "#.#....#.......#",
    "#.#.##.#..######",
    "#.#..#.#..#....#",
    "#.####.#..#.##.#",
    "#......#..#..#.#",
    "########..####.#",
    "#..............#",
    "################",
])


def carving(n=240):
    """Relief height (1 proud, 0 cut back) over a face, n px wide, 2/3 n tall: a stepped-fret frieze along the
    top, a stepped diamond on a panel in the middle, stepped teeth along the foot, pillars at the edges."""
    h = n * 2 // 3
    v, u = np.mgrid[0:h, 0:n] / n                    # u across 0..1, v down 0..2/3
    rel = np.ones((h, n))
    fh = int(h * 0.2)                                # frieze
    t = FRET.shape[0]
    reps = 4
    fy = (np.arange(fh) * t // fh)[:, None]
    fx = (np.arange(n) * reps * FRET.shape[1] // n) % FRET.shape[1]
    rel[:fh] = FRET[fy, fx[None, :]]
    bh = int(h * 0.14)                               # stepped teeth at the foot
    by, bx = np.mgrid[0:bh, 0:n]
    k = n // 8
    tooth = np.abs((bx % k) - k / 2) // (k / 8)      # stairs up and down
    rel[h - bh:] = ((bh - by) * 8 / bh > tooth).astype(float)
    pw = int(n * 0.08)                               # pillars
    ph = slice(fh + 2, h - bh - 2)
    rel[ph, :pw] = 1; rel[ph, -pw:] = 1
    rel[ph, pw:pw + 3] = 0; rel[ph, -pw - 3:-pw] = 0
    cy, cx = (fh + h - bh) / 2, n / 2                # the panel: concentric stepped diamonds
    s = n / 22
    d = np.floor(np.abs(u * n - cx) / s) + np.floor(np.abs(v * n - cy) / s)
    panel = (d % 3 != 0).astype(float)
    panel[d < 1] = 0
    inside = (np.abs(v * n - cy) < (h - bh - fh) / 2 - 4) & (np.abs(u * n - cx) < n / 2 - pw - 6)
    rel = np.where(inside, panel, rel)
    rel[fh:fh + 2] = 0; rel[h - bh - 2:h - bh] = 0     # cut lines above and below the panel
    return cv2.GaussianBlur(rel, (0, 0), 1.2)


REL = carving()
GV, GU = np.gradient(REL)


def stone(u, v):
    """At face coordinates u (0..1 along) and v (-HW..HW up): albedo, and the relief's slopes along u and v."""
    hh, ww = REL.shape
    j = np.clip((u * ww).astype(int), 0, ww - 1)
    i = np.clip(((HW - v) / (2 * HW) * hh).astype(int), 0, hh - 1)
    return 0.45 + 0.55 * REL[i, j], GU[i, j] * 6, -GV[i, j] * 6


def light(d):
    return np.exp(-(d / 3.0) ** 2)


# ---------------------------------------------------------------- rendering
def backdrop(c):
    t = np.where(RY < 0, -HW / np.minimum(RY, -1e-9), HW / np.maximum(RY, 1e-9))
    x, z = t * RX, t + c
    d = t * RN
    fx, fz = (2 * x + 0.5) % 1, (2 * z + 1) % 1                 # flagstones half a cell square
    grid = np.minimum(np.minimum(fx, 1 - fx), np.minimum(fz, 1 - fz))
    cosi = HW / np.sqrt(x * x + t * t + HW * HW)
    floor = np.where(grid < 0.04, 0.15, 0.6) * (0.3 + 0.7 * cosi) * light(d)
    return np.where(RY < 0, floor, 0.0)                           # the vault is lost in the dark


def slots():
    """Every place a wall can be: ('f', dx, dz) the face ahead of cell (dx, dz); ('s', k, dz) the side wall
    between cells (k, dz) and (k + 1, dz) for k >= 0 on the right, or between (k + 1, dz) and (k, dz) for k < 0
    on the left. Listed far to near, so painting in order hides what should be hidden."""
    out = []
    for dz in range(DEPTH, -1, -1):
        for dx in sorted(range(-dz - 1, dz + 2), key=abs, reverse=True):
            out.append(("f", dx, dz))
        for k in range(dz, -1, -1):
            out += [("s", k, dz), ("s", -k - 1, dz)]
    return out


def render_slot(s, c):
    """Grey picture (0..1, black off the wall) and hit mask of a slot's wall, at UP x the screen size."""
    kind, a, dz = s
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "f":
            t = np.full(RX.shape, dz + 0.5 - c)
            x, y = t * RX, t * RY
            hit = (t > 0.05) & (np.abs(x - a) <= 0.5) & (np.abs(y) <= HW)
            u = x - a + 0.5
            n0, tu = (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)
        else:
            t = (a + 0.5) / RX
            y = t * RY
            z = t + c
            hit = (t > 0.05) & (np.abs(z - dz) <= 0.5) & (np.abs(y) <= HW)
            u = (z - dz + 0.5) if a >= 0 else (dz + 0.5 - z)
            n0, tu = ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)) if a >= 0 else ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    t = np.where(hit, t, 1.0); u = np.where(hit, u, 0.5); y = np.where(hit, y, 0.0)
    alb, du, dv = stone(u, y)
    nx, ny, nz = n0[0] - du * tu[0], -dv, n0[2] - du * tu[2]
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    cosi = np.clip(-(nx * RX + ny * RY + nz) / (nn * RN), 0, 1)       # lantern at the eye
    g = alb * (0.25 + 0.75 * cosi) * light(t * RN)
    return np.where(hit, g, 0.0), hit


def to_bits(grey):
    import cld_reduce as R
    rgb = np.repeat((np.clip(grey, 0, 1) ** 0.8 * 255).astype(np.uint8)[:, :, None], 3, 2)
    return R.convert(rgb)


def cover(hit):
    return hit.reshape(H, UP, W, UP).mean((1, 3)) >= 0.5


def build(force=False):
    """{c: backdrop bits}, {(c, slot): (mask, bits)}; True = ink."""
    if os.path.exists(CACHE) and not force:
        z = np.load(CACHE, allow_pickle=True)
        return z["bg"].item(), z["pieces"].item()
    bg, pieces = {}, {}
    for c in STEPS:
        bg[c] = to_bits(backdrop(c))
        for s in slots():
            g, hit = render_slot(s, c)
            m = cover(hit)
            if m.any():
                pieces[(c, s)] = (m, to_bits(g))
    np.savez_compressed(CACHE, bg=np.array(bg, dtype=object), pieces=np.array(pieces, dtype=object))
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


def view(mz, pos, facing, c, bg, pieces):
    fx, fy = DIRS[facing]; rx, ry = DIRS[(facing + 1) % 4]
    cell = lambda dx, dz: (pos[0] + fx * dz + rx * dx, pos[1] + fy * dz + ry * dx)
    img = bg[c].copy()
    for s in slots():
        if (c, s) not in pieces: continue
        kind, a, dz = s
        if kind == "f": on = wall(mz, cell(a, dz), cell(a, dz + 1))
        elif a >= 0: on = wall(mz, cell(a, dz), cell(a + 1, dz))
        else: on = wall(mz, cell(a + 1, dz), cell(a, dz))
        if on:
            m, p = pieces[(c, s)]
            img = np.where(m, p, img)
    return img


def walk(mz, start=(0, 0), facing=2, steps=40):
    """Follow the left wall: the frames as (pos, facing, c), with the in-between steps between cells."""
    pos, out = start, [(start, facing, 0.0)]
    for _ in range(steps):
        left = (facing + 3) % 4
        for turn in (left, facing, (facing + 1) % 4, (facing + 2) % 4):
            dx, dy = DIRS[turn]
            if not wall(mz, pos, (pos[0] + dx, pos[1] + dy)): break
        while facing != turn:
            facing = (facing + (1 if (turn - facing) % 4 != 3 else 3)) % 4
            out.append((pos, facing, 0.0))
        out += [(pos, facing, c) for c in STEPS[1:]]
        dx, dy = DIRS[facing]; pos = (pos[0] + dx, pos[1] + dy); out.append((pos, facing, 0.0))
    return out


def gif(frames, path, k=4, ms=120):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)


if __name__ == "__main__":
    bg, pieces = build(force="--force" in sys.argv)
    mz = make_maze()
    fr = [view(mz, p, f, c, bg, pieces) for p, f, c in walk(mz)]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = args[0] if args else os.path.join(HERE, "walk.gif")
    gif(fr, out)
    print(f"{len(pieces)} pieces; wrote {out}: {len(fr)} frames")
