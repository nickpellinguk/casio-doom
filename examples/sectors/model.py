"""Sectors: a claustrophobic, geometric Doom-spirited view with steps, tunnels and doors that open
upward, as a Python model. Pure black and white: no dithering.

The map is a grid of narrow corridors. Every open cell is a little sector with its own floor and
ceiling height, and may be dark; '#' cells are solid. Per screen column a ray steps through the grid
front to back (DDA), keeping an open window [yt, yb) of rows not yet drawn, as Doom's renderer does:
  - at each cell boundary the current cell's floor and ceiling are drawn up to that edge;
  - a higher floor beyond draws a step riser and raises the bottom of the window; a lower ceiling
    beyond draws a lintel and lowers the top;
  - a solid cell draws a wall and closes the column.
A door is a cell whose ceiling sits on its floor when shut; opening raises its ceiling, so it slides
up. The eye follows the floor, so you rise up stairs.

Look: every pixel records which surface it shows (a cell's floor or ceiling, or one wall, riser,
lintel or door face). Floors and ceilings are black, walls, risers and lintels white, doors white with
black bars. Where two surfaces meet, the pixel takes the opposite of its colour, so the geometry is
drawn in one-pixel lines: a white grid on floors and ceilings, black seams between wall blocks (a cell wide, half a cell high), and an
outline round every step. A dark sector inverts its walls to black, which leaves white line-work.

    python3 examples/sectors/model.py      # writes walk.gif (the scripted walk) and sheet.png
"""
import math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 96, 64
HOR = H / 2
FOV = math.radians(72)
F = (W / 2) / math.tan(FOV / 2)
EYE = 0.55                                # eye above the floor (a cell is 1 x 1)

# sector types: floor, ceiling, dark
SECT = {
    "a": (0.0, 1.3, False),               # the start corridor
    "1": (0.125, 1.45, False),            # stairs up, the ceiling stepping up with them
    "2": (0.25, 1.6, False),
    "3": (0.375, 1.75, False),
    "4": (0.5, 1.9, False),               # the landing
    "t": (0.5, 1.35, True),               # the low dark crawl
    "u": (0.25, 1.1, True),               # ... a step down inside it
    "D": (0.25, 0.25, False),             # the door (shut: ceiling on the floor)
    "c": (0.25, 1.4, False),              # the cramped chamber
    "p": (-0.25, 1.4, False),             # its sunken pit
}
COURSE = 0.5                              # wall blocks: one cell wide, half a cell high
DOOR_TOP = 1.1                            # the door's ceiling when fully open
MAP = [
    "##############",
    "##############",
    "##########ccc#",
    "#4tttuuuuDcpc#",
    "#3########ccc#",
    "#2############",
    "#1############",
    "#a############",
    "#a############",
    "#a############",
    "##############",
]
MH, MW = len(MAP), len(MAP[0])
FLOOR, CEIL, WALL, RISER, LINTEL, DOOR = range(6)


class World:
    def __init__(self):
        self.door = 0.0                   # 0 shut .. 1 open

    def cell(self, x, y):
        if not (0 <= x < MW and 0 <= y < MH) or MAP[y][x] == "#": return None
        c = MAP[y][x]
        f, ce, dark = SECT[c]
        if c == "D": ce = f + (DOOR_TOP - f) * self.door
        return f, ce, dark, c


def render(world, px, py, ang, eye_z):
    """Per pixel: surface id (unique per face) and colour (1 = white), before the edges."""
    sid = np.zeros((H, W), np.int64); col = np.zeros((H, W), np.uint8)
    dx, dy = math.cos(ang), math.sin(ang)
    plx, ply = -dy * (W / 2) / F, dx * (W / 2) / F
    rows = np.arange(H) + 0.5
    for x in range(W):
        cam = (x + 0.5 - W / 2) / (W / 2)
        rx, ry = dx + plx * cam, dy + ply * cam
        mx, my = int(px), int(py)
        ddx = abs(1 / rx) if rx else 1e30; ddy = abs(1 / ry) if ry else 1e30
        sx, sdx = (-1, (px - mx) * ddx) if rx < 0 else (1, (mx + 1 - px) * ddx)
        sy, sdy = (-1, (py - my) * ddy) if ry < 0 else (1, (my + 1 - py) * ddy)
        cx, cy = mx, my
        cur = world.cell(mx, my)
        yt, yb = 0, H
        proj = lambda h, d: HOR - (h - eye_z) * F / d
        row_at = lambda y: int(math.ceil(y - 0.5))

        def put(ya, yb_, kind, key, white, tex=None, d=None, courses=False):
            if yb_ <= ya: return
            sid[ya:yb_, x] = hash((kind,) + key) & 0x7FFFFFFFFFFF
            if courses:                                               # blocks: a seam every COURSE of height
                v = eye_z - (rows[ya:yb_] - HOR) * d / F
                sid[ya:yb_, x] += np.floor(v / COURSE).astype(np.int64)
            if tex is None: col[ya:yb_, x] = white
            else:
                v = eye_z - (rows[ya:yb_] - HOR) * d / F
                col[ya:yb_, x] = np.where(tex(v), 1 - white, white)

        for _ in range(64):
            if sdx < sdy: d = sdx; sdx += ddx; mx += sx; side = 0
            else: d = sdy; sdy += ddy; my += sy; side = 1
            d = max(d, 1e-3)
            a = max(row_at(proj(cur[0], d)), yt); put(a, yb, FLOOR, (cx, cy), 0); yb = min(yb, a)
            b = min(row_at(proj(cur[1], d)), yb); put(yt, b, CEIL, (cx, cy), 0); yt = max(yt, b)
            if yt >= yb: break
            face = (mx, my, side, sx if side == 0 else sy)
            nxt = world.cell(mx, my)
            wall_white = 0 if cur[2] else 1
            if nxt is None:
                put(yt, yb, WALL, face, wall_white, d=d, courses=True); break
            if nxt[0] > cur[0]:
                a = max(row_at(proj(nxt[0], d)), yt); put(a, yb, RISER, face, wall_white); yb = min(yb, a)
            if nxt[1] < cur[1]:
                b = min(row_at(proj(nxt[1], d)), yb)
                if nxt[3] == "D":
                    base = nxt[0] + (DOOR_TOP - nxt[0]) * world.door      # the door's bottom edge, moving up
                    bars = lambda v, base=base: ((v - base) % 0.2) < 0.035
                    put(yt, b, DOOR, face, 1, bars, d)
                else:
                    put(yt, b, LINTEL, face, wall_white, d=d, courses=True)
                yt = max(yt, b)
            if yt >= yb: break
            cur, cx, cy = nxt, mx, my
    return sid, col


def image(sid, col):
    """Edges: where a pixel's surface differs from the one right of it or below it, it takes the
    opposite colour, which draws every edge as a one-pixel line."""
    e = np.zeros_like(col, bool)
    e[:, :-1] |= sid[:, :-1] != sid[:, 1:]
    e[:-1, :] |= sid[:-1, :] != sid[1:, :]
    return np.where(e, 1 - col, col).astype(np.uint8)


# ---------------------------------------------------------------- the scripted walk
N, E_, S_, W_ = -math.pi / 2, 0.0, math.pi / 2, math.pi


def tour():
    """(x, y, angle) per frame: up the stairs, a turn into the dark crawl, the door rises, into the
    chamber, a look round the pit."""
    out = []
    st = [1.5, 9.5, N]

    def walk(tx, ty, step=0.14):
        while True:
            ex, ey = tx - st[0], ty - st[1]; d = math.hypot(ex, ey)
            if d < 1e-6: break
            k = min(1, step / d); st[0] += ex * k; st[1] += ey * k; out.append(tuple(st))

    def turn(ta, n):
        a0 = st[2]
        for i in range(1, n + 1):
            st[2] = a0 + (ta - a0) * (1 - math.cos(math.pi * i / n)) / 2; out.append(tuple(st))

    def wait(n):
        out.extend([tuple(st)] * n)

    wait(4); walk(1.5, 3.6); turn(E_, 12)
    walk(8.0, 3.5)
    wait(16)
    walk(10.6, 3.5)
    turn(E_ - 0.9, 12); turn(E_ + 0.9, 18); turn(E_, 10)
    return out


def frames():
    w = World()
    eye = None
    for x, y, a in tour():
        if x > 6.5: w.door = min(1.0, w.door + 0.07)               # opens once you are near
        f = w.cell(int(x), int(y))[0]
        eye = f + EYE if eye is None else eye + (f + EYE - eye) * 0.45
        yield image(*render(w, x, y, a, eye))


if __name__ == "__main__":
    from PIL import Image
    fs = list(frames())
    big = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fs]
    big[0].save(os.path.join(HERE, "walk.gif"), save_all=True, append_images=big[1:], duration=125, loop=0)
    pick = np.linspace(0, len(fs) - 1, 12).astype(int)
    sh = np.ones((3 * (H + 2), 4 * (W + 2)), np.uint8)
    for k, i in enumerate(pick):
        r, c = divmod(k, 4); sh[r * (H + 2):r * (H + 2) + H, c * (W + 2):c * (W + 2) + W] = fs[i]
    Image.fromarray(np.where(sh, 215, 35).astype(np.uint8)).resize((sh.shape[1] * 2, sh.shape[0] * 2), Image.NEAREST).save(
        os.path.join(HERE, "sheet.png"))
    print(len(fs), "frames")
