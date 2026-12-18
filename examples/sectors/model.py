"""Sectors: a Doom-spirited view with steps, tunnels and doors that open upward, as a Python model.

The map is a grid. Every open cell is a little sector with its own floor height, ceiling height and
light level; '#' and '%' cells are solid. Per screen column a ray steps through the grid front to back
(DDA), keeping an open window [yt, yb) of rows not yet drawn, as Doom's renderer does:
  - at each cell boundary the current cell's floor and ceiling are drawn up to that edge;
  - a higher floor beyond draws a step riser (lower wall) and raises the bottom of the window;
    a lower ceiling beyond draws a lintel (upper wall) and lowers the top;
  - a solid cell draws a wall and closes the column.
A door is a cell whose ceiling sits on its floor when shut; it renders as a lintel with a door texture,
and opening it raises its ceiling, so it slides up. The eye follows the floor, so you rise up stairs.
Shading: textures are bold (white walls with black mortar, dark floors with light grout, black
ceilings with white lamps), multiplied by the sector's light and a distance fade, rounded to five
levels and dithered (4 x 4 Bayer), so dim areas step down in regular patterns rather than noise.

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
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16

# sector types: floor, ceiling, light, ceiling lamps
SECT = {
    "a": (0.0, 1.6, 1.00, True),          # the start room
    "1": (0.125, 1.6, 1.0, False),       # stairs up
    "2": (0.25, 1.75, 1.0, False),
    "3": (0.375, 1.9, 1.0, False),
    "b": (0.5, 2.1, 0.9, True),          # the raised hall
    "t": (0.5, 1.4, 0.62, False),         # the low tunnel
    "D": (0.5, 0.5, 0.62, False),         # the door (shut: ceiling on the floor)
    "c": (0.5, 1.8, 0.55, True),           # the dim room
    "p": (0.0, 1.8, 0.4, False),         # its sunken pit
}
DOOR_OPEN = 1.4                           # the door's ceiling when fully open
MAP = [
    "##########",
    "#%cccccc%#",
    "#cccppccc#",
    "#cccppccc#",
    "#%cccccc%#",
    "####DD####",
    "####tt####",
    "####tt####",
    "####tt####",
    "#bbbbbbbb#",
    "#b#bbbb#b#",
    "#bbbbbbbb#",
    "###3333###",
    "###2222###",
    "###1111###",
    "#aaaaaaaa#",
    "#aaaaaaaa#",
    "#aaaaaaaa#",
    "##########",
]
MH, MW = len(MAP), len(MAP[0])


class World:
    def __init__(self):
        self.door = 0.0                   # 0 shut .. 1 open

    def cell(self, x, y):
        if not (0 <= x < MW and 0 <= y < MH): return None
        c = MAP[y][x]
        if c in "#%": return None
        f, ce, light, lamps = SECT[c]
        if c == "D": ce = f + (DOOR_OPEN - f) * self.door
        return f, ce, light, lamps, c

    def solid_char(self, x, y):
        return MAP[y][x] if 0 <= x < MW and 0 <= y < MH else "#"


# ---------------------------------------------------------------- textures (grey 0..1)
def tex_brick(u, v):
    row = np.floor(v / 0.25)
    uu = u + 0.25 * (row % 2)
    mortar = ((v % 0.25) < 0.045) | ((uu % 0.5) < 0.05)
    return np.where(mortar, 0.0, 1.0)


def tex_tech(u, v):
    du, dv = u % 1.0, v % 0.8
    frame = (du < 0.08) | (du > 0.92) | (dv < 0.06)
    light = (np.abs(du - 0.5) < 0.08) & (dv > 0.3) & (dv < 0.5)
    return np.where(light, 1.0, np.where(frame, 0.0, 0.62))


def tex_door(u, v):
    du = u % 1.0
    edge = (du < 0.06) | (du > 0.94)
    band = (np.abs((v % 0.3) - 0.15) < 0.03)
    stripe = (np.abs(du - 0.5) < 0.04)
    return np.where(edge | stripe, 0.0, np.where(band, 0.5, 1.0))


def tex_step(u, v):
    nose = (v % 0.125) > 0.095           # a light lip at the top of each riser
    return np.where(nose, 1.0, 0.45)


def tex_floor(wx, wy):
    gx, gy = wx % 0.5, wy % 0.5
    grout = (gx < 0.04) | (gy < 0.04)
    return np.where(grout, 0.8, 0.22)


def tex_ceil(wx, wy, lamps):
    fx, fy = wx % 1.0, wy % 1.0
    lamp = lamps & (np.abs(fx - 0.5) < 0.18) & (np.abs(fy - 0.5) < 0.18)
    return np.where(lamp, 1.0, 0.0)


def fade(d):
    return np.clip(1.3 - d / 9.0, 0.4, 1.0)


# ---------------------------------------------------------------- the renderer
def render(world, px, py, ang, eye_z):
    """Grey image (H x W) of the view from (px, py) facing ang, eye at height eye_z."""
    g = np.zeros((H, W))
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
        cur = world.cell(mx, my)
        yt, yb = 0, H
        proj = lambda h, d: HOR - (h - eye_z) * F / d

        def flats(c, ya, yb_, kind):
            """Floor (kind 0) or ceiling (1) of cell c on rows ya..yb_-1, textured in world space."""
            if yb_ <= ya: return
            r = rows[ya:yb_]
            h = c[0] if kind == 0 else c[1]
            dd = (eye_z - h) * F / (r - HOR)
            wx, wy = px + rx * dd, py + ry * dd
            t = tex_floor(wx, wy) if kind == 0 else tex_ceil(wx, wy, c[3])
            g[ya:yb_, x] = t * c[2] * fade(dd)

        def wall(ya, yb_, d, u, tex, light):
            if yb_ <= ya: return
            v = eye_z - (rows[ya:yb_] - HOR) * d / F
            g[ya:yb_, x] = tex(u, v) * light * fade(d)

        for _ in range(64):
            if sdx < sdy: d = sdx; sdx += ddx; mx += sx; side = 0
            else: d = sdy; sdy += ddy; my += sy; side = 1
            d = max(d, 1e-3)
            hx, hy = px + rx * d, py + ry * d
            u = hy if side == 0 else hx
            # this cell's floor and ceiling up to this edge
            yf = proj(cur[0], d); yc = proj(cur[1], d)
            a = max(int(math.ceil(yf - 0.5)), yt)
            flats(cur, a, yb, 0); yb = min(yb, a)
            b = min(int(math.ceil(yc - 0.5)), yb)
            flats(cur, yt, b, 1); yt = max(yt, b)
            if yt >= yb: break
            nxt = world.cell(mx, my)
            if nxt is None:
                tex = tex_tech if world.solid_char(mx, my) == "%" else tex_brick
                wall(yt, yb, d, u, tex, cur[2] * (0.85 if side else 1.0))
                break
            if nxt[0] > cur[0]:                                     # step riser
                a = max(int(math.ceil(proj(nxt[0], d) - 0.5)), yt)
                wall(a, yb, d, u, tex_step, nxt[2] * (0.85 if side else 1.0)); yb = min(yb, a)
            if nxt[1] < cur[1]:                                     # lintel, or a door
                b = min(int(math.ceil(proj(nxt[1], d) - 0.5)), yb)
                tex = tex_door if nxt[4] == "D" else tex_brick
                wall(yt, b, d, u if nxt[4] != "D" else u, tex, nxt[2] * (0.85 if side else 1.0)); yt = max(yt, b)
            if yt >= yb: break
            cur = nxt
    return g


def dither(g):
    g = np.round(g * 4) / 4                                          # a few clean levels: white, 3/4, checker, 1/4, black
    return (g > np.tile(BAYER, (H // 4, W // 4))).astype(np.uint8)      # 1 = light


# ---------------------------------------------------------------- the scripted walk
def tour():
    """Frames of (x, y, angle, door open): up the stairs, through the hall and tunnel, the door
    opens, into the dim room, a look round the pit."""
    out = []
    x, y, a = 5.0, 16.6, -math.pi / 2
    def walk(ty, step=0.16):
        nonlocal y
        while abs(ty - y) > 1e-6:
            y += max(-step, min(step, ty - y)); out.append((x, y, a))
    def turn(ta, n):
        nonlocal a
        a0 = a
        for i in range(1, n + 1):
            a = a0 + (ta - a0) * (1 - math.cos(math.pi * i / n)) / 2; out.append((x, y, a))
    turn(-math.pi / 2 - 0.5, 8); turn(-math.pi / 2, 8)
    walk(10.5)
    turn(-math.pi / 2 + 0.7, 10); turn(-math.pi / 2 - 0.7, 14); turn(-math.pi / 2, 8)
    walk(6.6)
    for _ in range(14): out.append((x, y, a))                     # wait while the door rises
    walk(4.6)
    turn(-math.pi / 2 - 1.2, 14); turn(-math.pi / 2 + 1.2, 20); turn(-math.pi / 2, 10)
    return out


def frames():
    w = World()
    eye = None
    for x, y, a in tour():
        if y < 7.4: w.door = min(1.0, w.door + 0.08)               # opens once you are near
        f = w.cell(int(x), int(y))[0]
        eye = f + EYE if eye is None else eye + (f + EYE - eye) * 0.45
        yield dither(render(w, x, y, a, eye))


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
