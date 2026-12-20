"""Nigel as a slug: a glossy black slug body with a tapering tail, a tweed jacket (knight's-pattern
dots) with lapels, his face on top under a flat shooting cap, and eye-stalks poking up past the
cap. No legs: he slides (the tail ripples), lunges (punch), rears up (high), swipes his tail (low)."""
import numpy as np
from math import sin
import model as B

H, W, FLOOR = B.H, B.W, B.FLOOR

FACE = B.Hd.pad([                            # flat cap with a long brim forward; raised brows; huge grin
    "    #############         ",
    "   #.#.#.#.#.#.#.##       ",
    "  #.#.#.#.#.#.#.#.#.##### ",
    " ######################## ",
    " #...................# ",
    " #...###.......###...# ",
    "#...#...#.....#...#..# ",
    "#....................# ",
    "#...###.......###....# ",
    "#...###.......###....# ",
    "#.........#..........# ",
    "#.........##.........# ",
    "#........###.........# ",
    "#.##################.# ",
    "#.#.#.#.#.#.#.#.#.#.## ",
    "#.##################.# ",
    " #..#.#.#.#.#.#.#.#.#  ",
    " #..################.  ",
    "  ##..............##   ",
    "    ##############     ",
])

# pose: (lean forwards px, rise px, tail wave, head bob)
POSES = {"stand": (0, 0, 0, 0), "walk1": (1, 0, 1, 1), "walk2": (0, 0, -1, 0), "punch": (6, 0, 0, 0),
         "high": (2, 6, 0, 0), "low": (-2, -2, 3, 0), "block": (-2, 0, 0, 0), "hit": (-4, 0, -1, 1),
         "spin": (0, 2, 0, 0), "down": (0, -14, 0, 0)}


def draw(img, sx, pose, f):
    lean, rise, wave, bob = POSES[pose]
    body = np.zeros((H, W), bool); jacket = np.zeros((H, W), bool)
    def put(m, x, y):
        if 0 <= x < W and 0 <= y < H: m[y, x] = True
    top = 22 + rise                                      # the trunk's height above the floor
    if pose == "down": top = 6
    tops = {}
    for u in range(-24, 9):                              # the slug's profile, tail tip to front
        if u >= -6:
            h = top - (2 if u >= 6 else 0) - (1 if u == 8 else 0)
        else:
            k = (u + 24) / 18
            h = 2 + (top - 2) * k ** 2.2 + wave * sin(u / 1.5)
        h = int(round(h)); tops[u] = h
        for y in range(FLOOR - h, FLOOR + 1):
            kk = (FLOOR - y) / max(1, top)                # lean the upper trunk forwards
            put(body, sx + f * (u + int(round(lean * kk))), y)
    for y in range(FLOOR - top + 1, FLOOR - 5):          # the jacket over the trunk
        kk = (FLOOR - y) / top
        for u in range(-7, 9): put(jacket, sx + f * (u + int(round(lean * kk))), y)
    jacket &= body
    hx = sx + f * (1 + lean); hy = FLOOR - top - len(FACE) + 3 + bob
    hb = FACE if f > 0 else [r[::-1] for r in FACE]
    solid = np.zeros((H, W), bool); ink = np.zeros((H, W), bool)
    x0 = hx - len(hb[0]) // 2 + (2 * f if f > 0 else 0)
    for r, row in enumerate(hb):
        for c, ch in enumerate(row):
            if ch != " " and 0 <= x0 + c < W and 0 <= hy + r < H: solid[hy + r, x0 + c] = True; ink[hy + r, x0 + c] = ch == "#"
    stalks = np.zeros((H, W), bool)                      # eye-stalks poking up past the cap
    for d in (-3, 4):
        bx = hx + f * d
        for y in range(hy - 5, hy + 1): put(stalks, bx + f * ((hy - y) // 3), y)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1): put(stalks, bx + f * 2 + dx, hy - 6 + dy)
    whole = body | solid | stalks
    rim = np.zeros_like(whole)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)): rim |= np.roll(np.roll(whole, dy, 0), dx, 1)
    img[rim & ~whole] = False
    img[body | stalks] = True
    for u in range(-21, -7):                             # a glossy highlight along the slug's back
        x, y = sx + f * u, FLOOR - tops[u] + 2
        if 0 <= x < W and 0 <= y < H and u % 4: img[y, x] = False
    jin = jacket.copy()                                  # tweed: knight's-pattern dots inside a black edge
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)): jin &= np.roll(np.roll(jacket, dy, 0), dx, 1)
    yy, xx = np.mgrid[0:H, 0:W]
    img[jin] = ((xx + 2 * yy) % 5 == 0)[jin]
    ys = np.nonzero(jacket.any(1))[0]
    if len(ys) and pose != "down":
        y0 = ys[0]
        for r in range(9):                               # lapels: a bold black V; shirt and tie inside
            kk = (FLOOR - (y0 + r)) / top
            cx = sx + f * (1 + int(round(lean * kk)))
            w = 4 - r // 2
            for c in range(-w - 2, w + 3):
                if 0 <= cx + c < W and y0 + r < H:
                    img[y0 + r, cx + c] = abs(c) > w or c == 0 and r > 0
        for r in (11, 14):
            kk = (FLOOR - (y0 + r)) / top
            cx = sx + f * (1 + int(round(lean * kk)))
            if 0 <= cx < W and y0 + r < H: img[y0 + r, cx] = True
    img[solid] = ink[solid]
