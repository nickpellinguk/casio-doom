#!/usr/bin/env python3
"""Racer: the reference model for a pseudo-3D racing game on the fx-7000G (96 x 64, 1 bit).

Everything here is chosen so the native code can do it with 8-row bands and 8-column runs:

  rows  0..15  sky (bands 0, 1): a hill skyline wider than the screen, panned sideways by the heading
  rows 16..55  road (bands 2..6): per band one centre column cx and one slope s (half pixels a row),
               so each edge is a straight run inside a band: grass | kerb | road | dash | road | kerb | grass
  rows 56..62  panel (band 7): speed, position, lap

Per row, the road's look only depends on the row and a distance phase (no per-pixel work): grass is
light or dithered by stripe phase, kerbs dark or light by phase, the centre dash on or off by phase.
In native code these are per-band row masks ANDed / ORed over column runs.

Sprites (rival cars, the player's car) are pre-built per depth slot: a slot fixes the sprite's size and
its bottom row, so only its column varies, and a column is just an address. Drawn with a mask (AND)
and ink (OR), as the Doom gun is.

All art is original. 1 = dark pixel."""
import math

W, H = 96, 64
VIEW = 95                                   # visible columns (the LCD's last column is off screen)
HOR = 15                                    # the horizon: the road's first row is 16
ROAD0, ROAD1 = 16, 55                       # road rows (bands 2..6)
CX = 47                                     # screen centre column


# ------------------------------------------------------------------ perspective (fixed per row)
def t_of(y): return (y - HOR) / (ROAD1 - HOR)          # 1/depth: 0 at the horizon, 1 at the bottom row
def halfw(y): return round(3 + 41 * t_of(y))           # road half width in pixels
DEPTH = {y: 1 / t_of(y) for y in range(ROAD0, ROAD1 + 1)}   # relative depth, 1 .. 40
PHASE_K = 6.0                                           # stripes per unit depth (track units below)


def centre(y, camx, curve):
    """Road centre column at row y: the camera's side offset (in half widths x 100) shears it,
    the curve bends it (offset grows with the square of the depth, as screen offset ~ curve z)."""
    t = t_of(y)
    return CX - camx / 100 * halfw(y) + curve * (1 - t) ** 2 * 28


def band_params(camx, curve):
    """Per road band: (cx, s), the centre at the band's top row and the slope in half pixels a row."""
    out = {}
    for b in range(2, 7):
        y0 = 8 * b
        c0, c7 = centre(y0, camx, curve), centre(y0 + 7, camx, curve)
        out[b] = (round(c0), max(-16, min(16, round(2 * (c7 - c0) / 7))))
    return out


def row_centre(b, r, bp):
    cx, s = bp[b]
    return cx + (s * r) // 2


# ------------------------------------------------------------------ the sky
def skyline():
    """256-column hill heights (rows from the horizon up), original: two overlapping ranges."""
    h = []
    for x in range(256):
        a = 2 * math.pi * x / 256
        far = 5 + 2.2 * math.sin(3 * a + 0.4) + 1.4 * math.sin(7 * a + 1.9) + 0.7 * math.sin(13 * a)
        near = 2 + 2.6 * math.sin(2 * a + 2.5) + 1.2 * math.sin(9 * a + 0.3)
        h.append((round(far), round(max(0, near))))
    return h


SKY = skyline()


def draw_sky(px, heading):
    """Far hills dithered, near hills solid, panned by the heading (columns, mod 256)."""
    for x in range(VIEW):
        far, near = SKY[(x + heading) & 255]
        for y in range(0, ROAD0):
            up = HOR - y                                 # rows above the horizon (0 = the horizon row)
            if up < near: px[y][x] = 1
            elif up < far: px[y][x] = (x + y) & 1
            else: px[y][x] = 0
        # (the horizon row itself is part of the hills: up = 0 is always < near or far)


# ------------------------------------------------------------------ the road
def stripe(y, pos):
    """The distance phase at row y: alternates every 1 / PHASE_K of depth; pos moves it."""
    return int(DEPTH[y] * PHASE_K + pos) & 1


def draw_road(px, bp, pos):
    for b in range(2, 7):
        for r in range(8):
            y = 8 * b + r
            c = row_centre(b, r, bp); w = halfw(y); ph = stripe(y, pos)
            dash = int(DEPTH[y] * PHASE_K / 2 + pos / 2) & 1        # the centre dash: half the stripe rate
            L, R = c - w, c + w
            kw = max(1, w // 10)                                  # kerb width grows with nearness
            for x in range(VIEW):
                if x < L - kw or x > R + kw:                      # grass
                    v = 1 if ph else (x + y) & 1
                elif x < L or x > R:                              # kerb: against the grass's phase
                    v = 1 - ph
                elif c - 1 <= x <= c and w > 6:                   # centre dash
                    v = dash
                else:
                    v = 0                                         # tarmac
                px[y][x] = v


# ------------------------------------------------------------------ sprites
CAR = ["    ########    ",                       # rear view, 16 x 10: wing, body, wheels (original)
       "   #........#   ",
       "    ##....##    ",
       "  ###.####.###  ",
       " ##..######..## ",
       "####.#....#.####",
       "####.#.##.#.####",
       "####.######.####",
       " ##  ######  ## ",
       " ##          ## "]
RIVAL = ["    ########    ",
         "   ##########   ",
         "    ###..###    ",
         "  ###.#..#.###  ",
         " ##.#.####.#.## ",
         "####..#..#..####",
         "####..####..####",
         "####.######.####",
         " ##  ######  ## ",
         " ##          ## "]


def scaled(art, k):
    """Nearest-neighbour scale to k of the art's height (rows); '#' ink, '.' paint (light), ' ' clear."""
    h0, w0 = len(art), len(art[0])
    h = max(2, round(h0 * k)); w = max(3, round(w0 * k))
    return [[art[min(h0 - 1, int(j * h0 / h))][min(w0 - 1, int(i * w0 / w))] for i in range(w)] for j in range(h)]


# depth slots: (bottom row, scale). The bottom row is where the car's wheels sit on the road.
SLOTS = [(18, 0.25), (20, 0.32), (23, 0.42), (27, 0.55), (32, 0.72), (39, 0.95), (47, 1.25)]
SLOT_ART = [scaled(RIVAL, k) for _, k in SLOTS]
PLAYER = scaled(CAR, 1.4)                   # 22 x 14, wheels on row 55
PLAYER_ROW = 55


def blit(px, art, x0, ybot):
    h = len(art)
    for j, row in enumerate(art):
        y = ybot - (h - 1) + j
        if not 0 <= y < 56: continue
        for i, ch in enumerate(row):
            x = x0 + i
            if ch != " " and 0 <= x < VIEW: px[y][x] = 1 if ch == "#" else 0


def slot_of(d):
    """Distance ahead (track units) -> slot index, or None when out of range."""
    if d <= 0 or d > DMAX: return None
    # the slot whose depth matches: row y has depth 1/t; d units ahead sits at depth 1 + d * DSCALE
    z = 1 + d * DSCALE
    y = HOR + (ROAD1 - HOR) / z
    return min(range(len(SLOTS)), key=lambda k: abs(SLOTS[k][0] - y))


DMAX, DSCALE = 30.0, 1.2


# ------------------------------------------------------------------ the panel
FONT = {"0": [7, 5, 5, 5, 7], "1": [2, 6, 2, 2, 7], "2": [7, 1, 7, 4, 7], "3": [7, 1, 3, 1, 7], "4": [5, 5, 7, 1, 1],
        "5": [7, 4, 7, 1, 7], "6": [7, 4, 7, 5, 7], "7": [7, 1, 1, 2, 2], "8": [7, 5, 7, 5, 7], "9": [7, 5, 7, 1, 7],
        "P": [6, 5, 6, 4, 4], "L": [4, 4, 4, 4, 7], "/": [1, 1, 2, 4, 4], " ": [0] * 5,
        "K": [5, 5, 6, 5, 5], "M": [5, 7, 7, 5, 5], "H": [5, 5, 7, 5, 5]}


def draw_panel(px, speed, place, nrace, lap):
    for x in range(VIEW): px[56][x] = 1
    def text(s, x0):
        for c in s:
            for r, bits in enumerate(FONT[c]):
                for k in range(3):
                    if bits >> (2 - k) & 1: px[58 + r][x0 + k] = 1
            x0 += 4
    text(f"{speed:3d}KMH", 3)
    for y in range(57, 63): px[y][32] = 1
    text(f"P{place}/{nrace}", 37)
    for y in range(57, 63): px[y][60] = 1
    text(f"L{lap}/3", 66)


# ------------------------------------------------------------------ one frame
def frame(state):
    """state: camx (-100..100 on the road), curve (-1..1), heading (sky pan), pos (track units),
    steer (-1, 0, 1), rivals [(d ahead, lane -1..1)], speed, place, nrace, lap -> 64 rows of 96."""
    px = [[0] * W for _ in range(H)]
    draw_sky(px, state["heading"] & 255)
    bp = band_params(state["camx"], state["curve"])
    draw_road(px, bp, state["pos"])
    for d, lane in sorted(state["rivals"], key=lambda r: -r[0]):            # far to near
        k = slot_of(d)
        if k is None: continue
        ybot, _ = SLOTS[k]; art = SLOT_ART[k]
        b, r = ybot // 8, ybot % 8
        c = row_centre(b, r, bp)
        x = round(c + lane * halfw(ybot) * 0.5) - len(art[0]) // 2
        blit(px, art, x, ybot)
    blit(px, PLAYER, CX - len(PLAYER[0]) // 2 + state["steer"], PLAYER_ROW)
    draw_panel(px, state["speed"], state["place"], state["nrace"], state["lap"])
    return px


def to_image(px, scale=4):
    from PIL import Image
    im = Image.new("L", (W, H), 255)
    for y in range(H):
        for x in range(W):
            if px[y][x]: im.putpixel((x, y), 0)
    return im.resize((W * scale, H * scale), Image.NEAREST)
