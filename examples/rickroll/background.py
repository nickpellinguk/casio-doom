#!/usr/bin/env python3
"""Background layer for a static shot, traced by hand from its frames (working pixels, 384 x 256):
  stone    50% checker (everything that isn't glass)
  glass    white: lancet windows and the round tracery openings above them
  leading  dotted lines in the glass: Bresenham, setting every other pixel
    python3 examples/rickroll/background.py SHOT  -> out/shots/sNN-bg.png, sNN-bg.npy (bool, True = black)
"""
import os, sys
import numpy as np, cv2

W, H, K = 96, 64, 4
yy, xx = np.indices((H, W))
CHECK = (xx + yy) % 2 == 0
STONE = {"50%": CHECK, "knight": (xx + 2 * yy) % 5 == 0}


def lancet(x0, x1, spring, apex_y, slant=0.0, bottom=256, steps=12):
    """Pointed arch: sides x0..x1 from the bottom up to `spring`, two arcs meeting at (centre, apex_y).
    `slant` shears the whole window (x += slant * (y - spring)), for the leaning piers."""
    cx, hw, h = (x0 + x1) / 2, (x1 - x0) / 2, spring - apex_y
    r = (hw * hw + h * h) / (2 * hw)                   # each arc's centre is on the springing line
    left = [(x0 + r - r * np.cos(a), spring - r * np.sin(a)) for a in np.linspace(0, np.arcsin(h / r), steps)]
    right = [(2 * cx - x, y) for x, y in reversed(left)]
    pts = [(x0, bottom)] + left + right[1:] + [(x1, bottom)]
    return np.array([(x + slant * (y - spring), y) for x, y in pts])


def side_at(poly, y):
    """Left and right x of a window polygon at height y (for clipping the leading)."""
    xs = []
    for (xa, ya), (xb, yb) in zip(poly, np.roll(poly, -1, 0)):
        if (ya - y) * (yb - y) <= 0 and ya != yb: xs.append(xa + (y - ya) * (xb - xa) / (yb - ya))
    return (min(xs), max(xs)) if len(xs) >= 2 else None


def dotted(img, p0, p1, phase=0):
    """Bresenham from p0 to p1, setting every other pixel."""
    x0, y0 = p0; x1, y1 = p1; dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1); err = dx + dy; k = phase
    while True:
        if k % 2 == 0 and 0 <= x0 < W and 0 <= y0 < H: img[y0, x0] = True
        if x0 == x1 and y0 == y1: break
        e2 = 2 * err
        if e2 >= dy: err += dy; x0 += sx
        if e2 <= dx: err += dx; y0 += sy
        k += 1


S = -0.1                                            # pier lean (dx per dy) in shot 1
SHOTS = {
    1: dict(
        windows=[np.array([(0, 0), (46, 0), (46 + S * 256, 256), (0, 256)]),     # far left, cut by the frame
                 lancet(62, 128, 92, 40, S), lancet(187, 253, 92, 40, S),         # middle one: the pattern repeated
                 lancet(312, 364, 92, 46, S)],                                    # behind Rick at the same pitch
        roses=[(80, 30, 8), (138, 36, 8), (263, 36, 8), (352, 30, 8)],            # (x, y, r) tracery openings
        rows=range(32, 256, 32),                                                  # horizontal leading, every other bar
        cols=[(0, (-2, 30)), (1, (79, 111)), (2, (204, 236)), (3, (338,))],       # (window, x at the springing line)
        spring=92),
    2: dict(plate=dict(sig=12, off=3, stone="50%")),
    5: dict(plate=dict(sig=20, off=8, stone="50%")),
    7: dict(plate=dict(sig=20, off=8, stone="50%")),
    8: dict(tone=dict(dark=0.30, light=0.55)),                                                # brick wall, lit arch
    6: dict(plate=dict(sig=20, off=8, stone="50%")),                                           # irregular tracery screen
}

SHOTS[11] = SHOTS[1]
SHOTS[6] = SHOTS[1]                                 # the same window: reuse shot 1's traced background exactly


def from_plate(n, sig=12, off=3, stone="50%"):
    """Openings in irregular stone tracery, from the shot's clean plate: lighter than their surroundings
    at scale `sig`. Stone becomes a 50% checker, openings white."""
    p = np.load("out/layers/layers.npz")[f"plate{n}"]; g = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY).astype(np.float32)
    loc = cv2.GaussianBlur(g - cv2.GaussianBlur(g, (0, 0), sig), (0, 0), 2)
    op = cv2.resize((loc > off).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    return STONE[stone] & ~op, op


def from_tone(n, dark=0.30, light=0.55, frame=None):
    """Plain walls by tone (from the frame, else the clean plate): dark -> 50% checker, middle -> knight, light -> white."""
    p = frame if frame is not None else np.load("out/layers/layers.npz")[f"plate{n}"]
    g = cv2.resize(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (W, H), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1)
    return np.where(g < dark, CHECK, np.where(g < light, STONE["knight"], False)), g >= light


BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16


def from_bricks(f2, mortar=0.015, gamma=1.0):
    """Shot 8's wall, from the 2x frame. Blue brick -> 50% checker with the mortar lines white (found at 2x as
    thin lines lighter than the bricks); the warm lit arch and pillar -> static ordered dither by brightness."""
    f2 = np.asarray(f2); g = cv2.cvtColor(f2, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    hsv = cv2.cvtColor(cv2.GaussianBlur(f2, (0, 0), 3), cv2.COLOR_RGB2HSV)
    brick = (hsv[..., 0] > 90) & (hsv[..., 0] < 135) & (cv2.GaussianBlur(g, (0, 0), 3) < 0.36)                  # blue wall
    brick = cv2.morphologyEx(brick.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    th = cv2.morphologyEx(cv2.GaussianBlur(g, (0, 0), 1), cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    mo = cv2.morphologyEx((th > mortar).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))   # courses run across
    lines = cv2.resize((mo.astype(bool) & (brick > 0)).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.15
    br = cv2.resize(brick.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    lum = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA) ** gamma
    dith = lum < np.tile(BAYER, (H // 4, W // 4))                                  # True = black
    return np.where(br, CHECK & ~lines, dith), ~br


def wall9(plate, hole, floor_y=392, mortar=0.05, w=None):
    """Shot 9's arcade, one static image from the clean 2x plate: blue brick -> 50% checker with white mortar
    courses; deep arch shadow -> black; warm lit doorways -> knight; pale jambs -> white; floor -> knight.
    Where Rick never moves out of the way (hole) the brick carries on, with courses copied along each row."""
    f = np.asarray(plate); g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    hsv = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 3), cv2.COLOR_RGB2HSV); h, sat = hsv[..., 0], hsv[..., 1]
    gb = cv2.GaussianBlur(g, (0, 0), 3)
    warm = (h < 30) & (sat > 80) & (gb > 0.25)
    dark = gb < 0.12
    pale = (gb > 0.36) & (sat < 125) & ~warm                       # jambs: light and greyer than the lit brick
    brick = ~warm & ~dark & ~pale
    yy2 = np.arange(f.shape[0])[:, None]; floor = (yy2 >= floor_y) & ~pale
    th = cv2.morphologyEx(cv2.GaussianBlur(g, (0, 0), 1), cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    mo = cv2.morphologyEx((th > mortar).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 9), np.uint8)).astype(bool)
    w = w or W; yy_, xx_ = np.indices((H, w)); CHECK = (xx_ + yy_) % 2 == 0; KN = (xx_ + 2 * yy_) % 5 == 0
    lo = lambda k, t=0.5: cv2.resize(k.astype(np.float32), (w, H), interpolation=cv2.INTER_AREA) > t
    holeL = lo(hole, 0.2); floorL = lo(floor); brickL = lo(brick & ~floor) & ~floorL
    lines = lo(mo & brick & ~floor & ~hole, 0.15)
    rows = lines.sum(1) > 0.25 * np.maximum(1, (brickL & ~holeL).sum(1) / 2)
    out = np.zeros((H, w), bool)
    out[brickL] = (CHECK & ~lines)[brickL]
    out[lo(dark & ~floor)] = True
    out[lo(warm & ~floor)] = KN[lo(warm & ~floor)]
    out[floorL] = KN[floorL]
    hw = holeL & ~floorL; out[hw] = (CHECK & ~rows[:, None])[hw]
    out[lo(pale)] = False
    return out


def layer(n):
    G = SHOTS[n]
    if "plate" in G: return from_plate(n, **G["plate"])
    if "tone" in G: return from_tone(n, **G["tone"])
    glass = np.zeros((H, W), np.uint8)
    for w in G["windows"]: cv2.fillPoly(glass, [np.round(w / K).astype(np.int32)], 1)
    for x, y, r in G["roses"]:                      # centred on a black checker square, so all read the same size
        cx, cy = round(x / K), round(y / K)
        if (cx + cy) % 2: cx += 1 if x / K > cx else -1
        cv2.circle(glass, (cx, cy), max(1, round(r / K)), 1, -1)
    glass = glass > 0
    lead = np.zeros((H, W), bool)
    for w in G["windows"]:
        for y in G["rows"]:
            s = side_at(w, y)
            if s: dotted(lead, (int(np.ceil(s[0] / K)) + 1, round(y / K)), (int(s[1] // K) - 1, round(y / K)))
    for wi, xs in G["cols"]:                        # verticals run from the arch down; clipped to the glass below
        w = G["windows"][wi].astype(np.float32)
        for x in xs:
            at = lambda y: (x + S * (y - G["spring"]), y)
            inside = [y for y in range(0, 257, 2) if cv2.pointPolygonTest(w, at(y), True) >= K]
            if not inside: continue
            y0 = min(inside)
            dotted(lead, (round(at(y0)[0] / K), round(y0 / K)), (round(at(256)[0] / K), H - 1))
    return (CHECK & ~glass) | (lead & glass), glass


if __name__ == "__main__":
    n = int(sys.argv[1])
    bg, glass = layer(n)
    np.save(f"out/shots/s{n:02d}-bg.npy", bg)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import layers as LY
    from PIL import Image
    fr = LY.load("out/src/rick30.mp4", 12.5); shot = LY.cuts(fr); f0 = fr[np.flatnonzero(shot == n)[0]].copy()
    big = cv2.resize(glass.astype(np.uint8), (384, 256), interpolation=cv2.INTER_NEAREST) > 0
    edge = big ^ cv2.erode(big.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); f0[edge] = (255, 0, 0)
    row = [Image.fromarray(f0).resize((288, 192)), Image.fromarray(np.where(bg, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST)]
    T = Image.new("RGB", (2 * 294, 192), (70, 70, 70)); [T.paste(r, (k * 294, 0)) for k, r in enumerate(row)]
    T.save(f"out/shots/s{n:02d}-bg.png"); print("wrote", f"out/shots/s{n:02d}-bg.png")
