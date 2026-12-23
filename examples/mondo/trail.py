"""Mondo Casio: cubes trailing into the distance, a four-frame loop shown a quarter at a time (Python model).

A corridor of solid cubes in perspective (a ceiling, a floor, and a wall each side), running away to a vanishing point in the middle of the screen. Each
cube turns with its depth, so as the corridor moves towards you every cube twists. Four frames step the cubes a
quarter of their spacing nearer; a fifth step would be the first frame again, so they loop. Only the top left
quarter (48 x 32) of each frame is drawn; the rest is that quarter mirrored left-right and top-bottom.

Which frame shows: for two bars the offset pumps forwards and back with each beat's swell (the cubes surge at
you and fall back), then for two bars it pumps forwards only (a spacing nearer every beat), then for two bars backwards only.
usage: python3 examples/mondo/trail.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image, ImageDraw
import beat as B, cube as CU

W, H = B.W, B.H
QW, QH = W // 2, H // 2
HERE = os.path.dirname(os.path.abspath(__file__))
F = 34                                      # focal length, px
D = 1.5                                     # spacing between layers, along the corridor
Z0 = 2.2                                    # the nearest layer's depth at offset 0
HALF = 0.3                                  # a cube's half side
LAYERS = 13
SPOTS = [(-0.6, -1.3), (-1.5, -1.3), (-2.4, -1.3)]   # cube centres across a layer (top-left quarter): a
                                                      # ceiling row, clear of the mirror lines
SIDES = [(-1.8, 0.0)]                       # wall cubes, on the middle line: they turn about the upright
                                            # axis only, so they mirror top to bottom into whole cubes
SIDE_TURN = 60                              # degrees added to a wall cube's turn (shows two faces)
NEAR = 0.8                                  # nearer than this a layer is off the top (and dropped)
TWIST = 25                                  # degrees a cube turns per unit of depth
BARS = 6                                    # two forwards-and-back, two forwards, two backwards
FRAMES = B.BEAT * 4 * BARS


def quarter(p, sides=True):
    """Frame p (0-3) of the loop: the top-left quarter, 1 = ink (sides: the wall rows too)."""
    img = Image.new("1", (QW, QH)); d = ImageDraw.Draw(img)
    cubes = []
    for k in range(LAYERS):
        z = Z0 + D * (k - p / 4)
        for x, y in SPOTS: cubes.append((z, x, y, 0))
        for x, y in SIDES * sides: cubes.append((z, x, y, 1))
    for z, x, y, side in sorted(cubes, reverse=True):               # far first
        m = CU.rot(1, TWIST * z + SIDE_TURN) if side else CU.rot(2, TWIST * z) @ CU.rot(1, TWIST * z)
        c = CU.CORNERS * HALF @ m.T + (x, y, z)
        if z < NEAR: continue
        xy = [(QW + F * X / Z, QH + F * Y / Z) for X, Y, Z in c]
        seen = {}
        for f in CU.FACES:
            a, b, cc = c[f[0]], c[f[1]], c[f[2]]
            n = np.cross(b - a, cc - a)
            if np.dot(n, a) >= 0: continue                          # facing away from the eye
            d.polygon([xy[i] for i in f], fill=1, outline=0)
            for k in range(4):
                e = tuple(sorted((f[k], f[(k + 1) % 4]))); seen[e] = seen.get(e, 0) + 1
        if side:                                                    # the seam between its faces, drawn last: the turn
            for (i, j), v in seen.items():
                if v == 2: d.line([xy[i], xy[j]], fill=0)
    return np.array(img, np.uint8)


QUARTERS = [quarter(p) for p in range(4)]


def full(q):
    top = np.hstack([q, q[:, ::-1]])
    return np.vstack([top, top[::-1]])


def offset(t):
    """Which of the four frames shows at frame t."""
    if t < B.BEAT * 8: return [0, 1, 2, 3, 2, 1][t % B.BEAT]        # a step at a time forwards, then back to the start
    if t < B.BEAT * 16: return [1, 2, 3, 0, 0, 0][t % B.BEAT]       # a spacing nearer each beat
    return [3, 2, 1, 0, 0, 0][t % B.BEAT]                           # a spacing further each beat


def frame(t):
    return full(QUARTERS[offset(t)])


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "trail.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")
