"""Mondo Casio: a spinning solid cube, orthographic, pump-spinning on the 130 bpm beat (Python model).

A bar of one cube in the middle, turning STEP degrees about one axis on each beat (swung round as the beat
swells, eased to a stop) while its size pumps; then a bar of two cubes side by side, one
turning about its upright axis, the other about its across axis; then a bar of four, one in each corner, turning
about the upright axis, the across axis, the view axis, and the upright axis the other way; then two bars of four
going round the middle on an oval, a step on with each beat's turn, each spinning on its upright axis; then two bars of
four in the corners, all spinning, pumping in size one at a time, clockwise from the top left. Seen orthographically (no perspective) from
a fixed tilt, so the top or side shows too. Faces are solid ink, with a 1 px gap of paper between faces so
the edges read.
usage: python3 examples/mondo/cube.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image, ImageDraw
import beat as B

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 30                                   # px, a side at rest (one cube)
SIZE2 = 22                                  # px, a side at rest (two cubes)
SIZE4 = 14                                  # px, a side at rest (four cubes)
LOW, HIGH = 1.0, 1.25                       # the pump's size range
TILT = (25, 30)                             # view: degrees about x (looking down on it), then y
STEP = 45                                   # degrees a beat turns
EASE = 3                                    # frames each turn takes (eased)
BARS = 7                                    # one cube; two; four; two bars of four orbiting; two of four taking turns
HIGH1 = 1.4                                 # the size a lone pumping cube swells to
TURNS = [(0, 0), (1, 0), (1, 1), (0, 1)]    # who pumps, beat by beat: ul, ur, br, bl
ORBIT = (30, 17)                            # px, the orbit's half-width and half-height
FRAMES = B.BEAT * 4 * BARS
CORNERS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]   # outward winding


def rot(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3); m[i, i] = c; m[i, j] = -s; m[j, i] = s; m[j, j] = c
    return m


VIEW = rot(0, TILT[0]) @ rot(1, TILT[1])


def spin(t):
    """Degrees turned by frame t: STEP a beat, swung round from the top of the beat and eased to a stop."""
    b, f = divmod(t, B.BEAT)
    return STEP * (b + np.sin(0.5 * np.pi * min(1.0, (f + 1) / EASE)))


def orbit(t):
    """The four orbiting cubes' centres: a quarter of the way round each, swinging on with the spin."""
    o = np.radians(spin(t) + 45)
    return [(W / 2 + ORBIT[0] * np.cos(o + k * np.pi / 2), H / 2 + ORBIT[1] * np.sin(o + k * np.pi / 2)) for k in range(4)]


def turns(t):
    """The four corner cubes' centres and sides: only the one whose turn it is this beat pumps."""
    who = TURNS[(t // B.BEAT) % 4]
    out = []
    for j in (0, 1):
        for i in (0, 1):
            k = LOW + (HIGH1 - LOW) * B.heart(t) if (i, j) == who else LOW
            out.append((((1 + 2 * i) * W / 4, (1 + 2 * j) * H / 4), SIZE4 * k))
    return out


def draw(img, cx, cy, side, m):
    """A solid cube: corners turned by m then the view, dropped onto the screen (orthographic, y down)."""
    p = (CORNERS * side / 2) @ (VIEW @ m).T
    xy = [(cx + x, cy - y) for x, y, _ in p]
    out = Image.new("1", (W, H)); d = ImageDraw.Draw(out)
    for f in FACES:
        a, b, c = p[f[0]], p[f[1]], p[f[2]]
        if np.cross(b - a, c - a)[2] <= 0: continue                                    # facing away
        d.polygon([xy[i] for i in f], fill=1, outline=0)
    img |= np.array(out, np.uint8)


def frame(t):
    img = np.zeros((H, W), np.uint8)
    k = LOW + (HIGH - LOW) * B.heart(t)
    a = spin(t)
    if t < B.BEAT * 4:
        draw(img, W / 2, H / 2, SIZE * k, rot(1, a))
    elif t < B.BEAT * 8:
        draw(img, W / 4 + 2, H / 2, SIZE2 * k, rot(1, a))
        draw(img, 3 * W / 4 - 2, H / 2, SIZE2 * k, rot(0, a))
    elif t >= B.BEAT * 20:                                                             # four in turn: one pumps a beat
        for (cx, cy), side in turns(t):
            draw(img, cx, cy, side, rot(1, a))
    elif t >= B.BEAT * 12:                                                             # four going round the middle
        for (cx, cy) in orbit(t):
            draw(img, cx, cy, SIZE4 * k, rot(1, a))
    else:                                                                              # four corners, four ways
        for (cx, cy), m in zip(((W / 4, H / 4), (3 * W / 4, H / 4), (W / 4, 3 * H / 4), (3 * W / 4, 3 * H / 4)),
                               (rot(1, a), rot(0, a), rot(2, a), rot(1, -a))):
            draw(img, cx, cy, SIZE4 * k, m)
    return img                                                                         # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cube.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")
