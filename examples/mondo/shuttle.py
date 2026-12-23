"""Mondo Casio: a wireframe space shuttle orbiter, turning slowly and pumping in size to the 130 bpm beat (Python model).

A simple 3D model (x forward, y to the left wing, z up): nose, two fuselage sections joined lengthways, a
double-delta wing each side, the tail fin and three engine bells. It yaws round once every SPIN beats, seen from
TILT degrees above, in perspective; on each beat it swells from LOW to HIGH and eases back (beat.py's pump).

Whole numbers on screen, as a native version would draw it: points projected and rounded to pixels, edges by
Bresenham (squares.py).
usage: python3 examples/mondo/shuttle.py [out.gif]"""
import os, sys, numpy as np
import beat as B
from squares import line

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
SPIN = 16                                   # beats per turn
TILT = 35                                   # degrees we look down from
LOW, HIGH = 0.62, 0.86                      # size: px per unit, as a fraction of FIT
FIT = 2.2                                   # px per model unit at 1.0
DROP = 10                                   # px below the screen's middle
DIST = 70                                   # viewer's distance, model units (perspective)


def model():
    """(points, edges)."""
    P, E = [], []
    def pt(x, y, z): P.append((x, y, z)); return len(P) - 1
    def loop(ix): E.extend((ix[k], ix[(k + 1) % len(ix)]) for k in range(len(ix)))
    nose = pt(16, 0, 0)
    secs = []
    for x, w, top, bot in ((11, 2.2, 2.2, -1.6), (-13, 3.0, 2.8, -1.6)):                # fuselage sections
        s = [pt(x, w, top), pt(x, -w, top), pt(x, -w, bot), pt(x, w, bot)]; loop(s); secs.append(s)
    for k in range(4): E.append((nose, secs[0][k])); E.append((secs[0][k], secs[1][k]))
    for sd in (1, -1):                                                                  # double-delta wings
        w = [pt(8, 2.6 * sd, -1.6), pt(0, 5 * sd, -1.6), pt(-10, 11 * sd, -1.6), pt(-13, 11 * sd, -1.6),
             pt(-13, 3 * sd, -1.6)]
        E.extend((w[k], w[k + 1]) for k in range(4))
    f = [pt(-6, 0, 2.8), pt(-13, 0, 10), pt(-15.5, 0, 10), pt(-14.5, 0, 2.8)]          # tail fin
    E.extend((f[k], f[k + 1]) for k in range(3))
    E.append((pt(9.5, 2.2, 2.2), pt(9.5, -2.2, 2.2)))                                  # cockpit window line
    for y, z in ((0, 1.6), (1.5, -0.4), (-1.5, -0.4)):                                  # engine bells
        b = [pt(-13, y + 0.8, z), pt(-15.5, y + 1.2, z), pt(-15.5, y - 1.2, z), pt(-13, y - 0.8, z)]
        E.extend((b[k], b[k + 1]) for k in range(3))
    return np.array(P, float), E


PTS, EDGES = model()


def frame(t):
    a = 2 * np.pi * t / (B.BEAT * SPIN); ti = np.radians(TILT)
    x, y, z = PTS.T
    x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)                # yaw
    # the viewer is out along +x, raised TILT degrees: screen across is -y, up is z tilted back
    sx = -y                                                                             # across
    sz = z * np.cos(ti) - x * np.sin(ti)                                                # up on screen
    d = DIST + x * np.cos(ti) + z * np.sin(ti)                                          # away from the viewer
    k = FIT * (LOW + (HIGH - LOW) * B.heart(t)) * DIST / d
    q = [(int(round(W / 2 + k[i] * sx[i])), int(round(H / 2 + DROP - k[i] * sz[i]))) for i in range(len(sx))]
    img = np.zeros((H, W), np.uint8)
    for i, j in EDGES: line(img, *q[i], *q[j])
    return img                                                                          # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "shuttle.gif")
    fr = [frame(t) for t in range(B.BEAT * SPIN)]
    B.gif(fr, out)
    print(f"wrote {out}: {len(fr)} frames at {B.FPS:g} fps, {B.BPM} bpm")
