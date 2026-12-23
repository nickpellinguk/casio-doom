"""Mondo Casio: a face pushed into the back of an elastic checkerboard, on the 130 bpm beat (Python model).

The checkerboard (CELL px squares) is a rubber sheet facing us. A face presses into it from behind: the sheet
takes the face's shape, softened by the rubber (a height map: a domed oval head, a nose, brows and cheeks
standing out, eye sockets and the mouth line sinking back, blurred by SOFT px). We see the sheet a little from below:
where it comes toward us its pattern moves up (SHIFT x the height) and is magnified (a viewer DIST px away). The push grows over the first PUSH bars, and
pumps on each beat (beat.py's pump) by BEAT_PUSH.

Each frame is stored as its difference from the plain checkerboard: the LCD bytes (8 rows of a column) that
change, XOR masks a native player would apply to the fixed board. delta() reports what that costs.
usage: python3 examples/mondo/elastic.py [out.gif]"""
import os, sys, numpy as np
import beat as B

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
CELL = 4                                    # checker square, px
SHIFT = 0.0                                 # seen at an angle: a raised point moves up by this x its height
DIST = 40.0                                 # viewer's distance, px
DEPTH = 22.0                                # how far the face pushes the sheet out at full push, px
BEAT_PUSH = 0.12                            # extra push at the top of each beat
PUSH = 2                                    # bars to push in
BARS = 4
SOFT = 1.8                                  # the rubber's softening, px
CX, CY = 48, 33                             # where the face presses


def face():
    """Height map (0 .. 1) of the face pressing into the sheet."""
    y, x = np.mgrid[0:H, 0:W].astype(float)
    def blob(cx, cy, rx, ry, p=2): return np.clip(1 - (np.abs((x - cx) / rx) ** p + np.abs((y - cy) / ry) ** p), 0, 1)
    h = 0.55 * blob(CX, CY, 17, 23) ** 0.8                                     # the head, domed
    h += 0.75 * blob(CX, CY + 2, 3.5, 9) ** 0.6                                 # nose
    h += 0.35 * (blob(CX - 7, CY - 8, 6.5, 2.5) + blob(CX + 7, CY - 8, 6.5, 2.5))  # brows
    h += 0.25 * (blob(CX - 10, CY + 6, 5, 4) + blob(CX + 10, CY + 6, 5, 4))    # cheeks
    h -= 0.55 * (blob(CX - 7, CY - 3, 4.5, 3.2) + blob(CX + 7, CY - 3, 4.5, 3.2))  # eye sockets
    h += 0.30 * (blob(CX, CY + 12, 7, 1.8) + blob(CX, CY + 15, 6, 1.6))        # lips
    h -= 0.40 * blob(CX, CY + 13.5, 7, 0.9)                                     # the line between them
    h += 0.25 * blob(CX, CY + 19, 7, 3)                                         # chin
    from scipy.ndimage import gaussian_filter
    return np.clip(gaussian_filter(np.clip(h, 0, None), SOFT), 0, None)


HMAP = face()


def push(t):
    p = min(1.0, t / (PUSH * B.BEAT * 4))
    p = p * p * (3 - 2 * p)                                                     # eased
    return p * (1 + BEAT_PUSH * B.heart(t))


def frame(t):
    """1 = ink. For each screen pixel, the sheet point it sees: magnified by DIST / (DIST - height)."""
    from scipy.ndimage import map_coordinates
    hm = DEPTH * push(t) * HMAP
    y, x = np.mgrid[0:H, 0:W].astype(float) + 0.5
    qx, qy = x, y
    for _ in range(4):                                                          # q = centre + (p - centre) (D - h(q)) / D
        h = map_coordinates(hm, [qy - 0.5, qx - 0.5], order=1, mode="nearest")
        f = (DIST - h) / DIST
        qx, qy = W / 2 + (x - W / 2) * f, H / 2 + (y - H / 2) * f + SHIFT * h
    return ((np.floor(qx / CELL) + np.floor(qy / CELL)).astype(int) & 1).astype(np.uint8)


def base():
    return frame(0)


def delta(img):
    """The LCD bytes (band, column) that differ from the plain board."""
    d = img ^ base()
    return int(d.reshape(8, 8, W).any(1).sum())


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "elastic.gif")
    fr = [frame(t) for t in range(BARS * B.BEAT * 4)]
    B.gif(fr, out)
    n = [delta(f) for f in fr]
    print(f"wrote {out}: {len(fr)} frames; changed LCD bytes per frame: max {max(n)}, mean {sum(n) / len(n):.0f} "
          f"(of 768); about {sum(n) * 2 / 1024:.1f} KB as (position, XOR) pairs")
