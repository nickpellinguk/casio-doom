"""Mondo Casio: the back of a robot hand, in vector outlines, counting 1-2-3-4 on the 130 bpm beat (Python model).

A right hand seen from the back (thumb on the left, tucked in), made of plates: a chamfered palm with a
knuckle line and two bolts, a wrist, and four fingers. On each beat one more finger goes up (index, middle,
ring, little); a raised finger is three jointed segments, a folded one just its knuckle. The whole hand pumps
like beat.py: it snaps up from LOW to HIGH of the screen's height on the beat and eases back.

Whole numbers, as a native version would draw it: corners rounded to pixels, lines by Bresenham (squares.py).
usage: python3 examples/mondo/hand.py [out.gif]"""
import os, sys, numpy as np
import beat as B
from squares import line

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
LOW, HIGH = 0.62, 0.92                      # the hand's height, as a fraction of the screen's
FINGERS = [(-4.5, 8.5), (-1.5, 9.5), (1.5, 8.5), (4.5, 6.5)]       # index .. little: centre x, raised length
FW = 1.3                                    # half a finger's width
TOP, BOTTOM = -10.0, 13.0                   # the hand's extent in its units (y down; the palm's top is 0)


def shapes(n):
    """Closed outlines (lists of points, hand units) with n fingers raised; then lone segments."""
    polys = [[(-5, 0), (5, 0), (6, 1), (6, 9), (4, 11), (-4, 11), (-6, 9), (-6, 1)],      # palm
             [(-3.5, 11), (3.5, 11), (3.5, 13), (-3.5, 13)],                              # wrist
             [(-6, 9), (-8, 7.5), (-8, 4), (-6, 3)],                                      # thumb, tucked at the side
             [(-4, 3), (-3, 3), (-3, 4), (-4, 4)], [(3, 3), (4, 3), (4, 4), (3, 4)]]      # bolts
    segs = [((-5, 1.5), (5, 1.5)), ((-2, 12), (2, 12))]                                   # knuckle line, wrist band
    for k, (cx, ln) in enumerate(FINGERS):
        if k < n:
            polys.append([(cx - FW, 0), (cx - FW, -ln + 0.8), (cx - FW + 0.8, -ln), (cx + FW - 0.8, -ln),
                          (cx + FW, -ln + 0.8), (cx + FW, 0)])
            for f in (0.36, 0.7): segs.append(((cx - FW, -ln * f), (cx + FW, -ln * f)))  # joints
        else:
            polys.append([(cx - FW, 0), (cx - FW, -1), (cx - FW + 0.6, -1.6), (cx + FW - 0.6, -1.6),
                          (cx + FW, -1), (cx + FW, 0)])                                    # folded: the knuckle
    return polys, segs


def count(t):
    return (t // B.BEAT) % 4 + 1


def frame(t):
    s = H * (LOW + (HIGH - LOW) * B.heart(t)) / (BOTTOM - TOP)                            # px per hand unit
    cy = H / 2 - s * (TOP + BOTTOM) / 2
    P = lambda x, y: (int(round(W / 2 + s * x)), int(round(cy + s * y)))
    polys, segs = shapes(count(t))
    img = np.zeros((H, W), np.uint8)
    for p in polys:
        q = [P(*v) for v in p]
        for k in range(len(q)): line(img, *q[k], *q[(k + 1) % len(q)])
    for a, b in segs: line(img, *P(*a), *P(*b))
    return img                                                                          # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "hand.gif")
    fr = [frame(t) for t in range(B.BEAT * 4)]
    B.gif(fr, out)
    print(f"wrote {out}: {len(fr)} frames at {B.FPS:g} fps, {B.BPM} bpm")
