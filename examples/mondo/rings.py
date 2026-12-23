"""Mondo Casio: six concentric outline squares of increasing size, all pump-rotating clockwise on the 130 bpm beat
(Python model).

The squares share the screen's centre, sides SIDES px. On each beat they all snap round TURN (30) degrees
clockwise and ease back, as beat.py's pump does. The largest is sized so that, turned, it stays on screen.
Whole numbers, as a native version would draw it: corners rounded to pixels, lines by Bresenham (squares.py).
usage: python3 examples/mondo/rings.py [out.gif]"""
import os, sys, numpy as np
import beat as B
from squares import line

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
TURN = 30                                   # degrees clockwise at the top of the beat
SIDES = [8, 15, 22, 29, 36, 43]             # px, smallest to largest
FRAMES = B.BEAT * 4 * 2


def frame(t):
    a = np.radians(TURN * B.heart(t))
    c, s = np.cos(a), np.sin(a)
    img = np.zeros((H, W), np.uint8)
    for side in SIDES:
        r = side / 2
        p = [(W // 2 + round(r * (c * x - s * y)), H // 2 + round(r * (s * x + c * y)))
             for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]                       # y down: + is clockwise
        for k in range(4): line(img, *p[k], *p[(k + 1) % 4])
    return img                                                                         # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rings.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")
