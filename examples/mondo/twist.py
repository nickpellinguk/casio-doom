"""Mondo Casio: overlapping outline squares twisting in opposite directions on the 130 bpm beat (Python model).

Like squares.py, but the squares overlap their neighbours, and the columns move differently: on each beat the
squares rest as diamonds (turned REST, 45
degrees); the left column snaps round a further TURN (30) degrees anticlockwise and the right column clockwise, easing back as beat.py's
pump does. First two squares side by side, then 2 x 2, then 3 x 3, where the middle column doesn't turn but
pumps in size (to GROW times as big), then 4 x 4, its columns turning anticlockwise, clockwise, anticlockwise,
clockwise. A bar (4 beats) each.

Whole numbers, as a native version would draw it: corners rounded to pixels, lines by Bresenham (squares.py).
usage: python3 examples/mondo/twist.py [out.gif]"""
import os, sys, numpy as np
import beat as B
from squares import line

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
REST = 45                                   # every square rests turned this far (a diamond)
TURN = 30                                   # degrees further at the top of the beat
GROW = 1.3                                  # the middle column's size at the top of the beat
# per stage: columns, rows, spacing between centres across and down (px), side (px): in the grids the columns
# spread to the screen's width and don't overlap; the rows overlap down
STAGES = [(2, 1, 36, 0, 40), (2, 2, 56, 22, 25), (3, 3, 35, 15, 16), (4, 4, 25, 14, 13)]
FRAMES = B.BEAT * 4 * len(STAGES)


def frame(t):
    cols, rows, gx, gy, side = STAGES[(t // (B.BEAT * 4)) % len(STAGES)]
    h = B.heart(t)
    img = np.zeros((H, W), np.uint8)
    for i in range(cols):
        if cols == 3 and i == 1: a, sz = np.radians(REST), side * (1 + (GROW - 1) * h)  # middle: pumps in size
        else:                                                                          # anticlockwise, clockwise, ..
            d = (-1 if i == 0 else 1) if cols == 3 else (-1 if i % 2 == 0 else 1)     # (3 x 3: left anti, right clock)
            a, sz = np.radians(REST + d * TURN * h), side
        c, s, r = np.cos(a), np.sin(a), sz / 2                                        # (y is down: + is clockwise)
        corners = [(round(r * (c * x - s * y)), round(r * (s * x + c * y))) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for j in range(rows):
            cx, cy = int(W / 2 + gx * (i - (cols - 1) / 2)), int(H / 2 + gy * (j - (rows - 1) / 2))
            p = [(cx + x, cy + y) for x, y in corners]
            for k in range(4): line(img, *p[k], *p[(k + 1) % 4])
    return img                                                                         # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "twist.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")
