"""Mondo Casio: four XOR-filled squares of increasing size, side by side, then sliding together until nested
(so alternate bands are ink) of increasing size, all pump-rotating clockwise on the 130 bpm beat
(Python model).

The squares share the screen's centre, sides SIDES px. On each beat they all snap round TURN (30) degrees
clockwise and ease back, as beat.py's pump does. The largest is sized so that, turned, it stays on screen.
Whole numbers, as a native version would draw it: corners rounded to pixels, lines by Bresenham (squares.py).
usage: python3 examples/mondo/rings.py [out.gif]"""
import os, sys, numpy as np
import beat as B
from squares import line, poly

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
TURN = 30                                   # degrees clockwise at the top of the beat
SIDES = [10, 21, 32, 43]                    # px, smallest to largest
SPREAD = 0.6                                # scale while side by side (so the four, turned, fit across)
BARS = 3                                    # side by side; moving together; nested
FRAMES = B.BEAT * 4 * BARS


def layout(t):
    """[(side, centre x)] at frame t: a bar side by side (smallest on the left, scaled to fit across the
    screen), a bar easing in to the centre while growing to full size, then a bar nested."""
    bar = B.BEAT * 4
    u = min(1.0, max(0.0, (t - bar) / bar))
    u = u * u * (3 - 2 * u)                                                           # ease in and out
    k = SPREAD + (1 - SPREAD) * u
    ext = [sd * SPREAD * (np.cos(np.radians(TURN)) + np.sin(np.radians(TURN))) / 2 for sd in SIDES]   # half-widths, turned
    gap = (W - 2 * sum(ext)) / (len(SIDES) + 1)
    xs, x = [], gap
    for e in ext: xs.append(x + e); x += 2 * e + gap
    return [(sd * k, W / 2 + (cx - W / 2) * (1 - u)) for sd, cx in zip(SIDES, xs)]


def frame(t):
    a = np.radians(TURN * B.heart(t))
    c, s = np.cos(a), np.sin(a)
    img = np.zeros((H, W), np.uint8)
    for side, cx in layout(t):
        r = side / 2
        p = [(cx + r * (c * x - s * y), H / 2 + r * (s * x + c * y))
             for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]                       # y down: + is clockwise
        img ^= poly(p)
    return img                                                                         # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rings.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")
