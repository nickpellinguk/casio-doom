"""Mondo Casio: XOR-filled squares turning on the beat (Python model).

At 130 bpm (beat.py's tempo and frame timing: 6 frames a beat at 13 fps), each square snaps round to TURN degrees
on the beat and eases back to square, like beat.py's pump. First one square, then a 2 x 2 grid of them, then 3 x 3,
then 4 x 4, a bar (4 beats) each, all turning together about their own centres. The grid fills the screen's
height (a 64 x 64 square in the middle), and each square is small enough that, turned, it stays in its cell.

Whole numbers throughout, as a native version would draw it: each frame's corners are rounded to pixels, and
the edges are drawn with Bresenham lines.
usage: python3 examples/mondo/squares.py [out.gif]"""
import os, sys, numpy as np
import beat as B

W, H = 96, 64
HERE = os.path.dirname(os.path.abspath(__file__))
TURN = 30                                   # degrees at the top of the beat
GRIDS = [1, 2, 3, 4]                        # squares per side, a bar each
FIT = 0.92                                  # turned square's width as a fraction of its cell
FRAMES = B.BEAT * 4 * len(GRIDS)


def angle(t):
    return TURN * B.heart(t)


def line(img, x0, y0, x1, y1):
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    e = dx + dy
    while True:
        if 0 <= x0 < W and 0 <= y0 < H: img[y0, x0] = 1
        if x0 == x1 and y0 == y1: return
        e2 = 2 * e
        if e2 >= dy: e += dy; x0 += sx
        if e2 <= dx: e += dx; y0 += sy


def poly(p):
    """A filled polygon, 1 inside: XORed together, overlapping fills cancel (an edge-flag filler's look)."""
    from PIL import Image, ImageDraw
    m = Image.new("1", (W, H)); ImageDraw.Draw(m).polygon(p, fill=1)
    return np.array(m, np.uint8)


def frame(t):
    n = GRIDS[(t // (B.BEAT * 4)) % len(GRIDS)]
    cell = H / n
    a = np.radians(angle(t))
    half = FIT * cell / (2 * (np.cos(np.radians(TURN)) + np.sin(np.radians(TURN))))   # half-side
    c, s = np.cos(a), np.sin(a)
    corners = [(round(half * (c * x - s * y)), round(half * (s * x + c * y))) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    img = np.zeros((H, W), np.uint8)
    for i in range(n):
        for j in range(n):
            cx, cy = int((W - H) / 2 + cell * (i + 0.5)), int(cell * (j + 0.5))
            p = [(cx + x, cy + y) for x, y in corners]
            img ^= poly(p)
    return img                                                          # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "squares.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")
