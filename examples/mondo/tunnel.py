"""Mondo Casio: a square tunnel four layers deep, walls XOR-filled, pumping on the 130 bpm beat (Python model).

Like the trench run's filled panels (examples/trench), but walled on all four sides and seen straight down the
middle. Five square rings, each DEPTH times the size of the one outside it and turned TWIST degrees further
clockwise, bound four layers of wall. Each wall panel (a quad between two rings) is filled, alternate panels
around and along the tunnel, so they make a checker; the fill is XOR, as the edge-flag filler would do it.
On each beat the tunnel's size swells from LOW to HIGH times its rest and eases back (beat.py's pump).
usage: python3 examples/mondo/tunnel.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image, ImageDraw
import beat as B

W, H = B.W, B.H
HERE = os.path.dirname(os.path.abspath(__file__))
OUTER = 120                                 # outer ring's side at rest, px (beyond the screen)
DEPTH = 0.55                                # each ring's size against the one outside it
TWIST = 15                                  # degrees each ring turns further than the one outside it
LAYERS = 4
LOW, HIGH = 1.0, 1.35
FRAMES = B.BEAT * 4 * 2


def rings(t):
    k = LOW + (HIGH - LOW) * B.heart(t)
    out = []
    for j in range(LAYERS + 1):
        a, r = np.radians(TWIST * j), OUTER * k * DEPTH ** j / 2
        c, s = np.cos(a), np.sin(a)
        out.append([(W / 2 + r * (c * x - s * y), H / 2 + r * (s * x + c * y)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return out


def frame(t):
    img = np.zeros((H, W), np.uint8)
    R = rings(t)
    for j in range(LAYERS):
        for side in range(4):
            if (j + side) % 2: continue
            q = [R[j][side], R[j][(side + 1) % 4], R[j + 1][(side + 1) % 4], R[j + 1][side]]
            m = Image.new("1", (W, H)); ImageDraw.Draw(m).polygon(q, fill=1)
            img ^= np.array(m, np.uint8)
    return img                                                                         # 1 = ink


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "tunnel.gif")
    B.gif([frame(t) for t in range(FRAMES)], out)
    print(f"wrote {out}: {FRAMES} frames at {B.FPS:g} fps, {B.BPM} bpm")
