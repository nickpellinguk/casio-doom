"""Mondo Casio: the word CASIO, solid, in a chunky slanted 1980s face of its own, XOR-filled and beating.

Several copies of the word, nested and scaled about the centre, flow outwards like a tunnel (each grows from
nothing to well past the screen's edges over FLOW frames, inverting the screen as it passes), and the whole lot bumps with a heartbeat: a strong beat, a weaker one
just after, then rest. Every copy is filled by XOR: for each edge of each letter outline, every scanline it crosses
has the row inverted from the crossing to the right edge of the screen. Overlaps of copies and the letters' holes
come out of that for free, and it is how the native version would draw it (edge lists, row XORs).
usage: python3 examples/mondo/beat.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image

W, H = 96, 64
HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 12
BEAT = 24                                   # frames per heartbeat (60 bpm at 12 fps)
FLOW = 48                                   # frames for a copy to grow from nothing to full size
COPIES = 3                                  # copies on screen at once
SLANT = 0.25                                # italic lean, x per unit of height
FULL = 6.0                                  # screen px per letter unit at full size (well past the screen)
TALL = 1.5                                  # letters stretched upright
MIN = 0.5                                   # copies smaller than this (px per unit) aren't drawn

# Letters on a 8 x 10 grid (I is 3 wide), y down; each a list of closed outlines (holes come out by XOR).
GLYPHS = {
    "C": [[(2, 0), (8, 0), (8, 3), (3, 3), (3, 7), (8, 7), (8, 10), (2, 10), (0, 8), (0, 2)]],
    "A": [[(2, 0), (6, 0), (8, 2), (8, 10), (5, 10), (5, 7), (3, 7), (3, 10), (0, 10), (0, 2)],
          [(3, 3), (5, 3), (5, 5), (3, 5)]],
    "S": [[(2, 0), (8, 0), (8, 3), (3, 3), (3, 4), (6, 4), (8, 6), (8, 8), (6, 10), (0, 10), (0, 7), (5, 7),
           (5, 6), (2, 6), (0, 4), (0, 2)]],
    "I": [[(0, 0), (3, 0), (3, 10), (0, 10)]],
    "O": [[(2, 0), (6, 0), (8, 2), (8, 8), (6, 10), (2, 10), (0, 8), (0, 2)],
          [(3, 3), (5, 3), (5, 7), (3, 7)]],
}
WIDTH = {"I": 3}
GAP = 1


def word(text="CASIO"):
    """The word's outlines in letter units, centred on (0, 0), slanted."""
    out, x = [], 0
    for ch in text:
        for poly in GLYPHS[ch]: out.append([(x + px, py) for px, py in poly])
        x += WIDTH.get(ch, 8) + GAP
    w = x - GAP
    return [[(px - w / 2 + SLANT * (5 - py), TALL * (py - 5)) for px, py in poly] for poly in out]


def heart(t):
    """Beat factor: a strong bump, a weaker one 6 frames later, then rest."""
    p = t % BEAT
    bump = lambda c, a, wdt: a * np.exp(-0.5 * ((p - c) / wdt) ** 2)
    return 1 + bump(2, 0.22, 1.3) + bump(8, 0.12, 1.5)


def xor_poly(img, pts):
    """Edge-flag XOR fill: for each edge, each scanline centre it crosses inverts the row from there rightwards."""
    n = len(pts)
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
        if y0 == y1: continue
        if y0 > y1: x0, y0, x1, y1 = x1, y1, x0, y0
        for y in range(max(0, int(np.ceil(y0 - 0.5))), min(H, int(np.ceil(y1 - 0.5)))):
            x = x0 + (y + 0.5 - y0) * (x1 - x0) / (y1 - y0)
            img[y, max(0, min(W, int(np.ceil(x - 0.5)))):] ^= 1


def frame(t, polys):
    img = np.zeros((H, W), np.uint8)
    b = heart(t)
    for k in range(COPIES):
        s = FULL * b * (((t + k * FLOW / COPIES) % FLOW) / FLOW) ** 2  # this copy's size (accelerating)
        if s < MIN: continue
        for poly in polys:
            xor_poly(img, [(W / 2 + s * x, H / 2 + s * y) for x, y in poly])
    return img                                                         # 1 = ink


def gif(frames, path, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=round(1000 / FPS), loop=0)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "beat.gif")
    p = word()
    fr = [frame(t, p) for t in range(FLOW)]                            # FLOW is 2 beats: loops seamlessly
    gif(fr, out)
    print(f"wrote {out}: {len(fr)} frames at {FPS} fps")
