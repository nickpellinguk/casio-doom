"""Mondo Casio: the word CASIO, solid, in a chunky slanted 1980s face of its own, XOR-filled and beating.

One copy of the word, centred, pumps on the beat at BPM: each beat it swells quickly from LOW to HIGH of the screen's
width and eases back down, then rests. It is filled by XOR: for each edge of each letter outline, every scanline it crosses
has the row inverted from the crossing to the right edge of the screen. The letters' holes come out of that for
free, and it is how the native version would draw it (edge lists, row XORs).
usage: python3 examples/mondo/beat.py [out.gif]"""
import os, sys, numpy as np
from PIL import Image

W, H = 96, 64
HERE = os.path.dirname(os.path.abspath(__file__))
BPM = 130                                   # Blue Monday's tempo
BEAT = 6                                    # frames per beat
FPS = BPM * BEAT / 60                       # 13 fps
LOW, HIGH = 0.50, 0.75                      # the word's width, as a fraction of the screen's
RISE, FALL = 1, 4                           # frames to swell, frames to ease back: a kick drum's punch
SLANT = 0.25                                # italic lean, x per unit of height
TALL = 1.5                                  # letters stretched upright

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
    """0 at rest .. 1 at the top of the beat: a quick swell, an eased fall."""
    p = t % BEAT
    if p < RISE: return np.sin(0.5 * np.pi * p / RISE)
    if p < RISE + FALL: return 0.5 + 0.5 * np.cos(np.pi * (p - RISE) / FALL)
    return 0.0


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
    xs = [x for p in polys for x, _ in p]
    s = W * (LOW + (HIGH - LOW) * heart(t)) / (max(xs) - min(xs))     # px per letter unit
    for poly in polys:
        xor_poly(img, [(W / 2 + s * x, H / 2 + s * y) for x, y in poly])
    return img                                                         # 1 = ink


def gif(frames, path, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ends = [round(100 * (i + 1) / FPS) for i in range(len(ims))]        # GIF delays are in 1/100 s: spread
    dur = [10 * (e - b) for b, e in zip([0] + ends[:-1], ends)]         # the rounding so the tempo stays exact
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=dur, loop=0)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "beat.gif")
    p = word()
    fr = [frame(t, p) for t in range(BEAT * 4)]                        # a bar: loops seamlessly
    gif(fr, out)
    print(f"wrote {out}: {len(fr)} frames at {FPS:g} fps, {BPM} bpm")
