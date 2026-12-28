"""Two live fire techniques for the fx-7000G's 96x64 1-bit LCD, modelled in numpy before any machine code.

bits: full-resolution 1-bit fire, 8 pixels per byte. Each frame every row becomes the row below,
      OR-ed with copies of it shifted one pixel left and right (the flames spread and lick), then
      AND-ed with a random mask (pixels die as they rise). The bottom row is fuel from the random
      generator. Wind biases which shifted copy is used; all of it is byte-wide shifts, ORs and ANDs.
heat: classic heat fire on a 48x32 grid (2x2 pixel cells), heat 0..15. Each cell takes the heat of
      a cell below it, nudged sideways at random (and by the wind), minus a random cooling step; the
      bottom row is fuel. Drawn with a 2x2 Bayer dither (5 tones).
Both play the same script of keys: light it, build up, wind left, wind right, blow it out, relight.

    python3 examples/fire/model.py      # writes bits.gif and heat.gif
"""
import os
import numpy as np
from PIL import Image

W, H, FPS = 96, 64, 12
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)

# (seconds, fuel 0..1, wind -1..1) : what the keys would do, played as a script
SCRIPT = [(1.0, 0.0, 0), (1.5, 0.35, 0), (3.0, 0.9, 0), (3.0, 0.9, -1), (3.0, 0.9, 1),
          (1.5, 0.9, 0), (3.0, 0.0, 0), (1.0, 0.25, 0), (3.0, 0.9, 0)]

def script():
    for secs, fuel, wind in SCRIPT:
        for _ in range(int(secs * FPS)): yield fuel, wind

def keep(p, shape):
    """A random mask with keep probability p, as the native code would build it: AND/OR of random bytes."""
    return rng.random(shape) < p

def clumps(n, fuel, prof, run=6):
    """Fuel as clumps: runs of `run` cells lit or dark together, likelier near the middle (prof)."""
    k = (n + run - 1) // run
    lit = rng.random(k) < fuel * prof[::run][:k] * 1.15
    return np.repeat(lit, run)[:n]

def bits():
    f = np.zeros((H, W), bool); frames = []
    x = np.arange(W); prof = np.clip(1 - np.abs(x - 47.5) / 34, 0, 1)   # hearth: strongest in the middle
    edge = np.clip(1 - np.abs(x - 47.5) / 40, 0, 1)            # per-column survival: flames narrow upward
    bed = clumps(W, 0, prof)
    for t, (fuel, wind) in enumerate(script()):
        if t % 2 == 0: bed = clumps(W, fuel, prof, 4)           # the bed flickers every other frame
        g = np.zeros_like(f)
        g[-1] = bed
        for y in range(H - 1):
            s = f[y + 1]
            l, r = np.roll(s, -1), np.roll(s, 1)                # neighbour copies (one-bit shifts)
            spread = (s & (l | r)) | (l & r)                    # mostly upward; lone pixels fade
            if wind < 0: spread = (spread | l & keep(0.5, W))
            if wind > 0: spread = (spread | r & keep(0.5, W))
            spread = np.roll(spread, -1 if (wind < 0 and t % 2) else 1 if (wind > 0 and t % 2) else 0)
            g[y] = spread & keep(0.89 + 0.06 * edge, W) | s & ~spread & keep(0.03, W)   # rare sparks
        f = g; frames.append(~f)                                # 1 = light pixel (paper), fire is black
    return frames

BAYER = np.array([[0, 2], [3, 1]])
def bits_to_px(h):          # heat 0..15 -> 5 tones by 2x2 Bayer
    lvl = np.clip((h * 5) // 16, 0, 4)
    px = np.zeros((H, W), bool)
    for dy in range(2):
        for dx in range(2): px[dy::2, dx::2] = lvl > BAYER[dy, dx]
    return px

def heat():
    gw, gh = W // 2, H // 2
    h = np.zeros((gh, gw), int); frames = []
    x = np.arange(gw); prof = np.clip(1 - np.abs(x - 23.5) / 17, 0, 1)
    side = (np.abs(x - 23.5) / 24 * 2).astype(int)           # extra cooling toward the sides: 0..1
    bed = clumps(gw, 0, prof, 3)
    for t, (fuel, wind) in enumerate(script()):
        if t % 2 == 0: bed = clumps(gw, fuel, prof, 3)
        h[-1] = np.where(bed, 15, np.maximum(h[-1] - 4, 0))
        for y in range(gh - 1):
            dx = rng.integers(-1, 2, gw) + wind * (rng.random(gw) < 0.6)
            src = h[y + 1, (x - dx) % gw]
            h[y] = np.maximum(src - (rng.random(gw) < 0.45) - (rng.random(gw) < 0.25) * side, 0)
        frames.append(~bits_to_px(h))
    return frames

def save(frames, name):
    ims = [Image.fromarray(np.where(f, 200, 40).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in frames]
    tc = [round(i * 100 / FPS) for i in range(len(ims) + 1)]
    ims[0].save(os.path.join(HERE, name), save_all=True, append_images=ims[1:],
                duration=[10 * (b - a) for a, b in zip(tc, tc[1:])], loop=0)
    print(name, len(ims), "frames")

if __name__ == "__main__":
    save(bits(), "bits.gif"); save(heat(), "heat.gif")
