"""Mondo Casio: live procedural smoke, blown in from the right of the 96x64 screen. Grey smoke on black.

Python model of what the calculator draws each frame, using only what it can afford: whole numbers, shifts, a
16-bit LFSR, and two small tables (HALF: disc row half-widths; SWIRL: a 16-entry signed wave). No floats, no blur.

  * Every BREATH frames a breath starts: for its first PUFF frames one blob a frame leaves the mouth (just off the
    right edge) with a fast leftward push and a little random spread.
  * A blob is x, y (8.8 fixed point), vx, vy (signed, /256 px per frame) and age. Each frame the push decays by 1/8,
    the blob rises slowly, and SWIRL adds a sideways wobble that depends on its position and the frame, so the
    breath curls. Blobs die at age LIFE; at most NB are alive (a fixed table on the calculator).
  * Drawing: the screen starts solid black (ink). Each blob lights a disc whose radius grows with age and whose tone
    thins with age: solid while young, then 50% checker, then knight's pattern. Discs are ORed together, so
    overlapping blobs build up a dense core and the edges stay thin.
Live smoke needn't loop: the LFSR makes every breath different.
usage: python3 examples/mondo/smoke.py [out.gif] [frames]"""
import os, sys, numpy as np
from PIL import Image

W, H = 96, 64
NB = 32                     # blob table size
BREATH, PUFF = 40, 10       # a breath every 40 frames, blowing for 10 of them
LIFE = 72
MOUTH_X, MOUTH_Y = 98, 44
FPS = 12
RMAX = 7
# HALF[r] = half-widths of a disc of radius r, row by row from -r to r (the calculator keeps one table of these rows)
HALF = {r: [int((r * r - dy * dy + r) ** 0.5) for dy in range(-r, r + 1)] for r in range(RMAX + 1)}
SWIRL = [0, 25, 46, 60, 64, 60, 46, 25, 0, -25, -46, -60, -64, -60, -46, -25]   # signed wave, /256 px per frame
TABLE_BYTES = sum(len(v) for v in HALF.values()) + len(SWIRL)

Y, X = np.mgrid[:H, :W]
TONES = [np.ones((H, W), bool), (X + Y) % 2 == 0, (X + 2 * Y) % 5 == 0]   # solid, checker, knight


class LFSR:
    def __init__(s, v=0xACE1): s.v = v
    def __call__(s, bits=8):                         # 16-bit Galois LFSR, low bits out
        lsb = s.v & 1; s.v >>= 1
        if lsb: s.v ^= 0xB400
        return s.v & ((1 << bits) - 1)


def radius(age): return min(RMAX, 1 + age // 10)
def tone(age): return 0 if age < 18 else 1 if age < 44 else 2


class Smoke:
    def __init__(s, seed=0xACE1):
        s.r = LFSR(seed); s.t = 0
        s.b = [None] * NB                            # each: [x, y, vx, vy, age]

    def step(s):
        if s.t % BREATH < PUFF:                      # blow
            for i in range(NB):
                if s.b[i] is None:
                    s.b[i] = [MOUTH_X << 8, (MOUTH_Y << 8) + (s.r(8) - 128) * 2,
                              -(900 + s.r(8) * 2), (s.r(8) - 128) * 2, 0]
                    break
        for i, b in enumerate(s.b):
            if b is None: continue
            x, y, vx, vy, age = b
            vx -= vx >> 3                            # the push dies away
            vy -= 2 + (age >> 2)                     # warm smoke rises, faster as it thins
            vy -= vy >> 4
            k = min(age >> 2, 4)                     # the swirl takes hold as it ages
            sx = SWIRL[((y >> 9) + (s.t >> 2)) & 15] * k >> 1
            sy = SWIRL[((x >> 9) + (s.t >> 1) + 4) & 15] * k >> 1
            x += vx + sx - 60; y += vy + sy; age += 1
            s.b[i] = None if age >= LIFE or x < -(RMAX << 8) or y < -(RMAX << 8) else [x, y, vx, vy, age]
        s.t += 1

    def draw(s):
        lit = np.zeros((H, W), bool)
        for b in s.b:
            if b is None: continue
            cx, cy, r = b[0] >> 8, b[1] >> 8, radius(b[4]); pat = TONES[tone(b[4])]
            for dy, h in zip(range(-r, r + 1), HALF[r]):
                yy = cy + dy
                if 0 <= yy < H:
                    x0, x1 = max(0, cx - h), min(W, cx + h + 1)
                    if x0 < x1: lit[yy, x0:x1] |= pat[yy, x0:x1]
        return ~lit                                  # ink: black background


def gif(frames, path, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0, optimize=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "smoke.gif")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    sm = Smoke(); fr = []; most = 0
    for _ in range(40): sm.step()                    # start with smoke already on screen
    for _ in range(n):
        sm.step(); fr.append(sm.draw()); most = max(most, sum(b is not None for b in sm.b))
    gif(fr, out)
    print(f"wrote {out}: {n} frames, most blobs alive {most}/{NB}, tables {TABLE_BYTES} bytes")
