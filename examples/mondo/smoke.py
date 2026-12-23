"""Mondo Casio: live procedural smoke, blown in from the right of the 96x64 screen. Grey smoke on black.

The byte-exact model of the native player (smokenative.py): every step is one the calculator does directly, on
8- and 16-bit wrapping integers, with shifts, a 16-bit LFSR and small tables. No multiplies, no divides, no floats.

  * A breath every BREATH frames: for its first PUFF frames one blob a frame leaves the mouth, just off the right
    edge, with a leftward push and a random height and climb (three LFSR bytes).
  * A blob is x, y, vx, vy (16-bit, 8.8 fixed point, two's complement) and an age byte (DEAD = free slot).
    Each frame: the push decays by 1/8, the blob rises (more as it ages), its climb decays by 1/16, and from age 8 a
    swirl from a 16-entry wave table (half strength until age 16) bends its path by position and time.
    It dies at age LIFE or once it is well off the left or top edge.
  * Drawing: the screen starts solid black. Each blob lights a disc, column by column: its radius and tone come from
    the age (solid, then 50% checker, then knight's pattern), each column's half-height from HALF.
Live smoke needn't loop: the LFSR makes every breath different.
usage: python3 examples/mondo/smoke.py [out.gif] [frames]"""
import os, sys, numpy as np
from PIL import Image

W, H = 96, 64
NB = 32                     # blob slots
BREATH, PUFF = 40, 10       # a breath every 40 frames, blowing for 10 of them
LIFE = 72
DEAD = 0xFF
MOUTH_X, MOUTH_Y = 98, 44
DRIFT = 60                  # extra leftward drift, /256 px per frame
FPS = 8
RMAX = 7
SEED = 0xACE1
HALF = [[int((r * r - d * d + r) ** 0.5) for d in range(-r, r + 1)] for r in range(RMAX + 1)]   # column half-heights
SW = [0, 50, 92, 120, 127, 120, 92, 50, 0, -50, -92, -120, -127, -120, -92, -50]                 # swirl, /256 px per frame
RAD = [min(RMAX, 1 + a // 10) for a in range(LIFE)]
TONE = [0 if a < 18 else 1 if a < 44 else 2 for a in range(LIFE)]

Y, X = np.mgrid[:H, :W]
TONES = [np.ones((H, W), bool), (X + Y) % 2 == 0, (X + 2 * Y) % 5 == 0]   # solid, checker, knight's pattern


def s8(v): return v - 256 if v & 0x80 else v
def s16(v): return v - 65536 if v & 0x8000 else v
def asr16(v, n): return (s16(v) >> n) & 0xFFFF


class Smoke:
    def __init__(s):
        s.lfsr = SEED; s.phase = 0; s.t = 0
        s.b = [[0, 0, 0, 0, DEAD] for _ in range(NB)]      # x, y, vx, vy, age

    def rnd(s):                                            # 16-bit Galois LFSR step; the low byte
        c = s.lfsr & 1; s.lfsr >>= 1
        if c: s.lfsr ^= 0xB400
        return s.lfsr & 0xFF

    def step(s):
        if s.phase < PUFF:
            for b in s.b:
                if b[4] == DEAD:
                    r1, r2, r3 = s.rnd(), s.rnd(), s.rnd()
                    b[:] = [MOUTH_X << 8, ((MOUTH_Y - 1 + (r1 >> 7)) << 8 | (r1 << 1) & 0xFF) & 0xFFFF,
                            -(900 + 2 * r2) & 0xFFFF, ((r3 >> 7) - 1) << 8 & 0xFFFF | (r3 << 1) & 0xFF, 0]
                    break
        s.phase = 0 if s.phase == BREATH - 1 else s.phase + 1
        for b in s.b:
            x, y, vx, vy, age = b
            if age == DEAD: continue
            vx = (vx - asr16(vx, 3)) & 0xFFFF
            vy = (vy - 2 - (age >> 2)) & 0xFFFF
            vy = (vy - asr16(vy, 4)) & 0xFFFF
            sx = sy = 0
            if age >= 8:
                sx = SW[((y >> 9) + (s.t >> 2)) & 15]; sy = SW[((x >> 9) + (s.t >> 1) + 4) & 15]
                if age < 16: sx >>= 1; sy >>= 1
            x = (x + vx + sx - DRIFT) & 0xFFFF; y = (y + vy + sy) & 0xFFFF; age += 1
            if age >= LIFE or ((x >> 8) + 8) & 0x80 or ((y >> 8) + 8) & 0x80: age = DEAD
            b[:] = [x, y, vx, vy, age]
        s.t = (s.t + 1) & 0xFF

    def draw(s):
        """1 = ink (black) per pixel."""
        lit = np.zeros((H, W), bool)
        for x, y, _, _, age in s.b:
            if age == DEAD: continue
            cx, cy, r = s8(x >> 8), s8(y >> 8), RAD[age]; pat = TONES[TONE[age]]
            for d in range(-r, r + 1):
                xx = cx + d
                if not 0 <= xx < W: continue
                v = HALF[r][d + r]; y0, y1 = max(0, cy - v), min(H - 1, cy + v)
                if y0 <= y1: lit[y0:y1 + 1, xx] |= pat[y0:y1 + 1, xx]
        return (~lit).astype(np.uint8)


def frames(n, warm=0):
    sm = Smoke(); out = []
    for _ in range(warm): sm.step()
    for _ in range(n): sm.step(); out.append(sm.draw())
    return out


def gif(frs, path, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frs]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0, optimize=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "smoke.gif")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    fr = frames(n, warm=40)
    gif(fr, out)
    print(f"wrote {out}: {n} frames")
