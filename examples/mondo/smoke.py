"""Mondo Casio: procedural smoke, blown in from the right of the 96x64 screen (Python model).
Grey smoke on black: the background is solid ink and the smoke is drawn in unlit pixels.

Puffs leave a mouth at the right edge every few frames, travel left, slow down, rise, swell and fade. Each puff is a
cluster of particles carried by a smooth swirling velocity field (curl of a sum of drifting sine waves, so it has no
divergence and the smoke curls rather than bunching up). Density is splatted at 2x resolution, blurred, and drawn in
1-bit with the demo's tones: knight's pattern of lit dots for thin smoke, 50% checker for medium, solid for the thick core.
The animation loops exactly: the field repeats every PERIOD frames and puffs are born on a fixed rhythm, so each
particle's path depends only on its age and its slot in the rhythm.
usage: python3 examples/mondo/smoke.py [out.gif]"""
import os, sys, numpy as np, cv2
from PIL import Image

W, H = 96, 64
PERIOD = 96                 # frames in the loop
PUFFS = 3                   # breaths per loop, well apart
PER_PUFF = 420              # particles per puff
LIFE = 84                   # frames a particle lives: each breath fades before the next one reaches it
MOUTH = (W + 2.0, 44.0)     # just off the right edge
FPS = 12
rng = np.random.default_rng(7)

# swirl field: stream function psi = sum a_k sin(kx x + ky y + w t + p); velocity = (dpsi/dy, -dpsi/dx)
MODES = [(a, kx, ky, w, p) for a, kx, ky, w, p in zip(
    [6.0, 4.0, 2.6, 1.6], [0.07, 0.11, 0.16, 0.23], [0.09, 0.05, 0.14, 0.19],
    [2 * np.pi / PERIOD * m for m in (1, 2, -1, 3)], rng.uniform(0, 2 * np.pi, 4))]


def swirl(x, y, t):
    u = np.zeros_like(x); v = np.zeros_like(x)
    for a, kx, ky, w, p in MODES:
        c = a * np.cos(kx * x + ky * y + w * t + p)
        u += c * ky; v -= c * kx
    return u, v


# each particle: birth slot, offset inside the puff, its own push and buoyancy
N = PUFFS * PER_PUFF
slot = np.repeat(np.arange(PUFFS), PER_PUFF)
off = rng.normal(0, 1.0, (N, 2)) * [1.2, 0.8]
push = rng.normal(1.0, 0.18, N)
lift = rng.normal(1.0, 0.3, N)


def path():
    """Positions of every particle at every age 0..LIFE-1, given its birth frame: (LIFE, N, 2)."""
    birth = slot * PERIOD / PUFFS
    x = MOUTH[0] + off[:, 0]; y = MOUTH[1] + off[:, 1]
    out = np.zeros((LIFE, N, 2), np.float32)
    for age in range(LIFE):
        out[age, :, 0], out[age, :, 1] = x, y
        jet = 2.6 * push * np.exp(-age / 14.0)                    # the breath: fast, dying away
        u, v = swirl(x, y, birth + age)
        grow = min(1.0, age / 25.0)                               # the swirl takes hold as the jet dies
        spread = 0.10 * grow * np.sqrt(age + 1) / 3                # turbulent diffusion: puffs swell
        x = x - jet + 0.45 * grow * u - 0.10 + spread * off[:, 0] * 0.3
        y = y + 0.45 * grow * v - 0.16 * lift * grow + spread * off[:, 1] * 0.6
    return out


P = path()


BINS = [(0, 20, 1.6), (20, 50, 2.6), (50, 95, 3.8), (95, 10**9, 5.2)]   # (age from, to, blur sigma at 2x)


def density(t, s=2):
    """Smoke density at frame t on a (H*s, W*s) grid; older smoke is blurred wider, so puffs swell and soften."""
    gs = [np.zeros((H * s, W * s), np.float32) for _ in BINS]
    for k in range(-(LIFE // PERIOD) - 1, 1):                     # puffs born in this loop and earlier ones
        age = (t - slot * PERIOD / PUFFS - k * PERIOD).astype(int)
        live = (age >= 0) & (age < LIFE)
        if not live.any(): continue
        a = age[live]; xy = P[a, np.nonzero(live)[0]]
        wgt = np.clip(1 - a / LIFE, 0, 1) ** 0.8
        xi = np.round(xy[:, 0] * s).astype(int); yi = np.round(xy[:, 1] * s).astype(int)
        ok = (xi >= 0) & (xi < W * s) & (yi >= 0) & (yi < H * s)
        for g, (lo, hi, _) in zip(gs, BINS):
            m = ok & (a >= lo) & (a < hi)
            np.add.at(g, (yi[m], xi[m]), wgt[m])
    return sum(cv2.GaussianBlur(g, (0, 0), sg) * (sg / 1.6) ** 2 * 0.55 for g, (_, _, sg) in zip(gs, BINS))


Y, X = np.mgrid[:H, :W]
KNIGHT = (X + 2 * Y) % 5 == 0
CHECK = (X + Y) % 2 == 0


def frame(t, lo=0.16, mid=0.5, hi=1.1):
    d = cv2.resize(density(t), (W, H), interpolation=cv2.INTER_AREA)
    d = d * 2.2                                                   # scale so a fresh puff's core is about 1
    lit = np.select([d > hi, d > mid, d > lo], [True, CHECK, KNIGHT], False)   # smoke is lit pixels
    return ~lit                                                   # ink = black background


def gif(frames, path, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0, optimize=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "smoke.gif")
    fr = [frame(t) for t in range(PERIOD)]
    gif(fr, out)
    print("wrote", out, f"{len(fr)} frames, ink {np.mean(fr):.2f}")
