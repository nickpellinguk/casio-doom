"""A solid glass right hand, palm to the camera, closing from open to a fist.

The hand is a signed distance field: a rounded-box palm and a wrist, four
fingers of three tapered capsules each and a three-bone thumb. Joints within a
digit blend smoothly into each other and into the palm; neighbouring fingers
do not blend, so they keep the creases between them. Rays are marched in numpy:
into the glass (bent by Snell's law), through it, out again (bent back, or
black on total internal reflection), possibly through another finger, and on
to a checkered wall behind. Grazing hits are drawn black, outlining the hand.

render(c) with c from 0 (open) to 1 (fist) -> 63 x 96 array, 1 = white.
"""
import math
import numpy as np

IOR = 1.5
WALLZ, CHECK = 7.0, 4.5          # checkered wall behind the hand
STRIPES = False                  # horizontal stripes instead of checks
EYE = np.array([1.0, 8.8, -29.0])
TARGET = np.array([0.0, 8.6, 0.0])
FOV = 46.0
RIM = .30                          # |cos| below this at a hit: black outline
EPS = 2e-3
ROLL = math.radians(-30)           # the hand leans over (fingers towards +x), to fill the wide screen
PIVOT = np.array([0.0, 6.0, 0.0])

# fingers: knuckle x, knuckle y, length of the three bones, radius at the knuckle, open spread
FINGERS = [(2.75, 8.2, (4.3, 2.6, 2.1), .90, .14),     # index (thumb side is +x)
           (0.90, 8.6, (4.8, 3.0, 2.2), .92, .03),     # middle
           (-0.95, 8.3, (4.4, 2.8, 2.1), .87, -.08),   # ring
           (-2.75, 7.6, (3.4, 2.2, 1.9), .80, -.20)]   # little
CURL = (math.radians(88), math.radians(105), math.radians(70))     # fist flexion at each joint


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def capsule(p, a, b, ra, rb):
    """Tapered capsule from a (radius ra) to b (radius rb); a close bound, fine for marching."""
    ab = b - a; ap = p - a
    t = np.clip(ap @ ab / (ab @ ab), 0, 1)
    d = np.linalg.norm(ap - t[:, None] * ab, axis=1)
    return d - (ra + (rb - ra) * t)


def rbox(p, c, h, r):
    q = np.abs(p - c) - h
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - r


def ease(c):
    return c * c * (3 - 2 * c)


def bones(c):
    """[(a, b, ra, rb, digit)] for curl c in [0, 1]."""
    out = []
    for kx, ky, ls, r0, spread in FINGERS:
        p = np.array([kx, ky, -.15]); A = 0.0
        s = spread * (1 - c)                                    # fingers draw together as they close
        for j, L in enumerate(ls):
            A += CURL[j] * ease(min(1, max(0, c * 1.25 - .12 * j)))   # the knuckle leads, the tip follows
            d = np.array([math.sin(s), math.cos(s) * math.cos(A), -math.cos(s) * math.sin(A)])
            q = p + L * d
            out.append((p, q, r0 * (1 - .1 * j), r0 * (.9 - .1 * j), kx)); p = q
    # thumb: metacarpal from the heel of the hand, then two bones; open: out to the side,
    # fist: across the front of the curled fingers
    e = ease(c)
    def lerp(u, v): w = (1 - e) * np.array(u) + e * np.array(v); return w / np.linalg.norm(w)
    p = np.array([2.3, 2.6, -.5])
    for L, r, do, df in ((4.2, 1.35, (.75, .62, -.25), (.30, .80, -.52)),
                         (3.0, 1.0, (.80, .58, -.15), (-.55, .55, -.62)),
                         (2.5, .9, (.70, .70, -.10), (-.95, -.05, -.30))):
        q = p + L * lerp(do, df)
        out.append((p, q, r, r * .9, 9.0)); p = q
    return out


def sdf_fn(c, ids=False):
    bs = bones(c)
    cr, sr = math.cos(ROLL), math.sin(ROLL)
    def f(p):
        p = p - PIVOT                                   # undo the lean
        p = np.stack([cr * p[:, 0] - sr * p[:, 1], sr * p[:, 0] + cr * p[:, 1], p[:, 2]], axis=1) + PIVOT
        palm = rbox(p, np.array([0, 4.6, .25]), np.array([3.0, 3.4, .55]), 1.15)
        wrist = capsule(p, np.array([0, 1.5, .3]), np.array([0, -9.0, .5]), 2.15, 2.3)
        d = smin(palm, wrist, 1.2)
        digits = {}
        for a, b, ra, rb, g in bs:
            v = capsule(p, a, b, ra, rb)
            digits[g] = v if g not in digits else smin(digits[g], v, .35)
        fingers = None
        for g, v in digits.items():
            fingers = v if fingers is None else np.minimum(fingers, v)
        if ids:                                         # which part is nearest: palm 0, digits 1..5
            parts = np.stack([d] + list(digits.values()), axis=1)
            return parts.argmin(axis=1)
        return smin(d, fingers, .7)
    return f


def normal(f, p):
    e = 1e-3; ex, ey, ez = np.eye(3) * e
    n = np.stack([f(p + ex) - f(p - ex), f(p + ey) - f(p - ey), f(p + ez) - f(p - ez)], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def march(f, p, d, inside, tmax=60.0, steps=160):
    """Distance along d to the surface (from outside, or from inside when inside), inf if none."""
    t = np.full(len(p), 2 * EPS if inside else 0.0); done = np.zeros(len(p), bool)
    s = -1.0 if inside else 1.0
    for _ in range(steps):
        act = ~done & (t < tmax)
        if not act.any(): break
        v = s * f(p[act] + t[act, None] * d[act])
        hit = v < EPS
        idx = np.flatnonzero(act)
        done[idx[hit]] = True
        t[idx[~hit]] += np.maximum(v[~hit] * .8, EPS)
    t[~done] = np.inf
    return t


def refract(d, n, eta):
    """n faces against d; returns (direction, ok)."""
    c = -np.sum(d * n, axis=1); k = 1 - eta * eta * (1 - c * c)
    ok = k >= 0
    t = eta * d + (eta * c - np.sqrt(np.maximum(k, 0)))[:, None] * n
    return t / np.linalg.norm(t, axis=1, keepdims=True), ok


def wall(p, d):
    out = np.ones(len(p), np.uint8)
    ok = d[:, 2] > 1e-6
    t = (WALLZ - p[ok, 2]) / d[ok, 2]
    x = p[ok, 0] + t * d[ok, 0]; y = p[ok, 1] + t * d[ok, 1]
    if STRIPES: out[ok] = (np.floor(y / CHECK) % 2).astype(np.uint8)
    else: out[ok] = ((np.floor(x / CHECK + .5) + np.floor(y / CHECK)) % 2).astype(np.uint8)
    return out


def rays(w, h):
    fwd = TARGET - EYE; fwd /= np.linalg.norm(fwd)
    rt = np.cross([0, 1, 0], fwd); rt /= np.linalg.norm(rt); up = np.cross(fwd, rt)
    f = (w / 2) / math.tan(math.radians(FOV / 2))
    i, j = np.meshgrid(np.arange(w), np.arange(h))
    x = (i + .5 - w / 2) / f; y = (h / 2 - (j + .5)) / f
    d = fwd + x[..., None] * rt + y[..., None] * up
    return (d / np.linalg.norm(d, axis=2, keepdims=True)).reshape(-1, 3)


def render(c=None, w=96, h=63):
    d = rays(w, h); p = np.tile(EYE, (len(d), 1))
    if c is None: return wall(p, d).reshape(h, w)                   # the wall alone
    f = sdf_fn(c)
    out = np.zeros(len(d), np.uint8)
    live = np.ones(len(d), bool)                                   # still travelling
    part = np.full(len(d), -1)                                     # part hit first (-1: none)
    for passno in range(3):                                         # enter/leave the glass up to 3 times
        idx = np.flatnonzero(live)
        if len(idx) == 0: break
        t = march(f, p[idx], d[idx], False)
        miss = ~np.isfinite(t)
        out[idx[miss]] = wall(p[idx[miss]], d[idx[miss]]); live[idx[miss]] = False
        idx = idx[~miss]; t = t[~miss]
        if len(idx) == 0: break
        q = p[idx] + t[:, None] * d[idx]; n = normal(f, q)
        if passno == 0: part[idx] = sdf_fn(c, True)(q)
        cos = -np.sum(d[idx] * n, axis=1)
        rim = cos < RIM if passno == 0 else np.zeros(len(idx), bool)
        out[idx[rim]] = 0; live[idx[rim]] = False
        idx, q, n = idx[~rim], q[~rim], n[~rim]
        d2, ok = refract(d[idx], n, 1 / IOR)
        t2 = march(f, q, d2, True)
        bad = ~np.isfinite(t2)
        q2 = q + np.where(bad, 0, t2)[:, None] * d2
        n2 = -normal(f, q2)
        d3, ok3 = refract(d2, n2, IOR)
        dead = bad | ~ok3
        out[idx[dead]] = 0; live[idx[dead]] = False
        keep = ~dead
        p[idx[keep]] = q2[keep] + 4 * EPS * d3[keep]; d[idx[keep]] = d3[keep]
    idx = np.flatnonzero(live)
    out[idx] = wall(p[idx], d[idx])
    out, part = out.reshape(h, w), part.reshape(h, w)
    edge = np.zeros_like(part, bool)                   # outline: where the part changes (or the hand ends)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = part[:h - dy, :w - dx], part[dy:, dx:]
        e = (a != b) & ((a >= 0) | (b >= 0))
        # draw on the hand side; between two parts, on the nearer-to-palm (lower id) side
        edge[:h - dy, :w - dx] |= e & (a >= 0) & ((b < 0) | (a < b))
        edge[dy:, dx:] |= e & (b >= 0) & ((a < 0) | (b < a))
    halo = np.zeros_like(edge)                         # white just outside the silhouette
    hand = part >= 0
    halo[:, 1:] |= hand[:, :-1]; halo[:, :-1] |= hand[:, 1:]; halo[1:] |= hand[:-1]; halo[:-1] |= hand[1:]
    out[halo & ~hand] = 1
    out[edge] = 0
    return out
