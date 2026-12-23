"""Mondo Casio: ray-traced checkerboard bongos, with a ball that drops in from the left, lands on the first drum,
bounces onto the second and flies off to the right (Python model).

The drums are ray-traced once per head position: each is a tapered round body (a cone frustum standing on its
narrow end) seen by a camera a little above, so its bottom edge is a curve and its checkerboard, laid out by
angle round the axis and height up it, wraps round the body. Each has black rims, a white head with a black
edge, and the two are joined by a block. Edges between surfaces, and the silhouette, are outlined in black.

The ball is live, in whole numbers: screen position and velocity in 1/16 px, gravity G a frame. Each hop's launch
velocity comes from where it has to land (the centre of a head, projected) and how many frames it takes. The ball
is hard and the drums are rigid: nothing squashes, the ball just touches down for a frame and goes.
usage: python3 examples/mondo/bongo.py [out.gif]"""
import math, os, sys, numpy as np
from PIL import Image

W, H = 96, 64
FPS = 12
G = 3                                      # gravity, 1/16 px per frame per frame
BALL_R = 1.5                               # a 3x3 ball
LAND = 2                                   # the ball's centre sits this far above a head's centre
PAUSE = 10                                 # empty frames after the ball leaves
RISE = (5, 5, 6)                           # each hop's peak, px above the head it leaves (the first: lands on): little height lost
VX = 1.5                                   # px per frame across the screen (about)

# the scene, in world units (y up): per drum base centre x, z, height, bottom and top radius, checker columns
# round the whole drum, checker rows up it
DRUMS = [dict(x=-15.0, z=0.0, h=27.0, rb=9.0, rt=14.0, ncol=10, nrow=4),
         dict(x=15.5, z=2.0, h=24.0, rb=7.0, rt=10.0, ncol=8, nrow=3)]
RIM = 1.6                                  # rim depth at top and bottom
BLOCK = (-6.0, 9.0, 12.0, 17.0, -3.0, 3.0)  # x0, x1, y0, y1, z0, z1
EYE = np.array([0.0, 62.0, -100.0]); LOOK = np.array([0.0, 11.0, 0.0]); FOCAL = 75.0   # px at unit distance
ZOOM_Y = 54.0                              # the screen row LOOK lands on

_f = LOOK - EYE; _f /= np.linalg.norm(_f)
_r = np.cross([0, 1, 0], _f); _r /= np.linalg.norm(_r)
_u = np.cross(_f, _r)


def project(p):
    v = np.asarray(p, float) - EYE
    z = v @ _f
    return W / 2 + FOCAL * (v @ _r) / z, ZOOM_Y - FOCAL * (v @ _u) / z


def rays():
    ys, xs = np.mgrid[:H, :W]
    sx = (xs + 0.5 - W / 2) / FOCAL; sy = -(ys + 0.5 - ZOOM_Y) / FOCAL
    d = _f[None, None] + sx[..., None] * _r + sy[..., None] * _u
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def trace():
    """Per pixel: (surface id, shade) where id 0 = nothing; shade 1 = ink."""
    D = rays(); O = EYE
    best = np.full((H, W), np.inf); sid = np.zeros((H, W), int); ink = np.zeros((H, W), np.uint8)
    dx, dy, dz = D[..., 0], D[..., 1], D[..., 2]
    for k, dr in enumerate(DRUMS):
        px, py, pz = O[0] - dr["x"], O[1], O[2] - dr["z"]
        top = dr["h"]
        b = (dr["rt"] - dr["rb"]) / dr["h"]; a = dr["rb"]
        A = dx * dx + dz * dz - b * b * dy * dy
        B = 2 * (px * dx + pz * dz - b * dy * (a + b * py))
        C = px * px + pz * pz - (a + b * py) ** 2
        disc = B * B - 4 * A * C
        ok = disc >= 0
        sq = np.sqrt(np.where(ok, disc, 0))
        for t in ((-B - sq) / (2 * A),):                                    # the body: the near side only
            y = py + t * dy
            hit = ok & (t > 0) & (y >= 0) & (y <= top) & (t < best)
            x3, z3 = px + t * dx, pz + t * dz
            ang = (np.arctan2(z3, x3) / (2 * np.pi)) % 1.0
            col = np.floor(ang * dr["ncol"]).astype(int); row = np.floor(y / top * dr["nrow"]).astype(int)
            shade = np.where((y < RIM) | (y > top - RIM), 1, (col + row) & 1)
            best = np.where(hit, t, best); sid = np.where(hit, 1 + 3 * k, sid); ink = np.where(hit, shade, ink)
        t = (top - py) / np.where(dy == 0, 1e-9, dy)                    # the head
        x3, z3 = px + t * dx, pz + t * dz; rr = np.sqrt(x3 * x3 + z3 * z3) / dr["rt"]
        hit = (t > 0) & (rr <= 1) & (t < best)
        best = np.where(hit, t, best); sid = np.where(hit, 2 + 3 * k, sid); ink = np.where(hit, (rr > 0.86).astype(np.uint8), ink)
    x0, x1, y0, y1, z0, z1 = BLOCK                                       # the block: slab test
    tn = np.full((H, W), -np.inf); tf = np.full((H, W), np.inf)
    for o, d, lo, hi in ((O[0], dx, x0, x1), (O[1], dy, y0, y1), (O[2], dz, z0, z1)):
        d = np.where(d == 0, 1e-9, d); ta, tb = (lo - o) / d, (hi - o) / d
        tn = np.maximum(tn, np.minimum(ta, tb)); tf = np.minimum(tf, np.maximum(ta, tb))
    hit = (tn <= tf) & (tn > 0) & (tn < best)
    sid = np.where(hit, 7, sid); ink = np.where(hit, 1, ink)
    # outlines: wherever the surface changes (and round the silhouette)
    edge = np.zeros((H, W), bool)
    edge[:, 1:] |= sid[:, 1:] != sid[:, :-1]; edge[1:, :] |= sid[1:, :] != sid[:-1, :]
    edge[:, :-1] |= sid[:, :-1] != sid[:, 1:]; edge[:-1, :] |= sid[:-1, :] != sid[1:, :]
    edge &= sid > 0
    ink = np.where(edge, 1, ink)
    return ink


_cache = []


def drums():
    if not _cache: _cache.append(trace())
    return _cache[0].copy()


def heads():
    """Each head's centre on screen (px), where the ball lands: the ball's centre sits LAND above it."""
    return [tuple(int(round(v)) for v in project((d["x"], d["h"], d["z"]))) for d in DRUMS]


def ball_path():
    """Per frame: the ball's centre (x, y) in 1/16 px, or None. Each hop is set by where it starts and lands and how
    high it peaks (APEX): its length in frames follows from G. The first starts at its peak, near the top-left,
    and the last peaks and falls away off the right of the screen."""
    (hx0, hy0), (hx1, hy1) = heads()
    up = lambda d: math.sqrt(2 * 16 * max(d, 0) / G)               # frames to fall d px from rest
    l0, l1 = hy0 - LAND, hy1 - LAND
    a0, a1, a2 = l0 - RISE[0], l0 - RISE[1], l1 - RISE[2]
    n0 = round(up(l0 - a0)); n1 = round(up(l0 - a1) + up(l1 - a1)); n2 = round(up(l1 - a2) + up(H + 4 - a2))
    hops = [(round(hx0 - VX * n0), a0, hx0, l0, n0), (hx0, l0, hx1, l1, n1), (hx1, l1, round(hx1 + VX * n2), H + 4, n2)]
    out = []
    for i, (x0, y0, x1, y1, n) in enumerate(hops):
        x, y = x0 * 16, y0 * 16
        vx = (x1 - x0) * 16 // n
        vy = ((y1 - y0) * 16 - G * n * (n - 1) // 2) // n           # lands on y1 after n frames
        for f in range(n):
            if x >> 4 > W + 2: break                            # gone off the right
            out.append((x, y))
            x += vx; y += vy; vy += G
        if i < 2: out.append((x1 * 16, y1 * 16))                       # the landing: on the head for a frame
    out += [None] * PAUSE
    return out


def frame(p):
    img = drums()
    if p is None: return img
    cx, cy = p[0] >> 4, p[1] >> 4
    Y, X = np.mgrid[:H, :W]
    m = (X - cx) ** 2 + (Y - cy) ** 2 <= BALL_R ** 2 + 0.25
    ring = (X - cx) ** 2 + (Y - cy) ** 2 <= (BALL_R + 1) ** 2
    img[ring & ~m] = 0                                                 # a white halo, so it reads over the checks
    img[m] = 1
    return img


def gif(frames, path, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0, optimize=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "bongo.gif")
    fr = [frame(p) for p in ball_path()]
    gif(fr, out)
    print(f"wrote {out}: {len(fr)} frames; heads at {heads()}")
