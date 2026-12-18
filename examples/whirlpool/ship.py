"""A pirate ship drawn down into the whirlpool: Python model.

The ship is a small 3D model (hull with a raised stern, three masts with two square sails each, a
bowsprit), rasterised with a depth test against the water, so the rim and the waterline hide it. It
sails in from off-screen, circles about 1.25 turns down a log spiral in the water's direction of turn,
faster as it falls, sitting on the funnel surface, tilted to it and pointing along its path. Near the
throat it pitches bow-down and plunges out of sight. The yards are braced round so the sails show their faces. Hull and masts are dark with a light
gun-deck stripe, sails light; the whole silhouette has a dark
outline, and a two-pixel light halo outside it keeps the shape clear of the checks.

The background loops every M.NF frames; the ship's trip is NS frames (a multiple of M.NF), so the whole
scene loops seamlessly every NS frames.

    python3 examples/whirlpool/ship.py      # writes ship.gif and ship-sheet.png
"""
import math, os
import numpy as np
import model as M

W, H = M.W, M.H
NS = 64                                   # frames in the whole loop
SIZE = 5.6                                # ship length, world units
TRIP = 52                                 # frames from sailing in to gone
R0, R1, TH0, TURNS = 11.0, 0.95, -0.15, 1.25   # its spiral: from radius R0 (off-screen right) to R1, 1.25 turns
SINK0, SINK1 = 2.1, 1.0                   # radii where it starts to sink and where it is gone


# ---------------------------------------------------------------- the ship, in its own frame:
# x forward (bow at +), y up, z to starboard; length 1
def _hull():
    xs = np.linspace(-0.5, 0.5, 9)
    half = lambda x: 0.16 * np.sqrt(np.clip(1 - ((x + 0.05) / 0.55) ** 2, 0, 1)) + (0.03 if x < -0.3 else 0)
    deck = lambda x: 0.10 + 0.08 * ((x / 0.5) ** 2) + (0.08 if x < -0.3 else 0)
    keel = lambda x: -0.10 + 0.06 * ((x / 0.5) ** 4)
    tris = []
    for a, b in zip(xs, xs[1:]):
        for sd in (-1, 1):
            pa, pb = (a, deck(a), sd * half(a)), (b, deck(b), sd * half(b))
            ka, kb = (a, keel(a), 0), (b, keel(b), 0)
            tris += [(pa, pb, kb), (pa, kb, ka)]
        tris += [((a, deck(a), -half(a)), (b, deck(b), -half(b)), (b, deck(b), half(b))),
                 ((a, deck(a), -half(a)), (b, deck(b), half(b)), (a, deck(a), half(a)))]
    x0 = xs[0]   # transom
    tris.append(((x0, deck(x0), -half(x0)), (x0, deck(x0), half(x0)), (x0, keel(x0), 0)))
    return tris


MASTS = [(-0.22, 0.62), (0.03, 0.74), (0.26, 0.58)]     # x, top


BRACE = math.radians(50)                  # yards braced round, so the sails show their faces from the side


def _sails():
    out = []
    cb, sb = math.cos(BRACE), math.sin(BRACE)
    for x, top in MASTS:
        h = top - 0.18
        for lo, hi, w in ((0.18 + 0.05 * h, 0.18 + 0.5 * h, 0.22), (0.18 + 0.55 * h, top - 0.04, 0.16)):
            yard = lambda y, k: (x + k * sb, y, k * cb)              # a point on the braced yard at height y
            a, b, c, d = yard(lo, -w), yard(lo, w), yard(hi, w * 0.85), yard(hi, -w * 0.85)
            out += [(a, b, c), (a, c, d)]
    return out


def _stripe():
    """A light band along each side, just under the deck edge (the gun deck)."""
    xs = np.linspace(-0.42, 0.40, 8)
    half = lambda x: 0.16 * np.sqrt(np.clip(1 - ((x + 0.05) / 0.55) ** 2, 0, 1)) + (0.03 if x < -0.3 else 0)
    deck = lambda x: 0.10 + 0.08 * ((x / 0.5) ** 2) + (0.08 if x < -0.3 else 0)
    out = []
    for a, b in zip(xs, xs[1:]):
        for sd in (-1, 1):
            p = lambda x, f: (x, deck(x) - f * 0.13, sd * (half(x) * (1 - 0.35 * f) + 0.004))
            out += [(p(a, 0.25), p(b, 0.25), p(b, 0.6)), (p(a, 0.25), p(b, 0.6), p(a, 0.6))]
    return out


HULL, SAILS, STRIPE = _hull(), _sails(), _stripe()
LINES = [((x, 0.1, 0), (x, top, 0)) for x, top in MASTS] + [((0.45, 0.2, 0), (0.72, 0.36, 0))]
FLAG = [((0.03, 0.74, 0), (0.03, 0.84, 0), (-0.09, 0.79, 0))]


# ---------------------------------------------------------------- where the ship is
def path(u):
    """Radius and angle at trip fraction u: a log spiral (so it turns faster as it falls), in the
    water's direction of turn (angle rising as the radius falls), sped up toward the end."""
    r = R1 + (R0 - R1) * (1 - u) ** 1.6
    th = TH0 + TURNS * 2 * np.pi * math.log(R0 / r) / math.log(R0 / R1)
    return r, th


def pose(f):
    """World position, forward, up, and how far it has sunk (0..1), at frame f; None when not there."""
    u = f / TRIP
    if u >= 1: return None
    r, th = path(u)
    x, z = r * math.cos(th), r * math.sin(th)
    r2, th2 = path(min(u + 0.002, 1))
    fx, fz = r2 * math.cos(th2) - x, r2 * math.sin(th2) - z
    y = M.surf(x, z)
    fy = M.surf(x + fx, z + fz) - y
    fwd = np.array([fx, fy, fz]); fwd /= np.linalg.norm(fwd)
    e = 1e-3                                                       # surface normal
    n = np.array([-(M.surf(x + e, z) - y) / e, 1.0, -(M.surf(x, z + e) - y) / e]); n /= np.linalg.norm(n)
    up = n - fwd * (n @ fwd); up /= np.linalg.norm(up)
    sink = np.clip((SINK0 - r) / (SINK0 - SINK1), 0, 1)
    return np.array([x, y, z]), fwd, up, sink


# ---------------------------------------------------------------- drawing
CAM = M.cam()
WZ = ((np.stack([M.X, M.Y, M.Z], -1) - CAM[0]) @ CAM[3])          # the water's camera depth per pixel


def project(P):
    pos, right, up, fwd = CAM
    rel = P - pos; dz = rel @ fwd
    return W / 2 + M.FOC * (rel @ right) / dz, H / 2 - M.FOC * (rel @ up) / dz, dz


def raster(tris, ids, ok):
    """Fill triangles (world coords, N x 3 x 3) into the id buffer where nearer than the water and the ship so far."""
    zb = np.full((H, W), np.inf); idb = np.zeros((H, W), np.uint8)
    jj, ii = np.mgrid[0:H, 0:W] + 0.5
    for T, k in zip(tris, ids):
        px, py, pz = project(T)
        if (pz <= 0).any(): continue
        x0, x1 = max(int(px.min()), 0), min(int(px.max()) + 1, W); y0, y1 = max(int(py.min()), 0), min(int(py.max()) + 1, H)
        if x0 >= x1 or y0 >= y1: continue
        X, Y = ii[y0:y1, x0:x1], jj[y0:y1, x0:x1]
        d = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(d) < 1e-9: continue
        a = ((py[1] - py[2]) * (X - px[2]) + (px[2] - px[1]) * (Y - py[2])) / d
        b = ((py[2] - py[0]) * (X - px[2]) + (px[0] - px[2]) * (Y - py[2])) / d
        c = 1 - a - b
        inside = (a >= -0.02) & (b >= -0.02) & (c >= -0.02)
        z = a * pz[0] + b * pz[1] + c * pz[2]
        sub = zb[y0:y1, x0:x1]; m = inside & (z < sub) & ok[y0:y1, x0:x1] & (z < WZ[y0:y1, x0:x1] + 0.02)
        sub[m] = z[m]; idb[y0:y1, x0:x1][m] = k
    return idb


def ship_layer(f):
    """Per pixel: 0 nothing, 1 hull/mast (dark), 2 sail (light), 3 halo (light), 4 gun-deck stripe (light). None if no ship."""
    p = pose(f)
    if p is None: return None
    pos, fwd, up, sink = p
    side = np.cross(fwd, up)
    a = math.radians(65) * sink ** 1.3                              # plunges bow first
    fwd, up = fwd * math.cos(a) - up * math.sin(a), up * math.cos(a) + fwd * math.sin(a)
    r = math.hypot(pos[0], pos[2])
    s = SIZE * min(1.0, 0.75 + r / 20) * (1 - 0.2 * sink)            # shrinks as it is drawn in, to fit the funnel
    base = pos - up * (0.45 * sink * s) - fwd * 0.0                             # sinks into the water
    R = np.stack([fwd, up, side], 0)                                # local (x, y, z) -> world rows
    w = lambda pts: base + (np.asarray(pts) * s) @ R
    tris = [w(t) for t in HULL] + [w(t) for t in STRIPE] + [w(t) for t in SAILS] + [w(t) for t in FLAG]
    ids = [1] * len(HULL) + [4] * len(STRIPE) + [2] * len(SAILS) + [1] * len(FLAG)
    for a_, b_ in LINES:                                            # masts: thin quads facing the camera
        A, B = w(a_), w(b_)
        c = np.cross(CAM[3], B - A); t = 0.012 * s * c / (np.linalg.norm(c) + 1e-9)
        tris += [np.stack([A - t, B - t, B + t]), np.stack([A - t, B + t, A + t])]; ids += [1, 1]
    ok = np.ones((H, W), bool)
    idb = raster(np.array(tris), ids, ok)
    # sail outlines: a sail pixel next to anything that is not sail turns dark
    sail = idb == 2
    nb = np.zeros_like(sail)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb |= np.roll(np.roll(~sail, dy, 0), dx, 1)
    idb[sail & nb] = 1
    # a dark outline round the whole silhouette, then the light halo outside it
    any_ = idb > 0
    out = np.zeros_like(any_)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        out |= np.roll(np.roll(~any_, dy, 0), dx, 1)
    idb[any_ & out] = 1
    halo = np.zeros_like(any_)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy * dy + dx * dx <= 5: halo |= np.roll(np.roll(any_, dy, 0), dx, 1)
    idb[halo & ~any_] = 3
    return idb


def frame(f):
    img = M.frame(f % M.NF).copy()
    L = ship_layer(f)
    if L is not None:
        img[L == 1] = 0; img[L >= 2] = 1
    return img


if __name__ == "__main__":
    from PIL import Image
    fs = [frame(f) for f in range(NS)]
    big = [Image.fromarray(np.where(x, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for x in fs]
    big[0].save(os.path.join(M.HERE, "ship.gif"), save_all=True, append_images=big[1:], duration=125, loop=0)
    sh = np.ones((4 * (H + 2), 4 * (W + 2)), np.uint8)
    for k, f in enumerate(range(0, 64, 4)):
        r, c = divmod(k, 4); sh[r * (H + 2):r * (H + 2) + H, c * (W + 2):c * (W + 2) + W] = fs[f]
    Image.fromarray(np.where(sh, 215, 35).astype(np.uint8)).resize((sh.shape[1] * 2, sh.shape[0] * 2), Image.NEAREST).save(
        os.path.join(M.HERE, "ship-sheet.png"))
    print("ship visible in", sum(ship_layer(f) is not None for f in range(NS)), "of", NS, "frames")
