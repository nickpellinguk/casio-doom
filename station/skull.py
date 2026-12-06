#!/usr/bin/env python3
"""Skull: a human skull built from smooth signed-distance shapes (original, tuned to read at 56 pixels),
pre-rendered in NV views turning about its vertical axis, then rolled at run time by the same exact
three-shear rotation as model.py. Deep eye sockets, nasal cavity, cheekbones, temples, upper teeth and
a separate jaw; cavities darkened by ambient occlusion so they stay black at this size."""
import math, os
import numpy as np
import model as M

LIGHT = (0.0, 0.3, 0.95)                 # central: from the front, a little above (symmetric)
NV = 48                                  # views over a full turn (7.5 degrees each)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k): return -smin(-a, -b, k)


def ell(p, c, r):                        # ellipsoid (approximate distance)
    q = [(p[i] - c[i]) / r[i] for i in range(3)]
    k0 = np.sqrt(sum(qi * qi for qi in q))
    k1 = np.sqrt(sum((qi / r[i]) ** 2 for i, qi in enumerate(q)))
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def skull(p, turn):
    """Facing +z (toward the viewer at turn 0), y up; turned by `turn` radians about y."""
    p = M.rot_y(p, turn)
    x, y, z = p
    ax = np.abs(x); pm = np.stack([ax, y, z])                             # mirror: one side builds both
    d = ell(p, (0, 0.28, -0.12), (0.6, 0.58, 0.72))                       # cranium
    d = smin(d, ell(p, (0, -0.12, 0.22), (0.44, 0.42, 0.42)), 0.12)       # face
    d = smin(d, ell(pm, (0.36, -0.1, 0.28), (0.14, 0.09, 0.2)), 0.06)     # cheekbones
    d = smin(d, ell(p, (0, -0.42, 0.3), (0.3, 0.13, 0.26)), 0.06)         # upper jaw
    d = smax(d, -ell(pm, (0.6, 0.12, 0.1), (0.12, 0.2, 0.3)), 0.06)       # temples
    d = smax(d, -ell(pm, (0.2, 0.02, 0.46), (0.17, 0.15, 0.26)), 0.03)    # eye sockets
    nose = ell(p, (0, -0.2, 0.56), (0.09, 0.14, 0.22))                    # nasal cavity, narrowing upward
    nose = np.maximum(nose, -(y + 0.36) * 0.5 - 0.0 + (ax - 0.1) * 0.0)
    d = smax(d, -nose, 0.03)
    # upper teeth: a band below the jaw, with gaps between teeth
    tooth = ell(p, (0, -0.55, 0.36), (0.25, 0.07, 0.21))
    ang = np.arctan2(x, z - 0.05)
    tooth = np.maximum(tooth, (np.abs(np.sin(ang * 9)) - 0.75) * 0.05)
    d = np.minimum(d, tooth)
    # the jaw: a U, its back rising to the skull
    jaw = ell(p, (0, -0.68, 0.2), (0.36, 0.11, 0.34))
    jaw = smax(jaw, -ell(p, (0, -0.68, 0.06), (0.26, 0.2, 0.3)), 0.03)
    jaw = smin(jaw, ell(pm, (0.36, -0.48, -0.02), (0.07, 0.22, 0.1)), 0.05)
    lower = ell(p, (0, -0.64, 0.33), (0.23, 0.06, 0.19))                  # lower teeth
    lower = np.maximum(lower, (np.abs(np.sin(ang * 9)) - 0.75) * 0.05)
    d = np.minimum(d, smin(jaw, lower, 0.02))
    return d


NSTORE = NV // 2 + 1                     # views 0..NV/2 are stored; the rest are mirrors


def stored_views():
    return {k: M.render_view(2 * math.pi * k / NV, sdf=skull, tilt=math.radians(8), scale=27.0, ao=True, light=LIGHT)
            for k in range(NSTORE)}


def views(stored=None):
    """All NV views, the second half as mirror images (natively: the 8 x 8 transpose with the column order
    reversed, so the mirror costs nothing), each also pre-turned by 90 degrees."""
    stored = stored or stored_views(); out = {}
    for k in range(NV):
        ink, mask = stored[k] if k < NSTORE else (stored[NV - k][0][:, ::-1].copy(), stored[NV - k][1][:, ::-1].copy())
        out[k, 0] = (ink, mask)
        out[k, 1] = (np.rot90(ink, -1).copy(), np.rot90(mask, -1).copy())
    return out


def demo(out="skull-model.gif", n=192):
    vs = views(); st = M.stars(); frames = []
    for i in range(n):
        k = (i * NV // 48) % NV                                               # turning (a view a frame at 48)
        angle = 40 * math.sin(2 * math.pi * i / n) + 15 * math.sin(6 * math.pi * i / n)
        frames.append(M.to_image(M.scene(vs, k, angle, 48 + round(8 * math.sin(2 * math.pi * i / n + 1)), 31,
                                         st, i * 0.5)).convert("P"))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=60, loop=0, optimize=False)
    print(f"{len(frames)} frames -> {out}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    demo()


# ------------------------------------------------------------------ views from a whole hemisphere
NDIR = 40                                 # directions with x >= 0 (the other half: mirror images)


def directions(n=NDIR):
    """About n view directions (unit vectors from the skull towards the camera, skull coordinates) spread
    evenly over the hemisphere x >= 0: a Fibonacci sphere of 2n points, the half with x >= 0."""
    m = 2 * n; g = math.pi * (3 - math.sqrt(5)); out = []
    for i in range(m):
        y = 1 - 2 * (i + 0.5) / m; r = math.sqrt(1 - y * y)
        v = np.array([r * math.cos(g * i), y, r * math.sin(g * i)])
        if v[0] >= 0: out.append(v)
    return out


def camera(v):
    """(right, up, fwd) looking along -v, up as close to the skull's +y as possible (-z when looking along y).
    Mirror-consistent: the camera of the mirrored direction gives the mirror image."""
    v = np.asarray(v, float); v = v / np.linalg.norm(v)
    up0 = np.array([0.0, 1, 0]) if abs(v[1]) < 0.9 else np.array([0.0, 0, -1.0 if v[1] > 0 else 1.0])
    up = up0 - up0.dot(v) * v; up /= np.linalg.norm(up)
    return np.cross(up, v), up, -v


def render_dir(v, up=None):
    """The view from direction v, lit from the camera (so a rolled image is shaded exactly as rendered)."""
    right, u, fwd = camera(v)
    if up is not None: u = np.asarray(up, float); right = np.cross(u, -fwd)
    return M.render_view(0.0, sdf=skull, scale=27.0, ao=True, light=-fwd, basis=(right, u, fwd))
