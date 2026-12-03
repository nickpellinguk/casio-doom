#!/usr/bin/env python3
"""utah.py's ray-marched teapot, turned about its own axis: frames for the playback demo.

The camera is utah.py's (orthographic, elevation 25 degrees, the same screen scale and centre);
yaw turns the teapot about its vertical axis. Each march point is rotated into model coordinates,
so parts, checker shading and outlines are utah.py's own. frames(n) renders n frames of one full
turn (cached in out/utah-spin-N.npy): uint8 arrays 63 x 95, 1 = black.
"""
import math, os, sys
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, HERE)
import utah as U

W, H = 95, 63
ZMAX = 2.05 + 47*U.DZ          # march depth (3.46, on utah.py's grid of steps): the spout reaches 3.3 from the axis


def trace(A, B0, c, s):
    Z = ZMAX
    while Z >= -ZMAX:
        B = B0 + Z*U.TE
        x, z = A*c + Z*s, -A*s + Z*c
        p, u = U.part_at(x, B, z)
        if p: return p, u, x, B, z
        Z -= U.DZ
    return None, None, 0, 0, 0


def render(yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    hits = {}
    for i in range(W):
        for j in range(H):
            A = U.UNIT*(i + .5 - W/2) + U.XC
            B0 = U.YC + U.UNIT*(H/2 - j - .5)/U.CE
            hits[i, j] = trace(A, B0, c, s)
    img = np.zeros((H, W), np.uint8)
    rank = {'body': 0, 'lid': 0, 'rim': 0, 'knob': 1, 'spout': 1, 'handle': 1}
    for (i, j), (p, u, x, B, z) in hits.items():
        nb = [hits.get((i + a, j + b), (None,))[0] for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        if p is None:
            img[j, i] = 1 if any(nb) else 0
        elif rank[p] == 1 and any(q is not None and q != p for q in nb):
            img[j, i] = 1
        else:
            img[j, i] = 0 if U.shade(p, u, x, B, z) else 1
    return img


def render_cam(view):
    """Any orientation (yaw, elevation, roll in degrees; edgeflag.camera's convention): rays along
    -v through C0 + a right + b up, marched in depth; utah.py's parts, shading and outlines."""
    yaw, el, ro = (math.radians(t) for t in view)
    v = np.array([math.sin(yaw)*math.cos(el), math.sin(el), math.cos(yaw)*math.cos(el)])
    r0 = np.array([math.cos(yaw), 0, -math.sin(yaw)]); u0 = np.cross(v, r0)
    right, up = r0*math.cos(ro) + u0*math.sin(ro), u0*math.cos(ro) - r0*math.sin(ro)
    C = np.array([U.XC, U.YC, 0.0])
    hits = {}
    for i in range(W):
        for j in range(H):
            P = C + right*U.UNIT*(i + .5 - W/2) + up*U.UNIT*(H/2 - j - .5)
            hit = (None, None, 0, 0, 0)
            d = ZMAX
            while d >= -ZMAX:
                x, y, z = P + v*d
                p, u = U.part_at(x, y, z)
                if p: hit = (p, u, x, y, z); break
                d -= U.DZ
            hits[i, j] = hit
    img = np.zeros((H, W), np.uint8)
    rank = {'body': 0, 'lid': 0, 'rim': 0, 'knob': 1, 'spout': 1, 'handle': 1}
    for (i, j), (p, u, x, y, z) in hits.items():
        nb = [hits.get((i + a, j + b), (None,))[0] for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        if p is None: img[j, i] = 1 if any(nb) else 0
        elif rank[p] == 1 and any(q is not None and q != p for q in nb): img[j, i] = 1
        else: img[j, i] = 0 if U.shade(p, u, x, y, z) else 1
    return img


def tumble(k, n):
    """A loop of n frames: one yaw turn, elevation swinging 50 above to 35 below, a roll wobble."""
    t = 2*math.pi*k/n
    return (360*k/n, 7.5 + 42.5*math.cos(t), 25*math.sin(2*t))


def tumble_frames(n):
    path = os.path.join(ROOT, "out", f"utah-tumble-{n}.npy")
    if os.path.exists(path): return np.load(path)
    with Pool() as pool:
        out = np.array(pool.map(render_cam, [tumble(k, n) for k in range(n)]))
    os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, out)
    return out


def frames(n):
    path = os.path.join(ROOT, "out", f"utah-spin-{n}.npy")
    if os.path.exists(path): return np.load(path)
    with Pool() as pool:
        out = np.array(pool.map(render, [360*k/n for k in range(n)]))
    os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, out)
    return out


if __name__ == "__main__":
    import time
    t = time.time(); a = render(0)
    b = np.array(U.render()) == 0
    print(f"{time.time() - t:.1f} s per frame; yaw 0 vs utah.py: {int((a != b).sum())} pixels differ")
