#!/usr/bin/env python3
"""A checkerboarded rubber duck, ray-marched and tumbling: frames for the teapot's XOR-fill player.

The duck is a signed distance field: a flat-bottomed body, a tail tipped up, a round head blended on,
a wide flat beak, wings and eyes. Body, head and tail carry a checkerboard (azimuth x elevation about
each one's own centre, so the squares stay square); the beak is white, the eyes black, and wings and
beak are outlined where they meet the rest. Orthographic camera, the teapot's tumble: one yaw turn,
elevation swinging, a roll wobble. frames(n): uint8 arrays 63 x 95, 1 = black (as utahspin's).
"""
import math, os
import numpy as np

W, H = 95, 63
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)


def ell(p, c, r):
    """Approximate distance to an ellipsoid (centre c, radii r)."""
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=-1); k1 = np.linalg.norm(q / r, axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


BODY = (np.array([0.0, 0.0, 0.0]), np.array([1.25, 0.78, 0.92]))
TAIL = (np.array([-1.0, 0.42, 0.0]), np.array([0.5, 0.42, 0.42]))
HEAD = (np.array([0.62, 1.08, 0.0]), np.array([0.6, 0.6, 0.58]))
BEAK = (np.array([1.26, 0.95, 0.0]), np.array([0.44, 0.17, 0.34]))
WINGS = [(np.array([-0.1, 0.18, s * 0.8]), np.array([0.62, 0.32, 0.16])) for s in (1, -1)]
EYES = [(np.array([0.93, 1.27, s * 0.3]), np.array([0.13, 0.17, 0.13])) for s in (1, -1)]
PUPILS = [(np.array([1.02, 1.29, s * 0.33]), np.array([0.07, 0.09, 0.07])) for s in (1, -1)]
PARTS = ["duck", "beak", "wing", "eye", "pupil"]


def sdf(p):
    """(distance, part index) at points p (..., 3)."""
    body = ell(p, *BODY)
    body = np.maximum(body, -(p[..., 1] + 0.5))                    # a flat bottom: it floats
    duck = smin(smin(body, ell(p, *TAIL), 0.25), ell(p, *HEAD), 0.3)
    beak = ell(p, *BEAK)
    wing = np.minimum(*(ell(p, *w) for w in WINGS))
    eye = np.minimum(*(ell(p, *e) for e in EYES))
    pupil = np.minimum(*(ell(p, *e) for e in PUPILS))
    ds = np.stack([duck, beak, wing, eye, pupil], -1)
    return ds.min(-1), ds.argmin(-1)


def checker(p):
    """Squares about the nearest of body, head, tail's centres: 10 round, 6 up (head 8 x 5)."""
    out = np.zeros(p.shape[:-1], bool)
    db, dh, dt = (ell(p, *X) for X in (BODY, HEAD, TAIL))
    for (c, _), d, na, ne, sel in ((BODY, db, 12, 7, None), (HEAD, dh, 9, 6, None), (TAIL, dt, 6, 4, None)):
        pass
    which = np.argmin(np.stack([db, dh + 0.05, dt + 0.05], -1), -1)
    for k, ((c, _), na, ne) in enumerate(((BODY, 12, 7), (HEAD, 9, 6), (TAIL, 6, 4))):
        q = p - c
        az = np.arctan2(q[..., 2], q[..., 0]); el = np.arctan2(q[..., 1], np.hypot(q[..., 0], q[..., 2]))
        cell = (np.floor(az / (2 * math.pi) * na) + np.floor((el / math.pi + 0.5) * ne)).astype(int) & 1
        out = np.where(which == k, cell == 1, out)
    flat = p[..., 1] < -0.47                                       # the flat bottom: a plain grid
    out = np.where(flat, ((np.floor(p[..., 0] / 0.32) + np.floor(p[..., 2] / 0.32)).astype(int) & 1) == 1, out)
    return out


def camera(yaw, el, roll):
    yaw, el, ro = (math.radians(t) for t in (yaw, el, roll))
    v = np.array([math.sin(yaw) * math.cos(el), math.sin(el), math.cos(yaw) * math.cos(el)])
    r0 = np.array([math.cos(yaw), 0, -math.sin(yaw)]); u0 = np.cross(v, r0)
    return v, r0 * math.cos(ro) + u0 * math.sin(ro), u0 * math.cos(ro) - r0 * math.sin(ro)


SCALE, CY = 0.042, 0.42                          # world units a pixel; the picture centre's height


def render(view, ss=3):
    """One frame: march rays (along -v) per subsample; part ids for outlines, checker for colour."""
    v, right, up = camera(*view)
    ys, xs = np.mgrid[0:H * ss, 0:W * ss]
    a = ((xs + 0.5) / ss - W / 2) * SCALE; b = (H / 2 - (ys + 0.5) / ss) * SCALE
    O = a[..., None] * right + b[..., None] * up + np.array([0.1, CY, 0]) + 4 * v
    D = -np.broadcast_to(v, O.shape)
    t = np.zeros(a.shape); hit = np.zeros(a.shape, bool); part = np.full(a.shape, -1)
    for _ in range(90):
        p = O + t[..., None] * D
        d, pi = sdf(p)
        newhit = ~hit & (d < 1e-3)
        hit |= newhit; part = np.where(newhit, pi, part)
        t = np.where(hit, t, t + np.maximum(d * 0.9, 2e-3))
        if (hit | (t > 8)).all(): break
    p = O + t[..., None] * D
    col = np.zeros(a.shape, bool)                                  # True = black
    col = np.where(part == 0, checker(p), col)
    col = np.where(part == 4, True, col)                           # pupils black; eyes, beak, wings white
    # outlines: a subsample whose neighbours hit a different part (or miss) is black
    edge = np.zeros(a.shape, bool)
    for dy, dx in ((0, ss), (ss, 0), (0, -ss), (-ss, 0)):
        n = np.roll(np.roll(part, dy, 0), dx, 1)
        edge |= (part >= 0) & (n != part) & ((part > 0) | (n > 0) | (n < 0)) & ~((part == 4) | (n == 4))
    col |= edge
    img = (col.reshape(H, ss, W, ss).mean((1, 3)) > 0.5)
    return img.astype(np.uint8)


def tumble(k, n):
    """The teapot's loop: one yaw turn, elevation swinging 50 above to 35 below, a roll wobble."""
    t = 2 * math.pi * k / n
    return (360 * k / n, 7.5 + 42.5 * math.cos(t), 25 * math.sin(2 * t))


def frames(n):
    path = os.path.join(ROOT, "out", f"duck-tumble-{n}.npy")
    if os.path.exists(path) and os.path.getmtime(path) > os.path.getmtime(__file__): return np.load(path)
    from multiprocessing import Pool
    with Pool() as pool:
        out = np.array(pool.map(render, [tumble(k, n) for k in range(n)]))
    os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, out)
    return out


if __name__ == "__main__":
    from PIL import Image
    fr = frames(48)
    ims = [Image.fromarray(np.where(f, 0, 255).astype(np.uint8)).resize((285, 189), Image.NEAREST) for f in fr]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "duck-model.gif")
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=80, loop=0)
    sheet = Image.new("L", (8 * 99, 6 * 67), 128)
    for i, f in enumerate(fr): sheet.paste(Image.fromarray(np.where(f, 0, 255).astype(np.uint8)), ((i % 8) * 99 + 2, (i // 8) * 67 + 2))
    sheet.resize((8 * 198, 6 * 134), Image.NEAREST).save(out.replace(".gif", ".png"))
