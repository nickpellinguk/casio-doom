"""Teapot in the waves: a model. Circular waves radiate from the centre, seen in three-quarters
perspective; a checkerboard Utah teapot rises out of them, spins round once, and sinks again.

The water is ray-marched per pixel (shaded by its slope); the teapot (examples/teapot/edgeflag.py's
quads, one checker colour each) is z-buffered against it, so the surface cuts it where it is under.
"""
import math, os, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "teapot"))
import edgeflag as EF

W, H = 96, 64
NF = 96                                  # frames in the loop
ELEV, DIST, FOC = 30.0, 12.0, 95.0       # camera elevation (deg), distance, focal length (pixels)
LOOK = np.array([0.0, 1.7, -1.0])
AMP, LAM, PER = 0.18, 2.4, 24            # wave height, wavelength, frames per wave period
DITHER = False
HAZE0, HAZE1 = 16.0, 24.0               # distance where the water starts and ends fading to light
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32
PARTS = EF.model()
TEASCALE = 1.0
TURNS = 1                                # full turns between rising and sinking
BASEY = 0.0                              # height of the teapot when fully risen


def cam():
    e = math.radians(ELEV)
    fwd = -np.array([0, math.sin(e), math.cos(e)])           # looking down towards -z
    pos = LOOK - fwd * DIST
    right = np.array([1.0, 0, 0]); up = np.cross(right, fwd)
    return pos, right, up, fwd


def wave(x, z, t):
    r = np.hypot(x, z)
    return AMP * np.sin(2 * np.pi * (r / LAM - t / PER)) * np.exp(-r / 14)


def wave_grad(x, z, t):
    r = np.hypot(x, z) + 1e-9
    k = 2 * np.pi / LAM; ph = 2 * np.pi * (r / LAM - t / PER)
    dr = AMP * np.exp(-r / 14) * (k * np.cos(ph) - np.sin(ph) / 14)
    return dr * x / r, dr * z / r


def water(t):
    """Per pixel: distance to the water along the ray, and its shade 0..1."""
    pos, right, up, fwd = cam()
    jj, ii = np.mgrid[0:H, 0:W] + 0.5
    d = fwd[None, None] * FOC + right[None, None] * (ii - W / 2)[..., None] - up[None, None] * (jj - H / 2)[..., None]
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    s = (0 - pos[1]) / d[..., 1]                              # the flat plane, then refine onto the waves
    for _ in range(6):
        p = pos + d * s[..., None]
        h = wave(p[..., 0], p[..., 2], t)
        s = s + (h - p[..., 1]) / d[..., 1] * 0.8
    p = pos + d * s[..., None]
    gx, gz = wave_grad(p[..., 0], p[..., 2], t)
    n = np.stack([-gx, np.ones_like(gx), -gz], -1); n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([-0.5, 0.45, 0.75]); L /= np.linalg.norm(L)
    shade = np.clip(0.5 + 4.0 * ((n @ L) - L[1]), 0, 1)       # tilt towards the light = bright
    return s, shade


RISE, TURNF, SINK = 18, 48, 18            # frames: rising, one turn, sinking (TURNS turns in between)
DEPTH = 5.0                              # how far under the teapot starts and ends


def loop_frames():
    return RISE + TURNS * TURNF + SINK


def teapot_pose(f):
    """Height offset and yaw (deg) for frame f: rise, TURNS turns of TURNF frames each, sink."""
    b = RISE + TURNS * TURNF
    if f < RISE: k = f / RISE; return -DEPTH * (1 - k) ** 1.5, 0.0
    if f < b: return 0.0, 360.0 * ((f - RISE) % TURNF) / TURNF
    k = (f - b) / SINK; return -DEPTH * k ** 1.5, 0.0


def teapot(f, t):
    """Per pixel: distance, checker colour, part id (-1 none)."""
    dy, yaw = teapot_pose(f)
    dy += BASEY + wave(0, 0, t) * 0.7                                # bob on the centre of the waves
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    pos, right, up, fwd = cam()
    Z = np.full((H, W), np.inf); col = np.zeros((H, W), np.uint8); pid = -np.ones((H, W), int)
    jj, ii = np.mgrid[0:H, 0:W] + 0.5
    SC = TEASCALE
    for pi_, p in enumerate(PARTS):
        V = p.V * SC
        V = np.stack([V[:, 0] * c + V[:, 2] * s_, V[:, 1] + dy, -V[:, 0] * s_ + V[:, 2] * c], 1)
        rel = V - pos; dz = rel @ fwd
        sx = W / 2 + FOC * (rel @ right) / dz; sy = H / 2 - FOC * (rel @ up) / dz
        for q, colr, _ in p.Q:
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                X, Y, D = sx[list(tri)], sy[list(tri)], dz[list(tri)]
                x0, x1 = max(0, int(X.min())), min(W, int(X.max()) + 2)
                y0, y1 = max(0, int(Y.min())), min(H, int(Y.max()) + 2)
                if x0 >= x1 or y0 >= y1: continue
                den = (Y[1] - Y[2]) * (X[0] - X[2]) + (X[2] - X[1]) * (Y[0] - Y[2])
                if abs(den) < 1e-12: continue
                px, py = ii[y0:y1, x0:x1], jj[y0:y1, x0:x1]
                l0 = ((Y[1] - Y[2]) * (px - X[2]) + (X[2] - X[1]) * (py - Y[2])) / den
                l1 = ((Y[2] - Y[0]) * (px - X[2]) + (X[0] - X[2]) * (py - Y[2])) / den
                l2 = 1 - l0 - l1
                ins = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
                d = l0 * D[0] + l1 * D[1] + l2 * D[2]
                zz = Z[y0:y1, x0:x1]; win = ins & (d < zz)
                zz[win] = d[win]; col[y0:y1, x0:x1][win] = colr; pid[y0:y1, x0:x1][win] = pi_
    # distance along the ray from the camera depth: scale by the ray's length per unit depth
    ray = np.sqrt(1 + ((ii - W / 2) ** 2 + (jj - H / 2) ** 2) / FOC ** 2)
    return Z * ray, col, pid


def frame(f):
    t = f
    ws, shade = water(t)
    if DITHER: img = (shade > BAYER[np.arange(H)[:, None] % 4, np.arange(W)[None] % 4]).astype(np.uint8)   # 1 = lit
    else:
        haze = np.clip((ws - HAZE0) / (HAZE1 - HAZE0), 0, 1)          # far water fades to light
        img = (shade * (1 - haze) + haze > np.where(haze > 0, BAYER[np.arange(H)[:, None] % 4, np.arange(W)[None] % 4], 0.5)).astype(np.uint8)
    tz, col, pid = teapot(f, t)
    show = tz < ws
    pid = np.where(show, pid, -1)
    img[show] = col[show]
    # outline: a teapot pixel next to water, or next to another part, is drawn dark
    edge = np.zeros_like(show)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(np.roll(pid, dy, 0), dx, 1)
        edge |= (pid >= 0) & (nb != pid) & ((nb < 0) | (nb > pid))
    img[edge] = 0
    ring = np.zeros_like(show)                               # and the water touching it, so it stands out
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        ring |= (pid < 0) & (np.roll(np.roll(pid, dy, 0), dx, 1) >= 0)
    img[ring] = 0
    return img


if __name__ == "__main__":
    fs = [frame(f) for f in range(NF)]
    big = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fs]
    big[0].save(os.path.join(HERE, "teawave-model.gif"), save_all=True, append_images=big[1:], duration=80, loop=0)
    sheet = Image.new("L", (W * 4 * 2 + 4, H * 4 * 2 + 4), 128)
    for k, f in enumerate((10, 30, 45, 85)): sheet.paste(big[f], ((k % 2) * (W * 4 + 4), (k // 2) * (H * 4 + 4)))
    sheet.save(os.path.join(HERE, "teawave-sheet.png"))
    print(NF, "frames")
