#!/usr/bin/env python3
"""Station: a pre-rendered, dynamically rotated sprite (the Wing Commander idea) for the fx-7000G.

An original space station: a hub on a long spine, a ring on three spokes with modules round it, a
docking frame on top and two solar wings at the bottom. Its spin about its own axis is pre-rendered
(NV views over the 120 degrees after which the three spokes repeat), 1 bit plus a mask, on an S x S
canvas. At run time the view is rolled to any angle by

    a quarter turn (pre-built: the view is stored at 0 and 90 degrees), then three shears (Paeth):
    x-shear by -tan(t/2), y-shear by sin(t), x-shear by -tan(t/2), |t| <= 45 degrees.

Each shear moves whole rows (or columns) by an integer offset, so it is exact: no holes, no doubled
pixels, the "offset lines that fit together". Natively, an x-shear on column bytes is: per 8-row band,
for each distinct row offset, LDM 8 columns from (x - offset) [an address], AND the rows that use it,
OR in. The y-shear is the same after an 8 x 8 transpose. This model does the shears pixel by pixel
with exactly those integer offsets, so it defines what the native code must produce.

1 = dark pixel (space is dark, the lit station light). All original."""
import math
import numpy as np

S = 56                                   # canvas (7 x 7 blocks of 8 x 8); the station fits a circle of radius ~24
NV = 16                                  # spin views over 120 degrees
SS = 3                                   # supersampling when pre-rendering


# ------------------------------------------------------------------ the 3D model (signed distances)
def sd_torus(p, R, r):
    q = np.stack([np.hypot(p[0], p[2]) - R, p[1]])
    return np.hypot(q[0], q[1]) - r


def sd_cyl_y(p, r, h):                   # capped cylinder along y, radius r, half height h
    d0 = np.hypot(p[0], p[2]) - r; d1 = np.abs(p[1]) - h
    return np.minimum(np.maximum(d0, d1), 0) + np.hypot(np.maximum(d0, 0), np.maximum(d1, 0))


def sd_box(p, b):
    q = [np.abs(p[i]) - b[i] for i in range(3)]
    out = np.sqrt(sum(np.maximum(qi, 0) ** 2 for qi in q))
    return out + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0)


def rot_y(p, a):
    c, s = math.cos(a), math.sin(a)
    return np.stack([c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2]])


def station(p, spin):
    """Distance to the station spun by `spin` radians about its y axis."""
    p = rot_y(p, spin)
    d = sd_torus(p, 0.78, 0.11)                                         # the ring
    d = np.minimum(d, sd_cyl_y(p, 0.21, 0.18))                           # the hub
    d = np.minimum(d, sd_cyl_y(p - np.array([0, 0.26, 0])[:, None], 0.14, 0.08))
    d = np.minimum(d, sd_cyl_y(p, 0.07, 0.95))                          # the spine
    for k in range(3):                                                   # three spokes
        q = rot_y(p, 2 * math.pi * k / 3)
        d = np.minimum(d, sd_box(q - np.array([0.47, 0, 0])[:, None], (0.31, 0.05, 0.05)))
    for k in range(12):                                                  # modules round the ring
        q = rot_y(p, 2 * math.pi * k / 12 + 0.26)
        size = (0.08, 0.07, 0.13) if k % 2 else (0.07, 0.15, 0.07)
        d = np.minimum(d, sd_box(q - np.array([0.78, 0, 0])[:, None], size))
    top = p - np.array([0, 0.9, 0])[:, None]                             # the docking frame
    d = np.minimum(d, np.maximum(sd_box(top, (0.2, 0.07, 0.2)), -sd_box(top, (0.12, 0.2, 0.12))))
    for sx in (-1, 1):                                                   # two solar wings
        w = p - np.array([sx * 0.42, -0.78, 0])[:, None]
        d = np.minimum(d, sd_box(w, (0.32, 0.14, 0.02)))
        d = np.minimum(d, sd_box(p - np.array([sx * 0.07, -0.78, 0])[:, None], (0.07, 0.03, 0.03)))
    return d


# ------------------------------------------------------------------ pre-rendering a view
TILT = math.radians(28)                  # we see the station from a little above its ring plane
LIGHT = np.array([-0.55, 0.65, 0.52]); LIGHT /= np.linalg.norm(LIGHT)
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16


def render_view(spin, size=S, scale=24.0, sdf=None, tilt=None, ao=False, light=None, basis=None):
    """-> (ink, mask) as size x size 0/1 arrays: ink 1 = dark; mask 1 = the station covers it.
    basis: (right, up, fwd) of the orthographic camera (default: tilted about x by `tilt`)."""
    n = size * SS
    ys, xs = np.mgrid[0:n, 0:n]
    u = (xs + 0.5) / SS - size / 2; v = size / 2 - (ys + 0.5) / SS
    sdf = sdf or station; tilt = TILT if tilt is None else tilt
    ct, st = math.cos(tilt), math.sin(tilt)
    # orthographic camera, tilted about x
    right = np.array([1.0, 0, 0]); up = np.array([0, ct, -st]); fwd = np.array([0, -st, -ct])
    if basis is not None: right, up, fwd = (np.asarray(b, float) for b in basis)
    pos = -fwd * 3.0
    o = pos[:, None] + right[:, None] * (u.reshape(-1) / scale) + up[:, None] * (v.reshape(-1) / scale)
    t = np.zeros(o.shape[1]); hit = np.zeros(o.shape[1], bool)
    for _ in range(96):
        p = o + fwd[:, None] * t
        dd = sdf(p, spin)
        hit |= dd < 1e-3
        t = np.where(hit, t, t + np.maximum(dd, 1e-3))
    hit &= t < 6
    p = o + fwd[:, None] * t
    e = 1e-3; nrm = []
    for i in range(3):
        dp = np.zeros((3, 1)); dp[i] = e
        nrm.append(sdf(p + dp, spin) - sdf(p - dp, spin))
    nrm = np.stack(nrm); nrm /= np.linalg.norm(nrm, axis=0) + 1e-9
    L = LIGHT if light is None else np.asarray(light) / np.linalg.norm(light)
    lam = np.clip((nrm * L[:, None]).sum(0), 0, 1)
    if ao:                                                               # cavities darker: open space along the normal
        occ = sum(np.clip(sdf(p + nrm * h, spin) / h, 0, 1) for h in (0.05, 0.1, 0.2)) / 3
        lam = np.where(occ < 0.55, 0, lam * occ ** 2)                    # deep cavities: black
    lam = lam.reshape(n, n); hit = hit.reshape(n, n)
    # down to size: coverage and brightness per pixel
    cov = hit.reshape(size, SS, size, SS).mean((1, 3))
    br = (lam * hit).reshape(size, SS, size, SS).sum((1, 3)) / np.maximum(hit.reshape(size, SS, size, SS).sum((1, 3)), 1)
    mask = cov >= 0.3
    # three tones only (black, 50% checker, white), so the art survives rotation
    lvl = np.where(br > 0.6, 2, np.where(br > 0.28, 1, 0))
    yy, xx = np.mgrid[0:size, 0:size]
    xs_ = np.minimum(xx, size - 1 - xx)                                  # (mirror-symmetric checker: a views'
    light = np.where(lvl == 2, 1, np.where(lvl == 1, (xs_ + yy) & 1, 0))   #  mirror is then exactly another view)
    inner = mask.copy()                                                  # a lit rim round the silhouette, so the
    inner[1:-1, 1:-1] = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    light = np.where(mask & ~inner.astype(bool), 1, light)             # shadowed side doesn't vanish into space
    ink = np.where(mask, 1 - light, 1)
    return ink.astype(np.uint8), mask.astype(np.uint8)


def views():
    """NV spin views, each also pre-turned by 90 degrees: {(k, q): (ink, mask)} for q in 0, 1."""
    out = {}
    for k in range(NV):
        ink, mask = render_view(2 * math.pi / 3 * k / NV)
        out[k, 0] = (ink, mask)
        out[k, 1] = (np.rot90(ink, -1).copy(), np.rot90(mask, -1).copy())     # a quarter turn clockwise
    return out


# ------------------------------------------------------------------ the run-time rotation (exact shears)
def offsets_x(t, n=S):                   # x-shear: row y moves right by round(-tan(t/2) (y - c))
    a = -math.tan(t / 2); c = (n - 1) / 2
    return [int(math.floor(a * (y - c) + 0.5)) for y in range(n)]


def offsets_y(t, n=S):                   # y-shear: column x moves down by round(sin(t) (x - c))
    b = math.sin(t); c = (n - 1) / 2
    return [int(math.floor(b * (x - c) + 0.5)) for x in range(n)]


def shear_x(img, off, fill):
    out = np.full_like(img, fill)
    n = img.shape[1]
    for y, o in enumerate(off):
        if o >= 0: out[y, o:] = img[y, :n - o] if o else img[y]
        else: out[y, :n + o] = img[y, -o:]
    return out


def shear_y(img, off, fill):
    return shear_x(img.T, off, fill).T


def rotate(ink, mask, t):
    """Roll by t radians (|t| <= 45 degrees) with three exact shears; ink outside the mask is space."""
    ox, oy = offsets_x(t), offsets_y(t)
    m = shear_x(shear_y(shear_x(mask, ox, 0), oy, 0), ox, 0)
    i = shear_x(shear_y(shear_x(ink, ox, 1), oy, 1), ox, 1)
    return i, m


def roll(vs, k, angle_deg):
    """View k rolled by any angle: the nearest quarter turn pre-built (0 / 90, the others flipped), the rest sheared."""
    a = (angle_deg + 45) % 360 - 45                  # -45 .. 315
    q = int((a + 45) // 90) % 4
    rest = math.radians(a - 90 * q)
    ink, mask = vs[k, q % 2]
    if q >= 2: ink, mask = ink[::-1, ::-1].copy(), mask[::-1, ::-1].copy()   # a half turn: both axes reversed
    return rotate(ink, mask, -rest)


# ------------------------------------------------------------------ the scene
W, H = 96, 64


def stars(seed=7, n=60):
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(0, W)), int(rng.integers(0, H)), int(rng.integers(1, 4))) for _ in range(n)]


def scene(vs, k, angle, sx, sy, stars_, drift):
    """Space (dark) with stars drifting by `drift` (a roll of the view moves them too), the station at (sx, sy)."""
    px = np.ones((H, W), np.uint8)
    c = math.cos(math.radians(angle)); s = math.sin(math.radians(angle))
    for x, y, sp in stars_:                                                # stars turn with the roll
        X, Y = x - W / 2, y - H / 2
        xr, yr = (c * X - s * Y + W / 2 + drift * sp) % W, (s * X + c * Y + H / 2) % H
        px[int(yr), int(xr)] = 0
    ink, mask = roll(vs, k, angle)
    x0, y0 = sx - S // 2, sy - S // 2
    for y in range(S):
        for x in range(S):
            X, Y = x0 + x, y0 + y
            if mask[y, x] and 0 <= X < W and 0 <= Y < H: px[Y, X] = ink[y, x]
    return px


def to_image(px, scale=3):
    from PIL import Image
    im = Image.fromarray(((1 - px) * 255).astype(np.uint8), "L")
    return im.resize((px.shape[1] * scale, px.shape[0] * scale), Image.NEAREST)


def demo(out="station-model.gif", n=192):
    vs = views(); st = stars(); frames = []
    for i in range(n):
        k = (i // 2) % NV                                                  # spinning (2 frames a view)
        angle = 70 * math.sin(2 * math.pi * i / n) + 20 * math.sin(6 * math.pi * i / n)   # banking
        sx = 48 + round(10 * math.sin(2 * math.pi * i / n + 1))
        frames.append(to_image(scene(vs, k, angle, sx, 30, st, i * 0.5)).convert("P"))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=60, loop=0, optimize=False)
    print(f"{len(frames)} frames -> {out}")


if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    demo()
