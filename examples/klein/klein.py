#!/usr/bin/env python3
"""Torus to Klein bottle: the float model (precalculated frames, shown XOR-filled on the calculator).

Every shape is a ring of circles: centre C(u) in the xz-plane, radius r(u), and the circle's plane
tilted by theta(u) about y (normal (sin t, 0, cos t)); the point at angle v is
    C + r (cos v e1 + sin v y),   e1 = (cos t, 0, -sin t).
The torus turns theta through 2 pi on the way round, so its last circle meets its first exactly.
The Klein bottle turns it through pi: the body rises, the neck bends over the top, down and back in
through the wall, and flares out inside to meet the base, so the closing circle meets the first one
mirrored (v -> pi - v) and from the other side: the inside's lines run on into the outside's checks.

Story: the torus spins; it is snipped; the tube opens and the neck reaches over, threads through the
wall and rejoins inside; the Klein bottle spins.
"""
import math
import numpy as np

W, H = 96, 64
NU, NV = 720, 160
PI = math.pi


def smooth(t): t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the shapes, as (C, r, theta) along u

def torus(u, gap=0.0):
    """Ring of circles round a circle of radius R in the xz-plane; gap opens it at phi = 0 (the snip)."""
    R, rho = 1.25, 0.5
    phi = gap / 2 + u * (2 * PI - gap)
    C = np.stack([R - R * np.cos(phi), np.zeros_like(u), R * np.sin(phi)], -1) + [-R, 0, 0]
    return C, np.full_like(u, rho), phi


def klein_keys():
    """Key circles of the bottle, one lap (x, z, r, theta); the lap closes with theta + pi."""
    return [
        (0.00, -1.00, 0.95, 0.0),       # base: the body starts up from the curl
        (0.00, -0.40, 1.10, 0.0),
        (0.00, 0.30, 0.90, 0.0),        # the body narrows
        (0.00, 0.85, 0.45, 0.0),        # into the neck
        (0.05, 1.40, 0.30, 0.25),
        (0.60, 1.95, 0.30, 1.25),       # over the top
        (1.35, 1.92, 0.30, 2.05),
        (1.88, 1.40, 0.30, 2.80),
        (1.98, 0.60, 0.30, 3.14),       # down the outside
        (1.80, -0.10, 0.30, 3.65),
        (1.20, -0.42, 0.30, 4.45),      # in through the wall
        (0.55, -0.45, 0.30, 4.65),
        (0.08, -0.62, 0.34, 3.80),
        (0.00, -0.95, 0.50, 3.14),      # down the middle
        (0.00, -1.28, 0.78, 3.14),      # flaring
        (0.00, -1.36, 0.92, 3.14),      # the curl round the bottom
    ]


def spline(keys, u):
    """Closed Catmull-Rom through the keys (theta gains pi a lap), resampled by the centre's arc length."""
    k = np.array(keys, float); n = len(k)
    lap = np.array([0, 0, 0, PI])
    ext = np.concatenate([k[-2:] - lap, k, k[:3] + lap])        # 2 before, 3 after
    t = np.linspace(0, n, 4000)
    i = np.minimum(t.astype(int), n - 1); f = (t - i)[:, None]
    p0, p1, p2, p3 = ext[i + 1], ext[i + 2], ext[i + 3], ext[i + 4]
    c = 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f**2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f**3)
    d = np.sqrt(np.diff(c[:, 0])**2 + np.diff(c[:, 1])**2 + np.diff(c[:, 2])**2)       # along the surface
    s = np.concatenate([[0], np.cumsum(d)]); s /= s[-1]
    return [np.interp(u, s, c[:, j]) for j in range(4)]


def klein(u, apart=0.0):
    """The bottle; apart > 0 holds the neck outside the body and the ends open (before the join)."""
    x, z, r, th = spline(klein_keys(), u)
    s = np.clip((u - 0.56) / 0.12, 0, 1)
    s = s * s * (3 - 2 * s)
    x = x + apart * 1.3 * s                       # the last stretch held out to the right
    z = z - apart * 0.35 * np.clip((u - 0.80) / 0.2, 0, 1)
    th = th + apart * (PI / 2) * s * 0          # (tilt unchanged)
    r = r * (1 - 0.25 * apart * np.clip((u - 0.92) / 0.08, 0, 1))
    C = np.stack([x, np.zeros_like(u), z], -1)
    return C, r, th


def blend(A, B, t):
    t = smooth(t)
    return tuple((1 - t) * a + t * b for a, b in zip(A, B))


# ---------------------------------------------------------------- the story

OPEN, SNIP, REACH, JOIN, END = 24, 36, 66, 86, 130


def shape(f, u):
    if f < OPEN: return torus(u)
    if f < SNIP: return torus(u, gap=1.5 * smooth((f - OPEN) / (SNIP - OPEN)))
    if f < REACH: return blend(torus(u, gap=1.5), klein(u, apart=1.0), (f - SNIP) / (REACH - SNIP))
    if f < JOIN: return klein(u, apart=1 - smooth((f - REACH) / (JOIN - REACH)))
    return klein(u)


def camera(f):
    """Yaw about z: the torus spins most of a turn, then the view settles square to the bottle's profile
    (its loop in the picture plane) and rocks gently once it has joined."""
    if f < SNIP: yaw = 0.3 + (2 * PI - 0.75) * f / SNIP
    else: yaw = 2 * PI - 0.45 + 0.45 * smooth((f - SNIP) / 30)
    if f > JOIN: yaw += 0.55 * math.sin((f - JOIN) / 9) * smooth((f - JOIN) / 12)
    return yaw, 0.22


def surface(f):
    u = np.linspace(0, 1, NU)
    v = np.linspace(0, 2 * PI, NV, endpoint=False)
    C, r, th = shape(f, u)
    e1 = np.stack([np.cos(th), np.zeros_like(th), -np.sin(th)], -1)
    ey = np.array([0.0, 1.0, 0.0])
    cv, sv = np.cos(v), np.sin(v)
    P = C[:, None, :] + r[:, None, None] * (cv[None, :, None] * e1[:, None, :] + sv[None, :, None] * ey)
    return u, v, P, r, th


def project(f, P):
    yaw, pitch = camera(f)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    x, y, z = P[..., 0], P[..., 1], P[..., 2] - 0.2
    x, y = cy * x - sy * y, sy * x + cy * y                 # yaw about z
    y, z = cp * y - sp * z, sp * y + cp * z                 # pitch about x
    d = 6.0 + y                                             # depth (camera at y = -6)
    f_ = 92.0 * W / 96
    return W / 2 + f_ * x / d, H / 2 - f_ * z / d, d


def pattern(u, v, outside):
    """Outside: a checkerboard, 18 along x 8 around. Inside: four helices, two each way."""
    chk = ((np.floor(u * 22).astype(int) + np.floor(v / (2 * PI) * 8).astype(int)) & 1) == 0
    w = 0.34
    lines = np.zeros_like(chk)
    for c, s in ((0, 1), (PI, 1), (PI / 2, -1), (3 * PI / 2, -1)):
        a = np.mod(v - s * 2 * PI * 1.0 * u - c + PI, 2 * PI) - PI
        lines |= np.abs(a) < w
    # outside: checks (True = black square); inside: black with white lines
    return np.where(outside, chk, ~lines)


def frame(f, ss=3):
    """One frame, 96x64 booleans (True = black), from a supersampled z-buffered point splat."""
    u, v, P, r, th = surface(f)
    if f > JOIN:                                         # a cutaway window in the front of the body
        w = smooth((f - JOIN) / 14)
        body = ((th < 0.3) & (r > 0.55))[:, None]
        cut = body & (P[..., 1] < -0.1) & (P[..., 2] < 0.45) & (P[..., 2] > 0.45 - 1.35 * w)
        P = np.where(cut[..., None], np.nan, P)
    sx, sy, d = project(f, P)
    # outward normal by differences, and which side faces the eye
    Pu = np.roll(P, -1, 0) - np.roll(P, 1, 0); Pu[0] = P[1] - P[0]; Pu[-1] = P[-1] - P[-2]
    Pv = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    n = np.cross(Pu, Pv)
    yaw, pitch = camera(f)
    cy, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    eye = np.array([0.0, -6.0, 0.0])                    # eye in camera space -> back to object space
    ex, ey_, ez = eye
    ey2, ez2 = cp * ey_ + sp * ez, -sp * ey_ + cp * ez
    ex3, ey3 = cy * ex + sy_ * ey2, -sy_ * ex + cy * ey2
    eyeo = np.array([ex3, ey3, ez2 + 0.2])
    outside = (n * (eyeo - P)).sum(-1) < 0
    col = pattern(u[:, None] + 0 * v[None, :], v[None, :] + 0 * u[:, None], outside)
    HS, WS = H * ss, W * ss
    xi = np.floor(np.nan_to_num(sx, nan=-9) * ss).astype(int); yi = np.floor(np.nan_to_num(sy, nan=-9) * ss).astype(int)
    ok = np.isfinite(sx) & np.isfinite(sy) & (xi >= 0) & (xi < WS) & (yi >= 0) & (yi < HS)
    xi, yi, dd, cc = xi[ok], yi[ok], d[ok], col[ok]
    zb = np.full((HS, WS), np.inf); cb = np.zeros((HS, WS), bool)
    o = np.argsort(-dd)                                 # far first: near ones overwrite
    zb[yi[o], xi[o]] = dd[o]; cb[yi[o], xi[o]] = cc[o]
    # fill pinholes: a background pixel with surface on both sides takes a neighbour
    for _ in range(2):
        bg = np.isinf(zb)
        for dy, dx in ((0, 1), (1, 0)):
            a = np.roll(np.roll(zb, dy, 0), dx, 1); b = np.roll(np.roll(zb, -dy, 0), -dx, 1)
            fill = bg & ~np.isinf(a) & ~np.isinf(b) & (np.abs(a - b) < 0.3)
            zb[fill] = np.minimum(a, b)[fill]
            cb[fill] = np.roll(np.roll(cb, dy, 0), dx, 1)[fill]
    # down to 96x64: majority, then a black outline where surface meets background or a depth step
    img = cb.reshape(H, ss, W, ss).mean((1, 3)) > 0.5
    surf = (~np.isinf(zb)).reshape(H, ss, W, ss).mean((1, 3)) > 0.4
    z = np.where(np.isinf(zb), 99.0, zb).reshape(H, ss, W, ss).min((1, 3))
    edge = np.zeros_like(surf)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(np.roll(surf, dy, 0), dx, 1); nz = np.roll(np.roll(z, dy, 0), dx, 1)
        edge |= surf & (~nb | (nz - z > 0.6))
    return np.where(surf, img | edge, False)


def xor_cost(img):
    """Edge-flag bytes of a frame stored for an XOR fill: per 8-row band, the column bytes that change."""
    b = np.packbits(img.reshape(8, 8, W).transpose(0, 2, 1), axis=2)[..., 0]     # band, column -> byte
    e = b ^ np.concatenate([np.zeros((8, 1), np.uint8), b[:, :-1]], 1)
    return int((e != 0).sum())


if __name__ == "__main__":
    import sys
    from PIL import Image
    frs = [frame(f) for f in range(END)]
    cost = [xor_cost(f) for f in frs]
    print("edge bytes per frame: mean", round(sum(cost) / len(cost)), "max", max(cost), "total", sum(cost))
    out = sys.argv[1] if len(sys.argv) > 1 else "klein-model.gif"
    ims = [Image.fromarray(np.where(f, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frs]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)
    cols = 10; sel = frs[::max(1, len(frs) // 40)][:40]; rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("L", (cols * 100, rows * 68), 128)
    for i, f in enumerate(sel):
        sheet.paste(Image.fromarray(np.where(f, 0, 255).astype(np.uint8)), ((i % cols) * 100 + 2, (i // cols) * 68 + 2))
    sheet.resize((cols * 200, rows * 136), Image.NEAREST).save(out.replace(".gif", ".png"))
