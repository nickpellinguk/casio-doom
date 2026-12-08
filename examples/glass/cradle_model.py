"""Newton's cradle: five chrome balls on V strings in a frame, ray traced to 1 bit.

The balls reflect the sky, the checkered floor and each other (a few bounces).
Rails and strings are drawn as projected lines; the balls are drawn over them.
Everything is mirror-symmetric about x = 0, and the screen's centre line.
"""
import math
import numpy as np

R = 1.0                         # ball radius
NB = 5
XS = [2 * R * (i - (NB - 1) / 2) for i in range(NB)]
P, LS = 5.2, 3.0                # pivot height, string length (pivot to ball centre)
D = 1.3                         # rails at z = +-D
WX = 6.6                        # uprights at x = +-WX
CHECK = 1.6
EYE = (0.0, 3.6, -11.5)
PITCH, FOV = -3.0, 60.0
DEPTH = 3
RIM = .4
TX, TZ = 8.0, 3.0


def ball_centres(th_left, th_right):
    out = []
    for i, x in enumerate(XS):
        th = th_left if i == 0 else th_right if i == NB - 1 else 0.0
        out.append((x + LS * math.sin(th), P - LS * math.cos(th), 0.0))
    return out


def sky(d):
    """What a ball reflects above the horizon: a dark room with a bright window band."""
    return 1 if .3 < d[1] < .7 else 0

WALL = 1                          # the backdrop seen directly (white: dark balls stand out)


def floor(p, d):
    t = -p[1] / d[1]; x, z = p[0] + t * d[0], p[2] + t * d[2]
    if abs(x) > TX or z > TZ or z < -TZ: return WALL        # off the table top
    return (math.floor(x / CHECK + .5) + math.floor(z / CHECK)) % 2


def trace(p, d, balls, depth=DEPTH, skip=-1):
    best, bi = 1e9, -1
    for i, c in enumerate(balls):
        if i == skip: continue
        ox, oy, oz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
        b = ox * d[0] + oy * d[1] + oz * d[2]; cc = ox * ox + oy * oy + oz * oz - R * R
        disc = b * b - cc
        if disc > 0 and b < 0:
            t = -b - math.sqrt(disc)
            if t < best: best, bi = t, i
    if bi < 0:
        if d[1] < 0: return floor(p, d) if depth == DEPTH else (1 if d[1] < -.2 else 0)   # reflected: bright floor, dark horizon
        return WALL if depth == DEPTH else sky(d)
    c = balls[bi]
    q = (p[0] + best * d[0], p[1] + best * d[1], p[2] + best * d[2])
    n = ((q[0] - c[0]) / R, (q[1] - c[1]) / R, (q[2] - c[2]) / R)
    dn = d[0] * n[0] + d[1] * n[1] + d[2] * n[2]
    if -dn < RIM: return 0                             # dark rim
    if depth == 0: return 0
    r = (d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1], d[2] - 2 * dn * n[2])
    return trace(q, r, balls, depth - 1, bi)


def camera(w, h):
    f = (w / 2) / math.tan(math.radians(FOV / 2))
    cp, sp = math.cos(math.radians(PITCH)), math.sin(math.radians(PITCH))
    def ray(i, j):
        x = (i + .5 - w / 2) / f; y = (h / 2 - (j + .5)) / f
        d = (x, y * cp + sp, cp - y * sp); l = math.sqrt(sum(v * v for v in d))
        return tuple(v / l for v in d)
    def proj(p):
        v = (p[0] - EYE[0], p[1] - EYE[1], p[2] - EYE[2])
        z = v[1] * sp + v[2] * cp; y = v[1] * cp - v[2] * sp
        return (w / 2 + f * v[0] / z - .5, h / 2 - f * y / z - .5)
    return ray, proj


def line(img, a, b, v):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
    for k in range(n + 1):
        x = a[0] + (b[0] - a[0]) * k / n; y = a[1] + (b[1] - a[1]) * k / n
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < img.shape[0] and 0 <= xi < img.shape[1]: img[yi, xi] = v


def render(th_left=0.0, th_right=0.0, w=96, h=63):
    """1 = white. Symmetric pixel grid: column i mirrors column w-1-i."""
    balls = ball_centres(th_left, th_right)
    ray, proj = camera(w, h)
    img = np.zeros((h, w), np.uint8)
    for i in range(w):
        for j in range(h):
            d = ray(i, j)
            img[j, i] = floor(EYE, d) if d[1] < 0 else WALL
    for s in (-1, 1):                                  # frame: rails, uprights
        line(img, proj((-WX, P, s * D)), proj((WX, P, s * D)), 0)
        for x in (-WX, WX): line(img, proj((x, P, s * D)), proj((x, 0, s * D)), 0)
    for c, x in zip(balls, XS):                        # V strings to the top of each ball
        for s in (-1, 1): line(img, proj((x, P, s * D)), proj(c), 0)
    for i in range(w):                                 # balls over everything
        for j in range(h):
            d = ray(i, j)
            v = trace(EYE, d, balls)
            hit = any(_hits(EYE, d, c) for c in balls)
            if hit: img[j, i] = v
    return img


def _hits(p, d, c):
    ox, oy, oz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    b = ox * d[0] + oy * d[1] + oz * d[2]; cc = ox * ox + oy * oy + oz * oz - R * R
    return b * b - cc > 0 and b < 0
