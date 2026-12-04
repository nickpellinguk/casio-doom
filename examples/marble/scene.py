"""The marble run as a 3D scene, rendered offline to a 1-bit isometric background (192 x 64).

The track is a graph. Nodes are dimples (bowls the marble settles in) and T-junctions; edges are
curved half-pipe channels between them. One edge is a spiral that winds down to a hole and drops
the marble to a lower level. Everything is point-splatted into a z-buffer, Lambert-shaded and
ordered-dithered, with black outlines at depth breaks.

World: x right-and-down the screen, -y right-and-up, z up. Isometric projection below.
"""
import numpy as np

SW, SH = 192, 64
K = 3.5                                   # pixels per world unit across
OX, OY = 8, 24                           # screen position of the world origin
R = 1.4                                   # channel radius
LIGHT = np.array([-0.4, 0.5, 1.0]); LIGHT /= np.linalg.norm(LIGHT)
VIEW = np.array([1.0, -1.0, 1.0]); VIEW /= np.linalg.norm(VIEW)     # toward the viewer

# nodes: name -> (x, y, z, kind)
NODES = {
    "start": (0, 0, 9, "dimple"),
    "t1":    (7, 0, 7.5, "junction"),
    "dead":  (9, -6, 7.5, "dimple"),       # a side branch that just stops you
    "top":   (14, 1, 6, "dimple"),         # above the spiral
    "pit":   (19, -6, 0.5, "dimple"),      # where the hole drops you
    "t2":    (25, -9, 0.5, "junction"),
    "low":   (28, -3, -1.5, "dimple"),
    "goal":  (33, -17, 0.5, "dimple"),
}
# edges: (a, b, control points between, kind). kind "spiral" winds down around b's column.
EDGES = [
    ("start", "t1", [(3.5, 1.5, 8.4)], "channel"),
    ("t1", "dead", [(8.5, -3, 7.5)], "channel"),
    ("t1", "top", [(10.5, 2.5, 6.8)], "channel"),
    ("top", "pit", [], "spiral"),
    ("pit", "t2", [(22, -8.5, 0.5)], "channel"),
    ("t2", "low", [(27.5, -6, -0.6)], "channel"),
    ("t2", "goal", [(29, -14, 0.5)], "channel"),
]


def project(p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return OX + K*(x - y), OY + K*0.5*(x + y) - K*z, x + y + z     # column, row, depth (bigger = nearer)


def spline(pts, n=200):
    """Catmull-Rom through pts."""
    P = np.array(pts, dtype=float)
    P = np.vstack([2*P[0] - P[1], P, 2*P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5*((2*p1) + (-p0 + p2)*t + (2*p0 - 5*p1 + 4*p2 - p3)*t*t + (-p0 + 3*p1 - 3*p2 + p3)*t**3))
    out.append(P[-2])
    return np.array(out)


def edge_path(a, b, ctrl, kind):
    A, B = np.array(NODES[a][:3], float), np.array(NODES[b][:3], float)
    if kind == "spiral":                   # 1.5 turns down around a column beside the pit
        c = (A + B)/2; c[2] = 0
        rad = 3.0; turns = 1.5
        t = np.linspace(0, 1, 600)
        a0 = np.arctan2(A[1] - c[1], A[0] - c[0])
        ang = a0 - 2*np.pi*turns*t
        z = A[2] + (B[2] + 1.5 - A[2])*t
        path = np.stack([c[0] + rad*np.cos(ang), c[1] + rad*np.sin(ang), z], 1)
        return np.vstack([np.linspace(A, path[0], 40), path])
    return spline([A] + [np.array(c, float) for c in ctrl] + [B])


def splat(points, normals, zb, nb):
    sx, sy, d = project(points)
    ix, iy = np.round(sx).astype(int), np.round(sy).astype(int)
    ok = (ix >= 0) & (ix < SW) & (iy >= 0) & (iy < SH)
    for x, y, dd, n in zip(ix[ok], iy[ok], d[ok], normals[ok]):
        if dd > zb[y, x]: zb[y, x] = dd; nb[y, x] = n


def channel(path, zb, nb, lip=True):
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    up = np.array([0, 0, 1.0])
    S = np.cross(T, up); S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-9
    U = np.cross(S, T)
    for a in np.linspace(-np.pi/2, np.pi/2, 40):          # the U, inside (normal toward the axis)
        off = R*(np.sin(a)[None]*S - np.cos(a)*U)
        splat(path + off, -off/R, zb, nb)
    if lip:
        for sgn in (-1, 1):                               # flat rims either side
            for w in np.linspace(0, 0.5, 5):
                splat(path + sgn*(R + w)*S, np.tile(up, (len(path), 1)), zb, nb)
        for sgn in (-1, 1):                               # outer walls, down a little
            for h in np.linspace(0, 1.8, 12):
                p = path + sgn*(R + 0.5)*S - h*U
                splat(p, sgn*S, zb, nb)


def bowl(c, zb, nb, hole=False):
    c = np.array(c, float)
    for a in np.linspace(0, np.radians(80), 30):
        for b in np.linspace(0, 2*np.pi, 90, endpoint=False):
            n = np.array([np.sin(a)*np.cos(b), np.sin(a)*np.sin(b), -np.cos(a)])
            if hole and a < 0.5: continue
            splat((c + 1.6*n)[None] + np.array([0, 0, 1.6*np.cos(np.radians(80))]), (-n)[None], zb, nb)
    for b in np.linspace(0, 2*np.pi, 120, endpoint=False):           # rim deck
        for w in np.linspace(1.6*np.sin(np.radians(80)), 2.4, 4):
            splat((c + np.array([w*np.cos(b), w*np.sin(b), 1.6*np.cos(np.radians(80))]))[None], np.array([[0, 0, 1.0]]), zb, nb)


BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])/16 + 1/32


def render():
    zb = np.full((SH, SW), -1e9); nb = np.zeros((SH, SW, 3))
    for a, b, ctrl, kind in EDGES:
        channel(edge_path(a, b, ctrl, kind), zb, nb)
    for name, (x, y, z, kind) in NODES.items():
        bowl((x, y, z), zb, nb, hole=(name == "top"))
    img = np.ones((SH, SW), dtype=int)
    rng = np.random.default_rng(5)
    for _ in range(70): img[rng.integers(0, SH), rng.integers(0, SW)] = 0
    lit = zb > -1e8
    shade = np.clip((nb @ LIGHT)*0.8 + 0.25, 0, 1)
    chk = (np.arange(SH)[:, None] + np.arange(SW)[None]) & 1
    tone = np.where(shade > 0.72, 0, np.where(shade > 0.42, chk, 1))      # white, checker, black
    img[lit] = tone[lit]
    # outlines where depth jumps
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nz = np.roll(np.roll(zb, dy, 0), dx, 1)
        edge = lit & (nz < zb - 1.2)
        img[edge] = 1
    return img


if __name__ == "__main__":
    import os
    from PIL import Image
    img = render()
    im = Image.new("L", (SW, SH)); im.putdata([30 if v else 210 for r in img for v in r])
    im = im.resize((SW*4, SH*4), Image.NEAREST)
    out = Image.new("L", (SW*4 + 8, SH*4), 128)
    out.paste(im.crop((0, 0, 384, SH*4)), (0, 0)); out.paste(im.crop((384, 0, SW*4, SH*4)), (392, 0))
    out.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "out", "marble-previs.png"))
