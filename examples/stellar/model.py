#!/usr/bin/env python3
"""A tumbling stellated polyhedron (Escher's solid; SHAPE = "dodecahedron" for the small stellated dodecahedron) as a recorded vector XOR-fill animation: the model.

Per frame, offline:
  - the 32 points (20 dodecahedron corners, 12 spike tips) rotated and projected;
  - hidden lines, exactly: every edge with a front face is split where it crosses another such edge
    (the crossing is a point named by the two edges), and each piece is kept if its midpoint is not
    behind a nearer face;
  - each kept piece looks a little to either side to see which face (or the background) is there:
    black against white -> a SINGLE edge (a fill boundary), the same colour both sides -> a DOUBLE
    edge (a 1-pixel line that leaves the fill alone: it shows as the opposite colour).
Positions are in half pixels (bytes): x 0..191, y 0..127.

The calculator's side (rasterise(), integer, as the native player will do it):
  - a flag buffer, cleared; a SINGLE edge toggles one flag per pixel row it crosses (row r's centre,
    2r + 1 half pixels, in [ytop, ybottom)), at the column nearest the edge there;
  - a DOUBLE edge toggles, per row it touches, the flags at both ends of its run in that row, so the
    row's pixels between invert;
  - then a running XOR along each row: the fill.

    python3 examples/stellar/model.py [sheet.png] [anim.gif]
"""
import itertools, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "space"))
import solid as SD                        # the docking game's edge-flag rasteriser

W, H = 96, 64
SINGLE, DOUBLE = 1, 2
NF = 120                                   # frames in the loop
PHI = (1 + 5 ** 0.5) / 2


# ---------------------------------------------------------------- the solid
def solid():
    """Small stellated dodecahedron: a pentagonal pyramid on each dodecahedron face, tips on the
    great-stellation icosahedron (|tip| = phi^2 times the face centre's distance... set by eye below)."""
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for s in (-1, 1):
            for t in (-1, 1):
                p = [0, 0, 0]; p[a] = s / PHI; p[b] = t * PHI; v.append(tuple(p))
    V = np.array(v, float)                                         # 20 corners, |v| = sqrt 3
    D = np.linalg.norm(V[0] - V[8]) if False else min(np.linalg.norm(V[i] - V[j]) for i in range(20) for j in range(i))
    adj = {i: [j for j in range(20) if j != i and abs(np.linalg.norm(V[i] - V[j]) - D) < 1e-6] for i in range(20)}
    faces = set()                                                  # pentagons: 5-cycles of corners
    for i in range(20):
        for j in adj[i]:
            for k in adj[j]:
                if k == i: continue
                c = (V[i] + V[k]) / 2
                for l in adj[k]:
                    if l in (i, j): continue
                    for m in adj[l]:
                        if m in (i, j, k) or i not in adj[m]: continue
                        faces.add(tuple(sorted((i, j, k, l, m))))
    pent = []
    for f in faces:
        P = V[list(f)]; c = P.mean(0); n = c / np.linalg.norm(c)
        e1 = P[0] - c; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        order = sorted(f, key=lambda i: math.atan2((V[i] - c) @ e2, (V[i] - c) @ e1))
        pent.append((order, c))
    pts = list(V); tris = []
    ns = [c / np.linalg.norm(c) for _, c in pent]
    def err(h):                                   # the true stellation: each spike face's plane holds another tip
        o, c = pent[0]; a_, b_ = V[o[0]], V[o[1]]; T = ns[0] * h
        nrm = np.cross(b_ - a_, T - a_); nrm /= np.linalg.norm(nrm)
        return min(abs((ns[k] * h - a_) @ nrm) for k in range(1, 12))
    hs = np.linspace(1.6, 6, 4401); tipr = hs[np.argmin([err(h) for h in hs])]
    for (order, c), n in zip(pent, ns):
        t = len(pts); pts.append(n * tipr)
        for a in range(5):
            tris.append((order[a], order[(a + 1) % 5], t))                # counter-clockwise from outside
    P = np.array(pts); P /= np.linalg.norm(P, axis=1).max()
    return P, tris


def escher():
    """Escher's solid: a rhombic dodecahedron (corners (+-1, +-1, +-1) and the axis points 2 e) with a
    pyramid on each rhombus, its apex at twice the face centre: each pyramid triangle then lies in a
    neighbouring face's plane (the first stellation). 48 triangles; valences 4, 6, 8: all even."""
    cube = [np.array(v, float) for v in itertools.product((-1, 1), repeat=3)]
    axis = [s * np.eye(3)[k] * 2 for k in range(3) for s in (-1, 1)]
    pts = cube + axis; tris = []
    for k in range(3):                                  # a face per pair of axis points: centre (a + b) / 2
        for kk in range(k + 1, 3):
            for sa in (-1, 1):
                for sb in (-1, 1):
                    A = sa * np.eye(3)[k] * 2; B = sb * np.eye(3)[kk] * 2; c = (A + B) / 2
                    cs = [v for v in cube if np.isclose(np.linalg.norm(v - c), 1.0)]
                    ring = [A, cs[0], B, cs[1]]
                    t = len(pts); pts.append(2 * c)
                    idx = [next(i for i, q in enumerate(pts) if np.allclose(q, v)) for v in ring]
                    for a in range(4):
                        tri = (idx[a], idx[(a + 1) % 4], t)
                        n = np.cross(pts[tri[1]] - pts[tri[0]], pts[t] - pts[tri[0]])
                        if n @ (pts[tri[0]] + pts[tri[1]] + pts[t]) < 0: tri = (tri[1], tri[0], t)
                        tris.append(tri)
    P = np.array(pts); P /= np.linalg.norm(P, axis=1).max()
    return P, tris


def triacontahedron(spike=None):
    """A rhombic triacontahedron with a square pyramid on each of its 30 rhombi, apex at spike times
    the face centre's distance. A rhombus per icosahedron edge: its ends and the centres of the two
    faces on it, pushed out until the four lie in a plane. Valences 4 (tips), 6, 10: all even."""
    I = [np.array(p, float) for k in range(3) for p in
         [np.roll([0, a, b * PHI], k) for a in (-1, 1) for b in (-1, 1)]]
    L = min(np.linalg.norm(I[i] - I[j]) for i in range(12) for j in range(i))
    adj = [[j for j in range(12) if j != i and np.isclose(np.linalg.norm(I[i] - I[j]), L)] for i in range(12)]
    tri = sorted({tuple(sorted((i, j, k))) for i in range(12) for j in adj[i] for k in adj[j] if k in adj[i]})
    C = [sum(I[v] for v in t) / 3 for t in tri]
    e0 = (0, adj[0][0]); f0 = [f for f, t in enumerate(tri) if set(e0) <= set(t)]
    m = (I[e0[0]] + I[e0[1]]) / 2; d = (C[f0[0]] + C[f0[1]]) / 2
    sc = (m @ d) / (d @ d)                               # the face centres pushed out: the rhombus is flat
    spike = spike or SPIKE_RT
    pts = I + [c * sc for c in C]; tris = []
    for i in range(12):
        for j in adj[i]:
            if j < i: continue
            fa, fb = [12 + f for f, t in enumerate(tri) if i in t and j in t]
            ring = [i, fa, j, fb]; c = sum(pts[v] for v in ring) / 4
            t_ = len(pts); pts.append(c * spike)
            for a in range(4):
                tr = (ring[a], ring[(a + 1) % 4], t_)
                n = np.cross(pts[tr[1]] - pts[tr[0]], pts[t_] - pts[tr[0]])
                if n @ (pts[tr[0]] + pts[tr[1]] + pts[t_]) < 0: tr = (tr[1], tr[0], t_)
                tris.append(tr)
    P = np.array(pts); P /= np.linalg.norm(P, axis=1).max()
    return P, tris


SPIKE_RT = 1.35                                        # the triacontahedron's spikes: apex / face centre distance
SHAPE = "triacontahedron"                              # or "escher", or "dodecahedron": the small stellated one
PTS, TRIS = {"escher": escher, "triacontahedron": triacontahedron, "dodecahedron": solid}[SHAPE]()
EDGES = sorted({tuple(sorted((t[a], t[(a + 1) % 3]))) for t in TRIS for a in range(3)})
EFACES = {e: [f for f, t in enumerate(TRIS) if e[0] in t and e[1] in t] for e in EDGES}
LIGHT = np.array([-0.45, -0.6, -0.66]); LIGHT /= np.linalg.norm(LIGHT)
DARK = 0.35                             # faces turned less than this to the light are black


def rot(t):
    if SHAPE == "triacontahedron": return SPIN_VIEW @ _axis_rot(SPIN_AXIS, 2 * math.pi / 5 * (t + 0.5 / NF))   # (half a step: off the mirror views)
    return tumble(t)


def tumble(t):
    """The tumble at loop phase t (0..1): two rotations with whole turns over the loop."""
    a, b = 2 * math.pi * t, 2 * math.pi * 2 * t
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Rz = np.array([[math.cos(0.4), -math.sin(0.4), 0], [math.sin(0.4), math.cos(0.4), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry @ TILT


def _axis_rot(n, ang):
    n = np.array(n, float) / np.linalg.norm(n); K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


TILT = _axis_rot((1, 2, 0), 0.6) if SHAPE != "dodecahedron" else np.eye(3)   # its axes off the turns' axes, so views don't repeat


if SHAPE == "triacontahedron":                     # a fifth of a turn about a five-fold axis is a seamless loop
    NF = 60
    SPIN_AXIS = np.array([0, 1, PHI]) / np.linalg.norm([0, 1, PHI])
    _up = np.array([0.0, -math.cos(0.6), -math.sin(0.6)])           # the axis on screen: up, leaning at the viewer
    _v = np.cross(SPIN_AXIS, _up); _c = SPIN_AXIS @ _up
    _K = np.array([[0, -_v[2], _v[1]], [_v[2], 0, -_v[0]], [-_v[1], _v[0], 0]])
    SPIN_VIEW = _axis_rot((0, 0, 1), 0.3) @ (np.eye(3) + _K + _K @ _K / (1 + _c))   # SPIN_AXIS -> _up, then a lean




def _painted():
    """Each face's fixed colour. Escher's solid: a checkerboard (every vertex has even valence, so
    neighbouring faces can always differ), as the triacontahedron's. The dodecahedron: faces 0 and 2 of each spike's five."""
    if SHAPE == "dodecahedron": return [int(f % 5 in (0, 2)) for f in range(len(TRIS))]
    col, todo = {0: 1}, [0]
    while todo:
        f = todo.pop()
        for e in EDGES:
            if e[0] in TRIS[f] and e[1] in TRIS[f]:
                for g in EFACES[e]:
                    if g == f: continue
                    if g not in col: col[g] = 1 - col[f]; todo.append(g)
                    assert col[g] != col[f], "not two-colourable"
    return [col[f] for f in range(len(TRIS))]


COLOUR = _painted()


CAM, SCALE = 4.2, {"escher": 240.0, "triacontahedron": 235.0}.get(SHAPE, 190.0)                # camera distance (radii), half pixels per unit at the centre
CX, CY = W, H                           # the screen centre, half pixels


def project(R):
    Q = PTS @ R.T
    z = CAM + Q[:, 2]
    return np.stack([CX + SCALE * Q[:, 0] / z * CAM / CAM, CY + SCALE * Q[:, 1] / z], 1), Q, z


# ---------------------------------------------------------------- one frame's scene, offline
TJ = 1e-6                                   # crossings this near an end are T-junctions (a corner on an edge)


def seg_x(p, q, r, s):
    """Segments pq, rs: (t, u) of a proper crossing, else None."""
    d = (q[0] - p[0]) * (s[1] - r[1]) - (q[1] - p[1]) * (s[0] - r[0])
    if abs(d) < 1e-12: return None
    t = ((r[0] - p[0]) * (s[1] - r[1]) - (r[1] - p[1]) * (s[0] - r[0])) / d
    u = ((r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0])) / d
    return (t, u) if TJ < t < 1 - TJ and TJ < u < 1 - TJ else None      # (near an end: a T-junction's)


def scene(t):
    """-> points {name: (x, y) float half pixels}, edges [(name_a, name_b, style)] for phase t."""
    R = rot(t); S, Q, Z = project(R)
    N = [np.cross(Q[b] - Q[a], Q[c] - Q[a]) for a, b, c in TRIS]
    front = [N[f] @ ((Q[a] + Q[b] + Q[c]) / 3 - np.array([0, 0, -CAM])) < 0 for f, (a, b, c) in enumerate(TRIS)]
    colour = COLOUR                                                  # 1 = black
    ff = [f for f in range(len(TRIS)) if front[f]]
    tri2 = {f: S[list(TRIS[f])] for f in ff}

    def depth_at(f, x, y):
        """1/z of face f at screen (x, y) (perspective-correct interpolation), or None if outside."""
        A, B, C = tri2[f]
        d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
        if abs(d) < 1e-12: return None
        l1 = ((B[1] - C[1]) * (x - C[0]) + (C[0] - B[0]) * (y - C[1])) / d
        l2 = ((C[1] - A[1]) * (x - C[0]) + (A[0] - C[0]) * (y - C[1])) / d
        l3 = 1 - l1 - l2
        if min(l1, l2, l3) < -1e-9: return None
        a, b, c = TRIS[f]
        return l1 / Z[a] + l2 / Z[b] + l3 / Z[c]

    def nearest(x, y, skip=()):
        best, bf = -1, None
        for f in ff:
            if f in skip: continue
            w = depth_at(f, x, y)
            if w is not None and w > best: best, bf = w, f
        return bf, best

    cand = [e for e in EDGES if any(front[f] for f in EFACES[e])]
    cuts = {e: [] for e in cand}
    ends = sorted({v for e in cand for v in e})
    for e in cand:                                     # T-junctions: a corner lying on another edge on screen
        p, q = S[e[0]], S[e[1]]; d = q - p; L2 = d @ d
        for v in ends:
            if v in e or L2 == 0: continue
            t = (S[v] - p) @ d / L2
            if TJ < t < 1 - TJ and abs(d[0] * (S[v][1] - p[1]) - d[1] * (S[v][0] - p[0])) / math.sqrt(L2) < 1e-6: cuts[e].append((t, ("v", v)))
    for i, e in enumerate(cand):
        for g in cand[i + 1:]:
            if set(e) & set(g): continue
            r = seg_x(S[e[0]], S[e[1]], S[g[0]], S[g[1]])
            if r:
                name = ("x",) + tuple(sorted((e, g)))
                cuts[e].append((r[0], name)); cuts[g].append((r[1], name))
    points, edges = {}, []
    for e in cand:
        p, q = S[e[0]], S[e[1]]
        stops = [(0.0, ("v", e[0]))] + sorted(cuts[e]) + [(1.0, ("v", e[1]))]
        for (t0, n0), (t1, n1) in zip(stops, stops[1:]):
            tm = (t0 + t1) / 2; mx, my = p + tm * (q - p)
            wm = 1 / ((1 - tm) * Z[e[0]] + tm * Z[e[1]]) if False else None
            zm_inv = ((1 - tm) / Z[e[0]] + tm / Z[e[1]])                  # (screen-linear: close enough here)
            f, w = nearest(mx, my, skip=EFACES[e])
            if f is not None and w > zm_inv * (1 + 1e-6): continue        # hidden behind a nearer face
            dx, dy = q - p; L = math.hypot(dx, dy) or 1; nx, ny = -dy / L * 1e-4, dx / L * 1e-4
            c1 = nearest(mx + nx, my + ny)[0]; c2 = nearest(mx - nx, my - ny)[0]
            k1 = colour[c1] if c1 is not None else 0; k2 = colour[c2] if c2 is not None else 0
            if c1 == c2: continue                                         # the same face both sides
            for t_, n_ in ((t0, n0), (t1, n1)):
                points[n_] = tuple(p + t_ * (q - p))
            if k1 == k2: edges.append((n0, n1, DOUBLE))
            elif k1: edges.append((n0, n1, SINGLE))                      # oriented: black on the left normal's side
            else: edges.append((n1, n0, SINGLE))
    return points, edges


# ---------------------------------------------------------------- the calculator's side
def quant(points):
    """Whole pixels (the half-pixel scene rounded), on screen."""
    return {k: (min(W - 1, max(0, int(round(x / 2 - 0.5)))), min(H - 1, max(0, int(round(y / 2 - 0.5)))))
            for k, (x, y) in points.items()}


class Flags:
    """The flag buffer, as the docking game's (solid.py): tog(r, x); col0 for runs off the left."""
    def __init__(self): self.f = np.zeros((H, W + 2), np.uint8)
    def tog(self, r, x):
        if 0 <= r < H and x <= W - 1: self.f[r, max(0, x)] ^= 1
    def col0(self, r0, r1): self.f[r0:r1, 0] ^= 1


def rasterise(points, edges):
    """The docking game's edge rasteriser (examples/space/solid.py, Bresenham rows from the top
    vertex): SINGLE = a black face's boundary, A -> B with the face on the left normal's side, so it
    moves one column right when the face is to its left (the fill then covers the edge's pixels);
    DOUBLE = a one-pixel line. Then the row XOR."""
    fl = Flags()
    for a, b, style in edges:
        A, B = points[a], points[b]
        if style == SINGLE:
            if B[1] > A[1]: A, B = (A[0] + 1, A[1]), (B[0] + 1, B[1])
            SD.boundary(fl, A, B)
        else: SD.line(fl, A, B)
    f = fl.f
    return (np.cumsum(f, 1)[:, :W] & 1).astype(bool)


def frames(n=NF):
    out = []
    for i in range(n):
        pts, ed = scene(i / n)
        out.append((quant(pts), ed))
    return out


def reference(t, k=8):
    """A z-buffered render at k x resolution, reduced: what the frame should look like (for checks)."""
    R = rot(t); S, Q, Z = project(R)
    N = [np.cross(Q[b] - Q[a], Q[c] - Q[a]) for a, b, c in TRIS]
    img = np.zeros((H * k, W * k), np.uint8); zb = np.zeros((H * k, W * k))
    ys, xs = np.mgrid[0:H * k, 0:W * k]; X = (xs + 0.5) * 2 / k; Y = (ys + 0.5) * 2 / k
    for f, (a, b, c) in enumerate(TRIS):
        A, B, C = S[a], S[b], S[c]
        d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
        if abs(d) < 1e-12: continue
        l1 = ((B[1] - C[1]) * (X - C[0]) + (C[0] - B[0]) * (Y - C[1])) / d
        l2 = ((C[1] - A[1]) * (X - C[0]) + (A[0] - C[0]) * (Y - C[1])) / d
        l3 = 1 - l1 - l2; m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        w = l1 / Z[a] + l2 / Z[b] + l3 / Z[c]; m &= w > zb
        zb[m] = w[m]; img[m] = 1 + COLOUR[f]
    return img.reshape(H, k, W, k).mean((1, 3))


if __name__ == "__main__":
    from PIL import Image
    fr = frames()
    imgs = [rasterise(p, e) for p, e in fr]
    print("points/frame %.1f, edges/frame %.1f (single %.1f)" % (np.mean([len(p) for p, _ in fr]), np.mean([len(e) for _, e in fr]),
          np.mean([sum(s == SINGLE for *_, s in e) for _, e in fr])))
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, NF, NF // 8):
            ref = reference(i / NF)
            refimg = np.where(ref == 0, 215, np.where(ref < 1.5, 140, 30)).astype(np.uint8)
            tiles.append(np.vstack([np.pad(np.where(imgs[i], 30, 215).astype(np.uint8), 2, constant_values=255),
                                    np.pad(refimg, 2, constant_values=255)]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
    if len(sys.argv) > 2:
        g = [Image.fromarray(np.where(m, 35, 215).astype(np.uint8)).resize((288, 192), Image.NEAREST) for m in imgs]
        g[0].save(sys.argv[2], save_all=True, append_images=g[1:], duration=50, loop=0)

