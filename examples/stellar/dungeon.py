#!/usr/bin/env python3
"""A walk through a small dungeon as a recorded vector XOR-fill animation: the model.

The level is a grid of cells, each empty one with a floor and a ceiling height (stairs are cells a
step apart). Its faces are rectangles: floors and ceilings merged into big ones, walls into runs.
Every face boundary is cut into elementary segments (split wherever another boundary's end lies
on it), so each segment knows all the faces it borders.

Per frame, offline (the camera walks a closed loop at eye height):
  - segments with a face towards the camera are clipped to the near plane, projected, and clipped
    to the screen, so every point the player gets is on screen;
  - they are split where they cross (or where a corner lies on one), and each piece is kept if no
    nearer face covers it;
  - each kept piece looks just to either side: different colours -> a SINGLE edge (a fill
    boundary, black on its left normal's side), the same colour on two faces that aren't one plane
    -> a DOUBLE edge (a line); one plane, one colour -> nothing (a seam of the merging);
  - where black meets the screen's left side, a SINGLE edge up column 0 (each row's fill starts
    there).
Colours: floors and ceilings black, walls white.
The frames are model.py's format (points in half pixels, edges), so stream.py and player.py take them.

    python3 examples/stellar/dungeon.py [sheet.png] [anim.gif]
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M                         # SINGLE, DOUBLE, W, H, quant, rasterise

W, H, SINGLE, DOUBLE = M.W, M.H, M.SINGLE, M.DOUBLE
NF = 240
F = 120.0                                 # focal length, half pixels
CX, CY = W, H                             # the screen centre, half pixels
NEAR = 0.05
EYE = 1.5                                 # eye height above the floor
XMAX, YMAX = 2 * W, 2 * H                 # the screen, half pixels


# ---------------------------------------------------------------- the level
def level():
    """{(i, j): (floor, ceiling)} for the empty cells; x = i, z = j (north)."""
    if RAMPS: return level_ramps()
    c = {}
    def room(i0, i1, j0, j1, fl, ce):
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1): c[(i, j)] = (fl, ce)
    room(1, 10, 1, 12, 0.0, 4.5)                     # A: the pillared hall
    for p in ((3, 4), (3, 8), (7, 4), (7, 8)): c.pop(p)
    room(11, 20, 4, 5, 0.0, 3.0)                     # the corridor east, through a low doorway
    for j in (4, 5): c[(11, j)] = (0.0, 2.4); c[(20, j)] = (0.0, 2.4)
    room(21, 28, 1, 12, 0.0, 5.5)                    # B: stairs up to a gallery
    for k, j in enumerate(range(6, 10)):
        for i in range(21, 29): c[(i, j)] = (0.5 * (k + 1), 5.5)
    room(21, 28, 10, 12, 2.0, 5.5)
    for i in (21, 22, 27, 28):                       # the stairs between two walls
        for j in range(6, 10): c.pop((i, j))
    room(11, 20, 11, 12, 2.0, 5.0)                   # the corridor west, stepping down to the hall
    for k, i in enumerate(range(18, 12, -1)):
        for j in (11, 12): c[(i, j)] = (2.0 - 2.0 * (k + 1) / 6, 5.0 - 2.0 * (k + 1) / 6)
    for j in (11, 12): c[(11, j)] = (0.0, 3.0); c[(12, j)] = (0.0, 3.0)
    if RAMPS:                                        # each staircase as one ramp (floor, ceiling linear)
        rb = ("R", "z", 6, 10, 0.0, 2.0, 5.5, 5.5)
        for i in range(23, 27):
            for j in range(6, 10): c[(i, j)] = rb
        rw = ("R", "x", 13, 19, 0.0, 2.0, 3.0, 5.0)
        for i in range(13, 19):
            for j in (11, 12): c[(i, j)] = rw
    return c


RAMPS = os.environ.get("RAMPS") == "1"


def level_ramps():
    """The ramps level: a tall atrium under a balcony you can drop from; a low passage east, a ramp down into a
    sunken hall, a long ramp up its east side to a gallery over the hall; a twisting passage north out onto a
    ledge along a tall cavern, a drop into the cavern, and a ramp up out of it back to the balcony. Heights on a
    half-unit grid; ramps meet other zones at their ends only; a side has at most one face.
    LEVEL_CELLS=file.pkl loads another level's cells instead ({(i, j): value}, the same form)."""
    if os.environ.get("LEVEL_CELLS"):
        import pickle
        with open(os.environ["LEVEL_CELLS"], "rb") as f: return pickle.load(f)
    c = {}
    def room(i0, i1, j0, j1, v):
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1): c[(i, j)] = v
    room(1, 7, 1, 7, (2.0, 9.0))                     # the atrium
    room(1, 7, 8, 9, (5.0, 9.0))                     # its balcony (open to the atrium: a drop of 3)
    room(8, 12, 2, 3, (2.0, 4.5))                    # the low passage east
    room(11, 12, 4, 6, (2.0, 4.5))                   # ... turning north
    room(13, 16, 5, 6, ("R", "x", 13, 17, 2.0, 0.0, 4.5, 2.5))     # the ramp down
    room(17, 24, 3, 14, (0.0, 8.0))                  # the sunken hall
    room(25, 25, 3, 4, (0.0, 4.0))                   # its east doorway
    room(26, 27, 3, 4, (0.0, 5.0))                   # the landing
    room(26, 27, 5, 14, ("R", "z", 5, 15, 0.0, 5.0, 3.0, 8.0))     # the ramp up
    room(18, 27, 15, 16, (5.0, 8.0))                 # the gallery over the hall
    room(24, 25, 17, 21, (5.0, 7.5))                 # a twisting passage north from it
    room(16, 25, 22, 23, (5.0, 7.5))                 # ... low, west
    room(16, 17, 24, 25, (5.0, 8.0))                 # ... north
    room(12, 17, 26, 27, (5.0, 7.5))                 # ... west, out onto
    room(10, 11, 18, 27, (5.0, 10.0))                # a ledge along a cavern
    room(1, 9, 18, 27, (1.0, 10.0))                  # the cavern (a drop of 4 from the ledge)
    room(3, 4, 10, 17, ("R", "z", 10, 18, 5.0, 1.0, 9.0, 5.0))     # a ramp up out of it, south to the balcony
    return c


def hat(c, x, z):
    """A cell value's (floor, ceiling) at the point (x, z)."""
    if c is None or c[0] != "R": return c
    _, ax, p0, p1, f0, f1, c0, c1 = c
    t = ((x if ax == "x" else z) - p0) / (p1 - p0)
    return (f0 + t * (f1 - f0), c0 + t * (c1 - c0))


def all_heights(cells):
    hs = set()
    for c in cells.values():
        if c[0] != "R": hs.update(c)
        else:
            _, ax, p0, p1 = c[:4]
            for q in range(p0, p1 + 1): hs.update(hat(c, q, q))
    return hs


CELLS = level()
import hashlib
LEVEL_KEY = hashlib.sha1(repr(sorted(CELLS.items())).encode()).hexdigest()[:8]   # (caches built from the level)
FLOOR, CEIL, WALL = 0, 1, 2


def faces_of(cells):
    """[(corners (4 x 3), inward normal, colour)]: rectangles."""
    out = []
    for kind in (FLOOR, CEIL):                       # floors and ceilings: greedy rectangles per height
        byh = {}
        for (i, j), fc in cells.items(): byh.setdefault(fc[kind], set()).add((i, j))
        for hgt, cs in byh.items():
            cs = set(cs)
            while cs:
                i0, j0 = min(cs, key=lambda t: (t[1], t[0]))
                i1 = i0
                while (i1 + 1, j0) in cs: i1 += 1
                j1 = j0
                while all((i, j1 + 1) in cs for i in range(i0, i1 + 1)): j1 += 1
                for i in range(i0, i1 + 1):
                    for j in range(j0, j1 + 1): cs.discard((i, j))
                x0, x1, z0, z1 = i0, i1 + 1, j0, j1 + 1
                q = [(x0, hgt, z0), (x1, hgt, z0), (x1, hgt, z1), (x0, hgt, z1)]
                out.append((np.array(q, float), np.array([0, 1 if kind == FLOOR else -1, 0], float), 1))
    walls = {}                                       # per boundary line and facing: (along, lo, hi) pieces
    for (i, j), (fl, ce) in cells.items():
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = cells.get((i + di, j + dj))
            spans = []
            if nb is None: spans.append((fl, ce))
            else:
                if nb[0] > fl: spans.append((fl, min(nb[0], ce)))
                if nb[1] < ce: spans.append((max(nb[1], fl), ce))
            for lo, hi in spans:
                if hi <= lo: continue
                if di: key = ("x", i + (1 if di > 0 else 0), -di); along = j
                else: key = ("z", j + (1 if dj > 0 else 0), -dj); along = i
                walls.setdefault(key, []).append((along, lo, hi))
    for (ax, pos, facing), pcs in walls.items():
        pcs.sort()
        runs = []
        for a, lo, hi in pcs:
            if runs and runs[-1][1] == a and runs[-1][2] == lo and runs[-1][3] == hi: runs[-1][1] = a + 1
            else: runs.append([a, a + 1, lo, hi])
        for a0, a1, lo, hi in runs:
            if ax == "x":
                q = [(pos, lo, a0), (pos, lo, a1), (pos, hi, a1), (pos, hi, a0)]; n = (facing, 0, 0); col = 0
            else:
                q = [(a0, lo, pos), (a1, lo, pos), (a1, hi, pos), (a0, hi, pos)]; n = (0, 0, facing); col = 0
            out.append((np.array(q, float), np.array(n, float), col))
    return out


FACES = faces_of(CELLS) if not RAMPS else []      # (the offline renderer: steps only)
PLANE = [(tuple(n), round(float(n @ q[0]), 6)) for q, n, _ in FACES]


def segments_of(faces):
    """Elementary segments: [(vertex a, vertex b)], their faces, and the vertices' positions."""
    lines = {}
    for f, (q, n, _) in enumerate(faces):
        for a in range(4):
            p, r = q[a], q[(a + 1) % 4]
            ax = int(np.argmax(np.abs(r - p)))
            key = (ax,) + tuple(round(float(p[k]), 6) for k in range(3) if k != ax)
            lo, hi = sorted((round(float(p[ax]), 6), round(float(r[ax]), 6)))
            lines.setdefault(key, []).append((lo, hi, f))
    vid, verts, segs, sfaces = {}, [], [], []
    def v(key, t):
        ax = key[0]; p = list(key[1:]); p.insert(ax, t); p = tuple(p)
        if p not in vid: vid[p] = len(verts); verts.append(p)
        return vid[p]
    for key, pcs in lines.items():
        cuts = sorted({x for lo, hi, _ in pcs for x in (lo, hi)})
        for a, b in zip(cuts, cuts[1:]):
            fs = sorted({f for lo, hi, f in pcs if lo <= a and b <= hi})
            if fs: segs.append((v(key, a), v(key, b))); sfaces.append(fs)
    return segs, sfaces, np.array(verts, float)


SEGS, SFACES, VERTS = segments_of(FACES)


# ---------------------------------------------------------------- the walk
WAY = [(5.5, 2.5), (9.5, 4.5), (15.5, 5.0), (22.5, 4.0), (25.0, 4.2), (25.0, 7.5), (25.0, 10.5), (22.5, 11.5),
       (16.0, 12.0), (11.0, 11.8), (6.0, 11.0), (5.2, 8.0), (5.0, 5.5)]
if RAMPS:
    WAY = [(4.0, 3.0), (7.0, 3.0), (10.5, 3.0), (12.0, 3.6), (12.3, 5.2), (14.0, 6.0), (16.5, 6.0), (19.0, 6.0),
           (22.0, 5.0), (24.5, 4.0), (26.0, 4.0), (27.0, 5.5), (27.0, 9.0), (27.0, 13.0), (26.6, 15.8), (25.2, 17.0),
           (25.0, 20.0), (24.0, 22.9), (20.0, 23.0), (17.4, 23.4), (17.0, 25.5), (15.5, 27.0), (12.5, 27.0),
           (11.0, 25.5), (11.0, 22.0), (8.5, 20.5), (5.5, 19.5), (4.0, 17.5), (4.0, 13.0), (4.0, 10.0), (4.0, 8.0),
           (4.0, 5.5)]


def floor_at(x, z):
    """The floor under (x, z), smoothed over a step so the eye rises evenly up stairs."""
    acc = wsum = 0.0
    for dx in (-0.5, 0, 0.5):
        for dz in (-0.5, 0, 0.5):
            c = CELLS.get((int(math.floor(x + dx)), int(math.floor(z + dz))))
            if c: acc += hat(c, x + dx, z + dz)[0]; wsum += 1
    return acc / max(wsum, 1)


def path(t):
    """Closed Catmull-Rom spline through WAY at loop phase t (by arc length): (x, z) and heading."""
    n = len(WAY); P = np.array(WAY, float)
    def cr(u):
        k = int(math.floor(u)) % n; s = u - math.floor(u)
        p0, p1, p2, p3 = P[(k - 1) % n], P[k], P[(k + 1) % n], P[(k + 2) % n]
        return 0.5 * (2 * p1 + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s * s + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3)
    if not hasattr(path, "tab"):
        us = np.linspace(0, n, 4001); pts = np.array([cr(u) for u in us])
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        path.tab = (us, d)
    us, d = path.tab
    u = float(np.interp((t % 1) * d[-1], d, us))
    p = cr(u); q = cr(u + 0.02); r = cr(u + 0.6)        # heading: a little way ahead, so turns lead
    head = math.atan2((r - p)[0], (r - p)[1])
    return p, head


def camera(t):
    """(eye position, view rotation: world -> x right, y down, z forward)."""
    (x, z), hd = path(t)
    hd2 = math.atan2(*[sum(v) for v in zip(*[np.array(math.sin(path(t + k * 0.004)[1]) * np.array([1, 0]) +
                                                       math.cos(path(t + k * 0.004)[1]) * np.array([0, 1])) for k in range(-3, 4)])])
    eye = np.array([x, floor_at(x, z) + EYE, z])
    fwd = np.array([math.sin(hd2), 0, math.cos(hd2)]); right = np.array([fwd[2], 0, -fwd[0]])
    pitch = 0.0
    R = np.array([right, [0, -1, 0], fwd])
    return eye, R


# ---------------------------------------------------------------- one frame, offline
def clip_near(a, b):
    """Segment a-b (view space) clipped to z >= NEAR: (a', b', t0, t1) or None."""
    za, zb = a[2], b[2]
    if za < NEAR and zb < NEAR: return None
    t0, t1 = 0.0, 1.0
    if za < NEAR: t0 = (NEAR - za) / (zb - za)
    if zb < NEAR: t1 = (NEAR - za) / (zb - za)
    return a + t0 * (b - a), a + t1 * (b - a), t0, t1


def proj(v): return np.array([CX + F * v[0] / v[2], CY + F * v[1] / v[2]])


def clip_screen(p, q):
    """Liang-Barsky to [0, XMAX] x [0, YMAX]: (u0, u1) or None."""
    u0, u1 = 0.0, 1.0; d = q - p
    for pk, qk in ((-d[0], p[0]), (d[0], XMAX - p[0]), (-d[1], p[1]), (d[1], YMAX - p[1])):
        if pk == 0:
            if qk < 0: return None
            continue
        r = qk / pk
        if pk < 0: u0 = max(u0, r)
        else: u1 = min(u1, r)
        if u0 > u1: return None
    return u0, u1


def tri_clip(vs):
    """A polygon (view space) clipped to z >= NEAR (Sutherland-Hodgman)."""
    out = []
    for k in range(len(vs)):
        a, b = vs[k], vs[(k + 1) % len(vs)]
        ina, inb = a[2] >= NEAR, b[2] >= NEAR
        if ina: out.append(a)
        if ina != inb: out.append(a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a))
    return out


TJ = 1e-6


def seg_x(p, q, r, s):
    d = (q[0] - p[0]) * (s[1] - r[1]) - (q[1] - p[1]) * (s[0] - r[0])
    if abs(d) < 1e-12: return None
    t = ((r[0] - p[0]) * (s[1] - r[1]) - (r[1] - p[1]) * (s[0] - r[0])) / d
    u = ((r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0])) / d
    return (t, u) if TJ < t < 1 - TJ and TJ < u < 1 - TJ else None


def scene(t):
    eye, R = camera(t)
    V = (VERTS - eye) @ R.T
    front = [n @ (eye - q[0]) > 1e-9 for q, n, _ in FACES]
    # the front faces as projected triangles with 1/z at their corners (vectorised lookups)
    TA, TB, TC, TI, TF = [], [], [], [], []
    for f, (q, n, col) in enumerate(FACES):
        if not front[f]: continue
        poly = tri_clip([(p - eye) @ R.T for p in q])
        if len(poly) < 3: continue
        P2 = [proj(v) for v in poly]; iz = [1 / v[2] for v in poly]
        if max(p[0] for p in P2) < -1 or min(p[0] for p in P2) > XMAX + 1 or max(p[1] for p in P2) < -1 or min(p[1] for p in P2) > YMAX + 1:
            continue
        for k in range(1, len(poly) - 1):
            TA.append(P2[0]); TB.append(P2[k]); TC.append(P2[k + 1]); TI.append((iz[0], iz[k], iz[k + 1])); TF.append(f)
    TA, TB, TC, TI, TF = map(np.array, (TA, TB, TC, TI, TF))
    den = (TB[:, 1] - TC[:, 1]) * (TA[:, 0] - TC[:, 0]) + (TC[:, 0] - TB[:, 0]) * (TA[:, 1] - TC[:, 1])
    ok = np.abs(den) > 1e-12; den = np.where(ok, den, 1)

    def nearest(x, y, skip=()):
        l1 = ((TB[:, 1] - TC[:, 1]) * (x - TC[:, 0]) + (TC[:, 0] - TB[:, 0]) * (y - TC[:, 1])) / den
        l2 = ((TC[:, 1] - TA[:, 1]) * (x - TC[:, 0]) + (TA[:, 0] - TC[:, 0]) * (y - TC[:, 1])) / den
        l3 = 1 - l1 - l2
        w = l1 * TI[:, 0] + l2 * TI[:, 1] + l3 * TI[:, 2]
        m = ok & (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if skip: m &= ~np.isin(TF, list(skip))
        if not m.any(): return None, -1.0
        k = int(np.argmax(np.where(m, w, -1)))
        return int(TF[k]), float(w[k])

    # candidate segments: clipped to the near plane, projected, clipped to the screen
    cand = []                                        # (seg index, p, q, iz p, iz q, name p, name q)
    for s, (a, b) in enumerate(SEGS):
        if not any(front[f] for f in SFACES[s]): continue
        c = clip_near(V[a], V[b])
        if c is None: continue
        va, vb, t0, t1 = c
        pa, pb = proj(va), proj(vb); ia, ib = 1 / va[2], 1 / vb[2]
        u = clip_screen(pa, pb)
        if u is None or u[1] - u[0] < 1e-9: continue
        na = ("v", a) if t0 == 0 and u[0] == 0 else ("c", s, 0)
        nb = ("v", b) if t1 == 1 and u[1] == 1 else ("c", s, 1)
        p, q = pa + u[0] * (pb - pa), pa + u[1] * (pb - pa)
        cand.append((s, p, q, ia + u[0] * (ib - ia), ia + u[1] * (ib - ia), na, nb))
    cuts = {k: [] for k in range(len(cand))}
    bb = [(min(c[1][0], c[2][0]), max(c[1][0], c[2][0]), min(c[1][1], c[2][1]), max(c[1][1], c[2][1])) for c in cand]
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            if bb[i][1] < bb[j][0] or bb[j][1] < bb[i][0] or bb[i][3] < bb[j][2] or bb[j][3] < bb[i][2]: continue
            if {cand[i][5], cand[i][6]} & {cand[j][5], cand[j][6]}: continue
            r = seg_x(cand[i][1], cand[i][2], cand[j][1], cand[j][2])
            if r:
                name = ("x",) + tuple(sorted((cand[i][0], cand[j][0])))
                cuts[i].append((r[0], name)); cuts[j].append((r[1], name))
    ends = {}
    for c in cand:
        for p, nm in ((c[1], c[5]), (c[2], c[6])):
            if nm[0] == "v": ends[nm] = p
    for i, c in enumerate(cand):                     # T-junctions: a corner on another segment
        p, q = c[1], c[2]; d = q - p; L2 = d @ d
        if L2 == 0: continue
        for nm, v in ends.items():
            if nm in (c[5], c[6]): continue
            tt = (v - p) @ d / L2
            if TJ < tt < 1 - TJ and abs(d[0] * (v[1] - p[1]) - d[1] * (v[0] - p[0])) / math.sqrt(L2) < 1e-6:
                cuts[i].append((tt, nm))
    colour = [col for _, _, col in FACES]
    points, edges = {}, []
    run = None
    for i, (s, p, q, ip, iq, na, nb) in enumerate(cand):
        stops = [(0.0, na)] + sorted(cuts[i]) + [(1.0, nb)]
        for (t0, n0), (t1, n1) in zip(stops, stops[1:]):
            if t1 - t0 < 1e-12: continue
            tm = (t0 + t1) / 2; mx, my = p + tm * (q - p); im = ip + tm * (iq - ip)
            f, w = nearest(mx, my, skip=SFACES[s])
            if f is not None and w > im * (1 + 1e-7): continue
            dx, dy = q - p; L = math.hypot(dx, dy); nx, ny = -dy / L * 1e-4, dx / L * 1e-4
            c1 = nearest(mx + nx, my + ny)[0]; c2 = nearest(mx - nx, my - ny)[0]
            if c1 == c2: continue
            k1 = colour[c1] if c1 is not None else 0; k2 = colour[c2] if c2 is not None else 0
            if k1 == k2 and c1 is not None and c2 is not None and PLANE[c1] == PLANE[c2]: continue
            style = DOUBLE if k1 == k2 else SINGLE
            fwd = k1 == k2 or bool(k1)                       # black on the left normal's side, as it runs
            if run and run[2] == style and run[3] == fwd and run[1] == n0:
                run[1] = n1; points[n1] = tuple(p + t1 * (q - p))   # the same segment going on: one edge
            else:
                if run: edges.append(run)
                run = [n0, n1, style, fwd]
                for t_, n_ in ((t0, n0), (t1, n1)): points[n_] = tuple(p + t_ * (q - p))
        if run: edges.append(run)
        run = None
    edges = [(a, b, st) if fw else (b, a, st) for a, b, st, fw in edges]
    used = {n for e in edges for n in e[:2]}
    points = {n: v for n, v in points.items() if n in used}
    # the screen's left side: black there needs a boundary up column 0
    left = sorted({(round(y, 9), n) for n, (x, y) in points.items() if x <= 1e-9} | {(0.0, ("L", 0)), (float(YMAX), ("L", 1))})
    for (ya, na), (yb, nb) in zip(left, left[1:]):
        if yb - ya < 1e-9: continue
        f = nearest(1e-3, (ya + yb) / 2)[0]
        if f is not None and colour[f]:
            points[na] = (0.0, ya); points[nb] = (0.0, yb)
            edges.append((nb, na, SINGLE))                 # upwards: black on its right
    return points, edges


def reference(t, k=4):
    """A z-buffered render at k x resolution, reduced: 0 white .. 1 black."""
    eye, R = camera(t)
    ys, xs = np.mgrid[0:H * k, 0:W * k]; X = (xs + 0.5) * 2 / k; Y = (ys + 0.5) * 2 / k
    img = np.zeros((H * k, W * k)); zb = np.zeros((H * k, W * k))
    for f, (q, n, col) in enumerate(FACES):
        if n @ (eye - q[0]) <= 1e-9: continue
        poly = tri_clip([(p - eye) @ R.T for p in q])
        if len(poly) < 3: continue
        P2 = [proj(v) for v in poly]; iz = [1 / v[2] for v in poly]
        for j in range(1, len(poly) - 1):
            A, B, C = P2[0], P2[j], P2[j + 1]
            d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
            if abs(d) < 1e-12: continue
            l1 = ((B[1] - C[1]) * (X - C[0]) + (C[0] - B[0]) * (Y - C[1])) / d
            l2 = ((C[1] - A[1]) * (X - C[0]) + (A[0] - C[0]) * (Y - C[1])) / d
            l3 = 1 - l1 - l2; m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            w = l1 * iz[0] + l2 * iz[j] + l3 * iz[j + 1]; m &= w > zb
            zb[m] = w[m]; img[m] = col
    return img.reshape(H, k, W, k).mean((1, 3))


def quant(points):
    """Whole pixels, as model.quant, but a point on the screen's bottom edge goes to y = 64: an edge's
    rows stop short of its lower end, so the last row is still crossed."""
    q = M.quant(points)
    return {k: (q[k][0], H if y >= YMAX - 1e-9 else q[k][1]) for k, (x, y) in points.items()}


def frames(n=NF):
    return [(quant(p), e) for p, e in (scene(i / n) for i in range(n))]


if __name__ == "__main__":
    from PIL import Image
    fr = frames()
    imgs = [M.rasterise(p, e) for p, e in fr]
    print(f"{len(FACES)} faces, {len(SEGS)} segments; points/frame {np.mean([len(p) for p, _ in fr]):.1f} (max {max(len(p) for p, _ in fr)}), "
          f"edges/frame {np.mean([len(e) for _, e in fr]):.1f} (max {max(len(e) for _, e in fr)}); "
          f"differ from the reference (sure pixels) {np.mean([((m & (r < 0.1)) | (~m & (r > 0.9))).sum() for m, r in ((imgs[i], reference(i / NF)) for i in range(0, NF, 10))]):.1f} a frame")
    big = sorted(range(NF), key=lambda i: -len(fr[i][0]))[:5]; print("busiest frames", [(i, len(fr[i][0]), len(fr[i][1])) for i in big])
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, NF, NF // 8):
            ref = reference(i / NF)
            tiles.append(np.vstack([np.pad(np.where(imgs[i], 30, 215).astype(np.uint8), 2, constant_values=255),
                                    np.pad((215 - ref * 185).astype(np.uint8), 2, constant_values=255)]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
    if len(sys.argv) > 2:
        g = [Image.fromarray(np.where(m, 35, 215).astype(np.uint8)).resize((288, 192), Image.NEAREST) for m in imgs]
        g[0].save(sys.argv[2], save_all=True, append_images=g[1:], duration=200, loop=0)
