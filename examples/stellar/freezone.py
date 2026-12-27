#!/usr/bin/env python3
"""Free-vertex convex zones: the level format without the grid (floating-point model, stage 1).

A level is a set of convex zones, each a polygon with free vertices (any coordinates, counter-clockwise)
and a floor and a ceiling that are planes, h = a + b x + c y (a flat zone has b = c = 0; a ramp doesn't).

Offline:
  - merge(): neighbouring zones with the same key (the same floor and ceiling) become one wherever their
    union is still convex (the union's hull has the two areas' sum);
  - sides(): each zone's edges, split wherever the zone on the far side changes (no zone: a wall);
    edges may meet other zones' edges anywhere along them (T-junctions are fine);
  - runs(): wall sides that continue each other in a straight line, in one zone or across neighbours,
    share a run id. With no textures such a seam is invisible, so a corner line is drawn only where
    the run changes: at a true corner.
Each frame (this model): per screen column, a ray from the eye through the camera's zone and on through
openings, as the grid renderer's draw does in effect; walls are white, floors, ramps and ceilings black;
a dot row along each step's or lintel's edge where it is seen against the floor or ceiling beyond;
a black line where the visible wall's run changes between columns.
"""
import math
import numpy as np

W, H, F = 96, 64, 60.0
EPS = 1e-6


def area(p):
    return sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p))) / 2


def hull(pts):
    pts = sorted(set((round(x, 6), round(y, 6)) for x, y in pts))
    if len(pts) < 3: return pts
    def half(ps):
        h = []
        for p in ps:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= EPS: h.pop()
            h.append(p)
        return h
    lo, hi = half(pts), half(pts[::-1])
    return lo[:-1] + hi[:-1]


def clean(p):
    """Drop repeated and collinear vertices (a convex polygon's corners only)."""
    q = []
    for v in p:
        if not q or abs(v[0] - q[-1][0]) > EPS or abs(v[1] - q[-1][1]) > EPS: q.append(v)
    if len(q) > 1 and abs(q[0][0] - q[-1][0]) <= EPS and abs(q[0][1] - q[-1][1]) <= EPS: q.pop()
    out = []
    for i in range(len(q)):
        a, b, c = q[i - 1], q[i], q[(i + 1) % len(q)]
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) > 1e-3: out.append(b)
    return out if area(out) > 0 else out[::-1]                  # (counter-clockwise)


def overlap(e, f):
    """Edges e = (p, q), f = (r, s): the parameter interval of e shared with f, if they're collinear and opposed."""
    (p, q), (r, s) = e, f
    dx, dy = q[0] - p[0], q[1] - p[1]; L2 = dx * dx + dy * dy
    if L2 < EPS: return None
    for v in (r, s):
        if abs(dx * (v[1] - p[1]) - dy * (v[0] - p[0])) / math.sqrt(L2) > 0.01: return None
    if dx * (s[0] - r[0]) + dy * (s[1] - r[1]) >= 0: return None
    t0 = ((s[0] - p[0]) * dx + (s[1] - p[1]) * dy) / L2; t1 = ((r[0] - p[0]) * dx + (r[1] - p[1]) * dy) / L2
    a, b = max(0.0, t0), min(1.0, t1)
    return (a, b) if b - a > 1e-6 else None


def edges(p): return [(p[i], p[(i + 1) % len(p)]) for i in range(len(p))]


def merge(zones):
    """zones: [dict(poly, key, ...)]; merge neighbours of one key while their union stays convex."""
    zs = [dict(z, poly=clean(z["poly"])) for z in zones]
    changed = True
    while changed:
        changed = False
        for i in range(len(zs)):
            for j in range(i + 1, len(zs)):
                a, b = zs[i], zs[j]
                if a["key"] != b["key"]: continue
                if not any(overlap(e, f) for e in edges(a["poly"]) for f in edges(b["poly"])): continue
                h = hull(a["poly"] + b["poly"])
                if abs(area(h) - area(a["poly"]) - area(b["poly"])) < 1e-3 * max(1.0, area(h)):
                    zs[i] = dict(a, poly=clean(h)); zs.pop(j); changed = True; break
            if changed: break
    return zs


def sides(zones):
    """Per zone: [(p, q, far zone or None)], the edges split where the far side changes."""
    out = []
    for zi, z in enumerate(zones):
        ss = []
        for e in edges(z["poly"]):
            cuts = []
            for zj, o in enumerate(zones):
                if zj == zi: continue
                for f in edges(o["poly"]):
                    iv = overlap(e, f)
                    if iv: cuts.append((iv[0], iv[1], zj))
            cuts.sort(); t = 0.0; parts = []
            for a, b, zj in cuts:
                if a > t + 1e-6: parts.append((t, a, None))
                parts.append((max(a, t), b, zj)); t = max(t, b)
            if t < 1 - 1e-6: parts.append((t, 1.0, None))
            (p, q) = e
            P = lambda t: (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
            for a, b, zj in parts:
                if ss and ss[-1][2] == zj and abs(a) < 1e-9 and False: pass
                ss.append((P(a), P(b), zj))
        merged = []                                             # (continuations within one zone: one side)
        for s in ss:
            if merged and merged[-1][2] == s[2] and abs(cross(merged[-1][0], merged[-1][1], s[1])) < 1e-3 and close(merged[-1][1], s[0]):
                merged[-1] = (merged[-1][0], s[1], s[2])
            else: merged.append(s)
        if len(merged) > 1 and merged[0][2] == merged[-1][2] and abs(cross(merged[-1][0], merged[-1][1], merged[0][1])) < 1e-3 and close(merged[-1][1], merged[0][0]):
            merged[0] = (merged[-1][0], merged[0][1], merged[0][2]); merged.pop()
        out.append(merged)
    return out


def cross(a, b, c): return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
def close(a, b): return abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
def near(a, b): return math.dist(a, b) < 0.05


def runs(zones, sd):
    """Wall sides that continue each other in a straight line (in any zones) get one run id."""
    walls = [(zi, k) for zi in range(len(sd)) for k, s in enumerate(sd[zi]) if s[2] is None]
    rid = {w: n for n, w in enumerate(walls)}
    def find(w):
        while rid[w] != w if isinstance(rid[w], tuple) else False: w = rid[w]
        return w
    parent = {w: w for w in walls}
    def root(w):
        while parent[w] != w: w = parent[w]
        return w
    for u in walls:
        for v in walls:
            if u >= v: continue
            (p, q, _), (r, s, _) = sd[u[0]][u[1]], sd[v[0]][v[1]]
            if abs(cross(p, q, r)) < 0.05 * math.dist(p, q) and abs(cross(p, q, s)) < 0.05 * math.dist(p, q) \
                    and (near(q, r) or near(s, p)) and (q[0] - p[0]) * (s[0] - r[0]) + (q[1] - p[1]) * (s[1] - r[1]) > 0:
                parent[root(u)] = root(v)
    roots = {}
    return {w: roots.setdefault(root(w), len(roots)) for w in walls}


def height(pl, x, y): return pl[0] + pl[1] * x + pl[2] * y


def zone_at(zones, x, y):
    for zi, z in enumerate(zones):
        p = z["poly"]
        if all(cross(p[i], p[(i + 1) % len(p)], (x, y)) >= -1e-6 for i in range(len(p))): return zi
    return None


def render(zones, sd, rn, x, y, ang, eye):
    """ang: 0 along +y, clockwise (radians); eye: height of the eye (absolute). True: a white pixel."""
    img = np.zeros((H, W), bool)
    fx, fy = math.sin(ang), math.cos(ang); rx, ry = fy, -fx
    z0 = zone_at(zones, x, y); lastrun = [None] * W
    for c in range(W):
        t = (c + 0.5 - W / 2) / F; dx, dy = fx + t * rx, fy + t * ry
        zi, top, bot, depth = z0, 0.0, float(H), 0.0
        Y = lambda h, d: H / 2 + F * (eye - h) / d
        for _ in range(64):
            best = None
            for k, (p, q, far) in enumerate(sd[zi]):
                ex, ey = q[0] - p[0], q[1] - p[1]; den = dx * ey - dy * ex
                if abs(den) < 1e-12: continue
                s = ((p[0] - x) * ey - (p[1] - y) * ex) / den; u = ((p[0] - x) * dy - (p[1] - y) * dx) / den
                if s > depth - 1e-9 and -1e-9 <= u <= 1 + 1e-9 and cross(p, q, (x, y)) >= -1e-9 and (best is None or s < best[0]):
                    best = (s, k, far)
            if best is None: break
            s, k, far = best; hx, hy = x + s * dx, y + s * dy; depth = s
            z = zones[zi]; ff, fc = height(z["floor"], hx, hy), height(z["ceil"], hx, hy)
            if far is None:
                a, b = max(top, Y(fc, s)), min(bot, Y(ff, s))
                if b > a: img[int(round(a)):int(round(b)), c] = True
                lastrun[c] = rn.get((zi, k)); break
            o = zones[far]; bf, bc = height(o["floor"], hx, hy), height(o["ceil"], hx, hy)
            if bc < fc:
                a, b = max(top, Y(fc, s)), min(bot, Y(max(bc, ff), s))
                if b > a: img[int(round(a)):int(round(b)), c] = True
                yl = Y(bc, s)                                   # the lintel's edge, seen from below
                if top <= yl < bot and c % 2 == 0 and bc > ff: img[min(H - 1, int(round(yl))), c] = True
            if bf > ff:
                a, b = max(top, Y(min(bf, fc), s)), min(bot, Y(ff, s))
                if b > a: img[int(round(a)):int(round(b)), c] = True
            elif bf < ff:                                       # a step down: its edge, seen from above
                yl = Y(ff, s)
                if top <= yl < bot and c % 2 == 0: img[min(H - 1, int(round(yl))), c] = True
            top = max(top, Y(min(fc, bc), s)); bot = min(bot, Y(max(ff, bf), s))
            if bot <= top: break
            zi = far
    for c in range(1, W):                                       # corner lines: where the wall's run changes
        if lastrun[c] is not None and lastrun[c - 1] is not None and lastrun[c] != lastrun[c - 1]:
            col = img[:, c] & img[:, c - 1]
            img[col, c] = False
    return img
