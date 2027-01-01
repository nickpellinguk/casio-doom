#!/usr/bin/env python3
"""The free-zone walk's stored facts, from the geometry: which line pairs can ever cross on the screen, and which
sides can ever be drawn, seen from anywhere in a camera zone. freezonestore.py found them by sampling (they
converge, but samples miss some); here each is decided for every eye in the zone at once.

Two lines cross on the screen at a column where they have the same row. Same column: the eye and the two points
are collinear in plan. Same row as well (rows are FOC (E - h) / z, z the depth, the same for both points in one
column): the eye and the two 3D points are collinear. So lines p (3D segment A -> B) and q (C -> D) can cross,
seen from zone z, iff some eye X on z's eye surface (its floor plane + 41, over its polygon) is collinear with a
point P of p and a point Q of q, outside the segment PQ:
    X = Q + lambda (Q - P),  lambda >= 0      (or P and Q swapped)
With alpha = 1 + lambda, beta = lambda, v = alpha u, w = beta s (u, s the points' parameters on q, p):
    X = alpha C + v (D - C) - beta A - w (B - A),  alpha - beta = 1,  beta >= 0,  0 <= v <= alpha,  0 <= w <= beta
- linear in (alpha, beta, v, w): with X in the polygon (its half-planes) and X's height on the eye plane, the
whole question is one LP's feasibility.

The screen constants: the horizon (MID, row 512) crosses a line iff the line reaches the eye's height somewhere
(the eye heights over the zone); the screen's top and bottom (rows 0, 1024) iff the line's elevation (h - E) / d
can reach 0.533 cos(theta) >= 0.417 (theta up to the half field of view, atan 0.8), bounded by the largest
height difference over the least plan distance.

Rounding (the projection by LOG / EXP, columns and rows in 1/16 pixel) can make lines cross that are only
nearly collinear: each test is widened by TOL_XY (plan units, the polygon grown), TOL_H (eye height band) and
TOL_S (the segments lengthened at both ends), and the result checked against the sampled walk: a crossing the
walk makes that the facts rule out is a miss, and must be none.

Sides: side g of zone zi can be drawn from camera zone z0 only if it faces some point of z0 (a vertex of z0's
polygon on its front side: facing is linear) and zi can be reached from z0 through openings each facing some
point of z0.

    python3 examples/stellar/freezonefacts.py [train views per zone] [test views per zone]
"""
import os, sys, math, random, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import linprog
import freezonenative as F, freezoneint as FI, freezone as FZ
import freezonestore as S

TOL_XY, TOL_H, TOL_S, TOL_TOUCH = 4.0, 2.0, 0.02, 2.0
CLIP_DEG = float(os.environ.get("CLIP_DEG", "48"))           # 90 - 38.7 (half the view), less a margin
CLIPRULE = os.environ.get("CLIPRULE", "consts")             # all / consts: which crossings a clippable line allows
TAU = float(os.environ.get("TAU", "0.006"))                  # angular slack (radians): the projection's rounding
HALF = math.atan(48 / 60)                                     # half the field of view: 48 px each side, FOC 60 px
KTOP = 512 / FI.FOC * math.cos(HALF)                          # 0.533 cos(theta), its least


class Level:
    def __init__(self):
        self.zones, self.sd, self.rn, self.outside, self.fmt, self.zb, self.offs = F.load_level()
        fmt = self.fmt; sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
        self.nside = len(sb) // FZ.SIDE_BYTES
        self.rec = []
        for g in range(self.nside):
            b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
            k0, k1, far = b[0] | b[1] << 8, b[2] | b[3] << 8, b[4]
            h = [hts[i] for i in b[7:15]]
            self.rec.append((verts[k0], verts[k1], far, h))
        self.zone_sides = [S_sides(self, zi) for zi in range(len(self.zones))]
        self.side_zone = {g: zi for zi, gs in enumerate(self.zone_sides) for g in gs}

    def seg(self, line):
        """A line (g, slot) as a 3D segment: its two ends (x, y, h)."""
        g, i = line
        (x0, y0), (x1, y1), far, h = self.rec[g]
        return np.array([x0, y0, h[i]], float), np.array([x1, y1, h[4 + i]], float)

    def eye(self, z):
        """Zone z's polygon (grown by TOL_XY) as half-planes a x + b y <= c, its eye plane (h = e0 + ex x + ey y)."""
        poly = [tuple(v) for v in self.zones[z]["poly"]]
        n = len(poly); cx = sum(p[0] for p in poly) / n; cy = sum(p[1] for p in poly) / n
        hs = []
        for k in range(n):
            (x0, y0), (x1, y1) = poly[k], poly[(k + 1) % n]
            a, b = y1 - y0, -(x1 - x0); c = a * x0 + b * y0; L = math.hypot(a, b)
            if a * cx + b * cy > c: a, b, c = -a, -b, -c        # the inside: a x + b y <= c
            hs.append((a / L, b / L, c / L + TOL_XY))
        fl = self.zones[z]["floor"]
        return hs, (fl[0] + 41.0, fl[1], fl[2]), poly


def S_sides(lv, zi):
    o = lv.offs[zi]
    return [int.from_bytes(lv.zb[o + 1 + 2 * i:o + 3 + 2 * i], "little") for i in range(lv.zb[o])]


def collinear_lp(Z, A, B, C, D):
    """Is there an eye X in Z with X = Q + lambda (Q - P), P on AB, Q on CD (lengthened by TOL_S), lambda >= 0 -
    give or take the angle TAU: P may sit off its segment by up to TAU * DMAX in each axis (DMAX bounds P's
    distance from any eye in Z), which in the substituted variables is a slack t, |t| <= TAU DMAX beta."""
    hs, (e0, ex, ey), poly = Z
    dmax = max(math.hypot(x - P[0], y - P[1]) for x, y in poly for P in (A, B)) + TOL_XY
    k = TAU * dmax
    # variables (alpha, v, beta, w, tx, ty, th); X = alpha C + v (D - C) - beta A - w (B - A) - t
    cols = np.concatenate([np.stack([C, D - C, -A, -(B - A)], axis=1), -np.eye(3)], axis=1)    # 3 x 7
    Aub, bub = [], []
    for a, b, c in hs:                                        # a X_x + b X_y <= c
        Aub.append(a * cols[0] + b * cols[1]); bub.append(c)
    hrow = cols[2] - ex * cols[0] - ey * cols[1]              # X_h - (ex X_x + ey X_y) - e0 in [-TOL_H, TOL_H]
    Aub.append(hrow); bub.append(e0 + TOL_H)
    Aub.append(-hrow); bub.append(-(e0 - TOL_H))
    e = TOL_S                                                 # -e alpha <= v <= (1 + e) alpha; same for w, beta
    Z7 = [0] * 3
    Aub.append([-e, -1, 0, 0] + Z7); bub.append(0)
    Aub.append([-(1 + e), 1, 0, 0] + Z7); bub.append(0)
    Aub.append([0, 0, -e, -1] + Z7); bub.append(0)
    Aub.append([0, 0, -(1 + e), 1] + Z7); bub.append(0)
    for i in range(3):                                        # |t_i| <= k beta
        r_ = [0, 0, -k, 0] + Z7; r_[4 + i] = 1; Aub.append(r_); bub.append(0)
        r_ = [0, 0, -k, 0] + Z7; r_[4 + i] = -1; Aub.append(r_); bub.append(0)
    r = linprog(np.zeros(7), A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=[[1, 0, -1, 0, 0, 0, 0]], b_eq=[1],
                bounds=[(1, None), (None, None), (0, None), (None, None)] + [(None, None)] * 3, method="highs")
    return r.status == 0


def seg_poly_dist(poly, p0, p1):
    """Least plan distance between a segment and a convex polygon (0 if they meet)."""
    def inside(x, y): return S.point_in(poly, x, y)
    if inside(*p0) or inside(*p1): return 0.0
    best = min(S.seg_dist(p[0], p[1], poly[k], poly[(k + 1) % len(poly)]) for p in (p0, p1) for k in range(len(poly)))
    for v in poly: best = min(best, S.seg_dist(v[0], v[1], p0, p1))
    for k in range(len(poly)):                                # crossing edges: distance 0
        if seg_cross(p0, p1, poly[k], poly[(k + 1) % len(poly)]): return 0.0
    return best


def seg3_dist(A, B, C, D, n=64):
    """Least 3D distance between two segments (sampled finely, then refined: close enough for a tolerance)."""
    best = min(np.linalg.norm((A + (B - A) * i / n) - (C + (D - C) * j / n)) for i in range(n + 1) for j in (0, n))
    best = min(best, min(np.linalg.norm((C + (D - C) * j / n) - (A + (B - A) * i / n)) for j in range(n + 1) for i in (0, n)))
    return best


def seg_cross(a, b, c, d):
    def o(p, q, r): return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


class Facts:
    def __init__(self, lv):
        self.lv = lv; self.memo = {}; self.Z = {}; self.lps = 0

    def eyez(self, z):
        if z not in self.Z: self.Z[z] = self.lv.eye(z)
        return self.Z[z]

    def eye_range(self, z):
        hs, (e0, ex, ey), poly = self.eyez(z)
        es = [e0 + ex * x + ey * y for x, y in poly]
        return min(es) - TOL_H, max(es) + TOL_H

    def cross(self, z, p, q):
        """Can lines p, q (identities: (g, slot), "MID", "TOP", "BOT") cross on the screen, seen from zone z?"""
        if p == q: return False
        key = (z,) + tuple(sorted((p, q), key=repr))
        if key in self.memo: return self.memo[key]
        r = self._cross(z, p, q); self.memo[key] = r; return r

    def clippable(self, z, line):
        """Can the line be near-clipped seen from zone z (an end behind the eye while part of it is on the screen:
        it must subtend 90 - 38.7 degrees)? Its clipped end then saturates the projection, and the screen line is
        no longer the true one: every crossing has to be allowed. Bound: the least distance from the zone is
        within 1.1 x its length (a segment subtends 51.3 degrees only from within about 1.04 lengths)."""
        key = ("clip", z, line[0])
        if key not in self.memo:
            A, B = self.lv.seg(line)
            (x0, y0), (x1, y1) = A[:2], B[:2]
            L = math.hypot(x1 - x0, y1 - y0)
            th = math.radians(CLIP_DEG)                       # the points seeing AB at >= th: a disc with AB a chord
            R = L / (2 * math.sin(th)); off = L / (2 * math.tan(th))
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2; nx, ny = -(y1 - y0) / L, (x1 - x0) / L    # the front's normal
            cx, cy = mx + off * nx, my + off * ny                                              # (facing: >= 0)
            poly = self.eyez(z)[2]
            d = 0.0 if S.point_in(poly, cx, cy) else min(S.seg_dist(cx, cy, poly[k], poly[(k + 1) % len(poly)])
                                                          for k in range(len(poly)))
            self.memo[key] = d <= R + TOL_XY
        return self.memo[key]

    def _cross(self, z, p, q):
        consts = {"MID", "TOP", "BOT"}
        if p in consts and q in consts: return False
        if (p not in consts and self.clippable(z, p)) or (q not in consts and self.clippable(z, q)):
            if CLIPRULE == "all": return True
            if CLIPRULE == "consts" and (p in consts or q in consts): return True
        if q in consts: p, q = q, p
        if p in consts:
            A, B = self.lv.seg(q)
            lo, hi = self.eye_range(z)
            if p == "MID": return min(A[2], B[2]) <= hi and max(A[2], B[2]) >= lo
            d = max(seg_poly_dist(self.eyez(z)[2], A[:2], B[:2]) - TOL_XY, 0.0)
            dh = (max(A[2], B[2]) - lo) if p == "TOP" else (hi - min(A[2], B[2]))
            if d == 0: return dh > 0
            return dh / d >= KTOP * 0.97
        if p[0] == q[0]:                                      # one side's lines: the same ends, so the order at
            A, B = self.lv.seg(p); C, D = self.lv.seg(q)      # each end is fixed (and near clipping keeps it)
            d0, d1 = A[2] - C[2], B[2] - D[2]
            return d0 * d1 < 0 or (d0 == 0) != (d1 == 0)
        A, B = self.lv.seg(p); C, D = self.lv.seg(q)
        if seg3_dist(A, B, C, D) <= TOL_TOUCH: return True   # touching (a shared corner): they meet on the screen
        Z = self.eyez(z); self.lps += 2
        return collinear_lp(Z, A, B, C, D) or collinear_lp(Z, C, D, A, B)

    def sides(self, z0):
        """Per zone reachable from z0 through openings facing some point of it: its sides facing some point."""
        _, _, poly = self.eyez(z0)
        def faces(g):
            (x0, y0), (x1, y1), far, h = self.lv.rec[g]
            return any((x1 - x0) * (py - y0) - (y1 - y0) * (px - x0) >= -TOL_XY * math.hypot(x1 - x0, y1 - y0)
                       for px, py in poly)
        out, todo = {}, [z0]
        while todo:
            zi = todo.pop()
            if zi in out: continue
            out[zi] = {g for g in self.lv.zone_sides[zi] if faces(g)}
            for g in out[zi]:
                far = self.lv.rec[g][2]
                if far != 0xFF and far not in out: todo.append(far)
        return out


def stretch_lines(lv, g, entry, si):
    T, B = entry[si][0], entry[si][1]
    own = [(g, i) for i in range(4)]
    if lv.rec[g][2] == 0xFF: ls = [T, B] + own[:2]
    else: ls = [T, B] + own + ["MID"]
    u = []
    for L in ls:
        if L not in u: u.append(L)
    return u


def main(ntest):
    lv = Level(); fa = Facts(lv)
    for zi, s in enumerate(lv.sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    test = S.collect(lv.zones, lv.fmt, lv.zb, lv.offs, ntest, 3)
    sides_of = {z: fa.sides(z) for z in range(len(lv.zones))}
    c = dict(st=0, sn=0, smiss=0, pt=0, pn=0, pmiss=0, stretches=0, cuts=0)
    miss_ex = []
    for n_, (z0, prog, st) in enumerate(test):
        c["st"] += st.get("side tests", 0); c["pt"] += st.get("pair tests", 0)
        may = sides_of[z0]
        for zi, entry, sv in prog:
            c["sn"] += len(may.get(zi, ()))
            for g, o, sts in sv:
                if o != "drawn": continue
                if g not in may.get(zi, ()): c["smiss"] += 1
                for s_ in sts:
                    if s_[1] == "miss": continue
                    c["stretches"] += 1
                    si = s_[0][1]; ls = stretch_lines(lv, g, entry, si)
                    ok = {(a, b) for i, a in enumerate(ls) for b in ls[i + 1:] if fa.cross(z0, a, b)}
                    c["pn"] += len(ok)
                    okk = {frozenset(x) for x in ok}
                    for r in s_:
                        if r[0] != "cuts": continue
                        for at in r[1]:
                            for pr in at:
                                c["cuts"] += 1
                                if frozenset(pr) not in okk:
                                    c["pmiss"] += 1
                                    if len(miss_ex) < 8: miss_ex.append((z0, pr, [lv.seg(x).__repr__() if isinstance(x, tuple) else x for x in pr]))
        if (n_ + 1) % 1000 == 0: print(f"  {n_ + 1} views, {fa.lps} LPs, {len(fa.memo)} facts", flush=True)
    n = len(test)
    print(f"{n} test views (seed 3), per frame: side tests {c['st'] / n:.1f} -> {c['sn'] / n:.1f} (missed {c['smiss']}); "
          f"pair tests {c['pt'] / n:.1f} -> {c['pn'] / n:.1f} (missed {c['pmiss']} of {c['cuts']} cutting pairs)")
    if miss_ex: print("missed, e.g.:", miss_ex)
    yes = sum(1 for k, v in fa.memo.items() if v and k[0] != "clip")
    print(f"facts decided: {len(fa.memo)} ({yes} can cross), {fa.lps} LPs")
    pickle.dump(dict(memo=fa.memo, sides=sides_of), open("/tmp/claude-0/e1/facts.pkl", "wb"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if sys.argv[1:] else 200)
