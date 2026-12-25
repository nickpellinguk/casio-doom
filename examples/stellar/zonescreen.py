#!/usr/bin/env python3
"""Screen-space model: zone trees of openings, windows and faces as convex screen polygons.

  - Projection is the only 3D step (zonepolyint.py's: near plane and view sides in camera space, then X of
    each end and Y of each height at each end). Points are (x, y) in 1/16 of a column / row.
  - A wall face is a quad with vertical sides: (xa, top a), (xb, top b), (xb, bottom b), (xa, bottom a).
  - A window is a convex polygon: the screen's rectangle, then each opening's quad clipped to its parent's
    window (convex clipped by convex stays convex). An opening end cut by the view or the near plane runs
    on to the screen's edge (its edges' rows there: an intersection with a vertical line).
  - Clipping is Sutherland-Hodgman against the window's edges. Most are vertical (an opening's sides): the
    crossing is the subject edge's row at that x. The rest (openings' tops and bottoms) are line-line.
  - Drawing: each non-vertical edge of a clipped face toggles one row per column it spans (the fill pass
    makes the face); crease lines are their segment clipped to the window; corner lines a vertical segment
    clipped to it. An edge is always evaluated from its left end, so two faces sharing it toggle the same rows.

    python3 examples/stellar/zonescreen.py [sheet.png]     # against zoneint.py, with op counts
"""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zonewalk as ZW, zoneportal as ZP, zoneint as M, zonepolyint as PI
from zoneint import LOG, NEAR, W, H

XW, YH = 16 * W, 16 * H
YLIM = 1 << 14                                     # rows kept within +-1024 (a point beyond is off-screen anyway)
OPS = defaultdict(int)


def op(k, n=1): OPS[k] += n


def rdiv(n, d):                                    # n / d rounded (d != 0)
    if d < 0: n, d = -n, -d
    return (2 * n + d) // (2 * d)


# ---------------------------------------------------------------- screen geometry
def canon(P, Q): return (P, Q) if (P[0], P[1]) <= (Q[0], Q[1]) else (Q, P)


def at_x(P, Q, x):
    """The point of segment PQ at column position x (a crossing with a vertical line)."""
    op("x-cross"); P, Q = canon(P, Q)
    return (x, P[1] + rdiv((x - P[0]) * (Q[1] - P[1]), Q[0] - P[0]))


def at_line(P, Q, A, B):
    """The crossing of segment PQ with the line AB."""
    op("line-cross"); P, Q = canon(P, Q)
    d1 = (B[0] - A[0]) * (P[1] - A[1]) - (B[1] - A[1]) * (P[0] - A[0])
    d2 = (B[0] - A[0]) * (Q[1] - A[1]) - (B[1] - A[1]) * (Q[0] - A[0])
    t_n, t_d = d1, d1 - d2
    return (P[0] + rdiv((Q[0] - P[0]) * t_n, t_d), P[1] + rdiv((Q[1] - P[1]) * t_n, t_d))


def side(A, B, P):                                 # > 0: P on the inside (right, as y runs down) of A -> B
    if A[0] == B[0]: op("x-test"); return (P[0] - A[0]) * (1 if B[1] > A[1] else -1) * -1
    op("line-test"); return (B[0] - A[0]) * (P[1] - A[1]) - (B[1] - A[1]) * (P[0] - A[0])


def clip(poly, win):
    """Sutherland-Hodgman: convex poly (clockwise on screen) clipped by convex win."""
    out = poly
    for i in range(len(win)):
        A, B = win[i], win[(i + 1) % len(win)]
        if not out: return []
        src, out = out, []
        for j in range(len(src)):
            P, Q = src[j], src[(j + 1) % len(src)]
            sp, sq = side(A, B, P), side(A, B, Q)
            if sp >= 0: out.append(P)
            if (sp >= 0) != (sq >= 0) and sp != 0 and sq != 0:
                out.append(at_x(P, Q, A[0]) if A[0] == B[0] else at_line(P, Q, A, B))
        dd = []
        for p in out:
            if not dd or p != dd[-1]: dd.append(p)
        while len(dd) > 1 and dd[0] == dd[-1]: dd.pop()
        out = dd
    return out if len(out) >= 3 else []


def clip_seg(P, Q, win):
    """A segment clipped by convex win (None: outside)."""
    for i in range(len(win)):
        A, B = win[i], win[(i + 1) % len(win)]
        sp, sq = side(A, B, P), side(A, B, Q)
        if sp < 0 and sq < 0: return None
        if sp < 0 or sq < 0:
            X = at_x(P, Q, A[0]) if A[0] == B[0] else at_line(P, Q, A, B)
            if sp < 0: P = X
            else: Q = X
    return P, Q


def col_range(win, col):
    """Top and bottom y of win along column col's centre (None if it misses)."""
    x = 16 * col + 8
    ys = []
    for i in range(len(win)):
        P, Q = win[i], win[(i + 1) % len(win)]
        if P[0] == Q[0]:
            if P[0] == x: ys += [P[1], Q[1]]
            continue
        lo, hi = min(P[0], Q[0]), max(P[0], Q[0])
        if lo <= x <= hi: ys.append(at_x(P, Q, x)[1])
    return (min(ys), max(ys)) if ys else None


def row(y): return (y + 7) >> 4


# ---------------------------------------------------------------- one frame
def render(px, pz, a, eyh, stats=None):
    OPS.clear()
    tabs = M.frame_tables(px, pz, a)
    LDH = {}
    for h in M.HEIGHTS:
        d = eyh - h; LDH[h] = (LOG(abs(d)), d < 0, d == 0)
    z0 = ZP.ZONE_OF[(px >> 8, pz >> 8)]
    tree = ZP.trees()[z0]
    tog = np.zeros((H + 1, W), bool)
    dots = []
    proj = {}

    def project(z, s):
        if (z, s) not in proj:
            ax, pos, a0, a1 = ZP.SIDES[z][s][:4]
            e = [(pos, a0), (pos, a1)] if ax == "x" else [(a0, pos), (a1, pos)]
            r = PI.project_ends(M.corner(tabs, *e[0]), M.corner(tabs, *e[1]))
            if r is not None: r.update(ends=[e[k] for k in r["orig"]], Y={})
            proj[(z, s)] = r
        return proj[(z, s)]

    def y(p, k, h):                                # 1/16 row of height h at end k
        if (k, h) not in p["Y"]:
            op("vertex"); v = PI.y_end(p, k, LDH[h]) >> 4
            p["Y"][(k, h)] = max(-YLIM, min(YLIM, v))
        return p["Y"][(k, h)]

    def quad(p, lo, hi):                           # clockwise: top left to right, then bottom right to left
        xa, xb = p["X"]
        return [(xa, y(p, 0, hi)), (xb, y(p, 1, hi)), (xb, y(p, 1, lo)), (xa, y(p, 0, lo))]

    def toggles(poly):
        for i in range(len(poly)):
            P, Q = canon(poly[i], poly[(i + 1) % len(poly)])
            if P[0] == Q[0]: continue
            c0, c1 = (P[0] + 7) >> 4, (Q[0] + 7) >> 4     # columns whose centre is in [P.x, Q.x)
            for c in range(max(c0, 0), min(c1, W)):
                yy = P[1] + rdiv((16 * c + 8 - P[0]) * (Q[1] - P[1]), Q[0] - P[0])
                tog[min(max(row(yy), 0), H), c] ^= True
            op("toggle", max(0, min(c1, W) - max(c0, 0)))

    def hq(h): return round(256 * h)

    screen = [(0, 0), (XW, 0), (XW, YH), (0, YH)]
    wins = {}
    for chain in sorted(tree, key=len):
        if chain and chain[:-1] not in wins: continue
        win = wins[chain[:-1]] if chain else screen
        if chain:
            zp = ZP.zone_at(z0, chain[:-1]); s = chain[-1]; ax, pos, a0, a1, sgn, far = ZP.SIDES[zp][s]
            op("opening")
            d, along = (2 * px - 512 * pos, pz) if ax == "x" else (2 * pz - 512 * pos, px)
            if not (abs(d) < NEAR and 256 * a0 <= along <= 256 * a1):
                p = project(zp, s)
                if p is None: continue
                lo, hi = ZP.faces(zp, far)[1]
                q = quad(p, hq(lo), hq(hi))
                # an end cut by the view or the near plane runs on to the screen's edge
                if not p["true"][0] and q[0][0] > 0 and q[1][0] > q[0][0]:
                    q[0] = at_x(q[0], q[1], 0); q[3] = at_x(q[3], q[2], 0)
                if not p["true"][1] and q[1][0] < XW and q[1][0] > q[0][0]:
                    q[1] = at_x(q[0], q[1], XW); q[2] = at_x(q[3], q[2], XW)
                win = clip(q, win)
                if not win: continue
        wins[chain] = win
        z = ZP.zone_at(z0, chain)
        fl, ce = ZP.heights(z)
        for s in sorted(tree[chain]):
            ax, pos, a0, a1, sgn, far = ZP.SIDES[z][s]
            wr, opening = ZP.faces(z, far)
            p = project(z, s)
            if p is None: continue
            op("side")
            if p["X"][1] > p["X"][0]:
                for l, h in wr:
                    poly = clip(quad(p, hq(l), hq(h)), win)
                    if poly: op("polygon"); toggles(poly)
                if opening is not None:              # step and lintel edges: the crease clipped to the window
                    bf, bc = ZP.heights(far)
                    for cond, h in ((bf > fl and hq(bf) >= eyh, bf), (bf < fl, fl), (bc < ce and hq(bc) <= eyh, bc), (bc > ce, ce)):
                        if not cond: continue
                        sg = clip_seg((p["X"][0], y(p, 0, hq(h))), (p["X"][1], y(p, 1, hq(h))), win)
                        if sg is None: continue
                        P, Q = canon(*sg)
                        if Q[0] == P[0]: continue
                        for c in range(max((P[0] + 7) >> 4, 0), min((Q[0] + 7) >> 4, W)):
                            dots.append((c, (P[1] + rdiv((16 * c + 8 - P[0]) * (Q[1] - P[1]), Q[0] - P[0])) >> 4))
                            op("crease px")
            for k in (0, 1):                         # corner lines at true ends
                if not p["true"][k]: continue
                col = p["X"][k] >> 4
                if not (0 <= col < W): continue
                rg = col_range(win, col)
                if rg is None: continue
                (i, j) = p["ends"][k]
                lo_end = (a0 == (j if ax == "x" else i))
                aend = a0 - 1 if lo_end else a1
                fr, bk = ZP.unit_front_back(ax, pos, aend, sgn)
                share = ZW.white_ranges(fr, bk) if fr is not None and fr != bk else []
                for l, h in wr:
                    cuts = [(l, h)]
                    for sl, sh in share:
                        cuts = [q for (u, v) in cuts for q in ((u, min(v, sl)), (max(u, sh), v)) if q[1] > q[0]]
                    for l2, h2 in cuts:
                        ya, yb = max(rg[0], y(p, k, hq(h2))), min(rg[1], y(p, k, hq(l2)))
                        for r in range(max(0, row(ya)), min(H, row(yb))): dots.append((col, r)); op("crease px")
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)
    for c, r in dots:
        if 0 <= r < H: img[r, c] = True
    if stats is not None: stats.append(dict(OPS, log=M.OPS.get("log", 0), exp=M.OPS.get("exp", 0)))
    return img


if __name__ == "__main__":
    from PIL import Image
    st, dd, imgs, ref = [], [], [], []
    for i in range(D.NF):
        M.OPS.clear()
        pose = M.pose(i / D.NF)
        img = render(*pose, st); imgs.append(img)
        r = M.render(*pose); ref.append(r)
        dd.append(int((img != r).sum()))
    keys = ["log", "exp", "opening", "side", "vertex", "polygon", "x-test", "line-test", "x-cross", "line-cross", "toggle", "crease px"]
    print("a frame (mean, max): " + ", ".join(f"{k} {np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})" for k in keys))
    print(f"differs from zoneint.py by {np.mean(dd):.1f} pixels a frame (median {np.median(dd):.0f}, max {max(dd)} at {int(np.argmax(dd))})")
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, D.NF, D.NF // 8):
            tiles.append(np.vstack([np.pad(np.where(x, 30, 215).astype(np.uint8), 2, constant_values=255) for x in (imgs[i], ref[i])]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
