#!/usr/bin/env python3
"""zonescreen.py reshaped for the NM-320: the native code's spec.

zonepolyflat.py's ROM records, tree walk and projection; zonescreen.py's screen polygons, with every
operation one the native code does:

  - MULS: a signed 16 x 16-bit product (quarter squares), FDIV: floor(n / d), n signed 32-bit, d > 0
    16-bit, giving the quotient (16-bit) and remainder. rdiv(n, d) = FDIV(2 n + d, 2 d).
  - Points (x, y) in 1/16 column / row, y kept within +-YLIM, so products of differences fit 24 bits.
  - A crossing with a vertical line: one MULS, one rdiv. With a sloped line: its two side values (already
    found by the tests), cut down to under 2^12 apart by halving, then two MULS and two rdivs.
  - An edge's rows: y(c) = y0 + rdiv((16 c + 8 - x0) dy, dx) per column from its left end, stepped by
    adding (one FDIV for the start, one for the step).
RAM per depth: the window (n, then n points); crease segments (two points) and corner spans for the finish.

    python3 examples/stellar/zonescreenflat.py      # against zonescreen.py and zoneint.py over the walk
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zoneportal as ZP, zoneint as M, zonepolyint as PI
import zonepolyflat as PF
from zoneint import W, H

YLIM = 2048
XW, YH = 16 * W, 16 * H
SIDEB, TREEB, SIDEP = PF.SIDEB, PF.TREEB, PF.SIDEP
OPS = {}
def op(k, n=1): OPS[k] = OPS.get(k, 0) + n


def muls(a, b):
    assert -(1 << 15) <= a < (1 << 15) and -(1 << 15) <= b < (1 << 15), (a, b)
    op("mul"); return a * b


def fdiv(n, d):
    assert 0 < d < (1 << 15) and -(1 << 31) <= n < (1 << 31), (n, d)
    op("div"); q = n // d
    assert -(1 << 15) <= q < (1 << 15), (n, d)
    return q, n - q * d


def rdiv(n, d): return fdiv(2 * n + d, 2 * d)[0]


def canon(P, Q): return (P, Q) if (P[0], P[1]) <= (Q[0], Q[1]) else (Q, P)


def cross(A, B, P):                               # > 0: P inside (A -> B clockwise on screen)
    op("cross"); return muls(B[0] - A[0], P[1] - A[1]) - muls(B[1] - A[1], P[0] - A[0])


def side(A, B, P):
    if A[0] == B[0]: return (A[0] - P[0]) if B[1] > A[1] else (P[0] - A[0])
    return cross(A, B, P)


def at_x(P, Q, x):
    P, Q = canon(P, Q); op("x-cross")
    return (x, P[1] + rdiv(muls(x - P[0], Q[1] - P[1]), Q[0] - P[0]))


def at_line(P, Q, sp, sq):
    """The crossing of PQ with the line whose side values at P, Q are sp, sq (opposite signs)."""
    if (Q[0], Q[1]) < (P[0], P[1]): P, Q, sp, sq = Q, P, sq, sp
    op("line-cross")
    while abs(sp - sq) >= 4096: sp >>= 1; sq >>= 1
    d = sp - sq
    if d < 0: sp, d = -sp, -d
    return (P[0] + rdiv(muls(Q[0] - P[0], sp), d), P[1] + rdiv(muls(Q[1] - P[1], sp), d))


def crossing(P, Q, A, B, sp, sq): return at_x(P, Q, A[0]) if A[0] == B[0] else at_line(P, Q, sp, sq)


def clip(poly, win):
    out = poly
    for i in range(len(win)):
        A, B = win[i], win[(i + 1) % len(win)]
        if not out: return []
        src, out = out, []
        sv = [side(A, B, P) for P in src]
        for j in range(len(src)):
            P, Q = src[j], src[(j + 1) % len(src)]
            sp, sq = sv[j], sv[(j + 1) % len(src)]
            if sp >= 0: out.append(P)
            if (sp > 0 and sq < 0) or (sp < 0 and sq > 0): out.append(crossing(P, Q, A, B, sp, sq))
        dd = []
        for p in out:
            if not dd or p != dd[-1]: dd.append(p)
        while len(dd) > 1 and dd[0] == dd[-1]: dd.pop()
        out = dd
    return out if len(out) >= 3 else []


def clip_seg(P, Q, win):
    for i in range(len(win)):
        A, B = win[i], win[(i + 1) % len(win)]
        sp, sq = side(A, B, P), side(A, B, Q)
        if sp < 0 and sq < 0: return None
        if sp < 0 or sq < 0:
            if sp == 0 or sq == 0: (P, Q) = (Q, Q) if sp < 0 else (P, P); continue
            X = crossing(P, Q, A, B, sp, sq)
            if sp < 0: P = X
            else: Q = X
    return P, Q


def col_range(win, x):
    """Top and bottom y of win along x (None if it misses)."""
    ys = []
    for i in range(len(win)):
        P, Q = win[i], win[(i + 1) % len(win)]
        if P[0] == Q[0]:
            if P[0] == x: ys += [P[1], Q[1]]
            continue
        if min(P[0], Q[0]) <= x <= max(P[0], Q[0]): ys.append(at_x(P, Q, x)[1])
    return (min(ys), max(ys)) if ys else None


def edge_rows(P, Q):
    """(first column, rows y(c) for the columns whose centre is in [P.x, Q.x), within the screen)."""
    P, Q = canon(P, Q)
    dx, dy = Q[0] - P[0], Q[1] - P[1]
    c0, c1 = max((P[0] + 7) >> 4, 0), min((Q[0] + 7) >> 4, W)
    if dx == 0 or c1 <= c0: return c0, []
    q, r = fdiv(2 * muls(16 * c0 + 8 - P[0], dy) + dx, 2 * dx)      # y(c) - y0 = q, remainder r
    sq, sr = fdiv(32 * dy, 2 * dx)                                  # the step
    out = []
    for c in range(c0, c1):
        out.append(P[1] + q)
        q += sq; r += sr
        if r >= 2 * dx: q += 1; r -= 2 * dx
    return c0, out


def row(y): return (y + 7) >> 4


def render(px, pz, a, eyh, stats=None):
    OPS.clear()
    tabs = M.frame_tables(px, pz, a)
    LDH = {}
    for k, h in enumerate(M.HEIGHTS):
        d = eyh - h; LDH[k] = (M.LOG(abs(d)), d < 0, d == 0)
    z0 = ZP.ZONE_OF[(px >> 8, pz >> 8)]
    tog = np.zeros((H + 1, W), bool)
    dots = []
    proj = {}

    def project(g):
        if g in proj: return proj[g]
        ax, pos, E0, E1, a0, a1, hs = SIDEP[g][:7]
        r = PI.project_ends(M.corner(tabs, *E0), M.corner(tabs, *E1))
        if r is not None: r.update(hs=hs, Y={})
        proj[g] = r; return r

    def y(p, k, slot):
        if (k, slot) not in p["Y"]:
            op("vertex"); v = PI.y_end(p, k, LDH[p["hs"][slot]]) >> 4
            p["Y"][(k, slot)] = max(-YLIM, min(YLIM, v))
        return p["Y"][(k, slot)]

    def quad(p, lo, hi):
        xa, xb = p["X"]
        return [(xa, y(p, 0, hi)), (xb, y(p, 1, hi)), (xb, y(p, 1, lo)), (xa, y(p, 0, lo))]

    def toggles(poly):
        for i in range(len(poly)):
            c0, rows = edge_rows(poly[i], poly[(i + 1) % len(poly)])
            for k, yy in enumerate(rows): tog[min(max(row(yy), 0), H), c0 + k] ^= True
            op("toggle", len(rows))

    tb = TREEB[z0]
    screen = [(0, 0), (XW, 0), (XW, YH), (0, YH)]
    stack = []
    o = 0
    while o < len(tb):
        depth, skip, g_op, n = tb[o:o + 4]
        sides = tb[o + 4:o + 4 + n]
        del stack[depth:]
        win = stack[depth - 1] if depth else screen
        if depth:
            ax, pos, E0, E1, a0, a1, hs, opn = SIDEP[g_op][:8]
            d, along = (2 * px - 512 * pos, pz) if ax == 0 else (2 * pz - 512 * pos, px)
            if not (abs(d) < M.NEAR and 256 * a0 <= along <= 256 * a1):
                p = project(g_op)
                if p is not None:
                    q = quad(p, opn[0], opn[1])
                    if not p["true"][0] and q[0][0] > 0 and q[1][0] > q[0][0]:
                        q[0] = at_x(q[0], q[1], 0); q[3] = at_x(q[3], q[2], 0)
                    if not p["true"][1] and q[1][0] < XW and q[1][0] > q[0][0]:
                        q[1] = at_x(q[0], q[1], XW); q[2] = at_x(q[3], q[2], XW)
                    win = clip(q, win)
                if p is None or not win: o += skip; continue
        stack.append(win)
        for g in sides:
            p = project(g)
            if p is None: continue
            ax, pos, E0, E1, a0, a1, hs, opn, faces, creases, ends = SIDEP[g]
            if p["X"][1] > p["X"][0]:
                for l, h in faces:
                    poly = clip(quad(p, l, h), win)
                    if poly: toggles(poly)
                for sl, cond in creases:
                    hgt = M.HEIGHTS[hs[sl]]
                    if cond == 1 and not hgt >= eyh or cond == 2 and not hgt <= eyh: continue
                    sg = clip_seg((p["X"][0], y(p, 0, sl)), (p["X"][1], y(p, 1, sl)), win)
                    if sg is None: continue
                    c0, rows = edge_rows(*sg)
                    for k, yy in enumerate(rows): dots.append((c0 + k, yy >> 4))
            for k in (0, 1):
                if not p["true"][k]: continue
                col = p["X"][k] >> 4
                if not (0 <= col < W): continue
                rg = col_range(win, 16 * col + 8)
                if rg is None: continue
                for ht, lt in ends[p["orig"][k]]:
                    ya, yb = max(rg[0], y(p, k, ht)), min(rg[1], y(p, k, lt))
                    for r in range(max(0, row(ya)), min(H, row(yb))): dots.append((col, r))
        o += 4 + n
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)
    for c, r in dots:
        if 0 <= r < H: img[r, c] = True
    if stats is not None: stats.append(dict(OPS))
    return img


if __name__ == "__main__":
    import zonescreen as S
    st, d1, d2 = [], [], []
    for i in range(D.NF):
        pose = M.pose(i / D.NF)
        a = render(*pose, st)
        d1.append(int((a != S.render(*pose)).sum())); d2.append(int((a != M.render(*pose)).sum()))
    print(f"against zonescreen.py: {np.mean(d1):.1f} pixels a frame (max {max(d1)}); against zoneint.py: {np.mean(d2):.1f} (max {max(d2)})")
    for k in ("mul", "div", "cross", "x-cross", "line-cross", "vertex", "toggle"):
        print(k, f"{np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})")
