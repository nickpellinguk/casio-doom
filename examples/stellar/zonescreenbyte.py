#!/usr/bin/env python3
"""zonescreen.py in small screen maths: x a whole column (a byte), y a quarter row (-512..511).

Projection as zonescreenflat.py; each quad is cut at the screen's sides (16-bit, a few a frame), then
everything is small: a crossing with a vertical window edge is one 8 x 16 product and one divide by a
byte; a side test against a sloped edge two such products; a sloped crossing has the side values
halved to under 1024 apart; an edge's rows step by a DDA set up with two divides.
XS, YS (units a column / row) and LIM are settable: whole rows (YS = 1) leave one-row slivers where
nearly flat edges meet; quarter rows don't.

    python3 examples/stellar/zonescreenbyte.py      # against zonescreen.py and zoneint.py over the walk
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
BITS = {}
LIM = 1024
XS, YS = 1, 4                                     # units: 1/XS column, 1/YS row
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


def bdiv(n, d):                                   # byte divide: |n| < 2^16, 0 < d < 256 -> floor
    op("bdiv"); BITS["div_n"] = max(BITS.get("div_n", 0), abs(n).bit_length()); BITS["div_d"] = max(BITS.get("div_d", 0), d.bit_length()); return n // d


def bmul(a, b):                                   # 8 x 8 signed (|a|, |b| < 256)
    op("bmul"); BITS["mul"] = max(BITS.get("mul", 0), abs(a).bit_length(), abs(b).bit_length()); return a * b


def canon(P, Q): return (P, Q) if P <= Q else (Q, P)


def side(A, B, P):                                # > 0 inside; vertical window edges: a compare
    if A[0] == B[0]: return (A[0] - P[0]) if B[1] > A[1] else (P[0] - A[0])
    op("cross"); return bmul(B[0] - A[0], P[1] - A[1]) - bmul(B[1] - A[1], P[0] - A[0])


def at_x(P, Q, x):                                # PQ at column boundary x (rounded)
    P, Q = canon(P, Q); op("x-cross"); dx = Q[0] - P[0]
    return (x, P[1] + bdiv(bmul(x - P[0], Q[1] - P[1]) + (dx >> 1), dx))


def at_line(P, Q, sp, sq):
    if Q < P: P, Q, sp, sq = Q, P, sq, sp
    op("line-cross")
    while abs(sp - sq) >= LIM: sp >>= 1; sq >>= 1
    d = sp - sq
    if d < 0: sp, d = -sp, -d
    if d == 0: return P
    return (P[0] + bdiv(bmul(Q[0] - P[0], sp) + (d >> 1), d), P[1] + bdiv(bmul(Q[1] - P[1], sp) + (d >> 1), d))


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


def centre_y(P, Q, c):                            # PQ's y at column c's centre (rounded)
    P, Q = canon(P, Q); dx, dy = Q[0] - P[0], Q[1] - P[1]
    return P[1] + bdiv(bmul(2 * (c * XS - P[0]) + XS, dy) + dx, 2 * dx)


def col_range(win, c):
    ys = []
    for i in range(len(win)):
        P, Q = win[i], win[(i + 1) % len(win)]
        if P[0] == Q[0]: continue
        if min(P[0], Q[0]) <= c * XS + XS // 2 < max(P[0], Q[0]) or XS == 1 and min(P[0], Q[0]) <= c < max(P[0], Q[0]): op("x-cross"); ys.append(centre_y(P, Q, c))
    return (min(ys), max(ys)) if ys else None


def edge_rows(P, Q):
    """(first column, the edge's rounded y at each column centre in [P.x, Q.x)): a DDA (two divides)."""
    P, Q = canon(P, Q)
    if Q[0] == P[0]: return 0, []
    c0, c1 = max(-((XS // 2 - P[0]) // XS) if XS > 1 else P[0], 0), min(-((XS // 2 - Q[0]) // XS) if XS > 1 else Q[0], W)
    op("bdiv", 2)
    return c0, [P[1] + ((2 * (c * XS - P[0]) + XS) * (Q[1] - P[1]) + (Q[0] - P[0])) // (2 * (Q[0] - P[0])) for c in range(c0, c1)]


def row(y): return (y + YS // 2) // YS
def drow(y): return y // YS


def to_byte(P): return ((P[0] * XS + 8) >> 4, max(-128 * YS, min(127 * YS, (P[1] * YS + 8) >> 4)))


def at_x16(P, Q, x):
    if (Q[0], Q[1]) < (P[0], P[1]): P, Q = Q, P
    op("x16")
    n = 2 * (x - P[0]) * (Q[1] - P[1]) + (Q[0] - P[0])
    return (x, P[1] + n // (2 * (Q[0] - P[0])))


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

    def byteq(q):
        """16-bit points to bytes; x clamped to the screen (a face running off an edge: cut there in 16-bit first)."""
        q = list(q); n = len(q)
        if n == 4 and q[1][0] > q[0][0]:
            if q[0][0] < 0: q[0] = at_x16(q[0], q[1], 0); q[3] = at_x16(q[3], q[2], 0)
            if q[1][0] > XW: q[1] = at_x16(q[0], q[1], XW); q[2] = at_x16(q[3], q[2], XW)
        if n == 2 and q[1][0] > q[0][0]:
            if q[0][0] < 0: q[0] = at_x16(q[0], q[1], 0)
            if q[1][0] > XW: q[1] = at_x16(q[0], q[1], XW)
        return [to_byte(P) for P in q]

    def toggles(poly):
        for i in range(len(poly)):
            c0, rows = edge_rows(poly[i], poly[(i + 1) % len(poly)])
            for k, yy in enumerate(rows): tog[min(max(row(yy), 0), H), c0 + k] ^= True
            op("toggle", len(rows))

    tb = TREEB[z0]
    screen = [(0, 0), (W * XS, 0), (W * XS, H * YS), (0, H * YS)]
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
                        q[0] = at_x16(q[0], q[1], 0); q[3] = at_x16(q[3], q[2], 0)
                    if not p["true"][1] and q[1][0] < XW and q[1][0] > q[0][0]:
                        q[1] = at_x16(q[0], q[1], XW); q[2] = at_x16(q[3], q[2], XW)
                    win = clip(byteq(q), win)
                if p is None or not win: o += skip; continue
        stack.append(win)
        for g in sides:
            p = project(g)
            if p is None: continue
            ax, pos, E0, E1, a0, a1, hs, opn, faces, creases, ends = SIDEP[g]
            if p["X"][1] > p["X"][0]:
                for l, h in faces:
                    poly = clip(byteq(quad(p, l, h)), win)
                    if poly: toggles(poly)
                for sl, cond in creases:
                    hgt = M.HEIGHTS[hs[sl]]
                    if cond == 1 and not hgt >= eyh or cond == 2 and not hgt <= eyh: continue
                    sg = clip_seg(*byteq([(p["X"][0], y(p, 0, sl)), (p["X"][1], y(p, 1, sl))]), win)
                    if sg is None: continue
                    c0, rows = edge_rows(*sg)
                    for k, yy in enumerate(rows): dots.append((c0 + k, drow(yy)))
            for k in (0, 1):
                if not p["true"][k]: continue
                col = p["X"][k] >> 4
                if not (0 <= col < W): continue
                rg = col_range(win, col)
                if rg is None: continue
                for ht, lt in ends[p["orig"][k]]:
                    ya, yb = max(rg[0], to_byte((0, y(p, k, ht)))[1]), min(rg[1], to_byte((0, y(p, k, lt)))[1])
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
    for k in ("bmul", "bdiv", "x16", "cross", "x-cross", "line-cross", "vertex", "toggle"):
        print(k, f"{np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})")
