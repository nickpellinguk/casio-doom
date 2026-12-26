#!/usr/bin/env python3
"""The screen-space zone renderer in small screen maths: the native code's spec.

zonepolyflat.py's ROM records, tree walk and projection; then everything is a screen polygon:
  - a point is (x, y): x a column boundary (0..96, a byte), y in quarter rows (-512..508, 16-bit);
  - a height's y at a side's end: Y256 (the projection) -> clamp((Y256 + 32) >> 6, -512, 508);
  - a face or opening is a quad with vertical sides; while its ends are still X16 (1/16 column), an end
    off the screen's side is cut there (16-bit, a few a frame), then x = (X16 + 8) >> 4;
  - windows: the screen, then each opening's quad clipped to its parent's window (Sutherland-Hodgman);
  - side test against a window edge: vertical, a compare; sloped, two products;
  - crossing with a vertical edge: one product, one divide; with a sloped one: the side values halved to
    under 1024 apart, then two products and two divides;
  - an edge's rows: column by column from its left end, a DDA set up with two divides;
  - toggles at row (y + 2) >> 2; crease pixels at row y >> 2; corner lines from the window's range at
    the column's centre.
Only two operations: MULS (signed 16 x 16 -> 32) and FDIV (floor: signed 32 / 16-bit > 0 -> 16-bit).

    python3 examples/stellar/zonescreenbyte.py      # against zonescreen.py and zoneint.py over the walk
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zoneportal as ZP, zoneint as M, zonepolyint as PI
import zonepolyflat as PF
from zoneint import W, H

XW = 16 * W
YMIN, YMAX = -512, 508
LIM = 1024
SIDEB, TREEB, SIDEP = PF.SIDEB, PF.TREEB, PF.SIDEP
OPS = {}
def op(k, n=1): OPS[k] = OPS.get(k, 0) + n


def muls(a, b):
    assert -(1 << 15) <= a < (1 << 15) and -(1 << 15) <= b < (1 << 15), (a, b)
    op("mul"); return a * b


def fdiv(n, d):
    assert 0 < d < (1 << 16) and -(1 << 31) <= n < (1 << 31), (n, d)
    op("div"); q = n // d
    assert -(1 << 15) <= q < (1 << 15), (n, d)
    return q


def canon(P, Q): return (P, Q) if P <= Q else (Q, P)


def at16(P, Q, x):                                # (X16, y) points: PQ's y at X16 = x
    P, Q = canon(P, Q); op("x16"); dx = Q[0] - P[0]
    return (x, P[1] + fdiv(muls(x - P[0], Q[1] - P[1]) + (dx >> 1), dx))


def side(A, B, P):                                # >= 0: P inside (A -> B clockwise on screen)
    if A[0] == B[0]: return (A[0] - P[0]) if B[1] > A[1] else (P[0] - A[0])
    op("cross"); return muls(B[0] - A[0], P[1] - A[1]) - muls(B[1] - A[1], P[0] - A[0])


def at_x(P, Q, x):                                # PQ at column boundary x
    P, Q = canon(P, Q); op("x-cross"); dx = Q[0] - P[0]
    return (x, P[1] + fdiv(muls(x - P[0], Q[1] - P[1]) + (dx >> 1), dx))


def at_line(P, Q, sp, sq):                        # PQ where the side value goes from sp to sq (opposite signs)
    if Q < P: P, Q, sp, sq = Q, P, sq, sp
    op("line-cross")
    while abs(sp - sq) >= LIM: sp >>= 1; sq >>= 1
    d = sp - sq
    if d < 0: sp, d = -sp, -d
    if d == 0: return P
    return (P[0] + fdiv(muls(Q[0] - P[0], sp) + (d >> 1), d), P[1] + fdiv(muls(Q[1] - P[1], sp) + (d >> 1), d))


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


def centre_y(P, Q, c):                            # PQ's y at column c's centre
    P, Q = canon(P, Q); dx = Q[0] - P[0]
    return P[1] + fdiv(muls(2 * (c - P[0]) + 1, Q[1] - P[1]) + dx, 2 * dx)


def col_range(win, c):
    ys = []
    for i in range(len(win)):
        P, Q = win[i], win[(i + 1) % len(win)]
        if P[0] != Q[0] and min(P[0], Q[0]) <= c < max(P[0], Q[0]): op("x-cross"); ys.append(centre_y(P, Q, c))
    return (min(ys), max(ys)) if ys else None


def edge_rows(P, Q):
    """(first column, the edge's y at each column centre in [P.x, Q.x)): a DDA set up by two divides."""
    P, Q = canon(P, Q)
    dx, dy = Q[0] - P[0], Q[1] - P[1]
    if dx == 0: return P[0], []
    q = fdiv(dy + dx, 2 * dx); r = dy + dx - 2 * dx * q
    sq = fdiv(2 * dy, 2 * dx); sr = 2 * dy - 2 * dx * sq
    out = []
    for c in range(P[0], Q[0]):
        out.append(P[1] + q)
        q += sq; r += sr
        if r >= 2 * dx: q += 1; r -= 2 * dx
    return P[0], out


def y4(Y256): return max(YMIN, min(YMAX, (Y256 + 32) >> 6))


def to_byte(q):
    """A quad (or segment) of (X16, y) points with its ends cut to the screen -> (column, y) points."""
    q = list(q)
    if q[1][0] > q[0][0]:
        if q[0][0] < 0:
            q[0] = at16(q[0], q[1], 0)
            if len(q) == 4: q[3] = at16(q[3], q[2], 0)
        if q[1][0] > XW:
            q[1] = at16(q[0], q[1], XW)
            if len(q) == 4: q[2] = at16(q[3], q[2], XW)
    return [((x + 8) >> 4, y) for x, y in q]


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
            op("vertex"); p["Y"][(k, slot)] = y4(PI.y_end(p, k, LDH[p["hs"][slot]]))
        return p["Y"][(k, slot)]

    def quad(p, lo, hi):
        xa, xb = p["X"]
        return [(xa, y(p, 0, hi)), (xb, y(p, 1, hi)), (xb, y(p, 1, lo)), (xa, y(p, 0, lo))]

    def toggles(poly):
        for i in range(len(poly)):
            c0, rows = edge_rows(poly[i], poly[(i + 1) % len(poly)])
            for k, yy in enumerate(rows): tog[min(max((yy + 2) >> 2, 0), H), c0 + k] ^= True
            op("toggle", len(rows))

    tb = TREEB[z0]
    screen = [(0, 0), (W, 0), (W, 4 * H), (0, 4 * H)]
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
                if p is None or p["X"][1] <= p["X"][0]: o += skip; continue
                q = quad(p, opn[0], opn[1])
                if not p["true"][0] and q[0][0] > 0: q[0] = at16(q[0], q[1], 0); q[3] = at16(q[3], q[2], 0)
                if not p["true"][1] and q[1][0] < XW: q[1] = at16(q[0], q[1], XW); q[2] = at16(q[3], q[2], XW)
                win = clip(to_byte(q), win)
                if not win: o += skip; continue
        stack.append(win)
        for g in sides:
            p = project(g)
            if p is None: continue
            ax, pos, E0, E1, a0, a1, hs, opn, faces, creases, ends = SIDEP[g]
            if p["X"][1] > p["X"][0]:
                for l, h in faces:
                    poly = clip(to_byte(quad(p, l, h)), win)
                    if poly: toggles(poly)
                for sl, cond in creases:
                    hgt = M.HEIGHTS[hs[sl]]
                    if cond == 1 and not hgt >= eyh or cond == 2 and not hgt <= eyh: continue
                    sg = clip_seg(*to_byte([(p["X"][0], y(p, 0, sl)), (p["X"][1], y(p, 1, sl))]), win)
                    if sg is None: continue
                    c0, rows = edge_rows(*sg)
                    for k, yy in enumerate(rows): dots.append((c0 + k, yy >> 2))
            for k in (0, 1):
                if not p["true"][k]: continue
                col = p["X"][k] >> 4
                if not (0 <= col < W): continue
                rg = col_range(win, col)
                if rg is None: continue
                for ht, lt in ends[p["orig"][k]]:
                    ya, yb = max(rg[0], y(p, k, ht)), min(rg[1], y(p, k, lt))
                    for r in range(max(0, (ya + 2) >> 2), min(H, (yb + 2) >> 2)): dots.append((col, r))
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
    for k in ("mul", "div", "x16", "cross", "x-cross", "line-cross", "vertex", "toggle"):
        print(k, f"{np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})")
