#!/usr/bin/env python3
"""zonescreencol.py with the dots toggled into the image (no dot layer).

A dot at row r is two toggles (r, r + 1); a corner line's run of rows a..b is two (a, b + 1). Corners
shared by walls of one zone are drawn once, by an owner (the lowest side id), with all their spans merged
offline (in height: at one corner y only falls as height rises).
Otherwise as zonescreencol.py:


As zonescreenbyte.py (the same points, quads, screen cuts and edge DDA), but a window is a column span
[x0, x1) with a top and bottom y (quarter rows) at each column's centre, so:
  - an opening or face is cut to the window's columns (vertical sides: compares only);
  - in each column its top and bottom edge y are clamped to the window's: no line-line intersections;
  - an opening's window is the clamped top and bottom per column; a face toggles at both, where top < bottom;
  - crease pixels are kept where the window's top <= y <= bottom; corner lines use its range directly.
Arithmetic: the edge DDAs (two divides an edge) and the few screen cuts; no clipping products.

    python3 examples/stellar/zonescreenxor.py      # against zonescreen.py, zoneint.py and zonescreencol.py
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zoneint as M, zonepolyint as PI, zoneportal as ZP
import zonescreenbyte as SB, zonescreencol as SC
import zonepolyflat as PF
from zonescreenbyte import op, OPS, at16, edge_rows, y4, to_byte, TREEB, SIDEP, XW, YMIN, YMAX


def ybyte(p, e, Ld):
    """A height's byte y (quarter rows) at end e of projected side p: 128 +- EXP(log |eye - h| - log z + LY - 6.0) (rounded),
    clamped (one 16-bit exp: the screen-byte form of zonepolyint's y_end, then y4)."""
    L, neg, zero = Ld
    if zero: return M.Y0 >> 6
    v = (M.EXP(L - p["lz"][e] + M.LY - 1280) + 1) >> 1                            # (rounded)
    return max(YMIN, min(YMAX, (M.Y0 >> 6) - v if neg else (M.Y0 >> 6) + v))
from zoneint import W, H


def owners():
    """{(g, end): its corner line's spans as (top, bottom) height ids, merged in height}: the owner (lowest side
    id of the walls of one zone meeting at that corner) has all their spans; the others none."""
    at = {}
    for (z, si), g in PF.GID.items():
        E = SIDEP[g][2:4]
        for e in (0, 1): at.setdefault((z, E[e]), []).append((g, e))
    own = {}
    for ms in at.values():
        ms.sort()
        iv = sorted((M.HEIGHTS[SIDEP[g][6][lt]], M.HEIGHTS[SIDEP[g][6][ht]], SIDEP[g][6][lt], SIDEP[g][6][ht])
                    for g, e in ms for ht, lt in SIDEP[g][10][e])
        mg = []
        for lo, hi, li, hix in iv:
            if mg and lo <= mg[-1][1]:
                if hi > mg[-1][1]: mg[-1] = [mg[-1][0], hi, mg[-1][2], hix]
            else: mg.append([lo, hi, li, hix])
        own[ms[0]] = [(hix, li) for lo, hi, li, hix in mg]
        for m in ms[1:]: own[m] = []
    return own


OWN = owners()


def span(P, Q):                                   # {column: y at its centre} for the edge PQ
    c0, rows = edge_rows(P, Q); return {c0 + k: v for k, v in enumerate(rows)}


def cut(q, win):
    """A quad (vertical sides) against a window -> {column: (top, bottom)} with top < bottom."""
    t, b = span(q[0], q[1]), span(q[3], q[2])
    out = {}
    for c, (wt, wb) in win.items():
        if c in t:
            op("column")
            lo, hi = max(t[c], wt), min(b[c], wb)
            if lo < hi: out[c] = (lo, hi)
    return out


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
            op("vertex"); p["Y"][(k, slot)] = ybyte(p, k, LDH[p["hs"][slot]])
        return p["Y"][(k, slot)]

    def yh(p, k, h): return ybyte(p, k, LDH[h])        # a height id's y at end k (uncached)

    def quad(p, lo, hi, lo1=None, hi1=None):          # (a ramp's faces: other slots at end 1)
        xa, xb = p["X"]
        if lo1 is None: lo1, hi1 = lo, hi
        return [(xa, y(p, 0, hi)), (xb, y(p, 1, hi1)), (xb, y(p, 1, lo1)), (xa, y(p, 0, lo))]

    def T(c, v): tog[min(max((v + 2) >> 2, 0), H), c] ^= True; op("toggle")

    tb = TREEB[z0]
    screen = {c: (0, 4 * H - 1) for c in range(W)}                  # (255: the same rows as 256, and a byte)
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
                win = cut(to_byte(q), win)
                if not win: o += skip; continue
        stack.append(win)
        for g in sides:
            p = project(g)
            if p is None: continue
            ax, pos, E0, E1, a0, a1, hs, opn, faces, creases, ends = SIDEP[g]
            if p["X"][1] > p["X"][0]:
                for f in faces:
                    for c, (lo, hi) in cut(to_byte(quad(p, *f)), win).items(): T(c, lo); T(c, hi)
                for sl, cond in creases:
                    hgt = M.HEIGHTS[hs[sl]]
                    if cond == 1 and not hgt >= eyh or cond == 2 and not hgt <= eyh: continue
                    for c, v in span(*to_byte([(p["X"][0], y(p, 0, sl)), (p["X"][1], y(p, 1, sl))])).items():
                        if c in win and win[c][0] <= v <= win[c][1]: T(c, 4 * (v >> 2)); T(c, 4 * (v >> 2) + 4)
            for k in (0, 1):
                if not p["true"][k]: continue
                col = p["X"][k] >> 4
                if col not in win: continue
                rg = win[col]
                for ht, lt in OWN[(g, p["orig"][k])]:
                    ya, yb = max(rg[0], yh(p, k, ht)), min(rg[1], yh(p, k, lt))
                    a_, b_ = max(0, (ya + 2) >> 2), min(H, (yb + 2) >> 2)
                    if b_ > a_: T(col, 4 * a_); T(col, 4 * b_)
        o += 4 + n
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)
    if stats is not None: stats.append(dict(OPS))
    return img


if __name__ == "__main__":
    import zonescreen as S
    st, d1, d2, d3 = [], [], [], []
    for i in range(D.NF):
        pose = M.pose(i / D.NF)
        a = render(*pose, st)
        d1.append(int((a != S.render(*pose)).sum())); d2.append(int((a != M.render(*pose)).sum()))
        d3.append(int((a != SC.render(*pose)).sum()))
    for nm, d in (("zonescreen.py", d1), ("zoneint.py", d2), ("zonescreencol.py", d3)):
        print(f"against {nm}: {np.mean(d):.1f} pixels a frame (max {max(d)})")
    for k in ("mul", "div", "x16", "vertex", "column", "toggle"):
        print(k, f"{np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})")
