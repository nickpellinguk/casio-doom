#!/usr/bin/env python3
"""The dungeon walk from zone trees, clipped as polygons, drawn as edges only (Python prototype).

Same zone data as zoneportal.py (per zone, a tree of openings and the sides seen through them). What
changes is the run-time work: nothing is done per screen column except stepping along edges.

Each frame, per tree node:
  - its window is a convex polygon: the parent's window clipped by the opening's half-planes (its top
    and bottom lines, and its two ends unless an end was cut by the near plane);
  - per face (a white wall part) of each side listed: its screen trapezoid clipped to the window,
    edge against half-plane (Sutherland-Hodgman); the result is a small convex polygon;
  - each polygon edge is drawn as toggles: one per column it crosses, at the first row below it.
    Pixels belong to one face, so the toggles never clash, and edges two faces share cancel;
  - creases: the step and lintel edge lines, and the vertical lines at true corners, clipped to the
    window the same way and drawn as black pixels.
Then one fill pass down each column (an XOR running down it) turns the toggles into white spans.

    python3 examples/stellar/zonepoly.py [sheet.png]
"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zonewalk as ZW, zoneportal as ZP

W, H, F, NEAR = ZW.W, ZW.H, ZW.F, ZW.NEAR
CXP, CYP = ZW.CXP, ZW.CYP
BIG = 1e4


def clip(poly, a, b, c, cnt):
    """Convex polygon [(x, y)] cut to a x + b y + c >= 0."""
    out = []
    n = len(poly)
    for k in range(n):
        p, q = poly[k], poly[(k + 1) % n]
        dp, dq = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
        cnt["edge test"] += 1
        if dp >= 0: out.append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq); out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            cnt["intersection"] += 1
    return out


def halfplanes(poly):
    """The half-planes of a convex polygon (clockwise on screen, y down)."""
    out = []
    n = len(poly)
    for k in range(n):
        (x0, y0), (x1, y1) = poly[k], poly[(k + 1) % n]
        a, b = y0 - y1, x1 - x0                     # left of the edge direction (y down): inside
        out.append((a, b, -(a * x0 + b * y0)))
    return out


def area2(poly):
    return sum(poly[k][0] * poly[(k + 1) % len(poly)][1] - poly[(k + 1) % len(poly)][0] * poly[k][1] for k in range(len(poly)))


def render(t, stats=None):
    eye, R = D.camera(t)
    ex, ey, ez = eye
    z0 = ZP.ZONE_OF[(int(math.floor(ex)), int(math.floor(ez)))]
    tree = ZP.trees()[z0]
    rx, rz = R[0][0], R[0][2]; fx, fz = R[2][0], R[2][2]
    tog = np.zeros((H + 1, W), bool)
    dots = []
    cnt = defaultdict(int)

    def project(ax, pos, a0, a1):
        p = ((pos, a0), (pos, a1)) if ax == "x" else ((a0, pos), (a1, pos))
        P = [((x - ex) * rx + (zz - ez) * rz, (x - ex) * fx + (zz - ez) * fz) for x, zz in p]
        (va, wa), (vb, wb) = P
        cnt["project"] += 1
        if wa < NEAR and wb < NEAR: return None
        ta, tb = 0.0, 1.0
        if wa < NEAR: ta = (NEAR - wa) / (wb - wa)
        if wb < NEAR: tb = (NEAR - wa) / (wb - wa)
        A = (va + ta * (vb - va), wa + ta * (wb - wa)); B = (va + tb * (vb - va), wa + tb * (wb - wa))
        sa, sb = CXP + F * A[0] / A[1], CXP + F * B[0] / B[1]
        e = [(ta == 0.0, 0), (tb == 1.0, 1)]
        if sa > sb: return (sb, sa, 1 / B[1], 1 / A[1], e[::-1])
        return (sa, sb, 1 / A[1], 1 / B[1], e)

    def y_of(iz, h): return CYP + F * (ey - h) * iz

    def quad(seg, lo, hi):
        """Clockwise (y down): top left, top right, bottom right, bottom left."""
        sa, sb, ia, ib = seg[:4]
        return [(sa, y_of(ia, hi)), (sb, y_of(ib, hi)), (sb, y_of(ib, lo)), (sa, y_of(ia, lo))]

    def cut(poly, hp):
        for a, b, c in hp:
            if len(poly) < 3: return []
            poly = clip(poly, a, b, c, cnt)
        return poly if len(poly) >= 3 else []

    def draw_edges(poly):
        n = len(poly)
        for k in range(n):
            (x0, y0), (x1, y1) = poly[k], poly[(k + 1) % n]
            if x0 == x1: continue
            if x0 > x1: x0, y0, x1, y1 = x1, y1, x0, y0
            c0, c1 = max(0, math.ceil(x0 - 0.5)), min(W, math.ceil(x1 - 0.5))
            cnt["edge"] += 1
            for c in range(c0, c1):                  # one add per column on the calculator
                y = y0 + (c + 0.5 - x0) * (y1 - y0) / (x1 - x0)
                r = min(H, max(0, math.ceil(y - 0.5)))
                tog[r, c] ^= True; cnt["toggle"] += 1

    def crease_line(win_hp, p, q):
        """Black pixels along the segment p-q inside the window, one per column (zonewalk's dots)."""
        (x0, y0), (x1, y1) = p, q
        t0, t1 = 0.0, 1.0
        for a, b, c in win_hp:                       # Cyrus-Beck
            d0 = a * x0 + b * y0 + c; d1 = a * x1 + b * y1 + c
            if d0 < 0 and d1 < 0: return
            if d0 < 0: t0 = max(t0, d0 / (d0 - d1))
            elif d1 < 0: t1 = min(t1, d0 / (d0 - d1))
        if t1 <= t0: return
        xa, xb = x0 + t0 * (x1 - x0), x0 + t1 * (x1 - x0)
        for c in range(max(0, math.ceil(min(xa, xb) - 0.5)), min(W, math.ceil(max(xa, xb) - 0.5))):
            y = y0 + (c + 0.5 - x0) * (y1 - y0) / (x1 - x0)
            if 0 <= y < H: dots.append((c, int(y))); cnt["crease px"] += 1

    def corner_line(win_hp, x, ya, yb):
        col = int(x)
        if not 0 <= x < W: return
        lo, hi = ya, yb
        for a, b, c in win_hp:                       # the vertical segment at the column's centre
            xc = col + 0.5
            if b == 0:
                if a * xc + c < 0: return
                continue
            y = -(a * xc + c) / b
            if b > 0: lo = max(lo, y)
            else: hi = min(hi, y)
        for r in range(max(0, math.ceil(lo - 0.5)), min(H, math.ceil(hi - 0.5))):
            dots.append((col, r)); cnt["crease px"] += 1

    screen = [(0.0, 0.0), (float(W), 0.0), (float(W), float(H)), (0.0, float(H))]
    wins = {(): screen}
    for chain in sorted(tree, key=len):
        if chain[:-1] not in wins: continue
        win = wins[chain[:-1]] if chain else screen
        if chain:
            zp = ZP.zone_at(z0, chain[:-1]); ax, pos, a0, a1, sgn, far = ZP.SIDES[zp][chain[-1]]
            cnt["opening"] += 1
            d, along = (ex - pos, ez) if ax == "x" else (ez - pos, ex)
            if not (abs(d) < NEAR and a0 <= along <= a1):   # (the camera in the opening: it clips nothing)
                seg = project(ax, pos, a0, a1)
                if seg is None: continue
                lo, hi = ZP.faces(zp, far)[1]
                (sa, sb, ia, ib, ((ta, _), (tb, _))) = seg
                q = quad(seg, lo, hi)
                hp = halfplanes(q)                   # top, right end, bottom, left end
                keep = [hp[0], hp[2]] + ([hp[1]] if tb else []) + ([hp[3]] if ta else [])
                win = cut(win, keep)
                if not win: continue
            wins[chain] = win
        win_hp = halfplanes(win)
        z = ZP.zone_at(z0, chain)
        fl, ce = ZP.heights(z)
        for s in sorted(tree[chain]):
            ax, pos, a0, a1, sgn, far = ZP.SIDES[z][s]
            wr, opening = ZP.faces(z, far)
            seg = project(ax, pos, a0, a1)
            if seg is None: continue
            cnt["side"] += 1
            for l, h in wr:
                poly = cut(quad(seg, l, h), win_hp)
                if poly: cnt["polygon"] += 1; draw_edges(poly)
            sa, sb, ia, ib, ends = seg
            if opening is not None:                  # step and lintel edges
                bf, bc = ZP.heights(far)
                for cond, h in ((bf > fl and bf >= ey, bf), (bf < fl, fl), (bc < ce and bc <= ey, bc), (bc > ce, ce)):
                    if cond: crease_line(win_hp, (sa, y_of(ia, h)), (sb, y_of(ib, h)))
            for true, e in ends:                     # corner lines at true ends
                if not true: continue
                x, iz = (sa, ia) if e == ends[0][1] else (sb, ib)
                aend = a0 - 1 if e == 0 else a1
                fr, bk = ZP.unit_front_back(ax, pos, aend, sgn)
                share = ZW.white_ranges(fr, bk) if fr is not None and fr != bk else []
                for l, h in wr:
                    cuts = [(l, h)]
                    for sl, sh in share:
                        cuts = [p for (u, v) in cuts for p in ((u, min(v, sl)), (max(u, sh), v)) if p[1] > p[0]]
                    for l2, h2 in cuts: corner_line(win_hp, x, y_of(iz, h2), y_of(iz, l2))
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)  # the fill pass; True = black
    for c, r in dots:
        if 0 <= r < H: img[r, c] = True
    if stats is not None: stats.append(dict(cnt, nodes=len(tree)))
    return img


if __name__ == "__main__":
    from PIL import Image
    st, st2, diff, imgs, ref = [], [], [], [], []
    for i in range(D.NF):
        img = render(i / D.NF, st); imgs.append(img)
        r = ZW.render(i / D.NF, st2); ref.append(r)
        diff.append(int((img != r).sum()))
    keys = ["opening", "side", "project", "polygon", "edge test", "intersection", "edge", "toggle", "crease px"]
    print("a frame (mean, max): " + ", ".join(f"{k} {np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})" for k in keys))
    print(f"zonewalk.py a frame: items projected {np.mean([s[1] for s in st2]):.1f}, item columns {np.mean([s[2] for s in st2]):.0f}")
    print(f"differs from zonewalk.py by {np.mean(diff):.1f} pixels a frame (median {np.median(diff):.0f}, max {max(diff)} at {int(np.argmax(diff))})")
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, D.NF, D.NF // 8):
            tiles.append(np.vstack([np.pad(np.where(x, 30, 215).astype(np.uint8), 2, constant_values=255) for x in (imgs[i], ref[i])]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
