#!/usr/bin/env python3
"""Screen-byte model of zonepolyint.py: project corners once, then only small 2D integer lines.

  - Projection is the only 3D step (as zonepolyint.py: logs, once per side end and per height seen
    at that end). It gives each side's end columns and, per height, a row at each end: screen points.
  - From there every edge is a short screen line between two points, x a column (0..95) and y a row
    kept within [YMIN, YMAX] (a signed byte). An edge that leaves that band is cut where it crosses
    it (one division, only for such edges) and runs flat along the band beyond: off the screen either
    way, so the screen is unchanged.
  - A line segment is (xa, ya, s, xe): row(c) = (256 ya + 128 + (c - xa) s) >> 8, s its slope in
    rows/256 per column (one 16/8 division when made). Stepping a column is one 16-bit addition.
  - Clipping a face to a window, finding where two lines cross: the gap between them in rows (8-bit)
    over their slope difference (16-bit), one division, then a check of the column either side.
  - Drawing as before: toggles at the top and bottom rows per column of each piece (Bresenham-like
    additions), the fill pass, crease dots and corner lines at true ends.

    python3 examples/stellar/zonepolybyte.py [sheet.png]   # against zoneint.py and zonepolyint.py
"""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zonewalk as ZW, zoneportal as ZP, zoneint as M, zonepolyint as PI
from zoneint import LOG, NEAR, W, H

YMIN, YMAX = -32, 96                             # the band rows live in (screen rows are 0..63)
OPS = defaultdict(int)
BIG = 1 << 30


def op(k, n=1): OPS[k] += n


# ---------------------------------------------------------------- screen lines
class Seg:
    """A straight piece of a polyline through (X, Y) (X in 1/16 columns, Y in 1/256 rows), s in 1/256 rows
    a column: row(c) = (Y + 127 + ((16 c + 8 - X) s) >> 4) >> 8, for columns from x0."""
    __slots__ = ("X", "Y", "s", "x0")
    def __init__(self, X, Y, s, x0): self.X, self.Y, self.s, self.x0 = X, Y, s, x0
    def ev(self, c): return (self.Y + 127 + (((16 * c + 8 - self.X) * self.s) >> 4)) >> 8
    def down(self): return Seg(self.X, self.Y + 256, self.s, self.x0)


def slope(X0, Y0, X1, Y1):
    if X1 == X0: return 0
    op("div"); n = 16 * (Y1 - Y0); d = X1 - X0
    return (2 * n + (d if n >= 0 else -d)) // (2 * d)


def polyline(Xa, Ya, Xb, Yb):
    """The screen line through (Xa, Ya) and (Xb, Yb), kept in the band: its segments."""
    lo, hi = 256 * YMIN, 256 * YMAX
    if lo <= Ya <= hi and lo <= Yb <= hi: return [Seg(Xa, Ya, slope(Xa, Ya, Xb, Yb), -BIG)]
    pts = [(Xa, min(max(Ya, lo), hi))]
    for B in ((lo, hi) if Yb > Ya else (hi, lo)):
        if min(Ya, Yb) < B < max(Ya, Yb):
            op("cut"); x = Xa + ((B - Ya) * (Xb - Xa)) // (Yb - Ya)
            if Xa < x < Xb: pts.append((x, B))
    pts.append((Xb, min(max(Yb, lo), hi)))
    segs = []
    for k in range(len(pts) - 1):
        (x0, y0), (x1, y1) = pts[k], pts[k + 1]
        if x1 <= x0 and k: continue
        segs.append(Seg(x0, y0, slope(x0, y0, x1, y1), -BIG if not segs else (x0 + 7) >> 4))
    if pts[-1][1] in (lo, hi) and segs[-1].s: segs.append(Seg(pts[-1][0], pts[-1][1], 0, (pts[-1][0] + 7) >> 4))
    if pts[0][1] in (lo, hi) and segs[0].s:
        segs[0].x0 = (pts[0][0] + 7) >> 4; segs.insert(0, Seg(pts[0][0], pts[0][1], 0, -BIG))
    return segs


def at(poly, c):
    seg = poly[0]
    for s_ in poly[1:]:
        if s_.x0 <= c: seg = s_
        else: break
    return seg


def ev(seg, c): op("eval"); return seg.ev(c)


# ---------------------------------------------------------------- envelopes, by row gaps over slope gaps
def first(pred, lo, hi, est):
    """The first column in [lo, hi) where pred holds (pred switching once, near est), else hi."""
    k = min(max(est, lo), hi)
    while k > lo and pred(k - 1): k -= 1
    while k < hi and not pred(k): k += 1
    return k


def envelope(lines, a, b, upper):
    sgn = 1 if upper else -1
    def better(L, B, c):
        d = sgn * (ev(L, c) - ev(B, c)); return d > 0 or (d == 0 and sgn * L.s > sgn * B.s)
    c = a; best = lines[0]
    for L in lines[1:]:
        if better(L, best, c): best = L
    out = []
    while True:
        nxt, nl = b, None
        for L in lines:
            g = sgn * (L.s - best.s)
            if L is best or g <= 0: continue
            d = sgn * (ev(best, c) - ev(L, c))
            op("div"); k = first(lambda k: better(L, best, k), c + 1, b, c + (256 * d) // g + 1)
            if k < nxt: nxt, nl = k, L
        out.append((c, nxt, best))
        if nl is None or nxt >= b: return out
        c = nxt
        for L in lines:
            if L is not nl and better(L, nl, c): nl = L
        best = nl


def inside_lines(tops, bots, a, b):
    U, Lo = envelope(tops, a, b, True), envelope(bots, a, b, False)
    cuts = sorted({p[0] for p in U} | {p[0] for p in Lo} | {b})
    out = []; iu = il = 0
    for ca, cb in zip(cuts, cuts[1:]):
        while U[iu][1] <= ca: iu += 1
        while Lo[il][1] <= ca: il += 1
        u, lo = U[iu][2], Lo[il][2]
        D = lambda c: ev(lo, c) - ev(u, c)
        g = lo.s - u.s; d = D(ca)
        if g == 0: s, e = (ca, cb) if d > 0 else (ca, ca)
        elif g > 0:
            op("div"); s, e = (ca if d > 0 else first(lambda k: D(k) > 0, ca, cb, ca + (256 * -d) // g + 1)), cb
        else:
            op("div"); s, e = ca, (first(lambda k: D(k) <= 0, ca, cb, ca + (256 * d) // -g) if d > 0 else ca)
        if e > s:
            if out and out[-1][1] == s and out[-1][2] is u and out[-1][3] is lo: out[-1] = (out[-1][0], e, u, lo)
            else: out.append((s, e, u, lo))
    return out


def inside(tops, bots, a, b):
    """[(ca, cb, top seg, bottom seg)]: where the lowest bottom is below the highest top. Polylines split
    the range at their bends; each piece is then plain lines."""
    if b <= a: return []
    bends = sorted({s_.x0 for P in tops + bots for s_ in P[1:] if a < s_.x0 < b} | {a, b})
    out = []
    for ca, cb in zip(bends, bends[1:]):
        for q in inside_lines([at(P, ca) for P in tops], [at(P, ca) for P in bots], ca, cb):
            if out and out[-1][1] == q[0] and out[-1][2] is q[2] and out[-1][3] is q[3]: out[-1] = (out[-1][0], q[1], q[2], q[3])
            else: out.append(q)
    return out


def clip(win, T, Bt, a, b):
    """A window (pieces) cut to [a, b) and to under T / over Bt (polylines, or None): its pieces."""
    out = []
    for s_, e_, u, lo in win:
        ca, cb = max(s_, a), min(e_, b)
        if cb <= ca: continue
        for q in inside([[u]] + ([T] if T else []), [[lo]] + ([Bt] if Bt else []), ca, cb):
            if out and out[-1][1] == q[0] and out[-1][2] is q[2] and out[-1][3] is q[3]: out[-1] = (out[-1][0], q[1], q[2], q[3])
            else: out.append(q)
    return out


# ---------------------------------------------------------------- one frame
def render(px, pz, a, eyh, stats=None):
    OPS.clear(); PI.OPS.clear()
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
            if r is not None:
                r.update(ends=[e[k] for k in r["orig"]], lines={}, Y={})
            proj[(z, s)] = r
        return proj[(z, s)]

    def Yat(p, e, h):
        if (e, h) not in p["Y"]: op("vertex"); p["Y"][(e, h)] = PI.y_end(p, e, LDH[h])
        return p["Y"][(e, h)]

    def row(p, e, h): return (Yat(p, e, h) + 127) >> 8

    def line(p, h):
        if h not in p["lines"]: op("line"); p["lines"][h] = polyline(p["X"][0], Yat(p, 0, h), p["X"][1], Yat(p, 1, h))
        return p["lines"][h]

    def toggles(pieces):
        for ca, cb, u, lo in pieces:
            for c in range(ca, cb):
                tog[min(max(u.ev(c), 0), H), c] ^= True; tog[min(max(lo.ev(c), 0), H), c] ^= True
            op("toggle", 2 * (cb - ca))

    def hq(h): return round(256 * h)

    root = [(0, W, Seg(0, 0, 0, -BIG), Seg(0, 256 * H, 0, -BIG))]
    wins = {}
    for chain in sorted(tree, key=len):
        if chain and chain[:-1] not in wins: continue
        win = wins[chain[:-1]] if chain else root
        if chain:
            zp = ZP.zone_at(z0, chain[:-1]); s = chain[-1]; ax, pos, a0, a1, sgn, far = ZP.SIDES[zp][s]
            op("opening")
            d, along = (2 * px - 512 * pos, pz) if ax == "x" else (2 * pz - 512 * pos, px)
            if not (abs(d) < NEAR and 256 * a0 <= along <= 256 * a1):
                p = project(zp, s)
                if p is None: continue
                w0 = p["c0"] if p["true"][0] else 0
                w1 = p["c1"] if p["true"][1] else W
                lo, hi = ZP.faces(zp, far)[1]
                win = clip(win, line(p, hq(hi)), line(p, hq(lo)), w0, w1)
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
            a_, b_ = p["c0"], p["c1"]
            for l, h in wr:
                pieces = clip(win, line(p, hq(h)), line(p, hq(l)), a_, b_)
                if pieces: op("polygon"); toggles(pieces)
            if opening is not None:                  # step and lintel edges: dots where top <= row < bottom
                bf, bc = ZP.heights(far)
                for cond, h in ((bf > fl and hq(bf) >= eyh, bf), (bf < fl, fl), (bc < ce and hq(bc) <= eyh, bc), (bc > ce, ce)):
                    if not cond: continue
                    L = line(p, hq(h)); L1 = [s_.down() for s_ in L]
                    for ca, cb, u, lo in clip(win, None, None, a_, b_):
                        for s1, e1, _, _ in inside([[u]], [L1], ca, cb):
                            for s2, e2, sg, _ in inside([L], [[lo]], s1, e1):
                                for c in range(s2, e2): dots.append((c, sg.ev(c)))
                                op("crease px", e2 - s2)
            for k in (0, 1):                         # corner lines at true ends
                if not p["true"][k]: continue
                col = p["X"][k] >> 4
                pc = [q for q in win if q[0] <= col < q[1]]
                if not (0 <= col < W and pc): continue
                (i, j) = p["ends"][k]
                lo_end = (a0 == (j if ax == "x" else i))
                aend = a0 - 1 if lo_end else a1
                fr, bk = ZP.unit_front_back(ax, pos, aend, sgn)
                share = ZW.white_ranges(fr, bk) if fr is not None and fr != bk else []
                U, Lw = ev(pc[0][2], col), ev(pc[0][3], col)
                for l, h in wr:
                    cuts = [(l, h)]
                    for sl, sh in share:
                        cuts = [q for (u, v) in cuts for q in ((u, min(v, sl)), (max(u, sh), v)) if q[1] > q[0]]
                    for l2, h2 in cuts:
                        ya, yb = max(U, row(p, k, hq(h2))), min(Lw, row(p, k, hq(l2)))
                        for r in range(max(0, ya), min(H, yb)): dots.append((col, r))
                        op("crease px", max(0, min(H, yb) - max(0, ya)))
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)
    for c, r in dots:
        if 0 <= r < H: img[r, c] = True
    if stats is not None: stats.append(dict(OPS, log=M.OPS.get("log", 0), exp=M.OPS.get("exp", 0)))
    return img


if __name__ == "__main__":
    from PIL import Image
    st, d0, d1, imgs, ref = [], [], [], [], []
    for i in range(D.NF):
        M.OPS.clear()
        pose = M.pose(i / D.NF)
        img = render(*pose, st); imgs.append(img)
        r = M.render(*pose); ref.append(r)
        d0.append(int((img != r).sum())); d1.append(int((img != PI.render(*pose)).sum()))
    keys = ["log", "exp", "project", "opening", "side", "vertex", "line", "cut", "polygon", "div", "eval", "toggle", "crease px"]
    print("a frame (mean, max): " + ", ".join(f"{k} {np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})" for k in keys))
    print(f"differs from zoneint.py by {np.mean(d0):.1f} pixels a frame (median {np.median(d0):.0f}, max {max(d0)} at {int(np.argmax(d0))})")
    print(f"differs from zonepolyint.py by {np.mean(d1):.1f} pixels a frame (median {np.median(d1):.0f}, max {max(d1)} at {int(np.argmax(d1))})")
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, D.NF, D.NF // 8):
            tiles.append(np.vstack([np.pad(np.where(x, 30, 215).astype(np.uint8), 2, constant_values=255) for x in (imgs[i], ref[i])]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
