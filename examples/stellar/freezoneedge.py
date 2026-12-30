#!/usr/bin/env python3
"""The zone renderer with nothing done per column: windows are spans of lines, faces are edges.

A line is a projected edge, its two end points (X0, Y0) - (X1, Y1) (1/16 pixel), never sampled per column. A
window is a list of spans (lo, hi, top line, bottom line). A side is cut, within each window span, only where
two of the lines it involves cross (the crossing column worked out from their values at the stretch's ends:
one divide), so in each piece every face's top and bottom are one line each and whether it is drawn (the
child: open) holds throughout; that is decided once, at the piece's middle.

Drawing is into the difference bitmap the native code keeps (FINISH XORs along each row): a face over a piece
is a run of rows at its first column, a run past its last, and its two lines as edges between, each toggling
one row at the column where the line's row changes (worked out per row crossed, not per column). Nothing has
to agree column by column: a crossing a column out only moves a boundary there, and each face's toggles are
paired, so nothing smears along a row.

Creases are dotted edges (a pixel every other column: what they are) over the pieces where their conditions
hold (the screen's middle, 512, as one more line to cut at). Corner lines are drawn as the walls are: where a wall's
piece meets another wall's (a different run) at one of its ends, a line in that column over the rows both cover
(but not beside another corner line: a wall one column wide has one), as toggles. Nothing looks at the pixels.

    python3 examples/stellar/freezoneedge.py [pose ...]     # pixels against the byte model and the exact one
"""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import freezonenative as F, freezoneint as FI, freezone as FZ

W, H, NEAR = FI.W, FI.H, FI.NEAR


class Line:
    __slots__ = ("X0", "X1", "Y0", "Y1", "k")

    def __init__(self, X0, X1, Y0, Y1):
        self.X0, self.X1, self.Y0, self.Y1 = X0, X1, Y0, Y1
        self.k = (Y1 - Y0) / (X1 - X0)                       # 1/16 pixel per 1/16 pixel

    def y(self, c):                                           # at column c's centre
        return self.Y0 + self.k * (16 * c + 8 - self.X0)

    def col(self, yv):                                        # where it reaches yv (a column, real)
        return (self.X0 + (yv - self.Y0) / self.k - 8) / 16


def const(v): return Line(0, 1, v, v)


def row(L, c): return min(max(math.floor((L.y(c) + 8) / 16), 0), H)


class Frame:
    def __init__(self):
        self.D = np.zeros((H + 1, W + 1), bool)               # differences (row H, column W: off the screen)
        self.st = {}

    def n(self, k, v=1): self.st[k] = self.st.get(k, 0) + v

    def tog(self, c, r0, r1):                                 # flip rows r0 .. r1 - 1 from column c on
        if r1 < r0: r0, r1 = r1, r0
        if r1 > r0 and c <= W: self.D[r0:r1, c] ^= True; self.n("toggles")

    def edge(self, L, a, b):
        """Line L's row changes over columns a + 1 .. b: one toggle per row crossed, at the column found by
        solving for it (the row of y is floor((y + 8) / 16))."""
        if L.k == 0 or b <= a: return
        r0, r1 = row(L, a), row(L, b)
        if r0 == r1: return
        self.n("edges")
        for r in range(min(r0, r1) + 1, max(r0, r1) + 1):     # the boundary between rows r - 1 and r
            c = max(a + 1, min(b, math.ceil(L.col(16 * r - 8))))   # the first column past it (either way)
            self.tog(c, r - 1, r)

    def face(self, a, b, T, B):
        """Rows [row(T), row(B)) over columns a .. b: a run at a, the two edges, a run past b."""
        self.n("faces")
        self.tog(a, row(T, a), row(B, a))
        self.edge(T, a, b); self.edge(B, a, b)
        self.tog(b + 1, row(T, b), row(B, b))


def cuts(lines, lo, hi, fr):
    """Columns in lo + 1 .. hi where a piece starts: where two of the lines cross (each line straight: their
    difference's sign at lo and hi, then one divide)."""
    out = set()
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            p, q = lines[i], lines[j]
            if p is q: continue
            d0, d1 = p.y(lo) - q.y(lo), p.y(hi) - q.y(hi)
            fr.n("pair tests")
            if (d0 < 0) == (d1 < 0) or d0 == d1: continue
            fr.n("crossings")
            c = lo + d0 * (hi - lo) / (d0 - d1)               # where the difference is 0
            k = math.floor(c) + 1
            if lo < k <= hi: out.add(k)
    return sorted(out)


def pieces(lo, hi, lines, fr):
    cs = cuts(lines, lo, hi, fr)
    ends = [lo] + cs + [hi + 1]
    return [(ends[i], ends[i + 1] - 1) for i in range(len(ends) - 1)]


def amax(ls, c): return max(ls, key=lambda L: L.y(c))
def amin(ls, c): return min(ls, key=lambda L: L.y(c))


def render(fmt, zb, offs, z0, px, py, a, E, fr=None, parts=("lintel", "step", "crease")):
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    sn, cs = F.BSIN[a % FI.NA], F.BSIN[(a + FI.NA // 4) % FI.NA]
    fr = fr or Frame()
    vc = {}; ends, starts = {}, {}                            # wall pieces drawn, by last column, by first: (run, T, B)
    CR = []
    MID = const(16 * H // 2)

    def vert(k):
        if k not in vc: vc[k] = F.byte_vert(*verts[k], px, py, sn, cs)
        return vc[k]

    def project(g):                                           # the byte model's projection: the side's lines
        b = sb[FZ.SIDE_BYTES * g:FZ.SIDE_BYTES * (g + 1)]
        k0, k1, far = b[0] | b[1] << 8, b[2] | b[3] << 8, b[4]; run = b[5] | b[6] << 8; h = [hts[i] for i in b[7:15]]
        (vx0, vy0), (vx1, vy1) = verts[k0], verts[k1]
        if (16 * (vx1 - vx0)) * (py - 16 * vy0) - (16 * (vy1 - vy0)) * (px - 16 * vx0) < 0: return None
        (c0, z0_), (c1, z1) = vert(k0), vert(k1)
        h0, h1 = h[0:4], h[4:8]
        if z0_ < NEAR and z1 < NEAR: return None
        if z0_ < NEAR:
            n, d = NEAR - z0_, z1 - z0_
            c0 = c0 + (c1 - c0) * n // d; h0 = [16 * u + (16 * v - 16 * u) * n // d for u, v in zip(h0, h1)]; z0_ = NEAR
            h1 = [16 * v for v in h1]
        elif z1 < NEAR:
            n, d = NEAR - z1, z0_ - z1
            c1 = c1 + (c0 - c1) * n // d; h1 = [16 * v + (16 * u - 16 * v) * n // d for u, v in zip(h0, h1)]; z1 = NEAR
            h0 = [16 * u for u in h0]
        else:
            h0 = [16 * u for u in h0]; h1 = [16 * v for v in h1]
        X0 = 768 + F.foc_div(c0, z0_); X1 = 768 + F.foc_div(c1, z1)
        Y0 = [512 + F.foc_div(E - u, z0_) for u in h0]; Y1 = [512 + F.foc_div(E - v, z1) for v in h1]
        if X0 > X1: X0, X1, Y0, Y1 = X1, X0, Y1, Y0
        k_lo = max(0, (X0 - 8 + 15) // 16); k_hi = min(W - 1, (X1 - 8 - 1) // 16)
        if X1 <= X0 or k_hi < k_lo: return None
        return far, run, k_lo, k_hi, [Line(X0, X1, Y0[i], Y1[i]) for i in range(4)]   # yf, yc, ybf, ybc

    want, held = {}, {}                                       # per column, corner lines' rows: asked for, drawn (bits)
    def flip(k, bits):                                        # column k, the rows in bits: two toggles per run of
        r = 0                                                 # rows, like a crease dot
        while bits >> r:
            if bits >> r & 1:
                r1 = r
                while bits >> r1 & 1: r1 += 1
                fr.tog(k, r, r1); fr.tog(k + 1, r, r1); r = r1
            else: r += 1

    def settle(k):                                            # column k draws what it asks for but its left
        while True:                                           # neighbour's rows (a wall one column wide: one
            now = want.get(k, 0) & ~held.get(k - 1, 0)        # line, not two side by side); then column k + 1
            if now == held.get(k, 0): return
            flip(k, now ^ held.get(k, 0)); held[k] = now; k += 1

    def corner(k, T0, B0, T1, B1):                            # a line in column k over the rows both walls cover
        lo_ = max(row(T0, k - 1), row(T1, k)); hi_ = min(row(B0, k - 1), row(B1, k))   # (T0, B0 the left wall's)
        if hi_ <= lo_: return
        fr.n("corners"); want[k] = want.get(k, 0) | ((1 << hi_) - (1 << lo_)); settle(k)

    def wall_piece(a_, b_, run, T, B):                        # a wall's piece: a corner where it meets another wall's
        if run != 0xFFFF:                                     # (a different run) at one of its ends
            for r2, T2, B2 in ends.get(a_ - 1, ()):
                if r2 != run and r2 != 0xFFFF: corner(a_, T2, B2, T, B)
            for r2, T2, B2 in starts.get(b_ + 1, ()):
                if r2 != run and r2 != 0xFFFF: corner(b_ + 1, T, B, T2, B2)
        ends.setdefault(b_, []).append((run, T, B)); starts.setdefault(a_, []).append((run, T, B))

    def walk(zi, win, depth=0):
        fr.n("windows"); fr.n("window spans", len(win))
        o = offs[zi]
        for i in range(zb[o]):
            g = int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little")
            pr = project(g)
            if pr is None: continue
            far, run, kl, kh, (Lf, Lc, Lbf, Lbc) = pr
            fr.n("sides")
            child = []
            for lo, hi, T, B in win:
                lo, hi = max(lo, kl), min(hi, kh)
                if lo > hi: continue
                fr.n("stretches")
                if far == 0xFF:                               # a wall: [max(T, yc), min(B, yf))
                    for a_, b_ in pieces(lo, hi, [T, B, Lf, Lc], fr):
                        m = (a_ + b_) / 2; t, bt = amax([T, Lc], m), amin([B, Lf], m)
                        fr.n("pieces")
                        if bt.y(m) > t.y(m): fr.face(a_, b_, t, bt)
                        wall_piece(a_, b_, run, t, bt)
                    continue
                same = Lbc is Lc
                ls = [T, B, Lf, Lc, Lbf, Lbc, MID]
                for a_, b_ in pieces(lo, hi, ls, fr):
                    m = (a_ + b_) / 2; fr.n("pieces")
                    t, bt, yf, yc, ybf, ybc = (L.y(m) for L in (T, B, Lf, Lc, Lbf, Lbc))
                    if ybc > yc and "lintel" in parts:        # the lintel
                        lt, lb = amax([T, Lc], m), amin([B, Lbc, Lf], m)
                        if lb.y(m) > lt.y(m): fr.face(a_, b_, lt, lb)
                    if ybf < yf and "step" in parts:          # the step
                        st, sbt = amax([T, Lbf, Lc], m), amin([B, Lf], m)
                        if sbt.y(m) > st.y(m): fr.face(a_, b_, st, sbt)
                    inw = lambda v: t <= v < bt               # creases: dotted, over the piece
                    lines_ = []
                    if ybc > yc and inw(ybc) and ybc < yf and ybc >= 512: lines_.append(Lbc)
                    if not ybf < yf and ybf > yf and inw(yf): lines_.append(Lf)
                    if ybf < yf and ybf > yc and ybf <= 512 and inw(ybf): lines_.append(Lbf)
                    if ybc < yc and inw(yc): lines_.append(Lc)
                    for bit, L in ((1, Lf), (2, Lc)):
                        if run & bit and inw(L.y(m)): lines_.append(L)
                    for L in (lines_ if "crease" in parts else []):
                        for c in range(a_ + (a_ & 1), b_ + 1, 2): CR.append((L, c)); fr.n("crease dots")
                    ct, cb = amax([T, Lc, Lbc], m), amin([B, Lf, Lbf], m)
                    if cb.y(m) > ct.y(m):                     # the child: open pieces, merged on the same lines
                        if child and child[-1][2] is ct and child[-1][3] is cb and child[-1][1] == a_ - 1:
                            child[-1] = (child[-1][0], b_, ct, cb)
                        else: child.append((a_, b_, ct, cb))
            if far != 0xFF and child and depth < 8: walk(far, child, depth + 1)

    walk(z0, [(0, W - 1, const(0), const(16 * H))])
    for L, c in CR:                                           # a crease: its pixel, two toggles
        r = min(H - 1, max(0, math.floor((L.y(c) + 8) / 16))); fr.tog(c, r, r + 1); fr.tog(c + 1, r, r + 1)
    img = np.logical_xor.accumulate(fr.D[:H, :W], axis=1)    # FINISH
    return img


if __name__ == "__main__":
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    idxs = [int(v) for v in sys.argv[1:]] or list(range(len(poses)))
    out = os.environ.get("EDGE_PNG")                          # a directory: side-by-side pictures
    tb = tx = 0; st = {}; worst = []
    for i in idxs:
        px, py, a, z, E = poses[i]
        fr = Frame()
        got = render(fmt, zb, offs, z, px, py, a, E, fr)
        byte = F.byte_render(fmt, zb, offs, z, px, py, a, E, outside=outside)
        ex = FI.render(fmt, zb, offs, z, px, py, a, E)
        db, dx = int((got != byte).sum()), int((got != ex).sum()); tb += db; tx += dx
        dbx = int((byte != ex).sum())
        worst.append((db, i))
        for k, v in fr.st.items(): st[k] = st.get(k, 0) + v
        if len(idxs) <= 20: print(f"pose {i:3d}: {db:4d} px off the byte model, {dx:4d} off the exact ({dbx} byte vs exact)")
        if out:
            from PIL import Image
            os.makedirs(out, exist_ok=True)
            Image.fromarray(np.hstack([np.where(got, 30, 215), np.full((H, 2), 128), np.where(byte, 30, 215)]).astype(np.uint8)
                            ).resize((194 * 3, 192), Image.NEAREST).save(os.path.join(out, f"e{i}.png"))
    n = len(idxs)
    print(f"{n} poses: {tb / n:.1f} px a frame off the byte model, {tx / n:.1f} off the exact model")
    print("worst:", sorted(worst, reverse=True)[:6])
    print("per frame:", ", ".join(f"{k} {v / n:.1f}" for k, v in sorted(st.items())))
