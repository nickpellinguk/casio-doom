#!/usr/bin/env python3
"""The zone renderer with span clipping: freezonenative.py's byte model (byte_render), its windows as spans.

A window is a list of spans (lo, hi, top, bot): columns lo..hi whose top and bottom are each ONE line. A line
is a projected edge (X0, X1, Y0, Y1), evaluated at a column's centre exactly as the byte model does
(Y0 + ((Y1 - Y0)(16 c + 8 - X0) + dX / 2) // dX), or a constant (the screen's edges).

Each side cuts each window span it overlaps into pieces inside which every per-column decision of the byte
model is the same: which line is the top or bottom of the wall / lintel / step / child window, which faces
exist, whether a child column is open. Two lines' order can only change near their crossing, so the columns
within 2 of each crossing (where they are within 2.5 of each other) are decided one by one and every other stretch by one
column of it. Within a piece
the chosen lines are drawn column by column (the toggle drawing a native version keeps); the child window is
the open pieces, merged where they share their lines.

    python3 examples/stellar/freezonespan.py      # every pose of the walk: pixels against byte_render, spans
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import freezonenative as F, freezoneint as FI, freezone as FZ

W, H, NEAR = FI.W, FI.H, FI.NEAR


class Line:
    __slots__ = ("X0", "X1", "Y0", "Y1", "dX")

    def __init__(self, X0, X1, Y0, Y1):
        self.X0, self.X1, self.Y0, self.Y1, self.dX = X0, X1, Y0, Y1, X1 - X0

    def at(self, c):                                  # the byte model's y at column c
        return self.Y0 + ((self.Y1 - self.Y0) * (16 * c + 8 - self.X0) + (self.dX >> 1)) // self.dX

    def real(self, c):
        return self.Y0 + (self.Y1 - self.Y0) * (16 * c + 8 - self.X0) / self.dX


def const(v): return Line(0, 1, v, v)               # at(c) = v for every c


def cuts(lines, lo, hi):
    """Columns in lo..hi to decide one by one: wherever two of the lines are within 2.5 of each other (their
    rounded values' order can differ from their real order there; nearly parallel lines can stay that close
    for many columns), and one column either side."""
    out = set()
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a, b = lines[i], lines[j]
            if (a.X0, a.X1, a.Y0, a.Y1) == (b.X0, b.X1, b.Y0, b.Y1): continue   # the same line: always a tie
            d = lambda c: a.real(c) - b.real(c)
            d0, sl = d(lo), d(lo + 1) - d(lo)                     # the real difference is linear in c
            if sl == 0:
                if abs(d0) < 2.5: out.update(range(lo, hi + 1))
                continue
            c1, c2 = sorted((lo + (-2.5 - d0) / sl, lo + (2.5 - d0) / sl))
            out.update(range(max(lo, int(c1) - 1), min(hi, int(c2) + 1) + 1))
    return out


def pieces(lo, hi, lines, sig):
    """Pieces (a, b, s) of lo..hi on which sig(c) is the same s; sig depends only on the lines' order."""
    sus = sorted(cuts(lines, lo, hi)); out = []
    def add(a, b, s):
        if out and out[-1][2] == s and out[-1][1] == a - 1: out[-1] = (out[-1][0], b, s)
        else: out.append((a, b, s))
    c = lo
    for x in sus + [hi + 1]:
        if c <= x - 1: add(c, x - 1, sig((c + x - 1) // 2))
        if x <= hi: add(x, x, sig(x))
        c = x + 1
    return out


def amax(vals): return max(range(len(vals)), key=lambda i: (vals[i], -i))
def amin(vals): return min(range(len(vals)), key=lambda i: (vals[i], i))


def render(fmt, zb, offs, z0, px, py, a, E, stats=None, diff=False):
    """diff=True: draw as the native bitmap does, column-to-column differences (FINISH XORs along each row): a
    face over a piece is its top line's row changes, its bottom line's, and a vertical run at each end."""
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    sn, cs = F.BSIN[a % FI.NA], F.BSIN[(a + FI.NA // 4) % FI.NA]
    img = np.zeros((H, W), bool); lastrun = [None] * W; span = [(0, 0)] * W; CR = []; vc = {}
    D = np.zeros((H + 1, W + 1), bool)                # (diff) row H: rows past the screen, discarded

    def tog(c, r0, r1):                               # (diff) flip rows r0..r1-1 from column c on
        if r1 < r0: r0, r1 = r1, r0
        D[r0:r1, c] ^= True

    def face(a_, b_, top, bot):                       # (diff) rows [row(top), row(bot)) over columns a_..b_
        pt = pb = None                                # (the piece's face is non-empty in every column: the
        for c in range(a_, b_ + 1):                   #  two lines are stepped on their own)
            t, b2 = min((top(c) + 8) >> 4, H), min((bot(c) + 8) >> 4, H)
            assert b2 >= t
            if pt is None: tog(c, t, b2)              # the first column: its whole run
            else: tog(c, pt, t); tog(c, pb, b2)       # then each line's change of row
            pt, pb = t, b2
            if stats is not None: stats["line_steps"] = stats.get("line_steps", 0) + 2
        tog(b_ + 1, pt, pb)                           # past the last: the run again
    if stats is not None:
        for k in ("windows", "spans", "faces", "face_pieces", "side_pieces", "cols_drawn"): stats.setdefault(k, 0)

    def vert(k):
        if k not in vc: vc[k] = F.byte_vert(*verts[k], px, py, sn, cs)
        return vc[k]

    def project(g):                                   # byte_render's project(), returning the lines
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

    def draw(c, a_, b_):
        if diff: return
        if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, c] = True

    def walk(zi, win):
        if stats is not None: stats["windows"] += 1; stats["spans"] += len(win)
        o = offs[zi]
        for i in range(zb[o]):
            g = int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little")
            pr = project(g)
            if pr is None: continue
            far, run, kl, kh, (Lf, Lc, Lbf, Lbc) = pr
            child = []
            for lo, hi, T, B in win:
                lo, hi = max(lo, kl), min(hi, kh)
                if lo > hi: continue
                if far == 0xFF:                       # a wall: [max(top, yc), min(bot, yf))
                    ls = [T, B, Lf, Lc]
                    def sig(c):
                        t, b = max(T.at(c), Lc.at(c)), min(B.at(c), Lf.at(c))
                        return (amax([T.at(c), Lc.at(c)]), amin([B.at(c), Lf.at(c)]), b > t)   # (+ non-empty)
                    ps = pieces(lo, hi, ls, sig)
                    if stats is not None: stats["faces"] += 1; stats["face_pieces"] += len(ps); stats["side_pieces"] += len(ps)
                    for a_, b_, (ti, bi, ne) in ps:
                        tl, bl = (T, Lc)[ti], (B, Lf)[bi]
                        if diff and ne: face(a_, b_, tl.at, bl.at)
                        for c in range(a_, b_ + 1):
                            ta, bb = tl.at(c), bl.at(c); draw(c, ta, bb)
                            lastrun[c] = run; span[c] = ((ta + 8) >> 4, (bb + 8) >> 4)
                            if stats is not None: stats["cols_drawn"] += 1
                    continue
                ls = [T, B, Lf, Lc, Lbf, Lbc]
                def sig(c):
                    t, b, yf, yc, ybf, ybc = (L.at(c) for L in ls)
                    ct, cb = amax([t, yc, ybc]), amin([b, yf, ybf])
                    lne = min(b, ybc, yf) > max(t, yc); sne = min(b, yf) > max(t, ybf, yc)
                    return (ybc > yc, ybf < yf,                                   # lintel, step
                            amax([t, yc]), amin([b, ybc, yf]),                    # lintel's top, bottom
                            amax([t, ybf, yc]), amin([b, yf]),                    # step's top, bottom
                            ct, cb, (b, yf, ybf)[cb] > (t, yc, ybc)[ct],          # child's top, bottom, open
                            ybc > yc and lne, ybf < yf and sne)                   # lintel, step drawn (non-empty)
                ps = pieces(lo, hi, ls, sig)
                if stats is not None:
                    stats["side_pieces"] += len(ps)
                    stats["faces"] += 2; stats["face_pieces"] += sum(1 for p in ps if p[2][9]) + sum(1 for p in ps if p[2][10])
                for a_, b_, s in ps:
                    lin, stp, lt, lb, st, sb_, ct, cb, op, lnd, snd = s
                    if diff:
                        if lnd: face(a_, b_, (T, Lc)[lt].at, (B, Lbc, Lf)[lb].at)
                        if snd: face(a_, b_, (T, Lbf, Lc)[st].at, (B, Lf)[sb_].at)
                    for c in range(a_, b_ + 1):
                        top, bot = T.at(c), B.at(c); yf, yc, ybf, ybc = Lf.at(c), Lc.at(c), Lbf.at(c), Lbc.at(c)
                        if lin:
                            draw(c, (top, yc)[lt], (bot, ybc, yf)[lb])
                            if top <= ybc < bot and c % 2 == 0 and ybc < yf and ybc >= 512: CR.append((ybc, c))
                        if stp: draw(c, (top, ybf, yc)[st], (bot, yf)[sb_])
                        elif ybf > yf:
                            if top <= yf < bot and c % 2 == 0: CR.append((yf, c))
                        if ybf < yf and ybf > yc and ybf <= 512:
                            if top <= ybf < bot and c % 2 == 0: CR.append((ybf, c))
                        if ybc < yc:
                            if top <= yc < bot and c % 2 == 0: CR.append((yc, c))
                        for bit, y_ in ((1, yf), (2, yc)):
                            if run & bit and top <= y_ < bot and c % 2 == 0: CR.append((y_, c))
                        if stats is not None and (lin or stp): stats["cols_drawn"] += 1
                    if op:                            # the child window: open pieces, merged on the same lines
                        tl, bl = (T, Lc, Lbc)[ct], (B, Lf, Lbf)[cb]
                        if child and child[-1][3] is bl and child[-1][2] is tl and child[-1][1] == a_ - 1:
                            child[-1] = (child[-1][0], b_, tl, bl)
                        else: child.append((a_, b_, tl, bl))
            if far != 0xFF and child: walk(far, child)

    walk(z0, [(0, W - 1, const(0), const(16 * H))])
    if diff:
        for y_, c in CR: r = min(H - 1, (y_ + 8) >> 4); tog(c, r, r + 1); tog(c + 1, r, r + 1)   # a crease: two toggles
        img = np.logical_xor.accumulate(D[:H, :W], axis=1)                                      # FINISH
    else:
        for y_, c in CR: img[min(H - 1, (y_ + 8) >> 4), c] ^= True
    for c in range(1, W):
        if lastrun[c] not in (None, 0xFFFF) and lastrun[c - 1] not in (None, 0xFFFF) and lastrun[c] != lastrun[c - 1]:
            r0, r1 = max(span[c][0], span[c - 1][0]), min(span[c][1], span[c - 1][1])
            col = img[r0:r1, c] & img[r0:r1, c - 1]; img[r0:r1, c][col] = False
    return img


if __name__ == "__main__":
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    bad, st = 0, {}
    for i, (px, py, a, z, E) in enumerate(poses):
        want = F.byte_render(fmt, zb, offs, z, px, py, a, E, outside=outside)
        got = render(fmt, zb, offs, z, px, py, a, E, stats=st)
        st2 = {}
        d = int((got != want).sum()) + int((render(fmt, zb, offs, z, px, py, a, E, stats=st2, diff=True) != want).sum())
        st["line_steps"] = st.get("line_steps", 0) + st2.get("line_steps", 0)
        if d:
            bad += 1
            if bad <= 5: print(f"pose {i}: {d} pixels differ")
    n = len(poses)
    print(f"{n} poses: {n - bad} pixel-identical to byte_render, drawn both directly and as differences; {bad} not")
    print(f"per frame: windows {st['windows']/n:.1f} ({st['spans']/n:.1f} spans), sides' pieces {st['side_pieces']/n:.1f}, "
          f"faces {st['faces']/n:.1f} ({st['face_pieces']/n:.1f} drawn pieces), face columns drawn {st['cols_drawn']/n:.0f}, "
          f"line steps (differences) {st.get('line_steps', 0)/n:.0f}")
