#!/usr/bin/env python3
"""zonepolybyte.py's spec for the NM-320 (zonepolyflat.py with screen lines in place of column lines).

Lines: after projection (as before: X16 of each end, Y256 of each height at each end), a line is up to
three straight segments kept within a band of +-YBAND rows: an end out of the band is replaced by the
point where the line crosses the band's edge (X by logs: one LOG24 subtraction, only for such lines),
and the line runs flat at the edge beyond it. A segment is (cs, v0, s): v(c) = v0 + (c - cs) s for its
columns, s = 16 dY / dX (one division), v0 = Y + ((16 cs + 8 - X) s >> 4) at its first column. An end
cut within two columns of the screen's side sits at its edge column (c0 = 0, c1 = 96).

(The rest is zonepolyflat.py: : ROM bytes, fixed RAM slots, and only the operations the native
code does (zoneint's LOG/EXP projection, 24-bit additions, a 7-bit by 24-bit multiply, a division with
a capped 7-bit quotient). It must give exactly zonepolyint.py's images; it is the native code's spec.

ROM data:
  SIDE records (one per zone side, global id g; table SIDEP of 2-byte addresses):
    ax (0 x, 1 z), pos, 3i0, 3j0, 3i1, 3j1 (the ends' corners), a0, a1 (the along range),
    nh, height index per slot (the side's line slots),
    opening: lo slot, hi slot ($FF: none),
    nf, (lo slot, hi slot) per white face,
    nc, (slot, condition) per crease line (0 always, 1 if height >= eye, 2 if height <= eye),
    per end (end 0, end 1): n, (top slot, bottom slot) per corner-line span
  TREE per zone (table TREEP): nodes in depth-first order:
    depth, skip (offset to the node after its subtree), opening (g, of the parent's zone; depth > 0),
    n, the side ids
RAM per frame:
  per side g: a frame stamp, then c0, c1 (signed), X (2), lz (2), true flags, swap, line slots;
  per line: c0, y0 (24), st (24);
  per depth: w0, w1, top line, bottom line (the window: the screen's two lines and depths 1..d's).
    python3 examples/stellar/zonepolyflat.py      # against zonepolyint.py over the walk
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zonewalk as ZW, zoneportal as ZP, zoneint as M
import zonepolyint as PI
from zoneint import LOG24, EXP
from zoneint import LOG, EXP, s16, W, H

HID = M.HID
def hq(h): return round(256 * h)
OPS = {}
def op(k, n=1): OPS[k] = OPS.get(k, 0) + n


# ---------------------------------------------------------------- ROM data
GID = {}
for z in range(len(ZP.SIDES)):
    for s in range(len(ZP.SIDES[z])): GID[(z, s)] = len(GID)


def side_bytes(z, s):
    ax, pos, a0, a1, sgn, far = ZP.SIDES[z][s]
    wr, opening = ZP.faces(z, far)
    fl, ce = ZP.heights(z)
    hs = []
    def slot(h):
        k = HID[hq(h)]
        if k not in hs: hs.append(k)
        return hs.index(k)
    e = [(pos, a0), (pos, a1)] if ax == "x" else [(a0, pos), (a1, pos)]
    faces = [(slot(l), slot(h)) for l, h in wr]
    op_ = (slot(opening[0]), slot(opening[1])) if opening else (0xFF, 0xFF)
    cr = []
    if opening is not None:
        bf, bc = ZP.heights(far)
        for c, h, k in ((bf > fl, bf, 1), (bf < fl, fl, 0), (bc < ce, bc, 2), (bc > ce, ce, 0)):
            if c: cr.append((slot(h), k))
    ends = []
    for lo_end in (True, False):
        aend = a0 - 1 if lo_end else a1
        fr, bk = ZP.unit_front_back(ax, pos, aend, sgn)
        share = ZW.white_ranges(fr, bk) if fr is not None and fr != bk else []
        cuts = []
        for l, h in wr:
            cc = [(l, h)]
            for sl, sh in share:
                cc = [q for (u, v) in cc for q in ((u, min(v, sl)), (max(u, sh), v)) if q[1] > q[0]]
            cuts += [(slot(h2), slot(l2)) for l2, h2 in cc]
        ends.append(cuts)
    assert len(hs) <= 4
    b = bytes([0 if ax == "x" else 1, pos, 3 * e[0][0], 3 * e[0][1], 3 * e[1][0], 3 * e[1][1], a0, a1, len(hs)] + hs + list(op_))
    b += bytes([len(faces)] + [v for f in faces for v in f]) + bytes([len(cr)] + [v for c in cr for v in c])
    for cuts in ends: b += bytes([len(cuts)] + [v for c in cuts for v in c])
    return b


def tree_bytes(z0):
    tree = ZP.trees()[z0]
    kids = {}
    for ch in tree:
        if ch: kids.setdefault(ch[:-1], []).append(ch)
    out = bytearray()
    def node(ch):
        start = len(out)
        g = GID[(ZP.zone_at(z0, ch[:-1]), ch[-1])] if ch else 0xFF
        z = ZP.zone_at(z0, ch)
        sides = sorted(tree[ch])
        out.extend([len(ch), 0, g, len(sides)] + [GID[(z, s)] for s in sides])
        for k in sorted(kids.get(ch, [])): node(k)
        out[start + 1] = len(out) - start
        assert len(out) - start < 256
    node(())
    return bytes(out)


SIDEB = [side_bytes(z, s) for (z, s) in GID]
TREEB = [tree_bytes(z) for z in range(len(ZP.SIDES))]


# ---------------------------------------------------------------- the operations
def mul7(k, st):                                # 7-bit k (0..98) by a signed 24-bit step (shift and add)
    assert 0 <= k < 128, k
    op("mul"); return k * st


def divcap(d, g, cap):                          # min(d // g, cap): d >= 0, g > 0, cap < 128 (restoring)
    assert d >= 0 and g > 0 and 0 <= cap < 128
    op("div"); return min(d // g, cap)


def c24(v): assert -(1 << 23) <= v < (1 << 23), v; return v


def val(L, c): return c24(L[1] + mul7(c - L[0], L[2]))


YBAND = 120 * 256
SMAX = (1 << 15) - 1


def sdiv(n, d):                                 # signed n / d, d > 0, toward -inf, capped to 16 bits
    op("sdiv"); q = n // d; return max(-SMAX, min(SMAX, q))


def polyline(p, ya, yb):
    """[(first column, segment)] of the screen line through (X0, ya) and (X1, yb)."""
    Xa, Xb = p["X"]
    cl = lambda y: max(-YBAND, min(YBAND, y))
    pts = [(Xa, cl(ya))]
    for B in ((-YBAND, YBAND) if yb > ya else (YBAND, -YBAND)):
        if min(ya, yb) < B < max(ya, yb) and Xb > Xa:
            op("cut"); x = Xa + EXP(LOG24(abs(B - ya)) + LOG(Xb - Xa) - LOG24(abs(yb - ya)))
            if Xa < x < Xb: pts.append((x, B))
    pts.append((Xb, cl(yb)))
    out = []
    for k in range(len(pts) - 1):
        (X0, Y0), (X1, Y1) = pts[k], pts[k + 1]
        cs = p["c0"] if k == 0 else (X0 + 7) >> 4
        if k and cs <= out[-1][0]: out.pop()          # (a segment shorter than a column: the next replaces it)
        st = sdiv(16 * (Y1 - Y0), X1 - X0) if X1 > X0 else 0
        out.append((cs, (cs, Y0 + (((16 * cs + 8 - X0) * st) >> 4), st)))
    return out


def seg_at(P, c):
    seg = P[0][1]
    for cs, sg in P[1:]:
        if cs <= c: seg = sg
    return seg


def bends(P, a, b): return [cs for cs, _ in P[1:] if a < cs < b]


def envelope(lines, a, b, upper):
    sgn = 1 if upper else -1
    def better(L, B, c):
        d = sgn * (val(L, c) - val(B, c)); return d > 0 or (d == 0 and sgn * L[2] > sgn * B[2])
    c = a; best = lines[0]
    for L in lines[1:]:
        if better(L, best, c): best = L
    out = []
    while True:
        nxt, nl = b, None
        for L in lines:
            g = sgn * (L[2] - best[2])
            if L is best or g <= 0: continue
            k = divcap(sgn * (val(best, c) - val(L, c)), g, b - c) + 1
            if c + k < nxt or (c + k == nxt and nl is not None and sgn * L[2] > sgn * nl[2]): nxt, nl = c + k, L
        out.append((c, nxt, best))
        if nl is None or nxt >= b: return out
        c = nxt
        for L in lines:
            if better(L, nl, c): nl = L
        best = nl


def inside(tops, bots, a, b):
    if b <= a: return []
    U, Lo = envelope(tops, a, b, True), envelope(bots, a, b, False)
    cuts = sorted({p[0] for p in U} | {p[0] for p in Lo} | {b})
    out = []; iu = il = 0
    for ca, cb in zip(cuts, cuts[1:]):
        while U[iu][1] <= ca: iu += 1
        while Lo[il][1] <= ca: il += 1
        u, lo = U[iu][2], Lo[il][2]
        d, g = val(lo, ca) - val(u, ca), lo[2] - u[2]
        if g == 0: s, e = (ca, cb) if d > 0 else (ca, ca)
        elif g > 0: s, e = (ca if d > 0 else ca + divcap(-d, g, cb - ca) + 1), cb
        else: s, e = ca, (ca + divcap(d - 1, -g, cb - ca) + 1 if d > 0 else ca)
        s, e = max(s, ca), min(e, cb)
        if e > s:
            if out and out[-1][1] == s and out[-1][2] is u and out[-1][3] is lo: out[-1] = (out[-1][0], e, u, lo)
            else: out.append((s, e, u, lo))
    return out


# ---------------------------------------------------------------- one frame
def parse_side(b):
    ax, pos, i0, j0, i1, j1, a0, a1, nh = b[:9]; o = 9
    hs = list(b[o:o + nh]); o += nh
    opn = (b[o], b[o + 1]); o += 2
    def pairs():
        nonlocal o
        n = b[o]; o += 1; r = [(b[o + 2 * k], b[o + 2 * k + 1]) for k in range(n)]; o += 2 * n; return r
    faces, creases = pairs(), pairs()
    ends = [pairs(), pairs()]
    return ax, pos, (i0 // 3, j0 // 3), (i1 // 3, j1 // 3), a0, a1, hs, opn, faces, creases, ends


SIDEP = [parse_side(b) for b in SIDEB]


def render(px, pz, a, eyh, stats=None):
    OPS.clear()
    tabs = M.frame_tables(px, pz, a)
    LDH = {}
    for k, h in enumerate(M.HEIGHTS):
        d = eyh - h; LDH[k] = (LOG(abs(d)), d < 0, d == 0)
    z0 = ZP.ZONE_OF[(px >> 8, pz >> 8)]
    tog = np.zeros((H + 1, W), bool)
    dots = []
    proj = {}                                   # (RAM: a stamp per side)

    def project(g):
        if g in proj: return proj[g]
        ax, pos, E0, E1, a0, a1, hs = SIDEP[g][:7]
        A, B = M.corner(tabs, *E0), M.corner(tabs, *E1)
        r = PI.project_ends(A, B)
        if r is not None:
            r.update(hs=hs, lines={})
            if not r["true"][0] and r["c0"] <= 2: r["c0"] = 0          # (cut at the screen's side)
            if not r["true"][1] and r["c1"] >= 94: r["c1"] = 96
        proj[g] = r; return r

    def line(p, slot):
        if slot not in p["lines"]:
            k = p["hs"][slot]; Ld = LDH[k]
            p["lines"][slot] = polyline(p, PI.y_end(p, 0, Ld), PI.y_end(p, 1, Ld))
        return p["lines"][slot]

    def toggles(pieces):
        for ca, cb, u, lo in pieces:                 # (one 24-bit addition per line per column)
            vu, vl = val(u, ca), val(lo, ca)
            for c in range(ca, cb):
                tog[(vu + 127) >> 8, c] ^= True; tog[(vl + 127) >> 8, c] ^= True
                vu += u[2]; vl += lo[2]

    def clip(win, T, B, a, b):
        """The window's pieces (u, lo) cut to [a, b) and to below line T and above line B (None: no cut)."""
        out = []
        for ca, cb, u, lo in win:
            ca, cb = max(ca, a), min(cb, b)
            if cb <= ca: continue
            cuts = sorted(set([ca, cb] + (bends(T, ca, cb) if T else []) + (bends(B, ca, cb) if B else [])))
            for x, y in zip(cuts, cuts[1:]):
                out += inside([u] + ([seg_at(T, x)] if T else []), [lo] + ([seg_at(B, x)] if B else []), x, y)
        return out

    tb = TREEB[z0]
    root = [(0, 96, (0, 0, 0), (0, H * 256, 0))]
    stack = []
    o = 0
    while o < len(tb):
        depth, skip, g_op, n = tb[o:o + 4]
        sides = tb[o + 4:o + 4 + n]
        del stack[depth:]
        win = stack[depth - 1] if depth else root
        if depth:
            ax, pos, E0, E1, a0, a1, hs, opn = SIDEP[g_op][:8]
            d, along = (2 * px - 512 * pos, pz) if ax == 0 else (2 * pz - 512 * pos, px)
            if not (abs(d) < M.NEAR and 256 * a0 <= along <= 256 * a1):
                p = project(g_op)
                if p is not None:
                    w0 = p["c0"] if p["true"][0] else 0
                    w1 = p["c1"] if p["true"][1] else 96
                    win = clip(win, line(p, opn[1]), line(p, opn[0]), w0, w1)
                if p is None or not win: o += skip; continue
        stack.append(win)
        for g in sides:
            p = project(g)
            if p is None: continue
            ax, pos, E0, E1, a0, a1, hs, opn, faces, creases, ends = SIDEP[g]
            for l, h in faces:
                toggles(clip(win, line(p, h), line(p, l), p["c0"], p["c1"]))
            for sl, cond in creases:
                hgt = M.HEIGHTS[hs[sl]]
                if cond == 1 and not hgt >= eyh or cond == 2 and not hgt <= eyh: continue
                P = line(p, sl)
                for ca0, cb0, u, lo in clip(win, None, None, p["c0"], p["c1"]):
                  cuts = [ca0] + bends(P, ca0, cb0) + [cb0]
                  for ca, cb in zip(cuts, cuts[1:]):
                    L = seg_at(P, ca); L1 = (L[0], L[1] + 1, L[2])
                    for s1, e1, _, _ in inside([u], [L1], ca, cb):
                        for s2, e2, _, _ in inside([L], [lo], s1, e1):
                            v = val(L, s2)
                            for c in range(s2, e2): dots.append((c, v >> 8)); v += L[2]
            for k in (0, 1):
                if not p["true"][k]: continue
                col = p["X"][k] >> 4
                pc = [q for q in win if q[0] <= col < q[1]]
                if not (0 <= col < W and pc): continue
                U, Lw = val(pc[0][2], col), val(pc[0][3], col)
                for ht, lt in ends[p["orig"][k]]:
                    ya, yb = max(U, PI.y_end(p, k, LDH[hs[ht]])), min(Lw, PI.y_end(p, k, LDH[hs[lt]]))
                    if yb > ya:
                        for r in range(max(0, (ya + 127) >> 8), min(H, (yb + 127) >> 8)): dots.append((col, r))
        o += 4 + n
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)
    for c, r in dots:
        if 0 <= r < H: img[r, c] = True
    if stats is not None: stats.append(dict(OPS))
    return img


if __name__ == "__main__":
    print(f"ROM: sides {sum(map(len, SIDEB))} bytes ({len(SIDEB)}), trees {sum(map(len, TREEB))} bytes")
    st, bad = [], 0
    for i in range(D.NF):
        pose = M.pose(i / D.NF)
        a, b = render(*pose, st), PI.render(*pose)
        if (a != b).any():
            bad += 1
            if bad <= 3: print("frame", i, "differs by", int((a != b).sum()))
    print("frames differing from zonepolyint.py:", bad, "of", D.NF)
    import zonepolybyte as PB
    dd = [int((render(*M.pose(i / D.NF)) != PB.render(*M.pose(i / D.NF))).sum()) for i in range(D.NF)]
    print(f"against zonepolybyte.py: {np.mean(dd):.1f} pixels a frame (max {max(dd)})")
    for k in ("mul", "div", "sdiv", "cut"): print(k, f"{np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})")
