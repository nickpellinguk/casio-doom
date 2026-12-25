#!/usr/bin/env python3
"""Integer model of zonepoly.py: zone trees of openings, faces clipped as polygons, edges only.

Arithmetic as zoneint.py (doom/native.py's LOG, EXP, MUL; the per-frame corner tables; X16, Y256):

  - a side (or opening) is projected once a frame, as zoneint.py projects an item: its corners,
    the quick wedge test, the near plane, the view's sides, X16 of each end and its log z;
  - every height seen on it becomes a column line: y(c) = y0 + (c - c0) st (Y256 at column centres,
    24-bit), y0 and st by logs from the two ends' Y256. A line's values depend on the line only, so
    an edge two faces share toggles the same rows in both and cancels;
  - a window is a column range and two sets of lines: the openings' tops and bottoms (and the screen's
    edges). Clipping a face to it is envelopes, not columns: the top is the highest of its top lines,
    the bottom the lowest of its bottom lines, and the envelopes change line only where two lines
    cross; a crossing is one division (a log subtraction on the calculator, then a check of the
    column either side). Where top >= bottom is found the same way, so it's dropped as a whole;
  - drawing: per column of each piece, a toggle at the top's row and one at the bottom's (rows of
    (y + 127) >> 8), stepping each line by one addition; then the fill pass (a running xor down each
    column) and the crease pixels (step and lintel edges: inside the window; corner lines at true ends).

    python3 examples/stellar/zonepolyint.py [sheet.png]   # against zoneint.py, with op counts
"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zonewalk as ZW, zoneportal as ZP, zoneint as M
from zoneint import LOG, LOG24, EXP, EXP24, s16, NEAR, LM, LX, LY, X0, Y0, W, H

OPS = defaultdict(int)


def op(k, n=1): OPS[k] += n


def sexp24(neg, L): v = EXP24(L); return -v if neg else v


# ---------------------------------------------------------------- column lines and envelopes
def val(L, c): return L[1] + (c - L[0]) * L[2]


def envelope(lines, a, b, upper):
    """[(ca, cb, line)] covering [a, b): the highest (upper) or lowest of the lines per column."""
    sgn = 1 if upper else -1
    def better(L, B, c):                           # L above B at c (below, for the lower envelope)
        d = sgn * (val(L, c) - val(B, c)); return d > 0 or (d == 0 and sgn * L[2] > sgn * B[2])
    c = a; best = lines[0]
    for L in lines[1:]:
        if better(L, best, c): best = L
    op("eval", len(lines))
    out = []
    while True:
        nxt, nl = b, None
        for L in lines:
            g = sgn * (L[2] - best[2])
            if L is best or g <= 0: continue
            d = sgn * (val(best, c) - val(L, c))       # >= 0
            k = d // g + 1; op("div")
            if c + k < nxt or (c + k == nxt and nl is not None and sgn * L[2] > sgn * nl[2]): nxt, nl = c + k, L
        out.append((c, nxt, best))
        if nl is None or nxt >= b: return out
        c = nxt                                    # (several lines can pass it in one column: take the best there)
        for L in lines:
            if better(L, nl, c): nl = L
        best = nl; op("eval", len(lines))


def inside(tops, bots, a, b):
    """[(ca, cb, top line, bottom line)]: the columns of [a, b) where the lowest bottom is below the highest top."""
    if b <= a: return []
    U, Lo = envelope(tops, a, b, True), envelope(bots, a, b, False)
    cuts = sorted({p[0] for p in U} | {p[0] for p in Lo} | {b})
    out = []
    iu = il = 0
    for ca, cb in zip(cuts, cuts[1:]):
        while U[iu][1] <= ca: iu += 1
        while Lo[il][1] <= ca: il += 1
        u, lo = U[iu][2], Lo[il][2]
        d, g = val(lo, ca) - val(u, ca), lo[2] - u[2]  # d + k g > 0
        if g == 0: s, e = (ca, cb) if d > 0 else (ca, ca)
        elif g > 0: s, e = (ca if d > 0 else ca + (-d) // g + 1), cb; op("div")
        else: s, e = ca, (min(cb, ca + (d - 1) // (-g) + 1) if d > 0 else ca); op("div")
        s, e = max(s, ca), min(e, cb)
        if e > s:
            if out and out[-1][1] == s and out[-1][2] is u and out[-1][3] is lo: out[-1] = (out[-1][0], e, u, lo)
            else: out.append((s, e, u, lo))
    return out


# ---------------------------------------------------------------- one frame
def render(px, pz, a, eyh, stats=None):
    OPS.clear()
    tabs = M.frame_tables(px, pz, a)
    LDH = {}
    for h in M.HEIGHTS:
        d = eyh - h; LDH[h] = (LOG(abs(d)), d < 0, d == 0)
    z0 = ZP.ZONE_OF[(px >> 8, pz >> 8)]
    tree = ZP.trees()[z0]
    tog = np.zeros((H + 1, M.W), bool)
    dots = []

    proj = {}
    def project(z, s):
        """(c0, c1, X, lz, true, ends' (i, j)) of zone z's side s, left end first; or None."""
        if (z, s) in proj: return proj[(z, s)]
        ax, pos, a0, a1 = ZP.SIDES[z][s][:4]
        e = [(pos, a0), (pos, a1)] if ax == "x" else [(a0, pos), (a1, pos)]
        op("project")
        A, B = M.corner(tabs, *e[0]), M.corner(tabs, *e[1])
        def wv(P): return P[1] - (P[1] >> 3)
        r = None
        if not (A[0] - wv(A) > 0 and B[0] - wv(B) > 0 or -A[0] - wv(A) > 0 and -B[0] - wv(B) > 0
                or A[1] < NEAR and B[1] < NEAR):
            true = [True, True]; P = [A, B]
            for k in (0, 1):
                if P[k][1] < NEAR:
                    o = P[1 - k]; P[k] = M.toward(P[k], o, NEAR - P[k][1], o[1] - P[k][1]); P[k] = (P[k][0], NEAR); true[k] = False
            lz = [LOG(P[k][1]) for k in (0, 1)]
            mz = [EXP(lz[k] + LM) for k in (0, 1)]
            gone = False
            for sg in (1, -1):
                S = [s16(sg * P[k][0] - mz[k]) for k in (0, 1)]
                if S[0] > 0 and S[1] > 0: gone = True; break
                for k in (0, 1):
                    if S[k] > 0:
                        P[k] = M.toward(P[k], P[1 - k], S[k], (S[k] - S[1 - k]) & 0xFFFF); true[k] = False
                        lz[k] = LOG(P[k][1]); mz[k] = EXP(lz[k] + LM)
            if not gone:
                X = []
                for k in (0, 1):
                    c = P[k][0]
                    v = EXP(LOG(abs(c)) - lz[k] + LX) if c else 0
                    X.append(X0 - v if c < 0 else X0 + v)
                o = (0, 1) if X[0] <= X[1] else (1, 0)
                X = [X[k] for k in o]; lz = [lz[k] for k in o]; true = [true[k] for k in o]
                c0, c1 = max(0, (X[0] + 7) >> 4), min(W, (X[1] + 7) >> 4)
                r = dict(c0=(X[0] + 7) >> 4, c1=(X[1] + 7) >> 4, cc0=c0, cc1=c1, X=X, lz=lz, true=true, ends=[e[k] for k in o],
                         lines={}, Y={})
        proj[(z, s)] = r
        return r

    def Yat(p, e, h):
        if (e, h) not in p["Y"]:
            L, neg, zero = LDH[h]
            if zero: p["Y"][(e, h)] = Y0
            else: v = EXP24(L - p["lz"][e] + LY); p["Y"][(e, h)] = Y0 - v if neg else Y0 + v
        return p["Y"][(e, h)]

    def line(p, h):
        """The column line of height h on projected side p: (c0, y at c0, step)."""
        if h not in p["lines"]:
            ya, yb = Yat(p, 0, h), Yat(p, 1, h)
            Xa, Xb = p["X"]
            c0 = p["c0"]; dy = yb - ya
            if Xb == Xa or dy == 0: L = (c0, ya, 0)
            else:
                op("line")
                ls = LOG24(abs(dy)) + 1024 - LOG(Xb - Xa)
                st = sexp24(dy < 0, ls)
                off = 16 * c0 + 8 - Xa
                L = (c0, ya + (sexp24(dy < 0, ls + LOG(off) - 1024) if off > 0 else 0), st)
            p["lines"][h] = L
        return p["lines"][h]

    def toggles(pieces):
        for ca, cb, u, lo in pieces:
            for c in range(ca, cb):                  # one addition per line per column
                tog[(val(u, c) + 127) >> 8, c] ^= True; tog[(val(lo, c) + 127) >> 8, c] ^= True
            op("toggle", 2 * (cb - ca))

    def hq(h): return round(256 * h)

    screen = ((0, 96, [(0, 0, 0)], [(0, H * 256, 0)]))
    wins = {}
    for chain in sorted(tree, key=len):
        if chain and chain[:-1] not in wins: continue
        w0, w1, tops, bots = wins[chain[:-1]] if chain else screen
        if chain:
            zp = ZP.zone_at(z0, chain[:-1]); s = chain[-1]; ax, pos, a0, a1, sgn, far = ZP.SIDES[zp][s]
            op("opening")
            d, along = (2 * px - 512 * pos, pz) if ax == "x" else (2 * pz - 512 * pos, px)
            if not (abs(d) < NEAR and 256 * a0 <= along <= 256 * a1):
                p = project(zp, s)
                if p is None: continue
                if p["true"][0]: w0 = max(w0, p["c0"])
                if p["true"][1]: w1 = min(w1, p["c1"])
                lo, hi = ZP.faces(zp, far)[1]
                tops, bots = tops + [line(p, hq(hi))], bots + [line(p, hq(lo))]
                ins = inside(tops, bots, w0, w1)
                if not ins: continue
                w0, w1 = ins[0][0], ins[-1][1]
        wins[chain] = (w0, w1, tops, bots)
        z = ZP.zone_at(z0, chain)
        fl, ce = ZP.heights(z)
        for s in sorted(tree[chain]):
            ax, pos, a0, a1, sgn, far = ZP.SIDES[z][s]
            wr, opening = ZP.faces(z, far)
            p = project(z, s)
            if p is None: continue
            op("side")
            a_, b_ = max(w0, p["c0"]), min(w1, p["c1"])
            if b_ <= a_ and not any(p["true"]): continue
            for l, h in wr:
                pieces = inside(tops + [line(p, hq(h))], bots + [line(p, hq(l))], a_, b_)
                if pieces: op("polygon"); toggles(pieces)
            if opening is not None:                  # step and lintel edges: dots where top <= y < bottom
                bf, bc = ZP.heights(far)
                for cond, h in ((bf > fl and hq(bf) >= eyh, bf), (bf < fl, fl), (bc < ce and hq(bc) <= eyh, bc), (bc > ce, ce)):
                    if not cond: continue
                    L = line(p, hq(h)); L1 = (L[0], L[1] + 1, L[2])
                    i1 = inside(tops, [L1], a_, b_)
                    if not i1: continue
                    i2 = inside([L], bots, i1[0][0], i1[-1][1])
                    for ca, cb, _, _ in i2:
                        for c in range(ca, cb): dots.append((c, val(L, c) >> 8))
                        op("crease px", cb - ca)
            for k in (0, 1):                         # corner lines at true ends
                if not p["true"][k]: continue
                col = p["X"][k] >> 4
                if not (0 <= col < W and w0 <= col < w1): continue
                (i, j) = p["ends"][k]
                lo_end = (a0 == (j if ax == "x" else i))
                aend = a0 - 1 if lo_end else a1
                fr, bk = ZP.unit_front_back(ax, pos, aend, sgn)
                share = ZW.white_ranges(fr, bk) if fr is not None and fr != bk else []
                U = max(val(Lt, col) for Lt in tops); Lw = min(val(Lb, col) for Lb in bots); op("eval", len(tops) + len(bots))
                for l, h in wr:
                    cuts = [(l, h)]
                    for sl, sh in share:
                        cuts = [q for (u, v) in cuts for q in ((u, min(v, sl)), (max(u, sh), v)) if q[1] > q[0]]
                    for l2, h2 in cuts:
                        ya, yb = max(U, Yat(p, k, hq(h2))), min(Lw, Yat(p, k, hq(l2)))
                        if yb > ya:
                            for r in range(max(0, (ya + 127) >> 8), min(H, (yb + 127) >> 8)): dots.append((col, r))
                            op("crease px", max(0, min(H, (yb + 127) >> 8) - max(0, (ya + 127) >> 8)))
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)
    for c, r in dots:
        if 0 <= r < H: img[r, c] = True
    if stats is not None: stats.append(dict(OPS, log=M.OPS.get("log", 0), exp=M.OPS.get("exp", 0)))
    return img


if __name__ == "__main__":
    from PIL import Image
    st, diff, imgs, ref = [], [], [], []
    for i in range(D.NF):
        M.OPS.clear()
        img = render(*M.pose(i / D.NF), st); imgs.append(img)
        r = M.render(*M.pose(i / D.NF)); ref.append(r)
        diff.append(int((img != r).sum()))
    keys = ["log", "exp", "project", "opening", "side", "line", "polygon", "div", "eval", "toggle", "crease px"]
    print("a frame (mean, max): " + ", ".join(f"{k} {np.mean([s.get(k, 0) for s in st]):.0f} ({max(s.get(k, 0) for s in st)})" for k in keys))
    print(f"differs from zoneint.py (the current renderer, same integer pose) by {np.mean(diff):.1f} pixels a frame (median {np.median(diff):.0f}, max {max(diff)} at {int(np.argmax(diff))})")
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, D.NF, D.NF // 8):
            tiles.append(np.vstack([np.pad(np.where(x, 30, 215).astype(np.uint8), 2, constant_values=255) for x in (imgs[i], ref[i])]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
