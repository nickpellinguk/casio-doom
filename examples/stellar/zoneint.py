#!/usr/bin/env python3
"""Integer model of the real-time dungeon renderer (zonewalk.py's method, in the arithmetic a native
NM-320 renderer would do). Every step is integer: additions, shifts, and products and quotients by
base-2 log and antilog tables (8.8 fixed, as doom/zfix.py), no multiplies or divides at run time
except the four products that set up each frame's corner tables.

Units:
  - position px, pz in 1/256 cell; heading a in 1/1024 turn; SIN[a] = round(256 sin);
  - heights (floors, ceilings, the eye) in 1/256 cell;
  - camera coordinates of a grid corner: c (right), z (forward) in 1/1024 cell, each the sum of two
    entries of per-frame tables (one per grid x, one per grid z) built with additions;
  - screen x X16 in 1/16 pixel; screen y Y256 in 1/256 pixel; per-column windows in 1/256 pixel.
Per item: both ends to (c, z); dropped if both are beyond one side of the view; clipped to the
view's sides (just outside the screen) and to z >= NEAR, so every projected end is on screen and
every y is bounded; projected (X16, and Y256 per height it needs); then stepped across its columns
by one addition per height a column. The rest is zonewalk.py's: windows, white spans, creases.

    python3 examples/stellar/zoneint.py [sheet.png] [anim.gif]   # against zonewalk.py, and op counts
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zonewalk as ZW

W, H = 96, 64
SIN = [round(256 * math.sin(2 * math.pi * a / 1024)) for a in range(1024)]
LOGM = [min(255, round(256 * math.log2(1 + m / 256))) for m in range(256)]
EXPM = [round(256 * 2 ** (f / 256)) for f in range(256)]            # 256..511
LOB, HIB = -64 * 256, 127 * 256          # Y256 band of the column loop: 16-bit
SMAX = 32767
YR = [0]
NEAR = 51                                     # 0.05 cell, 1/1024 cell
KN, KD = 49, 60                               # view sides: |c| <= 49/60 z (screen +- 1 pixel)
LX = round(256 * math.log2(960))              # X16 = 960 c / z
LY = round(256 * math.log2(61440))            # Y256 = 61440 dh / z  (dh 1/256 cell, z 1/1024 cell)
X0, Y0 = 768, 32 * 256                        # screen centre
OPS = {}


def op(k, n=1): OPS[k] = OPS.get(k, 0) + n


def ilog(v):                                  # 8.8 log2 of 1..2^24 (0 counts as 1)
    op("log"); v = max(1, v); n = v.bit_length() - 1
    m = (v << 8 >> n) & 0xFF if n < 8 else (v >> (n - 8)) & 0xFF
    return n * 256 + LOGM[m]


def iexp(L, cap=1 << 22):                     # 2^(L/256)
    op("exp")
    if L < 0: return 0
    i, f = L >> 8, L & 255; v = EXPM[f]
    v = v << (i - 8) if i >= 8 else v >> (8 - i)
    return min(v, cap)


def mul_div(a, b, d):
    """a * b / d by logs, signed (a, b, d nonzero d)."""
    if a == 0 or b == 0: return 0
    v = iexp(ilog(abs(a)) + ilog(abs(b)) - ilog(abs(d)))
    return -v if (a < 0) ^ (b < 0) ^ (d < 0) else v


HEIGHTS = sorted({round(256 * h) for fc in D.CELLS.values() for h in fc})
HID = {h: k for k, h in enumerate(HEIGHTS)}


def hq(h): return round(256 * h)


def frame_tables(px, pz, a):
    """CX[i] + CZ[j] = c, ZX[i] + ZZ[j] = z of grid corner (i, j), 1/1024 cell: four products a frame."""
    sn, cs = SIN[a & 1023], SIN[(a + 256) & 1023]
    tabs = []
    for p, k in ((px, cs), (pz, -sn), (px, sn), (pz, cs)):         # right = (cos, -sin), fwd = (sin, cos)
        op("mul"); v = -p * k; t = []
        for e in range(32): t.append(v >> 6); v += 256 * k; op("add")
        tabs.append(t)
    return tabs


def clip(P, Q, fP, fQ):
    """Move P along P-Q to where f = 0 (fP < 0 <= fQ): f is linear along the segment."""
    d = fQ - fP
    return (P[0] + mul_div(Q[0] - P[0], -fP, d), P[1] + mul_div(Q[1] - P[1], -fP, d))


def render(px, pz, a, eyh, stats=None):
    """px, pz (1/256 cell), heading a (1/1024 turn), eye height eyh (1/256 cell): the screen, True = black."""
    CX, CZ, ZX, ZZ = frame_tables(px, pz, a)
    LDH = {}
    def ldh(h):                                # log |eye - h| (once per height a frame), and its sign
        if h not in LDH: LDH[h] = (ilog(abs(eyh - h)), eyh < h, eyh == h)
        return LDH[h]
    zone = ZW.ZONE_OF[(px >> 8, pz >> 8)]
    top = [0] * W; bot = [H * 256] * W
    black = [[True] * H for _ in range(W)]; dots = []          # crease pixels, black over everything
    open_cols = W; nitems = ncols = 0; ymax = 0
    for it in ZW.lists()[zone][0]:
        if open_cols == 0: break
        ax, pos, a0, a1, lo, hi = ZW.ITEMS[it]
        cam_low = (px < pos * 256) if ax == "x" else (pz < pos * 256)
        front, back = (lo, hi) if cam_low else (hi, lo)
        if front is None: continue
        (i0, j0), (i1, j1) = ZW.ends(ZW.ITEMS[it])
        A = (CX[i0] + CZ[j0], ZX[i0] + ZZ[j0]); B = (CX[i1] + CZ[j1], ZX[i1] + ZZ[j1]); op("add", 4)
        nitems += 1
        # the view's sides: fl = KD c + KN z >= 0, fr = KN z - KD c >= 0, and z >= NEAR (shifts and adds)
        fl = lambda p: KD * p[0] + KN * p[1]
        fr = lambda p: KN * p[1] - KD * p[0]
        fn = lambda p: p[1] - NEAR
        if fl(A) < 0 and fl(B) < 0 or fr(A) < 0 and fr(B) < 0 or fn(A) < 0 and fn(B) < 0: continue
        trueA = trueB = True
        for f in (fl, fr, fn):
            fa, fb = f(A), f(B)
            if fa < 0 and fb < 0: A = None; break
            if fa < 0: A = clip(A, B, fa, fb); trueA = False
            elif fb < 0: B = clip(B, A, fb, fa); trueB = False
        if A is None: continue
        ends = []
        for (c, z), tr in ((A, trueA), (B, trueB)):
            z = max(z, 1); lz = ilog(z)
            xv = iexp(ilog(abs(c)) - lz + LX) if c else 0
            ends.append([X0 - xv if c < 0 else X0 + xv, lz, tr])
        YC = {}
        def Yat(e, h):                         # Y256 of height h at end e (once per end and height)
            if (e, h) not in YC: YC[(e, h)] = Yat1(e, h)
            return YC[(e, h)]
        def Yat1(e, h):
            L, neg, zero = ldh(hq(h))
            if zero: return Y0
            v = iexp(L - ends[e][1] + LY); ymax_note(v)
            return Y0 + v if not neg else Y0 - v
        def ymax_note(v):
            nonlocal ymax; ymax = max(ymax, v)
        hs = {"fc": front[1], "ff": front[0]}
        if back is not None: hs["bc"] = back[1]; hs["bf"] = back[0]
        wr = ZW.white_ranges(front, back)
        # left to right
        order = (0, 1) if ends[0][0] <= ends[1][0] else (1, 0)
        ea, eb = order; Xa, Xb = ends[ea][0], ends[eb][0]
        # anything still open where it lands (its columns, and its corner lines' columns)? else skip it
        lo_, hi_ = max(0, Xa >> 4), min(W, (Xb >> 4) + 1); op("scan", max(0, hi_ - lo_))
        if not any(top[c] < bot[c] for c in range(lo_, hi_)): continue
        # corner lines at true ends
        corner = {}
        for e, endi in ((ea, ea), (eb, eb)):
            if not ends[e][2]: continue
            col = ends[e][0] >> 4
            if not 0 <= col < W: continue
            nb = ZW.coplanar_white(it, endi); share = []
            if nb is not None:
                nit = ZW.ITEMS[nb]; nf, nbk = (nit[4], nit[5]) if cam_low else (nit[5], nit[4])
                if nf is not None: share = ZW.white_ranges(nf, nbk)
            rngs = []
            for l, h in wr:
                cuts = [(l, h)]
                for sl, sh in share:
                    cuts = [p for (u, v) in cuts for p in ((u, min(v, sl)), (max(u, sh), v)) if p[1] > p[0]]
                rngs += cuts
            if rngs: corner[col] = [(min(HIB, max(LOB, Yat(e, h))), min(HIB, max(LOB, Yat(e, l)))) for l, h in rngs]
        for col, spans in corner.items():
            if top[col] >= bot[col]: continue
            for ya, yb in spans:
                ya, yb = max(ya, top[col]), min(yb, bot[col])
                for r in range(H):
                    if ya <= 256 * r + 128 < yb: dots.append((col, r))
        c0 = max(0, -((8 - Xa) // 16)) if Xa > 8 else 0      # first column whose centre >= Xa
        c0 = max(0, (Xa - 8 + 15) // 16)
        c1 = min(W, (Xb - 8 + 15) // 16)                      # columns whose centre < Xb
        if c1 <= c0: continue
        # per height: Y at column c0's centre and the step a column
        # log of the width once, and of the first column's offset from the left end; then per height one
        # log (its rise) and two antilogs: the step (rise * 16 / width) and the start (step * offset / 16)
        # Each height's line is clamped to the band LOB..HIB (well outside the screen), so the column loop
        # is 16-bit: [first column on the band, column past it, Y there, step, Y before, Y after]. Off the
        # band the line is a constant; where it crosses the band's edge, one more product finds where.
        lw = ilog(Xb - Xa)
        LN = {}
        for k, h in hs.items():
            ya_, yb_ = Yat(ea, h), Yat(eb, h); dy = yb_ - ya_
            if dy == 0:
                v = min(HIB, max(LOB, ya_)); LN[k] = [c1, c1, v, 0, v, v]; continue
            ldy = ilog(abs(dy)); ls = ldy + 1024 - lw; up = dy > 0
            st = min(SMAX, iexp(ls)); st = st if up else -st
            e_in, e_out = (LOB, HIB) if up else (HIB, LOB)        # the band edges it enters and leaves by
            def cross(e):                                          # X16 where the line meets Y = e
                return Xa + iexp(ilog(abs(e - ya_)) + lw - ldy)
            outside = ya_ < LOB if up else ya_ > HIB
            rx, ry = (cross(e_in), e_in) if outside else (Xa, ya_)
            beyond = yb_ > HIB if up else yb_ < LOB
            xo = cross(e_out) if beyond else Xb
            cs = max(c0, (rx - 8 + 15) // 16); ce = min(c1, (xo - 8 + 15) // 16)
            if ce <= cs:                                            # crosses the band within a column
                LN[k] = [cs, cs, e_out, 0, e_in, e_out]; continue
            off = 16 * cs + 8 - rx
            o = iexp(ls + ilog(off) - 1024) if off > 0 else 0
            LN[k] = [cs, ce, ry + o if up else ry - o, st, e_in, e_out]
        Y = {}
        wrk = [(k_of(hs, h), k_of(hs, l)) for l, h in wr]
        for c in range(c0, c1):
            for k, (cs, ce, y0, st, vb, va) in LN.items():
                if c < cs: Y[k] = vb
                elif c >= ce: Y[k] = va
                else:
                    # saturating at the band (the crossing found by logs can be a little off on steep lines)
                    Y[k] = min(HIB, max(LOB, y0 if c == cs else Y[k] + st)); op("add")
                    assert -32768 <= Y[k] < 32768, (k, Y[k])
                    YR[0] = max(YR[0], abs(Y[k]))
            tp, bt = top[c], bot[c]
            if tp >= bt: continue
            ncols += 1
            for kh, kl in wrk:
                ya, yb = max(tp, Y[kh]), min(bt, Y[kl])
                if yb > ya:
                    for r in range(H):
                        if ya <= 256 * r + 128 < yb: black[c][r] = False
            if back is None: nt = nbt = bt
            else:
                if back[1] < front[1]:
                    nt = max(tp, Y["bc"])
                    if back[1] * 256 <= eyh and tp <= Y["bc"] < bt: dots.append((c, Y["bc"] >> 8))
                else:
                    nt = max(tp, Y["fc"])
                    if back[1] > front[1] and tp <= Y["fc"] < bt: dots.append((c, Y["fc"] >> 8))
                if back[0] > front[0]:
                    nbt = min(bt, Y["bf"])
                    if back[0] * 256 >= eyh and tp <= Y["bf"] < bt: dots.append((c, Y["bf"] >> 8))
                else:
                    nbt = min(bt, Y["ff"])
                    if back[0] < front[0] and tp <= Y["ff"] < bt: dots.append((c, Y["ff"] >> 8))
            top[c], bot[c] = nt, nbt
            if nt >= nbt: open_cols -= 1
    for c, r in dots: black[c][r] = True
    if stats is not None: stats.append((nitems, ncols, ymax))
    return np.array(black).T


def k_of(hs, h):
    for k, v in hs.items():
        if v == h: return k
    raise KeyError(h)


def pose(t):
    """The walk's camera as integers: px, pz, heading, eye height."""
    eye, R = D.camera(t)
    a = round(math.atan2(R[2][0], R[2][2]) / (2 * math.pi) * 1024) % 1024
    return round(eye[0] * 256), round(eye[2] * 256), a, round(eye[1] * 256)


if __name__ == "__main__":
    from PIL import Image
    st, diff, imgs, fl = [], [], [], []
    for i in range(D.NF):
        OPS.clear()
        img = render(*pose(i / D.NF), st); imgs.append(img)
        f = ZW.render(i / D.NF); fl.append(f)
        diff.append(int((img != f).sum()))
        st[-1] = st[-1] + (dict(OPS),)
    n = len(st)
    avg = lambda k: sum(s[3].get(k, 0) for s in st) / n
    print(f"differs from zonewalk.py (floats) by {np.mean(diff):.1f} pixels a frame (max {max(diff)} at {int(np.argmax(diff))})")
    print(f"items {np.mean([s[0] for s in st]):.1f}, item columns {np.mean([s[1] for s in st]):.0f} (max {max(s[1] for s in st)}); "
          f"largest |y| at an end {max(s[2] for s in st) / 256:.0f} px, in the column loop {YR[0] / 256:.0f} px (16-bit)")
    print(f"a frame: log {avg('log'):.0f}, exp {avg('exp'):.0f}, adds {avg('add'):.0f}, products {avg('mul'):.0f}, columns scanned {avg('scan'):.0f}")
    worst = max(range(n), key=lambda i: st[i][3].get('log', 0) + st[i][3].get('exp', 0))
    print(f"busiest frame {worst}: log {st[worst][3].get('log')}, exp {st[worst][3].get('exp')}, columns {st[worst][1]}")
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, D.NF, D.NF // 8):
            tiles.append(np.vstack([np.pad(np.where(x, 30, 215).astype(np.uint8), 2, constant_values=255) for x in (imgs[i], fl[i])]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
    if len(sys.argv) > 2:
        g = [Image.fromarray(np.where(m, 35, 215).astype(np.uint8)).resize((288, 192), Image.NEAREST) for m in imgs]
        g[0].save(sys.argv[2], save_all=True, append_images=g[1:], duration=200, loop=0)
