#!/usr/bin/env python3
"""Integer model of the real-time dungeon renderer: zonewalk.py's method in exactly the arithmetic the
native NM-320 code (zonenative.py) does, built on the Doom renderer's routines (doom/native.py: LOG,
EXP, MUL, the corner tables).

Units and routines:
  - position px, pz in 1/256 cell; heading a in 1/1024 turn; SIN[a] = round(64 sin) (signed bytes);
  - per frame four MULs build 24-bit tables per grid line, so a grid corner's camera coordinates
    c (right) and z (forward) are two additions and a 5-bit shift: 1/512 cell, 16-bit signed (so
    every difference taken of them fits 16 bits too);
  - LOG: 8.8 log2 of a 16-bit value (0 counts as 1); EXP: 2^(L/256), 0 below 0, $FFFF from 16.0;
    LOG24, EXP24 extend them a byte (exactly the same values as the 16-bit ones would give);
  - heights (floors, ceilings, the eye) in 1/256 cell; per frame, the log of each height's distance
    from the eye;
  - screen x X16 in 1/16 pixel; screen y Y256 in 1/256 pixel, at an item's ends 24-bit; in the
    column loop each height's line is clamped to a band just off the screen, 16-bit;
  - the screen is built by toggles: each white span toggles its first row and the row after it, and
    one pass per column turns the toggles into the picture (a running xor down the column, black
    where it's even), then black crease pixels are added.
Per item: its corners; dropped at once if both lie beyond one side of a wide wedge (shifts only);
clipped to z >= NEAR, then to the view's sides (just outside the screen), each by logs; projected;
its corner lines (offline: which heights a true end's vertical line spans); its columns, as
zonewalk.py: white spans inside each column's open window, the window narrowed, crease dots.

    python3 examples/stellar/zoneint.py [sheet.png] [anim.gif]   # against zonewalk.py, and op counts
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zonewalk as ZW

W, H = 96, 64
NA = 1024                                     # headings
SIN = [round(64 * math.sin(2 * math.pi * a / NA)) for a in range(NA)]
LOGM = [min(255, round(256 * math.log2(1 + m / 256))) for m in range(256)]
EXPM = [round(256 * 2 ** (f / 256)) for f in range(256)]            # 256..511
NEAR = 26                                     # 0.05 cell, 1/512 cell
LM = round(256 * math.log2(49 / 60))          # view sides: |c| <= mz = 49/60 z (the screen +- 1 pixel)
LX = round(256 * math.log2(960))              # X16 = 960 c / z
LY = round(256 * math.log2(30720))            # Y256 = 30720 dh / z  (dh 1/256 cell, z 1/512 cell)
X0, Y0 = 768, 32 * 256                        # the screen centre
LOB, HIB = -64 * 256, 127 * 256               # the column loop's band, Y256
SMAX = 32767
XCAP = 0x3FFF                                 # band crossings beyond this are off the screen anyway
OPS = {}


def op(k, n=1): OPS[k] = OPS.get(k, 0) + n


def s16(v): v &= 0xFFFF; return v - 0x10000 if v & 0x8000 else v


def LOG(v):                                   # doom/native.py LOG: 16-bit, 0 counts as 1
    op("log"); v &= 0xFFFF
    if v == 0: return 0
    n = v.bit_length() - 1
    m = (v << 8 >> n) & 0xFF if n < 8 else (v >> (n - 8)) & 0xFF
    return n * 256 + LOGM[m]


def LOG24(v):                                 # the top two bytes when the top one is set
    return LOG(v >> 8) + 2048 if v >> 16 else LOG(v)


def EXP(L):                                   # doom/native.py EXP: L signed 16-bit
    op("exp")
    if L < 0: return 0
    if L >= 4096: return 0xFFFF
    i, f = L >> 8, L & 255; v = EXPM[f]
    return v << (i - 8) if i >= 8 else v >> (8 - i)


def EXP24(L):                                 # from 16.0: EXP(L - 8.0) a byte up
    return EXP(L - 2048) << 8 if L >= 4096 else EXP(L)


def sexp(neg, L): v = EXP(L); return -v if neg else v


# ---------------------------------------------------------------- offline data
HEIGHTS = sorted({round(256 * h) for h in D.all_heights(D.CELLS)})
HID = {h: k for k, h in enumerate(HEIGHTS)}


def hq(h): return round(256 * h)


def item_records():
    """Per item: axis, pos, corner (i, j) twice, then per side (camera on the low side, the high side):
    front and back heights (indices; back None = a solid wall; front None = never drawn from there),
    and per end the corner line's spans as (top height, bottom height) index pairs."""
    recs = []
    for it, (ax, pos, a0, a1, lo, hi) in enumerate(ZW.ITEMS):
        e0, e1 = ZW.ends(ZW.ITEMS[it])
        sides = []
        for cam_low in (True, False):
            front, back = (lo, hi) if cam_low else (hi, lo)
            if front is None: sides.append(None); continue
            wr = ZW.white_ranges(front, back)
            corners = []
            for endi in (0, 1):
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
                corners.append([(HID[hq(h)], HID[hq(l)]) for l, h in rngs])
            hs = (HID[hq(front[0])], HID[hq(front[1])],
                  None if back is None else HID[hq(back[0])], None if back is None else HID[hq(back[1])])
            sides.append((hs, corners))
        recs.append((ax, pos, e0, e1, sides))
    return recs


RECS = item_records() if not D.RAMPS else []     # (the column renderer: steps only)


# ---------------------------------------------------------------- one frame
def frame_tables(px, pz, a):
    """Per grid line: 24-bit products (MUL, then additions); corner (i, j): c, z = (T[i] + T'[j]) >> 5."""
    sn, cs = SIN[a % NA], SIN[(a + NA // 4) % NA]
    tabs = []
    for p, k in ((px, cs), (pz, -sn), (px, sn), (pz, cs)):
        op("mul"); v = -p * k; t = []
        for e in range(30): t.append(v); v += 256 * k
        tabs.append(t)
    return tabs


def corner(tabs, i, j):
    CX, CZ, ZX, ZZ = tabs
    return s16((CX[i] + CZ[j]) >> 5), s16((ZX[i] + ZZ[j]) >> 5)


def toward(P, Q, num, den):
    """P moved toward Q by num / den of the way (0 < num <= den, 16-bit): each coordinate by logs."""
    l = LOG(num) - LOG(den); out = []
    for k in (0, 1):
        d = s16(Q[k] - P[k])
        out.append(s16(P[k] + (sexp(d < 0, LOG(abs(d)) + l) if d else 0)))
    return tuple(out)


def render(px, pz, a, eyh, stats=None, trace=None, out=None):
    """px, pz (1/256 cell), heading a (1/1024 turn), eye height eyh (1/256 cell): the screen, True = black."""
    tabs = frame_tables(px, pz, a)
    LDH = []
    for h in HEIGHTS:                         # per height: (log |eye - h|, eye below h, eye at h)
        d = eyh - h; LDH.append((LOG(abs(d)), d < 0, d == 0))
    zone = ZW.ZONE_OF[(px >> 8, pz >> 8)]
    top = [0] * W; bot = [H * 256] * W
    tog = [[0] * (H + 1) for _ in range(W)]   # toggles (row 64 never read)
    dots = [[0] * H for _ in range(W)]
    open_cols = W; nitems = ncols = 0
    for it in ZW.lists()[zone][0]:
        if open_cols == 0: break
        ax, pos, e0, e1, sides = RECS[it]
        side = sides[0 if ((px >> 8) < pos if ax == "x" else (pz >> 8) < pos) else 1]
        if side is None:
            if trace is not None: trace.append((it, 1))
            continue
        (iff, ifc, ibf, ibc), corners = side
        nitems += 1
        A, B = corner(tabs, *e0), corner(tabs, *e1)
        # quick reject: both ends beyond one side of the wedge |c| < z - z/8 (a little wider than the view)
        def wv(P): return P[1] - (P[1] >> 3)
        if (A[0] - wv(A) > 0 and B[0] - wv(B) > 0 or -A[0] - wv(A) > 0 and -B[0] - wv(B) > 0
                or A[1] < NEAR and B[1] < NEAR):
            if trace is not None: trace.append((it, 2))
            continue
        true = [True, True]; P = [A, B]
        for k in (0, 1):                      # the near plane
            if P[k][1] < NEAR:
                o = P[1 - k]; P[k] = toward(P[k], o, NEAR - P[k][1], o[1] - P[k][1]); P[k] = (P[k][0], NEAR); true[k] = False
        lz = [LOG(P[k][1]) for k in (0, 1)]
        mz = [EXP(lz[k] + LM) for k in (0, 1)]
        gone = False
        for sg in (1, -1):                    # the view's sides: S = sg c - mz > 0 is outside
            S = [s16(sg * P[k][0] - mz[k]) for k in (0, 1)]
            if S[0] > 0 and S[1] > 0: gone = True; break
            for k in (0, 1):
                if S[k] > 0:
                    P[k] = toward(P[k], P[1 - k], S[k], (S[k] - S[1 - k]) & 0xFFFF); true[k] = False
                    lz[k] = LOG(P[k][1]); mz[k] = EXP(lz[k] + LM)
        if gone:
            if trace is not None: trace.append((it, 2))
            continue
        X = []
        for k in (0, 1):
            c = P[k][0]
            v = EXP(LOG(abs(c)) - lz[k] + LX) if c else 0
            X.append(X0 - v if c < 0 else X0 + v)
        if trace is not None: trace.append((it, 3, tuple(true), tuple(P), tuple(X)))
        ea, eb = (0, 1) if X[0] <= X[1] else (1, 0)
        Xa, Xb = X[ea], X[eb]
        lo_, hi_ = max(0, Xa >> 4), min(W, (Xb >> 4) + 1)
        op("scan", max(0, hi_ - lo_))
        if not any(top[c] < bot[c] for c in range(lo_, hi_)): continue
        YC = {}
        def Yat(e, hk):                       # Y256 (24-bit) of height hk at end e, once each
            if (e, hk) not in YC:
                L, neg, zero = LDH[hk]
                if zero: YC[(e, hk)] = Y0
                else:
                    v = EXP24(L - lz[e] + LY); YC[(e, hk)] = Y0 - v if neg else Y0 + v
            return YC[(e, hk)]
        # corner lines at true ends
        for e in (ea, eb):
            if not true[e] or not corners[e]: continue
            col = X[e] >> 4
            if not 0 <= col < W or top[col] >= bot[col]: continue
            for kt, kb in corners[e]:
                ya = min(HIB, max(LOB, Yat(e, kt))); yb = min(HIB, max(LOB, Yat(e, kb)))
                ya, yb = max(ya, top[col]), min(yb, bot[col])
                for r in range(max(0, (ya + 127) >> 8), min(H, (yb + 127) >> 8)): dots[col][r] = 1
        c0 = max(0, (Xa + 7) >> 4); c1 = min(W, (Xb + 7) >> 4)
        if c1 <= c0: continue
        # each height's line: [first column on the band, column past it, Y there, step, Y before, Y after]
        lw = LOG(Xb - Xa)
        hs = {"ff": iff, "fc": ifc}
        if ibf is not None: hs["bf"] = ibf; hs["bc"] = ibc
        LN = {}
        for k, hk in hs.items():
            ya_, yb_ = Yat(ea, hk), Yat(eb, hk); dy = yb_ - ya_
            if dy == 0:
                v = min(HIB, max(LOB, ya_)); LN[k] = (c1, c1, v, 0, v, v); continue
            ldy = LOG24(abs(dy)); ls = ldy + 1024 - lw; up = dy > 0
            st = min(SMAX, EXP(ls)); st = st if up else -st
            e_in, e_out = (LOB, HIB) if up else (HIB, LOB)
            def cross(e): return Xa + min(XCAP, EXP(LOG24(abs(e - ya_)) + lw - ldy))
            outside = ya_ < LOB if up else ya_ > HIB
            rx, ry = (cross(e_in), e_in) if outside else (Xa, ya_)
            beyond = yb_ > HIB if up else yb_ < LOB
            xo = cross(e_out) if beyond else Xb
            cs = max(c0, (rx + 7) >> 4); ce = min(c1, (xo + 7) >> 4)
            if ce <= cs: LN[k] = (cs, cs, e_out, 0, e_in, e_out); continue
            off = 16 * cs + 8 - rx
            o = EXP(ls + LOG(off) - 1024) if off > 0 else 0
            LN[k] = (cs, ce, ry + o if up else ry - o, st, e_in, e_out)
        wr = [("fc", "ff")] if ibf is None else \
             ([("bf", "ff")] if HEIGHTS[ibf] > HEIGHTS[iff] else []) + ([("fc", "bc")] if HEIGHTS[ibc] < HEIGHTS[ifc] else [])
        Y = {}
        for c in range(c0, c1):
            for k, (cs, ce, y0, st, vb, va) in LN.items():
                if c < cs: Y[k] = vb
                elif c >= ce: Y[k] = va
                else: Y[k] = min(HIB, max(LOB, y0 if c == cs else Y[k] + st)); op("add")
            tp, bt = top[c], bot[c]
            if tp >= bt: continue
            ncols += 1
            for kh, kl in wr:                 # white spans: toggles at the first row and the row after
                ya, yb = max(tp, Y[kh]), min(bt, Y[kl])
                if yb > ya:
                    ra, rb = (ya + 127) >> 8, (yb + 127) >> 8
                    if rb > ra: tog[c][ra] ^= 1; tog[c][rb] ^= 1
            if ibf is None: nt = nbt = bt
            else:
                if HEIGHTS[ibc] < HEIGHTS[ifc]:
                    nt = max(tp, Y["bc"])
                    if HEIGHTS[ibc] <= eyh and tp <= Y["bc"] < bt: dots[c][Y["bc"] >> 8] = 1
                else:
                    nt = max(tp, Y["fc"])
                    if HEIGHTS[ibc] > HEIGHTS[ifc] and tp <= Y["fc"] < bt: dots[c][Y["fc"] >> 8] = 1
                if HEIGHTS[ibf] > HEIGHTS[iff]:
                    nbt = min(bt, Y["bf"])
                    if HEIGHTS[ibf] >= eyh and tp <= Y["bf"] < bt: dots[c][Y["bf"] >> 8] = 1
                else:
                    nbt = min(bt, Y["ff"])
                    if HEIGHTS[ibf] < HEIGHTS[iff] and tp <= Y["ff"] < bt: dots[c][Y["ff"] >> 8] = 1
            top[c], bot[c] = nt, nbt
            if nt >= nbt: open_cols -= 1
    img = np.zeros((H, W), bool)
    for c in range(W):
        run = 0
        for r in range(H):
            run ^= tog[c][r]
            img[r, c] = (not run) or dots[c][r]
    if stats is not None: stats.append((nitems, ncols))
    if out is not None: out.update(top=top, bot=bot, tog=tog, dots=dots, open=open_cols)
    return img


def pose(t):
    """The walk's camera as integers: px, pz, heading, eye height."""
    eye, R = D.camera(t)
    a = round(math.atan2(R[2][0], R[2][2]) / (2 * math.pi) * NA) % NA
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
    avg = lambda k: sum(s[2].get(k, 0) for s in st) / n
    print(f"differs from zonewalk.py (floats) by {np.mean(diff):.1f} pixels a frame (median {np.median(diff):.0f}, max {max(diff)} at {int(np.argmax(diff))})")
    print(f"items {np.mean([s[0] for s in st]):.1f}, item columns {np.mean([s[1] for s in st]):.0f} (max {max(s[1] for s in st)})")
    print(f"a frame: log {avg('log'):.0f}, exp {avg('exp'):.0f}, adds {avg('add'):.0f}, products {avg('mul'):.0f}, columns scanned {avg('scan'):.0f}")
    worst = max(range(n), key=lambda i: st[i][2].get('log', 0) + st[i][2].get('exp', 0))
    print(f"busiest frame {worst}: log {st[worst][2].get('log')}, exp {st[worst][2].get('exp')}, columns {st[worst][1]}")
    if len(sys.argv) > 1:
        tiles = []
        for i in range(0, D.NF, D.NF // 8):
            tiles.append(np.vstack([np.pad(np.where(x, 30, 215).astype(np.uint8), 2, constant_values=255) for x in (imgs[i], fl[i])]))
        sheet = np.hstack(tiles)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(sys.argv[1])
    if len(sys.argv) > 2:
        g = [Image.fromarray(np.where(m, 35, 215).astype(np.uint8)).resize((288, 192), Image.NEAREST) for m in imgs]
        g[0].save(sys.argv[2], save_all=True, append_images=g[1:], duration=200, loop=0)
