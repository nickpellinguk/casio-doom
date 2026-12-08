#!/usr/bin/env python3
"""Integer model of the native zone renderer (walls). Every step is integer arithmetic the
NM-320 code reproduces exactly: fixed point, base-2 log/antilog tables, no multiplies at run
time except four 16x8 products per frame.

Units: position px, py in 1/256 cell; angle 0..255; SIN64 = round(64 sin).
Camera coordinates of a grid corner (ex, ey): c (right) and z (forward), in 1/256 cell x 64,
24-bit, from per-frame tables built with additions only. Logs are 8.8 fixed log2 of 16-bit
values. Screen positions X16 are in 1/16 pixel; wall heights h88 in 1/256 pixel.
The player keeps >= 0.25 cells from walls, so the near plane (0.18 cell) never cuts a visible
part of a wall and heights stay below 256 pixels.
"""
import math, os, sys
import runstrips as R, zones as Z

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frak"))


def lcd_bits(v):                                # bit k = row k  ->  LCD byte (as frak/fengine.py)
    out = 0
    for w in range(8):
        if v >> w & 1: out |= (0x8 >> (w % 4)) << (4 * (w // 4))
    return out

W, H, HOR, K = 95, 63, 31, 46
PLANE = math.tan(math.radians(66) / 2)
NEAR = 184                                  # 0.18 cell, in 1/1024 cell
SIN64 = [round(64 * math.sin(2 * math.pi * a / 256)) for a in range(256)]
LOGM = [min(255, round(256 * math.log2(1 + m / 256))) for m in range(256)]
EXPM = [round(256 * 2 ** (f / 256)) for f in range(256)]             # 256..511
LS = round(256 * math.log2(16 * 47.5 / PLANE))                        # screen scale
LK = round(256 * math.log2(K * 65536 * 4))                            # h88 = K * 65536 * 4 / z
LM = round(256 * math.log2(2 * PLANE))                                # side clip: |c| <= 2 PLANE z
L075, L125, L175 = (round(256 * math.log2(v)) for v in (0.75, 1.25, 1.75))
GREY_BELOW = 10
NH, N0 = 128 - GREY_BELOW, 64 - GREY_BELOW            # table heights (116 at 12); those below 64

# strips: flips (texel rows), the unique t values, rows per (t, h)
STRIPS = R.STRIPS
TV = sorted({t for s in STRIPS for t in s})
ROWS = [[(lambda y: 0 if y < 0 else (255 if y >= H else y))(math.floor(HOR + 0.5 + (t - 16) * h / 32 + 0.5))
         for h in range(256)] for t in TV]
T0, T32 = TV.index(0), TV.index(32)
RUNS = {}                                   # (w, side) -> [(first texel, strip id)]
for key, seq in R.VARIANTS.items():
    RUNS[key] = [(k, s) for k, s in enumerate(seq) if k == 0 or seq[k - 1] != s]
MASKFROM = [lcd_bits((0xFF << r) & 0xFF) for r in range(8)]          # rows r..7 of a byte
GREYB = [lcd_bits(sum(R.GREY[y % 4][x] << y for y in range(8))) for x in range(4)]


def ilog(v):                                # 8.8 log2 of 1..65535
    v = max(1, min(0xFFFF, v)); n = v.bit_length() - 1
    return n * 256 + LOGM[((v << (15 - n)) >> 7) & 0xFF]


def iexp(L):                                # 2^(L/256), clamped to 16 bits
    if L < 0: return 0
    i, f = L >> 8, L & 255; v = EXPM[f]
    v = v << (i - 8) if i >= 8 else v >> (8 - i)
    return min(v, 0xFFFF)


def sgnexp(neg, L): return -iexp(L) if neg else iexp(L)


def trig(ang):
    s, c = SIN64[ang & 255], SIN64[(ang + 64) & 255]
    return (-s, c), (c, s)                  # right, forward


def frame_tables(px, py, ang):
    """Per frame: CX[e] + CY[e'] = c, ZX[e] + ZY[e'] = z for corner (e, e'): 4 products, then adds."""
    (r0, r1), (f0, f1) = trig(ang)
    tabs = []
    for p, k in ((px, r0), (py, r1), (px, f0), (py, f1)):
        v = -p * k; t = []
        for e in range(17): t.append(v); v += 256 * k
        tabs.append(t)
    return tabs


def corner(tabs, ex, ey):
    CX, CY, ZX, ZY = tabs
    return (CX[ex] + CY[ey]) >> 4, (ZX[ex] + ZY[ey]) >> 4           # 1/1024 cell


def project(c, z):                          # X16 (1/16 pixel), z >= NEAR
    v = iexp(ilog(abs(c)) - ilog(z) + LS); v = min(v, 4000)
    return 752 - v if c < 0 else 752 + v


def height(z): return iexp(LK - ilog(z))   # h88


def face_info(f):
    """Corners in u order, and the reveal geometry (normal axis, panel centre)."""
    (x0, y0), (x1, y1) = Z.face_ends(f); k = f[2]
    a, b = ((x0, y0), (x1, y1)) if k in "WS" else ((x1, y1), (x0, y0))
    return a, b


def reveal(f, px, py):
    mx, my, k = f
    (x0, y0), _ = Z.face_ends(f)
    if k in "WE":
        across = abs(x0 * 256 - px); along = (my * 256 + 128 - py) * (1 if k == "W" else -1)
    else:
        across = abs(y0 * 256 - py); along = (mx * 256 + 128 - px) * (1 if k == "S" else -1)
    D = ilog(abs(along)) - ilog(across)
    w = 1 + (D >= L075) + (D >= L125) + (D >= L175)
    return w, (1 if along > 0 else -1)


def frame(px, py, ang, lists, straddle):
    tabs = frame_tables(px, py, ang)
    cols = [None] * W; left = [(0, W)]; nproj = 0
    zi = Z.ZONES.index(next(z for z in Z.ZONES if z[0] <= px >> 8 <= z[2] and z[1] <= py >> 8 <= z[3]))
    for f in lists[zi]:
        if not left: break
        if f in straddle[zi] and not Z.front(f, px / 256, py / 256): continue
        a, b = face_info(f)
        ca, za = corner(tabs, *a); cb, zb = corner(tabs, *b)
        if za < NEAR and zb < NEAR: continue
        clipped = za < NEAR or zb < NEAR
        def clip(c0, z0, c1, z1):            # move (c0, z0) to the near plane
            dc = c1 - c0
            return c0 + sgnexp(dc < 0, ilog(abs(dc)) + ilog(NEAR - z0) - ilog(z1 - z0)), NEAR
        pa = clip(ca, za, cb, zb) if za < NEAR else (ca, za)
        pb = clip(cb, zb, ca, za) if zb < NEAR else (cb, zb)
        # side clip against |c| = m z (twice the field of view), so every projection stays in range
        def sclip(p0, p1, sg):
            def sv(p): return sg * p[0] - iexp(ilog(p[1]) + LM)       # > 0: outside
            s0, s1 = sv(p0), sv(p1)
            if s0 <= 0: return p0
            Lt = ilog(s0) - ilog(s0 - s1)
            dc, dz = p1[0] - p0[0], p1[1] - p0[1]
            return (p0[0] + sgnexp(dc < 0, ilog(abs(dc)) + Lt), p0[1] + sgnexp(dz < 0, ilog(abs(dz)) + Lt))
        out = False
        for sg in (1, -1):
            s0 = sg * pa[0] - iexp(ilog(pa[1]) + LM); s1 = sg * pb[0] - iexp(ilog(pb[1]) + LM)
            if s0 > 0 and s1 > 0: out = True; break
            if s0 > 0 or s1 > 0:
                clipped = True
                pa, pb = sclip(pa, pb, sg), sclip(pb, pa, sg)
        if out: continue
        Xa, Xb = project(*pa), project(*pb); nproj += 1
        lo, hi = min(Xa, Xb), max(Xa, Xb)
        xa = max(0, -((-lo) // 16)); xb = min(W, -((-hi) // 16))
        if xa >= xb: continue
        # strip boundaries in screen space (piecewise linear through the projected midpoint)
        w, side = reveal(f, px, py); runs = RUNS[(w, side)]
        if clipped:
            def bx(k):
                c = ca + (((cb - ca) * k) >> 4); z = za + (((zb - za) * k) >> 4)
                return project(c, max(z, NEAR))
        else:
            Xm = project((ca + cb) >> 1, (za + zb) >> 1)
            def bx(k): return Xa + (((Xm - Xa) * k) >> 3) if k <= 8 else Xm + (((Xb - Xm) * (k - 8)) >> 3)
        bounds = [bx(k) for k, _ in runs] + [Xb]
        # heights: h88 at the two ends, stepped per column
        ha, hb = height(pa[1]), height(pb[1])
        if Xb < Xa: (Xa_, ha_, Xb_, hb_) = (Xb, hb, Xa, ha)
        else: (Xa_, ha_, Xb_, hb_) = (Xa, ha, Xb, hb)
        dh, dX = hb_ - ha_, Xb_ - Xa_
        Ld = ilog(abs(dh)) - ilog(dX) if dh else None
        step = sgnexp(dh < 0, Ld + 4 * 256) if dh else 0             # per column (16/16 px)
        h0 = ha_ + (sgnexp(dh < 0, Ld + ilog(xa * 16 - Xa_)) if dh and xa * 16 > Xa_ else 0)
        nl = []
        for (l, r) in left:
            a_, b_ = max(l, xa), min(r, xb)
            if a_ < b_:
                h = h0 + step * (a_ - xa)
                for x in range(a_, b_):
                    X = x * 16; s = runs[0][1]
                    for i, (k, sid) in enumerate(runs):
                        lo_, hi_ = sorted((bounds[i], bounds[i + 1]))
                        if lo_ <= X < hi_: s = sid; break
                    cols[x] = (f, max(0, min(0xFFFF, h)), s)
                    h += step
                if l < a_: nl.append((l, a_))
                if b_ < r: nl.append((b_, r))
            else: nl.append((l, r))
        left = nl
    return cols, nproj


def column_bytes(c, x):
    """The 8 LCD bytes of one column (black above and below the wall)."""
    if c is None: return [0xFF] * 8
    _, h88, sid = c; h = h88 >> 8
    if h < GREY_BELOW:
        flips = [ROWS[T0][h], ROWS[T32][h]]; start = 0
    else:
        flips = [ROWS[TV.index(t)][h] for t in STRIPS[sid]]; start = 1
    out, colour, fi = [], start, 0
    for b in range(8):
        v = 0xFF if colour else 0
        while fi < len(flips) and flips[fi] != 255 and flips[fi] >> 3 == b:
            v ^= MASKFROM[flips[fi] & 7]; colour ^= 1; fi += 1
        out.append(v)
    if h < GREY_BELOW: out = [~(v & GREYB[x & 3]) & 0xFF for v in out]
    return out


def to_image(cols):
    img = [[0] * W for _ in range(H)]
    inv = {lcd_bits(1 << r): r for r in range(8)}
    for x, c in enumerate(cols):
        for b, v in enumerate(column_bytes(c, x)):
            for bit, r in inv.items():
                if 8 * b + r < H: img[8 * b + r][x] = 1 if v & bit else 0
    return img


if __name__ == "__main__":
    import random
    from PIL import Image
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    lists = [Z.build_zone(z) for z in Z.ZONES]
    straddle = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    Z.STRADDLE[:] = straddle
    rng = random.Random(2); same = tot = 0; hdiff = []
    for _ in range(400):
        p = Z.open_point(rng, 0.25); ang = rng.randrange(256)
        px, py = round(p[0] * 256), round(p[1] * 256)
        ci, _ = frame(px, py, ang, lists, straddle)
        cf = Z.columns(px / 256, py / 256, ang * 2 * math.pi / 256, lists)
        for x in range(W):
            tot += 1
            if ci[x] and cf[x] and ci[x][0] == cf[x][0]:
                same += 1; hdiff.append(abs(ci[x][1] / 256 - K / cf[x][1]))
    print(f"integer vs float: {same}/{tot} columns on the same face; height error mean "
          f"{sum(hdiff) / len(hdiff):.3f} px, max {max(hdiff):.2f} px")
    views = [(2.0, 3.5, 0), (3.5, 1.6, 14), (8.5, 2.5, 0), (4.5, 6.5, 192), (5.0, 7.5, 0), (13.5, 3.5, 128)]
    s, g = 3, 8
    sheet = Image.new("L", (3 * W * s + 2 * g, 2 * H * s + g), 255)
    for i, (x, y, a) in enumerate(views):
        cols, n = frame(round(x * 256), round(y * 256), a, lists, straddle)
        img = to_image(cols)
        im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
        sheet.paste(im.resize((W * s, H * s), Image.NEAREST), ((i % 3) * (W * s + g), (i // 3) * (H * s + g)))
    sheet.save(os.path.join(out, "zfix.png"))
    print("tables: ROWS", len(TV), "x 256 =", len(TV) * 256, "bytes; strips", len(STRIPS), "; variants", len(RUNS))


# ---------------------------------------------------------------- the native mode
# Each face's 16-texel panel: a seam (u 0-1), a lit edge (u 2, 14-15), the interior, and the
# recess's side walls (shadow): both ends straight on, else only the far end's, wider when oblique.
# The texel boundaries k = 2, 4, k2, k3, 14 are projected exactly (unclipped corners, NEAR-safe), turned
# into columns, and walked in screen order. This is exactly what native.py computes.
SEAM, EDGE, PLAIN, REV = 0, 1, 2, 3
assert [R.STRIPS[i] for i in range(4)] == [[0, 32], [0, 2, 30, 32], [0, 2, 4, 7, 30, 32], [0, 2, 4, 28, 30, 32]]
NEVER_A, ALWAYS_A = 95, 0                    # (column of a boundary off the a-to-b order, a to the left)


def reveal_int(f, px, py):
    """n (0..3): how oblique the view is (|along| against 0.75, 1.25, 1.75 x across), and the far side."""
    mx, my, k = f
    (x0, y0), _ = Z.face_ends(f)
    if k in "WE": c = abs(x0 * 256 - px); along = (my * 256 + 128 - py) * (1 if k == "W" else -1)
    else: c = abs(y0 * 256 - py); along = (mx * 256 + 128 - px) * (1 if k == "S" else -1)
    A, q = abs(along), c >> 2
    n = (A >= (c >> 1) + q) + (A >= c + q) + (A >= 2 * c - q)
    return n, (1 if along > 0 else -1)


def strip_runs(n, side):
    """Texel boundaries [2, 4, k2, k3, 14] and the strips r0..r5 between them (u order). Straight on
    (n = 0): a 1-texel recess side at both ends. Oblique: only the far end's, n + 1 texels wide; the
    near end is interior (k2 = k3: the run between is empty)."""
    if n == 0: return [2, 4, 5, 13, 14], [SEAM, EDGE, REV, PLAIN, REV, EDGE]
    w = n + 1
    if side < 0: return [2, 4, 4 + w, 4 + w, 14], [SEAM, EDGE, REV, PLAIN, PLAIN, EDGE]
    return [2, 4, 14 - w, 14 - w, 14], [SEAM, EDGE, PLAIN, PLAIN, REV, EDGE]


def bproject(c, z):                          # project(), clamped to 4000
    v = min(iexp(ilog(abs(c)) - ilog(z) + LS), 4000)
    return 752 - v if c < 0 else 752 + v


def strip_list(f, px, py, ca, za, cb, zb, rightward):
    """The first strip and [(column, strip)] changes in screen (x increasing) order."""
    ks, r = strip_runs(*reveal_int(f, px, py))
    dc, dz = cb - ca, zb - za; cols = []
    for k in ks:
        ck, zk = ca + ((dc * k) >> 4), za + ((dz * k) >> 4)
        if zk < NEAR: col = 0 if (za < NEAR) == rightward else 95
        else: col = max(0, min(95, (bproject(ck, zk) + 15) >> 4))
        cols.append(col)
    if rightward: return r[0], [(cols[j], r[j + 1]) for j in range(5)]
    return r[5], [(cols[j], r[j]) for j in (4, 3, 2, 1, 0)]


STEP_FRAC = 1024                             # step per column = dh * 16 / dX


def face_list_entries(lists, straddle):
    return [[(f, f in straddle[z]) for f in l] for z, l in enumerate(lists)]


def frame_simple(px, py, ang, entries):
    tabs = frame_tables(px, py, ang)
    cov = [0] * W; cols = [None] * W; remaining = W
    zi = next(i for i, z in enumerate(Z.ZONES) if z[0] <= px >> 8 <= z[2] and z[1] <= py >> 8 <= z[3])
    for f, strad in entries[zi]:
        if remaining == 0: break
        if strad and not front_int(f, px, py): continue
        a, b = face_info(f)
        c0, z0 = corner(tabs, *a); c1, z1 = corner(tabs, *b)
        if z0 < NEAR and z1 < NEAR: continue
        orig = (c0, z0, c1, z1)
        clipa = z0 < NEAR
        if z0 < NEAR: c0, z0 = nclip(c0, z0, c1, z1)
        elif z1 < NEAR: c1, z1 = nclip(c1, z1, c0, z0)
        out = False
        for sg in (1, -1):
            s0 = sg * c0 - iexp(ilog(z0) + LM); s1 = sg * c1 - iexp(ilog(z1) + LM)
            if s0 > 0 and s1 > 0: out = True; break
            if s0 > 0: c0, z0 = sclip_int(c0, z0, c1, z1, s0, s1); clipa = True
            elif s1 > 0: c1, z1 = sclip_int(c1, z1, c0, z0, s1, s0)
        if out: continue
        Xa, Xb = project(c0, z0), project(c1, z1)
        if Xa == Xb: continue
        if Xa < Xb: X0, Z0, X1, Z1 = Xa, z0, Xb, z1
        else: X0, Z0, X1, Z1 = Xb, z1, Xa, z0
        xa = max(0, (X0 + 15) >> 4); xb = min(W, (X1 + 15) >> 4)
        if xa >= xb: continue
        if all(cov[x] for x in range(xa, xb)): continue
        h0, h1 = height(Z0), height(Z1)
        dh, dX = h1 - h0, X1 - X0
        if dh:
            Ld = ilog(abs(dh)) - ilog(dX)
            step = sgnexp(dh < 0, Ld + STEP_FRAC)
            h = h0 + (sgnexp(dh < 0, Ld + ilog(xa * 16 - X0)) if xa * 16 > X0 else 0)
        else: step, h = 0, h0
        if h0 >> 8 < GREY_BELOW and h1 >> 8 < GREY_BELOW: cur, chg = PLAIN, []      # all grey
        else: cur, chg = strip_list(f, px, py, *orig, Xa < Xb)
        for x in range(xa, xb):
            while chg and chg[0][0] <= x: cur = chg.pop(0)[1]
            if not cov[x]:
                cols[x] = (f, h & 0xFFFF, cur); cov[x] = 1; remaining -= 1
            h += step
    return cols


def front_int(f, px, py):
    (x0, y0), _ = Z.face_ends(f); k = f[2]
    return {"W": px < x0 * 256, "E": px > x0 * 256, "N": py < y0 * 256, "S": py > y0 * 256}[k]


def nclip(c0, z0, c1, z1):
    dc = c1 - c0
    return c0 + sgnexp(dc < 0, ilog(abs(dc)) + ilog(NEAR - z0) - ilog(z1 - z0)), NEAR


def sclip_int(c0, z0, c1, z1, s0, s1):
    Lt = ilog(s0) - ilog(s0 - s1); dc, dz = c1 - c0, z1 - z0
    return c0 + sgnexp(dc < 0, ilog(abs(dc)) + Lt), z0 + sgnexp(dz < 0, ilog(abs(dz)) + Lt)


# ---------------------------------------------------------------- pre-built column bytes
# 8 planes (one per band) of 256 bytes: [SEAM NH heights][PLAIN NH heights][grey solid GREY_BELOW]
def hidx(h):
    if h < GREY_BELOW: return 2 * NH + h
    if h < 64: return h - GREY_BELOW
    if h < 128: return N0 + (h - 64) // 2
    return N0 + 32 + (h - 128) // 4


def hrep(i):                                  # the height a table entry is drawn at
    if i < N0: return i + GREY_BELOW
    if i < N0 + 32: return 64 + 2 * (i - N0)
    return 128 + 4 * (i - N0 - 32)


SIDBASE = {SEAM: 0, PLAIN: NH}


def raw_column(sid, h, grey):
    if grey: flips = [ROWS[T0][h], ROWS[T32][h]]; start = 0
    else: flips = [ROWS[TV.index(t)][h] for t in STRIPS[sid]]; start = 1
    out, colour, fi = [], start, 0
    for b in range(8):
        v = 0xFF if colour else 0
        while fi < len(flips) and flips[fi] != 255 and flips[fi] >> 3 == b:
            v ^= MASKFROM[flips[fi] & 7]; colour ^= 1; fi += 1
        out.append(v)
    return out


def planes():
    P = [bytearray(256) for _ in range(8)]
    for sid, base in SIDBASE.items():
        for i in range(NH):
            for b, v in enumerate(raw_column(sid, hrep(i), False)): P[b][base + i] = v
    for h in range(GREY_BELOW):
        for b, v in enumerate(raw_column(0, h, True)): P[b][2 * NH + h] = v
    return [bytes(p) for p in P]


_PL = None
def column_bytes(c, x):
    global _PL
    if _PL is None: _PL = planes()
    if c is None: return [0xFF] * 8
    _, h88, sid = c; h = h88 >> 8
    k = hidx(h) + (0 if h < GREY_BELOW else SIDBASE[sid])
    out = [_PL[b][k] for b in range(8)]
    if h < GREY_BELOW: out = [~(v & GREYB[x & 3]) & 0xFF for v in out]
    return out


# ---------------------------------------------------------------- ceiling: horizontal lines, B B B W
def ceil_pixel(y): return 0 if y % 4 == 3 else 1


def with_ceiling(col8, top):
    """Column bytes with rows above `top` replaced by the ceiling lines."""
    inv = {lcd_bits(1 << r): r for r in range(8)}; out = []
    for b, v in enumerate(col8):
        for bit, r in inv.items():
            y = 8 * b + r
            if y < top: v = (v | bit) if ceil_pixel(y) else (v & ~bit & 0xFF)
        out.append(v)
    return out


def top_of(h): return ROWS[T0][h]


EMPTY_COL = with_ceiling([0xFF] * 8, HOR + 1)


def planes():
    P = [bytearray(256) for _ in range(8)]
    for sid, base in SIDBASE.items():
        for i in range(NH):
            col = with_ceiling(raw_column(sid, hrep(i), False), top_of(hrep(i)))
            for b, v in enumerate(col): P[b][base + i] = v
    for h in range(GREY_BELOW):
        for b, v in enumerate(raw_column(0, h, True)): P[b][2 * NH + h] = v
    for b in range(8): P[b][255] = EMPTY_COL[b]
    return [bytes(p) for p in P]


def strip_column(sid, i):                     # the finished column of strip sid at height index i
    return with_ceiling(raw_column(sid, hrep(i), False), top_of(hrep(i)))


_PL = None
def column_bytes(c, x):
    global _PL
    if _PL is None: _PL = planes()
    if c is None: return list(EMPTY_COL)
    _, h88, sid = c; h = h88 >> 8
    if h >= GREY_BELOW: return strip_column(sid, hidx(h))
    out = [_PL[b][hidx(h)] for b in range(8)]
    if h < GREY_BELOW: out = with_ceiling([~(v & GREYB[x & 3]) & 0xFF for v in out], top_of(h))
    return out
