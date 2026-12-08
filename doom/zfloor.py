#!/usr/bin/env python3
"""Integer model of the native run-length floor (mirrors native code exactly).

Pose: px, py in 1/256 cell, view k = 0..11 (k x 30 degrees; walls use angle byte AK[k]).
Per frame: pf, pr = the position along / across the view in lattice periods (8.8), from two
16x16 products with per-view constants. Per floor row y (39..62, depth <= 3 cells), tables give
the depth phase offset, the across offset at column 0, and pixels per period S (x4).
Crossings (offline, per canonical direction and 64 phases): u (1/256 period), family r, dash
phase g (period 64, lit while g & 63 < 21). x = j S + (u - f0) S (one 8x8 product, quarter
pixels). Shallow crossings: run width w = |x - X0_r| / (y - HOR) (8x8 product with a per-row
reciprocal), dash clipped per pixel with step GW_r(y) / w (reciprocal table, 8x8 product).
At 0 degrees the family along the rows: lines at depth phases 32 m inside the row band, each
lit for a third of every period. Far rows (32..38): a sparse grey where no wall.
"""
import math, os, sys
import floorrl as F, zfix as M, zones as Z, runstrips as R

W, H, HOR, K = 95, 63, 31, 46
PLANE = math.tan(math.radians(66) / 2)
SIZE, SIDE = F.SIZE, F.SIDE
PH = 32; Y0 = 39                                   # first floor row drawn with lines
ROWS_ = list(range(Y0, H))
AK = [round(k * 256 / 12) % 256 for k in range(12)]


def depth(y): return K / (2 * (y - HOR))


def view_consts(k):
    cd = k % 2; Lf, Ll = F.DIRS[cd]; th = math.radians(30 * k)
    return cd, [round(v * 4096) for v in (math.cos(th) / Lf, math.sin(th) / Lf, -math.sin(th) / Ll, math.cos(th) / Ll)]


def row_tables(cd):
    Lf, Ll = F.DIRS[cd]; s0 = (1 / W - 1) * PLANE; T = {}
    for y in ROWS_:
        d = depth(y); dn, df = depth(y + 0.5), depth(y - 0.5)
        T[y] = dict(DR=round(d / Lf * 256) & 0xFFFF, U0=round(d * s0 / Ll * 256) & 0xFFFF,
                    S=min(255, round(Ll * W / (2 * d * PLANE) * 4)), RY=round(256 / (y - HOR)),
                    BN=round(dn / Lf * 64), BF=round(df / Lf * 64))
    return T


def tables():
    F.PH = PH; B = F.build(); X = {}
    for cd in (0, 1):
        fwd, rgt = F.axes(cd); Lf, Ll = F.DIRS[cd]
        ph = []
        for p in range(PH):
            ph.append(sorted((min(255, round(u * 256)), r, int(g * 64 / 3) & 63) for u, r, g in B[cd][p][0]))
        X0 = []; GW = []
        for r in range(3):
            v = F.vanish(cd, r)
            X0.append(None if v is None else max(-30000, min(30000, round(v * 4))))
            n, tau = F.fam(r); tf = tau[0] * fwd[0] + tau[1] * fwd[1]
            GW.append({y: (0 if abs(tf) < 1e-9 else round(K / (2 * (y - HOR) ** 2 * SIDE * abs(tf)) * 64 / 3 * 16))
                       for y in ROWS_})                       # dash change across a run, x16
            GW[-1]["s"] = 1 if tf > 0 else -1
        X[cd] = dict(ph=ph, rows=row_tables(cd), X0=X0, GW=GW)
    return X


TAB = None
RECIP4 = [0] + [min(255, round(1024 / w)) for w in range(1, 256)]
GREYROW = ([[1 if R.BAYER[y % 4][x % 4] >= 2 else 0 for x in range(4)] for y in range(4)] if os.environ.get("HATCH") == "1"
           else [[1] * 4 for _ in range(4)])                     # far rows under walls: black (HATCH=1: the old grey)


def wall_bottom(c):
    if c is None: return H
    h = c[1] >> 8
    hr = h if h < M.GREY_BELOW else M.hrep(M.hidx(h))
    return min(H, max(HOR + 1, math.floor(HOR + 1 + hr / 2)))


def floor(img, cols, px, py, k, stats=None):
    global TAB
    if TAB is None: TAB = tables()
    cd, (ca, cb, cr_, cs) = view_consts(k); T = TAB[cd]
    pf = ((px * ca + py * cb) >> 12) & 0xFFFF
    pr = ((px * cr_ + py * cs) >> 12) & 0xFFFF
    wb = [wall_bottom(c) for c in cols]
    st = stats if stats is not None else {}
    def plot(x, y):
        if 0 <= x < W and y >= wb[x]: img[y][x] = 0
    for y in range(HOR + 1, Y0):                          # far: black under walls (HATCH=1: sparse grey)
        for x in range(W):
            if y >= wb[x]: img[y][x] = GREYROW[y % 4][x % 4]
    for y in ROWS_:
        rt = T["rows"][y]; S = rt["S"]
        ph = (((pf + rt["DR"]) & 0xFF) >> 3)
        u0 = (pr + rt["U0"]) & 0xFFFF; f0 = u0 & 0xFF
        cr = T["ph"][ph]
        if cr:
            i = next((j for j, c in enumerate(cr) if c[0] >= f0), len(cr)); jS = 0
            while True:
                if i == len(cr): i = 0; jS += S
                u, r, g = cr[i]
                rel = u - f0 + (256 if u < f0 else 0)          # position past f0 (wraps a period)
                x4 = jS + (rel * S >> 8) - (S if u < f0 else 0)
                if x4 > 4 * W - 2: break
                st["cross"] = st.get("cross", 0) + 1
                X0 = T["X0"][r]
                dx = abs(x4 - X0); dx = min(dx, 1020)
                w4 = (min(255, dx >> 2) * rt["RY"]) >> 6       # quarter pixels
                xc = (x4 + 2) >> 2
                if w4 <= 4:
                    if g < 21: plot(xc, y)
                else:
                    st["runs"] = st.get("runs", 0) + 1
                    step = (T["GW"][r][y] * RECIP4[min(255, w4)]) >> 8   # dash change per pixel (x64 g/16)
                    if T["GW"][r]["s"] * (1 if x4 > X0 else -1) > 0: step = -step
                    xs, xe = (x4 - w4 // 2 + 2) >> 2, (x4 + w4 // 2 + 2) >> 2
                    gg = g * 64 - step * (xc - xs)                # (g in 1/64 units)
                    for xx in range(xs, xe + 1):
                        if (gg >> 6) & 63 < 21: plot(xx, y)
                        gg += step
                i += 1
        if cd == 0:                                            # edges along the rows
            P64 = pf >> 2
            q0, q1 = P64 + rt["BN"], P64 + rt["BF"]
            for q in range((q0 + 31) // 32 * 32, q1 + 1, 32):
                m = q // 32; a = 213 if m & 1 else 85            # lit third starts (1/256 period)
                rel = (a - f0) & 0xFF; x4 = (rel * S) >> 8
                x4 -= S                                       # (start a period early)
                while x4 <= 4 * W:
                    xs, xe = (x4 + 2) >> 2, (x4 + S // 3 + 2) >> 2
                    for xx in range(max(0, xs), min(W - 1, xe) + 1): plot(xx, y)
                    st["runs"] = st.get("runs", 0) + 1
                    x4 += S
    return img


def frame(px, py, k, entries):
    cols = M.frame_simple(px, py, AK[k], entries)
    img = M.to_image(cols)
    floor(img, cols, px, py, k)
    return img


if __name__ == "__main__":
    from PIL import Image
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    lists = [Z.build_zone(z) for z in Z.ZONES]
    st = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, lists)]
    E = M.face_list_entries(lists, st)
    views = [(2.0, 3.5, 0), (3.5, 1.6, 1), (8.5, 2.5, 0), (4.5, 6.5, 9), (5.0, 7.5, 0), (13.5, 3.5, 6), (6.0, 3.0, 1)]
    s, g = 3, 8
    sheet = Image.new("L", (3 * W * s + 2 * g, 3 * (H * s + g)), 255)
    for i, (x, y, k) in enumerate(views[:6]):
        img = frame(round(x * 256), round(y * 256), k, E)
        im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
        sheet.paste(im.resize((W * s, H * s), Image.NEAREST), ((i % 3) * (W * s + g), (i // 3) * (H * s + g)))
    sheet.save(os.path.join(out, "zfloor.png"))
    print("crossing entries", sum(len(p) for cd in TAB.values() for p in cd["ph"]))
