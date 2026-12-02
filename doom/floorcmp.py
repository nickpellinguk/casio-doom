#!/usr/bin/env python3
"""The two cheap hex-floor methods side by side, against the exact reference (floorv.py), with
operation counts priced at the measured NM-320 costs.

A  vector segments: per family a vanishing point X0; line m is x = X0 + k_m (y - HOR). Each
   edge segment's ends: depth z (stepped), row y = table(z), x = X0 + k_m (y - HOR); then a
   1-pixel line between the ends. No division per segment.
B  per-row pulse trains: on row y a family's crossings are x = X0 + (m - c0) S(y) with
   S(y) = Q (y - HOR); per crossing step x by S, the dash phase g by Gm (on when g mod 3 < 1,
   parity offset), and fill the line's run width |k_m|, testing the dash per pixel in long runs.
Cycle prices (measured): 16-bit add/sub ~50, compare+branch ~30, table lookup ~40,
16x8 multiply ~300, log-based divide or multiply ~850, plot (OR a bit into a byte) ~60.
"""
import math, os, sys
from PIL import Image
import floorv as V, runstrips as R, zones as Z

W, H, HOR, K = 95, 63, 31, 46
PLANE = math.tan(math.radians(66) / 2); FOCAL = W / 2 / PLANE; XC = (W - 1) / 2
SIZE, SIDE, DV = V.SIZE, V.SIDE, V.DV
FAR, NEAR = 3.0, 0.15
PRICE = dict(add=50, cmp=30, look=40, mul=300, div=850, plot=60)


class Count(dict):
    def __missing__(self, k): return 0
    def cycles(self): return sum(PRICE[k] * v for k, v in self.items())


def families(px, py, ang):
    f = (math.cos(ang), math.sin(ang)); rg = (-f[1], f[0])
    for r in range(3):
        th = r * math.pi / 3
        n = (math.cos(th), math.sin(th)); tau = (-math.sin(th), math.cos(th))
        nf, nr = n[0] * f[0] + n[1] * f[1], n[0] * rg[0] + n[1] * rg[1]
        tf, tr = tau[0] * f[0] + tau[1] * f[1], tau[0] * rg[0] + tau[1] * rg[1]
        if abs(tf) < 1e-4: tf = 1e-4 if tf >= 0 else -1e-4     # (native: from a clamped table)
        yield nf, nr, tf, tr, px * n[0] + py * n[1], px * tau[0] + py * tau[1]


def base(px, py, ang):
    if not hasattr(base, "L"):
        base.L = [Z.build_zone(z) for z in Z.ZONES]
        Z.STRADDLE[:] = [{f for f in l if Z.straddles(z, f)} for z, l in zip(Z.ZONES, base.L)]
    cols = Z.columns(px, py, ang, base.L)
    img = [[1] * W for _ in range(H)]; wb = [H] * W
    base.zw = [99.0] * W
    for x, c in enumerate(cols):
        if c is None: continue
        base.zw[x] = c[1]
        h = K / max(c[1], 1e-3); top = HOR + 0.5 - h / 2; t0, b0 = round(top), round(top + h)
        wb[x] = max(b0, HOR + 1)
        for y in (t0, b0 - 1):
            if 0 <= y < H: img[y][x] = 0
    return img, wb


def grey(img, wb):
    for y in range(HOR + 1, H):
        if K / (2 * (y - HOR)) > FAR:
            for x in range(W):
                if y >= wb[x]: img[y][x] = 0 if R.BAYER[y % 4][x % 4] < 2 else 1


def clipped_line(xa, ya, xb, yb, plot, n):
    """Clip to the floor rectangle, then a 1-pixel line; only on-screen pixels are counted."""
    ytop = HOR + K / (2 * FAR) - 0.5
    for _ in range(2):                                     # clip y, then x (each end in turn)
        for lo, hi, axis in ((ytop, H - 0.5, 1), (-0.5, W - 0.5, 0)):
            p, q = [xa, ya], [xb, yb]
            if p[axis] > q[axis]: p, q = q, p
            if q[axis] < lo or p[axis] > hi: return
            for pt, lim in ((p, lo), (q, hi)):
                if (pt is p and pt[axis] < lim) or (pt is q and pt[axis] > lim):
                    o = q if pt is p else p
                    t = (lim - pt[axis]) / (o[axis] - pt[axis]); n["mul"] += 1; n["add"] += 2
                    pt[1 - axis] += t * (o[1 - axis] - pt[1 - axis]); pt[axis] = lim
            (xa, ya), (xb, yb) = p, q
    n["cmp"] += 4
    V.line2d(xa, ya, xb, yb, plot)


def method_a(px, py, ang):
    """Ends projected through a 1/z table: x = XC + FOCAL c (1/z), y = HOR + K/2 (1/z)."""
    img, wb = base(px, py, ang); n = Count()
    def plot(x, y):
        n["plot"] += 1; n["add"] += 1; n["cmp"] += 1        # (Bresenham step included)
        if 0 <= x < W and HOR < y < H and y >= wb[x]: img[y][x] = 0
    def proj(c, z):
        n["look"] += 1; n["mul"] += 1; iz = 1 / z
        return XC + FOCAL * c * iz, HOR + K / 2 * iz
    for nf, nr, tf, tr, pn, pt in families(px, py, ang):
        n["div"] += 1                                         # 1/tf, per family
        for m in range(math.floor((pn - FAR) / DV) - 1, math.ceil((pn + FAR) / DV) + 2):
            n["add"] += 2; n["mul"] += 2                       # e; the line's t range in the depth window
            e = m * DV - pn
            ta_, tb_ = sorted(((NEAR - e * nf) / tf + pt, (FAR - e * nf) / tf + pt)) if abs(tf) > 1e-3 else \
                       ((pt - 3 * FAR, pt + 3 * FAR) if NEAR <= e * nf <= FAR else (0, -1))
            if ta_ > tb_: continue
            # cull the whole line against the screen sides: project its two ends
            def cz(t): return e * nr + (t - pt) * tr, e * nf + (t - pt) * tf
            (c1, z1), (c2, z2) = cz(ta_), cz(tb_)
            if max(z1, z2) < NEAR: continue
            z1, z2 = max(z1, NEAR), max(z2, NEAR)
            (x1, _), (x2, _) = proj(c1, z1), proj(c2, z2); n["cmp"] += 2
            if (x1 < 0 and x2 < 0) or (x1 >= W and x2 >= W): continue
            off = 0.5 if m & 1 else 2.0
            for jj in range(math.floor((ta_ / SIDE + off) / 3) - 1, math.ceil((tb_ / SIDE + off) / 3) + 1):
                n["add"] += 4; n["cmp"] += 2                   # c, z of both ends (stepped); range test
                ta, tb = (3 * jj - off) * SIDE, (3 * jj - off + 1) * SIDE
                (ca, za), (cb, zb) = cz(ta), cz(tb)
                if max(za, zb) < NEAR or min(za, zb) > FAR: continue
                def clipz(c0, z0, c1, z1, zz):
                    t = (zz - z0) / (z1 - z0); return c0 + t * (c1 - c0), zz
                for lim, low in ((NEAR, True), (FAR, False)):
                    if (za < lim) == low and za != lim: ca, za = clipz(ca, za, cb, zb, lim); n["mul"] += 1
                    if (zb < lim) == low and zb != lim: cb, zb = clipz(cb, zb, ca, za, lim); n["mul"] += 1
                (xa, ya), (xb, yb) = proj(ca, za), proj(cb, zb)
                n["cmp"] += 2                                  # both ends beyond their columns' walls: hidden
                zw = base.zw
                if za > zw[min(W - 1, max(0, round(xa)))] and zb > zw[min(W - 1, max(0, round(xb)))]: continue
                clipped_line(xa, ya, xb, yb, plot, n)
    grey(img, wb); return img, n


def method_b(px, py, ang):
    img, wb = base(px, py, ang); n = Count()
    fams = list(families(px, py, ang)); n["div"] += 2 * 3
    for y in range(HOR + 1, H):
        z = K / (2 * (y - HOR))
        if z > FAR: continue
        for nf, nr, tf, tr, pn, pt in fams:
            X0 = XC + FOCAL * tr / tf; cross = nr * tf - nf * tr
            c0 = pn / DV; Q = FOCAL * DV * cross * 2 / (tf * K); S = Q * (y - HOR)
            Gm = -DV * nf / (tf * SIDE)
            if abs(S) < 1e-9: continue
            n["look"] += 1; n["mul"] += 1; n["add"] += 4      # first crossing: 1/(y-HOR) table x constant
            mlo, mhi = sorted((c0 + (0 - X0) / S, c0 + (W - X0) / S))
            m = math.ceil(mlo)
            while m <= math.floor(mhi):
                n["add"] += 3; n["cmp"] += 2                   # x += S, g += Gm, width += Q; dash test
                x = X0 + (m - c0) * S
                e = m * DV - pn; g = (pt + (z - e * nf) / tf) / SIDE
                off = 0.5 if m & 1 else 2.0
                km = abs((m - c0) * Q)                          # run width this row
                if km <= 1:
                    if (g + off) % 3 < 1:
                        xi = round(x)
                        if 0 <= xi < W and y >= wb[xi]: img[y][xi] = 0
                        n["plot"] += 1
                else:                                           # long run: dash slope once, then stepped
                    n["div"] += 1
                    x0, x1 = x - km / 2, x + km / 2
                    for xi in range(max(0, math.ceil(x0 - 0.5)), min(W - 1, math.floor(x1 - 0.5)) + 1):
                        n["add"] += 1; n["cmp"] += 1
                        yy = HOR + (xi - X0) / ((m - c0) * Q)
                        zz = K / (2 * max(yy - HOR, 1e-3)); gg = (pt + (zz - e * nf) / tf) / SIDE
                        if (gg + off) % 3 < 1 and y >= wb[xi]: img[y][xi] = 0; n["plot"] += 1
                m += 1
    grey(img, wb); return img, n


def reference(px, py, ang):
    img, wb = base(px, py, ang); V.FAR = FAR
    V.floor_lines(px, py, ang, wb, img, far=FAR); grey(img, wb); return img


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    views = [(2.0, 3.5, 0.0), (3.5, 1.6, math.radians(20)), (8.5, 2.5, 0.0),
             (4.5, 6.5, -math.pi / 2), (5.0, 7.5, 0.0), (13.5, 3.5, math.pi), (6.0, 3.0, math.radians(37))]
    s, g = 3, 8
    sheet = Image.new("L", (3 * W * s + 2 * g, len(views) * (H * s + g)), 255)
    tot = {"A": [], "B": []}
    for i, v in enumerate(views):
        ref = reference(*v); a, na = method_a(*v); b, nb = method_b(*v)
        da = sum(a[y][x] != ref[y][x] for y in range(H) for x in range(W))
        db = sum(b[y][x] != ref[y][x] for y in range(H) for x in range(W))
        tot["A"].append(na.cycles()); tot["B"].append(nb.cycles())
        print(f"view {i}: A {na.cycles():7d} cycles, {da:3d} px off the reference   "
              f"B {nb.cycles():7d} cycles, {db:3d} px off")
        for c, img in enumerate((ref, a, b)):
            im = Image.new("L", (W, H)); im.putdata([0 if p else 200 for row in img for p in row])
            sheet.paste(im.resize((W * s, H * s), Image.NEAREST), (c * (W * s + g), i * (H * s + g)))
    sheet.save(os.path.join(out, "floorcmp.png"))
    for k, v in tot.items(): print(f"{k}: mean {sum(v) / len(v):.0f} cycles, max {max(v)}")
