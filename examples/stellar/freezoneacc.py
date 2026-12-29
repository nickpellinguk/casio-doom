#!/usr/bin/env python3
"""How many bits does each stage of the zone renderer need? freezonenative.py's byte model with every
stage's precision as a knob, scored against freezoneint.py's exact model (pixels differing per frame).

Knobs (defaults: what the native code carries now):
  sb   sin/cos table bits (signed; 8 = SIN >> 7, the byte table)
  cz   low bits dropped from c, z (1/16 unit: 0 keeps 1/16, 4 keeps whole units)
  lm   LOG input mantissa bits (LOGM's index: 8)
  lf   LOG fraction bits (8.8: 8)
  em   EXP mantissa bits (EXPM: 8, i.e. 256..511)
  xq   low bits dropped from X (1/16 pixel: 0; 4 = whole pixels)
  yq   low bits dropped from Y (1/16 pixel; the native code keeps quarter pixels: 2)
  hq   low bits dropped from E - 16 h (1/16 unit)
  hs   heights rounded to multiples of hs units (0: as the level has them)
  es   the eye rounded to multiples of es units (0: exact, 1/16 unit)
  sr   1: the sin table rounded (0: truncated, SIN >> n)
  ef   None: each column's y exactly (as the native Bresenham); n: a fixed-point slope with n fraction bits
       by one LOG/EXP divide, added per column from the exact y at the first column

    python3 examples/stellar/freezoneacc.py          # one knob at a time, from the native defaults
"""
import os, sys, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import freezone as FZ, freezoneint as FI

W, H, NEAR = FI.W, FI.H, FI.NEAR
DEF = dict(sb=8, cz=0, lm=8, lf=8, em=8, xq=0, yq=2, hq=0, sr=1, ef=None, hs=0, es=0)


def make(k):
    sh = 15 - k["sb"]                                         # SIN (14 bits + sign) >> sh
    rnd = (1 << sh >> 1) if k["sr"] else 0
    SIN = [max(-(1 << (k["sb"] - 1)), min((1 << (k["sb"] - 1)) - 1, (FI.SIN[i] + rnd) >> sh)) for i in range(FI.NA)]
    lm, lf, em = k["lm"], k["lf"], k["em"]
    LOGM = [min((1 << lf) - 1, round((1 << lf) * math.log2(1 + m / (1 << lm)))) for m in range(1 << lm)]
    EXPM = [round((1 << em) * 2 ** (f / (1 << lf))) for f in range(1 << lf)]
    LFOC = round((1 << lf) * math.log2(960))

    def log(x):
        if x <= 0: return 0
        e = x.bit_length() - 1
        m = ((x << lm) >> e) & ((1 << lm) - 1)                # the mantissa's top lm bits under the leading 1
        return (e << lf) | LOGM[m]

    def exp(v):
        if v < 0: return 0
        i, f = v >> lf, v & ((1 << lf) - 1)
        return min(0xFFFF, (EXPM[f] << i) >> em)

    def fdiv(val, z):                                         # FOC val / z, by LOG/EXP
        if val == 0 or z <= 0: return 0
        mag = exp(log(abs(val)) + LFOC - log(z))
        return mag if val > 0 else -mag

    def mdiv(val, mul, den):                                  # val mul / den, by LOG/EXP
        if val == 0: return 0
        mag = exp(log(abs(val)) + log(mul) - log(den))
        return mag if val > 0 else -mag
    return SIN, fdiv, mdiv, sh


def render(k, fmt, zb, offs, z0, px, py, a, E):
    SIN, fdiv, mdiv, sh = make(k)
    sb, verts, hts = fmt["sb"], fmt["verts"], fmt["hts"]
    if k["hs"]: hts = [round(h / k["hs"]) * k["hs"] for h in hts]
    if k["es"]: E = round(E / (16 * k["es"])) * 16 * k["es"]
    sn, cs = SIN[a % FI.NA], SIN[(a + FI.NA // 4) % FI.NA]
    cz, xq, yq, hq = k["cz"], k["xq"], k["yq"], k["hq"]
    q = lambda v, b: (v >> b) << b
    img = np.zeros((H, W), bool); lastrun = [None] * W; span = [(0, 0)] * W; CR = []; vc = {}

    def vert(i):
        if i not in vc:
            vx, vy = verts[i]; dx, dy = 16 * vx - px, 16 * vy - py
            vc[i] = (q((dx * cs - dy * sn) >> (14 - sh), cz), q((dx * sn + dy * cs) >> (14 - sh), cz))
        return vc[i]

    def project(g):
        b = sb[15 * g:15 * g + 15]
        k0, k1, far = b[0] | b[1] << 8, b[2] | b[3] << 8, b[4]; run = b[5] | b[6] << 8; h = [hts[i] for i in b[7:15]]
        (vx0, vy0), (vx1, vy1) = verts[k0], verts[k1]
        if (16 * (vx1 - vx0)) * (py - 16 * vy0) - (16 * (vy1 - vy0)) * (px - 16 * vx0) < 0: return None
        (c0, z0_), (c1, z1) = vert(k0), vert(k1)
        h0, h1 = [16 * u for u in h[:4]], [16 * v for v in h[4:]]
        if z0_ < NEAR and z1 < NEAR: return None
        if z0_ < NEAR:
            n, d = NEAR - z0_, z1 - z0_; c0 += (c1 - c0) * n // d; h0 = [u + (v - u) * n // d for u, v in zip(h0, h1)]; z0_ = NEAR
        elif z1 < NEAR:
            n, d = NEAR - z1, z0_ - z1; c1 += (c0 - c1) * n // d; h1 = [v + (u - v) * n // d for u, v in zip(h0, h1)]; z1 = NEAR
        X0, X1 = q(768 + fdiv(c0, z0_), xq), q(768 + fdiv(c1, z1), xq)
        Y0 = [q(512 + fdiv(q(E - u, hq), z0_), yq) for u in h0]; Y1 = [q(512 + fdiv(q(E - v, hq), z1), yq) for v in h1]
        if X0 > X1: X0, X1, Y0, Y1 = X1, X0, Y1, Y0
        k_lo = max(0, (X0 - 8 + 15) // 16); k_hi = min(W - 1, (X1 - 8 - 1) // 16)
        if X1 <= X0 or k_hi < k_lo: return None
        dX = X1 - X0
        if k["ef"] is None:
            return far, run, {c: [Y0[i] + ((Y1[i] - Y0[i]) * (16 * c + 8 - X0) + (dX >> 1)) // dX for i in range(4)]
                              for c in range(k_lo, k_hi + 1)}
        ef, out = k["ef"], {c: [0] * 4 for c in range(k_lo, k_hi + 1)}
        for i in range(4):
            ya = Y0[i] + ((Y1[i] - Y0[i]) * (16 * k_lo + 8 - X0) + (dX >> 1)) // dX
            sl = mdiv(Y1[i] - Y0[i], 16 << ef, dX)
            for c in out: out[c][i] = ya + ((sl * (c - k_lo)) >> ef)
        return far, run, out

    def walk(zi, win):
        o = offs[zi]
        for i in range(zb[o]):
            pr = project(int.from_bytes(zb[o + 1 + 2 * i:o + 3 + 2 * i], "little"))
            if pr is None: continue
            far, run, cols = pr; nw = {}
            for c in cols:
                if c not in win: continue
                top, bot = win[c]; yf, yc, ybf, ybc = cols[c]
                if far == 0xFF:
                    a_, b_ = max(top, yc), min(bot, yf)
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, c] = True
                    lastrun[c] = run; span[c] = ((a_ + 8) >> 4, (b_ + 8) >> 4); continue
                if ybc > yc:
                    a_, b_ = max(top, yc), min(bot, min(ybc, yf))
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, c] = True
                    if top <= ybc < bot and c % 2 == 0 and ybc < yf and ybc >= 512: CR.append((ybc, c))
                if ybf < yf:
                    a_, b_ = max(top, max(ybf, yc)), min(bot, yf)
                    if b_ > a_: img[(a_ + 8) >> 4:(b_ + 8) >> 4, c] = True
                elif ybf > yf:
                    if top <= yf < bot and c % 2 == 0: CR.append((yf, c))
                if ybf < yf and ybf > yc and ybf <= 512:
                    if top <= ybf < bot and c % 2 == 0: CR.append((ybf, c))
                if ybc < yc:
                    if top <= yc < bot and c % 2 == 0: CR.append((yc, c))
                for bit, y_ in ((1, yf), (2, yc)):
                    if run & bit and top <= y_ < bot and c % 2 == 0: CR.append((y_, c))
                tp, bt = max(top, max(yc, ybc)), min(bot, min(yf, ybf))
                if bt > tp: nw[c] = (tp, bt)
            if far != 0xFF and nw: walk(far, nw)

    walk(z0, {c: (0, 16 * H) for c in range(W)})
    for y_, c in CR: img[min(H - 1, (y_ + 8) >> 4), c] ^= True
    for c in range(1, W):
        if lastrun[c] not in (None, 0xFFFF) and lastrun[c - 1] not in (None, 0xFFFF) and lastrun[c] != lastrun[c - 1]:
            r0, r1 = max(span[c][0], span[c - 1][0]), min(span[c][1], span[c - 1][1])
            col = img[r0:r1, c] & img[r0:r1, c - 1]; img[r0:r1, c][col] = False
    return img


def score(k, level, poses, refs):
    fmt, zb, offs = level
    return sum(int((render(k, fmt, zb, offs, z, px, py, a, E) != r).sum()) for (px, py, a, z, E), r in zip(poses, refs)) / len(poses)


if __name__ == "__main__":
    import freezonenative as F
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    allp = json.load(open("/tmp/claude-0/e1/poses.json"))
    poses = [[int(v) for v in p] for p in allp[::max(1, len(allp) // 50)]]
    refs = [FI.render(fmt, zb, offs, z, px, py, a, E) for px, py, a, z, E in poses]
    lvl = (fmt, zb, offs)
    print(f"{len(poses)} poses; mean pixels differing from freezoneint.py (exact)")
    print(f"  native defaults {DEF}: {score(DEF, lvl, poses, refs):.1f}")
    for knob, vals in [("sb", [15, 10, 8, 7, 6, 5]), ("cz", [0, 2, 4, 5, 6]), ("lm", [8, 6, 5, 4]), ("lf", [8, 6, 5, 4]),
                       ("em", [8, 6, 5, 4]), ("xq", [0, 2, 3, 4]), ("yq", [0, 2, 3, 4]), ("hq", [0, 2, 4]),
                       ("sr", [0, 1]), ("ef", [None, 8, 6, 4, 3]), ("hs", [0, 1, 2, 4, 8]), ("es", [0, 1, 2, 4, 8])]:
        row = []
        for v in vals:
            k = dict(DEF); k[knob] = v
            row.append(f"{v}: {score(k, lvl, poses, refs):6.1f}")
        print(f"  {knob}  " + "   ".join(row), flush=True)
