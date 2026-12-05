#!/usr/bin/env python3
"""Interpolated wall columns (Python prototype, with a cycle model from measured costs).

The span caster's faces as they are. Along a run of columns on one face (split where the ray's along
sign flips), exact values are taken at the ends and every N columns; between them
  - h steps linearly (h is 1/depth, and 1/depth is linear across columns evenly spaced in tan:
    perspective-correct, no table);
  - the along position steps linearly (affine texturing, as the PlayStation did).
Compares with nspan.spec (each column exact) and estimates phase 2's cycles against today's.
"""
import os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nspan as S, nwalls as NW, rcast as RCS, zfix as M

W, BIAS, LKH = S.W, S.BIAS, S.LKH
N = 8                                   # an exact sample at least every N columns
# phase 2 costs (cycles): today's, measured per column; the new ones estimated from instruction counts
OLD = {"tex": 780, "flat": 445, "grey": 400}
C_COL = {"tex": 170, "flat": 110, "grey": 90}    # step h (+ along), the type, store
C_SAMPLE = 700                          # an exact sample: height chain, EXP, along (TEX's arithmetic)
C_STEP = 450                            # a piece's steps: (h1 - h0) / n and (al1 - al0) / n by reciprocal and multiply
C_RUN = 250                             # a new face / segment: its constants


def faces(px, py, k, ZM):
    T = RCS.log_tables(k); hits = {}
    def get(x):
        if x not in hits: hits[x] = S.cast(px, py, T, x, ZM)
        return hits[x]
    face = [None] * W
    def span(a, b):
        fa, ca, _ = get(a); fb, cb, _ = get(b)
        if b - a <= 1: return
        if S.same_run(fa, ca, fb, cb, ZM):
            for x in range(a + 1, b): face[x] = fa
            return
        m = (a + b) // 2; span(a, m); span(m, b)
    xs = list(range(0, W - 1, S.STEP)) + [W - 1]
    for a, b in zip(xs, xs[1:]): span(a, b)
    for x in hits: face[x] = hits[x][0]
    return T, face


def exact(face, px, py, T, x):
    """(h unclamped, the unwrapped along position, sb, band): nspan.column's formulas."""
    axis, s, D = face
    ldx, ldy, lsx, lsy, bx, by, sx, sy = T[x]
    la = (NW.lgi(D) + BIAS) & 0xFFFF
    if axis == 0: L, ls, sb, p, band = (la + ldx) & 0xFFFF, lsx, sy, py, bx
    else: L, ls, sb, p, band = (la + ldy) & 0xFFFF, lsy, sx, px, by
    e = (LKH + BIAS - L) & 0xFFFF; e -= 0x10000 if e & 0x8000 else 0
    h = 0 if e < 0 else 4095 if e >= 4096 else M.iexp(e & ~1)
    a = (la - BIAS + ls) & 0xFFFF; a -= 0x10000 if a & 0x8000 else 0
    off = M.iexp(a)
    al = (p & 0xFF) + (off if sb > 0 else -off)
    return h, al, sb, band & 7


def col_out(R, al, sb, band, x):
    h = min(255, R)
    if h < M.GREY_BELOW: return (S.GPAGE, h), "grey"
    if h < S.HFLAT: return (S.FLAT[x & 1][band], h), "flat"
    u = (al & 0xFF) >> 3; t = u if sb > 0 else u ^ 31
    return (NW.TMAPS[x & 1][band * 32 + t], h), "tex"


def frame(px, py, k, ZM):
    T, face = faces(px, py, k, ZM)
    ex = {}
    def E(x):
        if x not in ex: ex[x] = exact(face[x], px, py, T, x)
        return ex[x]
    out = [None] * W; cyc = 0; old = 0; x = 0
    while x < W:
        f, sb = face[x], E(x)[2]
        b = x
        while b + 1 < W and face[b + 1] == f and E(b + 1)[2] == sb: b += 1
        cyc += C_RUN
        pts = list(range(x, b + 1, N)) + ([b] if (b - x) % N else [])
        for xa, xb in zip(pts, pts[1:] + [None]):
            if xb is None:                               # (a run of one column)
                if xa == x and b == x: out[xa], cls = col_out(*E(xa)[:3], E(xa)[3], xa); cyc += C_SAMPLE + C_COL[cls]
                continue
            (Ra, ala, _, _), (Rb, alb, _, _) = E(xa), E(xb)
            n = xb - xa; dR = ((Rb - Ra) << 8) // n; dA = ((alb - ala) << 8) // n
            cyc += C_SAMPLE * (2 if xa == x else 1) + C_STEP
            for c in range(xa, xb + 1):
                if c > xa and c == xb and xb != b: break   # (the next piece starts there)
                R = Ra + ((dR * (c - xa) + 128) >> 8) if c < xb else Rb
                al = ala + ((dA * (c - xa) + 128) >> 8) if c < xb else alb
                out[c], cls = col_out(R, al, sb, E(c)[3], c); cyc += C_COL[cls]
        x = b + 1
    want = S.spec(px, py, k, ZM)
    for c in range(W):
        h = want[c][1]; old += OLD["grey" if h < M.GREY_BELOW else "flat" if h < S.HFLAT else "tex"]
    return out, want, cyc, old


def compare(n=30, seed=5):
    _, ZM = S.data_blobs(); rnd = random.Random(seed)
    opens = [c for c in range(144) if ZM[c] != 0xFF]
    tex = tbad = hbad = hmax = cols = 0; res = []
    for _ in range(n):
        c = rnd.choice(opens); px, py = (c % 16) * 256 + rnd.randrange(40, 216), (c // 16) * 256 + rnd.randrange(40, 216)
        for k in range(16):
            got, want, cyc, old = frame(px, py, k, ZM); res.append((old, cyc, (px, py, k)))
            for (gp, gh), (wp, wh) in zip(got, want):
                cols += 1; d = abs(gh - wh); hbad += d > 1; hmax = max(hmax, d)
                if wh >= S.HFLAT: tex += 1; tbad += gp != wp
    print(f"N={N}: {cols} columns: height off by >1 in {hbad} (max {hmax}); "
          f"textured type differs in {tbad} of {tex} ({100 * tbad / tex:.1f}%)")
    res.sort(); f = len(res)
    news = sorted(r[1] for r in res)
    print(f"  phase 2 cycles: today median {res[f // 2][0]}, worst {res[-1][0]} -> new median {news[f // 2]}, worst {news[-1]}")
    for old, cyc, v in res[-3:]: print(f"    today's worst views {v}: {old} -> {cyc}")


if __name__ == "__main__":
    for n in (4, 8, 16):
        N = n; compare()
