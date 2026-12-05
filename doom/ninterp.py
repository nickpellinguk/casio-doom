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


# ---------------------------------------------------------------- per-run version (no division for heights)
# h is linear across columns: h(x) = 2^LKH / D * g[x], g = 2^-ld linear in x with a step G per (k, axis).
# So per run: the exact h at its start, and dh = EXP(LKH - la + LG[k][axis] + 8.0) (8.8). The along
# position: exact samples on textured stretches, each piece's step by LOG/EXP (diff / n).
R_COL = {"tex": 380, "flat": 300, "grey": 230}
R_RUN, R_SAMPLE, R_DIV = 1050, 400, 700


def lg_table(T, axis, s):
    """The step of g = 2^-ld per column, over the columns whose rays head this way (s) on this axis."""
    xs = [x for x in range(W) if (T[x][6] if axis == 0 else T[x][7]) == s]
    if len(xs) < 2: return 0, -32768
    g = [2 ** (-(T[x][0] if axis == 0 else T[x][1]) / 256) for x in xs]
    G = (g[-1] - g[0]) / (xs[-1] - xs[0])
    return (0 if G >= 0 else 1), round(256 * __import__("math").log2(abs(G))) if G else -32768


def frame2(px, py, k, ZM, NS=8):
    T, face = faces(px, py, k, ZM)
    LG = {(a, sg): lg_table(T, a, sg) for a in (0, 1) for sg in (1, -1)}
    ex = {}
    def E(x):
        if x not in ex: ex[x] = exact(face[x], px, py, T, x)
        return ex[x]
    out = [None] * W; cyc = 0; x = 0; nruns = nsamp = 0
    while x < W:
        f, sb = face[x], E(x)[2]
        b = x
        while b + 1 < W and face[b + 1] == f and E(b + 1)[2] == sb: b += 1
        axis, s, D = f
        la = NW.lgi(D)
        neg, lg = LG[axis, s]
        v = LKH - la + lg + 2048
        dh = 0 if v < 0 else M.iexp(v) if v < 4096 else 0xFFFF
        dh = -dh if neg else dh
        H = (min(E(x)[0], 0x3FFF) << 8) + 128
        cyc += R_RUN; nruns += 1
        # texture samples: the run's ends and every NS columns, where a piece has a textured end
        pts = list(range(x, b + 1, NS)) + ([b] if (b - x) % NS else [])
        for i, c in enumerate(range(x, b + 1)):
            pass
        piece = 0
        for xa, xb in zip(pts, pts[1:] + [None]):
            last = xb is None
            xb = b if last else xb
            ha, hb = min(255, E(xa)[0]), min(255, E(xb)[0])
            textured = max(ha, hb) >= S.HFLAT
            if textured:
                ala, alb = E(xa)[1], E(xb)[1]; n = xb - xa
                if n:
                    d = (alb - ala); ld_ = M.ilog(abs(d) * 256) if d else None
                    dA = 0 if d == 0 else M.iexp(ld_ - M.ilog(n)) if ld_ - M.ilog(n) < 4096 else 0xFFFF
                    dA = -dA if d < 0 else dA
                    cyc += R_DIV
                else: dA = 0
                cyc += R_SAMPLE * (2 if xa == x else 1)
                A = (ala << 8) + 128
            end = xb + 1 if (last or xb == b) else xb
            for c in range(xa, end):
                if out[c] is not None: continue
                h = H >> 8
                al = (A >> 8) if textured else 0
                out[c], cls = col_out(h, al, sb, E(c)[3], c); cyc += R_COL[cls]
                H += dh
                if textured: A += dA
            if last: break
        x = b + 1
    return out, cyc, nruns


def compare2(n=30, seed=5, NS=8):
    _, ZM = S.data_blobs(); rnd = random.Random(seed)
    opens = [c for c in range(144) if ZM[c] != 0xFF]
    tex = tbad = hbad = hmax = cols = 0; res = []
    for _ in range(n):
        c = rnd.choice(opens); px, py = (c % 16) * 256 + rnd.randrange(40, 216), (c // 16) * 256 + rnd.randrange(40, 216)
        for k in range(16):
            got, cyc, nr = frame2(px, py, k, ZM, NS); want = S.spec(px, py, k, ZM)
            old = sum(OLD["grey" if h < M.GREY_BELOW else "flat" if h < S.HFLAT else "tex"] for _, h in want)
            res.append((old, cyc, nr, (px, py, k)))
            for (gp, gh), (wp, wh) in zip(got, want):
                cols += 1; d = abs(gh - wh); hbad += d > 1; hmax = max(hmax, d)
                if wh >= S.HFLAT: tex += 1; tbad += gp != wp
    print(f"per run, NS={NS}: height off by >1 in {hbad} of {cols} (max {hmax}); textured type differs in {tbad} of {tex} ({100 * tbad / tex:.1f}%)")
    olds = sorted(r[0] for r in res); news = sorted(res, key=lambda r: r[1]); f = len(res)
    print(f"  phase 2: today median {olds[f // 2]}, worst {olds[-1]} -> median {news[f // 2][1]}, worst {news[-1][1]} ({news[-1][2]} runs at {news[-1][3]})")
