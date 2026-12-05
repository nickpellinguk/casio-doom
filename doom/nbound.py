#!/usr/bin/env python3
"""Walls by boundary projection (Python prototype, with a cycle model).

Faces per column come from nspan.py's casts. A face's columns split into segments where the angle
band or the along sign changes (fixed columns per view direction). Per segment: the exact along
offset at both ends (2 EXP); between them, each point where the panel's column type changes is
projected to its screen column: off(x) = EXP(la + LS[x]) >= v  <=>  LS[x] >= LOG(v) - la, a binary
search of the column's LS table (no EXP). Columns between boundaries take the type as is; the
height steps linearly (8.8) from the exact heights at the segment's ends.
Compares with nspan.spec (each column worked out exactly) and estimates the native cycles from the
costs measured on the emulator.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nspan as S, nwalls as NW, rcast as RCS, zfix as M

W, BIAS = S.W, S.BIAS
# measured / estimated costs (cycles)
C_LA, C_CAST, C_STEP, C_SPAN = 17000, 940, 120, 550
C_SEG, C_BOUND, C_COL, C_PERCOL = 1000, 280 + 7 * 45 + 120, 130, 950


BK = {}


def faces(px, py, k, ZM):
    T = RCS.log_tables(k); hits = {}; face = [None] * W; spans = [0]
    def get(x):
        if x not in hits: hits[x] = S.cast(px, py, T, x, ZM)
        return hits[x]
    def span(a, b):
        spans[0] += 1
        fa, ca, _ = get(a); fb, cb, _ = get(b)
        if b - a <= 1: return
        if S.same_run(fa, ca, fb, cb, ZM):
            for x in range(a + 1, b): face[x] = fa
            return
        m = (a + b) // 2; span(a, m); span(m, b)
    xs = list(range(0, W - 1, S.STEP)) + [W - 1]
    for a, b in zip(xs, xs[1:]): span(a, b)
    for x in hits: face[x] = hits[x][0]
    steps = sum(h[2] for h in hits.values())
    BK.update(cast=len(hits) * C_CAST + steps * C_STEP, spans=spans[0] * C_SPAN, ncast=len(hits), steps=steps)
    return T, face, C_LA + len(hits) * C_CAST + steps * C_STEP + spans[0] * C_SPAN


def colinfo(face, T, x, px, py):
    axis, s, D = face
    ldx, ldy, lsx, lsy, bx, by, sx, sy = T[x]
    la = NW.lgi(D)
    if axis == 0: return la, ldx, lsx, sy, py & 255, bx
    return la, ldy, lsy, sx, px & 255, by


def hraw(la, ld):                                   # unclamped (8.8 stepping clamps per column)
    e = S.LKH - la - ld
    return 0 if e < 0 else M.iexp(e & ~1) if e < 4096 else 0xFFFF


def height(la, ld):
    e = S.LKH - la - ld
    return 0 if e < 0 else 255 if e >= 2048 else min(255, M.iexp(e & ~1))


def offv(la, ls):
    a = la + ls
    return M.iexp(a) if -32768 <= a < 32768 else 0


def frame(px, py, k, ZM):
    T, face, cyc = faces(px, py, k, ZM)
    out = [None] * W; x = 0; nseg = nb = npc = 0
    while x < W:
        f = face[x]; la, ld, ls, sb, p, band = colinfo(f, T, x, px, py)
        b = x
        while b + 1 < W and face[b + 1] == f and colinfo(f, T, b + 1, px, py)[3:] == (sb, p, band): b += 1
        nseg += 1; cyc += C_SEG
        LS = [colinfo(f, T, c, px, py)[2] for c in range(x, b + 1)]
        oa, ob = offv(la, LS[0]), offv(la, LS[-1])
        tmap = RCS.TYPEMAP[band]
        def ty(off):
            al = (p + (off if sb > 0 else -off)) & 255; u = al >> 3
            return tmap[u if sb > 0 else u ^ 31]
        # the points between the ends where the type changes (in off terms), each projected
        lo, hi = sorted((oa, ob)); bounds = []
        v = lo
        while True:                                     # next texel edge past v (along: steps of 8)
            al = p + (v if sb > 0 else -v)
            nxt = (al // 8 + 1) * 8 if sb > 0 else (al // 8) * 8 - 1
            v2 = abs(nxt - p) if sb > 0 else p - nxt
            if v2 > hi: break
            if ty(v2) != ty(v): bounds.append(v2)
            v = v2
            if len(bounds) > (b - x + 1): break
        hA, hB = hraw(la, colinfo(f, T, x, px, py)[1]), hraw(la, colinfo(f, T, b, px, py)[1])
        n = b - x
        if len(bounds) > (b - x + 1) // 2:                # dense: each column as nspan does
            for c in range(x, b + 1):
                l2, d2, s2 = colinfo(f, T, c, px, py)[:3]
                if height(l2, d2) < M.GREY_BELOW: cyc += C_COL                # grey: no texel needed
                else: npc += 1; cyc += C_PERCOL
                out[c] = (height(l2, d2), ty(offv(l2, s2)))
        else:
            nb += len(bounds); cyc += C_BOUND * len(bounds) + C_COL * (b - x + 1)
            # boundary v starts at the first column whose off is >= v (rising) or < v (falling):
            # la + LS[c] >= LOG(v), a search of the LS table
            starts = []
            for v2 in bounds:
                th = M.ilog(v2) - la
                if oa <= ob: cs = [c for c in range(x, b + 1) if LS[c - x] >= th]
                else: cs = [c for c in range(x, b + 1) if LS[c - x] < th]
                starts.append(min(cs) if cs else b + 1)
            dh = ((hB - hA) * 256 // n) if n else 0
            for c in range(x, b + 1):
                h = min(255, (hA * 256 + dh * (c - x) + 128) >> 8)
                if oa <= ob:
                    got = [v2 for v2, s_ in zip(bounds, starts) if s_ <= c]; tv = ty(max(got)) if got else ty(oa)
                else:
                    got = [v2 for v2, s_ in zip(bounds, starts) if s_ > c]; tv = ty(max(got)) if got else ty(ob)
                out[c] = (h, tv)
        x = b + 1
    return out, cyc, nseg, nb, npc


def compare(n=30, seed=5):
    import random
    _, ZM = S.data_blobs(); rnd = random.Random(seed)
    opens = [c for c in range(144) if ZM[c] != 0xFF]
    tbad = hbad = hmax = cols = 0; cy = []; segs = bs = pcs = 0
    for _ in range(n):
        c = rnd.choice(opens); px, py = (c % 16) * 256 + rnd.randrange(40, 216), (c // 16) * 256 + rnd.randrange(40, 216)
        for k in range(16):
            T = RCS.log_tables(k)
            want = S.spec(px, py, k, ZM)
            got, cyc, ns, nb, npc = frame(px, py, k, ZM); cy.append((cyc, dict(BK), ns, nb, npc)); segs += ns; bs += nb; pcs += npc
            for x in range(W):
                cols += 1
                wpage, wh = want[x]
                gh, gtype = got[x]
                wt = next(t for t, pg in enumerate(NW.KEYS) if NW.PAGES[pg] == wpage)
                wt = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4}[wt]
                tbad += gtype != wt; d = abs(gh - wh); hbad += d > 1; hmax = max(hmax, d)
    f = len(cy)
    print(f"{f} frames: type differs in {tbad} of {cols} columns ({100 * tbad / cols:.2f}%), height off by >1 in {hbad} (max {hmax})")
    print(f"per frame: {segs / f:.1f} segments, {bs / f:.1f} boundaries, {pcs / f:.1f} dense columns")
    cy.sort(key=lambda t: t[0]); cs = [t[0] for t in cy]
    print(f"estimated cycles: mean {sum(cs) / f:.0f}, median {cs[f // 2]}, 95% {cs[int(f * .95)]}, max {cs[-1]}")
    for t in cy[-4:] + cy[f // 2:f // 2 + 1]: print("  ", t)


if __name__ == "__main__":
    compare()
