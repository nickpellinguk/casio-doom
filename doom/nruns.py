#!/usr/bin/env python3
"""Walls by run projection (Python prototype, with a cycle model).

The map's wall faces merge into straight runs (28). Each open cell has a list of the runs visible
from anywhere in it (any of the 16 directions; found offline by casting). Per frame: for each run in
the current cell's list, drop it if it faces away; project its two ends to screen columns; draw its
columns into a nearest-wall buffer (the taller wall wins). The columns' faces then go through
nbound.py's segments, texel boundaries and stepped heights.
Compares with casting every column (nspan.spec) and estimates the native cycles.
"""
import math, os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nspan as S, nbound as B, rcast as RCS, oct as O, zfix as M

W = S.W
C_RUN, C_PROJ, C_ZCOL, C_RUNSET = 150, 900, 45, 600     # list entry (cull); an end projected; a column z-tested; per drawn run
_, ZM = S.data_blobs()


def runs():
    """-> [(axis, sign, line, lo, hi)]: a wall line (in cells) seen by rays of that sign, cells lo..hi along."""
    faces = set()
    for c in range(144):
        if ZM[c] != 0xFF: continue
        for axis, fr in ((0, -1), (0, 1), (1, -16), (1, 16)):
            f = c + fr
            if 0 <= f < 144 and ZM[f] != 0xFF and abs((f % 16) - (c % 16)) <= 1: faces.add((c, axis, fr))
    out = []; done = set()
    for c, axis, fr in sorted(faces):
        if (c, axis, fr) in done: continue
        st = 16 if axis == 0 else 1; x = c
        while (x - st, axis, fr) in faces: x -= st
        lo = x
        while (x, axis, fr) in faces: done.add((x, axis, fr)); x += st
        hi = x - st
        sign = 1 if fr < 0 else -1
        if axis == 0: line, a0, a1 = (lo % 16) + (1 if sign < 0 else 0), lo // 16, hi // 16
        else: line, a0, a1 = (lo // 16) + (1 if sign < 0 else 0), lo % 16, hi % 16
        out.append((axis, sign, line, a0, a1))
    return out


RUNS = runs()


def run_of(face, cell):
    axis, sign, D = face
    for i, (ax, sg, line, a0, a1) in enumerate(RUNS):
        if ax != axis or sg != sign: continue
        along = cell // 16 if axis == 0 else cell % 16
        cx = cell % 16 if axis == 0 else cell // 16
        if cx + (1 if sign < 0 else 0) == line and a0 <= along <= a1: return i
    raise AssertionError((face, cell))


def build_pvs(n=6):
    pvs = {}
    for c in range(144):
        if ZM[c] == 0xFF: continue
        s = set()
        for i in range(n):
            for j in range(n):
                px = (c % 16) * 256 + 8 + (240 * i) // (n - 1); py = (c // 16) * 256 + 8 + (240 * j) // (n - 1)
                for k in range(16):
                    T = RCS.log_tables(k)
                    for x in range(W):
                        f, cell, _ = S.cast(px, py, T, x, ZM); s.add(run_of(f, cell))
        pvs[c] = sorted(s)
    return pvs


PVSF = os.path.join(HERE, "..", "out", "pvs.txt")
if os.path.exists(PVSF): PVS = {int(l.split(":")[0]): [int(v) for v in l.split(":")[1].split()] for l in open(PVSF)}
else:
    PVS = build_pvs(); open(PVSF, "w").write("".join(f"{c}:{' '.join(map(str, v))}\n" for c, v in PVS.items()))


def faces(px, py, k, ZM_=None):
    """The run projection: -> T, face per column, cycles (to nbound's segment stage)."""
    T = RCS.log_tables(k)
    cell = (py >> 8) * 16 + (px >> 8)
    ang = k * 2 * math.pi / 16; f = (math.cos(ang), math.sin(ang)); r = (-f[1], f[0])
    P = (px / 256, py / 256)
    best = [None] * W; bestL = [None] * W
    cyc = 0; drawn = proj = zc = 0; seen = set()
    for i in PVS[cell]:
        cyc += C_RUN
        axis, sign, line, a0, a1 = RUNS[i]
        p = P[0] if axis == 0 else P[1]
        if (line - p) * sign <= 0: continue                         # faces away
        # columns whose rays cross the line inside [a0, a1 + 1)
        def col(pt):                                               # first column passing at or after pt
            n = 0
            for x, c in enumerate(O.C):
                d = (f[0] + c * r[0], f[1] + c * r[1])
                if d[0] * (pt[1] - P[1]) - d[1] * (pt[0] - P[0]) > 0: n = x + 1
            return n
        e0 = (line, a0) if axis == 0 else (a0, line)
        e1 = (line, a1 + 1) if axis == 0 else (a1 + 1, line)
        # (an end behind the viewer: the run is clipped by the rays that do reach the line)
        xs = [x for x in range(W) if (lambda d: d[axis] * sign > 0 and
              a0 <= (P[1 - axis] + (line - p) / d[axis] * d[1 - axis]) < a1 + 1)((f[0] + O.C[x] * r[0], f[1] + O.C[x] * r[1]))]
        for e in (e0, e1):
            if e not in seen: seen.add(e); proj += 1; cyc += C_PROJ     # (a corner shared by two runs: once)
        if not xs: continue
        drawn += 1; cyc += C_RUNSET
        D = round(abs(line * 256 - (px if axis == 0 else py)))
        face = (axis, sign, D)
        for x in range(xs[0], xs[-1] + 1):
            zc += 1; cyc += C_ZCOL
            ld = T[x][0] if axis == 0 else T[x][1]
            L = S.NW.lgi(D) + ld                                     # (nearer = smaller)
            if bestL[x] is None or L < bestL[x]: best[x], bestL[x] = face, L
    B.BK.update(cast=0, spans=0, ncast=0, steps=0, runs=len(PVS[cell]), drawn=drawn, proj=proj, zcols=zc)
    return T, best, cyc


def compare(n=30, seed=5):
    rnd = random.Random(seed); opens = [c for c in range(144) if ZM[c] != 0xFF]
    B.faces = faces
    fbad = tbad = hbad = cols = 0; cy = []
    for _ in range(n):
        c = rnd.choice(opens); px, py = (c % 16) * 256 + rnd.randrange(40, 216), (c // 16) * 256 + rnd.randrange(40, 216)
        for k in range(16):
            T = RCS.log_tables(k)
            truth = [S.cast(px, py, T, x, ZM)[0] for x in range(W)]
            _, fc, _ = faces(px, py, k)
            fbad += sum(a != b for a, b in zip(fc, truth))
            got, cyc, ns, nb, npc = B.frame(px, py, k, ZM)
            want = S.spec(px, py, k, ZM)
            for x in range(W):
                cols += 1; wpage, wh = want[x]; gh, gt = got[x]
                wt = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4}[next(t for t, pg in enumerate(S.NW.KEYS) if S.NW.PAGES[pg] == wpage)]
                tbad += gt != wt; hbad += abs(gh - wh) > 1
            cy.append((cyc, dict(B.BK), ns, nb, npc, (px, py, k)))
    f = len(cy); cy.sort(key=lambda t: t[0]); cs = [t[0] for t in cy]
    print(f"{len(RUNS)} runs; visible-run lists: max {max(map(len, PVS.values()))}, {sum(map(len, PVS.values()))} entries")
    print(f"{f} frames: wrong face in {fbad} of {cols} columns; type differs {tbad} ({100 * tbad / cols:.2f}%), height off by >1 in {hbad}")
    print(f"estimated cycles: mean {sum(cs) / f:.0f}, median {cs[f // 2]}, 95% {cs[int(f * .95)]}, max {cs[-1]}")
    for t in cy[-3:] + cy[f // 2:f // 2 + 1]: print("  ", t)


if __name__ == "__main__":
    compare()
