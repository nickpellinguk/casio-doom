#!/usr/bin/env python3
"""Walls front to back with column clipping (Python prototype, with a cycle model from measured costs).

Doom's way: each cell has its wall runs in an order that is front to back for every position in the
cell and every view direction (worked out here from sampled positions). A frame takes the runs in that
order, projects each run's two ends to columns (nrv.edge: the run model's projection), and fills only
the columns not yet covered. No depth compares; it stops once every column is covered.
Compares with nrv.vis (the nearest run per column) and the true casts.
"""
import os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nrv, nspan as S, rcast as RCS

W = S.W
RUNS, PVS, ZM = nrv.RUNS, nrv.PVS, nrv.R.ZM

# costs (cycles): measured on the emulator where we have them
C_FRAME = 3000          # setup: the cell's list, field pages
C_SKIP = 350            # a run facing away or with no columns this way
C_RUN = 1500            # a run's setup: D, LOG(D), its field pages
C_EDGE = {"search": 1400, "table": 600}   # one end: LOG(t) and the search (measured) / a direct table (estimate)
C_CLIP = 300            # clip the run's columns against the covered ranges
C_FILL = 60             # each newly covered column (face bytes stored)


def run_cols(px, py, T, i):
    """The columns run i claims (nrv.vis's rule) and its depth there, or None if it faces away."""
    axis, s, line, a0, a1 = RUNS[i]
    p, q = (px, py) if axis == 0 else (py, px)
    D = (line * 256 - p) * s
    if D <= 0: return None
    v0, v1 = nrv.valid(T, axis, s)
    if v0 == v1: return None
    la = nrv.lgi(D)
    tlo, thi = a0 * 256 - q, (a1 + 1) * 256 - q
    elo, plo = nrv.edge(T, v0, v1, axis, la, tlo)
    ehi, phi = nrv.edge(T, v0, v1, axis, la, thi)
    out = {}
    for x in range(v0, v1):
        a = plo if x < elo else not plo
        b = phi if x < ehi else not phi
        if a and not b: out[x] = la + (T[x][0] if axis == 0 else T[x][1])
    return out


def positions(c, n=8):
    cx, cy = (c % 16) * 256, (c // 16) * 256
    return [(cx + 24 + (208 * i) // (n - 1), cy + 24 + (208 * j) // (n - 1)) for i in range(n) for j in range(n)]


def order_for(c):
    """A front-to-back order of the cell's runs: run a before b wherever both claim a column and a is
    nearer. Returns (order, the pairs left in a cycle)."""
    before = {i: set() for i in PVS[c]}
    for px, py in positions(c):
        for k in range(16):
            T = RCS.log_tables(k)
            cols = {i: run_cols(px, py, T, i) for i in PVS[c]}
            for x in range(W):
                hit = sorted((cl[x], i) for i, cl in cols.items() if cl and x in cl)
                for (_, a), (_, b) in zip(hit, hit[1:]): before[b].add(a)     # a nearer than b
    order, left = [], dict(before); cyc = []
    while left:
        free = [i for i, bs in left.items() if not (bs & set(left))]
        if not free:                                    # a cycle: take the run with fewest unmet
            i = min(left, key=lambda j: (len(left[j] & set(left)), j)); cyc.append(i)
        else: i = min(free)
        order.append(i); del left[i]
    return order, cyc


ORDF = os.path.join(HERE, "..", "out", "fborder.txt")
def orders():
    if os.path.exists(ORDF):
        return {int(l.split(":")[0]): [int(t) for t in l.split(":")[1].split()] for l in open(ORDF) if l.strip()}
    out = {}; bad = 0
    for c in PVS:
        out[c], cyc = order_for(c); bad += bool(cyc)
        if cyc: print("cell", c, "cycle at runs", cyc)
    print(f"{len(out)} cells, {bad} with a cycle")
    open(ORDF, "w").write("".join(f"{c}:{' '.join(map(str, o))}\n" for c, o in sorted(out.items())))
    return out


ORDER = orders()


def frame(px, py, k, edge="search"):
    T = RCS.log_tables(k); c = (py >> 8) * 16 + (px >> 8)
    face = [None] * W; ids = [0xFF] * W; left = W; cyc = C_FRAME; done = 0
    for i in ORDER[c]:
        if left == 0: break
        axis, s, line, a0, a1 = RUNS[i]
        p = px if axis == 0 else py
        if (line * 256 - p) * s <= 0 or nrv.valid(T, axis, s)[0] == nrv.valid(T, axis, s)[1]:
            cyc += C_SKIP; continue
        cl = run_cols(px, py, T, i); done += 1
        cyc += C_RUN + 2 * C_EDGE[edge] + C_CLIP
        for x in cl:
            if ids[x] == 0xFF: ids[x] = i; left -= 1; cyc += C_FILL
    return ids, cyc, done


def compare(n=30, seed=5, edge="search"):
    rnd = random.Random(seed); opens = [c for c in range(144) if ZM[c] != 0xFF]
    wrong = wtrue = cols = 0; cy = []
    for _ in range(n):
        c = rnd.choice(opens); px, py = (c % 16) * 256 + rnd.randrange(40, 216), (c // 16) * 256 + rnd.randrange(40, 216)
        for k in range(16):
            ids, cyc, done = frame(px, py, k, edge); cy.append((cyc, done, (px, py, k)))
            nrv.vis(px, py, k); want = nrv.IDS
            wrong += sum(a != b for a, b in zip(ids, want)); cols += W
    cy.sort(); f = len(cy)
    print(f"{cols} columns: run differs from the nearest in {wrong}")
    print(f"visibility cycles ({edge}): median {cy[f // 2][0]}, 95% {cy[int(f * .95)][0]}, max {cy[-1][0]} ({cy[-1][1]} runs at {cy[-1][2]})")
    return cy


if __name__ == "__main__":
    compare(); compare(edge="table")
