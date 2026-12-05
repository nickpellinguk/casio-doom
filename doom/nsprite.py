#!/usr/bin/env python3
"""Sprite floor (Python model): nfloor8's tables rebuilt from per-line pieces.

Every grid line of a family heads for one vanishing point, so within a band of 8 rows a line's pixels
depend only on its position, m = 16 n - phase (n the line's integer coordinate). Instead of a 95-byte
band per (family, band, phase), each line's piece is stored once, only as wide as it is (LCD bytes,
1 = line). A frame ORs a phase's pieces into a band buffer (8-byte block ops), inverts it, and goes on
as nfloor8 (P1 forward AND P2 backward AND C). Checked bit-exact against nfloor8's tables and spec.
"""
import math, os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("FLOOR", "lines")
import nfloor8 as F, oct as O, zfix as M

W = 95
# per-frame cost model (cycles), docs/nm320-reference.md: a piece is ldm 8 + ldm 8 + orm + stm per block
LDM8, OP8, STM8, INS = 46, 38, 40, 10
C_BLOCK = 2 * LDM8 + OP8 + STM8
C_PIECE = 12 * INS                                  # its record: address, column, block count
C_CLEAR = 12 * STM8                                 # band buffer to zero (12 blocks)


def family(sd):
    """(slope, drift, phase offset per row) of the family nfloor8 stores as X[sd] (sd = 0: T0)."""
    if sd == 0: return 1.0, 0.0, lambda y: 0.0
    cs, sn = math.cos(F.theta(sd)), math.sin(F.theta(sd))
    return -sn, cs, lambda y: O.depth(y) * cs


def line_rows(b, sd, ph, n):
    """Row bitmaps (bit x = column x) of line n at phase ph: as O.crossings, one integer only."""
    slope, drift, off = family(sd); C = O.C; out = {}
    for y in range(8 * b, 8 * b + 8):
        if not F.Y0 <= y <= F.Y1: continue
        p = ph + off(y); d, d1 = O.depth(y), O.depth(y + 1)
        v = [p + slope * d * c for c in C]; w = [p + drift * (d1 - d) + slope * d1 * c for c in C]
        bits = 0
        for x in range(W - 1):
            lo, hi = min(v[x], v[x + 1], w[x]), max(v[x], v[x + 1], w[x])
            if math.floor(lo) < n <= math.floor(hi): bits |= 1 << x
        if bits: out[y] = bits
    return out


def to_bytes(b, rows):
    """Row bitmaps -> 95 LCD bytes (1 = line)."""
    return [M.lcd_bits(sum(1 << (y - 8 * b) for y, r in rows.items() if r >> x & 1)) for x in range(W)]


def phases_of(sd): return range(8) if sd == 0 else range(F.PH)   # (T0: phases 8..15 by mirror)


def build(fams=None):
    """pieces: list of bytes; index[(sd, b, i)] = [(piece id, first column)]."""
    pieces, pid, index = [], {}, {}
    for sd in (range(F.NS) if fams is None else fams):
        for b in F.BANDS:
            for i in phases_of(sd):
                ph = (i + 0.5) / F.PH; lst = []
                for n in range(-40, 41):
                    by = to_bytes(b, line_rows(b, sd, ph, n))
                    nz = [x for x in range(W) if by[x]]
                    if not nz: continue
                    pc = bytes(by[nz[0]: nz[-1] + 1])
                    if pc not in pid: pid[pc] = len(pieces); pieces.append(pc)
                    lst.append((pid[pc], nz[0]))
                index[sd, b, i] = lst
    return pieces, index


def build_family(sd): return build([sd])


def band(pieces, index, sd, b, i):
    """The table entry as nfloor8 stores it: 95 inverted bytes."""
    buf = [0] * W
    for p, x0 in index[sd, b, i]:
        for j, v in enumerate(pieces[p]): buf[x0 + j] |= v
    return bytes(~v & 0xFF for v in buf)


def check_tables(pieces, index, T):
    bad = 0
    for sd in range(F.NS):
        for b in F.BANDS:
            for i in phases_of(sd):
                want = T["T0", b, i] if sd == 0 else T["X", sd, b, i]
                bad += band(pieces, index, sd, b, i) != want
    return bad


def spec(pieces, index, T, px, py, k, wb, screen):
    """nfloor8.spec with every X / T0 band ORed from pieces."""
    iu, iv = F.phases(px, py, k); sd = k & (F.NS - 1); ones = bytes([0xFF] * W)
    for b in F.BANDS:
        if sd:
            p1, p2, c = band(pieces, index, sd, b, iu), band(pieces, index, F.NS - sd, b, iv), 0xFF
        else:
            p1, p2 = (band(pieces, index, 0, b, iv), ones) if iv < 8 else (ones, band(pieces, index, 0, b, 15 - iv))
            c = T["CR", b][iu]
        f = [p1[x] & p2[94 - x] & c for x in range(95)] + [0xFF]
        for x in range(96): screen[b][1 + x] &= f[x] | T["NAT", b][wb[x] - 32]


def cost(index, pieces, k, iu, iv):
    """Pass-1 cycles for a view: clear, OR pieces (8-byte blocks), per band."""
    sd = k & (F.NS - 1); cyc = 0
    for b in F.BANDS:
        fams = [(sd, iu), (F.NS - sd, iv)] if sd else [(0, iv if iv < 8 else 15 - iv)]
        for f, i in fams:
            cyc += C_CLEAR
            for p, _ in index[f, b, i]: cyc += C_PIECE + C_BLOCK * ((len(pieces[p]) + 7) // 8)
    return cyc


def sizes(pieces, index):
    data = sum(len(p) for p in pieces)
    recs = sum(len(l) for l in index.values())
    return data, 3 * recs + 2 * len(index), recs            # record: address (2) + column; list: address


def main(views=200, seed=7):
    T = F.build_tables(); pieces, index = build()
    print(f"tables rebuilt from pieces: {check_tables(pieces, index, T)} mismatches")
    data, idx, recs = sizes(pieces, index)
    old = sum(len(v) for kk, v in T.items() if kk[0] in ("X", "T0"))
    by = {sd: sum(len(pieces[p]) for p in {p for (s, _, _), l in index.items() if s == sd for p, _ in l}) for sd in range(F.NS)}
    print(f"pieces {len(pieces)}, {data} B (by family: " + ", ".join(f"{22.5 * s:g} deg {v}" for s, v in by.items()) +
          f"); index {recs} records, {idx} B; total {data + idx} B vs tables {old} B")
    rnd = random.Random(seed); bad = 0; cy = []
    for _ in range(views):
        px, py, k = rnd.randrange(4096), rnd.randrange(4096), rnd.randrange(F.DIRS)
        wb = [rnd.choice([32, 32, 40 + rnd.randrange(23), 63]) for _ in range(96)]
        a = {b: bytearray([0xFF] * 97) for b in range(8)}; c = {b: bytearray([0xFF] * 97) for b in range(8)}
        F.spec(T, px, py, k, wb, a); spec(pieces, index, T, px, py, k, wb, c); bad += a != c
        iu, iv = F.phases(px, py, k); cy.append(cost(index, pieces, k, iu, iv))
    allk = [cost(index, pieces, k, iu, iv) for k in range(F.DIRS) for iu in range(16) for iv in range(16)]
    print(f"{views} random views vs nfloor8.spec: {bad} differ")
    print(f"pass 1 (model): median {sorted(allk)[len(allk) // 2]}, worst {max(allk)} cycles over every direction and phase")


if __name__ == "__main__":
    main()
