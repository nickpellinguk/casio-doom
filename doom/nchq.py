#!/usr/bin/env python3
"""Chequer floor from line pieces (Python model; run with FLOOR=chequer).

A family's stripe band (1 = black where floor(v) is odd) is, per row, its parity at the far left
XOR one right-hand mask per line crossed: R_n = 1 right of line n. Within a band R_n is 0 left of
the line's leftmost pixel and the band's row mask VR right of its rightmost, so it is stored as a
piece (the columns between, padded to 8-byte blocks with VR) plus a tail: VR XORed block by block
to column 95. The parity at the left is one byte per (family, band, phase): the list's base.
A frame: fill with ~(c ^ base1 ^ base2), XOR family 1's pieces and tails, family 2's mirrored
(pieces reversed, tails to the left). Checked bit-exact against nfloor8's chequer tables and spec.
"""
import math, os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ["FLOOR"] = "chequer"
import nfloor8 as F, oct as O, zfix as M

W = 95
LDM8, OP8, STM8, INS = 46, 38, 40, 10
C_BLOCK = 2 * LDM8 + OP8 + STM8                      # piece block (forward; mirrored: +8 single XORs)
C_TAIL = LDM8 + OP8 + STM8
C_REC = 14 * INS


def vfun(sd, ph):
    """v(y, x) for nfloor8.build_chequer's family sd (sd = 0: T0)."""
    C = O.C
    if sd == 0: return lambda y, x: ph + F.SCALE * O.depth(y) * C[x]
    cs, sn = math.cos(F.theta(sd)), math.sin(F.theta(sd))
    return lambda y, x: ph + F.SCALE * O.depth(y) * (cs - sn * C[x])


def rows_of(b): return [y for y in range(8 * b, 8 * b + 8) if F.Y0 <= y <= F.Y1]


def decompose(sd, b, ph):
    """(base byte, [(column, piece bytes padded with VR, tail blocks)]) for one table entry."""
    v = vfun(sd, ph); rows = rows_of(b); VR = M.lcd_bits(sum(1 << (y - 8 * b) for y in rows))
    inc = v(rows[0], W - 1) > v(rows[0], 0)
    lines = {}                                       # n -> {y: first column right of line n}
    V = {y: [v(y, x) for x in range(W)] for y in rows}
    lo = min(math.floor(min(vs)) for vs in V.values()); hi = max(math.floor(max(vs)) for vs in V.values())
    for y in rows:
        vs = V[y]
        for n in range(lo - 1, hi + 2):
            r = [(vv >= n) if inc else (vv < n) for vv in vs]
            t = next((x for x in range(W) if r[x]), W)
            assert all(r[t:]), "R_n not a right-hand mask"
            lines.setdefault(n, {})[y] = t
    base = 0; recs = []
    for y in rows:                                   # parity at column 0 with every R_n(0) taken out
        p = math.floor(v(y, 0)) & 1
        for n, ts in lines.items(): p ^= ts[y] == 0
        base |= p * M.lcd_bits(1 << (y - 8 * b))
    full = [n for n, ts in lines.items() if all(t == 0 for t in ts.values())]
    for n in full: base ^= VR                       # (fully right: folded into the base)
    for n, ts in sorted(lines.items()):
        t0, t1 = min(ts.values()), max(ts.values())
        if t1 == 0 or t0 >= W: continue
        x0 = max(t0, 0); x1 = max(min(t1, W), x0 + 1)
        pc = [M.lcd_bits(sum(1 << (y - 8 * b) for y in rows if x >= ts[y])) for x in range(x0, x1)]
        pc += [VR] * (-len(pc) % 8); e = x0 + len(pc)
        recs.append((x0, bytes(pc), max(0, -(-(W - e) // 8))))
    return base, recs


def runs(recs):
    """Tails paired off: [(column, piece, run blocks k, overshoot o)]. Every tail XORs VR from its
    piece's end e to the band's end, so they cancel in pairs: only [e0, e1), [e2, e3).. (sorted ends;
    an odd last one to the end) are left. A run is k blocks from its start; the o bytes past the next
    end are XORed back by one masked block (VR on the block's last o bytes)."""
    ends = sorted(x0 + len(pc) for x0, pc, _ in recs)
    seg = {}
    for j in range(0, len(ends), 2):
        a = ends[j]; b = ends[j + 1] if j + 1 < len(ends) else None
        if b == a: continue
        if b is None: seg[a] = (max(0, -(-(W - a) // 8)), 0)
        else: k = -(-(b - a) // 8); seg[a] = (k, 8 * k - (b - a))
    out = []
    for x0, pc, _ in recs:
        e = x0 + len(pc); k, o = seg.pop(e, (0, 0)); out.append((x0, pc, k, o))
    assert not seg
    return out


def build_band(base, rr, VR):
    buf = [base] * (W + 120)
    for x0, pc, k, o in rr:
        e = x0 + len(pc)
        for j, val in enumerate(pc): buf[x0 + j] ^= val
        for j in range(8 * k): buf[e + j] ^= VR
        for j in range(8 * k - o, 8 * k): buf[e + j] ^= VR
    return bytes(buf[:W])


def check():
    T = F.build_tables(); bad = 0; pieces = {}; nrec = 0; cyc = {}; old_t = {}
    for sd in range(F.NS):
        for b in F.BANDS:
            VR = M.lcd_bits(sum(1 << (y - 8 * b) for y in rows_of(b)))
            for i in (range(8) if sd == 0 else range(F.PH)):
                base, recs = decompose(sd, b, (i + 0.5) / F.PH)
                rr = runs(recs)
                for x0, pc, k, o in rr: pieces[pc] = 1; nrec += 1
                want = T["T0", b, i] if sd == 0 else T["X", sd, b, i]
                bad += build_band(base, rr, VR) != want
                cyc[sd, b, i] = sum(C_REC + C_BLOCK * (len(pc) // 8) + C_TAIL * (k + (o > 0)) for _, pc, k, o in rr)
                old_t[sd, b, i] = sum(C_TAIL * nt for _, _, nt in recs)
    old = sum(len(v) for k, v in T.items() if k[0] in ("X", "T0"))
    data = sum(len(p) for p in pieces)
    print(f"tables rebuilt: {bad} mismatches; pieces {len(pieces)}, {data} B; {nrec} records "
          f"({5 * nrec} B) -> ~{data + 5 * nrec + 48 * 3 * F.NS} B vs tables {old} B")
    worst = 0
    for k in range(F.NS):
        for iu in range(16):
            for iv in range(16):
                c = 0
                for b in F.BANDS:
                    if k: c += cyc[k, b, iu] + cyc[F.NS - k, b, iv] + 12 * 40
                    else: c += cyc[0, b, iv if iv < 8 else 15 - iv] + 12 * 40
                worst = max(worst, c)
    print(f"pass 1 (model, paired runs): worst {worst} cycles; tail cycles summed over every list: "
          f"{sum(old_t.values())} -> (see nfloor8 for cycles)")


if __name__ == "__main__":
    check()
