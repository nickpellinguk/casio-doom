#!/usr/bin/env python3
"""What line arithmetic the native renderer would need if a line's value were held as a sign and a log.

A level line of a side is, on screen, the horizon +- K w(c): K its height factor (E - 16 h, times the focal
length), w = 1/z, linear across the screen in each side (its depth profile). Held as a sign and log2 K + log2 w(c),
every level line of a side is evaluated at a column with one log w for the side and an add per line, and two
values compare by sign and then log: no EXP. Today (freezonenative.py) every line evaluated away from the columns
where it is anchored is one EXP (EVALX).

For each stretch (freezoneedge.py's trace), at each column where the native code evaluates its lines (the stretch's
ends, and both sides of each cut), this counts:
  now     the evaluations: a line away from its anchors (a window line: its span's ends; the side's own: its
          on-screen columns' ends), one EXP each;
  logs    sign and log: one log w per side whose level lines are evaluated there; sloped lines one EXP each;
and what still needs a value in fixed point: each cut (a crossing or a near-tie: the two lines at both ends), each
face's rows (top and bottom at both ends: in sign and log, a table could give the row).

    python3 examples/stellar/freezonelog.py [pose ...]       # (default: the 14 slowest poses profiled)
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import freezonenative as F, freezoneedge as G

SLOW = [238, 234, 230, 243, 272, 276, 274, 35, 36, 74, 57, 296, 44, 24]


def count(fmt, zb, offs, pose):
    px, py, a, z, E = pose
    fr = G.Frame(); fr.trace = []
    G.render(fmt, zb, offs, z, px, py, a, E, fr)
    st = dict(stretches=0, columns=0, now=0, logs=0, sloped=0, cuts=0, faces=fr.st.get("faces", 0))
    for lo, hi, slo, shi, kl, kh, win_lines, own, ps in fr.trace:
        st["stretches"] += 1
        cols = sorted({c for a_, b_ in ps for c in (a_, b_)})            # where the lines are evaluated
        st["cuts"] += len(ps) - 1
        lines = [(L, (slo, shi)) for L in win_lines] + [(L, (kl, kh)) for L in own]
        # an opening's far lines only when they are lines of their own (a lintel or step: native's 6 lines)
        lines = [(L, anc) for i, (L, anc) in enumerate(lines)
                 if not (i >= 4 and (L.Y0, L.Y1) in {(own[0].Y0, own[0].Y1), (own[1].Y0, own[1].Y1)})]
        for c in cols:
            st["columns"] += 1
            sides = set()
            for L, anc in lines:
                if L.side is None or c in anc: continue                 # a constant, or anchored here: no work
                st["now"] += 1
                if L.level: sides.add(L.side)
                else: st["sloped"] += 1
            st["logs"] += len(sides)
    return st


if __name__ == "__main__":
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    idxs = [int(v) for v in sys.argv[1:]] or SLOW
    tot = {}
    for i in idxs:
        st = count(fmt, zb, offs, poses[i])
        for k, v in st.items(): tot[k] = tot.get(k, 0) + v
    n = len(idxs)
    print(f"{n} poses, per frame: {tot['stretches'] / n:.1f} stretches, {tot['columns'] / n:.1f} evaluation columns")
    print(f"  now:            {tot['now'] / n:6.1f} line evaluations (an EXP each)")
    print(f"  sign and log:   {tot['logs'] / n:6.1f} log w (one per side per column) + {tot['sloped'] / n:.1f} sloped lines' EXPs")
    print(f"  still fixed:    {tot['cuts'] / n:6.1f} cuts (2 lines at 2 ends each), {tot['faces'] / n:.1f} faces (4 rows each)")
