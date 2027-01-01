#!/usr/bin/env python3
"""Line values and span depths through the same lens, on the worst poses. Per stretch, each of its lines at the
stretch's two end columns: free where the value is stored (a window line at its span's ends, a side's own lines
at the side's clipped ends, flat lines and constants), else an evaluation (EVALX: one EXP). Counted: free against
evaluated, by kind of line (window's top / bottom, the side's own); and repeats: the same line at the same column
evaluated again in the frame (what a per-frame value cache would remove). Side setup (DEPTH): the sides and their
lines, against the lines the frame's faces, children and creases use.

    python3 examples/stellar/freezonevalues.py
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "near")
import freezonestore as S, freezonenative as F, freezonefacts as FF, freezonecost as FC

EVAL = 290                                                    # an EVALX (EXP 152 and its setup), from the profile


def main():
    lv = FF.Level()
    for zi, s in enumerate(lv.sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    for i in (238, 237, 74, 35):
        px, py, a, z, E = P[i]
        S.WL = []; _, prog = S.render(lv.fmt, lv.zb, lv.offs, z, px, py, a, E); wl = S.WL; S.WL = None
        free = dict(win=0, own=0); ev = dict(win=0, own=0); seen = {}; rep = 0
        sides = lines_all = lines_used = 0
        for (zi, entry, sv), win in zip(prog, wl):
            for g, o, sts in sv:
                if o != "drawn": continue
                sides += 1; used = set()
                for st in sts:
                    if len(st) == 2 and st[1] == "miss": continue
                    si, lft, rgt = st[0][1], st[0][2], st[0][3]
                    ls = FF.stretch_lines(lv, g, entry, si)
                    _, need = FC.stretch_info(lv, g, entry, si, st)
                    used |= {L for L in need if isinstance(L, tuple) and L[0] == g}
                    lo0, hi0 = win[si]
                    # the stretch's columns: the side's where it is bounded by the side ("side"), else the span's
                    for end, bound, col in ((0, lft, lo0), (1, rgt, hi0)):
                        for L in ls:
                            if not isinstance(L, tuple): continue             # a constant: flat, free
                            kind = "own" if L[0] == g else "win"
                            anchored = (kind == "own" and bound == "side") or (kind == "win" and bound == "span")
                            if anchored: free[kind] += 1; continue
                            ev[kind] += 1
                            key = (L, zi, si, end, bound)                      # (the column: this stretch's end)
                            ck = (L, col if bound == "span" else ("side", g, end))
                            if ck in seen: rep += 1
                            seen[ck] = 1
                nl = 4 if lv.rec[g][2] != 0xFF else 2
                lines_all += nl; lines_used += min(nl, len(used))
        tev = sum(ev.values()); tfr = sum(free.values())
        print(f"pose {i} (zone {z}): stretch-end values {tev + tfr}: free {tfr} (window lines {free['win']}, own {free['own']}),"
              f" evaluated {tev} (window lines {ev['win']}, own {ev['own']}); repeats {rep} (~{rep * EVAL:,} cycles)")
        print(f"    side setup: {sides} sides, {lines_all} lines set up, {lines_used} used by faces, children or creases"
              f" ({lines_all - lines_used} set up for comparisons only)")


if __name__ == "__main__":
    main()
