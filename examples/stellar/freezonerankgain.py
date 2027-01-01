#!/usr/bin/env python3
"""What order ranks can save in the native renderer, exactly in its terms, on the worst poses. The native code
compares per face (wall: top of T, Lc, bottom of B, Lf; opening: its open part, lintel, step: FACES), so a rank
helps only by showing a line never wins a face's pair: its values are then not needed. Per stretch, the lines
needed: each active face's pair winners where the ranks differ, both where they tie (constants tie). Saved:
evaluations of unneeded lines at ends where they are not already stored (EVALX, one EXP), and the setup (DEPTH:
two EXP) of a side's own lines needed in none of its stretches. Less the rank reads (RANKC a line per stretch).

    python3 examples/stellar/freezonerankgain.py
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "near")
import io, contextlib
import freezonestore as S, freezonefacts as FF, freezoneorder as FO

EVAL, SETUP, RANKC = 290, 400, 40
WALL = [((0, 3), (1, 2))]
OPEN = [((0, 3), (1, 2)), ((0, 5), (1, 3)), ((0, 2), (1, 4))]
FRAME = {238: 1_838_510, 237: 1_823_156, 74: 1_366_176, 35: 1_566_010}


def main():
    lv = FF.Level()
    for zi, s in enumerate(lv.sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    ranks = {}
    for i in (238, 237, 74, 35):
        px, py, a, z, E = P[i]
        if z not in ranks:
            with contextlib.redirect_stdout(io.StringIO()): ranks[z] = FO.rank_table(z)
        rk = ranks[z]
        S.WL = []; _, prog = S.render(lv.fmt, lv.zb, lv.offs, z, px, py, a, E); S.WL = None
        ev_all = ev_saved = 0; set_all = set_saved = 0; reads = 0
        for zi, entry, sv in prog:
            for g, o, sts in sv:
                if o != "drawn": continue
                wall = lv.rec[g][2] == 0xFF
                h = [lv.hts[x] for x in lv.rec[g][7:15]] if hasattr(lv, "hts") else None
                faces = WALL if wall else OPEN
                own_needed = set()
                for st in sts:
                    if len(st) == 2 and st[1] == "miss": continue
                    si, lft, rgt = st[0][1], st[0][2], st[0][3]
                    T, B = entry[si][0], entry[si][1]
                    ls = [T, B, (g, 0), (g, 1)] + ([] if wall else [(g, 2), (g, 3)])
                    active = [0] if wall else [0] + [f for f in (1, 2) if any(
                        r[0] == "open" and any(x[0] == ("lintel", "step")[f - 1] for x in r[1:]) for r in st[1:])]
                    need = set()
                    for f in active:
                        for pi, (x, y) in enumerate(faces[f]):
                            p, q = ls[x], ls[y]
                            rp, rq = rk.get(p), rk.get(q)
                            if rp is None or rq is None or rp == rq: need |= {x, y}
                            elif pi == 0: need.add(x if rp > rq else y)   # the top: the lower line (higher rank)
                            else: need.add(x if rp < rq else y)           # the bottom: the upper line
                    reads += len(ls)
                    for end, bound in ((0, lft), (1, rgt)):
                        for k, L in enumerate(ls):
                            if not isinstance(L, tuple): continue
                            anchored = (L[0] == g and bound == "side") or (L[0] != g and bound == "span")
                            if anchored: continue
                            ev_all += 1; ev_saved += k not in need
                    own_needed |= {k for k in need if k >= 2}
                n_own = 2 if wall else 4
                set_all += n_own; set_saved += n_own - len(own_needed)
        gain = ev_saved * EVAL + set_saved * SETUP - reads * RANKC
        print(f"pose {i} (zone {z}): evaluations {ev_all}, unneeded {ev_saved}; own lines set up {set_all}, needed in no"
              f" stretch {set_saved}; rank reads {reads}: net ~{gain:,.0f} cycles ({gain / FRAME[i]:.1%})")


if __name__ == "__main__":
    main()
