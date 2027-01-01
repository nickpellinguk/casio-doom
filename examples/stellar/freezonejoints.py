#!/usr/bin/env python3
"""Virtual windows, looked at closely: a chain's window is exactly a polyline (its bounds are the max / min of the
openings' lines), which the span list already holds as adjacent spans; the joints between them split every side
seen across them. A joint is irrelevant to a side where the pieces either side of it are the same (same faces by
the same lines, same child lines): merging there loses nothing. Counted on the worst poses, per drawn side, at
each boundary between adjacent spans (hi + 1 = next lo) that its stretches cross: relevant or irrelevant, and
whether the boundary came from a chain (its two spans' lines belong to different openings of one zone's chain).
Priced at a stretch's overhead (SPANS2 iteration, VALS2, PIECE0 entry, the face records: pose 238's per-entry
cycles).

    python3 examples/stellar/freezonejoints.py
"""
import os, sys, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "near")
import freezonestore as S, freezonenative as F, freezonevirt as V
import numpy as np


def main():
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for zi, s in enumerate(sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    class LV: pass
    lv = LV(); lv.zb, lv.offs = zb, offs
    chain_of = {g: c for z, c in V.chains(fmt, len(zones), lv) for g in c}
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    R = pickle.load(open("/tmp/claude-0/s/392689776071/scratchpad/mapprof.pkl", "rb"))[238]
    per = lambda n: R["fine"].get(n, 0) / max(1, R["hits"].get(n, 1))
    stretch_cost = per("SPANS2") / 4.0 + per("VALS2") + per("PIECE0")      # (SPANS2: ~4 iterations an entry)
    rec_cost = per("EREC")
    print(f"a stretch's overhead ~{stretch_cost:,.0f} cycles + {rec_cost:,.0f} a face record (pose 238's per-entry costs)")
    for i in (238, 237, 74, 35):
        px, py, a, z, E = P[i]
        S.WL = []; _, prog = S.render(fmt, zb, offs, z, px, py, a, E); wl = S.WL; S.WL = None
        n = dict(rel=0, irr=0, irr_chain=0, rel_chain=0); saved = 0
        for (zi, entry, sv), win in zip(prog, wl):
            for g, o, sts in sv:
                if o != "drawn": continue
                live = {st[0][1]: st for st in sts if not (len(st) == 2 and st[1] == "miss")}
                for si in live:
                    if si + 1 not in live or win[si][1] + 1 != win[si + 1][0]: continue
                    a_, b_ = live[si], live[si + 1]
                    last = [r for r in a_[1:] if r[0] != "cuts"][-1]; first = [r for r in b_[1:] if r[0] != "cuts"][0]
                    def strip(r):                                  # a piece's record without the window's own lines
                        return r
                    same = strip(last) == strip(first)
                    ids = lambda T: T[0] if isinstance(T, tuple) else None
                    (T1, B1, _), (T2, B2, _) = entry[si], entry[si + 1]
                    chained = any(ids(x) in chain_of and ids(y) in chain_of and chain_of[ids(x)] == chain_of[ids(y)]
                                  and ids(x) != ids(y) for x, y in ((T1, T2), (B1, B2)))
                    if same:
                        n["irr"] += 1; n["irr_chain"] += chained
                        saved += stretch_cost + rec_cost * sum(1 for x in (last if last[0] != "wall" else ()) if False) \
                                 + rec_cost * (2 if (last[0] == "wall" and last[3]) else 2 * sum(1 for x in last[1:] if x[0] in ("lintel", "step")))
                    else: n["rel"] += 1; n["rel_chain"] += chained
        tot = n["rel"] + n["irr"]
        print(f"pose {i} (zone {z}): {tot} joints crossed by drawn sides: irrelevant {n['irr']} ({n['irr_chain']} from chains),"
              f" relevant {n['rel']} ({n['rel_chain']} from chains); merging the irrelevant ones saves ~{saved:,.0f}"
              f" ({saved / R['frame'] if i == 238 else saved / 1.6e6:.1%})")


if __name__ == "__main__":
    main()
