#!/usr/bin/env python3
"""The span loop and records through the same lens: on the worst poses, SPANS2's iterations (per drawn side, every
span of its window) split into those that find the side (a stretch) and misses (the span and the side's columns
don't overlap: a load, a clip, nothing else); the child-span additions (CHADD, counted in the profile under
PUSHI) and how many merge; the edge records (EREC: two per face). Priced per unit from pose 238's profile.

    python3 examples/stellar/freezonespanloop.py
"""
import os, sys, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "near")
import numpy as np
import freezonestore as S, freezonenative as F


def main():
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for zi, s in enumerate(sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    R = pickle.load(open("/tmp/claude-0/s/392689776071/scratchpad/mapprof.pkl", "rb"))
    for i in (238, 237, 74, 35):
        px, py, a, z, E = P[i]
        S.WL = []; fr = S.Frame(); _, prog = S.render(fmt, zb, offs, z, px, py, a, E, fr); wl = S.WL; S.WL = None
        it = hit = miss = sides = 0; lead = trail = mid = 0; spans_per = []; child = 0
        for (zi, entry, sv), win in zip(prog, wl):
            for g, o, sts in sv:
                if o != "drawn": continue
                sides += 1; it += len(sts); spans_per.append(len(win))
                flags = [not (len(r) == 2 and r[1] == "miss") for r in sts]
                hit += sum(flags); miss += len(flags) - sum(flags)
                if any(flags):
                    f0 = flags.index(True); f1 = len(flags) - 1 - flags[::-1].index(True)
                    lead += f0; trail += len(flags) - 1 - f1; mid += sum(1 for f in flags[f0:f1 + 1] if not f)
                for r in sts:
                    if len(r) == 2 and r[1] == "miss": continue
                    child += sum(1 for x in r[1:] if x and x[0] == "open" and any(y[0] == "child" for y in x[1:]))
        r = R[i]; fine = r["fine"]; hits = r["hits"]
        sp = fine.get("SPANS2", 0); pu = fine.get("PUSHI", 0); er = fine.get("EREC", 0)
        per_it = sp / it
        print(f"pose {i} (zone {z}): {sides} drawn sides x their windows' spans = {it} SPANS2 iterations ({np.mean(spans_per):.1f}"
              f" spans a window): {hit} stretches, {miss} misses (before the first stretch {lead}, after the last {trail},"
              f" between {mid})")
        print(f"    SPANS2 {sp:,} = {per_it:,.0f} an iteration; misses cost ~{miss * per_it:,.0f} ({miss * per_it / r['frame']:.1%});"
              f" starting at the first overlapping span and stopping after the last leaves {mid} misses"
              f" (saving ~{(lead + trail) * per_it:,.0f}, {(lead + trail) * per_it / r['frame']:.1%})")
        print(f"    PUSHI + CHADD {pu:,} for {child} child pieces ({fr.st.get('child windows', 0)} child windows);"
              f" EREC {er:,} for {hits.get('EREC', 0)} records ({er / max(1, hits.get('EREC', 1)):,.0f} each)")


if __name__ == "__main__":
    main()
