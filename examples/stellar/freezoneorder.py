#!/usr/bin/env python3
"""Stored order facts priced for the worst frames: a table restricted to one eye zone (default 7), keyed by pair of
sides (or a side and a screen constant), each entry a mask of the pair's line orders (2 bits a line pair: undecided,
p above, q above), so one lookup per stretch settles its decided comparisons. A key not in the table falls back to
comparing at runtime (correct, slower), so any subset is a valid table.

Keys: those met in n sampled views of the zone (n = 25 .. 400); bytes: 2 a key + 4 for the mask (16 line pairs
at most between two sides' four lines; constants fewer), and per zone an index.
Saving on the zone's slowest profiled poses (freezonecost's method: values by the line ends still needed, choices
by the pairs still undecided, line setup by the drawn sides' lines still needed; cuts, the span loop and records
kept), less LOOKUP cycles per stretch for the table search.

    python3 examples/stellar/freezoneorder.py [zone]
"""
import os, sys, json, pickle, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "frustum"); os.environ.setdefault("CLIPRULE", "none")
import numpy as np
import freezonefacts as FF, freezonestore as S, freezonecost as FC

LOOKUP = 300
POSES = {7: (237, 238), 23: (74,), 15: (35,)}


def owner(L):
    return L[0] if isinstance(L, tuple) else L                 # a side id, or "MID" / "TOP" / "BOT"


def keyof(p, q):
    return tuple(sorted((owner(p), owner(q)), key=repr))


def stretches(lv, prog):
    for zi, entry, sv in prog:
        for g, o, sts in sv:
            if o != "drawn": continue
            for st in sts:
                if st[1] == "miss": continue
                yield g, entry, st


def main(zone):
    lv = FF.Level(); fa = FF.Facts(lv); od = FC.Orders(fa)
    for zi, s in enumerate(lv.sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    R = pickle.load(open("/tmp/claude-0/s/392689776071/scratchpad/mapprof.pkl", "rb"))
    groups = dict(values="VALS2 VALS EVALX EVALX0", choices="PIECE0 PIECE TIE SCMP ADIF",
                  fixed="CROSS2 PUSHI SPANS2 EREC", setup="DEPTH OWNL DRAWPORTAL DRAWSIDE")
    rng = random.Random(5)
    views = S.samples(lv.zones, zone, 400, rng)
    frames = {i: S.render(lv.fmt, lv.zb, lv.offs, zone, *poses[i][:3], poses[i][4])[1] for i in POSES.get(zone, ())}
    # all keys with a decided pair, over every sampled view (ordered: the first n views give the n-table)
    first = {}
    for n_, (px, py, a, z, E) in enumerate(views):
        _, prog = S.render(lv.fmt, lv.zb, lv.offs, zone, px, py, a, E)
        for g, entry, st in stretches(lv, prog):
            ls = FF.stretch_lines(lv, g, entry, st[0][1])
            for i, p in enumerate(ls):
                for q in ls[i + 1:]:
                    if owner(p) == owner(q): continue            # one side's own lines: fixed by the build
                    k = keyof(p, q)
                    if k not in first and not all(od.orders(zone, p, q)): first[k] = n_
    print(f"zone {zone}: {len(first):,} side-pair keys with a decided line pair over {len(views)} sampled views")
    for n in (25, 50, 100, 200, 400, None):
        table = {k for k, v in first.items() if n is None or v < n}
        by = 6 * len(table) + 64
        out = [f"table from {n if n else 'all'} views: {len(table):5,} keys, {by:7,} B;"]
        for i, prog in frames.items():
            ends_all = ends_need = pairs_all = pairs_und = side_lines = side_need = nst = 0
            for zi, entry, sv in prog:
                for g, o, sts in sv:
                    if o != "drawn": continue
                    needed = set()
                    for st in sts:
                        if st[1] == "miss": continue
                        nst += 1
                        ls, need = FC.stretch_info(lv, g, entry, st[0][1], st)
                        und = set()
                        for k_, p in enumerate(ls):
                            for q in ls[k_ + 1:]:
                                pairs_all += 1
                                if owner(p) == owner(q): continue         # (decided by the build: fixed slot order)
                                pa, qa = od.orders(zone, p, q)
                                if (pa and qa) or keyof(p, q) not in table: pairs_und += 1; und |= {p, q}
                        keep = (und | need) & set(ls)
                        ends_all += 2 * len(ls); ends_need += 2 * len(keep)
                        needed |= {L for L in keep if isinstance(L, tuple) and L[0] == g}
                    nl = 4 if lv.rec[g][2] != 0xFF else 2
                    side_lines += nl; side_need += min(nl, len(needed))
            r = R[i]; fine = r["fine"]
            def cyc(names):
                ns = names.split(); c = sum(fine.get(x, 0) for x in ns)
                for callee in ("LOG", "EXP", "MUL"):
                    cl = r["calls"].get(callee, {}); s_ = sum(cl.values())
                    c += sum(fine.get(callee, 0) * m / s_ for caller, m in cl.items() if caller in ns)
                return c
            v, ch, fx, su = (cyc(groups[k]) for k in ("values", "choices", "fixed", "setup"))
            after = v * ends_need / ends_all + ch * pairs_und / pairs_all + fx + su * side_need / side_lines + LOOKUP * nst
            fr_ = r["frame"] - (v + ch + fx + su) + after
            out.append(f"pose {i}: {r['frame']:,} -> {fr_:,.0f} ({r['frame'] / fr_:.2f}x; undecided {pairs_und}/{pairs_all})")
            if n is None: print(f"    pose {i}: values {v:,.0f} -> {v * ends_need / ends_all:,.0f} (line ends {ends_need}/{ends_all});"
                                f" choices {ch:,.0f} -> {ch * pairs_und / pairs_all:,.0f}; cuts, loop, records {fx:,.0f} kept;"
                                f" line setup {su:,.0f} -> {su * side_need / side_lines:,.0f}; lookups {LOOKUP * nst:,} ({nst} stretches)")
        print("  ".join(out), flush=True)
    print(f"LPs: {od.lps + fa.lps:,}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if sys.argv[1:] else 7)
