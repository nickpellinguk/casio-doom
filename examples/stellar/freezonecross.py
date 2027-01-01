#!/usr/bin/env python3
"""Stored crossing facts through the same lens as order facts: on the worst poses, a stretch's line pairs split
into: decided by the order facts (one order: they cannot cross), undecided but unable to cross (the crossing fact's
own contribution), able to cross but not crossing in this frame, and crossing. Priced with the native profile:
a pair test at the choices group's cycles per pair, a crossing at the crossing labels' cycles per crossing. And
the facts' smallest form: per zone, the undecided pairs that can cross, as a bit per pair within the order
ranks' tie classes (only lines of equal rank are ever compared).

    python3 examples/stellar/freezonecross.py
"""
import os, sys, json, pickle, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "frustum"); os.environ.setdefault("CLIPRULE", "none")
import numpy as np
import freezonefacts as FF, freezonestore as S, freezonecost as FC, freezoneorder as FO

CROSSL = "CROSS2 CRDOT CRLIST CRACC"
CHOICE = "PIECE0 PIECE TIE SCMP ADIF"


def main():
    lv = FF.Level(); fa = FF.Facts(lv); od = FC.Orders(fa)
    for zi, s in enumerate(lv.sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    R = pickle.load(open("/tmp/claude-0/s/392689776071/scratchpad/mapprof.pkl", "rb"))
    def cyc(r, names):
        ns = names.split(); c = sum(r["fine"].get(x, 0) for x in ns)
        for callee in ("LOG", "EXP", "MUL"):
            cl = r["calls"].get(callee, {}); s_ = sum(cl.values())
            c += sum(r["fine"].get(callee, 0) * m / s_ for caller, m in cl.items() if caller in ns)
        return c
    for i in (238, 237, 74, 35):
        px, py, a, z, E = poses[i]
        fr = S.Frame(); _, prog = S.render(lv.fmt, lv.zb, lv.offs, z, px, py, a, E, fr)
        n = dict(own=0, order=0, nocross=0, may=0, crossed=0)
        for g, entry, st in FO.stretches(lv, prog):
            ls = FF.stretch_lines(lv, g, entry, st[0][1])
            cut = {frozenset(pq) for r in st[1:] if r[0] == "cuts" for at in r[1] for pq in at}
            for k, p in enumerate(ls):
                for q in ls[k + 1:]:
                    if FO.owner(p) == FO.owner(q): n["own"] += 1; continue
                    pa, qa = od.orders(z, p, q)
                    if not (pa and qa): n["order"] += 1
                    elif frozenset((p, q)) in cut: n["crossed"] += 1
                    elif not fa.cross(z, p, q): n["nocross"] += 1
                    else: n["may"] += 1
        r = R[i]; tot = sum(n.values())
        per_pair = cyc(r, CHOICE) / tot; per_x = cyc(r, CROSSL) / max(1, fr.st.get("crossings", 1))
        print(f"pose {i} (zone {z}): {tot:,} line pairs: one side's own {n['own']}, decided by order {n['order']},"
              f" undecided but cannot cross {n['nocross']}, can cross (not now) {n['may']}, crossing {n['crossed']}"
              f"  [{fr.st.get('crossings', 0)} crossings found]")
        print(f"    a pair test ~{per_pair:,.0f} cycles, a crossing ~{per_x:,.0f}: crossing facts on top of order facts save"
              f" {n['nocross'] * per_pair:,.0f} ({n['nocross'] * per_pair / r['frame']:.1%} of the frame); crossings left"
              f" {cyc(r, CROSSL):,.0f} ({cyc(r, CROSSL) / r['frame']:.1%})")
    # smallest form: per zone, within the order ranks' tie classes, a bit per pair (can cross)
    for z in (7, 23, 15):
        rank = FO.rank_table(z)
        cls = {}
        for L, rk in rank.items(): cls.setdefault(rk, []).append(L)
        pairs = [(p, q) for c in cls.values() for k, p in enumerate(c) for q in c[k + 1:] if FO.owner(p) != FO.owner(q)]
        can = sum(1 for p, q in pairs if fa.cross(z, p, q))
        print(f"  zone {z}: pairs of equal rank {len(pairs):,}, of which can cross {can:,}: {(len(pairs) + 7) // 8:,} B as bits,"
              f" or {2 * can:,} B as a list of the crossing pairs")


if __name__ == "__main__":
    main()
