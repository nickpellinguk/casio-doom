#!/usr/bin/env python3
"""What stored order facts would leave of the spans work in the slowest frames, and how big the table is.

An order fact, per camera zone and pair of lines: which of "p above q" and "q above p" can ever be seen (in one
column, from any eye in the zone). With the eye X, a nearer point Q (of q) and a farther P (of p) collinear in
plan, X = Q + beta (Q - P), P appears above Q iff  X_h - alpha Q_h + beta P_h > 0  (alpha = 1 + beta): linear in
freezonefacts.py's substituted variables, so each is one LP (four per pair: either line nearer, either order).
A pair with one possible order needs no comparison at runtime; one with both is compared (and may cross).

Costing (the slowest walk poses): the native spans labels' cycles (profiled, LOG / EXP / MUL charged to their
callers) scaled by what each one's driving count becomes when the facts decide:
  values   (VALS2, VALS, EVALX, EVALX0 and their EXPs)  by the line ends still needed: lines in an undecided pair,
           or bounding a drawn face, a child or a crease;
  choices  (PIECE0, PIECE, TIE, SCMP, ADIF)             by the pairs still undecided;
  cuts, the span loop, records (CROSS2, PUSHI, SPANS2, EREC)   unchanged (the true crossings remain).
Line setup (DEPTH, OWNL) by the lines of drawn sides still needed. The counts come from the frustum model.

The table as a cache: facts for the keys (camera zone, pair) the sampled walk meets; a key not stored falls back
to the runtime comparison (correct, only slower). Reported: keys against samples, and the fallback rate on
held-out views for each table.

    python3 examples/stellar/freezonecost.py [views per zone for validation and the table] (default 100)
"""
import os, sys, math, json, pickle, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "frustum"); os.environ.setdefault("CLIPRULE", "none")
import numpy as np
from scipy.optimize import linprog
import freezonefacts as FF, freezonestore as S

CONSTS = ("MID", "TOP", "BOT")
SLOW = (237, 238, 74, 35)


def order_lp(Z, near, far, above):
    """Can the far line's point appear above (above=True) / below the near line's, from some eye in Z?"""
    (C, D), (A, B) = near, far
    hs, (e0, ex, ey), poly = Z
    dmax = max(math.hypot(x - P[0], y - P[1]) for x, y in poly for P in (A, B, C, D)) + FF.TOL_XY
    k = FF.TAU * dmax
    cols = np.stack([C, D - C, -A, -(B - A)], axis=1)          # X = cols @ (alpha, v, beta, w), its plan rows
    Aub, bub = [], []
    for a, b, c in hs:
        Aub.append(list(a * cols[0] + b * cols[1])); bub.append(c)
    # X_h = e0 + ex X_x + ey X_y; s = X_h - (alpha C_h + v dC_h) + (beta A_h + w dA_h)
    s = ex * cols[0] + ey * cols[1] + np.array([-C[2], -(D[2] - C[2]), A[2], B[2] - A[2]])
    # above: s >= -(k beta + TOL_H)  ->  -s - k beta <= e0 + TOL_H ; below: s <= k beta + TOL_H
    if above: Aub.append(list(-s + np.array([0, 0, -k, 0]))); bub.append(e0 + FF.TOL_H)
    else: Aub.append(list(s + np.array([0, 0, -k, 0]))); bub.append(-e0 + FF.TOL_H)
    e = FF.TOL_S
    Aub += [[-e, -1, 0, 0], [-(1 + e), 1, 0, 0], [0, 0, -e, -1], [0, 0, -(1 + e), 1]]; bub += [0, 0, 0, 0]
    r = linprog(np.zeros(4), A_ub=np.array(Aub, float), b_ub=np.array(bub, float), A_eq=[[1, 0, -1, 0]], b_eq=[1],
                bounds=[(1, None), (None, None), (0, None), (None, None)], method="highs")
    return r.status == 0


class Orders:
    def __init__(self, fa):
        self.fa = fa; self.lv = fa.lv; self.memo = {}; self.lps = 0

    def orders(self, z, p, q):
        """(p above q possible, q above p possible), seen from zone z. "Above": the smaller screen row."""
        key = (z, p, q)
        if key in self.memo: return self.memo[key]
        rk = (z, q, p)
        if rk in self.memo: r = self.memo[rk][::-1]
        else: r = self._orders(z, p, q)
        self.memo[key] = r; return r

    def _orders(self, z, p, q):
        fa, lv = self.fa, self.lv
        if p in CONSTS and q in CONSTS:
            rank = {"TOP": 0, "MID": 1, "BOT": 2}; return (rank[p] < rank[q], rank[q] < rank[p])
        if p in CONSTS:
            r = self._const(z, p, q); return r[::-1]
        if q in CONSTS:
            return self._const(z, q, p)
        if p[0] == q[0]:                                      # one side's lines: the order at each end is fixed
            A, B = lv.seg(p); C, D = lv.seg(q)
            ab = A[2] > C[2] or B[2] > D[2] or fa.cross(z, p, q)
            ba = A[2] < C[2] or B[2] < D[2] or fa.cross(z, p, q)
            return (ab or (A[2] == C[2] and B[2] == D[2]), ba or (A[2] == C[2] and B[2] == D[2]))
        A, B = lv.seg(p); C, D = lv.seg(q)
        if FF.seg3_dist(A, B, C, D) <= FF.TOL_TOUCH: return (True, True)
        Z = fa.eyez(z); self.lps += 4
        pa = order_lp(Z, (C, D), (A, B), True) or order_lp(Z, (A, B), (C, D), False)
        qa = order_lp(Z, (A, B), (C, D), True) or order_lp(Z, (C, D), (A, B), False)
        return (pa, qa)

    def _const(self, z, c, line):
        """(line above c possible, c above line possible)."""
        A, B = self.lv.seg(line); lo, hi = self.fa.eye_range(z)
        hmin, hmax = min(A[2], B[2]), max(A[2], B[2])
        if c == "MID": return (hmax >= lo, hmin <= hi)        # above the horizon: higher than the eye
        if c == "TOP": return (self.fa.cross(z, "TOP", line) or hmax > hi + 1e9, True)
        return (True, self.fa.cross(z, "BOT", line))


def stretch_info(lv, g, entry, si, st):
    """The stretch's lines, and the lines its pieces need for drawing (faces, child, creases)."""
    ls = FF.stretch_lines(lv, g, entry, si)
    need = set()
    for r in st[1:]:
        if r[0] == "cuts": continue
        if r[0] == "wall":
            if r[3]: need |= {r[1], r[2]}
            continue
        for item in r[1:]:
            if item[0] in ("lintel", "step", "child"): need |= {item[1], item[2]}
            elif item[0] == "crease": need |= set(item[1:])
    return ls, need


def main(nper):
    lv = FF.Level(); fa = FF.Facts(lv); od = Orders(fa)
    for zi, s in enumerate(lv.sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    poses = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]

    # --- validation: every observed order at a stretch's two ends must be allowed
    test = S.collect(lv.zones, lv.fmt, lv.zb, lv.offs, nper, 3)
    bad = seen = 0; ex = []
    rng = random.Random(3)
    for z0, prog, _ in test:
        for zi, entry, sv in prog:
            for g, o, sts in sv:
                if o != "drawn": continue
                for st in sts:
                    if st[1] == "miss": continue
                    ls = FF.stretch_lines(lv, g, entry, st[0][1])
                    for i, p in enumerate(ls):
                        for q in ls[i + 1:]:
                            pa, qa = od.orders(z0, p, q)
                            if not (pa and qa): seen += 1
                            if pa and qa: continue
                            # the observed orders need the lines themselves: re-derive from the frame below
    # (orders are checked against the lines' values in check_orders, which re-renders the views)
    bad, checked, ex = check_orders(lv, od, nper)
    print(f"order facts against {len(test)} held-out views: {checked} decided comparisons checked, {bad} wrong"
          + (f"  e.g. {ex}" if ex else ""), flush=True)

    # --- costing at the slowest poses
    R = pickle.load(open("/tmp/claude-0/s/392689776071/scratchpad/mapprof.pkl", "rb"))
    groups = dict(values="VALS2 VALS EVALX EVALX0", choices="PIECE0 PIECE TIE SCMP ADIF",
                  fixed="CROSS2 PUSHI SPANS2 EREC", setup="DEPTH OWNL DRAWPORTAL DRAWSIDE")
    for i in SLOW:
        px, py, a, z, E = poses[i]
        fr = S.Frame(); _, prog = S.render(lv.fmt, lv.zb, lv.offs, z, px, py, a, E, fr)
        ends_all = ends_need = 0; pairs_all = pairs_und = 0; side_lines = side_need = 0
        for zi, entry, sv in prog:
            for g, o, sts in sv:
                if o != "drawn": continue
                needed_side = set()
                for st in sts:
                    if st[1] == "miss": continue
                    ls, need = stretch_info(lv, g, entry, st[0][1], st)
                    und = set()
                    for k, p in enumerate(ls):
                        for q in ls[k + 1:]:
                            pairs_all += 1
                            pa, qa = od.orders(z, p, q)
                            if pa and qa: pairs_und += 1; und |= {p, q}
                    keep = (und | need) & set(ls)
                    ends_all += 2 * len(ls); ends_need += 2 * len(keep)
                    needed_side |= {L for L in keep if isinstance(L, tuple) and L[0] == g}
                nl = 4 if lv.rec[g][2] != 0xFF else 2
                side_lines += nl; side_need += min(nl, len(needed_side))
        r = R[i]; fine = r["fine"]
        def cyc(names):
            ns = names.split(); c = sum(fine.get(n, 0) for n in ns)
            for callee in ("LOG", "EXP", "MUL"):
                cl = r["calls"].get(callee, {}); s_ = sum(cl.values())
                c += sum(fine.get(callee, 0) * m / s_ for caller, m in cl.items() if caller in ns)
            return c
        v, ch, fx, su = (cyc(groups[k]) for k in ("values", "choices", "fixed", "setup"))
        v2, ch2, su2 = v * ends_need / ends_all, ch * pairs_und / pairs_all, su * side_need / side_lines
        before, after = v + ch + fx + su, v2 + ch2 + fx + su2
        print(f"pose {i}: {r['frame']:,} cycles. Spans + line setup {before:,.0f} -> {after:,.0f} (-{before - after:,.0f}):"
              f" values {v:,.0f} -> {v2:,.0f} (line ends {ends_need}/{ends_all}), choices {ch:,.0f} -> {ch2:,.0f}"
              f" (pairs undecided {pairs_und}/{pairs_all}), cuts/loop/records {fx:,.0f} kept, line setup {su:,.0f} ->"
              f" {su2:,.0f} (lines {side_need}/{side_lines}). Frame {r['frame']:,} -> {r['frame'] - before + after:,.0f}",
              flush=True)

    # --- the table as a cache: keys met against samples, the held-out fallback rate
    keys_by = {}
    for n in (25, 50, 100, 200):
        tr = S.collect(lv.zones, lv.fmt, lv.zb, lv.offs, n, 11)
        keys = set()
        for z0, prog, _ in tr:
            for zi, entry, sv in prog:
                for g, o, sts in sv:
                    if o != "drawn": continue
                    for st in sts:
                        if st[1] == "miss": continue
                        ls = FF.stretch_lines(lv, g, entry, st[0][1])
                        for k, p in enumerate(ls):
                            for q in ls[k + 1:]: keys.add((z0,) + tuple(sorted((p, q), key=repr)))
        keys_by[n] = keys
        miss = tot = 0
        for z0, prog, _ in test:
            for zi, entry, sv in prog:
                for g, o, sts in sv:
                    if o != "drawn": continue
                    for st in sts:
                        if st[1] == "miss": continue
                        ls = FF.stretch_lines(lv, g, entry, st[0][1])
                        for k, p in enumerate(ls):
                            for q in ls[k + 1:]:
                                tot += 1; miss += (z0,) + tuple(sorted((p, q), key=repr)) not in keys
        dec = sum(1 for k in keys if not all(od.orders(k[0], k[1], k[2])))
        print(f"table from {n:3d} views/zone: {len(keys):,} keys ({dec:,} decided: one order), held-out lookups"
              f" missing {100 * miss / tot:.2f}%", flush=True)
    print(f"LPs: {od.lps + fa.lps:,}")


def check_orders(lv, od, nper):
    """Re-render held-out views and check each decided pair's order at the stretch's ends."""
    rng = random.Random(3); bad = checked = 0; ex = []
    orig = S.cuts_sym
    cur = {}
    def hook(lines, lo, hi, fr, rec):
        nonlocal bad, checked
        z0 = cur["z"]
        for i, p in enumerate(lines):
            for q in lines[i + 1:]:
                if p is q or p.side == q.side: continue
                pa, qa = od.orders(z0, p.side, q.side)
                if pa and qa: continue
                for c in (lo, hi):
                    d = p.y(c) - q.y(c)
                    if abs(d) < 2: continue                   # (a tie within rounding: no order to check)
                    checked += 1
                    if (d < 0 and not pa) or (d > 0 and not qa):
                        bad += 1
                        if len(ex) < 4: ex.append((z0, p.side, q.side, c, round(d, 1)))
        return orig(lines, lo, hi, fr, rec)
    S.cuts_sym = hook
    try:
        for zi in range(len(lv.zones)):
            for px, py, a, z, E in S.samples(lv.zones, zi, nper, rng):
                cur["z"] = z; S.render(lv.fmt, lv.zb, lv.offs, z, px, py, a, E)
    finally:
        S.cuts_sym = orig
    return bad, checked, ex


if __name__ == "__main__":
    main(int(sys.argv[1]) if sys.argv[1:] else 100)
