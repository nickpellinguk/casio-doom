#!/usr/bin/env python3
"""Which windows make the slow frames slow: each frame's native cycles attributed to its zone visits by a fitted
cost model, and the visits grouped by window.

Native cycles: every walk pose rendered by the native renderer (freezonenative, fxbench), from
scratchpad allcyc.json. Model: freezonestore's symbolic program (near clip: pixel-identical to the native
renderer's model), per visit: side entries, projected sides, drawn sides, stretches, stretch columns, pair tests
(the lines' pairs per stretch), crossings, pieces, faces, child windows; a frame's cycles = a constant plus the
sum over visits of the counts times unit costs, fitted (non-negative least squares) over the walk.

A window is (eye zone, the eye-zone opening the visit comes through); visits reached through more than one are
"mixed"; the eye zone's own visit is "own". The line: 0.55 of the slowest frame. For the frames over it: how the
excess above the line is spread over windows, and how few windows cover most of it.

    python3 examples/stellar/freezonewin.py [cycles.json]
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "near")
import numpy as np
from scipy.optimize import nnls
import freezonestore as S, freezonenative as F

FEAT = ("sides", "projected", "drawn", "stretches", "columns", "pair tests", "crossings", "pieces", "faces", "children")


def visit_feats(sv, cols):
    f = dict.fromkeys(FEAT, 0); f["columns"] = cols
    for g, o, sts in sv:
        if o == "skipped": continue                           # (a stored visible set: not tested at all)
        f["sides"] += 1
        if o != "away": f["projected"] += 1
        if o != "drawn": continue
        f["drawn"] += 1
        for rec in sts:
            if len(rec) == 2 and rec[1] == "miss": continue
            f["stretches"] += 1
            nl = 4 if any(r[0] == "wall" for r in rec[1:] if isinstance(r, tuple) and r) else 7
            f["pair tests"] += nl * (nl - 1) // 2
            for r in rec[1:]:
                if r[0] == "cuts": f["crossings"] += sum(len(x) for x in r[1]); continue
                f["pieces"] += 1
                if r[0] == "wall": f["faces"] += bool(r[3])
                else:
                    f["faces"] += sum(1 for x in r[1:] if x[0] in ("lintel", "step"))
                    f["children"] += sum(1 for x in r[1:] if x[0] == "child")
    return np.array([f[k] for k in FEAT], float)


def main(cyc_path):
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for zi, s in enumerate(sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    C = np.array(json.load(open(cyc_path)), float)
    frames = []
    for px, py, a, z, E in P:
        S.TAGS, S.PW = [], []
        _, prog = S.render(fmt, zb, offs, z, px, py, a, E)
        vs = [(zi, t, visit_feats(sv, c)) for (zi, _, sv), t, c in zip(prog, S.TAGS, S.PW)]
        S.TAGS = S.PW = None
        frames.append(vs)
    X = np.array([[1.0] + list(sum(v[2] for v in vs)) for vs in frames])
    w, _ = nnls(X, C)
    pred = X @ w; err = (pred - C) / C
    print("unit costs (cycles):", f"frame {w[0]:,.0f};", "; ".join(f"{k} {u:,.0f}" for k, u in zip(FEAT, w[1:])))
    print(f"fit: error mean {np.mean(np.abs(err)):.1%}, 90% {np.percentile(np.abs(err), 90):.1%}, max {np.max(np.abs(err)):.1%}")
    if os.environ.get("CHAINS") == "1":                       # a chain of adjacent openings counts as one window
        import freezonevirt as V
        class LV: pass
        lv = LV(); lv.zb, lv.offs = zb, offs
        cid = {g: c for z, c in V.chains(fmt, len(zones), lv) for g in c}
        frames = [[(zi, frozenset(cid.get(g, g) for g in t), f) for zi, t, f in vs] for vs in frames]
    line = 0.55 * C.max(); over = np.nonzero(C > line)[0]
    print(f"native: mean {C.mean():,.0f}, slowest {C.max():,.0f} (pose {int(C.argmax())}); line {line:,.0f}: {len(over)} frames over it"
          f" (in zones {sorted(set(P[k][3] for k in over))})")
    excess = {}; tot_ex = 0; per_frame = []
    for k in over:
        z = P[k][3]; scale = C[k] / pred[k]                   # (the fit's residual spread over the visits)
        cost = {}
        for zi, t, f in frames[k]:
            key = (z, "own") if zi == z and not t else (z, next(iter(t))) if len(t) == 1 else (z, "mixed")
            cost[key] = cost.get(key, 0) + scale * (f @ w[1:])
        ex = C[k] - line; tot_ex += ex
        big = max((kk for kk in cost if kk[1] not in ("own", "mixed")), key=cost.get, default=None)
        per_frame.append((k, C[k], cost.get(big, 0) / C[k] if big else 0, big, cost.get((z, "mixed"), 0) / C[k], cost.get((z, "own"), 0) / C[k]))
        for kk, v in cost.items(): excess[kk] = excess.get(kk, 0) + v * ex / C[k]   # excess shared pro rata
    rank = sorted(excess.items(), key=lambda kv: -kv[1])
    cum = np.cumsum([v for _, v in rank]) / tot_ex
    print(f"excess over the line, {tot_ex:,.0f} cycles in all; windows carrying it: {len(rank)}")
    for n_ in (1, 3, 5, 10, 20):
        if n_ <= len(rank): print(f"  top {n_:2d} windows: {cum[n_ - 1]:.0%}")
    print("  top windows:", "; ".join(f"zone {z} via {g}: {v / tot_ex:.0%}" for (z, g), v in rank[:12]))
    pf = np.array([r[2] for r in per_frame])
    print(f"per frame over the line: its biggest single window's share of the frame: mean {pf.mean():.2f}, min {pf.min():.2f};"
          f" mixed visits {np.mean([r[4] for r in per_frame]):.2f}; eye zone's own {np.mean([r[5] for r in per_frame]):.2f}")
    need = np.array([(r[1] - line) / r[1] for r in per_frame])
    print(f"  share each frame must lose to reach the line: mean {need.mean():.2f}, max {need.max():.2f};"
          f" frames whose biggest window holds more than that: {(pf > need).sum()} of {len(pf)}")
    for r in sorted(per_frame, key=lambda r: -r[1])[:8]:
        print(f"  pose {r[0]:3d}: {r[1]:,.0f}, biggest window {r[3]} {r[2]:.2f}, mixed {r[4]:.2f}, own {r[5]:.2f}, must lose {(r[1] - line) / r[1]:.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if sys.argv[1:] else "/tmp/claude-0/s/392689776071/scratchpad/allcyc.json")
