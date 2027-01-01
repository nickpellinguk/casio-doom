#!/usr/bin/env python3
"""Span fragmentation behind chains of openings: how much of a slow frame comes from a zone's window arriving as
several adjacent spans (one per opening of a chain in front, bounded by different lines), and what a virtual
window (the chain as one opening, one span) would save.

Per visit, the window's adjacent-span boundaries (a span ending at column k, the next starting at k + 1); each
drawn side whose columns cross one has an extra stretch there, costed as the visit's stretch-related cycles
(fitted, freezonewin) per stretch. Also the chains: runs of consecutive drawn openings in a zone's boundary.

    python3 examples/stellar/freezonevirt.py
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "near")
import numpy as np
from scipy.optimize import nnls
import freezonestore as S, freezonenative as F, freezonewin as W, freezone as FZ
from freezonefacts import S_sides


def chains(fmt, zones_n, lv):
    sb = fmt["sb"]; out = []
    for zi in range(zones_n):
        ss = S_sides(lv, zi); n = len(ss)
        op = [sb[FZ.SIDE_BYTES * g + 4] != 0xFF for g in ss]
        if all(op) or not any(op): continue
        k0 = next(i for i in range(n) if not op[i])
        run = []
        for i in range(1, n + 1):
            g = ss[(k0 + i) % n]
            if op[(k0 + i) % n]: run.append(g)
            elif run:
                if len(run) > 1: out.append((zi, tuple(run)))
                run = []
    return out


def main():
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for zi, s in enumerate(sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    class LV: pass
    lv = LV(); lv.zb, lv.offs = zb, offs
    ch = chains(fmt, len(zones), lv)
    print("chains of two or more adjacent openings:", "; ".join(f"zone {z}: {c} -> zones {[fmt['sb'][FZ.SIDE_BYTES * g + 4] for g in c]}" for z, c in ch))
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    C = np.array(json.load(open("/tmp/claude-0/s/392689776071/scratchpad/allcyc.json")), float)
    frames = []
    for px, py, a, z, E in P:
        S.TAGS, S.PW, S.WL = [], [], []
        _, prog = S.render(fmt, zb, offs, z, px, py, a, E)
        frames.append([(zi, sv, c, wl, W.visit_feats(sv, c)) for (zi, _, sv), c, wl in zip(prog, S.PW, S.WL)])
        S.TAGS = S.PW = S.WL = None
    X = np.array([[1.0] + list(sum(v[4] for v in vs)) for vs in frames]); w, _ = nnls(X, C); pred = X @ w
    iw = [W.FEAT.index(k) for k in ("crossings", "faces", "children", "columns")]
    line = 0.55 * C.max(); saved = np.zeros(len(P)); extra = np.zeros(len(P))
    for k, vs in enumerate(frames):
        for zi, sv, c, wl, f in vs:
            bds = [hi for (lo, hi), (lo2, hi2) in zip(wl, wl[1:]) if hi + 1 == lo2]
            if not bds or not f[W.FEAT.index("stretches")]: continue
            per = sum(f[i] * w[1 + i] for i in iw if W.FEAT[i] != "columns") / f[W.FEAT.index("stretches")]
            n_extra = 0
            for g, o, sts in sv:
                if o != "drawn": continue
                live = [rec[0][1] for rec in sts if not (len(rec) == 2 and rec[1] == "miss")]
                n_extra += sum(1 for si in live if si + 1 in live and wl[si][1] + 1 == wl[si + 1][0])
            extra[k] += n_extra; saved[k] += n_extra * per
    saved *= C / pred
    over = C > line
    print(f"frames over the line ({line:,.0f}): {over.sum()}; extra stretches from adjacent spans: mean {extra[over].mean():.0f} a frame"
          f" (all frames {extra.mean():.0f}); their cost: mean {(saved[over] / C[over]).mean():.0%} of the frame")
    after = C - saved
    print(f"  with every chain a virtual window (an upper bound): slowest {after.max():,.0f} (was {C.max():,.0f}); frames over the"
          f" old line {(after > line).sum()}; mean {after.mean():,.0f} (was {C.mean():,.0f})")
    for q in (238, 237, 74, 35):
        print(f"  pose {q} (zone {P[q][3]}): {C[q]:,.0f} -> {after[q]:,.0f} ({saved[q] / C[q]:.0%} saved, {extra[q]:.0f} extra stretches)")


if __name__ == "__main__":
    main()
