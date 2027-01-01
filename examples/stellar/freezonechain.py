#!/usr/bin/env python3
"""The store for one window (default: zone 7's chain, openings 38-40), measured view-independently.

Eyes on grids in the zone (spacing h, at least 8 from walls), the eye at the walk's height (floor + 41). Rays
through the window: the intervals between vertex directions whose stack starts with one of its openings, each
sampled at a column's spacing (freezonecells.Vert). Three candidates per eye:
  A   the ordered picture: per interval (merged when equal), its stack and the faces it shows (side, kind),
      as a set over its columns;
  A0  the plan picture: the stacks only (the vertical part left to runtime);
  B   the visible set: the sides showing a face anywhere through the window.
Per candidate and h: distinct cells, their bytes plain (a byte per side id, one per entry), and delta-coded
along a path through the grid (each cell: the entries removed and added against its neighbour's, a byte each
plus 2): the store's sharing.

    python3 examples/stellar/freezonechain.py [zone [openings ...]]
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import freezonecells as C


def pictures(vt, px, py, E, win):
    A, A0, B = [], [], set()
    for (lo, hi), rs in vt.rays(px, py):
        if not rs or not rs[0] or rs[0][0][0] not in win: continue
        stack = tuple(g for g, _, _ in rs[0])
        faces = frozenset(f for h in rs for f in vt.column(h, E)[0])
        B |= {g for g, _ in faces}
        ent = (stack, tuple(sorted(faces)))
        if not A or A[-1] != ent: A.append(ent)
        if not A0 or A0[-1] != stack: A0.append(stack)
    return tuple(A), tuple(A0), frozenset(B)


def size(p, kind):
    if kind == "B": return len(p) + 1
    if kind == "A0": return sum(len(s) + 1 for s in p)
    return sum(len(s) + 1 + 2 * len(f) + 1 for s, f in p)


def items(p, kind):
    if kind == "B": return set(p)
    return set(enumerate(p)) if False else set(p)


def main(zi, win):
    vt = C.Vert()
    floor = vt.zones[zi]["floor"]; floor = floor[0] if isinstance(floor, (tuple, list)) else floor
    E = floor + 41
    for h in (16.0, 8.0, 4.0, 2.0):
        pts = vt.grid(zi, h)
        pics = {"A": {}, "A0": {}, "B": {}}; seq = {k: [] for k in pics}
        for x, y in pts:
            a, a0, b = pictures(vt, x, y, E, win)
            for k, p in (("A", a), ("A0", a0), ("B", b)):
                pics[k][p] = pics[k].get(p, 0) + 1; seq[k].append(p)
        out = [f"h = {h:4.1f}: {len(pts):5d} eyes;"]
        for k in ("A", "A0", "B"):
            ds = pics[k]; plain = sum(size(p, k) for p in ds)
            # delta: cells in the grid's order (columns of y), each against the previous distinct one
            dl = 0; prev = None; seen = set()
            for p in seq[k]:
                if p in seen: continue
                seen.add(p)
                if prev is None: dl += size(p, k)
                else:
                    a_, b_ = items(prev, k), items(p, k)
                    dl += 2 + sum(size((e,), k) if k != "B" else 1 for e in (a_ - b_) | (b_ - a_))
                prev = p
            ml = np.mean([len(p) for p in ds])
            out.append(f"{k}: {len(ds):5d} cells, {plain:7,} B plain, {dl:6,} B delta (mean {ml:.0f} entries)")
        print("  ".join(out), flush=True)


if __name__ == "__main__" and not os.environ.get("APPLY"):
    a = [int(v) for v in sys.argv[1:]]
    main(a[0] if a else 7, set(a[1:]) if len(a) > 1 else {38, 39, 40})


def reach(vt, px, py, win):
    """Every side (openings invisible ones included) a ray through the window meets before its wall: dense rays."""
    x0, y0, x1, y1 = vt.seg.T
    front = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0) > 0
    ang = np.sort(np.unique(np.round(np.arctan2(vt.vx[:, 1] - py, vt.vx[:, 0] - px), 9)))
    nxt = np.roll(ang, -1); nxt[-1] += 2 * math.pi
    ths = np.concatenate([lo + (hi - lo) * (np.arange(max(1, int((hi - lo) / C.ROW))) + 0.5) / max(1, int((hi - lo) / C.ROW))
                          for lo, hi in zip(ang, nxt)])
    dx, dy = np.cos(ths)[:, None], np.sin(ths)[:, None]
    den = dx * (y1 - y0)[None] - dy * (x1 - x0)[None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((x0 - px) * (y1 - y0) - (y0 - py) * (x1 - x0))[None] / den
        u = ((x0 - px)[None] * dy - (y0 - py)[None] * dx) / den
    hit = (t > 1e-9) & (u >= -1e-6) & (u <= 1 + 1e-6) & front[None]
    out = set()
    for r in range(len(ths)):
        idx = np.nonzero(hit[r])[0]; order = idx[np.argsort(t[r, idx])]
        if not len(order) or order[0] not in win: continue
        for g in order:
            out.add(int(g))
            if vt.kind[g] == 0: break
    return frozenset(out)


def apply(zi, win):
    """The walk's frames in the zone: beyond the eye zone only the reached sides (this eye's own set, and the
    union over its 4-unit cell's corners, as a store would hold); pixels against the full render; cost (fitted)."""
    import json
    os.environ.setdefault("CLIP", "near")
    import freezonestore as S, freezonenative as F, freezonewin as W
    from scipy.optimize import nnls
    vt = C.Vert()
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for z_, s in enumerate(sd):
        for i, t in enumerate(s): S._WALLS[(z_, i)] = t[2] is None
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    Cy = np.array(json.load(open("/tmp/claude-0/s/392689776071/scratchpad/allcyc.json")), float)
    def feats(px, py, a, z, E):
        S.PW = []; img, prog = S.render(fmt, zb, offs, z, px, py, a, E)
        f = sum(W.visit_feats(sv, c) for (_, _, sv), c in zip(prog, S.PW)); S.PW = None
        return img, np.array([1.0] + list(f))
    X = np.array([feats(*p)[1] for p in P]); w, _ = nnls(X, Cy)
    ks = [k for k, p in enumerate(P) if p[3] == zi]
    bad = 0; rows = []; sizes = []
    for k in ks:
        px, py, a, z, E = P[k]; x, y = px / 16, py / 16
        cx, cy = math.floor(x / 4) * 4, math.floor(y / 4) * 4
        vis = frozenset().union(*(reach(vt, cx + dx, cy + dy, win) for dx in (0, 4) for dy in (0, 4)), reach(vt, x, y, win))
        sizes.append(len(vis))
        S.VIS = None; ref, f0 = feats(*P[k])
        S.VIS = vis; img, f1 = feats(*P[k]); S.VIS = None
        d = int((img != ref).sum()); bad += d > 0
        c0, c1 = f0 @ w, f1 @ w
        rows.append((k, Cy[k], Cy[k] * c1 / c0, d))
    line = 0.55 * Cy.max()
    print(f"zone {zi}: {len(ks)} walk frames; reached sides a cell: mean {np.mean(sizes):.0f}; frames with pixels changed {bad}")
    r = np.array([(a_, b_) for _, a_, b_, _ in rows])
    print(f"  native {r[:, 0].mean():,.0f} -> {r[:, 1].mean():,.0f} mean; worst {r[:, 0].max():,.0f} -> {r[:, 1].max():,.0f}"
          f" (line {line:,.0f}); over the line {(r[:, 0] > line).sum()} -> {(r[:, 1] > line).sum()}")
    for k, a_, b_, d in sorted(rows, key=lambda t: -t[1])[:6]:
        print(f"  pose {k}: {a_:,.0f} -> {b_:,.0f} ({b_ / a_:.2f}), pixels changed {d}")


if __name__ == "__main__" and os.environ.get("APPLY") == "1":
    apply(7, {38, 39, 40})


def reach_cells(zi, win):
    vt = C.Vert()
    for h in (16.0, 8.0, 4.0, 2.0):
        pts = vt.grid(zi, h); ds = {}
        for x, y in pts: r = reach(vt, x, y, win); ds[r] = ds.get(r, 0) + 1
        print(f"  reached sets, h = {h}: {len(ds)} cells, mean {np.mean([len(d) for d in ds]):.0f} sides,"
              f" union {len(frozenset().union(*ds))}", flush=True)


if __name__ == "__main__" and os.environ.get("APPLY") == "2":
    reach_cells(7, {38, 39, 40})
