#!/usr/bin/env python3
"""A window cache, measured: per zone one special window (an eye-zone opening), whose drawing program (the
symbolic decisions behind it: freezonestore's visits reached only through that opening) is replayed from a cache
while it is unchanged; projection done as normal.

Along the 507-pose walk: per frame, the eye zone's special window's program, compared with the one last recorded
for it (a RAM cache: recorded on every miss). Work behind a window is counted as side entries plus stretch
pieces of its visits; the special window is the opening with the most of it over the walk's frames in that zone.

Costed from the native profile's slowest poses: the decisions a replay skips (spans and pieces, side tests less
projection, child windows, the walk) are 62% of a frame; on a hit that share of the window's work is saved, less
10% for reading the ops; on a miss the frame costs as now plus 5% for recording.

ROM variant: per zone window, the distinct programs over the walk and over sampled eyes and views.

    python3 examples/stellar/freezonecache.py
"""
import os, sys, json, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CLIP", "frustum")
import numpy as np
import freezonestore as S, freezonenative as F

DECIDE = 0.62; READ = 0.10; REC = 0.05
NOW = {237: 1_831_646, 238: 1_847_510, 74: 1_369_638, 35: 1_566_172}


def work(sv):
    return sum(1 + sum(len(r) for r in sts if isinstance(r, tuple)) for g, o, sts in sv)


def frame(fmt, zb, offs, z, px, py, a, E):
    S.TAGS = []
    _, prog = S.render(fmt, zb, offs, z, px, py, a, E)
    tags = S.TAGS; S.TAGS = None
    tot = sum(work(sv) for _, _, sv in prog); byg = {}; mixed = 0
    for (zi, entry, sv), t in zip(prog, tags):
        if len(t) == 1:
            g = next(iter(t)); byg.setdefault(g, []).append((zi, entry, tuple((g2, o, tuple(s)) for g2, o, s in sv)))
        elif t: mixed += work(sv)
    return tot, {g: (tuple(v), sum(work(x[2]) for x in v)) for g, v in byg.items()}, mixed


def main():
    zones, sd, rn, outside, fmt, zb, offs = F.load_level()
    for zi, s in enumerate(sd):
        for i, t in enumerate(s): S._WALLS[(zi, i)] = t[2] is None
    P = [[int(v) for v in p] for p in json.load(open("/tmp/claude-0/e1/poses.json"))]
    F_ = [frame(fmt, zb, offs, z, px, py, a, E) for px, py, a, z, E in P]
    wz = {}
    for (px, py, a, z, E), (tot, byg, mx) in zip(P, F_):
        for g, (_, w) in byg.items(): wz.setdefault(z, {}).setdefault(g, 0); wz[z][g] += w
    special = {z: max(d, key=d.get) for z, d in wz.items()}
    cache = {}; hits = 0; n = 0; cost_now = []; cost_new = []; share = []; rows = []
    for k, ((px, py, a, z, E), (tot, byg, mx)) in enumerate(zip(P, F_)):
        g = special.get(z); prog, w = byg.get(g, ((), 0))
        f = w / tot if tot else 0; share.append(f)
        hit = g is not None and cache.get((z, g)) == prog and prog != ()
        if not hit: cache[(z, g)] = prog
        n += 1; hits += hit
        rows.append((k, z, hit, f))
    share = np.array(share); hit = np.array([r[2] for r in rows])
    # causes: same zone as the previous frame, moved or only turned; and visit-level reuse on misses
    moved = turned = mh = th = 0; reuse = []; last = {}
    for k, ((px, py, a, z, E), (tot, byg, mx)) in enumerate(zip(P, F_)):
        g = special.get(z); prog = byg.get(g, ((), 0))[0]
        if k and P[k - 1][3] == z:
            if (P[k - 1][0], P[k - 1][1]) == (px, py): turned += 1; th += hit[k]
            else: moved += 1; mh += hit[k]
        old = last.get((z, g))
        if old is not None and not hit[k] and prog:
            ws = sum(work(v[2]) for v in prog); keep = sum(work(v[2]) for v in prog if v in set(old))
            reuse.append(keep / ws if ws else 0)
        last[(z, g)] = prog
    print(f"  same-zone frames: only turned {turned} (hit {th}), moved {moved} (hit {mh});"
          f" on misses the window's work in visits unchanged: mean {np.mean(reuse):.2f}, median {np.median(reuse):.2f}")
    print(f"{n} walk frames: special window hit {hits} ({100 * hits / n:.0f}%); its share of the frame's work:"
          f" mean {share.mean():.2f}, on hits {share[hit].mean() if hit.any() else 0:.2f}")
    runs = []; cur = 0
    for h in hit:
        if h: cur += 1
        elif cur: runs.append(cur); cur = 0
    if cur: runs.append(cur)
    print(f"  hit runs: {len(runs)}, mean length {np.mean(runs) if runs else 0:.1f}, longest {max(runs) if runs else 0}")
    # a frame's cost relative to now: hit saves DECIDE * f * (1 - READ); miss adds REC
    rel = np.where(hit, 1 - DECIDE * share * (1 - READ), 1 + REC)
    print(f"  frame cost relative to now: mean {rel.mean():.3f}; best {rel.min():.3f}; the mean speed-up {1 / rel.mean():.2f}x")
    for q in NOW:
        print(f"  pose {q} (zone {P[q][3]}): special window {special.get(P[q][3])}, share {share[q]:.2f},"
              f" {'hit' if hit[q] else 'miss'}: {NOW[q] * rel[q]:,.0f} cycles (now {NOW[q]:,})")
    print(f"  the worst frame stays as now (+{REC:.0%}) whenever it misses: slowest-pose misses {sum(not hit[q] for q in NOW)} of 4")
    # ROM: distinct programs per zone window
    dist = {}
    for (px, py, a, z, E), (tot, byg, mx) in zip(P, F_):
        g = special.get(z)
        if g in byg: dist.setdefault(z, set()).add(byg[g][0])
    nd = sum(len(v) for v in dist.values()); by = sum(len(repr(p)) for v in dist.values() for p in v) // 8
    print(f"ROM: distinct special-window programs over the walk: {nd} (zones {len(dist)}; most {max(len(v) for v in dist.values())});"
          f" roughly {by:,} bytes (a byte per identity)")
    rng = random.Random(3); tot_d = 0; zs = sorted(special)
    for z in zs:
        ds = set()
        for (px, py, a, _, E) in S.samples(zones, z, 60, rng):
            t, byg, _ = frame(fmt, zb, offs, z, px, py, a, E)
            if special[z] in byg: ds.add(byg[special[z]][0])
        tot_d += len(ds)
    print(f"  over 60 sampled eyes and views a zone: {tot_d} distinct programs in {len(zs)} zones ({tot_d / len(zs) / 60:.0%} of samples new)")


if __name__ == "__main__":
    main()
