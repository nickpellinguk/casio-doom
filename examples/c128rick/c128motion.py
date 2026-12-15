"""Shot 7 as motion prediction: frame 0 whole, then each frame predicted from the one before by block motion
vectors, blocks split from 16x16 down to 2x2 where one vector can't carry them, and what's still wrong sent as
corrected pixels. Exact (every frame ends up equal to its target), so the bytes are what the target costs.

For each candidate vector (dx, dy) in +-R the previous frame is shifted and compared with this one; an integral
image of the matches gives, for any block, how many pixels that vector predicts. A quadtree then picks, bottom
up, leaf (one vector + its misses) or split, whichever costs less:
    leaf: VEC bytes for the vector (0 if (0, 0) and nothing moved) + MISS bytes per wrong pixel
    split: 1/8 byte for the flag + the four children
Only 16x16 blocks where something changed are coded (the rest: one bit, "same as before").
Usage: python3 c128motion.py [R=10]  -> table, out/c128/motion7.png (vectors and misses on a few frames)"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import c128mock as M
import c128plan as P
import c128layers as Ly

SHOT = 7
VEC, MISS, FLAG = 1.0, 1.0, 0.125
SIZES = [16, 8, 4, 2]


def integ(a):
    return np.pad(a.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def boxsum(I, y, x, s):
    return I[y + s, x + s] - I[y, x + s] - I[y + s, x] + I[y, x]


def code_frame(prev, cur, R, minsize=2):
    H, W = cur.shape
    vecs = [(dx, dy) for dy in range(-R, R + 1) for dx in range(-R, R + 1)]
    Iok = []
    for dx, dy in vecs:
        sh = np.full_like(prev, -99)
        ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
        xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
        sh[yd, xd] = prev[ys, xs]
        Iok.append(integ(sh == cur))
    Iok = np.stack(Iok)                                         # (V, H+1, W+1)
    zero = vecs.index((0, 0))
    out = dict(bytes=0.0, leaves=[], miss=0)

    def best(y, x, s):
        c = Iok[:, y + s, x + s] - Iok[:, y, x + s] - Iok[:, y + s, x] + Iok[:, y, x]
        v = int(c.argmax()); m = s * s - int(c[v])
        if c[zero] == c[v]: v = zero                            # prefer no motion when as good
        return v, s * s - int(c[v])

    def rec(y, x, s):
        v, m = best(y, x, s)
        leaf = (0.0 if v == zero else VEC) + MISS * m
        if s > minsize and m > 0:
            h = s // 2; kids = [rec(y + a, x + b, h) for a in (0, h) for b in (0, h)]
            split = FLAG + sum(k[0] for k in kids)
            if split < leaf: return split, sum((k[1] for k in kids), [])
        return leaf + FLAG, [(y, x, s, vecs[v], m)]

    same = integ(prev == cur)
    for y in range(0, H, 16):
        for x in range(0, W, 16):
            out["bytes"] += FLAG
            if boxsum(same, y, x, 16) == 256: continue
            c, leaves = rec(y, x, 16)
            out["bytes"] += c; out["leaves"] += leaves; out["miss"] += sum(l[4] for l in leaves)
    return out


def main():
    R = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
    frames, cls, bg, hb = P.prepare(SHOT)
    bits, ink, paper = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
    under = np.where(bits, ink, paper)
    pics = [np.where(w >= 0, w, under) for w in (P.target(i, c, hb) for i, c in zip(frames, cls))]
    pics = [np.pad(p, ((0, 8), (0, 0)), mode="edge") for p in pics]   # 208 rows: whole 16x16 blocks
    print(f"shot {SHOT}, {len(pics)} frames, vectors +-{R}; leaf = vector {VEC} B + {MISS} B per wrong pixel")
    print("frame  changed px   bytes   blocks 16/8/4/2   wrong px after motion")
    tot = []; shots = []
    for t in range(1, len(pics)):
        ch = int((pics[t] != pics[t - 1]).sum())
        o = code_frame(pics[t - 1], pics[t], R)
        n = {s: sum(1 for l in o["leaves"] if l[2] == s) for s in SIZES}
        tot.append(o["bytes"])
        print(f"{t:5d}  {ch:10d}  {o['bytes']:6.0f}   {n[16]:3d}/{n[8]:3d}/{n[4]:4d}/{n[2]:4d}   {o['miss']:6d}", flush=True)
        if t in (5, 14, 22): shots.append((t, o))
    print(f"\nmean {np.mean(tot):.0f} B/frame after the first (sprite grid earlier: ~1,800), shot {sum(tot) / 1024:.1f} KB + frame 0")
    rows = []
    for t, o in shots:
        a = M.PAL[pics[t][:200]].astype(np.uint8).copy(); b = (a * 0.35 + 160).astype(np.uint8)
        for y, x, s, (dx, dy), m in o["leaves"]:
            col = (0, 160, 0) if (dx, dy) == (0, 0) else (40, 40, 220)
            cv2.rectangle(b, (x, y), (x + s - 1, y + s - 1), col, 1)
        rows.append(np.hstack([a, b]))
    cv2.imwrite(os.path.join(M.OUT, f"motion{SHOT}.png"),
                cv2.resize(np.vstack(rows)[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))




BND = 0.3                                                       # bytes per cell edge of region outline (chain code)


def regions_frame(prev, cur, R, cell, lam, passes=12):
    """Per cell (cell x cell px) a vector label, grown into regions: each cell takes the vector minimising
    its wrong pixels * MISS + lam * neighbours with another vector (checkerboard ICM, candidates: all vectors).
    -> bytes (vectors per region + outline edges * BND + wrong px * MISS), regions, labels, misses."""
    H, W = cur.shape; Hc, Wc = H // cell, W // cell
    vecs = [(dx, dy) for dy in range(-R, R + 1) for dx in range(-R, R + 1)]
    C = np.zeros((len(vecs), Hc, Wc), np.int32)
    for k, (dx, dy) in enumerate(vecs):
        sh = np.full_like(prev, -99)
        ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
        xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
        sh[yd, xd] = prev[ys, xs]
        C[k] = (sh == cur)[:Hc * cell, :Wc * cell].reshape(Hc, cell, Wc, cell).sum((1, 3))
    miss = cell * cell - C
    zero = vecs.index((0, 0))
    lab = np.where(miss[zero] == miss.min(0), zero, miss.argmin(0))
    yy, xx = np.indices((Hc, Wc))
    for it in range(passes):
        for par in (0, 1):
            nb = np.zeros_like(miss)                            # neighbours carrying each vector
            for sy, sx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                l2 = np.roll(lab, (sy, sx), (0, 1)); ok = np.ones((Hc, Wc), bool)
                if sy == 1: ok[0] = False
                if sy == -1: ok[-1] = False
                if sx == 1: ok[:, 0] = False
                if sx == -1: ok[:, -1] = False
                np.add.at(nb, (l2[ok], yy[ok], xx[ok]), 1)
            deg = nb.sum(0)
            E = MISS * miss + lam * (deg[None] - nb)
            E[zero] -= 1e-3                                     # ties: no motion
            new = E.argmin(0)
            m = (yy + xx) % 2 == par; lab = np.where(m, new, lab)
    edges = int((lab[1:] != lab[:-1]).sum() + (lab[:, 1:] != lab[:, :-1]).sum())
    nreg = 0; nmov = 0
    for v in np.unique(lab):
        n, _ = cv2.connectedComponents((lab == v).astype(np.uint8), connectivity=4)
        nreg += n - 1; nmov += (n - 1) if v != zero else 0
    wrong = int(np.take_along_axis(miss, lab[None], 0).sum())
    return dict(bytes=nmov * VEC + edges * BND + wrong * MISS, regions=nreg, moving=nmov, edges=edges,
                wrong=wrong, lab=lab, vecs=vecs)


def main_regions():
    R = 10
    frames, cls, bg, hb = P.prepare(SHOT)
    bits, ink, paper = Ly.bitmap(bg, np.full((200, 320), -1))[:3]
    under = np.where(bits, ink, paper)
    pics = [np.where(w >= 0, w, under) for w in (P.target(i, c, hb) for i, c in zip(frames, cls))]
    pics = [np.pad(p, ((0, 8), (0, 0)), mode="edge") for p in pics]
    ts = list(range(1, len(pics), 3))
    print(f"regions grown from per-cell vectors; frames {ts}; cost: {VEC} B per moving region, {BND} B per outline "
          f"cell edge, {MISS} B per wrong px")
    print("cell  lambda   bytes/frame   regions (moving)   outline edges   wrong px")
    keep = None
    for cell in (4, 2):
        for lam in (0.5, 2, 4, 8, 16):
            rs = [regions_frame(pics[t - 1], pics[t], R, cell, lam) for t in ts]
            print(f"{cell:4d}  {lam:6.1f}   {np.mean([r['bytes'] for r in rs]):11.0f}   "
                  f"{np.mean([r['regions'] for r in rs]):7.0f} ({np.mean([r['moving'] for r in rs]):4.0f})   "
                  f"{np.mean([r['edges'] for r in rs]):13.0f}   {np.mean([r['wrong'] for r in rs]):8.0f}", flush=True)
            if keep is None or np.mean([r['bytes'] for r in rs]) < keep[0]: keep = (np.mean([r['bytes'] for r in rs]), cell, lam, rs)
    _, cell, lam, rs = keep
    print(f"best: cell {cell}, lambda {lam}")
    rows = []
    rng = np.random.default_rng(1); colours = rng.integers(60, 255, (len(rs[0]['vecs']), 3)).astype(np.uint8)
    zero = rs[0]['vecs'].index((0, 0)); colours[zero] = 235
    for t, r in list(zip(ts, rs))[1:4]:
        a = M.PAL[pics[t][:200]].astype(np.uint8)
        L = np.repeat(np.repeat(r['lab'], cell, 0), cell, 1)[:200]
        b = colours[L]
        edge = np.zeros(L.shape, bool); edge[1:] |= L[1:] != L[:-1]; edge[:, 1:] |= L[:, 1:] != L[:, :-1]
        b[edge] = 0
        rows.append(np.hstack([a, (b * 0.7 + a * 0.3).astype(np.uint8)]))
    cv2.imwrite(os.path.join(M.OUT, f"regions{SHOT}.png"),
                cv2.resize(np.vstack(rows)[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main_regions() if "regions" in sys.argv else main()
