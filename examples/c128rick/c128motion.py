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
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 10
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


if __name__ == "__main__":
    main()
