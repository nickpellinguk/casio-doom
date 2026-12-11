#!/usr/bin/env python3
"""Binary wavelet transform (Haar over GF(2), XOR only) on 1-bit video, against context-coded pixels.

One level along an axis: coarse s[i] = x[2i], detail d[i] = x[2i] ^ x[2i+1]: exactly invertible,
1 bit in, 1 bit out. 2D: rows then columns on the coarse quarter, 3 levels on the 96x64 frame
(convert.py's 95x63 frames, edge-padded), giving LL3 and HL/LH/HH at levels 1..3.

Coded with an ideal context-model binary coder: cost = sum over contexts of n * H(p) plus
0.5 log2(n) per context for learning it (MDL), i.e. what an adaptive arithmetic coder gets.
  pixels intra   JBIG-style: 6 causal neighbours
  pixels inter   4 causal neighbours + 5 pixels of the previous frame around the same place
  bwt intra      a coefficient's band, its parent (same band one level up), left and up neighbours
  bwt inter      the same, on frame XOR previous frame
  bwt inter -L1  lossy: the residual's level-1 details are dropped (closed loop), so changes
                 snap to 2x2 cells; reports the pixels wrong

    python3 examples/rickroll/bwt.py VIDEO [--fps 10] [--dur S] [--gif out.gif]
"""
import argparse, math, os, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import convert as CV

H, W, LEV = 64, 96, 3


def pad(f):
    return np.pad(f, ((0, H - f.shape[0]), (0, W - f.shape[1])), mode="edge").astype(np.uint8)


def fwd1(x, axis):
    a = np.take(x, range(0, x.shape[axis], 2), axis); b = np.take(x, range(1, x.shape[axis], 2), axis)
    return np.concatenate([a, a ^ b], axis)


def inv1(y, axis):
    n = y.shape[axis] // 2
    a = np.take(y, range(n), axis); d = np.take(y, range(n, 2 * n), axis)
    out = np.empty_like(y); sl = [slice(None)] * 2
    sl[axis] = slice(0, None, 2); out[tuple(sl)] = a
    sl[axis] = slice(1, None, 2); out[tuple(sl)] = a ^ d
    return out


def fwd(f):
    c = f.copy(); h, w = H, W
    for _ in range(LEV):
        c[:h, :w] = fwd1(fwd1(c[:h, :w], 1), 0); h //= 2; w //= 2
    return c


def inv(c):
    c = c.copy()
    for l in reversed(range(LEV)):
        h, w = H >> l, W >> l
        c[:h, :w] = inv1(inv1(c[:h, :w], 0), 1)
    return c


def bands():
    """Per coefficient: (level, kind) with kind 0 = LL, 1 = HL (row detail), 2 = LH, 3 = HH."""
    lab = np.zeros((H, W, 2), int)
    for l in range(1, LEV + 1):
        h, w = H >> (l - 1), W >> (l - 1); h2, w2 = h // 2, w // 2
        lab[:h2, w2:w] = (l, 1); lab[h2:h, :w2] = (l, 2); lab[h2:h, w2:w] = (l, 3)
    lab[:H >> LEV, :W >> LEV] = (LEV, 0)
    return lab


LAB = bands()


def parent_map():
    """Index of each coefficient's parent (same kind, one level coarser), or -1."""
    py = np.full((H, W), -1); px = np.full((H, W), -1)
    for y in range(H):
        for x in range(W):
            l, k = LAB[y, x]
            if k == 0 or l == LEV: continue
            h, w = H >> (l - 1), W >> (l - 1); oy = h // 2 if k >= 2 else 0; ox = w // 2 if k in (1, 3) else 0
            ry, rx = (y - oy) // 2, (x - ox) // 2
            h2, w2 = h // 2, w // 2
            py[y, x] = ry + (h2 // 2 if k >= 2 else 0); px[y, x] = rx + (w2 // 2 if k in (1, 3) else 0)
    return py, px


PY, PX = parent_map()


class Ctx:
    def __init__(self): self.c = collections.defaultdict(lambda: [0, 0])
    def add(self, keys, bits):
        for k, b in zip(map(tuple, keys), bits): self.c[k][b] += 1
    def bits(self):
        t = 0.0
        for n0, n1 in self.c.values():
            n = n0 + n1
            for m in (n0, n1):
                if m: t -= m * math.log2(m / n)
            t += 0.5 * math.log2(n + 1)
        return t


def shifted(a, dy, dx, fill=0):
    p = np.pad(a, 2, constant_values=fill); return p[2 + dy:2 + dy + a.shape[0], 2 + dx:2 + dx + a.shape[1]]


def coef_keys(c):
    par = np.where(PY >= 0, c[np.clip(PY, 0, None), np.clip(PX, 0, None)], 2)
    left = shifted(c, 0, -1); up = shifted(c, -1, 0)
    return np.stack([LAB[..., 0], LAB[..., 1], par, left, up], -1).reshape(-1, 5)


def pix_keys(f, prev):
    k = [shifted(f, dy, dx) for dy, dx in ((0, -1), (0, -2), (-1, -1), (-1, 0), (-1, 1), (-2, 0))]
    if prev is not None:
        k = k[:4] + [shifted(prev, dy, dx) for dy, dx in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))]
    return np.stack(k, -1).reshape(-1, len(k))


def drop_l1(c):
    c = c.copy(); c[LAB[..., 0] == 1] = 0; return c


def run(frames):
    F = [pad(f) for f in frames]
    for f in F[:3]: assert (inv(fwd(f)) == f).all()
    pi, pp, bi, bx, bl = Ctx(), Ctx(), Ctx(), Ctx(), Ctx()
    rec = None; wrong = []; recs = []
    for i, f in enumerate(F):
        pi.add(pix_keys(f, None), f.ravel())
        c = fwd(f); bi.add(coef_keys(c), c.ravel())
        if i == 0:
            pp.add(pix_keys(f, None), f.ravel()); bx.add(coef_keys(c), c.ravel()); bl.add(coef_keys(c), c.ravel())
            rec = f.copy()
        else:
            pp.add(pix_keys(f, F[i - 1]), f.ravel())
            r = fwd(f ^ F[i - 1]); bx.add(coef_keys(r), r.ravel())
            q = drop_l1(fwd(f ^ rec)); bl.add(coef_keys(q), q.ravel()); rec = rec ^ inv(q)
        wrong.append((rec != f).mean() * 100); recs.append(rec[:63, :95].astype(bool))
    return {"pixels intra": pi.bits(), "pixels inter": pp.bits(), "bwt intra": bi.bits(),
            "bwt inter": bx.bits(), "bwt inter -L1": bl.bits()}, float(np.mean(wrong)), np.array(recs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float)
    ap.add_argument("--gif")
    a = ap.parse_args()
    g = CV.grey_frames(a.video, a.fps, a.start, a.dur); fr, _ = CV.convert(g)
    res, wrong, recs = run(fr)
    k = 60 * a.fps / len(fr) / 8 / 1024
    print(f"{len(fr)} frames at {a.fps:g} fps")
    for name, b in res.items():
        print(f"  {name:14s} {b * k:6.1f} KB/min" + (f"   ({wrong:.1f}% pixels wrong)" if "L1" in name else ""))
    if a.gif: CV.gif(a.gif, g, recs, a.fps); print("wrote", a.gif)
