#!/usr/bin/env python3
"""Quarter resolution at five levels, shown with a fixed 2x2 dither, and what it would cost.

The picture is 48x32 cells, each 0..4 (black pixels of its 2x2 cell, ordered dither, fixed
phase so still areas never shimmer). Levels come from area-scaled luma, stretched between the
clip's 1st and 99th percentiles, with hysteresis: a cell only changes level when the grey moves
past the step boundary by --hyst of a step.

Costs (order-0 entropy of each scheme's symbols over the clip, i.e. an ideal static Huffman /
arithmetic coder, tables not counted):
  --motion R  first find the camera's whole-cell shift (|dx|, |dy| <= R) from the last frame, and
              predict from the shifted picture (hysteresis included); a shift is one symbol a frame
  raw         log2(5) bits a cell, every frame
  cells       conditional replenishment: per frame, (run of unchanged cells, level delta) pairs
  dct q=Q     the 6x4 blocks of 8x8 levels: an unchanged block is one flag; a changed one codes
              the residual against the decoder's picture as an 8x8 DCT, quantised with step Q
              (doubling towards high frequencies), zigzag (run, value) symbols and an end
              symbol; the decoder rounds to 0..4. Lossy: reports the mean level error.

    python3 examples/rickroll/levels.py VIDEO [--fps 10] [--dur S] [--gif out.gif]
"""
import argparse, math, os, subprocess, sys, collections
import numpy as np

CW, CH = 48, 32
BAYER = np.array([[0, 2], [3, 1]])


def grey(path, fps, start=0, dur=None):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", path],
                           capture_output=True, text=True, check=True).stdout.split(",")
    sw, sh = int(probe[0]), int(probe[1])
    cw, ch = (sw, sw * 2 // 3) if sw * 2 <= sh * 3 else (sh * 3 // 2, sh)
    vf = f"fps={fps},crop={cw}:{ch}:{(sw - cw) // 2}:{(sh - ch) // 2},scale={CW}:{CH}:flags=area"
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start)] + (["-t", str(dur)] if dur else []) + \
          ["-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, CH, CW).astype(float) / 255


def shift(img, dx, dy):
    """Move a picture by whole cells (content goes right/down for +dx/+dy); the edges repeat."""
    ys = np.clip(np.arange(CH) - dy, 0, CH - 1); xs = np.clip(np.arange(CW) - dx, 0, CW - 1)
    return img[ys][:, xs]


def find_shift(f, prev, r, border=4):
    """Global camera motion: the whole-cell shift of prev that best matches f (|dx|, |dy| <= r)."""
    if r == 0: return 0, 0
    best = None; sl = np.s_[border:-border, border:-border]
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            e = np.abs(shift(prev, dx, dy)[sl] - f[sl]).mean() + 0.01 * (abs(dx) + abs(dy))
            if best is None or e < best[0]: best = (e, dx, dy)
    return best[1], best[2]


def levels(g, hyst=0.35, gamma=1.0, motion=0):
    """-> levels (n, 32, 48) and each frame's global shift from the frame before."""
    lo, hi = np.percentile(g, 1), np.percentile(g, 99)
    v = np.clip((g - lo) / (hi - lo), 0, 1) ** gamma * 4           # 0..4, 4 = white
    out = []; shifts = []; prev = None
    for f in v:
        L = np.clip(np.round(f), 0, 4)
        if prev is not None:
            dx, dy = find_shift(f, prev, motion); p = shift(prev, dx, dy); shifts.append((dx, dy))
            L = np.where(np.abs(f - p) < 0.5 + hyst, p, L)         # stay unless clearly past the boundary
        out.append(L); prev = L
    return np.array(out, int), shifts


def dither(L):
    """levels (n, 32, 48), 4 = white -> pixels (n, 64, 96), True = black."""
    up = np.repeat(np.repeat(L, 2, axis=1), 2, axis=2)
    return np.tile(BAYER, (CH, CW)) >= up


def entropy_bits(symbols):
    c = collections.Counter(symbols); n = sum(c.values())
    return -sum(k * math.log2(k / n) for k in c.values())


def cost_cells(L, shifts):
    syms = []
    for a, b, m in zip(L[:-1], L[1:], shifts):
        d = (b - shift(a, *m)).ravel(); run = 0
        for x in d:
            if x == 0: run += 1
            else: syms.append(('r', min(run, 63))); syms.append(('d', int(x))); run = 0
        syms.append(('r', 'eof'))
    return entropy_bits(syms) + entropy_bits(shifts) + L[0].size * math.log2(5)


def dct_mat(n=8):
    m = np.array([[math.cos(math.pi * (2 * x + 1) * u / (2 * n)) for x in range(n)] for u in range(n)])
    m[0] /= math.sqrt(2); return m * math.sqrt(2 / n)


ZZ = sorted(((u, v) for u in range(8) for v in range(8)), key=lambda p: (p[0] + p[1], p[0] if (p[0] + p[1]) % 2 else p[1]))


def cost_dct(L, q, shifts):
    M = dct_mat(); Q = np.array([[q * 2 ** ((u + v) / 4) for v in range(8)] for u in range(8)])
    rec = np.full_like(L[0], 2); syms = []; err = []; recs = []
    for i, f in enumerate(L):
        if i: rec = shift(rec, *shifts[i - 1])
        for by in range(CH // 8):
            for bx in range(CW // 8):
                sl = np.s_[by * 8:by * 8 + 8, bx * 8:bx * 8 + 8]
                r = (f[sl] - rec[sl]).astype(float)
                if np.abs(r).max() == 0: syms.append(('skip',)); continue
                c = np.round(M @ r @ M.T / Q).astype(int)
                if not c.any(): syms.append(('skip',)); continue
                syms.append(('blk',)); run = 0
                for u, v in ZZ:
                    if c[u, v] == 0: run += 1
                    else: syms.append(('rv', run, int(np.clip(c[u, v], -15, 15)))); run = 0
                syms.append(('eob',))
                rec[sl] = np.clip(np.round(rec[sl] + M.T @ (c * Q) @ M), 0, 4)
        err.append(np.abs(rec - f).mean()); recs.append(rec.copy())
    return entropy_bits(syms) + entropy_bits(shifts), float(np.mean(err)), np.array(recs)


def gif(path, g, pix, fps, scale=3):
    from PIL import Image
    ims = []
    for f, p in zip(g, pix):
        l = Image.fromarray((f * 255).astype(np.uint8)).resize((96 * scale, 64 * scale), Image.BOX)
        r = Image.fromarray(np.where(p, 0, 255).astype(np.uint8)).resize((96 * scale, 64 * scale), Image.NEAREST)
        im = Image.new("L", (192 * scale + 4, 64 * scale), 128); im.paste(l, (0, 0)); im.paste(r, (96 * scale + 4, 0))
        ims.append(im)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float)
    ap.add_argument("--hyst", type=float, default=0.35); ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--motion", type=int, default=0, help="global motion search range, cells")
    ap.add_argument("--q", type=float, nargs="*", default=[0.6, 1.0, 1.5])
    ap.add_argument("--gif"); ap.add_argument("--dctgif")
    a = ap.parse_args()
    g = grey(a.video, a.fps, a.start, a.dur); L, sh = levels(g, a.hyst, a.gamma, a.motion)
    n = len(L); perm = 60 * a.fps / n / 8 / 1024
    ch = np.mean([(b != shift(p, *m)).mean() for p, b, m in zip(L[:-1], L[1:], sh)]) * 100
    print(f"{n} frames at {a.fps:g} fps, {ch:.1f}% of cells change per frame")
    print(f"  raw           {n * L[0].size * math.log2(5) * perm:6.1f} KB/min")
    print(f"  cells         {cost_cells(L, sh) * perm:6.1f} KB/min (lossless)")
    best = None
    for q in a.q:
        bits, err, recs = cost_dct(L, q, sh)
        print(f"  dct q={q:<4g}    {bits * perm:6.1f} KB/min, mean level error {err:.2f}")
        if best is None: best = recs
    if a.motion: print("  shifts:", "".join("." if m == (0, 0) else "x" for m in sh))
    if a.gif: gif(a.gif, g, dither(L), a.fps); print("wrote", a.gif)
    if a.dctgif: gif(a.dctgif, g, dither(best), a.fps); print("wrote", a.dctgif)
