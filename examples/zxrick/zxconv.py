#!/usr/bin/env python3
"""First pass: the rickroll clip as ZX Spectrum screens (256 x 192 bitmap, 8 x 8 colour attributes), 12.5 fps.

Per 8x8 cell every BRIGHT / INK / PAPER combination is tried (2 x 36, solid cells included): each pixel
is projected onto the segment between paper and ink, and the cell's error is the weighted distance from
its pixels to that segment plus NOISE x the dither's variance (pale pairs far apart cost more). The best pair wins, except that a cell takes the attribute most of its 4 neighbours have, and keeps last frame's attribute while that
is within HYST of the best (fewer attribute changes, less flicker; reset at shot cuts). Pixels are then
ordered-dithered (Bayer 4x4) between the two colours: no error diffusion.

    python3 examples/zxrick/zxconv.py            -> out/zx/rick.scrs (6912-byte SCR frames), out/zx/preview.gif
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "examples", "rickroll"))
import numpy as np, cv2
import zxscreen as Z

N = 129                       # 10.3 s at 12.5 fps
HYST = 1.15
W8 = np.array([0.299, 0.587, 0.114]) * 3          # luma-weighted RGB distance
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16


SAT, NOISE = float(os.environ.get("SAT", 1.2)), float(os.environ.get("NOISE", 0.35))


def lin(rgb):                 # colours compared in gamma space (0-1): dither ratios then follow perceived tone
    return rgb / 255.0


def prep(f):                  # a little more saturation: the Spectrum's colours are all fully saturated
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV).astype(float); hsv[..., 1] = np.clip(hsv[..., 1] * SAT, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


CANDS = [(b, i, p) for b in (0, 1) for i in range(8) for p in range(i, 8)]
CL = lin(Z.PALETTE.astype(float))                  # 16 x 3, index bright * 8 + colour


def convert(frame, prev_attr, cut):
    """frame: 192 x 256 x 3 sRGB -> (bitmap bool 192 x 256, attr 24 x 32 as (bright, ink, paper))."""
    c = lin(prep(frame).astype(float)).reshape(24, 8, 32, 8, 3).transpose(0, 2, 1, 3, 4).reshape(24, 32, 64, 3)
    err = np.empty((len(CANDS), 24, 32)); T = []
    for k, (b, i, p) in enumerate(CANDS):
        P, I = CL[8 * b + p], CL[8 * b + i]; d = I - P; dd = (d * d * W8).sum()
        t = np.clip((((c - P) * d * W8).sum(-1) / dd), 0, 1) if dd > 0 else np.zeros(c.shape[:3])
        r = c - (P + t[..., None] * d)
        err[k] = (r * r * W8).sum((-1, -2)) + NOISE * dd * (t * (1 - t)).sum(-1)   # + dither noise
        T.append(t)
    best = err.argmin(0)
    emin = err.min(0); yy, xx = np.indices((24, 32))
    for _ in range(2):                                   # a cell takes its neighbours' attribute when nearly as good
        nb = np.stack([np.roll(best, s_, a_) for s_, a_ in ((1, 0), (-1, 0), (1, 1), (-1, 1))])
        cnt = (nb[:, None] == nb[None]).sum(0); mode = np.take_along_axis(nb, cnt.argmax(0)[None], 0)[0]
        ok = (cnt.max(0) >= 3) & (err[mode, yy, xx] <= HYST * emin)
        best = np.where(ok, mode, best)
    if prev_attr is not None and not cut:
        keep = err[prev_attr, np.arange(24)[:, None], np.arange(32)] <= HYST * err.min(0)
        best = np.where(keep, prev_attr, best)
    t = np.take_along_axis(np.array(T), best[None, ..., None], 0)[0]           # 24 x 32 x 64
    th = np.tile(BAYER, (2, 2)).reshape(64)
    ink = (t > th).reshape(24, 32, 8, 8).transpose(0, 2, 1, 3).reshape(192, 256)
    return ink, best


def main():
    src = np.load(os.path.join(ROOT, "out", "zx", "src512.npy"), mmap_mode="r")[:N]
    fr = np.array([cv2.resize(np.asarray(f), (256, 192), interpolation=cv2.INTER_AREA) for f in src])
    import layers as LY
    shot = LY.cuts(fr); cut = np.r_[True, np.diff(shot) > 0]
    print(f"{N} frames, {shot[-1] + 1} shots, cuts at {list(np.flatnonzero(cut))}")
    out, prev, imgs, changes = bytearray(), None, [], []
    for k, f in enumerate(fr):
        ink, best = convert(f, prev, cut[k])
        attr = np.array([[Z.attr_byte(*CANDS[best[y, x]]) for x in range(32)] for y in range(24)], np.uint8)
        scr = Z.pack(ink, attr); out += scr
        if prev is not None: changes.append((best != prev).sum())
        prev = best; imgs.append(Z.render(scr))
    os.makedirs(os.path.join(ROOT, "out", "zx"), exist_ok=True)
    open(os.path.join(ROOT, "out", "zx", "rick.scrs"), "wb").write(out)
    np.save(os.path.join(ROOT, "out", "zx", "shots.npy"), shot)
    print(f"wrote {len(out) // 6912} screens; attribute cells changed per frame: mean {np.mean(changes):.0f} of 768")
    from PIL import Image
    ims = [Image.fromarray(i).resize((512, 384), Image.NEAREST) for i in imgs]
    ims[0].save(os.path.join(ROOT, "out", "zx", "preview.gif"), save_all=True, append_images=ims[1:], duration=80, loop=0)


if __name__ == "__main__":
    main()
