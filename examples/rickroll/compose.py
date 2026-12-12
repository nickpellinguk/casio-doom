#!/usr/bin/env python3
"""Vector layers for a stretch of video, composited at 96x64, then coded as I-frames and X-frames.

    python3 examples/rickroll/compose.py CLIP.mp4 [--fps 12.5] [--bglevel 2] [--gif out.gif]

Uses layers.py (shots, cached people mattes, camera motion, tones). Per shot:
  background  a mosaic: every frame placed at its accumulated camera offset, the per-pixel median
              where no one is (static shots are just the clean plate). Its darker-than-surroundings
              shapes are traced ONCE into polygons; each frame draws them shifted by the camera
              offset (whole screen pixels) with a fixed 2x2 dither (--bglevel of 4 pixels black).
  people      per frame: the matte traced to polygons, inside it the 3 tones (dark = black,
              mid = 50% dither, light = white) traced to polygons; a 1-pixel black outline just
              inside the matte and a 1-pixel white ring outside it keep them apart from the background.
Coding, per shot: the first frame is an I-frame (its own bytes), each later one an X-frame (XOR with
the frame before), both packed as zero-run tokens: $00 n = n zero bytes (1..255), any other byte is
itself. A frame is stored as whichever of I or X is smaller.
"""
import argparse, os, sys
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY

W, H, K = 96, 64, 4                 # screen, working scale
BAY = np.tile(np.array([[0, 2], [3, 1]]), (H // 2, W // 2))


def trace(mask, eps=1.5, min_area=12):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < min_area: continue
        p = cv2.approxPolyDP(c, eps, True)[:, 0]
        if len(p) >= 3: out.append(p.astype(np.float64))
    return out


def fill(ps, off=(0, 0), w=W, h=H):
    """Even-odd fill at screen size of working-scale polygons, moved by off (working px)."""
    m = np.zeros((h, w), np.uint8)
    for p in ps:
        q = np.round((p + off) / K * 16).astype(np.int32)
        t = np.zeros((h, w), np.uint8); cv2.fillPoly(t, [q], 1, lineType=cv2.LINE_8, shift=4); m ^= t
    return m.astype(bool)


def mosaic(fr, ms, cam, with_hole=False):
    """-> (mosaic grey, per-frame offset of the frame's top-left in it, in working px)."""
    pos = -np.cumsum(cam, axis=0); pos -= pos.min(0)
    ox, oy = np.ceil(pos.max(0)).astype(int) + 1
    acc = np.full((len(fr), LY.SH + oy, LY.SW + ox), np.nan, np.float32)
    for i, (f, m) in enumerate(zip(fr, ms)):
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g[cv2.dilate(m.astype(np.uint8), np.ones((15, 15))).astype(bool)] = np.nan
        M = np.float32([[1, 0, pos[i, 0]], [0, 1, pos[i, 1]]])
        acc[i] = cv2.warpAffine(g, M, (acc.shape[2], acc.shape[1]), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); p = np.nanmedian(acc, axis=0)
    hole = np.isnan(p)
    if hole.any():
        filled = cv2.inpaint(np.nan_to_num(p, nan=p[~hole].mean() if (~hole).any() else 200).astype(np.uint8),
                             hole.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
        p = np.where(hole, filled, p)
    return (p, pos, hole) if with_hole else (p, pos)


def bg_shapes(p, thresh):
    g = ndi.gaussian_filter(p, 3)                                            # ~1 screen pixel
    lat = g < ndi.gaussian_filter(g, 24) - thresh
    lat = ndi.binary_closing(ndi.binary_opening(lat, np.ones((5, 5))), np.ones((5, 5)))
    return trace(lat, eps=2.5, min_area=120)


def person(f_tone, m):
    """Polygons of the matte and of its dark and mid tones (working scale)."""
    mm = cv2.medianBlur(m.astype(np.uint8) * 255, 7) > 127
    t = cv2.medianBlur((f_tone + 1).astype(np.uint8), 9).astype(int) - 1
    return dict(fig=trace(mm, 2.0, 60), dark=trace((t == 0) & mm, 2.0, 60), mid=trace((t == 1) & mm, 2.0, 60))


def render(bg, off, P, level, mid=True):
    """True = black."""
    img = fill(bg, -off) & (BAY < level)
    fig = fill(P["fig"])
    if fig.any():
        halo = ndi.binary_dilation(fig, np.ones((3, 3)))
        img &= ~halo
        img |= fill(P["dark"]) & fig
        if mid: img |= fill(P["mid"]) & fig & (BAY < 2)
        img |= fig & ~ndi.binary_erosion(fig, np.ones((3, 3)), border_value=1)
    return img


def pack(p):
    """96x64 (True = black) -> 768 LCD bytes (player.py's layout)."""
    out = np.zeros((8, 96), np.uint8)
    for w in range(8): out |= (p[w::8][:8].astype(np.uint8) << ((3 - w % 4) + 4 * (w // 4)))
    return out.ravel()


def zrun(b):
    out = bytearray(); i = 0
    while i < len(b):
        if b[i] == 0:
            j = i
            while j < len(b) and b[j] == 0 and j - i < 255: j += 1
            out += bytes([0, j - i]); i = j
        else: out.append(b[i]); i += 1
    return bytes(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--bglevel", type=int, default=2); ap.add_argument("--bgthresh", type=float, default=4)
    ap.add_argument("--nomid", action="store_true", help="people in 2 tones (no 50%% mid tone)")
    ap.add_argument("--step", type=int, default=1, help="keep every n-th frame (mattes are cached at --fps)")
    ap.add_argument("--nobg", action="store_true", help="plain white background")
    ap.add_argument("--out", default="out/layers"); ap.add_argument("--gif"); ap.add_argument("--npz")
    a = ap.parse_args()
    fr = LY.load(a.clip, a.fps)
    ms = np.load(os.path.join(a.out, "mattes.npy")); assert len(ms) == len(fr)
    fr, ms = fr[::a.step], ms[::a.step]; a.fps /= a.step; shot = LY.cuts(fr)
    cam = LY.camera(fr, ms)
    frames, kinds, sizes = [], [], []
    for s in range(shot.max() + 1):
        idx = np.flatnonzero(shot == s)
        c = cam[idx].copy(); c[0] = 0
        p, pos = mosaic(fr[idx], ms[idx], c)
        bg = [] if a.nobg else bg_shapes(p, a.bgthresh)
        tone = LY.tones(fr[idx], ms[idx])
        nbv = sum(map(len, bg)); nv = []
        for j, i in enumerate(idx):
            P = person(tone[j], ms[i]); nv.append(sum(len(q) for v in P.values() for q in v))
            frames.append(render(bg, np.round(pos[j] / K) * K, P, a.bglevel, not a.nomid))
        print(f"shot {s:2d}: {len(idx):3d} frames, background {len(bg):3d} polygons {nbv:4d} vertices "
              f"(camera {np.ptp(pos[:, 0]) / K:4.1f} x {np.ptp(pos[:, 1]) / K:4.1f} px), people {np.mean(nv):4.0f} vertices a frame")
    fb = [pack(f) for f in frames]
    out = []
    for i, b in enumerate(fb):
        I = zrun(b)
        if i and shot[i] == shot[i - 1]:
            X = zrun(b ^ fb[i - 1]); out.append(("X", len(X)) if len(X) < len(I) else ("I", len(I)))
        else: out.append(("I", len(I)))
    tot = sum(n for _, n in out); n = len(fb)
    nI = sum(k == "I" for k, _ in out)
    print(f"\n{n} frames at {a.fps:g} fps ({n / a.fps:.1f} s): {tot} bytes = {tot / n:.0f} a frame "
          f"({nI} I-frames, mean I {np.mean([s for k, s in out if k == 'I']):.0f}, "
          f"mean X {np.mean([s for k, s in out if k == 'X'] or [0]):.0f})")
    print(f"  raw would be {768 * n} bytes; {26 * 1024} bytes of ROM hold {26 * 1024 / (tot / n) / a.fps:.1f} s at this rate")
    if a.npz: np.savez_compressed(a.npz, frames=np.array(frames), shot=shot, kinds=np.array([k for k, _ in out]))
    if a.gif:
        from PIL import Image
        ims = [Image.fromarray(np.where(f, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in frames]
        ims[0].save(a.gif, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0)
        print("wrote", a.gif)
