#!/usr/bin/env python3
"""One shot at a time, for the look: layers traced to polygons and drawn at 96x64.

    python3 examples/rickroll/shot.py N [--clip out/src/rick30.mp4] [--fps 12.5]

Writes out/shots/sNN.gif (the shot at 3x) and out/shots/sNN.png (source above, result below).
Settings per shot are in SHOTS (defaults in BASE). Inside the people matte, the shot's pixels are
clustered by colour (k-means in Lab over the whole shot, k clusters, ranked dark to light); each rank
is drawn black (in "black"), 50% dither (in "dither") or white. Neutral mid-grey pixels (the mic)
are 50% dither whatever their cluster. The label map is smoothed (median, "smooth") before tracing.
Background: the shot's clean plate (layers.py's mosaic), its darker-than-surroundings shapes
traced once and filled with a fixed dither (bg_level of 4), shifted by the camera.
Every region outline is one black pixel; a one-pixel white ring separates people from the background.
"""
import argparse, os, sys
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, compose as CP

W, H, K = 96, 64, 4
BAY = np.tile(np.array([[0, 2], [3, 1]]), (H // 2, W // 2))
BASE = dict(k=6, black=(0, 1), dither=(), smooth=5, grey=True, bg_level=2, bg_thresh=4, bg_sigma=3,
            bg_window=24, bg_open=5, bg_area=120, grey_level=2, eps=1.5)
SHOTS = {
    1: dict(bg_sigma=1.5, bg_window=6, bg_thresh=2, bg_open=3, bg_area=20, bg_level=1),   # close-up, window
}


def disc(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]; return x * x + y * y <= r * r


def cluster(frs, ms, S):
    """k-means in Lab over the matte pixels of the whole shot -> (centres ranked dark to light, labs)."""
    labs = np.array([cv2.cvtColor(cv2.GaussianBlur(f, (5, 5), 0), cv2.COLOR_RGB2LAB) for f in frs]).astype(np.float32)
    v = labs[ms]
    _, l, c = cv2.kmeans(v, S["k"], None, (3, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    return c[np.argsort(c[:, 0])], labs


def classes(lab, m, cent, S):
    m = cv2.medianBlur(m.astype(np.uint8) * 255, 5) > 127
    d = ((lab[..., None, :] - cent[None, None]) ** 2).sum(-1)
    rank = d.argmin(-1).astype(np.uint8)
    rank = cv2.medianBlur(rank, S["smooth"])
    out = dict(m=m, black=m & np.isin(rank, S["black"]), dither=m & np.isin(rank, S["dither"]))
    if S["grey"]:
        L, A, B = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
        g = m & (np.hypot(A, B) < 6) & (L > 90) & (L < 200)
        g = ndi.binary_opening(g, disc(3))
        out["dither"] |= g; out["black"] &= ~g
    return out


def render(C, bg, off, S):
    tr = lambda k, a=30: CP.trace(C[k], S["eps"], a)
    fig = CP.fill(tr("m", 60))
    img = CP.fill(bg, -off) & (BAY < S["bg_level"])
    if not fig.any(): return img
    img &= ~ndi.binary_dilation(fig, np.ones((3, 3)))             # white ring
    img |= fig & CP.fill(tr("black", 12))
    d = fig & CP.fill(tr("dither"))
    img = np.where(d, BAY < S["grey_level"], img)
    img |= fig & ~ndi.binary_erosion(fig, np.ones((3, 3)), border_value=1)   # black outline
    return img


def run(n, clip, fps, out="out/shots", over=None, tag=""):
    S = dict(BASE, **SHOTS.get(n, {}), **(over or {}))
    fr = LY.load(clip, fps); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
    idx = np.flatnonzero(shot == n)
    cam = LY.camera(fr[idx], ms[idx]); cam[0] = 0
    p, pos, hole = CP.mosaic(fr[idx], ms[idx], cam, with_hole=True)
    g = ndi.gaussian_filter(p, S["bg_sigma"])
    lat = g < ndi.gaussian_filter(g, S["bg_window"]) - S["bg_thresh"]
    o = S["bg_open"]
    lat = ndi.binary_closing(ndi.binary_opening(lat, np.ones((o, o))), np.ones((o, o)))
    lat &= ~ndi.binary_dilation(hole, disc(4))                               # never seen: leave it white
    bg = CP.trace(lat, S["eps"], S["bg_area"])
    cent, labs = cluster(fr[idx], ms[idx], S)
    print("clusters (L, a, b), dark to light:", [tuple(int(x) for x in c) for c in cent])
    imgs = [render(classes(labs[j], ms[i], cent, S), bg, np.round(pos[j] / K) * K, S) for j, i in enumerate(idx)]
    os.makedirs(out, exist_ok=True)
    from PIL import Image
    ims = [Image.fromarray(np.where(x, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for x in imgs]
    ims[0].save(f"{out}/s{n:02d}{tag}.gif", save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
    pick = np.linspace(0, len(idx) - 1, min(4, len(idx))).round().astype(int)
    top = np.hstack([cv2.resize(fr[idx[k]], (288, 192), interpolation=cv2.INTER_AREA) for k in pick])
    bot = np.hstack([np.repeat(np.asarray(ims[k])[..., None], 3, 2) for k in pick])
    Image.fromarray(np.vstack([top, bot])).save(f"{out}/s{n:02d}{tag}.png")
    print(f"shot {n}: {len(idx)} frames, wrote {out}/s{n:02d}.gif and .png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int); ap.add_argument("--clip", default="out/src/rick30.mp4")
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--set", nargs="*", default=[], help="override settings, e.g. bg_sigma=1.5 black=0,1")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = tuple(int(x) for x in v.split(",") if x) if k in ("black", "dither") else type(BASE[k])(eval(v))
    run(a.n, a.clip, a.fps, over=over, tag=a.tag)
