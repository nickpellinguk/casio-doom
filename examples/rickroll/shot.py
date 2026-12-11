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
import layers as LY, compose as CP, face as FC

W, H, K = 96, 64, 4
BAY = np.tile(np.array([[0, 2], [3, 1]]), (H // 2, W // 2))
BASE = dict(k=6, black=(0, 1), dither=(), smooth=5, grey=True, bg_level=2, bg_thresh=4, bg_sigma=3,
            bg_window=24, bg_open=5, bg_area=120, grey_level=2, eps=1.5,
            dark_L=70, hair_b=150, rim_rows=40, eye_open=0.18, mic=True,
            features=["brow_r", "brow_l", "nose", "mouth", "dimple_r", "dimple_l"])
SHOTS = {
    1: dict(style="cartoon", bg_level=2),            # close-up, window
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


def lancet(x0, x1, spring, apex, bottom=300, steps=10):
    """A pointed (equilateral-ish) arch: sides x0, x1 from bottom up to spring, two arcs meeting at the apex."""
    cx = (x0 + x1) / 2; hw = (x1 - x0) / 2; h = spring - apex
    r = (hw * hw + h * h) / (2 * hw)                     # each arc's centre sits on the springing line
    left = [(x0 + r * (1 - np.cos(t)), spring - r * np.sin(t)) for t in np.linspace(0, np.arcsin(h / r), steps)]
    right = [(2 * cx - x, y) for x, y in left[::-1]]
    return np.array([(x0, bottom)] + left + right + [(x1, bottom)], float)


ARCHES = {      # working pixels (384 x 256), traced by eye from each shot's clean plate
    1: [lancet(58, 128, 100, 42), lancet(160, 290, 110, 30), lancet(298, 362, 104, 48)],
}


def hatch_fill(mask, level=2):
    return mask & (BAY < level)


def cartoon(f, m, L, bg_ps, off, S, mic_box):
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(int)
    Lc, A, Bc = lab[..., 0], lab[..., 1] - 128, lab[..., 2]
    m = cv2.medianBlur(m.astype(np.uint8) * 255, 7) > 127
    # background: hand-drawn arches, hatched
    img = hatch_fill(CP.fill(bg_ps, -off), S["bg_level"])
    fig = CP.fill(CP.trace(m, S["eps"], 60))
    if fig.any():
        img &= ~ndi.binary_dilation(fig, np.ones((3, 3)))                     # white ring
        ov = np.zeros(m.shape, bool)
        if L is not None:                                                     # inside the face oval only hair counts,
            o8 = np.zeros(m.shape, np.uint8)                                  # not shadow
            cv2.fillPoly(o8, [np.round(FC.oval(L)).astype(np.int32)], 1); ov = o8.astype(bool)
        dark = ((Lc < S["dark_L"]) & ~ov) | (Bc > S["hair_b"])               # shadow, jacket, ginger
        dark = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(dark & m, disc(5))), disc(3))
        blk = fig & CP.fill(CP.trace(dark, S["eps"], 60))
        img |= blk
        edge = fig & ~ndi.binary_erosion(fig, np.ones((3, 3)), border_value=1)
        rim = blk & ~edge & ndi.binary_dilation(edge, np.ones((3, 3))) & (np.arange(H)[:, None] < S["rim_rows"])
        img &= ~rim                                                           # backlight: a white line inside the hair edge
        img |= edge
        if L is not None:
            eyes = []
            for sd in "rl":
                eyes += [f"eye_{sd}_upper"] + ([f"eye_{sd}_lower"] if FC.eye_open(L, sd) > S["eye_open"] else [])
            img |= FC.draw(L, eyes + S["features"]) & fig
    if mic_box is not None:                                                  # front layer: the mic
        x0, y0, x1, y1 = mic_box
        r = np.zeros((H, W), bool); r[y0:y1 + 1, x0:x1 + 1] = True
        ring = ndi.binary_dilation(r, np.ones((3, 3)))
        img &= ~ring
        inner = ndi.binary_erosion(r, np.ones((3, 3)))
        img |= (r & ~inner) | (inner & (BAY < 2))
    return img


def mic_box(f, m):
    """The mic head: the biggest neutral mid-grey blob in the matte -> screen box (x0, y0, x1, y1)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(int)
    g = (np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < 13) & (lab[..., 0] > 45) & (lab[..., 0] < 200)
    g = ndi.binary_closing(ndi.binary_opening(g, disc(2)), disc(4))
    g[:int(g.shape[0] * 0.6)] = False                                   # the mic is low in the frame...
    g &= ndi.binary_dilation(m, disc(8))                                # ...and on the singer
    lab_, n = ndi.label(g)
    if not n: return None
    sz = ndi.sum(g, lab_, range(1, n + 1)); k = 1 + np.argmax(sz)
    if sz[k - 1] < 400: return None
    ys, xs = np.nonzero(lab_ == k)
    return (int(xs.min() / K), int(ys.min() / K), int(round(xs.max() / K)), int(round(ys.max() / K)))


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
    if S.get("style") == "cartoon":
        LM = FC.landmarks(fr[idx])
        print("landmarks found in", int((~np.isnan(LM[:, 0, 0])).sum()), "of", len(idx), "frames")
        arches = ARCHES.get(n, [])
        imgs = [cartoon(fr[i], ms[i], None if np.isnan(LM[j, 0, 0]) else LM[j], arches, np.round(pos[j] / K) * K, S,
                        mic_box(fr[i], ms[i]) if S["mic"] else None) for j, i in enumerate(idx)]
    else:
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
