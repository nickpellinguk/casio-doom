#!/usr/bin/env python3
"""The clip as a 1-bit cartoon: no background, black jacket and hair, white face and hands with a black
outline, and a shirt of fixed horizontal stripes.

Per source frame (full resolution, colour):
  hair    warm (R - B > 40) with B/R < 0.36, its biggest blob; skin: the other warm pixels with R > 110
  mic     grey (R ~ G ~ B, mid luma): thin vertical runs (the stand) and blobs (the head), drawn black last
  dark    luma < 70; the jacket is dark opened by a disc (thin shirt stripes drop out)
  shirt   the thin dark stripes, closed into a region, less jacket and skin
Rick's silhouette is the biggest blob of all of these (and what touches it), holes filled; anything
outside it is background. The background is a clean plate (the per-pixel median where Rick isn't), its
darker shapes (the lattice) traced once and filled with a fixed 2x2 dither (--bglevel), and Rick sits on
it inside a one-pixel white ring.
Each region is traced (OpenCV contours, simplified to --eps source pixels), mapped to the 96x64 screen
and filled even-odd, as an XOR fill would draw it. Drawing order: shirt stripes, jacket, hair, skin
white with a one-pixel black outline, then dark features inside the face (eyes, brows, mouth).

    python3 examples/rickroll/toon.py CLIP [--y0 40] [--period 2] [--sheet out.png] [--npz out.npz]
Prints the vector size (vertices a frame, and bytes at one byte a coordinate).
"""
import argparse, subprocess
import numpy as np, cv2
from scipy import ndimage as ndi

W, H = 96, 64


def frames(path):
    w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True).stdout.split(","))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(int)


def disc(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]; return x * x + y * y <= r * r


def classes(f):
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    luma = 0.3 * R + 0.59 * G + 0.11 * B
    warm = (R - B > 40) & (R > 60)
    br = B / np.maximum(R, 1)
    hair = warm & (br < 0.36) & (R > 70)
    skin = warm & ~hair & (R > 110)
    grey = (np.abs(R - B) < 30) & (np.abs(R - G) < 25) & (luma > 50) & (luma < 175)
    mic = ndi.binary_opening(grey, np.ones((15, 3)))                       # the stand: thin and vertical
    mic |= ndi.binary_opening(grey, np.ones((9, 9)))                       # the head
    mic_c = mic
    dark = (luma < 70) & ~warm
    jacket = ndi.binary_opening(dark, disc(6))
    jacket = ndi.binary_closing(jacket, disc(3))
    thin = dark & ~ndi.binary_dilation(jacket, disc(2))
    shirt = ndi.binary_closing(thin, np.ones((25, 9))) & ~jacket & ~skin
    shirt = ndi.binary_opening(shirt, disc(5))
    skin = ndi.binary_opening(skin, disc(2)); skin = ndi.binary_fill_holes(ndi.binary_closing(skin, disc(4)))
    mic = np.zeros_like(mic_c)                                               # only grey shapes on the figure, near the shirt
    xs = np.flatnonzero(shirt.any(0))
    if len(xs):
        lab, n = ndi.label(mic_c); near = ndi.binary_dilation(jacket | shirt | skin, disc(4))
        for i in range(1, n + 1):
            comp = lab == i; cx = np.flatnonzero(comp.any(0)).mean()
            if (comp & near).any() and xs.min() - 25 <= cx <= xs.max() + 25: mic |= comp
    mic = ndi.binary_dilation(mic, disc(1))
    hair = ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_opening(hair, disc(2)), disc(5)))
    lab, n = ndi.label(hair)                                                 # keep the biggest blob (the hair)
    if n: hair = lab == (1 + np.argmax(ndi.sum(hair, lab, range(1, n + 1))))
    feat = skin & (luma < np.median(luma[skin]) - 45) if skin.any() else skin
    return dict(skin=skin, hair=hair, jacket=jacket, shirt=shirt, feat=feat, mic=mic, luma=luma)


def figure(c):
    """Rick's silhouette: every class, closed, the biggest blob and anything touching it, holes filled.
    The classes are cut to it, so specks of lattice that look like jacket or mic drop out."""
    fig = ndi.binary_closing(c["jacket"] | c["hair"] | c["skin"] | c["shirt"] | c["mic"], disc(3))
    lab, n = ndi.label(fig)
    if n:
        big = lab == (1 + np.argmax(ndi.sum(fig, lab, range(1, n + 1))))
        keep = np.unique(lab[ndi.binary_dilation(big, disc(6)) & fig]); fig = np.isin(lab, keep[keep > 0])
    fig = ndi.binary_fill_holes(fig)
    for k in ("jacket", "hair", "skin", "shirt", "mic", "feat"): c[k] = c[k] & fig
    c["fig"] = fig
    return fig


def plate(src, figs):
    """The background with Rick taken out: per-pixel median of the frames where he isn't (grown by 10
    pixels); where he always is, the mirror image (the window is near symmetric), else the nearest pixel."""
    lum = 0.3 * src[..., 0] + 0.59 * src[..., 1] + 0.11 * src[..., 2]
    m = np.array([ndi.binary_dilation(f, disc(14)) for f in figs])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); p = np.nanmedian(np.where(m, np.nan, lum), axis=0)
    hole = np.isnan(p)
    mir = p[:, ::-1]                                                         # the window is near symmetric:
    use = hole & ~np.isnan(mir); p[use] = mir[use]; hole = np.isnan(p)       # fill from the mirror image first
    if hole.any():
        idx = ndi.distance_transform_edt(hole, return_distances=False, return_indices=True)
        p = p[tuple(idx)]
    return np.maximum(p, np.percentile(p, 10))                               # leftovers of Rick no darker than lattice


def background(p, y0, sw, eps, level, thresh):
    """The plate's darker shapes (the lattice) as polygons, filled with a fixed 2x2 dither level."""
    g = ndi.gaussian_filter(p, 2)
    lat = ndi.binary_opening(g < ndi.gaussian_filter(g, 14) - thresh, disc(2))     # darker than its surroundings
    ps = to_screen(polys(lat, eps), y0, sw)
    bayer = np.tile(np.array([[0, 2], [3, 1]]), (H // 2, W // 2)) < level
    return fill(ps) & bayer, ps


def polys(mask, eps):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < 60: continue
        p = cv2.approxPolyDP(c, eps, True)[:, 0]
        if len(p) >= 3: out.append(p)
    return out


def to_screen(ps, y0, sw):
    k = W / sw
    return [np.round((p - [0, y0]) * k * 16).astype(np.int32) for p in ps]       # 4 bits of subpixel


def fill(ps):
    m = np.zeros((H, W), np.uint8)
    for p in ps:                                                             # even-odd: XOR each polygon
        t = np.zeros((H, W), np.uint8); cv2.fillPoly(t, [p], 1, lineType=cv2.LINE_8, shift=4); m ^= t
    return m.astype(bool)


def outline(m):
    return m & ~ndi.binary_erosion(m, np.ones((3, 3)), border_value=1)


def render(c, y0, sw, eps, period, bg):
    P = {k: to_screen(polys(c[k], eps), y0, sw) for k in ("fig", "shirt", "jacket", "hair", "skin", "mic")}
    fig = fill(P["fig"])
    halo = ndi.binary_dilation(fig, np.ones((3, 3)))                         # a white ring keeps him apart
    base = bg & ~halo
    shirt, jacket, hair, skin, mic = (fill(P[k]) for k in ("shirt", "jacket", "hair", "skin", "mic"))
    rows = (np.arange(H) % period == 0)[:, None]
    img = (shirt & rows) | base                                              # True = black
    img |= jacket | hair
    img &= ~skin
    img |= outline(skin)
    fk = c["feat"][y0:y0 + int(sw * 2 / 3)]
    f = cv2.resize(fk.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.3
    img |= f & ndi.binary_erosion(skin, np.ones((3, 3)))
    img |= mic
    nv = sum(len(p) for ps in P.values() for p in ps)
    return img, nv, sum(len(ps) for ps in P.values())


def sheet(path, src, imgs, picks, y0, sw):
    from PIL import Image
    tiles = []
    for n in picks:
        a = Image.fromarray(src[n][y0:y0 + sw * 2 // 3].astype(np.uint8)).resize((288, 192), Image.BOX)
        b = Image.fromarray(np.where(imgs[n], 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST).convert("RGB")
        t = Image.new("RGB", (580, 192), (128, 128, 128)); t.paste(a, (0, 0)); t.paste(b, (292, 0)); tiles.append(t)
    s = Image.new("RGB", (580, len(tiles) * 196), (128, 128, 128))
    for i, t in enumerate(tiles): s.paste(t, (0, i * 196))
    s.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--y0", type=int, default=40)
    ap.add_argument("--eps", type=float, default=2.5); ap.add_argument("--period", type=int, default=2)
    ap.add_argument("--bglevel", type=int, default=2, help="lattice dither: 0..4 black pixels of 4")
    ap.add_argument("--bgthresh", type=float, default=2, help="how much darker than its surroundings the lattice is")
    ap.add_argument("--sheet"); ap.add_argument("--npz"); ap.add_argument("--debug")
    a = ap.parse_args()
    src = frames(a.clip); sw = src.shape[2]
    cs = [classes(f) for f in src]; figs = [figure(c) for c in cs]
    P = plate(src, figs); bg, bgp = background(P, a.y0, sw, a.eps, a.bglevel, a.bgthresh)
    print(f"background: {len(bgp)} polygons, {sum(map(len, bgp))} vertices (stored once)")
    if a.debug: cv2.imwrite(a.debug.replace(".png", "-plate.png"), np.clip(P, 0, 255).astype(np.uint8))
    out = []; nvs = []; nps = []
    for i, (f, c) in enumerate(zip(src, cs)):
        img, nv, np_ = render(c, a.y0, sw, a.eps, a.period, bg); out.append(img); nvs.append(nv); nps.append(np_)
        if a.debug and i == len(src) // 2:
            m = np.full(f.shape, 255, np.uint8)
            for k, col in (("shirt", (0, 160, 0)), ("jacket", (0, 0, 0)), ("hair", (200, 80, 0)), ("skin", (255, 200, 160)), ("feat", (255, 0, 0)), ("mic", (0, 0, 255))):
                m[c[k]] = col
            cv2.imwrite(a.debug, np.hstack([f[..., ::-1].astype(np.uint8), m[..., ::-1]]))
    out = np.array(out)
    print(f"{len(out)} frames: {np.mean(nps):.1f} polygons, {np.mean(nvs):.0f} vertices a frame "
          f"(~{2 * np.mean(nvs):.0f} bytes at a byte a coordinate, {2 * np.sum(nvs) / 1024:.1f} KB the loop)")
    if a.sheet: sheet(a.sheet, src, out, [0, len(out) // 3, 2 * len(out) // 3], a.y0, sw)
    if a.npz: np.savez_compressed(a.npz, frames=out)
