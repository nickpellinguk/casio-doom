"""Converter experiments side by side: each row a test photo, each column a method.

    python3 examples/onebit/variants.py        -> onebit-variants.png
"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as C

W, H, UP = C.W, C.H, C.UP
PHOTOS = ["astronaut", "chelsea", "coffee", "rocket", "camera", "coins", "clock", "moon", "page"]


def prep(rgb):
    big = cv2.resize(C.crop_aspect(rgb), (W * UP, H * UP), interpolation=cv2.INTER_AREA)
    return C.luma(big)


def pool(ink, frac):
    """4x ink -> 95x63: a pixel is ink if at least frac of its block is."""
    return ink.reshape(H, UP, W, UP).mean(axis=(1, 3)) >= frac


def xdog(y, sigma=1.4, k=1.6, p=22, eps=0.55):
    """Extended difference of Gaussians: ink where the sharpened image falls below eps."""
    g1 = cv2.GaussianBlur(y, (0, 0), sigma); g2 = cv2.GaussianBlur(y, (0, 0), sigma * k)
    s = (1 + p) * g1 - p * g2
    return s < eps


def v_xdog(rgb):
    y = prep(rgb)
    flat = cv2.bilateralFilter((y * 255).astype(np.uint8), 9, 40, 9).astype(np.float32) / 255
    return C.despeckle(pool(xdog(flat), 0.35))


def v_fill_lines(rgb, tone_bias=0.0):
    """Flat tone areas (as v1) with XDoG lines thinned to 1 pixel inside them."""
    y = prep(rgb)
    flat = cv2.bilateralFilter((y * 255).astype(np.uint8), 9, 40, 9)
    flat = cv2.bilateralFilter(flat, 9, 40, 9)
    small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    fill = C.majority(small < C.otsu(small) + tone_bias)
    # lines: XDoG's thin dark strokes (with the broad tone removed: a small sigma, no threshold area fill)
    f = flat.astype(np.float32) / 255
    g1 = cv2.GaussianBlur(f, (0, 0), 1.2); g2 = cv2.GaussianBlur(f, (0, 0), 3.0)
    dog = g2 - g1                                                   # > 0 on thin dark lines and dark edges
    ridge = dog > np.percentile(dog, 93)
    lines = pool(ridge, 0.25)
    n, lab, st, _ = cv2.connectedComponentsWithStats(lines.astype(np.uint8), connectivity=8)
    lines = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 5])
    pad = np.pad(fill, 1, mode="edge"); same = np.ones_like(fill)
    for dy in range(3):
        for dx in range(3): same &= pad[dy:dy + H, dx:dx + W] == fill
    return C.despeckle(fill ^ (lines & same))


def v_posterise3(rgb):
    """Three tones by area: dark -> black, light -> white, mid -> white with a black outline (a 'thin band')."""
    y = prep(rgb)
    flat = cv2.bilateralFilter((y * 255).astype(np.uint8), 9, 50, 9)
    flat = cv2.bilateralFilter(flat, 9, 50, 9)
    small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lo, hi = np.percentile(small, (33, 70))
    dark = C.majority(small < lo); mid = C.majority((small >= lo) & (small < hi))
    er = cv2.erode(mid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out = dark | (mid & ~er)                                        # mid areas: outlined
    return C.despeckle(out)


def v_local(rgb, mix=0.6, block_sigma=10):
    """Tone against the local surroundings (copes with uneven lighting), plus strong XDoG lines."""
    y = prep(rgb)
    flat = cv2.bilateralFilter((y * 255).astype(np.uint8), 9, 40, 9)
    flat = cv2.bilateralFilter(flat, 9, 40, 9).astype(np.float32) / 255
    small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA)
    local = small - cv2.GaussianBlur(small, (0, 0), block_sigma)            # brighter or darker than around it
    t = mix * (local - local.mean()) / (local.std() + 1e-3) + (1 - mix) * (small - small.mean()) / (small.std() + 1e-3)
    fill = C.majority(t < 0)
    ink = xdog(flat, sigma=1.2, p=30, eps=0.5)
    lines = pool(ink, 0.45)
    n, lab, st, _ = cv2.connectedComponentsWithStats(lines.astype(np.uint8), connectivity=8)
    lines = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 6])
    return C.despeckle(fill | lines)


METHODS = [("v1 tone+edges", C.convert), ("xdog", v_xdog), ("tone+dog lines", v_fill_lines), ("3-tone outline", v_posterise3), ("local tone+xdog", v_local)]


if __name__ == "__main__":
    import skimage.data as d
    from PIL import Image, ImageDraw
    S = 3; rows = []
    for n in PHOTOS:
        im = getattr(d, n)()
        if im.ndim == 2: im = np.stack([im] * 3, -1)
        cells = [cv2.resize(cv2.cvtColor(C.crop_aspect(im), cv2.COLOR_RGB2GRAY), (W * S, H * S), interpolation=cv2.INTER_AREA)]
        for _, f in METHODS:
            b = f(im)
            cells.append(np.repeat(np.repeat(np.where(b, 0, 255).astype(np.uint8), S, 0), S, 1))
        rows.append(np.concatenate([np.pad(c, 3, constant_values=128) for c in cells], 1))
    head = np.full((14, rows[0].shape[1]), 255, np.uint8)
    sheet = Image.fromarray(np.concatenate([head] + rows, 0))
    dr = ImageDraw.Draw(sheet)
    for i, (name, _) in enumerate([("photo", None)] + METHODS): dr.text((i * (W * S + 6) + 6, 1), name, fill=0)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onebit-variants.png")
    sheet.save(path); print(path)
