"""A deterministic 24-bit image -> 95x63 1-bit converter, in the house style: no dither.

The picture becomes flat black and white areas (a smoothed tone threshold), plus 1-pixel lines where there are
strong edges inside those areas: black lines on white, white lines on black. The same input always gives the same
output (no random numbers; fixed parameters; OpenCV's deterministic filters).

    python3 examples/onebit/convert.py IMAGE... [-o DIR]      # -> DIR/<name>.png (95x63, 1-bit)
    python3 examples/onebit/convert.py --demo                  # the scikit-image test photos -> onebit-demo.png
"""
import os, sys
import numpy as np
import cv2

W, H = 95, 63
MINLINE = 5                             # shortest edge line kept, in pixels
UP = 4                                  # analysis at 4x the target size


def crop_aspect(rgb):
    """Centre-crop to the 95:63 aspect."""
    h, w = rgb.shape[:2]
    if w * H > h * W: nw = h * W // H; x0 = (w - nw) // 2; return rgb[:, x0:x0 + nw]
    nh = w * H // W; y0 = (h - nh) // 2; return rgb[y0:y0 + nh]


def luma(rgb):
    """Rec. 709 luma in 0..1, stretched so the 2nd and 98th percentiles reach black and white."""
    f = rgb.astype(np.float32) / 255
    y = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    lo, hi = np.percentile(y, (2, 98))
    return np.clip((y - lo) / max(hi - lo, 1e-3), 0, 1)


def convert(rgb, edge_pct=88, tone=None):
    """rgb: HxWx3 uint8 -> 63x95 bool (True = black ink)."""
    big = cv2.resize(crop_aspect(rgb), (W * UP, H * UP), interpolation=cv2.INTER_AREA)
    y = luma(big)
    flat = cv2.bilateralFilter((y * 255).astype(np.uint8), 9, 40, 9)          # flatten texture, keep edges
    flat = cv2.bilateralFilter(flat, 9, 40, 9)
    small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    t = tone if tone is not None else otsu(small)
    fill = small < t                                                         # dark areas -> black
    fill = majority(fill)
    # edges at 4x, then a cell is an edge if enough of its 4x4 block is
    g = cv2.GaussianBlur(flat, (5, 5), 1.2).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    thr = np.percentile(mag, edge_pct)
    canny = cv2.Canny(g.astype(np.uint8), thr * 0.4, thr) > 0
    blocks = canny.reshape(H, UP, W, UP).sum(axis=(1, 3))
    edge = blocks >= 2
    n, lab, st, _ = cv2.connectedComponentsWithStats(edge.astype(np.uint8), connectivity=8)
    edge = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= MINLINE])  # drop short scraps
    # draw lines only inside flat areas (a fill boundary is already a line)
    pad = np.pad(fill, 1, mode="edge")
    same = np.ones_like(fill)
    for dy in range(3):
        for dx in range(3): same &= pad[dy:dy + H, dx:dx + W] == fill
    out = fill ^ (edge & same)
    return despeckle(out)


def otsu(a):
    v = (a * 255).astype(np.uint8)
    t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return t / 255


def neighbours(b):
    p = np.pad(b.astype(np.int8), 1)
    return sum(p[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)) - b


def majority(b):
    """Smooth ragged fill edges: a pixel takes the colour of at least 6 of its 8 neighbours."""
    n = neighbours(b)
    return np.where(n >= 6, True, np.where(n <= 2, False, b))


def despeckle(b):
    """Remove isolated pixels (no neighbour of the same colour)."""
    n = neighbours(b)
    b = b.copy(); b[(b) & (n == 0)] = False; b[(~b) & (n == 8)] = True
    return b


def save(b, path):
    from PIL import Image
    Image.fromarray(np.where(b, 0, 255).astype(np.uint8)).convert("1").save(path)


def demo():
    import skimage.data as d
    from PIL import Image
    names = ["astronaut", "chelsea", "coffee", "rocket", "camera", "hubble_deep_field"]
    tiles = []
    for n in names:
        im = getattr(d, n)()
        if im.ndim == 2: im = np.stack([im] * 3, -1)
        b = convert(im)
        src = cv2.resize(crop_aspect(im), (W * 3, H * 3), interpolation=cv2.INTER_AREA)
        dst = np.repeat(np.repeat(np.where(b, 0, 255).astype(np.uint8), 3, 0), 3, 1)
        tiles.append(np.concatenate([cv2.cvtColor(src, cv2.COLOR_RGB2GRAY), np.full((H * 3, 6), 128, np.uint8), dst], 1))
    sheet = np.concatenate([np.pad(t, ((3, 3), (3, 3)), constant_values=128) for t in tiles], 0)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "onebit-demo.png")
    Image.fromarray(sheet).save(path); print(path)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a == ["--demo"]: demo(); sys.exit()
    out = a[a.index("-o") + 1] if "-o" in a else "."
    files = [f for i, f in enumerate(a) if f != "-o" and (i == 0 or a[i - 1] != "-o")]
    os.makedirs(out, exist_ok=True)
    for f in files:
        rgb = cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        save(convert(rgb), os.path.join(out, os.path.splitext(os.path.basename(f))[0] + ".png"))
