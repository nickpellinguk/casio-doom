import os
"""Edge-aware 1-bit conversion: peaky contrast, crisp shapes on edges, ordered dither only on smooth areas.

  1. grey at 96x64 (area average of the 4x render)
  2. edge-preserving smooth (bilateral) to flatten skin texture without softening shapes
  3. local contrast: g + A * (g - blur(g))
  4. histogram equalisation over the face, for a full, peaky tone range
  5. edges (Sobel of the smoothed image) above T: threshold against the local mean -> solid black/white shape
     elsewhere: quantise to L levels and dither on the 2x2 grid
"""
import sys, numpy as np
from PIL import Image, ImageDraw
BAYER = np.array([[0, 2], [3, 1]])

def gauss(img, s):
    r = max(1, int(3 * s)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    p = np.pad(img, r, mode='edge')
    p = np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 1, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 0, p)

def bilateral(img, s_space=1.2, s_range=0.08, r=2):
    p = np.pad(img, r, mode='edge'); acc = np.zeros_like(img); wsum = np.zeros_like(img)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            n = p[r + dy:r + dy + img.shape[0], r + dx:r + dx + img.shape[1]]
            w = np.exp(-(dx * dx + dy * dy) / (2 * s_space ** 2) - (n - img) ** 2 / (2 * s_range ** 2))
            acc += w * n; wsum += w
    return acc / wsum

def sobel(img):
    p = np.pad(img, 1, mode='edge')
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.hypot(gx, gy) / 4

def grey(path, bg=None):
    """Luma at 96x64. A transparent render is composited onto bg (default: black)."""
    im = Image.open(path).convert('RGBA').resize((96, 64), Image.BOX)
    a = np.asarray(im).astype(float) / 255
    y = a[..., :3] @ [0.2126, 0.7152, 0.0722]
    if bg is not None: y = y + (1 - a[..., 3]) * bg   # premultiplied after the box filter
    return y

def alpha(path):
    return np.asarray(Image.open(path).convert('RGBA').resize((96, 64), Image.BOX))[..., 3] / 255

def equaliser(g_ref, face):
    """Tone map built once (from the reference frame) so every expression shares it."""
    xs = np.sort(g_ref[face]); ys = np.linspace(0, 1, len(xs))
    return lambda g: np.interp(g, xs, ys)

def teeth_maps(path):
    """Coverage (96 x 64) of visible upper and lower teeth, from the render's <pose>_teeth.png, or None."""
    tp = path[:-4] + '_teeth.png'
    if not os.path.exists(tp): return None
    a = np.asarray(Image.open(tp).convert('L')).astype(float)
    cov = lambda m: np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((96, 64), Image.BOX)) / 255
    return cov(a > 230), cov((a > 110) & (a <= 230))

def draw_teeth(out, maps, centre=47, n=4):
    """Only the four front upper teeth, as a single pixel row along their biting edge: 2 px white,
    1 px black gap, the middle gap on the face's midline. Every other tooth pixel is mouth (black)."""
    up, lo = maps; tooth = up + lo > 0.4
    out[tooth] = True
    half = (3 * n - 1) // 2                              # 4 teeth: 11 px, centre gap at `centre`
    for x in range(centre - half, centre + half + 1):
        if (x - centre) % 3 == 0: continue               # gap
        rows = np.nonzero(up[:, x] > 0.4)[0]
        if len(rows): out[rows.max(), x] = False         # the biting edge
    return out

def convert(g, eq, levels=3, A=1.2, T=0.10, smooth=True, bgmask=None, teeth=None):
    gs = bilateral(g) if smooth else g
    lc = np.clip(gs + A * (gs - gauss(gs, 3.0)), 0, 1)
    t = eq(lc)
    edge = sobel(gauss(gs, 0.7)) > T
    crisp = t < gauss(t, 1.5)                                      # dark side of the local mean
    q = np.round(np.round(t * (levels - 1)) / (levels - 1) * 4)
    dith = ~(np.tile(BAYER, (32, 48)) < q)
    out = np.where(edge, crisp, dith)
    if bgmask is None: out[g < 0.02] = True                        # background stays black
    else:
        out[bgmask] = False                                        # background stays white (unlit)
        near = bgmask.copy()                                       # silhouette: edge pixels within 2 px of background
        for _ in range(2):
            n = near.copy(); n[1:] |= near[:-1]; n[:-1] |= near[1:]; n[:, 1:] |= near[:, :-1]; n[:, :-1] |= near[:, 1:]; near = n
        sil = edge & near & ~bgmask
        out[sil] = ~(np.tile(BAYER, (32, 48)) < 2)[sil]            # outline: the dither's own 50% level, same phase
    if teeth is not None: draw_teeth(out, teeth)
    return out, edge

if __name__ == '__main__':
    d, ref, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    g0 = grey(f'{d}/{ref}.png'); face = g0 > 0.02
    gs0 = bilateral(g0); eq = equaliser(np.clip(gs0 + 1.2 * (gs0 - gauss(gs0, 3.0)), 0, 1), face)
    lo, hi = np.percentile(g0[face], 2), np.percentile(g0[face], 98)
    def plain(g, L):
        v = np.clip((g - lo) / (hi - lo), 0, 1); q = np.round(np.round(v * (L - 1)) / (L - 1) * 4)
        return ~(np.tile(BAYER, (32, 48)) < q)
    rows = [('grey', lambda g: None), ('plain 3', lambda g: plain(g, 3)),
            ('edge-aware 3', lambda g: convert(g, eq, 3)[0]), ('edge-aware 5', lambda g: convert(g, eq, 5)[0]),
            ('edges', lambda g: convert(g, eq, 3)[1])]
    S = 3; W, H = 96 * S + 6, 64 * S + 16
    sheet = Image.new('L', (len(names) * W, len(rows) * H), 60); dr = ImageDraw.Draw(sheet)
    for i, n in enumerate(names):
        g = grey(f'{d}/{n}.png')
        for r, (label, f) in enumerate(rows):
            b = f(g)
            img = (np.clip(g, 0, 1) * 255).astype(np.uint8) if b is None else np.where(b, 30, 210).astype(np.uint8)
            sheet.paste(Image.fromarray(img).resize((96 * S, 64 * S), Image.NEAREST), (i * W, r * H + 14))
            dr.text((i * W + 2, r * H + 1), f'{n} - {label}', fill=255)
    sheet.save(f'{d}/edge_sheet.png')
