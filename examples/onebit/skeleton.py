"""Black-and-white skeleton first; lines second; hatching only where something notable would otherwise be lost.

1. Regions (Lab colour, as render.py).
2. Skeleton: every region is black or white. The choice is made for all regions together: each region prefers the
   colour nearest its own tone, and each pair of neighbours that differ in the photo prefers to differ on screen
   (weighted by how much they differ and how long their border is). Solved by repeated local improvement from the
   tone-only answer, deterministic.
3. Lines: where neighbours that differ clearly still share a colour, a 1-pixel dividing line; plus strong inner
   detail lines (XDoG ridges) inside regions, long ones only.
4. Hatching, rationed: a region gets a line pattern only when it is mid-tone, sizeable, and its colour choice has
   merged it with a clearly different neighbour along most of its border. At most BUDGET of the pixels.

    python3 examples/onebit/skeleton.py     -> onebit-skeleton.png (astronaut, stage by stage)
"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as C, render as R, variants as V

W, H = C.W, C.H
DISTINCT, PAIRW, BUDGET = 12.0, 0.04, 0.12
SPLIT = 0.40                    # tones below 40% of the way from darkest to lightest go black
R.SEGMENTS, R.MERGE_DE = 260, 6.0


EDGE_T, MINLINE = 0.35, 4         # dividing lines only on real photo edges (0..1 strength), at least 4 pixels


def edge_strength(rgb):
    """Colour edge strength at 95x63, 0..1 (Lab gradient at 4x, max-pooled; the 98th percentile is 1)."""
    big = cv2.resize(C.crop_aspect(rgb), (W * 4, H * 4), interpolation=cv2.INTER_AREA)
    big = cv2.bilateralFilter(big, 9, 30, 7)
    lab = cv2.cvtColor(big.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    g = sum(np.hypot(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1)) for c in range(3))
    m = g.reshape(H, 4, W, 4).max(axis=(1, 3))
    return np.clip(m / max(np.percentile(m, 98), 1e-3), 0, 1)


def border(seg, a, b):
    m = seg == a; nb = np.zeros_like(m)
    nb[:, 1:] |= seg[:, :-1] == b; nb[:, :-1] |= seg[:, 1:] == b
    nb[1:] |= seg[:-1] == b; nb[:-1] |= seg[1:] == b
    return m & nb


def skeleton(rgb):
    seg, lab = R.regions(rgb)
    ids, mean, area = R.stats(seg, lab)
    L = {i: mean[i][0] for i in ids}
    w = np.array([area[i] for i in ids], float); Ls = np.array([L[i] for i in ids])
    order = np.argsort(Ls); cum = np.cumsum(w[order]) / w.sum()
    lo, hi = Ls[order][np.searchsorted(cum, 0.05)], Ls[order][min(np.searchsorted(cum, 0.95), len(ids) - 1)]
    mid = lo + SPLIT * (hi - lo)                                   # black/white split, part way up the range
    dark = {i: np.clip((L[i] - mid) / max(hi - lo, 1e-3) * -2, -1, 1) for i in ids}   # +1 black .. -1 white
    pairs = {}
    for p, q in R.neighbours(seg):
        de = np.linalg.norm(mean[p] - mean[q])
        if de >= DISTINCT: pairs[p, q] = PAIRW * (de - DISTINCT) * border(seg, p, q).sum()
    black = {i: dark[i] > 0 for i in ids}
    for _ in range(8):                                             # local improvement, fixed order
        changed = False
        for i in sorted(ids, key=lambda k: -area[k]):
            def cost(b):
                c = -area[i] * abs(dark[i]) if (b == (dark[i] > 0)) else area[i] * abs(dark[i])
                for (p, q), wt in pairs.items():
                    if i in (p, q):
                        o = q if p == i else p
                        if black[o] == b: c += wt
                return c
            b = cost(True) < cost(False)
            if b != black[i]: black[i] = b; changed = True
        if not changed: break
    return seg, lab, mean, area, dark, black


def render(rgb, stages=False):
    seg, lab, mean, area, dark, black = skeleton(rgb)
    out = np.zeros((H, W), bool)
    for i, b in black.items(): out[seg == i] = b
    st = [out.copy()]
    merged = {i: 0 for i in black}; total = {i: 0 for i in black}
    edge = edge_strength(rgb); lines = np.zeros((H, W), bool); colour = np.zeros((H, W), bool)
    for p, q in R.neighbours(seg):
        de = np.linalg.norm(mean[p] - mean[q])
        n = border(seg, p, q).sum(); total[p] += n; total[q] += n
        if de < DISTINCT or black[p] != black[q]: continue
        merged[p] += n; merged[q] += n
        a = p if mean[p][0] >= mean[q][0] else q                   # line on the lighter region's edge
        lines[border(seg, a, q if a == p else p) & (edge >= EDGE_T)] = True
        colour[border(seg, a, q if a == p else p)] = not black[a]
    # lines: real photo edges the skeleton does not already show, thinned to 1 pixel, drawn in the other colour
    from skimage.morphology import skeletonize
    big = cv2.resize(C.crop_aspect(rgb), (W * 4, H * 4), interpolation=cv2.INTER_AREA)
    labb = cv2.cvtColor(cv2.bilateralFilter(big, 9, 30, 7).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    can = np.zeros((H * 4, W * 4), bool)
    for c, (t1, t2) in ((0, (18, 40)), (1, (30, 60)), (2, (30, 60))):       # L, a, b channels
        ch = cv2.normalize(labb[..., c], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) if c else (labb[..., 0] * 2.55).astype(np.uint8)
        can |= cv2.Canny(ch, t1, t2, L2gradient=True) > 0
    cells = can.reshape(H, 4, W, 4).sum(axis=(1, 3)) >= 2
    sk = st[0]; pad = np.pad(sk, 1, mode="edge"); flat = np.ones_like(sk)
    for dy in range(3):
        for dx in range(3): flat &= pad[dy:dy + H, dx:dx + W] == sk
    cand = skeletonize(cells) & flat
    n, labm, stt, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    lines = np.isin(labm, [i for i in range(1, n) if stt[i, cv2.CC_STAT_AREA] >= MINLINE])
    out[lines] = ~sk[lines]
    inner = lines
    st.append(out.copy())
    # rationed hatching
    cand = sorted((i for i in black if abs(dark[i]) < 0.45 and area[i] >= R.MIN_PATTERN and total[i]
                   and merged[i] / total[i] > 0.5), key=lambda i: -(merged[i] / total[i]) * area[i])
    used = 0; yy, xx = np.mgrid[0:H, 0:W]
    for i in cand:
        if used + area[i] > BUDGET * W * H: continue
        used += area[i]; m = seg == i
        out[m] = R.pattern(3 if black[i] else 2, xx[m], yy[m])
    st.append(out.copy())
    out = C.despeckle(out); st.append(out)
    return out, seg, lab, st


if __name__ == "__main__":
    import skimage.data as d
    from PIL import Image
    im = d.astronaut() if len(sys.argv) < 2 else cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    S = 5
    out, seg, lab, st = render(im)
    up = lambda b: np.repeat(np.repeat(np.where(b, 0, 255).astype(np.uint8), S, 0), S, 1)
    g = cv2.resize(cv2.cvtColor(C.crop_aspect(im), cv2.COLOR_RGB2GRAY), (W * S, H * S), interpolation=cv2.INTER_AREA)
    cells = [g, R.region_image(seg, lab, S), up(st[0]), up(st[1]), up(st[3])]
    rows = [np.concatenate([np.pad(c, 3, constant_values=128) for c in cells[:3]], 1),
            np.concatenate([np.pad(c, 3, constant_values=128) for c in cells[3:]] +
                           [np.pad(np.full_like(g, 255), 3, constant_values=128)], 1)]
    p = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "onebit-skeleton.png")
    Image.fromarray(np.concatenate(rows, 0)).save(p); print(p, f"hatched {np.mean(st[3] != st[1]):.2%}")
