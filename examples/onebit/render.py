"""The region renderer: a photo -> 95x63 1-bit picture made the way a pixel artist would, not by thresholding.

1. Regions: the photo is cut into areas of similar colour (in Lab, so a red jumper on green grass of the same
   brightness stays two areas), at the output resolution, and small slivers are merged away.
2. Marks: every region gets one treatment from a small vocabulary, darkest last:
       white, sparse hatch, hatch, cross-hatch, dense cross-hatch, black
   Patterns are aligned to one grid over the whole picture. Regions too small for a pattern to read get white or black.
3. Treatments are chosen together: tone order is kept (a darker region never gets a lighter mark), and neighbours that
   differ clearly in the photo are pushed onto different marks where their tones allow.
4. Dividing lines: where neighbours that differ clearly still share a mark, a 1-pixel line separates them.

Deterministic throughout (fixed parameters; SLIC with a fixed start).

    python3 examples/onebit/render.py              -> onebit-render.png (test photos: photo | XDoG | regions | rendered)
"""
import os, sys
import numpy as np, cv2
from skimage.segmentation import slic
from skimage import graph
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as C

W, H = C.W, C.H
SEGMENTS = 90                   # SLIC's starting regions
MERGE_DE = 9.0                  # merge neighbouring regions closer than this (Lab Delta E)
MIN_AREA = 8                    # smaller regions are merged into their nearest neighbour
MIN_PATTERN = 14                # regions smaller than this get only white or black
DISTINCT = 14.0                 # neighbours this far apart (Delta E) should look different
CONTRAST = 4.0                  # S-curve on tone before choosing marks: higher -> fewer hatched areas
NAMES = ["white", "sparse", "hatch", "cross", "dense", "black"]


def pattern(level, x, y):
    """The marks, aligned to the picture's grid (x, y: arrays of pixel coordinates). Lines only, no chequers:
    1-2 black diagonals on white; 3-4 white diagonals on black (the same lines, reversed)."""
    if level == 0: return np.zeros_like(x, bool)
    if level == 1: return (x + y) % 6 == 0                            # sparse diagonal lines
    if level == 2: return (x + y) % 3 == 0                            # diagonal lines
    if level == 3: return (x + y) % 3 != 0                            # white lines on black
    if level == 4: return (x + y) % 6 != 0                            # sparse white lines on black
    return np.ones_like(x, bool)


DENSITY = None


def densities():
    yy, xx = np.mgrid[0:24, 0:24]
    return [pattern(l, xx, yy).mean() for l in range(6)]


def lab_small(rgb):
    big = cv2.resize(C.crop_aspect(rgb), (W * 4, H * 4), interpolation=cv2.INTER_AREA)
    big = cv2.bilateralFilter(big, 9, 30, 7)
    small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)      # L 0..100
    return small, lab


def regions(rgb):
    small, lab = lab_small(rgb)
    seg = slic(small, n_segments=SEGMENTS, compactness=8, start_label=0, enforce_connectivity=True, convert2lab=True)
    rag = graph.rag_mean_color(lab, seg, mode="distance")
    seg = graph.cut_threshold(seg, rag, MERGE_DE)
    seg = merge_small(seg, lab)
    return seg, lab


def stats(seg, lab):
    ids = np.unique(seg)
    mean = {i: lab[seg == i].mean(0) for i in ids}
    area = {i: int((seg == i).sum()) for i in ids}
    return ids, mean, area


def neighbours(seg):
    pairs = set()
    for a, b in ((seg[:, 1:], seg[:, :-1]), (seg[1:], seg[:-1])):
        m = a != b
        for p, q in zip(a[m].ravel(), b[m].ravel()): pairs.add((min(p, q), max(p, q)))
    return pairs


def merge_small(seg, lab):
    seg = seg.copy()
    while True:
        ids, mean, area = stats(seg, lab)
        small = [i for i in ids if area[i] < MIN_AREA]
        if not small: return seg
        i = min(small, key=lambda k: (area[k], k))
        nb = {q if p == i else p for p, q in neighbours(seg) if i in (p, q)}
        if not nb: return seg
        j = min(nb, key=lambda k: (np.linalg.norm(mean[k] - mean[i]), k))
        seg[seg == i] = j


def choose(seg, lab):
    """Treatment per region: tone by rank (stretched per picture), then neighbours pushed apart."""
    ids, mean, area = stats(seg, lab)
    L = np.array([mean[i][0] for i in ids])
    w = np.array([area[i] for i in ids], float)
    # area-weighted percentiles map lightness to darkness 0..1
    order = np.argsort(L); cum = np.cumsum(w[order]) / w.sum()
    lo = L[order][np.searchsorted(cum, 0.03)]; hi = L[order][min(np.searchsorted(cum, 0.97), len(L) - 1)]
    dark = np.clip((hi - L) / max(hi - lo, 1e-3), 0, 1)
    dens = np.array(densities())
    lev = {}
    for k, i in enumerate(ids):
        if area[i] < MIN_PATTERN: lev[i] = 5 if dark[k] >= 0.5 else 0
        else:
            t = dark[k]; t = 0.5 + 0.5 * np.tanh((t - 0.5) * CONTRAST) / np.tanh(0.5 * CONTRAST)   # towards solids
            lev[i] = int(np.argmin(np.abs(dens - t)))
    # push apart: neighbours clearly different but on one mark -> move the one nearer its band edge, keeping order
    dk = dict(zip(ids, dark))
    for _ in range(3):
        for p, q in sorted(neighbours(seg)):
            if lev[p] != lev[q] or np.linalg.norm(mean[p] - mean[q]) < DISTINCT: continue
            a, b = (p, q) if dk[p] < dk[q] else (q, p)              # a lighter, b darker
            if abs(dk[a] - dk[b]) < 0.06: continue                   # same tone, different hue: a line will do
            small_a, small_b = area[a] < MIN_PATTERN, area[b] < MIN_PATTERN
            if lev[b] < 5 and not small_b and dk[b] - dens[lev[b]] >= dens[lev[a]] - dk[a]: lev[b] += 1
            elif lev[a] > 0 and not small_a: lev[a] -= 1
    return lev, mean, area


def render(rgb):
    seg, lab = regions(rgb)
    lev, mean, area = choose(seg, lab)
    yy, xx = np.mgrid[0:H, 0:W]
    out = np.zeros((H, W), bool)
    for i, l in lev.items():
        m = seg == i
        out[m] = pattern(l, xx[m], yy[m])
    # dividing lines: clearly different neighbours that look alike -> a line on the lighter side's edge
    for p, q in neighbours(seg):
        if np.linalg.norm(mean[p] - mean[q]) < DISTINCT: continue
        if abs(lev[p] - lev[q]) >= 2 or {lev[p], lev[q]} == {0, 5}: continue
        a = p if mean[p][0] >= mean[q][0] else q; b = q if a == p else p
        ma = seg == a
        nb = np.zeros_like(ma)
        nb[:, 1:] |= seg[:, :-1] == b; nb[:, :-1] |= seg[:, 1:] == b
        nb[1:] |= seg[:-1] == b; nb[:-1] |= seg[1:] == b
        edge = ma & nb
        out[edge] = not (lev[a] == 5 and lev[b] == 5) if max(lev[a], lev[b]) < 5 else lev[a] < 5
    # tidy pattern edges: a hatched region meeting plain white gets a black edge; meeting black, a white one
    for p, q in neighbours(seg):
        for a, b in ((p, q), (q, p)):
            if lev[a] not in (1, 2, 3, 4) or lev[b] not in (0, 5): continue
            ma = seg == a; nb = np.zeros_like(ma)
            nb[:, 1:] |= seg[:, :-1] == b; nb[:, :-1] |= seg[:, 1:] == b
            nb[1:] |= seg[:-1] == b; nb[:-1] |= seg[1:] == b
            out[ma & nb] = lev[b] == 0
    return C.despeckle(out), seg, lev


def region_image(seg, lab, S):
    ids = np.unique(seg); img = np.zeros((H, W), np.uint8)
    for i in ids: img[seg == i] = np.clip(lab[seg == i][:, 0].mean() * 2.55, 0, 255)
    b = np.zeros((H, W), bool); b[:, 1:] |= seg[:, 1:] != seg[:, :-1]; b[1:] |= seg[1:] != seg[:-1]
    img[b] = 0
    return np.repeat(np.repeat(img, S, 0), S, 1)


def sheet(images, path, S=3):
    from PIL import Image
    import variants as V
    rows = []
    for name, im in images:
        out, seg, lev = render(im)
        _, lab = lab_small(im)
        g = cv2.resize(cv2.cvtColor(C.crop_aspect(im), cv2.COLOR_RGB2GRAY), (W * S, H * S), interpolation=cv2.INTER_AREA)
        up = lambda b: np.repeat(np.repeat(np.where(b, 0, 255).astype(np.uint8), S, 0), S, 1)
        cells = [g, up(V.v_xdog(im)), region_image(seg, lab, S), up(out)]
        rows.append(np.concatenate([np.pad(c, 3, constant_values=128) for c in cells], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path); print(path)


if __name__ == "__main__":
    import skimage.data as d, glob
    ims = []
    for n in ["astronaut", "chelsea", "coffee", "camera", "coins", "rocket"]:
        im = getattr(d, n)(); ims.append((n, np.stack([im] * 3, -1) if im.ndim == 2 else im))
    oi = sorted(glob.glob(os.path.join(C.__file__.rsplit("examples", 1)[0], "out/openimages/img/*.jpg")))
    for p in oi[3:300:37]: ims.append((os.path.basename(p), cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)))
    sheet(ims, os.path.join(os.path.dirname(os.path.abspath(__file__)), "onebit-render.png"))
