"""Looking for Lena 2.0: one openly licensed photo with Lena's breadth of hard cases.

Lena is useful because every kind of hard region is in one frame, mixed together, so tuning a converter on it
can't over-optimise for one feature. This scores that breadth for any image:

  tiles     the image at 512x512's area, cut into 16 px tiles; each tile gets
              contrast  the spread of its greys (standard deviation, 0-1)
              texture   fine-scale detail, |grey - blur(sigma 1)| averaged, over the tile's mean (Weber)
            each split low / mid / high at the corpus's terciles: 9 tile kinds, flat-and-smooth to busy-and-hard
  balance   are all 9 kinds present in like amounts? (entropy of their mix / log 9)
  mixed     is each part of the frame a mix too? (mean over a 4x4 grid of regions of the same entropy)
  range     deep shadows and bright highlights both there? (2nd-98th percentile spread of grey)
  score     the geometric mean of the three, so weakness in any one costs

usage: python3 examples/onebit/lena2.py OUT_DIR IMAGE_OR_DIR...    (scores.csv, ranked; terciles from all inputs)
"""
import csv, os, sys
import cv2, numpy as np

AREA, TILE, REGIONS = 512 * 512, 16, 4


def grey(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None: return None
    s = (AREA / (im.shape[0] * im.shape[1])) ** 0.5
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)


def tiles(g):
    """Per-tile (contrast, texture), as 2-D arrays."""
    h, w = (g.shape[0] // TILE) * TILE, (g.shape[1] // TILE) * TILE
    g = g[:h, :w]
    f = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))
    t = lambda a: a.reshape(h // TILE, TILE, w // TILE, TILE)
    mean = t(g).mean(axis=(1, 3))
    return t(g).std(axis=(1, 3)) / 255, t(f).mean(axis=(1, 3)) / (mean + 10)


def entropy(kinds, n=9):
    p = np.bincount(kinds.ravel(), minlength=n) / kinds.size
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(n))


def score(g, cuts):
    c, t = tiles(g)
    kinds = np.digitize(c, cuts[0]) * 3 + np.digitize(t, cuts[1])
    balance = entropy(kinds)
    hs, ws = kinds.shape[0] // REGIONS, kinds.shape[1] // REGIONS
    mixed = float(np.mean([entropy(kinds[i * hs:(i + 1) * hs, j * ws:(j + 1) * ws])
                           for i in range(REGIONS) for j in range(REGIONS)]))
    lo, hi = np.percentile(g, [2, 98])
    rng = float((hi - lo) / 255)
    return (balance * mixed * rng) ** (1 / 3), balance, mixed, rng


def inputs(args):
    for a in args:
        if os.path.isdir(a):
            for n in sorted(os.listdir(a)):
                if n.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")): yield os.path.join(a, n)
        else: yield a


if __name__ == "__main__":
    out, paths = sys.argv[1], list(inputs(sys.argv[2:]))
    greys = {p: g for p in paths if (g := grey(p)) is not None}
    allc, allt = zip(*(tiles(g) for g in greys.values()))
    allc, allt = np.concatenate([a.ravel() for a in allc]), np.concatenate([a.ravel() for a in allt])
    cuts = (np.percentile(allc, [100 / 3, 200 / 3]), np.percentile(allt, [100 / 3, 200 / 3]))
    rows = sorted(((*score(g, cuts), p) for p, g in greys.items()), reverse=True)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "scores.csv"), "w") as f:
        w = csv.writer(f); w.writerow(["rank", "score", "balance", "mixed", "range", "path"])
        for k, (s, b, m, r, p) in enumerate(rows, 1): w.writerow([k, f"{s:.4f}", f"{b:.3f}", f"{m:.3f}", f"{r:.3f}", p])
    print(f"{len(rows)} images; tercile cuts: contrast {cuts[0].round(4)}, texture {cuts[1].round(4)}")
