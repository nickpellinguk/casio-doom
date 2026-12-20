"""Converter driven by the retina model's readout of the photo.
  skeleton: coarse (parasol-scale) lightness -> black/white masses, smoothed, small islands removed
  lines:    fine midget readout. In white areas ink goes where the OFF light/dark response or the
            red-green response is strong (the dark side of an edge, a dark line, a colour edge grey would lose);
            in black areas white goes where the ON response is strong.
  Nothing is drawn where the retina reports nothing."""
import sys, cv2, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import retina as R, convert as C, greys as G
W, H, UP = R.W, R.H, R.UP
LINE_T, RG_W, DARK_Q, MIN_ISLAND, MIN_LINE = 0.45, 0.6, 0.38, 6, 3

def pool(x): return x.reshape(H, UP, W, UP).mean(axis=(1, 3))
def maxpool(x): return x.reshape(H, UP, W, UP).max(axis=(1, 3))

def components(b, n):
    k, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
    return np.isin(lab, [i for i in range(1, k) if st[i, cv2.CC_STAT_AREA] >= n])

def ridges(e, t):
    """Trace ridges of a 4x response field as 1-sample curves, then redraw them on the 95x63 grid as 1-pixel strokes."""
    from skimage.morphology import skeletonize
    e = cv2.GaussianBlur(e.astype(np.float32), (0, 0), 0.8)
    # ridge = local max across the ridge direction (Hessian eigenvector), above threshold
    dxx = cv2.Sobel(e, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(e, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(e, cv2.CV_32F, 1, 1)
    lam = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)       # most negative curvature
    ridge = (lam < 0) & (e > t)
    sk = skeletonize(components(ridge, 8))                                        # 1-sample centre lines at 4x
    hits = sk.reshape(H, UP, W, UP).sum(axis=(1, 3)) >= 2                         # rasterise onto the Casio grid
    hits = cv2.morphologyEx(hits.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)).astype(bool)
    return components(skeletonize(hits), MIN_LINE)                               # 1-pixel strokes

def convert(rgb, line_t=LINE_T, rg_w=RG_W, dark_q=DARK_Q):
    c = R.cones(R.lms_from_photo(rgb)); L, M = c[..., 0], c[..., 1]; lum = (L + M) / 2
    mid = R.blur(lum, 0.6) - R.blur(lum, 3.6); rg = R.blur(L - M, 0.6) - R.blur(L - M, 3.6)
    coarse = pool(R.blur(lum, 4.7))                                   # one Casio pixel
    # skeleton: darkest dark_q fraction of coarse lightness, smoothed, small islands absorbed
    black = coarse < np.quantile(coarse, dark_q)
    black = cv2.medianBlur(black.astype(np.uint8) * 255, 3) > 0
    black = components(black, MIN_ISLAND); black = ~components(~black, MIN_ISLAND)
    # lines from the fine readout, normalised by the photo's own response range
    s1 = np.percentile(np.abs(mid), 99); s2 = np.percentile(np.abs(rg), 99)
    off = np.maximum(-mid, 0) / s1 + rg_w * np.abs(rg) / s2
    on = np.maximum(mid, 0) / s1
    ink = ridges(off, line_t) & ~black
    gap = ridges(on, line_t) & black
    out = black.copy(); out[ink] = True; out[gap] = False
    return C.despeckle(out)

if __name__ == "__main__":
    import v1 as V
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    pl = R.lms_from_photo(rgb); pv, pr = V.v1(pl), R.responses(pl)
    best = None
    for lt in (0.3, 0.45, 0.6, 0.8):
        for dq in (0.25, 0.32, 0.38, 0.45):
            b = convert(rgb, lt, RG_W, dq); t = V.compare(b, pv, pr)
            print(f"line_t {lt:.2f} dark_q {dq:.2f}  total {t[0]:.1f}  V1 {t[1]:.1f}  retina {t[2]:.1f}  ink {b.mean():.2f}")
            if best is None or t[0] < best[0]: best = (t[0], lt, dq, b)
    print("best", best[:3])
    cv2.imwrite(sys.argv[2], cv2.resize(np.where(convert(rgb), 0, 255).astype(np.uint8), (W * 6, H * 6), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(sys.argv[2].replace(".png", "-best.png"), cv2.resize(np.where(best[3], 0, 255).astype(np.uint8), (W * 6, H * 6), interpolation=cv2.INTER_NEAREST))
