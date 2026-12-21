"""Deterministic perceptual comparison of a 95x63 1-bit image with its source photo.

Three terms, each in 0..1, higher is better:
  tone   - halftoning-style HVS error: blur both the 1-bit image and the reference lightness with a Gaussian
           eye model (sigma 1.2 px), then 1 - RMSE. Reference lightness is the Helmholtz-Kohlrausch L**
           (CIE L* plus a chroma term), so colour contrast counts, independent of any grey method under test.
  struct - SSIM between the eye-blurred 1-bit image and the reference at 95x63 (local mean, contrast, correlation).
  edges  - F-score between the 1-bit image's black/white boundaries and the strong colour edges of the source
           (CIELAB Delta-E gradient at 4x, pooled), with 1 px tolerance.
score = geometric mean of the three, so a method can't win on one term while failing another."""
import sys, cv2, numpy as np
from skimage.metrics import structural_similarity
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G
W, H, UP = 95, 63, 4

def reference(rgb):
    up = cv2.resize(C.crop_aspect(rgb), (W * UP, H * UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lab = G.lab(up)
    L = cv2.resize(G.hk(up), (W, H), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0) / 8; gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1) / 8
    de = np.sqrt((gx ** 2 + gy ** 2).sum(2))                         # Delta-E per pixel step at 4x
    de = de.reshape(H, UP, W, UP).max(axis=(1, 3))
    edges = de >= max(6.0, np.percentile(de, 80))                       # strong, visible colour edges
    return L.astype(np.float32), edges

def boundaries(b):
    b = b.astype(np.uint8)
    return (cv2.dilate(b, np.ones((3, 3), np.uint8)) != cv2.erode(b, np.ones((3, 3), np.uint8)))

def score(binary, ref):
    L, edges = ref
    vis = cv2.GaussianBlur(np.where(binary, 0.0, 1.0).astype(np.float32), (0, 0), 1.2)
    Lb = cv2.GaussianBlur(L, (0, 0), 1.2)
    tone = 1 - float(np.sqrt(((vis - Lb) ** 2).mean()))
    struct = max(0.0, float(structural_similarity(vis, Lb, data_range=1.0, gaussian_weights=True, sigma=1.5)))
    bd = boundaries(binary); k = np.ones((3, 3), np.uint8)
    prec = (bd & cv2.dilate(edges.astype(np.uint8), k).astype(bool)).sum() / max(bd.sum(), 1)
    rec = (edges & cv2.dilate(bd.astype(np.uint8), k).astype(bool)).sum() / max(edges.sum(), 1)
    f = 2 * prec * rec / max(prec + rec, 1e-9)
    total = float(np.cbrt(max(tone, 1e-6) * max(struct, 1e-6) * max(f, 1e-6)))
    return dict(score=total, tone=tone, struct=struct, edges=f)

if __name__ == "__main__":
    import variants as V, linmag as LM
    from xdog_metric import run
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB); ref = reference(rgb)
    up = cv2.resize(C.crop_aspect(rgb), (W * UP, H * UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    rows = [(n, run(G.norm(np.asarray(f(up), np.float32)) if n != "luma 601" else f(up).astype(np.float32))) for n, f in G.METHODS]
    rows += [(n, run(np.clip(np.asarray(f(up), np.float32), 0, 1))) for n, f in LM.VARIANTS[1:2]]
    rows += [("all white", np.zeros((H, W), bool)), ("all black", np.ones((H, W), bool)),
             ("threshold L** at mean", ref[0] < ref[0].mean())]
    print(f"{'method':34s} score  tone  struct edges")
    for n, b in sorted(rows, key=lambda r: -score(r[1], ref)["score"]):
        s = score(b, ref); print(f"{n:34s} {s['score']:.3f}  {s['tone']:.3f} {s['struct']:.3f}  {s['edges']:.3f}")
