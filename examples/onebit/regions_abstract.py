"""Region-based abstraction:
  1. Segment the photo (SLIC in Lab at 4x, merged by colour similarity).
  2. Classify each region: textured (lots of fine detail energy relative to its area) or smooth.
  3. Fill every region solid black or white from its |rgb| linear lightness (split at a quantile).
  4. Inside smooth regions only, add the |rgb| linear XDoG detail (eyes, nose, mouth survive; hair/feathers don't).
  5. Where two neighbouring regions got the same fill but differ clearly in colour, draw their shared border as a 1-px line."""
import sys, cv2, numpy as np
from skimage.segmentation import slic
from skimage import graph
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G, retina as R
from xdog_metric import run
W, H, UP = R.W, R.H, R.UP
SEGS, MERGE, TEX_T, DARK_Q, BORDER_DE = 160, 8.0, 0.30, 0.40, 14.0

def abstract(rgb, segs=SEGS, merge=MERGE, tex_t=TEX_T, dark_q=DARK_Q, border_de=BORDER_DE, want=False):
    up = cv2.resize(C.crop_aspect(rgb), (W * UP, H * UP), interpolation=cv2.INTER_AREA)
    upf = up.astype(np.float32) / 255; lab = G.lab(upf)
    seg = slic(up, n_segments=segs, compactness=12, start_label=0)
    seg = graph.cut_threshold(seg, graph.rag_mean_color(lab, seg), merge)
    seg = cv2.resize(seg.astype(np.int32).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(int)
    grey = G.norm(G.mag_lin(upf)); g95 = cv2.resize(grey, (W, H), interpolation=cv2.INTER_AREA)
    lab95 = cv2.resize(lab, (W, H), interpolation=cv2.INTER_AREA)
    # texture: fine detail energy (small-scale band-pass) averaged per region
    fine = np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 2.0)); fine = cv2.resize(fine, (W, H), interpolation=cv2.INTER_AREA)
    fine = fine / (np.percentile(fine, 95) + 1e-6)
    ids = np.unique(seg); cut = np.quantile(g95, dark_q)
    black = np.zeros((H, W), bool); smooth = np.zeros((H, W), bool); mean_lab = {}
    for r in ids:
        m = seg == r; mean_lab[r] = lab95[m].mean(0)
        black[m] = g95[m].mean() < cut
        if fine[m].mean() < tex_t: smooth[m] = True
    smooth = cv2.erode(smooth.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    detail = run(cv2.bilateralFilter((grey * 255).astype(np.uint8), 9, 25, 5).astype(np.float32) / 255)
    out = black.copy()
    out[smooth & ~black & detail] = True                              # dark features on light smooth regions
    out[smooth & black & ~detail] = False                             # light features on dark smooth regions
    # borders between same-fill neighbours with a clear colour step
    for dy, dx in ((0, 1), (1, 0)):
        a, b = seg[:H - dy, :W - dx], seg[dy:, dx:]
        diff = (a != b) & (black[:H - dy, :W - dx] == black[dy:, dx:])
        for y, x in zip(*np.nonzero(diff)):
            if np.linalg.norm(mean_lab[a[y, x]] - mean_lab[b[y, x]]) > border_de:
                out[y, x] = ~black[y, x]
    out = C.despeckle(out)
    return (out, seg, smooth) if want else out

if __name__ == "__main__":
    import v1 as V
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    pl = R.lms_from_photo(rgb); pv, pr = V.v1(pl), R.responses(pl)
    res = []
    for tex in (0.2, 0.3, 0.45):
        for dq in (0.3, 0.4, 0.5):
            for bd in (10.0, 18.0):
                b = abstract(rgb, tex_t=tex, dark_q=dq, border_de=bd); res.append((V.compare(b, pv, pr)[0], tex, dq, bd, b))
    res.sort(key=lambda r: r[0])
    for r in res[:4]: print(f"d={r[0]:.1f} tex {r[1]} dark_q {r[2]} border {r[3]}")
    S = 4
    src = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    out, seg, smooth = abstract(rgb, want=True)
    rng = np.random.default_rng(1); pal = rng.integers(60, 230, (seg.max() + 1, 3), dtype=np.uint8)
    segv = pal[seg].copy(); segv[~smooth] //= 3                       # dimmed = textured
    def bw(b): return cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    tiles = [(src, "colour 95x63"), (cv2.resize(segv, (W * S, H * S), interpolation=cv2.INTER_NEAREST), "regions (dim = textured)"),
             (bw(out), f"default  d={V.compare(out, pv, pr)[0]:.1f}"), (bw(res[0][4]), f"metric pick  d={res[0][0]:.1f}")]
    lab = [cv2.putText(cv2.copyMakeBorder(t, 20, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)), n, (4, 14),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA) for t, n in tiles]
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(lab[:2]), np.hstack(lab[2:])]))
