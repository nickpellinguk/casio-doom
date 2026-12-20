"""Line-drawing stages (no fills, no chequer), after Coherent Line Drawing (Kang, Lee & Chui 2007), simplified.
  1. find:     edge tangent flow from the smoothed structure tensor of |rgb| linear grey at 4x; DoG across the flow,
               then averaged along it (a short line-integral convolution), so strokes are long and coherent.
  2. choose:   threshold, thin to centre lines, trace as curves; rank by length x contrast; keep the strongest
               up to an ink budget. Short compact dark blobs from the retina OFF readout (eyes, nostrils) are kept as marks.
  3. simplify: Douglas-Peucker on each curve at Casio-pixel tolerance.
  4. draw:     rasterise on 95x63, then thin so every stroke is 1 px with no doubled corners."""
import sys, cv2, numpy as np
from skimage.morphology import skeletonize
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import convert as C, greys as G, retina as R
W, H, UP = 95, 63, 4
SIG_T, SIG_FLOW, DOG_S, DOG_K, LIC_STEPS, THRESH = 1.5, 3.0, 1.2, 1.6, 6, 0.35
MIN_LEN, INK, EPS = 10, 0.10, 0.7

def flow(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    J = [cv2.GaussianBlur(a, (0, 0), SIG_FLOW) for a in (gx * gx, gx * gy, gy * gy)]
    ang = 0.5 * np.arctan2(2 * J[1], J[0] - J[2])               # gradient direction
    return np.cos(ang + np.pi / 2), np.sin(ang + np.pi / 2)      # tangent

def fdog(g):
    tx, ty = flow(g)
    dog = cv2.GaussianBlur(g, (0, 0), DOG_S) - cv2.GaussianBlur(g, (0, 0), DOG_S * DOG_K)
    h, w = g.shape; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); acc = dog.copy(); n = 1
    for sgn in (1, -1):                                          # average along the flow both ways
        x, y = xx.copy(), yy.copy()
        for _ in range(LIC_STEPS):
            ix = np.clip(x.round().astype(int), 0, w - 1); iy = np.clip(y.round().astype(int), 0, h - 1)
            x += sgn * tx[iy, ix]; y += sgn * ty[iy, ix]
            acc += cv2.remap(dog, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); n += 1
    return -acc / n                                              # positive on the dark side of an edge / on dark lines

def trace(sk):
    cs, _ = cv2.findContours(sk.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :] for c in cs]

def draw(rgb, ink=INK, want=False):
    up = cv2.resize(C.crop_aspect(rgb), (W * UP, H * UP), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    grey = G.norm(G.mag_lin(up)).astype(np.float32)
    grey = cv2.bilateralFilter(grey, 9, 0.1, 5)
    f = fdog(grey); f = f / (np.percentile(f, 99.5) + 1e-6)
    sk = skeletonize(f > THRESH)
    curves = []
    for c in trace(sk):
        L = cv2.arcLength(c.reshape(-1, 1, 2).astype(np.float32), False) / 2   # contour walks both sides
        if L < MIN_LEN: continue
        con = float(f[c[:, 1], c[:, 0]].mean()); curves.append((L * con, L, c))
    curves.sort(key=lambda t: -t[0])
    out = np.zeros((H, W), np.uint8); kept = []
    for score, L, c in curves:
        p = cv2.approxPolyDP(c.reshape(-1, 1, 2).astype(np.float32) / UP, EPS, True)
        p = np.round(p).astype(np.int32)
        trial = out.copy(); cv2.polylines(trial, [p], False, 1, 1, cv2.LINE_8)
        if trial.mean() > ink: break
        out = trial; kept.append(p)
    # features: compact dark blobs in the retina OFF readout (eyes, nostrils, mouth corners)
    c = R.cones(R.lms_from_photo(rgb)); lum = (c[..., 0] + c[..., 1]) / 2
    off = np.maximum(-(R.blur(lum, 1.2) - R.blur(lum, 4.8)), 0)
    off = off.reshape(H, UP, W, UP).mean(axis=(1, 3)); off /= np.percentile(off, 99.7) + 1e-6
    n, lab, st, _ = cv2.connectedComponentsWithStats((off > 0.6).astype(np.uint8), connectivity=8)
    marks = np.isin(lab, [i for i in range(1, n) if 1 <= st[i, cv2.CC_STAT_AREA] <= 6])
    out = skeletonize(out.astype(bool)) | marks
    return (out, f, sk, marks) if want else out

if __name__ == "__main__":
    rgb = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    S = 4
    src = cv2.resize(cv2.resize(cv2.cvtColor(C.crop_aspect(rgb), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA), (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    bw = lambda b: cv2.cvtColor(cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    tiles = [(src, "colour 95x63")]
    out, f, sk, marks = draw(rgb, want=True)
    tiles.append((cv2.cvtColor(cv2.resize((np.clip(1 - f, 0, 1) * 255).astype(np.uint8), (W * S, H * S)), cv2.COLOR_GRAY2BGR), "1. flow DoG (4x)"))
    tiles.append((cv2.cvtColor(cv2.resize(np.where(sk, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR), "2. centre lines (4x)"))
    for ink in (0.06, 0.10, 0.15):
        tiles.append((bw(draw(rgb, ink)), f"3-4. strokes, ink budget {ink:.0%}"))
    tiles.append((bw(marks), "feature marks"))
    tiles.append((np.full_like(src, 255), ""))
    lab = [cv2.putText(cv2.copyMakeBorder(t, 20, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)), n, (4, 14),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA) for t, n in tiles]
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(lab[i:i + 4]) for i in (0, 4)]))
