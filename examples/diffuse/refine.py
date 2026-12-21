"""Refinement: draw a 1-bit picture with the ar2 pixel model, then sweep over it K times with a refiner that
re-decides each pixel from everything around it.
Refiner = denoiser trained on corpus images with a random share t (0..30%) of pixels flipped. Inputs per pixel:
  11x11 window of the current picture around the pixel, centre included (121); 12x8 thumbnail of the whole
  current picture (96); 7 classes; position (2); noise level t (1).  Output: probability the clean pixel is black.
A sweep runs in place in raster order (as the Casio would), with t stepping down each sweep.
Shows: ar2 sample, then the picture after 1, 2, 4 and 8 sweeps; and the same starting from random noise.
usage: python3 examples/diffuse/refine.py LABELS_CSV CLASS_DESCRIPTIONS_CSV [out.png]   (env STEPS, GREEDY=1)"""
import os, sys, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import proto as PR, ar2 as A
W, H, R = 95, 63, 5
rng = np.random.default_rng(1)
NOISE_MAX = 0.3

def thumb(v):                                           # (n,H,W) -> (n,96): 12x8 means of the whole picture
    p = np.zeros((len(v), 64, 96), np.float32); p[:, :H, :W] = v
    return p.reshape(len(v), 8, 8, 12, 8).mean((2, 4)).reshape(len(v), 96)

def feats(Vp, TH, oh, t, i, ys, xs):                    # Vp: (n,H+2R,W+2R) padded picture
    win = Vp[i[:, None, None], ys[:, None, None] + np.arange(2 * R + 1)[None, :, None], xs[:, None, None] + np.arange(2 * R + 1)[None, None, :]]
    return np.concatenate([win.reshape(len(i), -1), TH[i], oh[i], PR.pos(ys, xs), t[i][:, None]], 1).astype(np.float32)

def train_refiner(V, cls, tr, steps):
    oh = np.eye(len(A.CLASSES), dtype=np.float32)[cls]; net = None; t0 = time.time()
    for k in range(steps):
        i = rng.choice(tr, 64)                                          # 64 images, 8 pixels each
        t = rng.random(64).astype(np.float32) * NOISE_MAX
        Vc = np.where(rng.random((64, H, W)) < t[:, None, None], -V[i], V[i])
        Vp = np.pad(Vc, ((0, 0), (R, R), (R, R))); TH = thumb(Vc)
        j = np.repeat(np.arange(64), 8); ys = rng.integers(0, H, 512); xs = rng.integers(0, W, 512)
        f = feats(Vp, TH, oh[i], t, j, ys, xs)
        if net is None: net = A.TMLP(f.shape[1], (192, 64))
        net.step(f, (V[i[j], ys, xs] > 0).astype(np.float32), lr=2e-3 if k < steps * 0.7 else 4e-4)
    print(f"refiner: {net.nweights()} weights, trained in {time.time()-t0:.0f}s", flush=True); return net

def sweep(net, v, cls_ids, t, greedy):
    n = len(v); oh = np.eye(len(A.CLASSES), dtype=np.float32)[cls_ids]; Vp = np.pad(v, ((0, 0), (R, R), (R, R))); tt = np.full(n, t, np.float32)
    ii = np.arange(n)
    for y in range(H):
        TH = thumb(Vp[:, R:R + H, R:R + W])
        for x in range(W):
            p = net.prob(feats(Vp, TH, oh, tt, ii, np.full(n, y), np.full(n, x)))
            Vp[:, y + R, x + R] = np.where((p > 0.5) if greedy else (rng.random(n) < p), 1, -1)
    return Vp[:, R:R + H, R:R + W].copy()

if __name__ == "__main__":
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(PR.CORPUS, "..", "refine.png")
    ids = [f[:-4] for f in sorted(os.listdir(PR.CORPUS))]; imgs = PR.load(); cls = A.classes_for(ids, sys.argv[1], sys.argv[2])
    V = PR.enc(imgs); perm = np.random.default_rng(0).permutation(len(ids)); tr = perm[60:]
    A.TMLP.quant = 5
    ar = A.TMLP(A.features(A.local_windows(V[:1]), A.thumbs(V[:1]), cls, np.zeros(1, int), np.zeros(1, int), np.zeros(1, int)).shape[1], (192, 64))
    z = np.load(os.path.join(PR.CORPUS, "..", "ar2-5.npz")); k = len(ar.W)
    ar.W = [z[f"arr_{j}"] for j in range(k)]; ar.b = [z[f"arr_{k+j}"] for j in range(k)]
    ref = train_refiner(V, cls, tr, int(os.environ.get("STEPS", 40000)))
    greedy = os.environ.get("GREEDY", "0") == "1"
    want = np.array([0, 0, 3, 3, 1, 2, 4, 5]); KS = [1, 2, 4, 8]
    T = [0.15, 0.1, 0.06, 0.04, 0.02, 0.01, 0.0, 0.0]                  # noise level the refiner is told, per sweep
    rows = []
    for name, v in (("ar2 sample", PR.enc(A.sample(ar, len(want), want))),
                    ("random noise", np.where(rng.random((len(want), H, W)) < 0.5, 1.0, -1.0).astype(np.float32))):
        rows.append((f"start: {name}", v.copy())); t0 = time.time()
        for s in range(max(KS)):
            v = sweep(ref, v, want, (T if name == "ar2 sample" else [0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.02, 0.0])[s], greedy)
            if s + 1 in KS: rows.append((f"  after {s+1} sweep{'s' * (s > 0)}", v.copy()))
        print(f"  {name}: {max(KS)} sweeps in {time.time()-t0:.0f}s", flush=True)
    out_rows = []
    for name, v in rows:
        r = cv2.copyMakeBorder(np.hstack([cv2.copyMakeBorder(np.where(b > 0, 0, 255).astype(np.uint8), 0, 0, 0, 3, cv2.BORDER_CONSTANT, value=128) for b in v]), 14, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(r, name, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1, cv2.LINE_AA); out_rows.append(r)
    cv2.imwrite(out, cv2.resize(np.vstack(out_rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
