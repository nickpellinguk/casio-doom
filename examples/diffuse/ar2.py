"""Pixel-by-pixel generator, developed: wider context, a whole-picture-so-far thumbnail, class labels, 2-bit weights.

Inputs for pixel (y, x), all in {-1, 0, +1} or small reals:
  local    - 6 rows above, 15 wide (x-7..x+7), plus 7 pixels to the left: 97 values (outside the frame = 0)
  thumb    - 12x8 thumbnail of the picture so far (8x8 blocks, mean of finished rows, unfinished = 0): 96 values
  class    - one-hot of 7 coarse classes (person, vehicle, aircraft, animal, food, plant, other)
  position - y, x scaled to -1..1
Network: 202 -> 192 -> 64 -> 1. Weights 5-level {-1, -0.5, 0, +0.5, +1} x a per layer, packed 3 per 7 bits (MODES=0,3 for float/ternary), trained with a straight-through
estimator; float shadow weights only during training. Held-out score: bits per image (lower is better).
usage: python3 examples/diffuse/ar2.py LABELS_CSV CLASS_DESCRIPTIONS_CSV|- [out.png]"""
import os, sys, csv, time, collections, numpy as np, cv2
from numpy.lib.stride_tricks import sliding_window_view as swv
sys.path.insert(0, os.path.dirname(__file__))
import proto as PR
W, H, RU, HW, LEFT = 95, 63, 6, 7, 7
CLASSES = ["person", "aircraft", "vehicle", "animal", "food", "plant", "other"]
RULES = [("person", {"Person", "Man", "Woman", "Girl", "Boy", "Human face", "Human body"}),
         ("aircraft", {"Aircraft", "Airplane", "Aviation"}),
         ("vehicle", {"Land vehicle", "Car", "Vehicle", "Truck", "Bus", "Motorcycle", "Bicycle"}),
         ("animal", {"Animal", "Mammal", "Bird", "Dog", "Cat", "Fauna", "Horse"}),
         ("food", {"Food", "Dish", "Cuisine", "Meal", "Baked goods", "Produce"}),
         ("plant", {"Plant", "Flower", "Flora", "Tree", "Petal"})]
rng = np.random.default_rng(0)
CTX_NOISE = float(os.environ.get("CTX_NOISE", 0))   # share of window pixels flipped while training (robustness to own mistakes)
NAMES = {0: 'float', 3: '3-level', 5: '5-level'}

def classes_for(ids, labels_csv, desc_csv):
    names = {r[0]: r[1] for r in csv.reader(open(desc_csv, encoding="utf-8")) if len(r) >= 2} if desc_csv and desc_csv != "-" else {}
    have = collections.defaultdict(set); idset = set(ids)
    for r in csv.DictReader(open(labels_csv)):
        if r["ImageID"] in idset and float(r["Confidence"] or 0) >= 1: have[r["ImageID"]].add(names.get(r["LabelName"]) or r.get("DisplayName") or "")
    out = []
    for i in ids:
        out.append(next((k for k, (c, s) in enumerate(RULES) if have[i] & s), len(CLASSES) - 1))
    return np.array(out)

LOC = np.zeros((RU + 1, 2 * HW + 1), bool); LOC[:RU, :] = True; LOC[RU, HW - LEFT:HW] = True

def local_windows(v):                       # (N,H,W) -> (N,H,W,RU+1,2HW+1): rows y-RU..y, cols x-HW..x+HW
    p = np.pad(v, ((0, 0), (RU, 0), (HW, HW)))
    return swv(p, (RU + 1, 2 * HW + 1), axis=(1, 2))

def thumbs(v):                              # (N,H,W) -> (N,H,96): thumbnail of rows < y
    p = np.pad(v, ((0, 0), (0, 1), (0, 1)))[:, :64, :96]
    rb = p.reshape(len(v), 64, 12, 8).sum(3)                           # row x block-column sums
    cum = np.concatenate([np.zeros((len(v), 1, 12), np.float32), np.cumsum(rb, 1)], 1)   # rows < r
    out = np.zeros((len(v), H, 8, 12), np.float32)
    for y in range(H):
        for by in range(8):
            lo, hi = 8 * by, 8 * by + 8
            out[:, y, by] = cum[:, min(y, hi)] - cum[:, min(y, lo)]
    return (out / 64).reshape(len(v), H, 96)

def q5(w):
    """5 levels {-1, -0.5, 0, +0.5, +1} x a per layer; a chosen (grid search) to minimise squared error."""
    best = None
    for a in np.abs(w).mean() * np.linspace(1.0, 4.0, 13):
        q = np.clip(np.round(w / a * 2), -2, 2) / 2 * a; e = float(((q - w) ** 2).sum())
        if best is None or e < best[0]: best = (e, a, q)
    return best[2].astype(np.float32), best[1]

def pack5(levels):
    """levels in {-2..2} (= -1..+1 in halves), flattened; three per 7-bit code (5^3 = 125 <= 128)."""
    l = np.asarray(levels).ravel() + 2; l = np.concatenate([l, np.full(-len(l) % 3, 2)])
    return (l[0::3] + 5 * l[1::3] + 25 * l[2::3]).astype(np.uint8)

def unpack5(codes, n):
    c = codes.astype(int); return np.stack([c % 5, c // 5 % 5, c // 25], 1).ravel()[:n] - 2

class TMLP(PR.MLP):
    """MLP whose forward pass uses quantised weights (straight-through estimator): quant = 0 (float), 3 or 5 levels."""
    quant = 5
    def q(s, w):
        if not s.quant: return w
        if s.quant == 5: return q5(w)[0]
        t = 0.7 * np.abs(w).mean(); m = np.abs(w) > t
        a = np.abs(w[m]).mean() if m.any() else 0.0
        return (np.sign(w) * m * a).astype(np.float32)
    def forward(s, x):
        hs = [x]; Wq = [s.q(w) for w in s.W]; s._Wq = Wq
        for i, (w, b) in enumerate(zip(Wq, s.b)):
            x = x @ w + b
            if i < len(Wq) - 1: x = np.maximum(x, 0)
            hs.append(x)
        return hs
    def step(s, x, y, wt=None, lr=2e-3):
        hs = s.forward(x); z = hs[-1][:, 0]; p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = ((p - y)[:, None] / len(y)).astype(np.float32); gw, gb = [], []
        for i in range(len(s.W) - 1, -1, -1):
            gw.insert(0, hs[i].T @ g); gb.insert(0, g.sum(0))
            if i: g = (g @ s._Wq[i].T) * (hs[i] > 0)
        s.t += 1
        for j, (p_, g_) in enumerate(zip(s.W + s.b, gw + gb)):
            s.m[j] = 0.9 * s.m[j] + 0.1 * g_; s.v[j] = 0.999 * s.v[j] + 0.001 * g_ * g_
            p_ -= lr * (s.m[j] / (1 - 0.9 ** s.t)) / (np.sqrt(s.v[j] / (1 - 0.999 ** s.t)) + 1e-8)
        return float(-np.mean(y * np.log(p + 1e-6) + (1 - y) * np.log(1 - p + 1e-6)))

def features(LW, TH, cls, i, ys, xs):
    n = len(i); oh = np.zeros((n, len(CLASSES)), np.float32); oh[np.arange(n), cls[i]] = 1
    return np.concatenate([LW[i, ys, xs][:, LOC], TH[i, ys], oh, PR.pos(ys, xs)], 1)

def bits_per_image(net, LW, TH, cls, imgs, idx):
    tot = 0.0
    for i in idx:
        ii = np.full(H * W, i); ys, xs = np.divmod(np.arange(H * W), W)
        p = np.clip(net.prob(features(LW, TH, cls, ii, ys, xs)), 1e-6, 1 - 1e-6)
        y = imgs[i, ys, xs]; tot += -np.sum(np.where(y, np.log2(p), np.log2(1 - p)))
    return tot / len(idx)

def sample(net, n, cls_ids):
    v = np.zeros((n, H, W), np.float32); oh = np.zeros((n, len(CLASSES)), np.float32); oh[np.arange(n), cls_ids] = 1
    for y in range(H):
        th = thumbs(v)[:, y]
        for x in range(W):
            p = np.pad(v[:, max(0, y - RU):y + 1, :], ((0, 0), (0, 0), (HW, HW)))
            win = np.zeros((n, RU + 1, 2 * HW + 1), np.float32); win[:, RU + 1 - p.shape[1]:, :] = p[:, :, x:x + 2 * HW + 1]
            f = np.concatenate([win[:, LOC], th, oh, np.repeat(PR.pos(np.array([y]), np.array([x])), n, 0)], 1)
            v[:, y, x] = np.where(rng.random(n) < net.prob(f), 1, -1)
    return v > 0

if __name__ == "__main__":
    labels_csv, desc_csv = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(PR.CORPUS, "..", "ar2-samples.png")
    files = sorted(os.listdir(PR.CORPUS)); ids = [f[:-4] for f in files]
    imgs = PR.load(); cls = classes_for(ids, labels_csv, desc_csv)
    print("classes:", {c: int((cls == k).sum()) for k, c in enumerate(CLASSES)}, flush=True)
    V = PR.enc(imgs); LW = local_windows(V); TH = thumbs(V)
    perm = rng.permutation(len(imgs)); test, train_i = perm[:60], perm[60:]
    steps = int(os.environ.get("STEPS", 40000)); results = {}
    modes = [int(m) for m in os.environ.get("MODES", "5").split(",")]
    for quant in modes:
        TMLP.quant = quant
        x0 = features(LW, TH, cls, train_i[:2], np.zeros(2, int), np.zeros(2, int))
        net = TMLP(x0.shape[1], tuple(int(h) for h in os.environ.get("HIDDEN", "192,64").split(","))); t0 = time.time(); ls = []
        for k in range(steps):
            i = rng.choice(train_i, 512); ys = rng.integers(0, H, 512); xs = rng.integers(0, W, 512)
            f = features(LW, TH, cls, i, ys, xs)
            if CTX_NOISE: f[:, :LOC.sum()] *= np.where(rng.random((len(i), LOC.sum())) < CTX_NOISE, -1, 1)   # flip some drawn pixels
            ls.append(net.step(f, imgs[i, ys, xs].astype(np.float32),
                               lr=2e-3 if k < steps * 0.7 else 4e-4))
            if (k + 1) % (steps // 4) == 0: print(f"  {NAMES[quant]} step {k+1}: loss {np.mean(ls[-1000:]):.4f} {time.time()-t0:.0f}s", flush=True)
        bpi = bits_per_image(net, LW, TH, cls, imgs, test); results[quant] = (net, bpi)
        print(f"  {NAMES[quant]}: {net.nweights()} weights, held-out {bpi:.0f} bits/image", flush=True)
        np.savez(os.path.join(PR.CORPUS, "..", f"ar2-{quant}.npz"), *net.W, *net.b)
    best = min(results, key=lambda m: results[m][1] if m else 1e9); TMLP.quant = best; net = results[best][0]
    if best == 5:                                        # check the 7-bits-per-3-weights packing round-trips
        nbytes = 0
        for w in net.W:
            q, a = q5(w); lv = np.round(q / a * 2).astype(int); code = pack5(lv)
            assert (unpack5(code, lv.size) == lv.ravel()).all(); nbytes += len(code) * 7 / 8
        print(f"  5-level packed: {nbytes / 1024:.1f} KB of weights (7 bits per 3)", flush=True)
    rows = []
    for k, c in enumerate(CLASSES):
        s = sample(net, 5, np.full(5, k))
        r = np.hstack([np.where(b, 0, 255).astype(np.uint8) for b in s])
        r = cv2.copyMakeBorder(r, 16, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(r, c, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1, cv2.LINE_AA); rows.append(r)
    cv2.imwrite(out, cv2.resize(np.vstack(rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
