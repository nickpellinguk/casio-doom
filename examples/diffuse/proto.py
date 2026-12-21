"""Prototype generators for 95x63 1-bit images, sized for the Casio (numpy only, trained on out/corpus).

All three use the same tiny local network: a window around one pixel (+ a few extra inputs) -> MLP -> P(black).
  ar    - pixel by pixel, raster order; window = 4 rows above (11 wide) + 5 pixels to the left (causal)
  mask  - iterative unmasking (MaskGIT-style); 11x11 window of {black, white, unknown}, + fraction unknown
  flip  - bit-flip diffusion; 11x11 window of noisy pixels, + noise level; predicts the clean pixel
Extra inputs for all: pixel position (y, x) so the net knows where it is in the frame.
Pixel encoding: black +1, white -1, outside the frame / unknown 0.
usage: python3 examples/diffuse/proto.py [ar|mask|flip|all] [samples.png]"""
import os, sys, time, numpy as np, cv2
from numpy.lib.stride_tricks import sliding_window_view as swv
W, H, R, K = 95, 63, 5, 5                  # image; window radius (11x11); AR rows above / half width
CORPUS = os.environ.get("CORPUS") or os.path.join(os.path.dirname(__file__), "..", "..", "out", "corpus")
rng = np.random.default_rng(0)

def load(limit=None):
    fs = sorted(os.listdir(CORPUS))[:limit]
    return np.stack([cv2.imread(os.path.join(CORPUS, f), 0) < 128 for f in fs])   # True = black

def enc(b): return np.where(b, 1.0, -1.0).astype(np.float32)

def pos(ys, xs): return np.stack([ys / (H - 1) * 2 - 1, xs / (W - 1) * 2 - 1], 1).astype(np.float32)

def windows(v):                            # v: (N,H,W) in {-1,0,+1} -> (N,H,W,11,11), zero padded
    p = np.pad(v, ((0, 0), (R, R), (R, R)))
    return swv(p, (2 * R + 1, 2 * R + 1), axis=(1, 2))

AR_MASK = np.zeros((2 * R + 1, 2 * R + 1), bool); AR_MASK[R - 4:R, :] = True; AR_MASK[R, :R] = True

# ---- tiny MLP with Adam (numpy) ----
class MLP:
    def __init__(s, n_in, hidden=(96, 64)):
        dims = (n_in,) + hidden + (1,)
        s.W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(dims[:-1], dims[1:])]
        s.b = [np.zeros(b, np.float32) for b in dims[1:]]
        s.m = [np.zeros_like(p) for p in s.W + s.b]; s.v = [np.zeros_like(p) for p in s.W + s.b]; s.t = 0
    def nweights(s): return sum(w.size for w in s.W)
    def forward(s, x):
        hs = [x]
        for i, (w, b) in enumerate(zip(s.W, s.b)):
            x = x @ w + b
            if i < len(s.W) - 1: x = np.maximum(x, 0)
            hs.append(x)
        return hs
    def prob(s, x): return 1 / (1 + np.exp(-np.clip(s.forward(x)[-1][:, 0], -30, 30)))
    def step(s, x, y, wt=None, lr=2e-3):
        hs = s.forward(x); z = hs[-1][:, 0]; p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = (p - y)[:, None].astype(np.float32)
        if wt is not None: g *= wt[:, None]
        g /= len(y); gw, gb = [], []
        for i in range(len(s.W) - 1, -1, -1):
            gw.insert(0, hs[i].T @ g); gb.insert(0, g.sum(0))
            if i: g = (g @ s.W[i].T) * (hs[i] > 0)
        s.t += 1
        for j, (p_, g_) in enumerate(zip(s.W + s.b, gw + gb)):
            s.m[j] = 0.9 * s.m[j] + 0.1 * g_; s.v[j] = 0.999 * s.v[j] + 0.001 * g_ * g_
            p_ -= lr * (s.m[j] / (1 - 0.9 ** s.t)) / (np.sqrt(s.v[j] / (1 - 0.999 ** s.t)) + 1e-8)
        eps = 1e-6; return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))

# ---- feature builders: each returns (features, targets) for a batch of random pixels ----
def batch_ar(imgs, n):
    i = rng.integers(0, len(imgs), n); ys = rng.integers(0, H, n); xs = rng.integers(0, W, n)
    win = WIN[i, ys, xs][:, AR_MASK]
    return np.concatenate([win, pos(ys, xs)], 1), imgs[i, ys, xs].astype(np.float32), None

def batch_mask(imgs, n):
    i = rng.integers(0, len(imgs), n); ys = rng.integers(0, H, n); xs = rng.integers(0, W, n)
    r = np.cos(rng.random(n) * np.pi / 2).astype(np.float32)          # fraction unknown, cosine-weighted
    win = WIN[i, ys, xs].reshape(n, -1).copy()
    win[rng.random(win.shape) < r[:, None]] = 0
    win[:, (2 * R + 1) ** 2 // 2] = 0                                   # centre always unknown
    return np.concatenate([win, r[:, None], pos(ys, xs)], 1), imgs[i, ys, xs].astype(np.float32), None

def batch_flip(imgs, n):
    i = rng.integers(0, len(imgs), n); ys = rng.integers(0, H, n); xs = rng.integers(0, W, n)
    t = rng.random(n).astype(np.float32)                                # flip prob = t/2 (t=1: pure noise)
    win = WIN[i, ys, xs].reshape(n, -1).copy()
    win[(win != 0) & (rng.random(win.shape) < t[:, None] / 2)] *= -1
    return np.concatenate([win, t[:, None], pos(ys, xs)], 1), imgs[i, ys, xs].astype(np.float32), None

BATCH = {"ar": batch_ar, "mask": batch_mask, "flip": batch_flip}

def train(kind, imgs, steps, bs=512):
    x, y, _ = BATCH[kind](imgs, 8); net = MLP(x.shape[1]); t0 = time.time(); ls = []
    for k in range(steps):
        x, y, wt = BATCH[kind](imgs, bs); ls.append(net.step(x, y, wt, lr=2e-3 if k < steps * 0.7 else 5e-4))
        if (k + 1) % (steps // 5) == 0: print(f"  {kind} step {k+1}: loss {np.mean(ls[-500:]):.4f}  {time.time()-t0:.0f}s", flush=True)
    return net

# ---- samplers ----
YS, XS = np.mgrid[0:H, 0:W]; P = pos(YS.ravel(), XS.ravel())

def sample_ar(net, n):
    v = np.zeros((n, H, W), np.float32)
    for y in range(H):
        for x in range(W):
            p = np.pad(v[:, max(0, y - 4):y + 1, :], ((0, 0), (0, 0), (R, R)))
            win = np.zeros((n, 2 * R + 1, 2 * R + 1), np.float32)
            rows = p.shape[1]; win[:, R + 1 - rows:R + 1, :] = p[:, :, x:x + 2 * R + 1]
            f = np.concatenate([win[:, AR_MASK], np.repeat(pos(np.array([y]), np.array([x])), n, 0)], 1)
            v[:, y, x] = np.where(rng.random(n) < net.prob(f), 1, -1)
    return v > 0

def sample_mask(net, n, rounds=16):
    v = np.zeros((n, H, W), np.float32)
    for k in range(rounds):
        r = np.cos((k / rounds) * np.pi / 2); r_next = np.cos(((k + 1) / rounds) * np.pi / 2)
        unk = v == 0; frac = unk.reshape(n, -1).mean(1)
        f = np.concatenate([windows(v).reshape(n * H * W, -1), np.repeat(frac, H * W)[:, None], np.tile(P, (n, 1))], 1)
        p = net.prob(f).reshape(n, H, W); draw = np.where(rng.random(p.shape) < p, 1.0, -1.0)
        conf = np.where(unk, np.maximum(p, 1 - p) + rng.gumbel(size=p.shape) * 0.05 * (1 - k / rounds), -np.inf)
        keep = int(round(H * W * (1 - r_next)))                           # pixels known after this round
        for j in range(n):
            known = (~unk[j]).sum(); add = max(keep - known, 0)
            if add: idx = np.argsort(-conf[j].ravel())[:add]; v[j].ravel()[idx] = draw[j].ravel()[idx]
    return v > 0

def sample_flip(net, n, steps=24):
    v = np.where(rng.random((n, H, W)) < 0.5, 1.0, -1.0).astype(np.float32)
    ts = np.linspace(1, 0, steps + 1)
    for k in range(steps):
        f = np.concatenate([windows(v).reshape(n * H * W, -1), np.full((n * H * W, 1), ts[k], np.float32), np.tile(P, (n, 1))], 1)
        p = net.prob(f).reshape(n, H, W); x0 = np.where(rng.random(p.shape) < p, 1.0, -1.0)
        v = np.where(rng.random(p.shape) < ts[k + 1] / 2, -x0, x0).astype(np.float32)
    return v > 0

SAMPLE = {"ar": sample_ar, "mask": sample_mask, "flip": sample_flip}

if __name__ == "__main__":
    kinds = ["ar", "mask", "flip"] if len(sys.argv) < 2 or sys.argv[1] == "all" else [sys.argv[1]]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CORPUS, "..", "diffuse-samples.png")
    imgs = load(); WIN = windows(enc(imgs)); print(f"{len(imgs)} images", flush=True)
    rows = [np.hstack([np.where(imgs[k], 0, 255).astype(np.uint8) for k in rng.choice(len(imgs), 6, replace=False)])]
    for kind in kinds:
        net = train(kind, imgs, int(os.environ.get("STEPS", 6000)))
        print(f"  {kind}: {net.nweights()} weights", flush=True)
        s = SAMPLE[kind](net, 6); rows.append(np.hstack([np.where(b, 0, 255).astype(np.uint8) for b in s]))
        np.savez(os.path.join(CORPUS, "..", f"diffuse-{kind}.npz"), *net.W, *net.b)
    sheet = np.vstack([cv2.copyMakeBorder(r, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=128) for r in rows])
    cv2.imwrite(out, cv2.resize(sheet, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
