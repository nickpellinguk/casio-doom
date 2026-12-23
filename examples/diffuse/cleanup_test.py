"""Test: can a small clean-up network turn a 4-bit grey image (GREY=48x32 default, or e.g. 96x64; WIN=5 window) into the converter's 95x63 1-bit drawing?
Uses the TRUE grey of each photo (no generator). For each final pixel the net sees:
  grey  - WINxWIN grey cells around the pixel's cell (25), plus where the pixel sits inside its cell (2)
  drawn - (causal variant only) 1-bit pixels already produced: 2 rows above x 7 wide, and 3 to the left (17)
Variants are scored in held-out bits per image, and drawn greedily (p > 0.5, deterministic) on held-out photos.
usage: python3 examples/diffuse/cleanup_test.py [out.png]"""
import os, sys, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "onebit"))
import proto as PR, ar2 as A
import convert as C, greys as G
W, H = 95, 63
GW, GH = (int(v) for v in os.environ.get("GREY", "48x32").split("x")); K = int(os.environ.get("WIN", 5)); R = K // 2
PHOTOS = [os.path.join(PR.CORPUS, "..", "openimages", d) for d in ("img", "img2")]
rng = np.random.default_rng(0)
CY = np.minimum((np.arange(H) + 0.5) * GH / H, GH - 1e-3); CX = np.minimum((np.arange(W) + 0.5) * GW / W, GW - 1e-3)
IY, IX = CY.astype(int), CX.astype(int); FY, FX = (CY - IY) * 2 - 1, (CX - IX) * 2 - 1      # cell and phase in cell

CONTRAST = os.environ.get("CONTRAST", "stretch")    # "stretch" or "none": contrast of the 4-bit grey before quantising

def grey(iid):
    for d in PHOTOS:
        p = os.path.join(d, iid + ".jpg")
        if os.path.exists(p): break
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    g = G.norm(G.mag_lin(cv2.resize(C.crop_aspect(rgb), (W * 2, H * 2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255))
    g = cv2.resize(np.asarray(g, np.float32), (GW, GH), interpolation=cv2.INTER_AREA)
    if CONTRAST == "stretch":                             # 2nd-98th percentile to the full range, so all 16 levels are used
        lo, hi = np.percentile(g, (2, 98)); g = np.clip((g - lo) / max(hi - lo, 1e-3), 0, 1)
    return np.round(g * 15) / 15 * 2 - 1

def grey_feats(Gr):                                     # (N,GH,GW) -> (N,H,W,K*K+2)
    n = len(Gr); P = np.pad(Gr, ((0, 0), (R, R), (R, R)), mode="edge")
    loc = np.lib.stride_tricks.sliding_window_view(P, (K, K), axis=(1, 2)).reshape(n, GH, GW, K * K)[:, IY][:, :, IX]
    ph = np.broadcast_to(np.stack(np.meshgrid(FY, FX, indexing="ij"), -1), (n, H, W, 2))
    return np.concatenate([loc, ph], -1).astype(np.float32)

CM = np.zeros((3, 7), bool); CM[:2, :] = True; CM[2, :3] = True                       # causal mask, rows y-2..y, cols x-3..x+3
def causal(V):                                          # (N,H,W) in -1/+1 -> (N,H,W,17)
    P = np.pad(V, ((0, 0), (2, 0), (3, 3)))
    return np.lib.stride_tricks.sliding_window_view(P, (3, 7), axis=(1, 2))[..., CM].astype(np.float32)

def train(net, f, imgs, tr, steps):
    t0 = time.time()
    for k in range(steps):
        i = rng.choice(tr, 512); ys = rng.integers(0, H, 512); xs = rng.integers(0, W, 512)
        net.step(f(i, ys, xs), imgs[i, ys, xs].astype(np.float32), lr=2e-3 if k < steps * 0.7 else 4e-4)
    print(f"  trained in {time.time()-t0:.0f}s", flush=True)

def bits(net, f, imgs, idx):
    ys, xs = np.divmod(np.arange(H * W), W); tot = 0.0
    for i in idx:
        p = np.clip(net.prob(f(np.full(H * W, i), ys, xs)), 1e-6, 1 - 1e-6); y = imgs[i, ys, xs]
        tot += -np.sum(np.where(y, np.log2(p), np.log2(1 - p)))
    return tot / len(idx)

def draw(net, GF, idx, use_causal, greedy=True):
    n = len(idx)
    if not use_causal:
        ys, xs = np.divmod(np.arange(H * W), W)
        return np.stack([net.prob(GF[i, ys, xs]).reshape(H, W) > 0.5 for i in idx])
    v = np.zeros((n, H + 2, W + 6), np.float32)
    for y in range(H):
        for x in range(W):
            c = v[:, y:y + 3, x:x + 7][:, CM]
            p = net.prob(np.concatenate([GF[idx, y, x], c], 1))
            v[:, y + 2, x + 3] = np.where((p > 0.5) if greedy else (rng.random(n) < p), 1, -1)
    return v[:, 2:, 3:-3] > 0

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PR.CORPUS, "..", "cleanup-test.png")
    ids = [f[:-4] for f in sorted(os.listdir(PR.CORPUS))]; imgs = PR.load()
    Gr = np.stack([grey(i) for i in ids]).astype(np.float32); GF = grey_feats(Gr); CF = causal(PR.enc(imgs))
    perm = np.random.default_rng(0).permutation(len(imgs)); test, tr = perm[:60], perm[60:]
    steps = int(os.environ.get("STEPS", 30000)); A.TMLP.quant = 5
    fg = lambda i, ys, xs: GF[i, ys, xs]
    fc = lambda i, ys, xs: np.concatenate([GF[i, ys, xs], CF[i, ys, xs]], 1)
    NOISE = float(os.environ.get("NOISE", 0.1))                       # flip this share of drawn pixels while training
    fn = lambda i, ys, xs: np.concatenate([GF[i, ys, xs], CF[i, ys, xs] * np.where(rng.random((len(i), 17)) < NOISE, -1, 1)], 1)
    runs = [(f"grey only, {K}x{K}", fg, (64, 32), False, True),
            ("grey + drawn, sampled", fc, (64, 32), True, False),
            ("grey + noisy drawn, greedy", fn, (64, 32), True, True),
            ("grey + noisy drawn, sampled", fn, (64, 32), True, False)]
    pick = test[:6]; rows = [(f"{GW}x{GH} 4-bit grey", [cv2.resize(((Gr[i] + 1) * 127.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) for i in pick]),
                             ("converter (target)", [np.where(imgs[i], 0, 255).astype(np.uint8) for i in pick])]
    for name, f, hid, uc, gr in runs:
        net = A.TMLP(f(tr[:2], np.zeros(2, int), np.zeros(2, int)).shape[1], hid); train(net, f, imgs, tr, steps)
        b = bits(net, fc if f is fn else f, imgs, test); print(f"  {name}: {net.nweights()} weights, held-out {b:.0f} bits/image", flush=True)
        rows.append((f"{name}  ({net.nweights()} w, {b:.0f} bits)", [np.where(d, 0, 255).astype(np.uint8) for d in draw(net, GF, pick, uc, gr)]))
    out_rows = []
    for name, r in rows:
        r = cv2.copyMakeBorder(np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 3, cv2.BORDER_CONSTANT, value=128) for t in r]), 14, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(r, name, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1, cv2.LINE_AA); out_rows.append(r)
    cv2.imwrite(out, cv2.resize(np.vstack(out_rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
