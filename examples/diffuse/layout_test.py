"""Test: does a grey layout make the 1-bit pixel model's job much easier?
Same pixel model as ar2 (5-level weights, same local window, class labels, position), but the picture-so-far
thumbnail is replaced by a 24x16 4-bit grey layout of the photo itself (the TRUE layout, from the source photo):
  local layout - 7x7 layout cells around the pixel's cell (49 values)
  whole layout - the layout averaged to 12x8 (96 values)
Compared with ar2 on the same held-out images, in bits per image. Samples are drawn from held-out layouts.
usage: python3 examples/diffuse/layout_test.py LABELS_CSV CLASS_DESCRIPTIONS_CSV [out.png]"""
import os, sys, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "onebit"))
import proto as PR, ar2 as A
import convert as C, greys as G
W, H, LW_, LH_ = 95, 63, 24, 16
PHOTOS = [os.path.join(PR.CORPUS, "..", "openimages", d) for d in ("img", "img2")]
rng = np.random.default_rng(0)

def layout(iid):
    for d in PHOTOS:
        p = os.path.join(d, iid + ".jpg")
        if os.path.exists(p): break
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    g = G.norm(G.mag_lin(cv2.resize(C.crop_aspect(rgb), (W * 2, H * 2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255))
    g = cv2.resize(np.asarray(g, np.float32), (LW_, LH_), interpolation=cv2.INTER_AREA)
    return np.round(g * 15) / 15 * 2 - 1                                # 4-bit, scaled to -1..1

def layout_feats(L):                                    # (N,16,24) -> per pixel (N,H,W,49+96)
    n = len(L); P = np.pad(L, ((0, 0), (3, 3), (3, 3)))
    loc = np.lib.stride_tricks.sliding_window_view(P, (7, 7), axis=(1, 2)).reshape(n, LH_, LW_, 49)
    cy = np.minimum(np.arange(H) * LH_ // H, LH_ - 1); cx = np.minimum(np.arange(W) * LW_ // W, LW_ - 1)
    loc = loc[:, cy][:, :, cx]                                          # (N,H,W,49)
    whole = L.reshape(n, 8, 2, 12, 2).mean((2, 4)).reshape(n, 96)
    return loc.astype(np.float32), whole.astype(np.float32)

def feats(LWIN, LOCL, WHOLE, cls, i, ys, xs):
    n = len(i); oh = np.zeros((n, len(A.CLASSES)), np.float32); oh[np.arange(n), cls[i]] = 1
    return np.concatenate([LWIN[i, ys, xs][:, A.LOC], LOCL[i, ys, xs], WHOLE[i], oh, PR.pos(ys, xs)], 1)

def bits(net, f, imgs, idx):
    tot = 0.0
    for i in idx:
        ii = np.full(H * W, i); ys, xs = np.divmod(np.arange(H * W), W)
        p = np.clip(net.prob(f(ii, ys, xs)), 1e-6, 1 - 1e-6); y = imgs[i, ys, xs]
        tot += -np.sum(np.where(y, np.log2(p), np.log2(1 - p)))
    return tot / len(idx)

def sample(net, LOCL, WHOLE, cls, idx):
    n = len(idx); v = np.zeros((n, H, W), np.float32); oh = np.zeros((n, len(A.CLASSES)), np.float32); oh[np.arange(n), cls[idx]] = 1
    for y in range(H):
        for x in range(W):
            p = np.pad(v[:, max(0, y - A.RU):y + 1, :], ((0, 0), (0, 0), (A.HW, A.HW)))
            win = np.zeros((n, A.RU + 1, 2 * A.HW + 1), np.float32); win[:, A.RU + 1 - p.shape[1]:, :] = p[:, :, x:x + 2 * A.HW + 1]
            f = np.concatenate([win[:, A.LOC], LOCL[idx, y, x], WHOLE[idx], oh, np.repeat(PR.pos(np.array([y]), np.array([x])), n, 0)], 1)
            v[:, y, x] = np.where(rng.random(n) < net.prob(f), 1, -1)
    return v > 0

def train(net, f, imgs, train_i, steps):
    t0 = time.time()
    for k in range(steps):
        i = rng.choice(train_i, 512); ys = rng.integers(0, H, 512); xs = rng.integers(0, W, 512)
        net.step(f(i, ys, xs), imgs[i, ys, xs].astype(np.float32), lr=2e-3 if k < steps * 0.7 else 4e-4)
    print(f"  trained in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(PR.CORPUS, "..", "layout-test.png")
    ids = [f[:-4] for f in sorted(os.listdir(PR.CORPUS))]; imgs = PR.load(); cls = A.classes_for(ids, sys.argv[1], sys.argv[2])
    L = np.stack([layout(i) for i in ids]).astype(np.float32); LOCL, WHOLE = layout_feats(L)
    V = PR.enc(imgs); LWIN = A.local_windows(V); TH = A.thumbs(V)
    perm = np.random.default_rng(0).permutation(len(imgs)); test, train_i = perm[:60], perm[60:]   # same split as ar2
    steps = int(os.environ.get("STEPS", 40000)); A.TMLP.quant = 5
    fb = lambda i, ys, xs: A.features(LWIN, TH, cls, i, ys, xs)
    fl = lambda i, ys, xs: feats(LWIN, LOCL, WHOLE, cls, i, ys, xs)
    res = {}
    for name, f in (("thumbnail (ar2)", fb), ("true layout", fl)):
        net = A.TMLP(f(train_i[:2], np.zeros(2, int), np.zeros(2, int)).shape[1], (192, 64))
        train(net, f, imgs, train_i, steps); res[name] = (net, bits(net, f, imgs, test))
        print(f"  {name}: {net.nweights()} weights, held-out {res[name][1]:.0f} bits/image", flush=True)
    net = res["true layout"][0]; pick = test[:6]; s = sample(net, LOCL, WHOLE, cls, pick)
    lay = [cv2.resize(((L[i] + 1) * 127.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) for i in pick]
    real = [np.where(imgs[i], 0, 255).astype(np.uint8) for i in pick]; gen = [np.where(b, 0, 255).astype(np.uint8) for b in s]
    rows = []
    for name, r in (("true layout (24x16, 4-bit)", lay), ("real 1-bit", real), ("generated from layout", gen)):
        r = cv2.copyMakeBorder(np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 3, cv2.BORDER_CONSTANT, value=128) for t in r]), 14, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(r, name, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1, cv2.LINE_AA); rows.append(r)
    cv2.imwrite(out, cv2.resize(np.vstack(rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
