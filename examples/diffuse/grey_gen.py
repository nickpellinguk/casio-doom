"""Grey generator: draws a 95x63 4-bit grey image (contrast-stretched, CONTRAST=stretch) cell by cell (top to bottom, left to right), then the grey-only
clean-up net (cleanup_test.py, 7x7 window) turns it into the 95x63 1-bit picture. Both run in row order, so on the
Casio only a rolling band of grey rows need be kept.
Generator inputs per cell: grey already drawn - 4 rows above x 13 wide plus 6 to the left (58); a 12x8 thumbnail of
finished rows (96); 7 classes; position (2). Output: 16-way softmax over grey levels. 5-level weights.
Reports held-out bits per image, then draws samples (generated grey / clean-up result) for held-out classes.
usage: python3 examples/diffuse/grey_gen.py LABELS_CSV CLASS_DESCRIPTIONS_CSV [out.png]   (env STEPS, SAMPLE_T)"""
import os, sys, time, numpy as np, cv2
os.environ.setdefault("GREY", "95x63"); os.environ.setdefault("WIN", "7")
sys.path.insert(0, os.path.dirname(__file__))
import proto as PR, ar2 as A, cleanup_test as CT
GW, GH, W, H = CT.GW, CT.GH, CT.W, CT.H
RU, HW, LEFT = 4, 6, 6
LOC = np.zeros((RU + 1, 2 * HW + 1), bool); LOC[:RU] = True; LOC[RU, HW - LEFT:HW] = True
OY, OX = np.nonzero(LOC)
rng = np.random.default_rng(0)

class SMLP(A.TMLP):
    """TMLP with a 16-way softmax output."""
    def __init__(s, n_in, hidden, k=16):
        super().__init__(n_in, hidden)
        a = s.W[-1].shape[0]; s.W[-1] = rng.normal(0, np.sqrt(2 / a), (a, k)).astype(np.float32); s.b[-1] = np.zeros(k, np.float32)
        s.m = [np.zeros_like(p) for p in s.W + s.b]; s.v = [np.zeros_like(p) for p in s.W + s.b]
    def probs(s, x, T=1.0):
        z = s.forward(x)[-1] / T; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
    def step(s, x, y, lr=2e-3):
        hs = s.forward(x); z = hs[-1]; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = p.copy(); g[np.arange(len(y)), y] -= 1; g = (g / len(y)).astype(np.float32); gw, gb = [], []
        for i in range(len(s.W) - 1, -1, -1):
            gw.insert(0, hs[i].T @ g); gb.insert(0, g.sum(0))
            if i: g = (g @ s._Wq[i].T) * (hs[i] > 0)
        s.t += 1
        for j, (p_, g_) in enumerate(zip(s.W + s.b, gw + gb)):
            s.m[j] = 0.9 * s.m[j] + 0.1 * g_; s.v[j] = 0.999 * s.v[j] + 0.001 * g_ * g_
            p_ -= lr * (s.m[j] / (1 - 0.9 ** s.t)) / (np.sqrt(s.v[j] / (1 - 0.999 ** s.t)) + 1e-8)

def thumbs(V):                                          # (N,GH,GW) -> (N,GH,96): 12x8 mean of rows < y (zeros elsewhere)
    n = len(V); p = np.zeros((n, 96, 144), np.float32); p[:, :GH, :GW] = V
    rb = p.reshape(n, 96, 12, 12).sum(3); cum = np.concatenate([np.zeros((n, 1, 12), np.float32), np.cumsum(rb, 1)], 1)
    out = np.zeros((n, GH, 8, 12), np.float32)
    for y in range(GH):
        for by in range(8):
            out[:, y, by] = cum[:, min(y, 12 * by + 12)] - cum[:, min(y, 12 * by)]
    return (out / 144).reshape(n, GH, 96)

def feats(P, TH, cls, i, ys, xs):                       # P: grey padded by RU rows on top, HW cols each side
    n = len(i); oh = np.zeros((n, len(A.CLASSES)), np.float32); oh[np.arange(n), cls[i]] = 1
    win = P[i[:, None], ys[:, None] + OY, xs[:, None] + OX]
    pos = np.stack([ys / (GH - 1) * 2 - 1, xs / (GW - 1) * 2 - 1], 1).astype(np.float32)
    return np.concatenate([win, TH[i, ys], oh, pos], 1)

def sample(net, cls_ids, T):
    n = len(cls_ids); P = np.zeros((n, GH + RU, GW + 2 * HW), np.float32); oh = np.zeros((n, len(A.CLASSES)), np.float32); oh[np.arange(n), cls_ids] = 1
    rb = np.zeros((n, 8, 12), np.float32)                                # finished-row block sums
    for y in range(GH):
        th = np.zeros((n, 8, 12), np.float32); th[:, : y // 12] = rb[:, : y // 12]
        if y % 12: th[:, y // 12] = rb[:, y // 12]
        th = (th / 144).reshape(n, 96)
        for x in range(GW):
            win = P[:, y + OY, x + OX]; pos = np.repeat([[y / (GH - 1) * 2 - 1, x / (GW - 1) * 2 - 1]], n, 0).astype(np.float32)
            pr = net.probs(np.concatenate([win, th, oh, pos], 1), T); c = (pr.cumsum(1) > rng.random((n, 1))).argmax(1)
            P[:, y + RU, x + HW] = c / 15 * 2 - 1
        row = P[:, y + RU, HW:HW + GW]; rb[:, y // 12] += np.pad(row, ((0, 0), (0, 144 - GW))).reshape(n, 12, 12).sum(2)
    return P[:, RU:, HW:HW + GW]

if __name__ == "__main__":
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(PR.CORPUS, "..", "grey-gen.png")
    ids = [f[:-4] for f in sorted(os.listdir(PR.CORPUS))]; imgs = PR.load(); cls = A.classes_for(ids, sys.argv[1], sys.argv[2])
    cache = os.path.join(PR.CORPUS, "..", f"grey{GW}x{GH}-{CT.CONTRAST}.npy")
    if os.path.exists(cache): Gr = np.load(cache)
    else: Gr = np.stack([CT.grey(i) for i in ids]).astype(np.float32); np.save(cache, Gr)
    lev = np.round((Gr + 1) / 2 * 15).astype(int); P = np.pad(Gr, ((0, 0), (RU, 0), (HW, HW))); TH = thumbs(Gr)
    perm = np.random.default_rng(0).permutation(len(ids)); test, tr = perm[:60], perm[60:]
    steps = int(os.environ.get("STEPS", 40000)); A.TMLP.quant = 5
    f = lambda i, ys, xs: feats(P, TH, cls, i, ys, xs)
    gen = SMLP(f(tr[:2], np.zeros(2, int), np.zeros(2, int)).shape[1], (192, 64)); t0 = time.time()
    for k in range(steps):
        i = rng.choice(tr, 512); ys = rng.integers(0, GH, 512); xs = rng.integers(0, GW, 512)
        gen.step(f(i, ys, xs), lev[i, ys, xs], lr=2e-3 if k < steps * 0.7 else 4e-4)
    ys, xs = np.divmod(np.arange(GH * GW), GW); tot = 0.0
    for i in test:
        pr = gen.probs(f(np.full(GH * GW, i), ys, xs)); tot -= np.log2(np.clip(pr[np.arange(GH * GW), lev[i, ys, xs]], 1e-9, 1)).sum()
    print(f"generator: {gen.nweights()} weights, trained in {time.time()-t0:.0f}s, held-out {tot/len(test):.0f} bits/image "
          f"({tot/len(test)/(GH*GW):.2f} bits/cell; 4.00 uniform)", flush=True)
    GF = CT.grey_feats(Gr); fg = lambda i, ys, xs: GF[i, ys, xs]
    cu = A.TMLP(GF.shape[-1], (64, 32)); CT.train(cu, fg, imgs, tr, 30000)
    def clean(G):
        F = CT.grey_feats(G.astype(np.float32)); yy, xx = np.divmod(np.arange(H * W), W)
        return np.stack([cu.prob(F[k, yy, xx]).reshape(H, W) > 0.5 for k in range(len(G))])
    want = [0, 0, 3, 3, 1, 2, 4, 5]                    # person x2, animal x2, aircraft, vehicle, food, plant
    rows = []
    for T in [float(t) for t in os.environ.get("SAMPLE_T", "1.0,0.8").split(",")]:
        t0 = time.time(); S = sample(gen, np.array(want), T); print(f"  sampled T={T} in {time.time()-t0:.0f}s", flush=True)
        rows.append((f"generated grey, T={T}", [cv2.resize(((g + 1) * 127.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) for g in S]))
        rows.append((f"clean-up of generated grey, T={T}", [np.where(b, 0, 255).astype(np.uint8) for b in clean(S)]))
    pick = test[:8]
    rows.append(("clean-up of TRUE grey (reference)", [np.where(b, 0, 255).astype(np.uint8) for b in clean(Gr[pick])]))
    out_rows = []
    for name, r in rows:
        r = cv2.copyMakeBorder(np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 3, cv2.BORDER_CONSTANT, value=128) for t in r]), 14, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(r, name, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1, cv2.LINE_AA); out_rows.append(r)
    cv2.imwrite(out, cv2.resize(np.vstack(out_rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
