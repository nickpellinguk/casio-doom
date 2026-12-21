"""Draw with the ar2 pixel model three ways, from the same trained weights:
  random  - pixel is black with the model's probability p (as ar2 does)
  greedy  - pixel is black if p > 0.5
  diffuse - error diffusion: p plus the error carried to this pixel; black if > 0.5; the error (that sum minus the
            chosen 0/1) goes 7/16 to the right and 3/16, 5/16, 1/16 to the row below, held in a two-row cyclic buffer
            until that row's probabilities are computed (Floyd-Steinberg weights).
usage: python3 examples/diffuse/ed_sample.py LABELS_CSV CLASS_DESCRIPTIONS_CSV [out.png]"""
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import proto as PR, ar2 as A
H, W = A.H, A.W
rng = np.random.default_rng(2)

def draw(net, cls_ids, mode):
    n = len(cls_ids); v = np.zeros((n, H, W), np.float32); oh = np.eye(len(A.CLASSES), dtype=np.float32)[cls_ids]
    E = np.zeros((2, n, W + 2), np.float32)                                # cyclic error rows, 1 cell margin each side
    for y in range(H):
        cur, nxt = E[y % 2], E[(y + 1) % 2]; nxt[:] = 0; th = A.thumbs(v)[:, y]
        for x in range(W):
            p = np.pad(v[:, max(0, y - A.RU):y + 1, :], ((0, 0), (0, 0), (A.HW, A.HW)))
            win = np.zeros((n, A.RU + 1, 2 * A.HW + 1), np.float32); win[:, A.RU + 1 - p.shape[1]:, :] = p[:, :, x:x + 2 * A.HW + 1]
            pr = net.prob(np.concatenate([win[:, A.LOC], th, oh, np.repeat(PR.pos(np.array([y]), np.array([x])), n, 0)], 1))
            if mode == "random": b = rng.random(n) < pr
            elif mode == "greedy": b = pr > 0.5
            else:
                s = pr + cur[:, x + 1]; b = s > 0.5; e = s - b
                cur[:, x + 2] += e * 7 / 16; nxt[:, x] += e * 3 / 16; nxt[:, x + 1] += e * 5 / 16; nxt[:, x + 2] += e * 1 / 16
            v[:, y, x] = np.where(b, 1, -1)
    return v > 0

if __name__ == "__main__":
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(PR.CORPUS, "..", "ed-sample.png")
    V = PR.enc(PR.load(2)); cls = np.zeros(2, int); A.TMLP.quant = 5
    net = A.TMLP(A.features(A.local_windows(V), A.thumbs(V), cls, np.zeros(1, int), np.zeros(1, int), np.zeros(1, int)).shape[1],
                 tuple(int(h) for h in os.environ.get("HIDDEN", "192,64").split(",")))
    z = np.load(os.environ.get("WEIGHTS") or os.path.join(PR.CORPUS, "..", "ar2-5.npz")); k = len(net.W)
    net.W = [z[f"arr_{j}"] for j in range(k)]; net.b = [z[f"arr_{k+j}"] for j in range(k)]
    want = np.array([0, 0, 3, 3, 1, 2, 4, 5]); rows = []
    for mode in ("random", "greedy", "diffuse"):
        rows.append((mode, draw(net, want, mode))); print(f"  {mode}: {rows[-1][1].mean():.2f} black", flush=True)
    out_rows = []
    for name, s in rows:
        r = cv2.copyMakeBorder(np.hstack([cv2.copyMakeBorder(np.where(b, 0, 255).astype(np.uint8), 0, 0, 0, 3, cv2.BORDER_CONSTANT, value=128) for b in s]), 14, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(r, name, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, 0, 1, cv2.LINE_AA); out_rows.append(r)
    cv2.imwrite(out, cv2.resize(np.vstack(out_rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
