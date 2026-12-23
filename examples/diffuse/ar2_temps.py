"""Sample a trained ar2 generator at several temperatures, one row per temperature and one column per class.

The weights file is what ar2.py saves (np.savez(*W, *b)): float shadow weights, so they are quantised here exactly
as in training (QUANT=5 by default; 3 = ternary, 0 = float). Temperature divides the logit before the sigmoid:
T < 1 sharpens each pixel's choice towards the likelier colour, T > 1 flattens it; T = 0 always takes the likelier
colour. Every temperature uses the same random numbers, so the rows differ only by temperature.
usage: python3 examples/diffuse/ar2_temps.py WEIGHTS.npz [out.png]   (env: TEMPS=0,0.5,0.75,1  QUANT=5  SEED=1)"""
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import ar2 as A, proto as PR

H, W, RU, HW = A.H, A.W, A.RU, A.HW


def load(path, quant):
    z = np.load(path, allow_pickle=False); a = [z[k] for k in sorted(z.files, key=lambda k: int(k.split("_")[1]))]
    n = len(a) // 2; Ws, bs = a[:n], [b.ravel() for b in a[n:]]
    q = (lambda w: A.q5(w)[0]) if quant == 5 else (lambda w: A.TMLP.q(A.TMLP, w)) if quant == 3 else (lambda w: w)
    TM = A.TMLP; TM.quant = quant
    return [q(w) for w in Ws], bs


def logit(Ws, bs, x):
    for i, (w, b) in enumerate(zip(Ws, bs)):
        x = x @ w + b
        if i < len(Ws) - 1: x = np.maximum(x, 0)
    return x[:, 0]


def sample(Ws, bs, cls_ids, temps, seed):
    """All (temperature, class) pictures in one batch; the same uniform draw per pixel and column for every temperature."""
    nc, nt = len(cls_ids), len(temps); n = nc * nt
    T = np.repeat(np.asarray(temps, np.float32), nc)
    oh = np.zeros((n, len(A.CLASSES)), np.float32); oh[np.arange(n), np.tile(cls_ids, nt)] = 1
    u = np.random.default_rng(seed).random((H, W, nc)).astype(np.float32)
    v = np.zeros((n, H, W), np.float32)
    for y in range(H):
        th = A.thumbs(v)[:, y]
        for x in range(W):
            p = np.pad(v[:, max(0, y - RU):y + 1, :], ((0, 0), (0, 0), (HW, HW)))
            win = np.zeros((n, RU + 1, 2 * HW + 1), np.float32); win[:, RU + 1 - p.shape[1]:, :] = p[:, :, x:x + 2 * HW + 1]
            f = np.concatenate([win[:, A.LOC], th, oh, np.repeat(PR.pos(np.array([y]), np.array([x])), n, 0)], 1)
            z = logit(Ws, bs, f)
            pr = np.where(T > 0, 1 / (1 + np.exp(-np.clip(z / np.maximum(T, 1e-6), -30, 30))), (z > 0).astype(np.float32))
            v[:, y, x] = np.where(np.tile(u[y, x], nt) < pr, 1, -1)
    return (v > 0).reshape(nt, nc, H, W)


def sheet(pics, temps, path, k=2, gap=6, label=22):
    nt, nc = pics.shape[:2]; cw, ch = W * k + gap, H * k + gap
    im = np.full((label + nt * ch, 70 + nc * cw), 255, np.uint8)
    for j, c in enumerate(A.CLASSES[:nc]):
        cv2.putText(im, c, (70 + j * cw, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1, cv2.LINE_AA)
    for i, t in enumerate(temps):
        y = label + i * ch
        cv2.putText(im, f"T={t:g}", (4, y + ch // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1, cv2.LINE_AA)
        for j in range(nc):
            im[y:y + H * k, 70 + j * cw:70 + j * cw + W * k] = np.where(pics[i, j], 0, 255).astype(np.uint8).repeat(k, 0).repeat(k, 1)
    cv2.imwrite(path, im)


if __name__ == "__main__":
    temps = [float(t) for t in os.environ.get("TEMPS", "0,0.5,0.75,1").split(",")]
    quant, seed = int(os.environ.get("QUANT", 5)), int(os.environ.get("SEED", 1))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(sys.argv[1])[0] + "-temps.png"
    Ws, bs = load(sys.argv[1], quant)
    pics = sample(Ws, bs, np.arange(len(A.CLASSES)), temps, seed)
    sheet(pics, temps, out)
    for t, row in zip(temps, pics):
        print(f"T={t:g}: black {row.mean():.2f}, flips/px {np.abs(np.diff(row.astype(int), axis=2)).mean():.3f}")
    print("wrote", out)
