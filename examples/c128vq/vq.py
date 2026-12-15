"""VQ prediction + lossy residual on one frame of the 4-grey C128 image (experiment).

Target: the source frame (160x200 fat pixels) ordered-dithered to black / dark grey / light grey / white,
exactly as the JPEG decoder displays it. The 4x4 blocks line up with the 4x4 Bayer dither, so a given
grey always gives the same block pattern.

Each 4x4 block (16 pixels, 2 bits each = 4 bytes) is coded as one of:
  LEFT / UP   copy the already-decoded neighbour block
  index k     codeword k of a K-entry codebook (k-means on the frame's blocks, sent with the frame)
then, if the block still looks wrong, a residual: the exact corrections for its 16 pixels.

"Looks wrong" is judged by what the eye sees: blur the displayed brightness (Gaussian, sigma 1 fat pixel,
which washes out the dither) and compare with the blurred source brightness. Sizes are entropy estimates
(adaptive arithmetic coding / good Huffman would come within a few percent).
Quality is PSNR of blurred displayed brightness vs blurred source brightness.
"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "c128jpeg"))
import jpeg as J

OUT = os.path.join(J.ROOT, "out", "c128vq"); os.makedirs(OUT, exist_ok=True)
H, W = 200, 160
LUMA = np.array(J.LUMA, float)
T = np.tile(J.BAYER * 16 + 8, (H // 4, W // 4))


def dither(Y): return (J.G[Y] + T) >> 8
def blur(L): return cv2.GaussianBlur(LUMA[L], (0, 0), 1.0)
def psnr(a, b): return 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2))
def ent(sym):
    _, c = np.unique(sym, return_counts=True); p = c / c.sum()
    return float(-(c * np.log2(p)).sum())
def blocks(L): return L.reshape(H // 4, 4, W // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
def unblocks(B): return B.reshape(H // 4, W // 4, 4, 4).transpose(0, 2, 1, 3).reshape(H, W)


def kmeans(X, K, it=30, seed=0):
    rng = np.random.default_rng(seed); X = X.astype(float)
    C = X[rng.choice(len(X), K, replace=False)]
    for _ in range(it):
        a = ((X[:, None] - C[None]) ** 2).sum(2).argmin(1)
        for k in range(K):
            m = a == k
            C[k] = X[m].mean(0) if m.any() else X[rng.integers(len(X))]
    return np.clip(np.round(C), 0, 3).astype(int)


def code(L, src_blur, C, tau, tol):
    """Greedy raster coding. Returns recon, symbol stream, residual flags, residual pixel symbols."""
    B = blocks(L); nb = W // 4; R = np.zeros_like(B)
    syms, flags, res = [], [], []
    K = len(C)
    for b in range(len(B)):
        t = B[b]
        cand = []
        if b % nb: cand.append(("L", R[b - 1]))
        if b >= nb: cand.append(("U", R[b - nb]))
        d = ((C - t) ** 2).sum(1); k = int(d.argmin())
        best = ("I", k, C[k], d[k])
        sym, rec = k, C[k]
        for name, blk in cand:                  # prefer a free copy if it is about as good
            if ((blk - t) ** 2).sum() <= d[k] + tol:
                sym, rec = name, blk; break
        # visible error of this block (blurred locally, ignoring neighbours: cheap proxy)
        e = np.abs(cv2.GaussianBlur(LUMA[rec.reshape(4, 4)], (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
                   - cv2.GaussianBlur(LUMA[t.reshape(4, 4)], (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)).mean()
        if e > tau:
            flags.append(1); res.extend((t - rec).tolist()); rec = t
        else:
            flags.append(0)
        R[b] = rec; syms.append(sym)
    return unblocks(R), syms, flags, res


def run(i=79):
    Y = J.source(i); L = dither(Y); sb = blur(dither(Y) * 0 + 0) if False else None
    src = cv2.GaussianBlur(Y.astype(float), (0, 0), 1.0)
    print(f"frame {i}: 160x200, 2000 4x4 blocks; raw 2-bit bitmap 8000 B")
    print(f"  dithered source itself: PSNR {psnr(blur(L), src):.1f} dB (best this display can do)")
    for q in (30, 50):
        Yj, _, _ = J.decode(J.make_jpeg(Y, q))
        print(f"  JPEG q{q}: {len(J.make_jpeg(Y, q))} B, PSNR {psnr(blur(dither(Yj)), src):.1f} dB")
    B = blocks(L)
    print(f"  distinct blocks in frame: {len(np.unique(B, axis=0))}")
    rows = []
    for K in (64, 128, 256):
        C = kmeans(B, K)
        for tau in (1e9, 24, 16, 10, 6, 0):
            R, syms, flags, res = code(L, None, C, tau, tol=2)
            s = np.array([{"L": -1, "U": -2}.get(x, x) if isinstance(x, str) else x for x in syms])
            bits = K * 32 + ent(s) + ent(np.array(flags)) + (ent(np.array(res)) if res else 0)
            nb = bits / 8
            p = psnr(blur(R), src)
            rows.append((K, tau, nb, p, R))
            print(f"  K={K:3d} tau={'none' if tau > 1e8 else tau:>4}: {nb:6.0f} B "
                  f"(codebook {K*4}, modes/indices {ent(s)/8:4.0f}, flags {ent(np.array(flags))/8:3.0f}, "
                  f"residual {(ent(np.array(res)) if res else 0)/8:4.0f}; {sum(flags)} blocks fixed, "
                  f"copies {sum(isinstance(x, str) for x in syms)}) PSNR {p:.1f} dB")
    # picture: source dither | K=128 no residual | K=128 tau 16 | K=256 tau 10
    pick = [r for r in rows if (r[0], r[1]) in ((128, 1e9), (128, 16), (256, 10))]
    ims = [L] + [r[4] for r in pick]
    img = np.concatenate([np.repeat(LUMA[x], 2, 1) for x in ims], 1).astype(np.uint8)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for j, t in enumerate(["dithered source", "K=128, no residual", "K=128 + residual t16", "K=256 + residual t10"]):
        cv2.putText(img, t, (j * 640 + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255 if j else 128, 2)
    cv2.imwrite(os.path.join(OUT, f"vq{i}.png"), img)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 79)
