"""8x8 vector quantisation of out/zx/rick.scrs for a 128K Spectrum player, and a GIF of the decoded result.

Each shot starts from a base screen: per cell, the block (and attribute) the shot shows most often, so the static
backdrop is stored once. Each frame is then a list of changed cells, each either "restore the base cell" or an
index into one shared codebook of 8x8 blocks, with a flag bit for the cell's ink (black or blue on white). The codebook is built by binary
k-means (Hamming distance, majority vote) over every block that differs from its base cell, weighted by how often it occurs.

    python3 examples/zxrick/zxvq.py [K]          -> out/zx/rick-vq.gif, out/zx/rick-vq.scrs, sizes printed
"""
import os, sys, zlib
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import zxscreen as Z
from zxplay import with_border, FPS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG_ATTR = 56                                       # black on white: the figure's cells


def rows():                                         # screen byte address of pixel row y, column 0
    return np.array([((y & 0xC0) << 5) | ((y & 7) << 8) | ((y & 0x38) << 2) for y in range(192)])


def cells(scr):
    """6912-byte screen -> (768 x 8 bytes, one per pixel row of each cell, 768 attributes)."""
    b = np.frombuffer(scr, np.uint8); r = rows()
    bm = np.stack([b[r[y]:r[y] + 32] for y in range(192)])            # 192 x 32 bytes
    return bm.reshape(24, 8, 32).transpose(0, 2, 1).reshape(768, 8), b[6144:].copy()


def screen(blk, att):
    bm = blk.reshape(24, 32, 8).transpose(0, 2, 1).reshape(192, 32); out = np.zeros(6912, np.uint8); r = rows()
    for y in range(192): out[r[y]:r[y] + 32] = bm[y]
    out[6144:] = att
    return out.tobytes()


def kmeans(X, W, K, iters=int(os.environ.get("VQIT", 12))):
    """Binary k-means: X n x 64 bool, weights W; centres start at the K commonest blocks."""
    C = X[np.argsort(-W)[:K]].astype(np.float32)
    Xf = X.astype(np.float32)
    for it in range(iters):
        Cb = (C > 0.5).astype(np.float32)
        a = np.empty(len(X), int)
        for i in range(0, len(X), 4000):
            x = Xf[i:i + 4000]
            dist = x.sum(1)[:, None] + Cb.sum(1)[None] - 2 * x @ Cb.T
            a[i:i + 4000] = dist.argmin(1)
        for k in range(K):
            m = a == k
            if m.any(): C[k] = (Xf[m] * W[m, None]).sum(0) / W[m].sum()
    Cb = C > 0.5
    return Cb, a


def encode(K=2048):
    d = open(os.path.join(ROOT, "out", "zx", "rick.scrs"), "rb").read()
    shot = np.load(os.path.join(ROOT, "out", "zx", "shots.npy"))
    N = len(d) // 6912
    B, A = zip(*[cells(d[k * 6912:(k + 1) * 6912]) for k in range(N)])
    B = np.array(B); A = np.array(A)                                    # N x 768 x 8, N x 768

    # base screens: the commonest (block, attribute) per cell over each shot
    base = {}
    for n in np.unique(shot):
        fr = np.flatnonzero(shot == n); bb = np.zeros((768, 8), np.uint8); ba = np.zeros(768, np.uint8)
        for c in range(768):
            keys = [B[k, c].tobytes() + bytes([A[k, c]]) for k in fr]
            v, cnt = np.unique(keys, return_counts=True); best = v[cnt.argmax()]
            bb[c] = np.frombuffer(best[:8], np.uint8); ba[c] = best[8]
        base[n] = (bb, ba)

    # codebook over all figure blocks that aren't simply the base cell
    keys = {}
    for k in range(N):
        bb, ba = base[shot[k]]
        for c in range(768):
            if not ((B[k, c] == bb[c]).all() and A[k, c] == ba[c]): keys[B[k, c].tobytes()] = keys.get(B[k, c].tobytes(), 0) + 1
    U = list(keys); W = np.array([keys[u] for u in U], np.float32)
    X = np.unpackbits(np.frombuffer(b"".join(U), np.uint8).reshape(-1, 8), axis=1).astype(bool)
    print(f"{len(U)} distinct figure blocks -> codebook of {K}")
    Cb, a = kmeans(X, W, K)
    code = {u: i for u, i in zip(U, a)}
    book = np.packbits(Cb, axis=1)                                       # K x 8 bytes

    # encode: per frame, changed cells as (skip, code); code = index | 0x8000 for blue ink, 0x4000 = restore base cell
    out, frames, err, nfig = [], [], 0, 0
    cur_b = cur_a = None
    for k in range(N):
        bb, ba = base[shot[k]]
        if k == 0 or shot[k] != shot[k - 1]: cur_b, cur_a = bb.copy(), ba.copy()
        want = []
        for c in range(768):
            if not ((B[k, c] == bb[c]).all() and A[k, c] == ba[c]):   # anything but the base cell: codebook block,
                i = int(code[B[k, c].tobytes()]); nb, na = book[i], A[k, c]   # its ink (black or blue) as a flag bit
                assert na in (56, 57), na
                if na != FIG_ATTR: i |= 0x8000
                err += int(np.unpackbits(nb ^ B[k, c]).sum()); nfig += 1
            else:
                i = 0x4000; nb, na = bb[c], ba[c]
            if not ((cur_b[c] == nb).all() and cur_a[c] == na):
                want.append((c, i)); cur_b[c] = nb; cur_a[c] = na
        st = bytearray(); last = -1
        for c, i in want:                                                # skip byte (255 = skip 255, no cell), 2-byte code
            s_ = c - last - 1
            while s_ >= 255: st += b"\xff"; s_ -= 255
            st += bytes([s_, i & 255, i >> 8]); last = c
        st.append(254)                                                   # end of frame
        frames.append(bytes(st)); out.append(screen(cur_b, cur_a))
    print(f"mean wrong pixels per changed cell {err / max(nfig, 1):.2f}")
    return dict(book=book, base=base, shot=shot, frames=frames, out=out)


def main():
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    r = encode(K); book, base, frames, out = r["book"], r["base"], r["frames"], r["out"]
    bases = sum(len(zlib.compress(screen(*base[n]), 9)) for n in base)
    stream = b"".join(frames); zs = len(zlib.compress(stream, 9))
    print(f"codebook {book.nbytes} B, base screens {bases} B (deflated), stream {len(stream)} B raw / {zs} B deflated")
    print(f"total {book.nbytes + bases + zs} B")
    open(os.path.join(ROOT, "out", "zx", "rick-vq.scrs"), "wb").write(b"".join(out))
    ims = [with_border(Z.render(s)) for s in out]
    ims = [Image.fromarray(i).resize((i.shape[1] * 2, i.shape[0] * 2), Image.NEAREST) for i in ims]
    g = os.path.join(ROOT, "out", "zx", "rick-vq.gif")
    ims[0].save(g, save_all=True, append_images=ims[1:], duration=int(1000 / FPS), loop=0)
    print("->", g)


if __name__ == "__main__":
    main()
