"""Three ways to animate the stereogram, for comparing how well the eyes stay locked on.

  A  left to right: each pixel copies the one P - shift back (model.py)
  B  centre out: the reference strip in the middle, copies running both ways
  C  anchored, textured: links are kept only near the object, the rest of the background is a fixed
     pattern, and each linked group takes its colour from the torus surface, so dots turn with it
"""
import numpy as np
from PIL import Image
import model as M
from model import W, H, P, MAXD, TOP

N = 48
rng = np.random.default_rng(7)
SEED = rng.integers(0, 2, (H, P), dtype=np.uint8)
TEX = rng.integers(0, 2, (260, 80), dtype=np.uint8)            # dots on the torus surface


def torus(t):
    """Depth 0..1 and the surface cell (iu, iv) per pixel; -1 off the torus."""
    d = np.zeros((H, W)); cu = -np.ones((H, W), int); cv = -np.ones((H, W), int)
    U, V = 500, 200
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, U, endpoint=False), np.linspace(0, 2 * np.pi, V, endpoint=False))
    iu, iv = np.meshgrid(np.arange(U), np.arange(V))
    R, r = 1.0, 0.42
    x, y, z = (R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)
    a, b = t, 0.6 * t
    y, z = y * np.cos(a) - z * np.sin(a), y * np.sin(a) + z * np.cos(a)
    x, z = x * np.cos(b) + z * np.sin(b), -x * np.sin(b) + z * np.cos(b)
    px = np.round(W / 2 + x * 26).astype(int).ravel(); py = np.round(H / 2 + 2 + y * 26).astype(int).ravel()
    zz = (0.35 + 0.65 * (z + 1.5) / 3).ravel()
    ok = (px >= 0) & (px < W) & (py >= TOP) & (py < H)
    o = np.argsort(zz[ok])                                          # nearest written last
    X, Y, Z, IU, IV = px[ok][o], py[ok][o], zz[ok][o], iu.ravel()[ok][o], iv.ravel()[ok][o]
    d[Y, X] = Z; cu[Y, X] = IU // 2; cv[Y, X] = IV // 3
    return d, cu, cv


def guides(img):
    for x0 in (W // 2 - P // 2 - 1, W // 2 + P // 2 - 1): img[1:3, x0:x0 + 2] = 1
    return img


def gen_a(d, cu, cv):
    s = np.round(d * MAXD).astype(int); img = np.zeros((H, W), np.uint8)
    for y in range(TOP, H):
        row = img[y]; row[:P] = SEED[y]
        for x in range(P, W): row[x] = row[x - P + s[y, x]]
    return guides(img)


def gen_b(d, cu, cv):
    s = np.round(d * MAXD).astype(int); img = np.zeros((H, W), np.uint8); c0 = W // 2 - P // 2
    for y in range(TOP, H):
        row = img[y]; row[c0:c0 + P] = SEED[y]
        for x in range(c0 + P, W): row[x] = row[x - P + s[y, x]]
        for x in range(c0 - 1, -1, -1): row[x] = row[x + P - s[y, x]]
    return guides(img)


def gen_c(d, cu, cv): return gen_cd(d, cu, cv, False)
def gen_d(d, cu, cv): return gen_cd(d, cu, cv, True)


def gen_cd(d, cu, cv, textured):
    s = np.round(d * MAXD).astype(int); img = np.zeros((H, W), np.uint8)
    for y in range(TOP, H):
        par = list(range(W))
        def f(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        obj = s[y] > 0
        near = obj                                                   # only the shortened (object) links
        for x in range(W):
            sep = P - s[y, x]; l = x - sep // 2; r = l + sep
            if 0 <= l and r < W and near[x]: par[f(l)] = f(r)
        col = {}
        for x in range(W):                                           # the surface colours the group
            if obj[x] and textured: col.setdefault(f(x), TEX[cu[y, x] % 260, cv[y, x] % 80])
        for x in range(W):
            g = f(x)
            if g not in col: col[g] = SEED[y][min(m for m in range(W) if f(m) == g) % P]
            img[y, x] = col[g]
    return guides(img)


def broken(img, d, own=False, centre=False):
    """Pixels whose stereo partner (P - shift away) has the other colour, out of those inside the picture."""
    s = np.round(d * MAXD).astype(int); bad = tot = 0
    for y in range(TOP, H):
        for x in range(W):
            sep = P - s[y, x]
            if centre and x < W // 2 - P // 2: l, r = x, x + sep
            elif own: l, r = x - sep, x
            else: l, r = x - sep // 2, x - sep // 2 + sep
            if 0 <= l and r < W: tot += 1; bad += img[y, l] != img[y, r]
    return bad / tot


if __name__ == "__main__":
    scenes = [torus(2 * np.pi * k / N) for k in range(N)]
    print("        background changing per frame     broken stereo pairs")
    print("        all       more than P from torus")
    for name, gen in (("A", gen_a), ("B", gen_b), ("C", gen_c), ("D", gen_d)):
        fs = [gen(*sc) for sc in scenes]
        all_, far = [], []
        for k in range(1, N):
            o = (scenes[k][0] > 0) | (scenes[k - 1][0] > 0)
            nr = np.array([np.convolve(r.astype(int), np.ones(2 * P + 1, int), "same") > 0 for r in o])
            ch = fs[k] != fs[k - 1]
            all_.append(ch[TOP:][~o[TOP:]].mean()); far.append(ch[TOP:][~nr[TOP:]].mean())
        br = np.mean([broken(f, sc[0], own=name in "AB", centre=name == "B") for f, sc in zip(fs, scenes)])
        big = [Image.fromarray((1 - f) * 200 + 30).resize((W * 5, H * 5), Image.NEAREST) for f in fs]
        big[0].save(f"magiceye-{name}.gif", save_all=True, append_images=big[1:], duration=120, loop=0)
        print(f"{name}:     {100 * np.mean(all_):5.1f}%    {100 * np.mean(far):5.1f}%                    {100 * br:5.2f}%")
