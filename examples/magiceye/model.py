"""Magic-eye (random-dot autostereogram) animation for the 96 x 64 LCD: a model.

Each row repeats with period P; where the scene is nearer, the repeat is shorter by the depth shift,
so the eyes, fused at period P, see that part float forward. Depth: 0 (background) .. MAXD.
"""
import numpy as np
from PIL import Image

W, H, P, MAXD = 96, 64, 20, 5
TOP = 5                              # a blank band with two guide dots, P apart, to help the eyes fuse


def torus_depth(t):
    """A spinning torus: depth 0..1 per pixel (1 = nearest), by z-buffered surface points."""
    d = np.zeros((H, W))
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 500), np.linspace(0, 2 * np.pi, 200))
    R, r = 1.0, 0.42
    x, y, z = (R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)
    a, b = t, 0.6 * t
    y, z = y * np.cos(a) - z * np.sin(a), y * np.sin(a) + z * np.cos(a)
    x, z = x * np.cos(b) + z * np.sin(b), -x * np.sin(b) + z * np.cos(b)
    px = np.round(W / 2 + x * 26).astype(int); py = np.round(H / 2 + 2 + y * 26).astype(int)
    zz = (z + 1.5) / 3
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    for X, Y, Z in zip(px[ok], py[ok], zz[ok]): d[Y, X] = max(d[Y, X], 0.35 + 0.65 * Z)
    return d


def stereogram(depth, seed_rows):
    shift = np.round(depth * MAXD).astype(int)
    img = np.zeros((H, W), np.uint8)
    for y in range(TOP, H):
        row = img[y]; row[:P] = seed_rows[y]
        for x in range(P, W): row[x] = row[x - P + shift[y, x]]
    for x0 in (W // 2 - P // 2 - 1, W // 2 + P // 2 - 1): img[1:3, x0:x0 + 2] = 1
    return img


def frames(n=48):
    rng = np.random.default_rng(7)
    seed = rng.integers(0, 2, (H, P), dtype=np.uint8)          # fixed: no shimmer in the background
    return [stereogram(torus_depth(2 * np.pi * k / n), seed) for k in range(n)]


if __name__ == "__main__":
    fs = frames()
    big = [Image.fromarray((1 - f) * 200 + 30).resize((W * 5, H * 5), Image.NEAREST) for f in fs]
    big[0].save("magiceye-model.gif", save_all=True, append_images=big[1:], duration=120, loop=0)
    Image.fromarray(((1 - torus_depth(0.7)) * 255).astype(np.uint8)).resize((W * 3, H * 3)).save("depth.png")
    print(len(fs), "frames")
