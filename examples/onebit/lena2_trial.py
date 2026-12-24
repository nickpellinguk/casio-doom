"""The Lena 2.0 finalists through three 1-bit converters at 95x63, side by side, for judging by eye.

  CLD        cld_reduce.convert (the slideshow's converter)
  dither     Floyd-Steinberg error diffusion
  threshold  Otsu's global threshold

usage: python3 examples/onebit/lena2_trial.py OUT.png IMAGE...    (one row per image: photo, then the three)
"""
import os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cld_reduce as R, convert as C

W, H, S = R.W, R.H, 3


def small_grey(rgb):
    g = cv2.cvtColor(cv2.resize(C.crop_aspect(rgb), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return g.astype(np.float32)


def floyd(g):
    g = g.copy(); out = np.zeros(g.shape, bool)
    for y in range(H):
        for x in range(W):
            o = g[y, x] < 128; out[y, x] = o; e = g[y, x] - (0 if o else 255)
            if x + 1 < W: g[y, x + 1] += e * 7 / 16
            if y + 1 < H:
                if x: g[y + 1, x - 1] += e * 3 / 16
                g[y + 1, x] += e * 5 / 16
                if x + 1 < W: g[y + 1, x + 1] += e / 16
    return out


def otsu(g):
    t, _ = cv2.threshold(g.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return g < t


def tile(b):
    return cv2.resize(np.where(b, 0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST)


def row(path):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    photo = cv2.cvtColor(cv2.resize(C.crop_aspect(rgb), (W * S, H * S), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    g = small_grey(rgb)
    cells = [photo, tile(R.convert(rgb)), tile(floyd(g)), tile(otsu(g))]
    return np.hstack([cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255) for c in cells])


if __name__ == "__main__":
    head = np.full((22, (W * S + 8) * 4), 255, np.uint8)
    for k, t in enumerate(("photo", "CLD (slideshow)", "Floyd-Steinberg", "Otsu threshold")):
        cv2.putText(head, t, (k * (W * S + 8) + 6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
    cv2.imwrite(sys.argv[1], np.vstack([head] + [row(p) for p in sys.argv[2:]]))
