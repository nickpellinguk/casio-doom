#!/usr/bin/env python3
"""Shot 3: the foot. Measured at 2x, drawn once at 96 x 64.

Measure (2x frames, hires.py; mattes re-run at 2x, measure.py):
  shoe      matte & dark & (warm-coloured | very dark), holes filled, solid in each column -> polygon
  trousers  the rest of the matte, largest part only                                   -> polygon
  shadows   floor darker than its lit level by floor_d (legs' shadows), from this frame -> polygons
  folds     shade amount inside the trousers (below their lit level)                   -> 0..1 per screen px
  pole      the stand: darkest thin column per band of rows, a straight line fitted    -> line
Draw (raster.py), back to front:
  floor white, shadows knight's pattern / white gap round the figure / trousers white with graded
  knight folds / black outline round the trousers (not along the shoe) / shoe solid black / pole in front,
  2 px black with white either side.
    python3 examples/rickroll/s03.py  -> out/shots/s03-comp.npy, -strip.png, -comp-quarter.gif, -comp.gif"""
import os, sys
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, hires as HI, measure as ME, raster as R
from PIL import Image

N, W, H, F = 3, 96, 64, 8
S = dict(shoe_dark=0.42, shoe_core=0.30, warm=1, floor_d=0.045, floor_min=6,
         cloth_d=0.04, cloth_ramp=0.10, part_min=3)


def grey(f): return cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
def area(a): return cv2.resize(np.asarray(a, np.float32), (W, H), interpolation=cv2.INTER_AREA)


def largest(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]) if n > 1 else m


def solid_columns(m):
    """Fill each column between the mask's top and bottom (a shoe has no gaps when seen from the side)."""
    has = m.any(0); h = m.shape[0]
    top = np.where(has, m.argmax(0), h); bot = np.where(has, h - 1 - m[::-1].argmax(0), -1)
    r = np.arange(h)[:, None]; return (r >= top[None, :]) & (r <= bot[None, :])


def measure(f2, m2):
    g = grey(f2); gb = cv2.GaussianBlur(g, (0, 0), 4)
    bstar = cv2.cvtColor(cv2.GaussianBlur(np.asarray(f2), (0, 0), 3), cv2.COLOR_RGB2LAB)[..., 2].astype(np.float32) - 128
    shoe = m2 & (gb < S["shoe_dark"]) & ((bstar >= S["warm"]) | (gb < S["shoe_core"]))
    shoe = cv2.morphologyEx(shoe.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    shoe = cv2.morphologyEx(shoe, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8)) > 0
    shoe = solid_columns(largest(ndi.binary_fill_holes(shoe)))
    cloth = largest(m2 & ~cv2.dilate(shoe.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))
    illum = cv2.GaussianBlur(g, (0, 0), 6)
    floor = ~cv2.dilate(m2.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    lit = np.percentile(illum[floor], 80)
    shadow = floor & (illum < lit - S["floor_d"])
    lit_c = np.percentile(illum[cloth], 80) if cloth.any() else 1
    folds = np.clip((lit_c - illum - (S["cloth_d"] - S["cloth_ramp"] / 2)) / S["cloth_ramp"], 0, 1) * cloth
    # the stand: darkest thin column in each band of rows (left 40%, above the floor line), straight line fit
    hp = g - cv2.blur(g, (31, 1)); ys, xs = [], []
    for y0 in range(0, g.shape[0] // 2, 16):
        prof = hp[y0:y0 + 16, : int(g.shape[1] * 0.4)].mean(0); ys.append(y0 + 8); xs.append(np.argmin(prof))
    b, a = np.polyfit(ys, xs, 1)
    return dict(shoe=ME.polygons(shoe, S["part_min"], keep=1), cloth=ME.polygons(cloth, S["part_min"], keep=1),
                shadow=ME.polygons(shadow, S["floor_min"]), folds=area(folds), pole=(a, b))


def draw(M):
    shoe = R.clean(R.fill(M["shoe"]), S["part_min"])
    cloth = R.clean(R.fill(M["cloth"]), S["part_min"]) & ~shoe
    shadow = R.clean(R.fill(M["shadow"]), S["floor_min"])
    o = shadow & R.KNIGHT                                           # floor
    line = R.ring(cloth, avoid=shoe)                                # outline the trousers, not along the shoe
    fig = shoe | cloth | line
    o[R.ring(fig)] = False                                          # white gap round the figure
    o[cloth] = R.knight(M["folds"])[cloth]                          # trousers: white, graded knight folds
    o[line] = True
    o[shoe] = True
    a, b = M["pole"]                                                # the stand, in front
    for y in range(H):
        x = int(round((a + b * (y * F + F / 2)) / F - 0.5))
        o[y, max(0, x - 1):x + 3] = False; o[y, max(0, x):x + 2] = True
    return o


if __name__ == "__main__":
    fr = LY.load("out/src/rick30.mp4", 12.5); shot = LY.cuts(fr); idx = np.flatnonzero(shot == N)
    hi = HI.load(); f2 = np.array([hi[i] for i in idx]); m2 = ME.mattes2x(f2, f"s{N:02d}")
    out = [draw(measure(f, m)) for f, m in zip(f2, m2)]
    np.save(f"out/shots/s{N:02d}-comp.npy", np.array(out))
    K = 4; on, off = (30, 40, 35), (170, 185, 160)
    def lcd(x):
        a = np.repeat(np.repeat(x, K, 0), K, 1); img = np.where(a[..., None], on, off).astype(np.uint8)
        img[K - 1::K] = (img[K - 1::K] * 0.9).astype(np.uint8); img[:, K - 1::K] = (img[:, K - 1::K] * 0.9).astype(np.uint8); return img
    gap = np.full((H * K, 8, 3), 60, np.uint8)
    ims = [Image.fromarray(np.concatenate([np.array(Image.fromarray(fr[i]).resize((W * K, H * K))), gap, lcd(x)], 1)).quantize(64) for i, x in zip(idx, out)]
    ims[0].save(f"out/shots/s{N:02d}-comp-quarter.gif", save_all=True, append_images=ims[1:], duration=320, loop=0)
    ims[0].save(f"out/shots/s{N:02d}-comp.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    pick = np.linspace(0, len(idx) - 1, 4).round().astype(int)
    T = Image.new("L", (4 * 294, 3 * 198), 80)
    for c, j in enumerate(pick):
        T.paste(Image.fromarray(fr[idx[j]]).convert("L").resize((288, 192)), (c * 294, 0))
        T.paste(Image.fromarray(np.where(out[j], 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST), (c * 294, 198))
        T.paste(Image.fromarray(np.where(out[j][26:60, 6:64], 0, 255).astype(np.uint8)).resize((288, 169), Image.NEAREST), (c * 294, 396))
    T.save(f"out/shots/s{N:02d}-strip.png"); print("wrote", f"out/shots/s{N:02d}-strip.png")
