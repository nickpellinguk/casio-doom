#!/usr/bin/env python3
"""Shot 3: the foot. Layers, back to front, at 96 x 64:
  floor     white; its shadow band (from the clean plate) as graded knight's pattern
  figure    black outline all round, white ring beyond (white trousers on a pale floor need it)
  trousers  white; folds and the shaded side as graded knight's pattern
  shoe      black, the highlight along its front upper edge in white; the shadow under it 50% checker
  pole      the mic stand, in front of everything: 2-px black line, white either side
    python3 examples/rickroll/s03.py  -> out/shots/s03-comp.npy, -comp.png, -comp-quarter.gif, -comp.gif"""
import os, sys
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, hatch as HT
from PIL import Image

N, W, H, K = 3, 96, 64, 4
ONE = np.ones((3, 3), np.uint8)
CHECK = np.indices((H, W)).sum(0) % 2 == 0
S = dict(shoe_dark=0.42, shoe_core=0.30, shadow_dark=0.55, warm=1, front=0.6, cloth_d=0.04, cloth_ramp=0.10, floor_d=0.045, floor_ramp=0.025)


def grey(f): return cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
def small(a, t=0.5): return cv2.resize(np.asarray(a, np.float32), (W, H), interpolation=cv2.INTER_AREA) > t
def area(a): return cv2.resize(np.asarray(a, np.float32), (W, H), interpolation=cv2.INTER_AREA)


def shade(illum, region, d, ramp, ref=80):
    """Graded shade amount: how far below the region's lit level (percentile `ref`)."""
    if not region.any(): return np.zeros_like(illum)
    lit = np.percentile(illum[region], ref)
    return np.clip((lit - illum - (d - ramp / 2)) / ramp, 0, 1) * region


def pole_x(f):
    """The stand: the darkest thin column in the left 40%, judged on the top half of the frame."""
    g = grey(f)[: f.shape[0] // 2, : int(f.shape[1] * 0.4)]
    prof = g.mean(0); hp = prof - cv2.GaussianBlur(prof[None], (0, 0), 6)[0]
    return int(np.argmin(hp))


def frame(f, m, plate_shade=None):
    g = grey(f); fig_w = np.asarray(m, np.float32) > 0.5; fig = small(fig_w)
    gb = cv2.GaussianBlur(g, (0, 0), 2)
    bstar = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.5), cv2.COLOR_RGB2LAB)[..., 2].astype(np.float32) - 128
    shoe_w = fig_w & (gb < S["shoe_dark"]) & ((bstar >= S["warm"]) | (gb < S["shoe_core"]))  # warm, or very dark
    shoe_w = cv2.morphologyEx(shoe_w.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    shoe_w = cv2.morphologyEx(shoe_w, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    shoe_w = ndi.binary_fill_holes(shoe_w) & fig_w                  # includes the sole, keeps its arch
    shoe = small(shoe_w) & fig
    bot = np.where(shoe.any(0), H - 1 - shoe[::-1].argmax(0), H)    # the shadow under the shoe: 50% checker,
    low = np.arange(H)[:, None] > bot[None, :] - 1                  # only from the shoe's bottom edge down
    under_w = fig_w & ~shoe_w & (gb < S["shadow_dark"]) & (bstar < S["warm"])
    under = small(under_w, 0.4) & fig & ~shoe & low

    cloth = fig & ~shoe & ~under
    has = shoe.any(0); top = np.where(has, shoe.argmax(0), H); bot = np.where(has, H - 1 - shoe[::-1].argmax(0), -1)
    span = (np.arange(H)[:, None] >= top[None, :]) & (np.arange(H)[:, None] <= bot[None, :])
    shoe |= span; fig |= span; cloth &= ~span; under &= ~span               # no highlights inside the shoe: all black
    illum = area(cv2.GaussianBlur(g, (0, 0), 3))
    cloth_a = shade(illum, cloth, S["cloth_d"], S["cloth_ramp"])
    floor = ~cv2.dilate(fig.astype(np.uint8), ONE).astype(bool)   # floor: shadows from this frame (the legs')
    o = HT.knight(shade(illum, floor, S["floor_d"], S["floor_ramp"]))
    ring1 = cv2.dilate(cloth.astype(np.uint8), ONE).astype(bool) & ~fig   # outline the trousers only
    ring2 = cv2.dilate((ring1 | shoe | under).astype(np.uint8), ONE).astype(bool) & ~fig & ~ring1
    o[ring2] = False; o[ring1] = True
    o[cloth] = HT.knight(cloth_a)[cloth]
    o[shoe] = True
    # the highlight on the front upper edge: a white line one row inside the shoe's top edge, over the toe
    cols = np.nonzero(shoe.any(0))[0]
    if len(cols):
        x0, x1 = cols.min() + 1, int(cols.min() + S["front"] * (cols.max() - cols.min()))
        pad = np.pad(shoe, 1)
        above = ~pad[:-2, 1:-1] | ~pad[:-2, :-2] | ~pad[:-2, 2:]          # open to the top (8-neighbours)
        edge = shoe & above                                                # the upper edge, kept black
        inner = shoe & ~edge & np.roll(edge, 1, 0)                         # the row just inside it
        inner |= shoe & ~edge & ~inner & (np.roll(edge, 1, 1) | np.roll(edge, -1, 1)) & np.roll(np.roll(edge, 1, 0), 1, 1)
        band = np.zeros_like(shoe); band[:, x0:x1 + 1] = True
        ok = inner & band & np.roll(shoe & ~edge, -1, 0)                   # with black still below it
        o[ok] = False
    o[under] = (CHECK & under)[under]
    px = int(round(pole_x(f) / K))                                 # the stand, in front: 2 px black, white either side
    o[:, max(0, px - 1):px + 3] = False; o[:, px:px + 2] = True
    return o


if __name__ == "__main__":
    fr = LY.load("out/src/rick30.mp4", 12.5); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
    idx = np.flatnonzero(shot == N)
    plate = np.load("out/layers/layers.npz")[f"plate{N}"]
    pg = area(cv2.GaussianBlur(grey(plate), (0, 0), 4))
    plate_shade = shade(pg, np.ones((H, W), bool), S["floor_d"], S["floor_ramp"])
    out = [frame(fr[i], ms[i], plate_shade) for i in idx]
    np.save(f"out/shots/s{N:02d}-comp.npy", np.array(out))
    on, off = (30, 40, 35), (170, 185, 160)
    def lcd(x):
        a = np.repeat(np.repeat(x, K, 0), K, 1); img = np.where(a[..., None], on, off).astype(np.uint8)
        img[K - 1::K] = (img[K - 1::K] * 0.9).astype(np.uint8); img[:, K - 1::K] = (img[:, K - 1::K] * 0.9).astype(np.uint8); return img
    gap = np.full((H * K, 8, 3), 60, np.uint8)
    ims = [Image.fromarray(np.concatenate([np.array(Image.fromarray(fr[i]).resize((W * K, H * K))), gap, lcd(x)], 1)).quantize(64) for i, x in zip(idx, out)]
    ims[0].save(f"out/shots/s{N:02d}-comp-quarter.gif", save_all=True, append_images=ims[1:], duration=320, loop=0)
    ims[0].save(f"out/shots/s{N:02d}-comp.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    pick = np.linspace(0, len(idx) - 1, 4).round().astype(int)
    T = Image.new("L", (4 * 294, 2 * 198), 80)
    for c, j in enumerate(pick):
        T.paste(Image.fromarray(fr[idx[j]]).convert("L").resize((288, 192)), (c * 294, 0))
        T.paste(Image.fromarray(np.where(out[j], 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST), (c * 294, 198))
    T.save(f"out/shots/s{N:02d}-strip.png"); print("wrote", f"out/shots/s{N:02d}-strip.png")
