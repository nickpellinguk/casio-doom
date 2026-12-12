#!/usr/bin/env python3
"""Shot 4: chest close-up - jacket, striped shirt, a hand, cuff buttons, the stand. Measured at 2x, drawn once.

Measure (2x):
  figure    rembg matte at 2x
  shirt     the stripe detector (stripes.py)                         -> alternating rows when drawn
  hand      skin colour (YCrCb box) in the figure, largest parts      -> polygons, shade amount inside
  buttons   small bright spots on the dark cloth (white top-hat)      -> centres
  jacket    the rest of the figure                                    -> polygons
  pole      darkest thin column per band of rows, line fit, width     -> line
Draw, back to front: white / jacket black / shirt rows / hand white + graded knight + black outline where
it meets the background / buttons as white dots / pole in front with white either side."""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, hires as HI, measure as ME, raster as R, stripes as ST
from PIL import Image

N, W, H, F = 4, 96, 64, 8
S = dict(part_min=3, hand_d=0.10, hand_d_later=0.05, hand_ramp=0.10, button_t=0.18, button_max=400)
LINES = np.indices((H, W))[0] % 2 == 0


def grey(f): return cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
def area(a): return cv2.resize(np.asarray(a, np.float32), (W, H), interpolation=cv2.INTER_AREA)


def pole(g, left=0.45, near=None, tol=24):
    """A thin dark vertical line with light on both sides: black-hat across x, only where the surround is light."""
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((1, 13), np.float32))
    light = np.roll(cv2.blur(g, (9, 1)), 8, 1) > 0.5                 # the pale wall is always on its left
    resp = (bh * light)[:, : int(g.shape[1] * left)]; ys, xs = [], []
    for y0 in range(0, g.shape[0], 32):
        prof = resp[y0:y0 + 32].mean(0)
        if prof.max() > 0.01: ys.append(y0 + 16); xs.append(int(np.argmax(prof)))
    if len(xs) < 2: return float(near if near is not None else 0), 0.0, 0
    ys, xs = np.array(ys), np.array(xs); ok = np.abs(xs - np.median(xs)) < 12   # ignore bands that caught an edge
    b, a = np.polyfit(ys[ok], xs[ok], 1) if ok.sum() > 2 else (0.0, float(np.median(xs)))
    if abs(b) > 0.05: b, a = 0.0, float(np.median(xs[ok]))                       # the stand is near vertical
    prof = resp.mean(0); x = int(round(a + b * g.shape[0] / 2))
    width = int((prof[max(0, x - 12):x + 13] > prof[max(0, x - 2):x + 3].max() / 2).sum())
    return a, b, width


def measure(f2, m2, near=None, width=None, lit=None, hand_d=None):
    f2 = np.asarray(f2); g = grey(f2)
    ycc = cv2.cvtColor(cv2.GaussianBlur(f2, (0, 0), 2), cv2.COLOR_RGB2YCrCb).astype(np.int32)
    skin = (ycc[..., 1] > 138) & (ycc[..., 1] < 175) & (ycc[..., 2] > 85) & (ycc[..., 2] < 130) & (ycc[..., 0] > 60)
    m2 = (cv2.GaussianBlur(g, (0, 0), 3) < 0.3) | m2                # jacket: near black on a pale background
    shirt = ST.mask(f2, half=tuple(range(3, 17)), hp_win=33, m=cv2.dilate(m2.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
    skin &= ~shirt
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    bt = (th > S["button_t"]) & m2 & ~skin & ~shirt & (g > 0.4)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bt.astype(np.uint8))
    buttons = [tuple(cen[k]) for k in range(1, n) if 15 <= st[k, cv2.CC_STAT_AREA] <= S["button_max"]]
    sk = skin.astype(np.float32)                                    # blur within the skin only, so the dark
    illum = cv2.GaussianBlur(g * sk, (0, 0), 6) / np.maximum(cv2.GaussianBlur(sk, (0, 0), 6), 1e-3)  # jacket doesn't shade its edge
    if lit is None: lit = np.percentile(illum[skin], 80) if skin.any() else 1   # frame 1's hand is the white reference
    shade = np.clip((lit - illum - ((hand_d or S["hand_d"]) - S["hand_ramp"] / 2)) / S["hand_ramp"], 0, 1) * skin
    inner = cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)  # no shading along the outline:
    shade *= np.clip((inner - 2 * F) / F, 0, 1)                      # it only marks motion blur there
    pw = pole(g, near=near)
    if width: pw = (pw[0], pw[1], width)
    a, b = pw[0], pw[1]                                # the stand is not part of the figure
    xs = a + b * np.arange(g.shape[0]); col = np.abs(np.arange(g.shape[1])[None, :] - xs[:, None]) < pw[2] + 4
    m2 &= ~col
    return dict(fig=ME.polygons(m2 | skin | shirt, S["part_min"]), hand=ME.polygons(skin, S["part_min"]),
                shirt=ME.polygons(shirt, S["part_min"]), shade=area(shade), lit=lit, buttons=buttons, pole=pw)


def draw(M):
    fig = R.clean(R.fill(M["fig"]), S["part_min"])
    hand = R.clean(R.fill(M["hand"]), S["part_min"])
    shirt = R.clean(R.fill(M["shirt"]), S["part_min"]) & ~hand
    o = fig.copy()                                                  # jacket black on white
    o[shirt] = LINES[shirt]
    o[hand] = R.knight(M["shade"])[hand]
    o[R.ring(hand, avoid=fig)] = True                               # outline the hand against the background
    for x, y in M["buttons"]:
        sx, sy = int(x / F), int(y / F)
        if 0 <= sx < W and 0 <= sy < H and o[sy, sx] and not hand[sy, sx]: o[sy, sx] = False
    a, b, wpx = M["pole"]; pw = max(1, int(round(wpx / F)))
    for y in range(H):
        x = int(round((a + b * (y * F + F / 2)) / F - 0.5))
        o[y, max(0, x - 1):x + pw + 1] = False; o[y, max(0, x):x + pw] = True
    return o


if __name__ == "__main__":
    fr = LY.load("out/src/rick30.mp4", 12.5); shot = LY.cuts(fr); idx = np.flatnonzero(shot == N)
    hi = HI.load(); f2 = np.array([hi[i] for i in idx]); m2 = ME.mattes2x(f2, f"s{N:02d}")
    Ms = [measure(f2[0], m2[0])]; Ms[0]["lit"] = max(Ms[0]["lit"], 0) ; wd = Ms[0]["pole"][2]               # found cleanly in frame 1, then tracked
    for f, m in zip(f2[1:], m2[1:]):
        p = Ms[-1]["pole"]; Ms.append(measure(f, m, near=p[0] + p[1] * f.shape[0] / 2, width=wd, lit=Ms[0]["lit"], hand_d=S["hand_d_later"]))
    print("pole x(2x):", [round(M["pole"][0]) for M in Ms], "buttons:", [len(M["buttons"]) for M in Ms])
    out = [draw(M) for M in Ms]
    np.save(f"out/shots/s{N:02d}-comp.npy", np.array(out))
    K = 4; on, off = (30, 40, 35), (170, 185, 160)
    def lcd(x):
        a = np.repeat(np.repeat(x, K, 0), K, 1); img = np.where(a[..., None], on, off).astype(np.uint8)
        img[K - 1::K] = (img[K - 1::K] * 0.9).astype(np.uint8); img[:, K - 1::K] = (img[:, K - 1::K] * 0.9).astype(np.uint8); return img
    gap = np.full((H * K, 8, 3), 60, np.uint8)
    ims = [Image.fromarray(np.concatenate([np.array(Image.fromarray(fr[i]).resize((W * K, H * K))), gap, lcd(x)], 1)).quantize(64) for i, x in zip(idx, out)]
    ims[0].save(f"out/shots/s{N:02d}-comp-quarter.gif", save_all=True, append_images=ims[1:], duration=320, loop=0)
    ims[0].save(f"out/shots/s{N:02d}-comp.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    T = Image.new("L", (len(idx) * 294, 2 * 198), 80)
    for c, i in enumerate(idx):
        T.paste(Image.fromarray(fr[i]).convert("L").resize((288, 192)), (c * 294, 0))
        T.paste(Image.fromarray(np.where(out[c], 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST), (c * 294, 198))
    T.save(f"out/shots/s{N:02d}-strip.png"); print("wrote", f"out/shots/s{N:02d}-strip.png")
