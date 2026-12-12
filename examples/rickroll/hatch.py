#!/usr/bin/env python3
"""Shading on the dark side of the face, as a fixed screen-aligned pattern over the flat8 render.

Shaded = skin region (as flat8 uses it) whose lighting (the blur flat8 divides out) is more than D
below the face's median lighting, and not already black. Patterns compared:
  50%     checkerboard
  knight  one pixel in five on a knight's-move lattice ((x + 2y) % 5 == 0), 20%
  25%     one pixel in each 2x2 cell
    python3 examples/rickroll/hatch.py SHOT [D]
Writes out/shots/sNN-hatch.png (sheet) and sNN-hatch.gif (quarter speed, the three side by side).
"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, face as FC, importance as IM

W, H = 96, 64
yy, xx = np.indices((H, W))
PATTERNS = {"50%": (xx + yy) % 2 == 0, "knight": (xx + 2 * yy) % 5 == 0, "25%": (xx % 2 == 0) & (yy % 2 == 0)}
# knight lattice coordinates: x = 2u + v, y = -u + 2v; rank each point by a 2x2 Bayer order on (u, v),
# so the pattern thins out evenly (20% -> 15% -> 10% -> 5%) as the shade amount falls
_u, _v = (2 * xx - yy) // 5, (xx + 2 * yy) // 5
KRANK = np.where(PATTERNS["knight"], np.array([[0, 2], [3, 1]])[_u % 2, _v % 2], 99)
SHOT = {1: dict(hmax=9, near=0.05), 5: dict(hmax=9, near=0.05), 7: dict(hmax=9, near=0.05)}                 # the same per-shot fixes as motion.py


REF = 80                                            # lit level: this percentile of the face's lighting


def amount(f, m, L, P, black, d, ref=None, ramp=0.10, edge=2.5):
    """Shade amount 0..1: ramps from d - ramp/2 to d + ramp/2 below the lit level, faded at the region edge."""
    if L is None: return np.zeros((H, W), np.float32)
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    region = IM.face_region(f, m, L, P)
    illum = cv2.resize(cv2.GaussianBlur(g, (0, 0), 8), (W, H), interpolation=cv2.INTER_AREA)
    fo = cv2.resize(region.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    if not (fo > 0.5).any(): return np.zeros((H, W), np.float32)
    lit = np.percentile(illum[fo > 0.5], REF if ref is None else ref)
    a = np.clip((lit - illum - (d - ramp / 2)) / ramp, 0, 1)
    soft = cv2.GaussianBlur((fo > 0.5).astype(np.float32), (0, 0), edge) * (fo > 0.5)
    return a * np.clip(2 * soft, 0, 1) * ~black


def knight(a):
    """Graded knight's pattern for shade amount a."""
    return (KRANK < 99) & (a > (KRANK + 0.5) / 4)


def shaded(f, m, L, P, black, d, ref=None):
    if L is None: return np.zeros((H, W), bool)
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    region = IM.face_region(f, m, L, P)
    illum = cv2.resize(cv2.GaussianBlur(g, (0, 0), 8), (W, H), interpolation=cv2.INTER_AREA)
    fo = cv2.resize(region.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    if not fo.any(): return fo
    lit = np.percentile(illum[fo], REF if ref is None else ref)
    return fo & (illum < lit - d) & ~black


if __name__ == "__main__":
    n = int(sys.argv[1]); d = float(sys.argv[2]) if len(sys.argv) > 2 else 0.07
    P = dict(IM.PRESETS["flat8"], **SHOT.get(n, {}))
    fr = LY.load("out/src/rick30.mp4", 12.5); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
    idx = np.flatnonzero(shot == n); LM = FC.shot_landmarks(fr[idx], ms[idx])
    Ls = [None if np.isnan(LM[j, 0, 0]) else LM[j] for j in range(len(idx))]
    j0 = len(idx) // 2; t = IM.render(fr[idx[j0]], ms[idx[j0]], Ls[j0], P)[2]
    bw = [IM.render(fr[i], ms[i], Ls[j], P, t)[0] for j, i in enumerate(idx)]
    sh = [shaded(fr[i], ms[i], Ls[j], P, bw[j], d) for j, i in enumerate(idx)]
    am = [amount(fr[i], ms[i], Ls[j], P, bw[j], d) for j, i in enumerate(idx)]
    res = {"knight": [b | (s & PATTERNS["knight"]) for b, s in zip(bw, sh)],
           "graded": [b | knight(a) for b, a in zip(bw, am)]}
    from PIL import Image, ImageDraw
    S = 3; tw, th = W * S, H * S
    pick = np.linspace(0, len(idx) - 1, min(4, len(idx))).round().astype(int)
    one = lambda x: Image.fromarray(np.where(x, 0, 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
    sheet = Image.new("RGB", (len(pick) * (tw + 6) + 60, (len(res) + 2) * (th + 6)), (70, 70, 70)); dr = ImageDraw.Draw(sheet)
    rows = [("source", None), ("shade", None)] + list(res.items())
    for r, (name, fs) in enumerate(rows):
        dr.text((4, r * (th + 6) + th // 2), name, fill=(255, 255, 0))
        for c, j in enumerate(pick):
            if name == "source": im = Image.fromarray(fr[idx[j]]).resize((tw, th))
            elif name == "shade":
                a = np.where(bw[j], 0, 255 - 160 * am[j]).astype(np.uint8); im = Image.fromarray(a).resize((tw, th), Image.NEAREST)
            else: im = one(fs[j])
            sheet.paste(im, (60 + c * (tw + 6), r * (th + 6)))
    sheet.save(f"out/shots/s{n:02d}-hatch.png")
    K = 4; on, off = (30, 40, 35), (170, 185, 160)
    def lcd(x):
        a = np.repeat(np.repeat(x, K, 0), K, 1); img = np.where(a[..., None], on, off).astype(np.uint8)
        img[K - 1::K] = (img[K - 1::K] * 0.9).astype(np.uint8); img[:, K - 1::K] = (img[:, K - 1::K] * 0.9).astype(np.uint8); return img
    gap = np.full((H * K, 8, 3), 60, np.uint8); frames = []
    for j in range(len(idx)):
        parts = []
        for k in res: parts += [lcd(res[k][j]), gap]
        frames.append(Image.fromarray(np.concatenate(parts[:-1], 1)).quantize(8))
    frames[0].save(f"out/shots/s{n:02d}-hatch.gif", save_all=True, append_images=frames[1:], duration=320, loop=0)
    print("wrote", f"out/shots/s{n:02d}-hatch.png", "D", d)
