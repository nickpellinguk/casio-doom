#!/usr/bin/env python3
"""Where should the cross hatch go? flat8 black-and-white plus mid-grey for shaded skin.

Shading is the face's lighting (the blur flat8 divides out), at screen size: skin whose lighting is
more than D below the face's median lighting is marked grey, unless it is already black.
    python3 examples/rickroll/hatch.py SHOT      -> out/shots/sNN-hatch.png, sNN-hatch-D.gif
"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, face as FC, importance as IM

W, H = 96, 64
DS = (0.04, 0.08, 0.12)


def shading(f, L, black, d):
    if L is None: return np.zeros((H, W), bool)
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    ov = np.zeros(g.shape, np.uint8); cv2.fillPoly(ov, [np.round(FC.oval(L)).astype(np.int32)], 1)
    illum = cv2.resize(cv2.GaussianBlur(g, (0, 0), 8), (W, H), interpolation=cv2.INTER_AREA)
    fo = cv2.resize(ov.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    if not fo.any(): return fo
    return fo & (illum < np.median(illum[fo]) - d) & ~black


if __name__ == "__main__":
    n = int(sys.argv[1]); P = IM.PRESETS["flat8"]
    fr = LY.load("out/src/rick30.mp4", 12.5); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
    idx = np.flatnonzero(shot == n); LM = FC.landmarks(fr[idx])
    Ls = [None if np.isnan(LM[j, 0, 0]) else LM[j] for j in range(len(idx))]
    j0 = len(idx) // 2; t = IM.render(fr[idx[j0]], ms[idx[j0]], Ls[j0], P)[2]
    bw = [IM.render(fr[i], ms[i], Ls[j], P, t)[0] for j, i in enumerate(idx)]
    from PIL import Image, ImageDraw
    S = 3; tw, th = W * S, H * S
    img = lambda b, gr: Image.fromarray(np.where(b, 0, np.where(gr, 128, 255)).astype(np.uint8)).resize((tw, th), Image.NEAREST)
    pick = np.linspace(0, len(idx) - 1, min(4, len(idx))).round().astype(int)
    sheet = Image.new("RGB", (len(pick) * (tw + 6) + 60, (len(DS) + 1) * (th + 6)), (70, 70, 70)); dr = ImageDraw.Draw(sheet)
    for c, j in enumerate(pick): sheet.paste(Image.fromarray(fr[idx[j]]).resize((tw, th)), (60 + c * (tw + 6), 0))
    for r, d in enumerate(DS, 1):
        dr.text((4, r * (th + 6) + th // 2), f"D={d}", fill=(255, 255, 0))
        frames = [img(bw[j], shading(fr[i], Ls[j], bw[j], d)) for j, i in enumerate(idx)]
        for c, j in enumerate(pick): sheet.paste(frames[j], (60 + c * (tw + 6), r * (th + 6)))
        frames[0].save(f"out/shots/s{n:02d}-hatch-{d}.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
    sheet.save(f"out/shots/s{n:02d}-hatch.png"); print("wrote", f"out/shots/s{n:02d}-hatch.png")
