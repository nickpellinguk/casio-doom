#!/usr/bin/env python3
"""Shot composite: background layer, a 1-pixel white gap around the figure, then the figure
(flat8 + graded knight shading).  python3 examples/rickroll/comp1.py SHOT -> out/shots/sNN-comp.gif (quarter speed + normal)"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, face as FC, importance as IM, hatch as HT, background as BG, hires as HI, stripes as ST, mic as MC
from PIL import Image

n = int(sys.argv[1]); W, H = 96, 64
P = dict(IM.PRESETS["flat8"], **HT.SHOT.get(n, {}))
fr = LY.load("out/src/rick30.mp4", 12.5); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
idx = np.flatnonzero(shot == n); LM = FC.shot_landmarks(fr[idx], ms[idx])
Ls = [None if np.isnan(LM[j, 0, 0]) else LM[j] for j in range(len(idx))]
j0 = len(idx) // 2; t = IM.render(fr[idx[j0]], ms[idx[j0]], Ls[j0], P)[2]
bg = BG.layer(n)[0] if n in BG.SHOTS else np.zeros((H, W), bool)
hi = HI.load(); LINES = (np.indices((H, W))[0] % 2 == 0)      # the striped shirt: alternate rows
mics = MC.track([hi[i] for i in idx], n)
ONE = np.ones((3, 3), np.uint8)
out = []
for j, i in enumerate(idx):
    b = IM.render(fr[i], ms[i], Ls[j], P, t)[0]
    b |= HT.knight(HT.amount(fr[i], ms[i], Ls[j], P, b, 0.07))
    sh = ST.lowres(ST.mask(np.asarray(hi[i]), ms[i])); b = np.where(sh, LINES, b)
    fig = cv2.resize(np.asarray(ms[i], np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
    halo = cv2.dilate(fig.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    o = np.where(fig, b, bg & ~halo)
    if Ls[j] is not None:                                          # black outline round the head, white beyond
        chin = int(np.ceil(Ls[j][152, 1] / 4)) + 1
        head = fig.copy(); head[chin:] = False
        ring1 = cv2.dilate(head.astype(np.uint8), ONE).astype(bool) & ~fig
        ring2 = cv2.dilate(ring1.astype(np.uint8), ONE).astype(bool) & ~fig & ~ring1
        o[ring2] = False; o[ring1] = True
    o = MC.draw(o, mics[j])                                        # the mic: front vector layer
    out.append(o)
np.save(f"out/shots/s{n:02d}-comp.npy", np.array(out))
K = 4; on, off = (30, 40, 35), (170, 185, 160)
def lcd(x):
    a = np.repeat(np.repeat(x, K, 0), K, 1); img = np.where(a[..., None], on, off).astype(np.uint8)
    img[K - 1::K] = (img[K - 1::K] * 0.9).astype(np.uint8); img[:, K - 1::K] = (img[:, K - 1::K] * 0.9).astype(np.uint8); return img
gap = np.full((H * K, 8, 3), 60, np.uint8)
ims = [Image.fromarray(np.concatenate([np.array(Image.fromarray(fr[i]).resize((W * K, H * K))), gap, lcd(x)], 1)).quantize(64) for i, x in zip(idx, out)]
ims[0].save(f"out/shots/s{n:02d}-comp-quarter.gif", save_all=True, append_images=ims[1:], duration=320, loop=0)
ims[0].save(f"out/shots/s{n:02d}-comp.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
Image.fromarray(lcd(out[0])).save(f"out/shots/s{n:02d}-comp.png")
print("wrote", f"out/shots/s{n:02d}-comp-quarter.gif")
