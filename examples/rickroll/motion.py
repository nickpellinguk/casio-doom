#!/usr/bin/env python3
"""flat8 over the whole clip, shot by shot (one threshold per shot), as one GIF at the source rate.
    python3 examples/rickroll/motion.py [PRESET] -> out/shots/all-PRESET.gif
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, face as FC, importance as IM, hatch as HT
from PIL import Image

name = sys.argv[1] if len(sys.argv) > 1 else "flat8"; P = IM.PRESETS[name]
fr = LY.load("out/src/rick30.mp4", 12.5); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
SHOT = {1: dict(hmax=9, near=0.05)}                 # per-shot fixes, as we go
out = []
for s in np.unique(shot):
    P = dict(IM.PRESETS[name], **SHOT.get(s, {}))
    idx = np.flatnonzero(shot == s); LM = FC.shot_landmarks(fr[idx], ms[idx])
    Ls = [None if np.isnan(LM[j, 0, 0]) else LM[j] for j in range(len(idx))]
    j0 = len(idx) // 2; t = IM.render(fr[idx[j0]], ms[idx[j0]], Ls[j0], P)[2]
    for j, i in enumerate(idx):                    # flat8, then graded knight's-move shading on the dark side
        b = IM.render(fr[i], ms[i], Ls[j], P, t)[0]
        out.append(b | HT.knight(HT.amount(fr[i], ms[i], Ls[j], P, b, 0.07)))
    if len(sys.argv) > 2 and int(sys.argv[2]) == s:
        ims = [Image.fromarray(np.where(x, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for x in out[-len(idx):]]
        ims[0].save(f"out/shots/s{s:02d}-{name}.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
    print("shot", s, len(idx), "faces", sum(L is not None for L in Ls), flush=True)
ims = [Image.fromarray(np.where(x, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for x in out]
K = 4; on, off = (30, 40, 35), (170, 185, 160)
def lcd(x):
    a = np.repeat(np.repeat(x, K, 0), K, 1); img = np.where(a[..., None], on, off).astype(np.uint8)
    img[K - 1::K] = (img[K - 1::K] * 0.9).astype(np.uint8); img[:, K - 1::K] = (img[:, K - 1::K] * 0.9).astype(np.uint8)
    return Image.fromarray(img).quantize(4)
L4 = [lcd(x) for x in out]
L4[0].save("out/shots/rick-30s.gif", save_all=True, append_images=L4[1:], duration=80, loop=0)
ims[0].save(f"out/shots/all-{name}.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
np.savez_compressed(f"out/shots/all-{name}.npz", frames=np.array(out))
print("wrote", f"out/shots/all-{name}.gif", len(out))
