#!/usr/bin/env python3
"""flat8 over the whole clip, shot by shot (one threshold per shot), as one GIF at the source rate.
    python3 examples/rickroll/motion.py [PRESET] -> out/shots/all-PRESET.gif
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, face as FC, importance as IM
from PIL import Image

name = sys.argv[1] if len(sys.argv) > 1 else "flat8"; P = IM.PRESETS[name]
fr = LY.load("out/src/rick30.mp4", 12.5); ms = np.load("out/layers/mattes.npy"); shot = LY.cuts(fr)
out = []
for s in np.unique(shot):
    idx = np.flatnonzero(shot == s); LM = FC.landmarks(fr[idx])
    Ls = [None if np.isnan(LM[j, 0, 0]) else LM[j] for j in range(len(idx))]
    j0 = len(idx) // 2; t = IM.render(fr[idx[j0]], ms[idx[j0]], Ls[j0], P)[2]
    out += [IM.render(fr[i], ms[i], Ls[j], P, t)[0] for j, i in enumerate(idx)]
    print("shot", s, len(idx), "faces", sum(L is not None for L in Ls), flush=True)
ims = [Image.fromarray(np.where(x, 0, 255).astype(np.uint8)).resize((288, 192), Image.NEAREST) for x in out]
ims[0].save(f"out/shots/all-{name}.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
np.savez_compressed(f"out/shots/all-{name}.npz", frames=np.array(out))
print("wrote", f"out/shots/all-{name}.gif", len(out))
