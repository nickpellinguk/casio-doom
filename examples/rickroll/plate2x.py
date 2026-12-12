#!/usr/bin/env python3
"""Clean 2x background plate for a shot: frames aligned to the first by phase correlation, each pixel taken from
the frames where the figure isn't over it; the hole where it always is, saved too.
python3 examples/rickroll/plate2x.py SHOT -> out/layers/plateNN_2x.npy, holeNN_2x.npy"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, hires as HI, measure as ME

n = int(sys.argv[1]); fr = LY.load("out/src/rick30.mp4", 12.5); idx = np.flatnonzero(LY.cuts(fr) == n)
hi = HI.load(); M2 = ME.mattes2x(np.array([hi[i] for i in idx]), f"s{n:02d}")
g = lambda x: cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
base = np.asarray(hi[idx[0]]).astype(np.float32); S, Mk = [], []
for k, i in enumerate(idx):
    f = np.asarray(hi[i]).astype(np.float32); (dx, dy), _ = cv2.phaseCorrelate(g(base), g(f))
    T = np.float32([[1, 0, -dx], [0, 1, -dy]])
    S.append(cv2.warpAffine(f, T, (768, 512)))
    Mk.append(cv2.warpAffine(cv2.dilate(M2[k].astype(np.uint8), np.ones((41, 41), np.uint8)), T, (768, 512), borderValue=1) > 0)
S, Mk = np.array(S), np.array(Mk); w = (~Mk).astype(np.float32)[..., None]
plate = (S * w).sum(0) / np.maximum(w.sum(0), 1e-3); hole = w.sum(0)[..., 0] == 0
plate = cv2.inpaint(np.clip(plate, 0, 255).astype(np.uint8), hole.astype(np.uint8), 7, cv2.INPAINT_TELEA)
np.save(f"out/layers/plate{n}_2x.npy", plate); np.save(f"out/layers/hole{n}_2x.npy", hole)
print("hole px", int(hole.sum()))
