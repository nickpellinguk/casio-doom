#!/usr/bin/env python3
"""A wide 2x background panorama for a panning shot: each frame's horizontal offset from the one before by phase
correlation on the background (figure masked), frames pasted at their offsets, each pixel from the frames where
the figure isn't over it. python3 examples/rickroll/pano2x.py SHOT -> out/layers/panoNN_2x.npz (plate, hole, x)"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layers as LY, hires as HI, measure as ME

n = int(sys.argv[1]); fr = LY.load("out/src/rick30.mp4", 12.5); idx = np.flatnonzero(LY.cuts(fr) == n)
hi = HI.load(); M2 = ME.mattes2x(np.array([hi[i] for i in idx]), f"s{n:02d}")
g = lambda x: cv2.cvtColor(np.asarray(x).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
x = [0.0]; Ts = [np.eye(3)]; orb = cv2.ORB_create(3000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
bgm = lambda k: (~(cv2.dilate(M2[k].astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)).astype(np.uint8) * 255
for k in range(1, len(idx)):                                  # matched corners on the wall, figure masked out
    a, da = orb.detectAndCompute(g(hi[idx[k - 1]]).astype(np.uint8), bgm(k - 1))
    b, db = orb.detectAndCompute(g(hi[idx[k]]).astype(np.uint8), bgm(k))
    ms = bf.match(da, db); p = np.float32([a[m.queryIdx].pt for m in ms]); q = np.float32([b[m.trainIdx].pt for m in ms])
    A, _ = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=3)
    x.append(x[-1] + A[0, 2])                                 # content shifts left as the camera pans right
    Ts.append(Ts[-1] @ np.linalg.inv(np.vstack([A, [0, 0, 1]])))   # frame k -> frame 0 coordinates (with the zoom)
off = -np.array(x); off -= off.min(); Wp = int(np.ceil(off.max())) + 768
acc = np.zeros((512, Wp, 3), np.float32); cnt = np.zeros((512, Wp), np.float32)
for k, i in enumerate(idx):
    T = (np.float32([[1, 0, off[0]], [0, 1, 0], [0, 0, 1]]) @ Ts[k])[:2].astype(np.float32)
    f = cv2.warpAffine(np.asarray(hi[i]).astype(np.float32), T, (Wp, 512))
    ok = cv2.warpAffine((~(cv2.dilate(M2[k].astype(np.uint8), np.ones((41, 41), np.uint8)) > 0)).astype(np.uint8), T, (Wp, 512)) > 0
    acc[ok] += f[ok]; cnt[ok] += 1
hole = cnt == 0; plate = acc / np.maximum(cnt, 1)[..., None]
plate = cv2.inpaint(np.clip(plate, 0, 255).astype(np.uint8), hole.astype(np.uint8), 7, cv2.INPAINT_TELEA)
np.savez(f"out/layers/pano{n}_2x.npz", plate=plate, hole=hole, x=off)
print("width", Wp, "offsets", np.round(off).astype(int).tolist(), "hole", int(hole.sum()))
