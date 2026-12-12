#!/usr/bin/env python3
"""Measure at 2x (768 x 512): mattes, and masks turned into simplified polygons.
Every coordinate this module returns is in 2x pixels; raster.py turns them into screen pixels (/8)."""
import os
import numpy as np, cv2

F = 8                                            # 2x pixels per screen pixel


def mattes2x(frames2, key):
    """rembg human mattes on the 2x frames, cached in out/layers/mattes2x-KEY.npy (bool)."""
    path = f"out/layers/mattes2x-{key}.npy"
    if os.path.exists(path): return np.load(path)
    from rembg import new_session, remove
    from PIL import Image
    s = new_session("u2net_human_seg")
    out = np.array([np.asarray(remove(Image.fromarray(np.asarray(f)), session=s, only_mask=True)) > 127 for f in frames2])
    np.save(path, out); return out


def polygons(mask, min_px=2.0, eps_px=0.4, keep=None):
    """Outer contours of a 2x mask as simplified polygons (with their holes as separate polygons, flagged).
    min_px: drop parts smaller than this many screen pixels in area. eps_px: simplification, screen px.
    keep: keep only the N largest parts. Returns [(poly, is_hole)]."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None: return []
    out = []
    for c, h in zip(cs, hier[0]):
        a = cv2.contourArea(c) / (F * F)
        if a < min_px: continue
        out.append((cv2.approxPolyDP(c, eps_px * F, True)[:, 0, :].astype(np.float32), h[3] >= 0, a))
    if keep:
        outer = sorted([o for o in out if not o[1]], key=lambda o: -o[2])[:keep]
        out = outer + [o for o in out if o[1]]
    return [(p, hole) for p, hole, _ in out]
