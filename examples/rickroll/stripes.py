#!/usr/bin/env python3
"""Find Rick's horizontally striped shirt in the 2x frames (hires.py).
Stripes: the vertical high-pass image anti-correlates with itself shifted down by half a period, and
correlates with itself shifted sideways; a single edge does neither strongly.
mask(frame2x, matte) -> bool at 2x;  lowres(mask) -> bool at 96 x 64."""
import numpy as np, cv2

HALF = (3, 4, 5, 6)                        # half stripe periods, 2x pixels


def scores(f2, win=8, half=HALF, hp_win=15):
    g = cv2.cvtColor(np.asarray(f2), cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = g - cv2.blur(g, (1, hp_win))
    B = lambda a: cv2.GaussianBlur(a, (0, 0), win)
    pw = B(hp * hp) + 1.0
    cs = [B(hp * np.roll(hp, L, 0)) / pw for L in half]
    best = np.argmin(cs, axis=0); anti = np.min(cs, axis=0)                # -1: perfect stripes
    rep = np.choose(best, [B(hp * np.roll(hp, 2 * L, 0)) / pw for L in half])  # +1: and they repeat
    side = B(hp * np.roll(hp, 6, 1)) / pw                                  # +1: they run sideways
    return anti, side, np.sqrt(pw), rep


def mask(f2, m=None, anti=-0.45, side=0.5, amp=8, rep=0.25, min_area=800, **kw):
    a, s, p, r = scores(f2, **kw)
    k = (a < anti) & (s > side) & (p > amp) & (r > rep)
    if m is not None: k &= cv2.resize(np.asarray(m, np.float32), k.shape[::-1]) > 0.5
    k = cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(k)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def lowres(s, W=96, H=64):
    return cv2.resize(s.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
