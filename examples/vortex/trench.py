"""The trench background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

A straight, round-bottomed trench (a half-pipe of radius R) whose far end rises up the screen, like
the inside of a ring world: the pipe's axis climbs as CURVE * z^2. Nothing but the trench and stars.
The wall is a checkerboard: 30-degree sectors around the pipe against depth bands colour-cycled AABB / BAAB / BBAA / ABBA, so 4 frames loop.
"""
import numpy as np

HORIZON, FOCAL = 14, 56          # row straight ahead; pixels per unit at depth 1
R, AXIS, CURVE = 1.3, -0.2, 0.035
BAND, ZFAR = 0.7, 26
SECTOR = 30                      # degrees of pipe per checkerboard tile


def axis(z): return AXIS + CURVE*z*z          # height of the pipe's axis (and of the rims, the plain)


def project(X, Y, Z, W=160):
    """World point to (source column, row)."""
    return W/2 + FOCAL*X/Z, HORIZON - FOCAL*Y/Z


def frame(f, W=160):
    cx = W/2
    img = np.ones((64, W), dtype=int)
    rng = np.random.default_rng(3)
    for _ in range(90):
        img[rng.integers(0, 40), rng.integers(0, W)] = 0    # stars (the rising trench covers some)
    zs = np.concatenate([np.arange(0.02, 8, 0.001), np.arange(8, 90, 0.03)])
    yc = axis(zs)
    for y in range(64):
        v = (HORIZON - y - 0.5)/FOCAL
        for x in range(W):
            u = (x - cx + 0.5)/FOCAL
            X, Y = u*zs, v*zs
            solid = (Y <= yc) & (np.abs(X) < R) & (X*X + (Y - yc)**2 >= R*R)   # the pipe wall only
            hit = np.nonzero(solid)[0]
            if len(hit) == 0: continue                       # stars
            z = zs[hit[0]]
            if z > ZFAR: img[y, x] = 1; continue             # too fine to band
            band = int((z + 64*BAND) // BAND) + f            # colour cycle: AABB BAAB BBAA ABBA
            i = hit[0]
            ang = np.degrees(np.arctan2(X[i], yc[i] - Y[i]))      # around the pipe, 0 at the bottom
            tile = int((ang + 180 + SECTOR/2) // SECTOR)          # a tile straddles the bottom line
            img[y, x] = 1 if (band % 4 < 2) ^ (tile % 2 == 1) else 0   # checkerboard on the curved wall
    return img.tolist()
