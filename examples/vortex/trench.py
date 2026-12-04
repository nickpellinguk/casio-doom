"""The trench background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

The camera flies down a trench that curves away to the right: white walls with dark panel seams,
a black floor with white cross stripes rushing toward the viewer, and a star
field in the sky above the rim. The stripes move a quarter of their spacing a frame, so 4 frames loop.
"""
import math
import numpy as np

HORIZON = 20                     # row of the horizon
FOCAL = 56                       # pixels per unit at depth 1
HALF, FLOOR, RIM = 1.2, -1.0, 0.35
SPACING = 2.0                    # stripe and seam spacing along the trench


def bend(z): return 0.012*z*z


def frame(f, W=160):
    cx = W/2
    img = np.ones((64, W), dtype=int)
    rng = np.random.default_rng(3)
    for _ in range(70):                                     # stars: fixed, above the horizon
        x, y = rng.integers(0, W), rng.integers(0, HORIZON - 1)
        img[y, x] = 0
    zs = np.arange(0.4, 90, 0.04)
    shift = SPACING*f/4
    for y in range(64):
        v = (HORIZON - y - 0.5)/FOCAL
        for x in range(W):
            u = (x - cx + 0.5)/FOCAL
            X, Y = u*zs, v*zs
            side = np.abs(X - bend(zs)) >= HALF
            low = Y <= FLOOR
            hit = np.nonzero(side | low)[0]
            if len(hit) == 0:
                continue                                    # sky or the far distance: as drawn
            i = hit[0]; z = zs[i]
            if low[i] and not side[i]:                      # floor
                s = (z + shift) % SPACING
                c = abs(X[i] - bend(z))
                img[y, x] = 0 if (s < 0.1*SPACING or c < 0.05) and z < 40 else 1
            elif Y[i] <= RIM:                               # wall
                s = (z + shift) % SPACING
                seam = s < 0.06*SPACING or abs(Y[i] - (FLOOR + RIM)/2) < 0.04
                img[y, x] = 1 if seam or z > 45 else 0
            # else: the ray climbs over the rim: sky, as drawn
    return img.tolist()
