"""The trench background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

A straight, round-bottomed trench (a half-pipe of radius R) whose far end rises up the screen, like
the inside of a ring world: the pipe's axis climbs as CURVE * z^2. Its white surface carries black
rings rushing toward the viewer and a few lengthwise seams; beyond the rims a black plain; above,
a star field. The rings move a quarter of their spacing a frame, so 4 frames loop.
"""
import numpy as np

HORIZON, FOCAL = 22, 56          # row straight ahead; pixels per unit at depth 1
R, AXIS, CURVE = 1.3, 0.25, 0.035
SPACING = 2.0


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
    zs = np.arange(0.3, 90, 0.03)
    yc = axis(zs)
    shift = SPACING*f/4
    for y in range(64):
        v = (HORIZON - y - 0.5)/FOCAL
        for x in range(W):
            u = (x - cx + 0.5)/FOCAL
            X, Y = u*zs, v*zs
            below = Y <= yc
            over = np.maximum.accumulate(~below)             # has the ray risen above the rims yet?
            solid = below & (X*X + (Y - yc)**2 >= R*R) & (np.abs(X) < R + 0.5)   # wall or rim deck; space beyond        # in the ground: the pipe wall, or the plain
            hit = np.nonzero(solid)[0]
            if len(hit) == 0: continue                       # sky
            i = hit[0]; z = zs[i]
            if over[i] and abs(X[i]) >= R: img[y, x] = 0; continue      # came down onto the plain
            if z > 24: img[y, x] = 1; continue               # far: too fine to draw, dark
            ring = (z + shift) % SPACING < 0.05 + 0.012*z
            ang = np.degrees(np.arctan2(X[i], yc[i] - Y[i]))    # 0 at the bottom of the pipe
            seam = abs(abs(ang) - 60) < 2.5*min(1.0, 6/z)        # two lengthwise lines on the walls
            img[y, x] = 0 if ring or seam else 1                # dark surface, white rings, so the white gate shows
    return img.tolist()
