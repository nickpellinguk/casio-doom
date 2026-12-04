"""The land background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

White sky down to a horizon three-quarters of the way up the screen; below it a flat plane tiled with
equilateral triangles, alternately black and white (every up-pointing triangle white, every
down-pointing one black, so neighbours always differ). Rows of triangles lie across the track. The
pattern repeats every two rows (sqrt(3) sides) along the track, and moves a quarter of that a frame,
so 4 frames loop. Beyond ZDET the plane is plain black. Left-right symmetric about the centre.
"""
import numpy as np

HORIZON, FOCAL = 16, 56           # horizon row; pixels per unit at depth 1
CAM = 1.3                         # camera height above the plane
S = 1.6                           # triangle side
ZDET = 14                         # tiling drawn out to here; black beyond
ROW = S*np.sqrt(3)/2              # row height along the track


def tile(x, z):
    """1 (black) for a down-pointing triangle, 0 (white) for an up-pointing one."""
    b = z/ROW
    a = x/S - b/2
    return int((a - np.floor(a)) + (b - np.floor(b)) > 1)


def frame(f, W=160):
    img = np.zeros((64, W), dtype=int)            # white sky
    img[HORIZON:] = 1
    shift = 2*ROW*f/4
    for y in range(HORIZON, 64):
        v = (y + 0.5 - HORIZON)/FOCAL             # the ray falls v per unit forward
        z = CAM/v
        if z > ZDET: continue
        for x in range(W):
            u = (x - W/2 + 0.5)/FOCAL
            img[y][x] = tile(u*z, z + shift)
    return img.tolist()
