"""The land background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

A canyon. Its flat floor is tiled with equilateral triangles, alternately black and white (up-pointing
white, down-pointing black, in rows across the track). Its vertical walls, at x = +-HALF, carry
vertical strips, alternately black and white, and rise to WALLH, above the eye, with a black line along their foot, so they cut into the
white sky over a horizon three-quarters of the way up the screen. Floor and strips move a quarter of
their two-row period a frame, so 4 frames loop. Beyond ZDET everything is plain black.
Left-right symmetric about the centre.
"""
import numpy as np

HORIZON, FOCAL = 16, 56           # horizon row (the vanishing point); pixels per unit at depth 1
CAM = 1.3                         # eye height above the floor
S = 1.6                           # triangle side
ROW = S*np.sqrt(3)/2              # row height along the track
HALF = 3.0                        # canyon half-width
WALLH = 3.2                       # wall height
STRIP = ROW                       # strip length along the wall (two to a period)
ZDET = 14                         # pattern drawn out to here; black beyond


def tile(x, z):
    """1 (black) for a down-pointing triangle, 0 (white) for an up-pointing one."""
    b = z/ROW
    a = x/S - b/2
    return int((a - np.floor(a)) + (b - np.floor(b)) > 1)


def frame(f, W=160):
    img = np.zeros((64, W), dtype=int)            # white sky
    shift = 2*ROW*f/4
    for y in range(64):
        v = (y + 0.5 - HORIZON)/FOCAL             # the ray falls v per unit forward (rises if negative)
        for x in range(W):
            u = (x - W/2 + 0.5)/FOCAL
            zw = HALF/abs(u)                      # where the ray meets a wall
            zf = CAM/v if v > 0 else np.inf       # where it meets the floor
            if zf*abs(u) < HALF:                  # the floor, inside the canyon
                img[y][x] = 1 if zf > ZDET else tile(u*zf, zf + shift)
            elif CAM - v*zw <= WALLH:             # a wall, below its top
                foot = CAM - v*zw < 1.2*zw/FOCAL      # the bottom pixel or so: a black line along the foot
                img[y][x] = 1 if zw > ZDET or foot else int(((zw + shift)/STRIP) % 2 >= 1)
    return img.tolist()
