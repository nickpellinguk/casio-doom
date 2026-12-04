"""The land background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

White sky down to a horizon three-quarters of the way up the screen; below it black rolling land
whose shape shows only through white circular spots laid on the ground in a grid, each row of spots
threaded on a thin line that follows the undulations. The land undulates
across the direction of travel: ridges and valleys run along the track, the ship flying down a valley.
The spots move a quarter spacing a frame, so 4 frames loop. Left-right symmetric about the centre.
"""
import numpy as np

HORIZON, FOCAL = 16, 56           # horizon row; pixels per unit at depth 1
CAM = 1.3                         # camera height above the mean ground
D = 1.1                           # spot spacing
RS = 0.19                         # spot radius
AMP = 0.55                        # hill height
PX = 2*D                          # ridge spacing across the track
ZFAR = 40


def ground(x, z):
    return -AMP*np.cos(2*np.pi*x/PX)                     # ridges running along the track; a valley under the camera


def frame(f, W=160):
    img = np.zeros((64, W), dtype=int)            # white sky
    img[HORIZON:] = 1
    shift = D*f/4
    zs = np.concatenate([np.arange(0.4, 10, 0.01), np.arange(10, ZFAR, 0.04)])
    cx = W/2
    for y in range(HORIZON - 4, 64):
        v = (HORIZON - y - 0.5)/FOCAL
        for x in range(W):
            u = (x - cx + 0.5)/FOCAL
            X, Y = u*zs, CAM + v*zs                       # the ray; the mean ground is at height 0
            hit = np.nonzero(Y <= ground(X, zs + shift))[0]
            if len(hit) == 0:
                img[y, x] = 0 if y < HORIZON + 1 else 1   # sky, or too far: black land
                continue
            i = hit[0]; zw = zs[i] + shift; xw = X[i]
            if zs[i] > 16: img[y, x] = 1; continue        # spots too fine to draw
            gx, gz = xw - D*np.round(xw/D), zw - D*np.round(zw/D)
            line = abs(gz) < max(0.02, 0.3*zs[i]/FOCAL)      # a thin line across, through each row of spots
            img[y, x] = 0 if gx*gx + gz*gz < RS*RS or line else 1
    return img.tolist()
