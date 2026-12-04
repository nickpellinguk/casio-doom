"""The land background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black), ray-cast.

White sky down to a horizon three-quarters of the way up the screen; below it black land: a diagonal
lattice of humps, h = AMP cos(2 pi x/P) cos(2 pi z/P), whose peaks sit on a checkerboard. Its shape
shows only through thin white lines running diagonally from peak to peak (x +- z = multiples of P),
draped over the humps. The land moves P/4 a frame, so 4 frames loop; beyond ZDET it is plain black.
Left-right symmetric about the centre.
"""
import numpy as np

HORIZON, FOCAL = 16, 56           # horizon row; pixels per unit at depth 1
CAM = 1.3                         # camera height above the mean ground
P = 2.2                           # lattice period
AMP = 0.35                        # hump height
ZDET = 10                         # lines drawn out to here; black beyond
ZFAR = 40


def ground(x, z):
    return AMP*np.cos(2*np.pi*x/P)*np.cos(2*np.pi*z/P)


def frame(f, W=160):
    img = np.zeros((64, W), dtype=int)            # white sky
    img[HORIZON:] = 1
    shift = P*f/4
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
            if zs[i] > ZDET: img[y, x] = 1; continue
            w = max(0.045, 0.55*zs[i]/FOCAL)              # line half-width: about a pixel
            d1 = abs((xw - zw + P/2) % P - P/2)/np.sqrt(2)
            d2 = abs((xw + zw + P/2) % P - P/2)/np.sqrt(2)
            img[y, x] = 0 if min(d1, d2) < w else 1
    return img.tolist()
