"""The vortex background for game.py: 4 looping frames, W x 64, rows of 0/1 (1 = black).

The original 3D Wars-style ring vortex (vortex.vortex), moderately enhanced. Elliptical rings rush
toward the viewer (depth z = K / r, alternating bands, bunching up toward the centre); eight rays
around the centre push their rings in and out sinusoidally, pulsing over the loop. Enhancements:
the rays are measured from the vertical so the field is truly left-right symmetric (the frames are
stored mirrored); band edges get a one-step dither, so rings look rounded rather than stepped; the
far end is a black throat inside a thin white rim, with a faint glow around it. The rings move half a band a frame, so 4 frames loop.
"""
import numpy as np

CX, CY = 80, 31.5
NR = 8
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5)/16


def frame(f, W=160):
    y, x = np.mgrid[0:64, 0:W].astype(float)
    dx, dy = x - CX + 0.5, (y - CY)*1.3                       # elliptical, wider than tall
    r = np.maximum(np.hypot(dx, dy), 0.5)
    th = np.arctan2(dx, -dy)                                  # from the vertical: symmetric
    ph = 2*np.pi*f/4
    ray = np.cos(NR*th)*np.cos(ph) + 0.5*np.cos(NR*th + np.pi/2*np.sign(dx))*np.sin(ph)
    z = 60/(r*(1 + 0.09*ray))                                 # each ray's rings pushed out / in
    t = (2*z + f/2) % 2                                       # 0..1 white band, 1..2 black band
    edge = np.minimum(np.abs(t - 1), np.minimum(t, 2 - t))    # distance to a band edge, in bands
    soft = 0.5 + np.clip(edge*r/6, 0, 0.5)*np.where(t < 1, 1, -1)   # about a pixel of blend at edges
    b = soft                                                  # brightness: 1 white .. 0 black
    b = np.where(r < 12, np.maximum(b, np.clip(1 - (r - 9)/3, 0, 1)), b)   # glow toward the throat
    b = np.where(np.abs(r - 8.6) < 0.8, 1, b)                 # the white rim
    b = np.where(r < 7.8, 0, b)                               # the black throat
    out = (b < BAYER[y.astype(int) % 4, x.astype(int) % 4]).astype(int)
    return out.tolist()
