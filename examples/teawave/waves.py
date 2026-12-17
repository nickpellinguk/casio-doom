"""The waves on their own: alternating black / white rings moving outwards, crossed by 16 curved
lines radiating from the centre (each a sine wave in angle against radius); crossing a line inverts
the colour. Drawn on the rippling surface in three-quarters perspective, far water hazed out.
"""
import math, os
import numpy as np
from PIL import Image
import model as M
from model import W, H, BAYER

SPOKES = 16
WIG, WIGLAM = 0.16, 3.0          # the lines' sideways swing (radians) and their wavelength along the radius
NF = 48                          # two wave periods
M.LOOK = np.array([0.0, 0.0, 0.0])       # aim at the centre of the rings
M.HAZE0, M.HAZE1 = 18.0, 28.0


def hit(t):
    """Per pixel: the water point (x, z) the ray hits, and the ray distance."""
    pos, right, up, fwd = M.cam()
    jj, ii = np.mgrid[0:H, 0:W] + 0.5
    d = fwd[None, None] * M.FOC + right[None, None] * (ii - W / 2)[..., None] - up[None, None] * (jj - H / 2)[..., None]
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    s = (0 - pos[1]) / d[..., 1]
    for _ in range(6):
        p = pos + d * s[..., None]
        s = s + (M.wave(p[..., 0], p[..., 2], t) - p[..., 1]) / d[..., 1] * 0.8
    p = pos + d * s[..., None]
    return p[..., 0], p[..., 2], s


def frame(t):
    x, z, s = hit(t)
    r, th = np.hypot(x, z), np.arctan2(z, x)
    ring = np.floor(r / M.LAM - t / M.PER).astype(int) & 1
    wig = th + WIG * np.sin(2 * np.pi * (r / WIGLAM - t / M.PER))      # the lines wriggle outwards with the waves
    sector = np.floor(wig * SPOKES / (2 * np.pi)).astype(int) & 1
    img = (ring ^ sector).astype(np.uint8)
    haze = np.clip((s - M.HAZE0) / (M.HAZE1 - M.HAZE0), 0, 1)
    b = BAYER[np.arange(H)[:, None] % 4, np.arange(W)[None] % 4]
    img = np.where(haze > b, 1, img)                                    # far water fades to light
    return img


if __name__ == "__main__":
    fs = [frame(t) for t in range(NF)]
    big = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fs]
    big[0].save(os.path.join(M.HERE, "waves.gif"), save_all=True, append_images=big[1:], duration=80, loop=0)
    big[0].save(os.path.join(M.HERE, "waves.png"))
