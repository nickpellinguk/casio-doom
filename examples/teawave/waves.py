"""The waves on their own: alternating black / white rings moving outwards on a rippling surface,
in three-quarters perspective, with 16 single-pixel lines running straight out from the centre along
the surface, so they rise and fall with the waves. A line inverts the colour under it.
"""
import math, os
import numpy as np
from PIL import Image
import model as M
from model import W, H, BAYER

SPOKES = 16
M.AMP = 0.45                     # taller waves, so the lines visibly ride them
M.LAM, M.PER = 1.8, 18                   # rings 25% closer than model.py's, moving at the same speed
NF = 2 * M.PER                           # two wave periods; the second is the first inverted (see below)
M.LOOK = np.array([0.0, 0.0, 0.0])       # aim at the centre of the rings
GATE = 40.0                              # beyond this ray distance the water is plain light: no dithering


def hit(t):
    """Per pixel: the water point (x, z) the ray hits, and the ray distance."""
    pos, right, up, fwd = M.cam()
    jj, ii = np.mgrid[0:H, 0:W] + 0.5
    d = fwd[None, None] * M.FOC + right[None, None] * (ii - W / 2)[..., None] - up[None, None] * (jj - H / 2)[..., None]
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    s = (0 - pos[1]) / d[..., 1]
    for _ in range(12):
        p = pos + d * s[..., None]
        s = s + (M.wave(p[..., 0], p[..., 2], t) - p[..., 1]) / d[..., 1] * 0.8
    p = pos + d * s[..., None]
    return p[..., 0], p[..., 2], s


def spokes(t, s_hit):
    """1 where a spoke covers the pixel: each spoke sampled finely along the surface and projected;
    a sample hidden behind a nearer crest (farther than the water the ray meets) is left out."""
    pos, right, up, fwd = M.cam()
    m = np.zeros((H, W), np.uint8)
    r = np.linspace(0, 40, 4000)
    for k in range(SPOKES):
        a = 2 * np.pi * (k + 0.5) / SPOKES                         # half a step round: none on the centre line
        x, z = r * np.cos(a), r * np.sin(a)
        P = np.stack([x, M.wave(x, z, t), z], 1)
        rel = P - pos; dz = rel @ fwd
        px = W / 2 + M.FOC * (rel @ right) / dz; py = H / 2 - M.FOC * (rel @ up) / dz
        dist = np.linalg.norm(rel, axis=1)
        ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        ix, iy, dist = ix[ok], iy[ok], dist[ok]
        vis = dist <= s_hit[iy, ix] + 0.3
        m[iy[vis], ix[vis]] = 1
    return m


def frame(t):
    x, z, s = hit(t)
    r, th = np.hypot(x, z), np.arctan2(z, x)
    ring = np.floor(r / M.LAM - t / M.PER).astype(int) & 1
    img = ring.astype(np.uint8) ^ spokes(t, s)
    img[s > GATE] = 1
    return img


def frame_sym(t):
    """The left half, mirrored: only W/2 columns need storing."""
    img = frame(t); L = img[:, :W // 2]
    return np.concatenate([L, L[:, ::-1]], 1)


if __name__ == "__main__":
    raw = [frame(t) for t in range(NF)]
    print("pixels unlike their mirror image before mirroring:", sum(int((f != f[:, ::-1]).sum()) for f in raw) // 2, "in", NF, "frames")
    fs = [frame_sym(t) for t in range(NF)]
    # one period on, the surface is back where it was but every ring has moved on one band, so each
    # pixel's ring colour flips; the lines are unchanged and invert what is under them either way.
    # So only M.PER frames (half width) need storing: the next M.PER are the same, inverted.
    inv = sum(int((fs[t + M.PER] != 1 - fs[t]).sum()) for t in range(M.PER))
    print(f"second half of the loop vs the first inverted: {inv} pixels differ; frames to store: {M.PER}")
    big = [Image.fromarray(np.where(f, 215, 35).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in fs]
    big[0].save(os.path.join(M.HERE, "waves.gif"), save_all=True, append_images=big[1:], duration=80, loop=0)
    big[0].save(os.path.join(M.HERE, "waves.png"))
