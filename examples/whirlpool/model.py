"""Whirlpool: a three-quarters view of water spiralling down a funnel, for the fx-7000G's 96 x 64 screen.

Same camera as the teawave demo (30 degrees up, looking at the centre). The surface is flat far out and
dips into a funnel, y = -DEPTH * R^2 / (r^2 + R^2), so the far inner wall faces the camera and the near
wall is hidden behind the rim. On it is a checkerboard laid along a spiral (NU squares around,
smaller toward the throat) whose squares slide down their spiral lanes, so each turns and sinks together; the throat itself is black, and the water far away fades to plain light.
Each frame moves every square 2/NF of a square along its lane, so NF frames loop seamlessly.

    python3 examples/whirlpool/model.py      # writes whirlpool.gif
"""
import math, os
import numpy as np

W, H = 96, 64
HERE = os.path.dirname(os.path.abspath(__file__))
ELEV, DIST, FOC = 32.0, 15.0, 95.0
LOOK = np.array([0.0, -1.2, 0.0])
DEPTH, R = 4.5, 1.6                    # funnel depth and width
NU, NV, SWIRL, NF = 16, 1.1, 2.2, 16   # squares around, squares per unit of radius^0.75, spiral lean, frames
THROAT = 3.6                           # deeper than this is the black throat
FAR = 24.0                             # beyond this ray distance the water is plain light


def cam():
    e = math.radians(ELEV)
    fwd = -np.array([0, math.sin(e), math.cos(e)])
    right = np.array([1.0, 0, 0]); up = np.cross(right, fwd)
    return LOOK - fwd * DIST, right, up, fwd


def surf(x, z):
    return -DEPTH * R * R / (x * x + z * z + R * R)


def hit():
    """Per pixel: the surface point the ray first meets, and the ray distance (march, then bisect)."""
    pos, right, up, fwd = cam()
    jj, ii = np.mgrid[0:H, 0:W] + 0.5
    d = fwd * FOC + right * (ii - W / 2)[..., None] - up * (jj - H / 2)[..., None]
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    lo = np.zeros((H, W)); hi = np.full((H, W), np.inf)
    for s in np.arange(0.05, 60, 0.05):
        p = pos + d * s
        below = (p[..., 1] < surf(p[..., 0], p[..., 2])) & np.isinf(hi)
        hi[below] = s
        lo[np.isinf(hi)] = s
    hi[np.isinf(hi)] = 60
    for _ in range(12):
        m = (lo + hi) / 2; p = pos + d * m[..., None]
        b = p[..., 1] < surf(p[..., 0], p[..., 2])
        hi = np.where(b, m, hi); lo = np.where(b, lo, m)
    p = pos + d * hi[..., None]
    return p[..., 0], p[..., 1], p[..., 2], hi


X, Y, Z, S = hit()
RR = np.hypot(X, Z); TH = np.arctan2(Z, X)
LR = (RR + 0.5) ** 0.75                     # gentler than log: outer squares stay small
U = NU * TH / (2 * np.pi) + SWIRL * LR     # which spiral lane: constant along a flow line, fixed in time
V = NV * LR                                # how far along the lane


def frame(t):
    """Frame t of NF: 0/1 array, 1 = light."""
    f = 2 * t / NF                 # squares slide down their lanes, two squares per loop
    img = ((np.floor(U).astype(int) + np.floor(V + f).astype(int)) & 1).astype(np.uint8)
    img[Y < -THROAT] = 0
    img[S > FAR] = 1
    return img


def save_gif(path, scale=4, ms=125):
    from PIL import Image
    ims = [Image.fromarray(np.where(frame(t), 215, 35).astype(np.uint8)).resize((W * scale, H * scale), Image.NEAREST)
           for t in range(NF)]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)
    ims[0].save(os.path.join(HERE, "whirlpool.png"))


if __name__ == "__main__":
    save_gif(os.path.join(HERE, "whirlpool.gif"))
