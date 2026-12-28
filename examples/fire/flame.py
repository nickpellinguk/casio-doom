"""Procedural flame for recording: a flame-shaped heat profile (hot at the bottom centre, falling off
upward and outward) eaten into by turbulent noise that rises faster than the flame and is warped
sideways by a second noise, which carves pointed tongues and lets pieces tear off the tips.
The noise tiles in time, so the recording loops seamlessly after NF frames.
Drawn as clean 1-bit shapes: paper, black flame, a white hot core near the base.

    python3 examples/fire/flame.py      # writes flame.gif and flame.npy (NF frames, True = light)
"""
import os
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS, NF = 96, 64, 12, 48            # NF frames = a 4 s loop
S = 4                                      # rendered at 4x, area-scaled down
EDGE, CORE = 0.5, float(os.environ.get("CORE", 1.15))
TY, TX, AMP = (float(os.environ.get(k, d)) for k, d in [("TY", 3), ("TX", 14), ("AMP", 2.2)]); TY, TX = int(TY), int(TX)
rng = np.random.default_rng(11)

def tile_noise(h, w, cells_y, cells_x):
    """Smooth noise that tiles in both directions (bicubic over a wrapped random grid)."""
    g = rng.random((cells_y, cells_x)).astype(np.float32)
    g = np.pad(g, 3, mode="wrap")
    big = cv2.resize(g, ((cells_x + 6) * w // cells_x, (cells_y + 6) * h // cells_y), interpolation=cv2.INTER_CUBIC)
    oy, ox = 3 * h // cells_y, 3 * w // cells_x
    return big[oy:oy + h, ox:ox + w]

def fbm(h, w, base, octaves=4):
    n = np.zeros((h, w), np.float32); a, tot = 1.0, 0.0
    for o in range(octaves):
        n += a * tile_noise(h, w, base[0] << o, base[1] << o); tot += a; a *= 0.5
    return n / tot

GW, GH = W * S, H * S
TH = GH * 2                                   # noise texture height: it scrolls up through 2 screens per loop
TURB = fbm(TH, GW, (TY, TX))
WARP = fbm(TH, GW, (3, 4), 3)
yy, xx = np.mgrid[0:GH, 0:GW].astype(np.float32)
u = (xx - GW / 2) / (GW / 2)                  # -1..1 across
v = 1 - yy / GH                               # 0 at the bottom, 1 at the top

def heat(f):
    s = f / NF                                # 0..1 through the loop
    ty = (yy + s * TH) % TH                   # the turbulence rises
    wx = (WARP[((yy + s * TH * 0.5) % TH).astype(int), xx.astype(int)] - 0.5) * GW * 0.18
    n = cv2.remap(TURB, (xx + wx) % GW, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    width = 0.62 * (1 - v) ** 0.8 + 0.04           # the flame narrows upward
    shape = (1 - (u / width) ** 2) * (1.25 - 1.1 * v)
    return shape + AMP * (n - 0.5) * (0.4 + v)     # turbulence matters more near the tip

def draw(t):
    t = cv2.resize(t, (W, H), interpolation=cv2.INTER_AREA)
    flame = t > EDGE
    core = t > CORE
    return ~flame | core                          # True = light pixel

def save_gif(frames, path):
    ims = [Image.fromarray(np.where(f, 200, 40).astype(np.uint8)).resize((W * 4, H * 4), Image.NEAREST) for f in frames]
    tc = [round(i * 100 / FPS) for i in range(len(ims) + 1)]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=[10 * (b - a) for a, b in zip(tc, tc[1:])], loop=0)

if __name__ == "__main__":
    frames = [draw(heat(f)) for f in range(NF)]
    np.save(os.path.join(HERE, "flame.npy"), np.array(frames))
    save_gif(frames * 3, os.path.join(HERE, "flame.gif")); print(NF, "frames")
