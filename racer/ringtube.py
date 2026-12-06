#!/usr/bin/env python3
"""Ring-world tube: the 3D Wars trench (examples/vortex/trench.py) closed into a full pipe.

A round pipe of radius R whose axis climbs as CURVE z^2, so its far end rises up the screen (the
inside of a ring world). The whole wall, all the way round, is lined with the trench's recessed tech
panels (SECTOR degrees around by PANEL along), moving a quarter of a panel a frame: 4 frames loop, so
forward motion is free. Rolling the craft turns the panels around the axis (ROLL degrees a step); the
far end, where the panels are too fine, is black. 1 = black, as trench.py."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples", "vortex"))
import trench as T

HORIZON, FOCAL = 36, 50          # row straight ahead; pixels per unit at depth 1
R, AXIS, CURVE = 1.0, 0.55, 0.06  # the pipe; its axis above the camera (flying low); how fast it climbs
PANEL, ZDET, SECTOR = 1.4, 14, 30


def axis(z): return AXIS + CURVE * z * z


def frame(f, roll=0.0, W=96, H=64):
    """Frame f (0..3, a quarter panel each), rolled by `roll` degrees; rows of 0/1."""
    cx = W / 2
    img = np.ones((H, W), dtype=int)
    zs = np.concatenate([np.arange(0.02, 8, 0.002), np.arange(8, 60, 0.03)])
    yc = axis(zs)
    for y in range(H):
        v = (HORIZON - y - 0.5) / FOCAL
        for x in range(W):
            u = (x - cx + 0.5) / FOCAL
            X, Y = u * zs, v * zs
            out = X * X + (Y - yc) ** 2 >= R * R            # the ray leaves the pipe: it hits the wall
            hit = np.nonzero(out)[0]
            if len(hit) == 0: continue                      # (black: down the pipe)
            i = hit[0]; z = zs[i]
            if z > ZDET: continue                           # too far for panels: black
            ang = np.degrees(np.arctan2(X[i], yc[i] - Y[i])) + roll     # around the pipe, 0 at the bottom
            q = (ang + 180 + SECTOR / 2) / SECTOR
            col, b = int(q), q % 1
            a = ((z + PANEL * f / 4) / PANEL) % 1
            img[y, x] = T.panel(a, b, col, x + y, z)
    return img.tolist()


def to_image(px, scale=3):
    from PIL import Image
    h, w = len(px), len(px[0])
    im = Image.new("L", (w, h), 255)
    for y in range(h):
        for x in range(w):
            if px[y][x]: im.putpixel((x, y), 0)
    return im.resize((w * scale, h * scale), Image.NEAREST)


def demo(out=os.path.join(HERE, "ringtube-model.gif")):
    """Fly forward (the 4-frame loop), then roll a quarter turn each way and back."""
    rolls = [0] * 16 + [12 * k for k in range(1, 5) for _ in range(2)] + [48] * 8 + \
            [48 - 12 * k for k in range(1, 9) for _ in range(2)] + [-48] * 8 + [-48 + 12 * k for k in range(1, 5) for _ in range(2)] + [0] * 8
    cache, frames = {}, []
    for i, r in enumerate(rolls):
        key = (i % 4, r)
        if key not in cache: cache[key] = to_image(frame(*key)).convert("P")
        frames.append(cache[key])
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=False)
    print(f"{len(frames)} frames ({len(cache)} rendered) -> {out}")


if __name__ == "__main__":
    demo()
