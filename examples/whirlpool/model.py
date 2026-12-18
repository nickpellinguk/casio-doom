"""Whirlpool: an animated swirling background for the fx-7000G's 96 x 64 screen, as a Python model.

Every pixel has a fixed phase from its angle and log-radius (logarithmic spiral arms). Adding a phase
offset each frame turns the arms, and a turning log spiral looks like water drawn inward. The arms twist
harder near the centre. Shade comes from a cosine of the phase, darker toward the middle (the
throat), dithered with a 4 x 4 Bayer matrix. The offset moves one full arm spacing over NF frames, so the
loop is seamless.

    python3 examples/whirlpool/model.py      # writes whirlpool.gif
"""
import os
import numpy as np

W, H = 96, 64
CX, CY = 47.5, 31.5
ARMS, TWIST, NF = 3, 5.0, 16
HERE = os.path.dirname(os.path.abspath(__file__))
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16

y, x = np.mgrid[0:H, 0:W]
dx, dy = x - CX, (y - CY) * 1.15
r = np.hypot(dx, dy) + 1e-6
ang = np.arctan2(dy, dx)
# phase in 0..1: arms around, plus a log spiral; extra twist close in
PHASE = (ARMS * ang / (2 * np.pi) + TWIST * np.log(r / 40) / (2 * np.pi) + 6 / (r + 6)) % 1
DEPTH = np.clip((r - 3) / 26, 0, 1) ** 0.7          # 0 at the throat, 1 outside
THR = np.tile(BAYER, (H // 4, W // 4))


def frame(t):
    """Frame t of NF: 0/1 array, 1 = black."""
    p = (PHASE + t / NF) % 1
    light = (0.5 + 0.45 * np.cos(2 * np.pi * p)) * DEPTH + 0.04
    return (light < THR).astype(np.uint8)


def save_gif(path, scale=3, ms=125):
    from PIL import Image
    ims = []
    for t in range(NF):
        a = np.where(frame(t), 40, 200).astype(np.uint8)
        ims.append(Image.fromarray(np.pad(a, 2, constant_values=200).repeat(scale, 0).repeat(scale, 1)))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)


if __name__ == "__main__":
    save_gif(os.path.join(HERE, "whirlpool.gif"))
