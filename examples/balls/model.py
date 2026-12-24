"""Bouncing balls: one size, five brightnesses, each bouncing like Amiga Boing while drifting left and right.

Every ball is the same lit sphere, ordered-dithered at its own brightness, with a black rim. The dither is fixed
to the ball, so a ball keeps its pattern as it moves (on the calculator: a pre-drawn sprite per brightness).
Each ball has a shadow, one dotted row on the floor, that shrinks as the ball rises. The loop is LOOP frames long: every
bounce and every crossing divides it, so it repeats seamlessly.

    python3 examples/balls/model.py [balls.gif]
"""
import os, sys
import numpy as np
from PIL import Image

W, H = 96, 64
R = 7                                   # ball radius (px)
FLOOR = 60                              # floor line row; a resting ball's bottom sits on it
LOOP = 240                              # frames in the loop
FPS = 20
HERE = os.path.dirname(os.path.abspath(__file__))

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32

#        brightness, crossings a loop, bounces a loop, phases (x, y)
BALLS = [(0.10, 2, 8, 0.00, 0.00),
         (0.30, 3, 10, 0.40, 0.30),
         (0.50, 4, 12, 0.15, 0.55),
         (0.70, 5, 6, 0.70, 0.20),
         (0.90, 6, 15, 0.55, 0.75)]
HEIGHTS = [40, 30, 26, 44, 20]          # bounce heights (px)


def sprite(bright, r=R):
    """(ink, mask) for a ball, 2r+1 square: Lambert plus a highlight, lit from the upper left, dithered."""
    n = 2 * r + 1
    y, x = (np.mgrid[0:n, 0:n] - r) / (r + 0.5)
    d2 = x * x + y * y
    inside = d2 <= 1
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    l = np.array([-0.5, -0.6, 0.62]); l /= np.linalg.norm(l)
    lam = np.clip(x * l[0] + y * l[1] + z * l[2], 0, 1)
    spec = np.clip(x * l[0] + y * l[1] + z * l[2], 0, 1) ** 24
    g = np.clip(bright * (0.25 + 0.95 * lam) + 0.6 * spec, 0, 1)
    ink = g < np.tile(BAYER, (n // 4 + 1, n // 4 + 1))[:n, :n]
    rim = inside & (d2 > ((r - 0.9) / (r + 0.5)) ** 2)
    return (ink | rim) & inside, inside


SPRITES = [sprite(b) for b, *_ in BALLS]


def tri(t, period):
    p = (t / period) % 1
    return 1 - abs(2 * p - 1)


def place(i, t):
    """Ball i's top-left corner at frame t."""
    _, cross, bounce, px, py = BALLS[i]
    x = round(tri(t / LOOP * cross + px, 1) * (W - 2 * R - 1))
    p = (t / LOOP * bounce + py) % 1
    h = HEIGHTS[i] * (1 - (2 * p - 1) ** 2)
    y = round(FLOOR - 2 * R - 1 - h)
    return x, y, h


def shadow_w(h):
    return max(2, round(R * (1 - h / 60)))


ORDER = sorted(range(len(BALLS)), key=lambda i: BALLS[i][0])     # dark balls behind, bright in front


def frame_bg():
    img = np.zeros((H, W), bool)
    img[FLOOR + 1] = True                                    # the floor: a line, then a checker below
    img[FLOOR + 2:] = (np.indices((H - FLOOR - 2, W)).sum(0) % 2 == 0)
    return img


def frame(t):
    img = frame_bg()
    for i in range(len(BALLS)):                              # shadows first
        x, y, h = place(i, t)
        w = shadow_w(h)
        cx = x + R
        img[FLOOR, cx - w:cx + w + 1:2] = True                  # one dotted row on the floor
    for i in ORDER:
        x, y, _ = place(i, t)
        ink, m = SPRITES[i]
        n = ink.shape[0]
        ys, xs = slice(max(0, y), min(H, y + n)), slice(max(0, x), min(W, x + n))
        sub = (slice(ys.start - y, ys.stop - y), slice(xs.start - x, xs.stop - x))
        img[ys, xs] = np.where(m[sub], ink[sub], img[ys, xs])
    return img


def gif(frames, path, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "balls.gif")
    gif([frame(t) for t in range(LOOP)], out)
    print(f"wrote {out}: {LOOP} frames at {FPS} fps")
