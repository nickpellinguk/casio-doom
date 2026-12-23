"""Mondo Casio: checkerboard bongos, side view, with a ball that drops in from the left, lands on the first drum,
bounces onto the second and flies off to the right (Python model).

The drums are static: two tapered bodies joined by a block, each with a checkerboard whose columns follow the
curve of the body (narrower towards its edges, so it reads as round), a black rim top and bottom and an
elliptical white head. The ball is live, in whole numbers: position and velocity in 1/16 px, gravity G a frame.
Each hop's launch velocity comes from where it has to land and how many frames it takes; at a landing the ball
squashes for a frame and that drum's head dips a pixel for two.
usage: python3 examples/mondo/bongo.py [out.gif]"""
import math, os, sys, numpy as np
from PIL import Image

W, H = 96, 64
FPS = 12
G = 12                                     # gravity, 1/16 px per frame per frame
BALL_R = 3
#            centre x, head y, bottom y, top half-width, bottom half-width, checker columns, checker rows
DRUMS = [(33, 31, 60, 14, 10, 8, 5), (63, 34, 60, 10, 8, 6, 5)]
HEAD_RY = 3
# the hops: (start x, start y, end x, end y, frames); ball centre, px
HOPS = [(-6, 30, DRUMS[0][0], DRUMS[0][1] - BALL_R, 16),
        (DRUMS[0][0], DRUMS[0][1] - BALL_R, DRUMS[1][0], DRUMS[1][1] - BALL_R, 14),
        (DRUMS[1][0], DRUMS[1][1] - BALL_R, 104, 56, 14)]
PAUSE = 10                                 # empty frames after the ball leaves


def drums(dip=(0, 0)):
    """1 = ink. dip: how far each head is pushed down."""
    img = np.zeros((H, W), np.uint8)
    Y, X = np.mgrid[:H, :W]
    (ax, _, _, aw, _, _, _), (bx, _, _, bw, _, _, _) = DRUMS
    img[42:47, ax + aw - 2:bx - bw + 2] = 1                            # the block joining them
    for (cx, top, bot, wt, wb, ncol, nrow), d in zip(DRUMS, dip):
        for y in range(top, bot + 1):
            w = wt + (wb - wt) * (y - top) / (bot - top)
            for x in range(int(cx - w), int(cx + w) + 1):
                u = max(-1.0, min(1.0, (x - cx) / w))
                col = int((math.asin(u) / math.pi + 0.5) * ncol)        # the column round the drum
                row = (y - top) * nrow // (bot - top + 1)
                img[y, x] = (col + row) & 1
            img[y, int(cx - w)] = img[y, int(cx + w)] = 1             # the sides
        img[top:top + 2, cx - wt:cx + wt + 1] = 1                      # the rims
        img[bot - 1:bot + 1, cx - wb:cx + wb + 1] = 1
        e = ((X - cx) / (wt + 0.5)) ** 2 + ((Y - top - d) / (HEAD_RY + 0.5)) ** 2
        img[e <= 1] = 0                                                # the head, white with a black edge
        img[(e <= 1) & (e > 0.55)] = 1
    return img


def ball_path():
    """Per frame: (x, y, squash, which head dips or -1); whole numbers in 1/16 px."""
    out = []
    for i, (x0, y0, x1, y1, n) in enumerate(HOPS):
        x, y = x0 * 16, y0 * 16
        vx = (x1 - x0) * 16 // n
        vy = ((y1 - y0) * 16 - G * n * (n - 1) // 2) // n           # lands on y1 after n frames
        for f in range(n):
            out.append((x, y, 0, -1))
            x += vx; y += vy; vy += G
        if i < 2:                                                      # the landing: snap to the head, squash
            out.append((x1 * 16, y1 * 16, 1, i)); out.append((x1 * 16, y1 * 16, 0, i))
    out += [None] * PAUSE
    return out


def frame(p):
    dip = [0, 0]
    if p is not None and p[3] >= 0: dip[p[3]] = 1
    img = drums(tuple(dip))
    if p is None: return img
    x, y, sq, _ = p
    cx, cy = x >> 4, (y >> 4) + sq + dip[p[3]] if p[3] >= 0 else y >> 4
    ry = BALL_R - sq; rx = BALL_R + sq
    Y, X = np.mgrid[:H, :W]
    m = ((X - cx) / (rx + 0.5)) ** 2 + ((Y - cy) / (ry + 0.5)) ** 2 <= 1
    img[m] = 1
    if 0 <= cy - 1 < H and 0 <= cx - 1 < W and m[cy - 1, cx - 1]: img[cy - 1, cx - 1] = 0   # a highlight
    return img


def gif(frames, path, k=4):
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((W * k, H * k), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=1000 // FPS, loop=0, optimize=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "bongo.gif")
    fr = [frame(p) for p in ball_path()]
    gif(fr, out)
    print(f"wrote {out}: {len(fr)} frames")
