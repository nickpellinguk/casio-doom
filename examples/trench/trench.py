"""Twisting trench run: the model.

The trench is a string of U-shaped cross-section rings at fixed depths ahead of the camera. Per
frame, each ring gets one 2D transform: roll, perspective scale (constant per depth slot) and an
offset (the path's bend relative to the camera). Panels between rings are filled Elite-style: each
polygon edge toggles one pixel per column, then every column is XOR-filled top to bottom. Ring
outlines are drawn over the top.
"""
import math, sys
import numpy as np

W, H = 96, 64
CX, CY, FOCAL = 48, 30, 40
NR = 14                     # rings in view
DZ = 1.5                    # ring spacing
SPEED = DZ/4                # 4 frames a ring: the depth slots repeat every 4 frames
TW, TD, TS = 2.2, 1.4, 40.0  # trench half-width, depth below eye, how far the surface runs out
EYE = 0.0
U = [(-TS, 1.6), (-TW, 1.6), (-TW, -TD), (TW, -TD), (TW, 1.6), (TS, 1.6)]   # cross-section, camera-relative


def path(s):
    """The trench's centre line and roll at distance s: gentle S-bends, dips, and a slow twist."""
    x = 2.2*math.sin(s*0.09) + 0.8*math.sin(s*0.23 + 1)
    y = 0.9*math.sin(s*0.07 + 2)
    r = 0.9*math.sin(s*0.05) + 0.35*math.sin(s*0.13 + 0.5)
    return x, y, r


def ring_xf(s0, z):
    """The 2D transform for the ring at depth z, camera at s0: (cos, sin, scale, ox, oy) in screen units."""
    h = 0.05
    x0, y0, r0 = path(s0); x1, y1, _ = path(s0 + h)
    dx0, dy0 = (x1 - x0)/h, (y1 - y0)/h                       # camera looks along the path's tangent
    xs, ys, rs = path(s0 + z)
    ox, oy = xs - x0 - dx0*z, ys - y0 - dy0*z
    a = rs - r0*0.8                                            # the camera half follows the roll
    k = FOCAL/z
    c, sn = math.cos(a), math.sin(a)
    # camera roll also turns the offset
    ar = -r0*0.8
    ox, oy = ox*math.cos(ar) - oy*math.sin(ar), ox*math.sin(ar) + oy*math.cos(ar)
    return c, sn, k, k*ox, k*oy


def project(xf, p):
    c, s, k, ox, oy = xf
    x, y = p
    return CX + k*(c*x - s*y) + ox, CY - (k*(s*x + c*y) + oy)


def toggle_edge(T, a, b):
    """Elite-style: one toggled pixel per column the edge spans (half-open), clamped to the top row."""
    (x0, y0), (x1, y1) = a, b
    if x0 == x1: return
    if x0 > x1: x0, y0, x1, y1 = x1, y1, x0, y0
    for x in range(max(0, math.ceil(x0 - 0.5)), min(W, math.ceil(x1 - 0.5))):
        y = y0 + (x + 0.5 - x0)*(y1 - y0)/(x1 - x0)
        yi = max(0, math.ceil(y - 0.5))
        if yi < H: T[yi, x] ^= 1


def line(img, a, b):
    (x0, y0), (x1, y1) = a, b
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    for t in np.linspace(0, 1, n + 1):
        x, y = int(round(x0 + (x1 - x0)*t - 0.5)), int(round(y0 + (y1 - y0)*t - 0.5))
        if 0 <= x < W and 0 <= y < H: img[y, x] = 1


def frame(n):
    s0 = n*SPEED
    ph = s0 % DZ
    zs = [DZ*(i + 1) - ph for i in range(NR)]                   # nearest first
    zs = [0.3] + [z for z in zs if z > 0.3]                    # a ring at the camera closes the nearest segment
    P = [[project(ring_xf(s0, z), p) for p in U] for z in zs]
    T = np.zeros((H, W), np.uint8)
    # panels between ring i and i+1: alternate segments filled (by absolute ring index)
    base = int(s0 // DZ)
    for i in range(len(P) - 1):
        par = base + i - (1 if zs[1] - zs[0] < DZ else 0)
        A, B = P[i], P[i + 1]
        for j in (1, 2, 3):                                     # left wall, floor, right wall
            if (j == 2) == bool(par % 2): continue
            q = [A[j], A[j + 1], B[j + 1], B[j]]
            for e in range(4): toggle_edge(T, q[e], q[(e + 1) % 4])
    img = np.bitwise_xor.accumulate(T, axis=0) ^ 1                # space is black
    out = img.copy()
    for z, R in zip(zs[1:], P[1:]):                             # ring outlines (walls and floor), XORed
        if z > 9: continue                                      # so they show on both; far ones would clutter
        L = np.zeros((H, W), np.uint8)
        for j in (1, 2, 3): line(L, R[j], R[j + 1])
        out ^= L
    return out


if __name__ == "__main__":
    from PIL import Image
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    imgs = [frame(n) for n in range(N)]
    out = sys.argv[1] if len(sys.argv) > 1 else "trench-model.gif"
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST) for f in imgs]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=100, loop=0)
    cols = 8
    sheet = Image.new("L", (cols*100, ((N + cols - 1)//cols)*68), 128)
    for i, f in enumerate(imgs): sheet.paste(Image.fromarray(np.where(f, 40, 200).astype(np.uint8)), ((i % cols)*100, (i//cols)*68))
    sheet.save(out.replace(".gif", ".png"))
