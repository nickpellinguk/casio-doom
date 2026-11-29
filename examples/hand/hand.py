"""Metaball hand test renderer, crisp two-tone.

The hand is a palm of four big balls plus fingers and a thumb, each a short
chain of smaller balls laid along a line. The field at a point is a sum of
smooth bumps, one per ball; the hand is where it's over a threshold, so the balls melt into
one smooth shape. It's drawn in 2D (one field sum per pixel, no marching),
with toon lighting from the field's slope: a surface normal of
(-df/dx, -df/dy, C) lit from the upper left, white if lit, black if not,
plus a black outline. Background white.
"""
import math
from PIL import Image, ImageDraw

def balls():
    b = [(40, 22, 7), (52, 22, 7), (41, 31, 7), (52, 31, 7)]          # palm
    # fingers: base x, base y, angle (deg from vertical), length
    for bx, by, ang, L in ((37, 37, 18, 17), (45, 39, 5, 19), (52, 38, -8, 18), (58, 35, -24, 14)):
        a = math.radians(ang)
        for k in range(5):                                             # five overlapping balls
            s = 2 + L * k / 4
            b.append((bx - s * math.sin(a), by + s * math.cos(a), 3 - .2 * k))
    for k in range(4):                                                 # thumb
        s = 4 + 4.5 * k
        b.append((34 - s * .8, 22 + s * .6, 4 - .25 * k))
    # scale the hand up about its middle to fill the screen
    return [(47 + 1.3 * (x - 46), 30 + 1.3 * (y - 36), 1.3 * r) for x, y, r in b]

K = 2.2   # a ball's reach, in radii

def field(x, y, bs):
    """Sum of compact bumps (1 - d^2/R^2)^2, R = K r, and its gradient."""
    f = gx = gy = 0
    for bx, by, r in bs:
        dx, dy = x - bx, y - by; R2 = (K * r) ** 2; q = 1 - (dx * dx + dy * dy) / R2
        if q <= 0: continue
        f += q * q; gx += -4 * q * dx / R2; gy += -4 * q * dy / R2
    return f, gx, gy

TH = .6   # the surface: field = TH

def render(w=95, h=63, scale=1, C=.25, LX=-1, LY=1, LZ=1.2, LIT=.55, OUT=.3):
    bs = balls(); img = Image.new('L', (w, h), 255); px = img.load()
    ln = math.sqrt(LX * LX + LY * LY + LZ * LZ)
    for i in range(w):
        for j in range(h):
            x, y = (i + .5) / scale, (h - j - .5) / scale
            f, gx, gy = field(x, y, bs)
            if f < TH: continue
            if f < TH + OUT: px[i, j] = 0; continue                   # outline
            nx, ny, nz = -gx, -gy, C
            n = math.sqrt(nx * nx + ny * ny + nz * nz)
            px[i, j] = 255 if (nx * LX + ny * LY + nz * LZ) / n / ln > LIT else 0
    return img

if __name__ == '__main__':
    render(570, 378, 6).save('hand.png')
    render().resize((380, 252), Image.NEAREST).save('hand-casio.png')
