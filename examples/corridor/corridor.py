"""Curved corridor test renderer: the inside of a ring-shaped tunnel.

The corridor is the space between two concentric vertical cylinders
(inner radius R1, outer R2), with a floor at y=0 and a ceiling at y=H.
The camera stands on the middle of the corridor looking along it, so it
bends away to the right, like the reference image. Monochrome:
  walls    vertical stripes (by angle around the ring)
  floor    checkerboard (by angle and radius)
  ceiling  circular lines running along the corridor (by radius)
In the horizontal plane a ray's wall hit depends only on the column, so the
calculator can do one circle intersection per column, then cheap per-row work.
"""
import math, sys
from PIL import Image

R1, R2, H = 16.0, 24.0, 6.0      # inner and outer wall radii, ceiling height
EYE = 3.0                        # eye height
STRIPE = 5.0                     # stripe/check width in degrees around the ring
RINGS = 4                        # checks across the floor
CAM_R = 21.0                     # camera radius (a little nearer the outer wall)
CEIL_LINES = 6                   # circular lines across the ceiling
FOV = 70.0                       # horizontal field of view, degrees
YAW = 22.0                       # look this far towards the inner wall, degrees

def render(w, h, ss=1):
    rc = CAM_R
    f = (w / 2) / math.tan(math.radians(FOV / 2))
    img = Image.new('L', (w, h))
    px = img.load()
    for i in range(w):
        for j in range(h):
            acc = 0
            for a in range(ss):
                for b in range(ss):
                    u = (i + (a + .5) / ss - w / 2) / f
                    v = (h / 2 - (j + (b + .5) / ss)) / f
                    # mirror (bend to the right), then turn towards the inner wall
                    c, sn = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
                    acc += shade(rc, -u * c - sn, v, c - u * sn)
            px[i, j] = int(255 * acc / ss / ss)
    return img

def shade(rc, u, v, w=1.0):
    # camera at (rc, 0) looking along +z (tangent); ring centre at origin.
    # ray in plane: x = rc + u t, z = t  (t = forward distance)
    # wall: smallest t>0 with x²+z² = R², for R1 (if it hits) and R2
    A, B = u * u + w * w, 2 * rc * u
    t = None
    for R in (R1, R2):
        d = B * B - 4 * A * (rc * rc - R * R)
        if d >= 0:
            for s in ((-B - math.sqrt(d)) / (2 * A), (-B + math.sqrt(d)) / (2 * A)):
                if s > 1e-6 and (t is None or s < t): t, wall = s, R
    y = EYE + v * t
    if 0 <= y <= H:                       # wall
        ang = math.degrees(math.atan2(w * t, rc + u * t))
        return (int(ang // STRIPE) + (wall == R1)) % 2   # inner wall flipped
    tf = (-EYE if v < 0 else H - EYE) / v  # floor or ceiling
    x, z = rc + u * tf, w * tf
    ang = math.degrees(math.atan2(z, x))
    k = int(ang // STRIPE)
    if v < 0:                             # floor checkerboard
        r = math.hypot(x, z)
        return (k + int((r - R1) * RINGS / (R2 - R1))) % 2
    q = (math.hypot(x, z) - R1) * CEIL_LINES / (R2 - R1)  # ceiling: thin circles
    return 1 if q % 1 < .3 else 0

if __name__ == '__main__':
    render(570, 378, 2).save('corridor.png')
    render(95, 63).resize((380, 252), Image.NEAREST).save('corridor-casio.png')
