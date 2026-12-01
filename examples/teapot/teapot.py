"""Ray-marched teapot test renderer, in the style of the pawn.

The body, lid and knob are surfaces of revolution about the y axis: a
squashed sphere for the body, a short rim, a domed lid and a ball knob. The
handle is part of an upright torus (a ring in the x-y plane) on the -x side,
and the spout a tapering tube from the body out to the +x side. Each ray is
orthographic, looking down at ELEV degrees; it steps through the teapot's
bounding box testing "inside?" at each point.

Crisp black and white: a cylindrical checkerboard on the body and lid,
plain white handle, spout and knob, and an outline (a background pixel next
to a teapot pixel is dark).
"""
import math
from PIL import Image

ELEV, ROLL = 28.0, -8.0     # looking down; a slight roll
SECT, BAND = 12, 2.0        # checker: sectors round, band height
SPOUT = ((6.5, 4.0), (12.0, 9.5), 2.0, 1.0)   # base, tip (x, y), base and tip radii

def inside(x, y, z):
    """'body', 'other' or None."""
    rho2 = x * x + z * z
    if y >= 0 and rho2 / 64 + ((y - 6) / 6.2) ** 2 < 1: return 'body'               # body
    if 10.6 <= y <= 11.9 and rho2 < 5.6 ** 2: return 'dark'                         # rim: a dark band
    if y >= 11.9 and rho2 / 21 + ((y - 11.9) / 2.4) ** 2 < 1: return 'body'         # lid
    if rho2 + (y - 14.6) ** 2 < 1.3 ** 2: return 'other'                            # knob
    # handle: ring of radius 3.4 (3.9 tall) about (-8.2, 6.6), tube radius .85; outer part only
    if x < -6.5:
        d = math.hypot(x + 8.2, (y - 6.6) / 1.15) - 3.4
        if d * d + z * z < .85 ** 2: return 'other'
    # spout: tapering tube
    (bx, by), (tx, ty), rb, rt = SPOUT
    ax, ay = tx - bx, ty - by; L2 = ax * ax + ay * ay
    s = ((x - bx) * ax + (y - by) * ay) / L2
    if 0 <= s <= 1:
        px, py = bx + s * ax, by + s * ay
        r = rb + (rt - rb) * s
        if (x - px) ** 2 + (y - py) ** 2 + z * z < r * r: return 'other'
    return None

def trace(u, v, step):
    """u, v: screen-plane position. Returns ('body'|'other'|None, x, y, z)."""
    e, rl = math.radians(ELEV), math.radians(ROLL)
    a = u * math.cos(rl) - v * math.sin(rl); b = u * math.sin(rl) + v * math.cos(rl)
    # orthographic ray: direction looking down at e towards -z; start in front
    dx, dy, dz = 0.0, -math.sin(e), -math.cos(e)
    # screen up vector is (0, cos e, -sin e); right is (1, 0, 0)
    ox, oy, oz = a + 1.5, 7 + b * math.cos(e) + 30 * math.sin(e), -b * math.sin(e) + 30 * math.cos(e)
    t = 0.0
    while t < 60:
        x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
        k = inside(x, y, z)
        if k: return k, x, y, z
        t += step
    return None, 0, 0, 0

def shade(k, x, y, z):
    if k == 'other': return 1
    if k == 'dark': return 0
    ang = math.degrees(math.atan2(z, x)) + 180
    return (int(ang * SECT / 360) + int(y / BAND)) % 2

def render(w=95, h=63, k_unit=None, step=.15):
    unit = k_unit or 30.0 / w              # world units per pixel
    hit = {}
    for i in range(w):
        for j in range(h):
            u, v = (i - w / 2 + .5) * unit, (h / 2 - j - .5) * unit
            hit[i, j] = trace(u, v, step)
    img = Image.new('L', (w, h), 255); px = img.load()
    for (i, j), (k, x, y, z) in hit.items():
        if k: px[i, j] = 255 * shade(k, x, y, z)
        elif any(hit.get((i + di, j + dj), (None,))[0] for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            px[i, j] = 0
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('teapot-casio.png')
    render(570, 378, 30.0 / 570, .06).save('teapot.png')
