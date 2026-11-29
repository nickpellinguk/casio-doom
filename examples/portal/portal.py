"""Portal-style test chamber: a ray tracer with two linked portals.

The room is a box 0..W across (x), 0..H up (y), 0..D deep (z), lined with
square panels. Portal A is on the far wall and portal B on the ceiling.
A ray that enters one portal leaves the other, as if you'd stepped through,
so looking into a portal shows the room from the other portal, which can
show the first portal again: a recursive view, up to MAXB bounces deep.
Monochrome: white wall panels with dark seams, a dark floor with light
seams, a dark ceiling grid, a solid rim round portal A and a dashed one
round portal B.
"""
import math
from PIL import Image

W, H, D = 12.0, 8.0, 16.0
PANEL = 2.0           # panel size
SEAM = .08            # seam width as a fraction of a panel
MAXB = 8              # portal bounces
FOV = 75.0
EYE = (5.5, 2.5, 1.0) # camera position
YAW, PITCH = 5.0, 12.0  # degrees right, degrees up

# portal: centre, normal into the room, right and up vectors (seen from the
# room; right x up = -normal for every portal, so nothing is mirrored), radii
def portal(c, n, r, ra, rb, u=(0, 1, 0)): return dict(c=c, n=n, r=r, u=u, ra=ra, rb=rb)
UP = (0, 1, 0)
PA = portal((7.0, 2.6, D), (0, 0, -1), (1, 0, 0), 1.7, 2.6)   # far wall
PB = portal((5.0, H, 10.5), (0, -1, 0), (1, 0, 0), 1.7, 2.6, (0, 0, -1))  # ceiling
LINK = ((PA, PB), (PB, PA))

def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def add(a, b, s=1): return (a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2])

def trace(p, d):
    for bounce in range(MAXB + 1):
        # nearest wall of the box
        t, axis = 1e9, 0
        for k, size in enumerate((W, H, D)):
            if d[k] > 1e-9: tk = (size - p[k]) / d[k]
            elif d[k] < -1e-9: tk = -p[k] / d[k]
            else: continue
            if tk < t: t, axis = tk, k
        q = add(p, d, t)
        for a, b in LINK:
            v = add(q, a['c'], -1)
            if abs(dot(v, a['n'])) > 1e-6: continue
            u, w = dot(v, a['r']), dot(v, a['u'])
            e = (u / a['ra']) ** 2 + (w / a['rb']) ** 2
            if e < 1:
                # rim: within the outer 18% of the radius
                if e > .67:
                    if a is PA: return 0
                    ang = math.atan2(w / a['rb'], u / a['ra'])
                    return 0 if int(ang / (math.pi / 8) + 8) % 2 == 0 else 1
                # through the portal: mirror across, swap frames
                dr, du, dn = dot(d, a['r']), dot(d, a['u']), dot(d, a['n'])
                p = add(add(b['c'], b['r'], -u), b['u'], w)
                d = add(add(tuple(-dr * x for x in b['r']), b['u'], du), b['n'], -dn)
                break
        else:
            return shade(q, axis)
    return 0                                   # too deep: black

def shade(q, axis):
    # the two coordinates across this wall
    u, v = [q[k] for k in range(3) if k != axis]
    su, sv = (u / PANEL) % 1, (v / PANEL) % 1
    seam = su < SEAM or sv < SEAM or su > 1 - SEAM or sv > 1 - SEAM
    if axis == 1:
        if q[1] < .5: return 1 if seam else 0     # floor: dark, light seams
        return 0 if seam else 1                   # ceiling: light, dark grid
    return 0 if seam else 1                       # walls: light panels

def render(w, h, ss=1):
    f = (w / 2) / math.tan(math.radians(FOV / 2))
    cy, sy = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    cp, sp = math.cos(math.radians(PITCH)), math.sin(math.radians(PITCH))
    img = Image.new('L', (w, h)); px = img.load()
    for i in range(w):
        for j in range(h):
            acc = 0
            for a in range(ss):
                for b in range(ss):
                    x = (i + (a + .5) / ss - w / 2) / f
                    y = (h / 2 - (j + (b + .5) / ss)) / f
                    # pitch, then yaw
                    y2, z2 = y * cp + sp, cp - y * sp
                    d = (x * cy + z2 * sy, y2, z2 * cy - x * sy)
                    acc += trace(EYE, d)
            px[i, j] = int(255 * acc / ss / ss)
    return img

if __name__ == '__main__':
    render(570, 378, 2).save('portal.png')
    render(95, 63).resize((380, 252), Image.NEAREST).save('portal-casio.png')
