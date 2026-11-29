"""Portal-style test chamber: a ray tracer with two linked portals.

The room is a box 0..W across (x), 0..H up (y), 0..D deep (z), lined with
square panels. Portal A is on the far wall and portal B on the floor, with a cube in the
room, so you can see the cube directly and again through the floor portal.
A ray that enters one portal leaves the other, as if you'd stepped through,
so looking into a portal shows the room from the other portal, which can
show the first portal again: a recursive view, up to MAXB bounces deep.
Monochrome: white wall panels with dark seams, a dark floor with light
seams, a dark ceiling grid, and solid rims round both portals.
"""
import math
from PIL import Image

W, H, D = 12.0, 8.0, 16.0
PANEL = 3.0           # panel size
FLOOR_SEAMS = True
SEAM = .1            # seam width as a fraction of a panel
MAXB = 2              # portal bounces
FOV = 75.0
EYE = (4.5, 7.0, 1.0) # camera position
YAW, PITCH = 6.0, -48.0  # degrees right, degrees up

# portal: centre, normal into the room, right and up vectors (seen from the
# room; right x up = -normal for every portal, so nothing is mirrored), radii
def portal(c, n, r, ra, rb, u=(0, 1, 0)): return dict(c=c, n=n, r=r, u=u, ra=ra, rb=rb)
UP = (0, 1, 0)
PA = portal((7.0, 4.4, D), (0, 0, -1), (1, 0, 0), 2.0, 2.8)   # far wall
PB = portal((5.0, 0.0, 5.5), (0, 1, 0), (-1, 0, 0), 2.6, 2.6, (0, 0, -1))   # floor
CUBE = ((5.0, 0.0, 9.5), (7.5, 2.5, 12.0))   # a 2x2x2 cube on the floor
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
        ct, cax = cube_hit(p, d)
        if ct < t:
            return cube_shade(add(p, d, ct), cax)
        q = add(p, d, t)
        for a, b in LINK:
            v = add(q, a['c'], -1)
            if abs(dot(v, a['n'])) > 1e-6: continue
            u, w = dot(v, a['r']), dot(v, a['u'])
            e = (u / a['ra']) ** 2 + (w / a['rb']) ** 2
            if e < 1:
                # rim: within the outer 18% of the radius
                if e > .67:
                    return a.get('rim', 0)   # rim colour (white suits a dark floor)
                # through the portal: mirror across, swap frames
                dr, du, dn = dot(d, a['r']), dot(d, a['u']), dot(d, a['n'])
                p = add(add(b['c'], b['r'], -u), b['u'], w)
                d = add(add(tuple(-dr * x for x in b['r']), b['u'], du), b['n'], -dn)
                break
        else:
            return shade(q, axis)
    return 0                                   # too deep: black

def cube_hit(p, d):
    lo, hi = CUBE
    tn, tf, ax = -1e9, 1e9, 0
    for k in range(3):
        if abs(d[k]) < 1e-9:
            if not lo[k] <= p[k] <= hi[k]: return 1e9, 0
            continue
        t1, t2 = (lo[k] - p[k]) / d[k], (hi[k] - p[k]) / d[k]
        if t1 > t2: t1, t2 = t2, t1
        if t1 > tn: tn, ax = t1, k
        tf = min(tf, t2)
    return (tn, ax) if 1e-6 < tn <= tf else (1e9, 0)

def cube_shade(q, axis):
    # light faces with a dark border, except the x-facing sides, which are dark
    if axis == 0: return 0
    lo, hi = CUBE
    for k in range(3):
        if k != axis and (q[k] - lo[k] < .25 or hi[k] - q[k] < .25): return 0
    return 1

def shade(q, axis):
    # the two coordinates across this wall
    u, v = [q[k] for k in range(3) if k != axis]
    su, sv = (u / PANEL) % 1, (v / PANEL) % 1
    seam = su < SEAM or sv < SEAM or su > 1 - SEAM or sv > 1 - SEAM
    if axis == 1:
        if q[1] < .5: return 1 if seam and FLOOR_SEAMS else 0   # floor: dark, light seams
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
