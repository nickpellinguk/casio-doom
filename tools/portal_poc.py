#!/usr/bin/env python3
"""Interactive portal cube-room: proof-of-concept renderer (Python).

An original take on the generic "linked portals in a box" rendering problem
(cf. examples/portal/, which is a static ray trace). Here the camera is a
parameter -- position (x,z) on the floor at a fixed eye height, plus a yaw --
so we can simulate walking and turning, and stepping through a portal.

Two elliptical portals sit on two walls and are linked: a ray entering one
leaves the other, giving a recursive see-through view (up to MAXB bounces).

This POC is the reference model for a native NM-320 renderer; it is written to
mirror what that renderer would compute, and it is deliberately horizontal-
look (pitch = 0) like a classic column raycaster.
"""
import math
from PIL import Image

W, H, D = 12.0, 8.0, 16.0     # room: x in 0..W, y in 0..H, z in 0..D
PANEL = 3.0
SEAM = 0.1
MAXB = 3                      # portal bounces
FOV = 70.0
EYE_Y = 4.0                   # fixed eye height

def portal(c, n, r, ra, rb, u=(0, 1, 0)):
    return dict(c=c, n=n, r=r, u=u, ra=ra, rb=rb, rim=1)

# Portal A on the far wall (z = D), Portal B on the left wall (x = 0).
PA = portal((7.0, 4.0, D), (0, 0, -1), (1, 0, 0), 2.2, 3.0)
PB = portal((0.0, 4.0, 8.0), (1, 0, 0), (0, 0, 1), 2.2, 3.0)
LINK = ((PA, PB), (PB, PA))

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def add(a, b, s=1): return (a[0]+s*b[0], a[1]+s*b[1], a[2]+s*b[2])

def trace(p, d):
    for _ in range(MAXB + 1):
        t, axis = 1e9, 0
        for k, size in enumerate((W, H, D)):
            if d[k] > 1e-9: tk = (size - p[k]) / d[k]
            elif d[k] < -1e-9: tk = -p[k] / d[k]
            else: continue
            if 1e-6 < tk < t: t, axis = tk, k
        q = add(p, d, t)
        hit_portal = False
        for a, b in LINK:
            v = add(q, a['c'], -1)
            if abs(dot(v, a['n'])) > 1e-6: continue
            u, w = dot(v, a['r']), dot(v, a['u'])
            e = (u/a['ra'])**2 + (w/a['rb'])**2
            if e < 1:
                if e > 0.78:
                    return a['rim']               # solid portal rim
                du, dv, dn = dot(d, a['r']), dot(d, a['u']), dot(d, a['n'])
                p = add(add(b['c'], b['r'], -u), b['u'], w)
                d = add(add(tuple(-du*x for x in b['r']), b['u'], dv), b['n'], -dn)
                hit_portal = True
                break
        if not hit_portal:
            return shade(q, axis)
    return 0

def shade(q, axis):
    u, v = [q[k] for k in range(3) if k != axis]
    su, sv = (u/PANEL) % 1, (v/PANEL) % 1
    seam = su < SEAM or sv < SEAM or su > 1-SEAM or sv > 1-SEAM
    if axis == 1:                                  # floor / ceiling
        if q[1] < H/2: return 1 if seam else 0     # floor: dark, light seams
        return 0 if seam else 1                     # ceiling: light, dark grid
    return 0 if seam else 1                          # walls: light panels

def render(cam, yaw_deg, w=95, h=63, ss=1):
    f = (w/2) / math.tan(math.radians(FOV/2))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    eye = (cam[0], EYE_Y, cam[1])
    img = Image.new('L', (w, h)); px = img.load()
    for i in range(w):
        for j in range(h):
            acc = 0
            for a in range(ss):
                for b in range(ss):
                    x = (i + (a+.5)/ss - w/2) / f
                    y = (h/2 - (j + (b+.5)/ss)) / f
                    d = (x*cy + sy, y, cy - x*sy)   # yaw only, horizontal look
                    acc += trace(eye, d)
            px[i, j] = int(255 * acc / ss / ss)
    return img

if __name__ == '__main__':
    import sys
    x = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    z = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    yaw = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    render((x, z), yaw, 380, 252, 2).save('out/portal_poc.png')
    print(f"rendered cam=({x},{z}) yaw={yaw} -> out/portal_poc.png")
