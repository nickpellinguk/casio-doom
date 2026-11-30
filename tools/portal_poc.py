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

# Portals facing each other on opposite walls (far z=D and near z=0), linked, so
# looking into the far one shows the room from the near one -- back toward you.
PA = portal((6.0, 4.0, D), (0, 0, -1), (1, 0, 0), 1.9, 2.8)
PB = portal((6.0, 4.0, 0.0), (0, 0, 1), (-1, 0, 0), 1.9, 2.8)
LINK = ((PA, PB), (PB, PA))

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def add(a, b, s=1): return (a[0]+s*b[0], a[1]+s*b[1], a[2]+s*b[2])

# --- the player's avatar: an ORIGINAL simple figure, a shaded sphere (head) on
#     a cylinder (body), standing at the camera's floor position. It is drawn
#     ONLY through a portal (bounce >= 1), so you see *yourself* across the room.
AV_RC, AV_HC, AV_RS = 0.55, 2.4, 1.1       # body radius, body height, head radius

def avatar_hit(p, d, ax, az):
    """Nearest hit of the avatar at floor (ax,az); returns (t, shade) or (inf,None)."""
    bt, bs = 1e9, None
    # body: vertical cylinder, clipped to 0..AV_HC
    ox, oz = p[0]-ax, p[2]-az
    A = d[0]*d[0] + d[2]*d[2]
    if A > 1e-12:
        B = 2*(ox*d[0]+oz*d[2]); C = ox*ox+oz*oz-AV_RC*AV_RC
        disc = B*B-4*A*C
        if disc >= 0:
            r = disc**.5
            for t in ((-B-r)/(2*A), (-B+r)/(2*A)):
                if 1e-4 < t < bt and 0 <= p[1]+d[1]*t <= AV_HC:
                    bt = t; bs = 0            # body: solid dark
    # head: sphere centred above the body
    cx, cy, cz = ax, AV_HC+AV_RS*0.7, az
    o = (p[0]-cx, p[1]-cy, p[2]-cz)
    A = dot(d, d); B = 2*dot(o, d); C = dot(o, o)-AV_RS*AV_RS
    disc = B*B-4*A*C
    if disc >= 0:
        t = (-B-disc**.5)/(2*A)
        if 1e-4 < t < bt:
            n = add(add(p, d, t), (cx, cy, cz), -1)        # surface normal
            lit = (n[0]*-.5 + n[1]*.7 + n[2]*-.5) / AV_RS   # simple key light
            bt = t; bs = 1 if lit > -0.15 else 0           # lit sphere, shadow crescent
    return bt, bs

def trace(p, d, avatar=None):
    for bounce in range(MAXB + 1):
        t, axis = 1e9, 0
        for k, size in enumerate((W, H, D)):
            if d[k] > 1e-9: tk = (size - p[k]) / d[k]
            elif d[k] < -1e-9: tk = -p[k] / d[k]
            else: continue
            if 1e-6 < tk < t: t, axis = tk, k
        # the avatar is visible only after passing through a portal
        if avatar is not None and bounce >= 1:
            at, ash = avatar_hit(p, d, avatar[0], avatar[1])
            if at < t:
                return ash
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
                    acc += trace(eye, d, avatar=(cam[0], cam[1]))
            px[i, j] = int(255 * acc / ss / ss)
    return img

if __name__ == '__main__':
    import sys
    x = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    z = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    yaw = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    render((x, z), yaw, 380, 252, 2).save('out/portal_poc.png')
    print(f"rendered cam=({x},{z}) yaw={yaw} -> out/portal_poc.png")
