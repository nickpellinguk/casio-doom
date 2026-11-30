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

# Portals on ORTHOGONAL walls (far z=D and left x=0). Unlike opposite-facing
# portals, this shows a single bounded copy of the player through the portal,
# so the figurine's on-screen size is bounded (measured ~14..31 px tall) -- see
# tools/avatar_bounds.py.
PA = portal((6.0, 4.0, D), (0, 0, -1), (1, 0, 0), 1.9, 2.8)
PB = portal((0.0, 4.0, 8.0), (1, 0, 0), (0, 0, 1), 1.9, 2.8)
LINK = ((PA, PB), (PB, PA))

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def add(a, b, s=1): return (a[0]+s*b[0], a[1]+s*b[1], a[2]+s*b[2])

# --- the player's avatar: an ORIGINAL lathe-swept figurine (a surface of
#     revolution) with a human-ish profile and a black outline, standing at the
#     camera's floor position. Drawn ONLY through a portal (bounce >= 1), so you
#     see *yourself* across the room. Not based on any specific character.
#     Profile = (height, radius) from the floor up: feet, legs, hips, torso,
#     shoulders, neck, head.
AV_PROFILE = [(0.00, 0.42), (0.22, 0.46), (0.32, 0.30), (1.30, 0.28),
              (1.52, 0.50), (2.30, 0.40), (2.52, 0.58), (2.74, 0.52),
              (2.90, 0.16), (3.05, 0.20), (3.22, 0.44), (3.52, 0.40),
              (3.66, 0.00)]
AV_TOP = 3.66
AV_RMAX = 0.60

def profile_r(y):
    if y < 0 or y > AV_TOP:
        return 0.0
    for (y0, r0), (y1, r1) in zip(AV_PROFILE, AV_PROFILE[1:]):
        if y0 <= y <= y1:
            return r0 + (r1-r0) * ((y-y0)/(y1-y0) if y1 > y0 else 0)
    return 0.0

def avatar_hit(p, d, ax, az):
    """Nearest hit of the lathe figurine at (ax,az); (t, shade) or (inf, None)."""
    ox, oz = p[0]-ax, p[2]-az
    A = d[0]*d[0] + d[2]*d[2]
    if A < 1e-9:
        return 1e9, None
    B = 2*(ox*d[0]+oz*d[2]); C = ox*ox+oz*oz - AV_RMAX*AV_RMAX
    disc = B*B - 4*A*C
    if disc < 0:
        return 1e9, None
    r = disc**.5
    t0 = max((-B-r)/(2*A), 1e-4); t1 = (-B+r)/(2*A)
    if t1 < 1e-4:
        return 1e9, None
    N = 28
    for i in range(N+1):
        t = t0 + (t1-t0)*i/N
        q = add(p, d, t); y = q[1]
        if 0 <= y <= AV_TOP:
            rr = ((q[0]-ax)**2 + (q[2]-az)**2) ** .5
            pr = profile_r(y)
            if rr <= pr:
                # black outline where the view grazes the silhouette
                if pr - rr < 0.06 * AV_RMAX or pr < 0.05:
                    return t, 0
                nx = (q[0]-ax)/max(pr, .01)
                lit = -nx*0.55 + 0.50               # brighter on the left
                return t, (1 if lit > 0.32 else 0)
    return 1e9, None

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
