#!/usr/bin/env python3
"""Compute the on-screen size bounds of the self-view figurine.

With portals on ORTHOGONAL walls the player is seen as a single bounded copy
through the portal (no infinite recursion), so the figurine's apparent distance
-- hence on-screen height -- has a finite min and max. Knowing them tells us how
many prescaled sprite sizes the native engine needs.

Apparent distance = world path length eye -> portal A -> (exit B) -> avatar hit.
On-screen height = f_px * AV_TOP / apparent_distance.
"""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portal_poc as P

F_PX = (95/2) / math.tan(math.radians(P.FOV/2))


def path_to_avatar(p, d, ax, az):
    L = 0.0
    for bounce in range(P.MAXB + 1):
        t, _ = 1e9, 0
        for k, size in enumerate((P.W, P.H, P.D)):
            if d[k] > 1e-9: tk = (size - p[k]) / d[k]
            elif d[k] < -1e-9: tk = -p[k] / d[k]
            else: continue
            if 1e-6 < tk < t: t = tk
        dn = (d[0]**2 + d[1]**2 + d[2]**2) ** .5
        if bounce >= 1:
            at, ash = P.avatar_hit(p, d, ax, az)
            if at < t and ash is not None:
                return L + at*dn
        q = P.add(p, d, t); hit = False
        for a, b in P.LINK:
            v = P.add(q, a['c'], -1)
            if abs(P.dot(v, a['n'])) > 1e-6: continue
            u, w = P.dot(v, a['r']), P.dot(v, a['u'])
            if (u/a['ra'])**2 + (w/a['rb'])**2 <= 0.78:
                L += t*dn
                du, dv, dnn = P.dot(d, a['r']), P.dot(d, a['u']), P.dot(d, a['n'])
                p = P.add(P.add(b['c'], b['r'], -u), b['u'], w)
                d = P.add(P.add(tuple(-du*x for x in b['r']), b['u'], dv), b['n'], -dnn)
                hit = True; break
        if not hit:
            return None
    return None


def bounds(step=1.2):
    grid = [i*step + 1 for i in range(int((min(P.W, P.D)-2)/step))]
    Lmin, Lmax, n = 1e9, 0.0, 0
    for x in grid:
        for z in grid:
            for yaw in range(-44, 45, 8):
                cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                eye = (x, P.EYE_Y, z)
                for i in range(0, 95, 2):
                    for j in range(31, 63, 2):          # lower half: figure is below eye
                        xx = (i-47.5)/F_PX; yy = (31.5-j)/F_PX
                        L = path_to_avatar(eye, (xx*cy+sy, yy, cy-xx*sy), x, z)
                        if L:
                            n += 1; Lmin = min(Lmin, L); Lmax = max(Lmax, L)
    return Lmin, Lmax, n


if __name__ == "__main__":
    Lmin, Lmax, n = bounds()
    hmax = F_PX * P.AV_TOP / Lmin
    hmin = F_PX * P.AV_TOP / Lmax
    print(f"visible-through-portal samples: {n}")
    print(f"apparent distance: {Lmin:.1f} .. {Lmax:.1f} world units")
    print(f"figurine on-screen height: {hmin:.0f} .. {hmax:.0f} px")
    # a geometric scale ladder across the range (each ~1.2x the last)
    ladder = []
    h = hmin
    while h <= hmax * 1.05:
        ladder.append(round(h)); h *= 1.22
    print(f"suggested sprite heights: {ladder}  ({len(ladder)} scales)")
