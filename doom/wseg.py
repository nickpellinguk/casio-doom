#!/usr/bin/env python3
"""Prototype: walls by edges (Doom-style), not by rays.

Offline: per open cell, the list of wall edges (unit cell sides) visible from somewhere in it (PVS).
Per frame: for each edge in the player's cell list, nearest first: back-face cull, project its two
ends to screen columns, clip against a 95-column "drawn" mask, and fill the uncovered columns with
a height stepped linearly in 8.8 (1/z is linear in screen x on a flat wall) and an affine texel
(u stepped linearly, not perspective-correct).

Compared against an exact float ray per column: wrong-face columns, height error (pixels), texel
error (1/32 cell). Also counts edges listed / projected / drawn, as a cost estimate.
"""
import math, os, sys, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import zones as Z, oct as O, rcast as RCS

W, K, PLANE = O.W, O.K, O.PLANE
MAP = Z.MAP; MW, MH = len(MAP[0]), len(MAP)
def wall(cx, cy): return not (0 <= cx < MW and 0 <= cy < MH) or MAP[cy][cx] == "#"

# edges: (x0, y0, x1, y1, nx, ny, cell) - the side of wall cell `cell` facing open cell (normal n)
EDGES = []
for cy in range(MH):
    for cx in range(MW):
        if wall(cx, cy): continue
        for nx, ny in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if not wall(cx + nx, cy + ny): continue
            if nx == 1: e = (cx + 1, cy, cx + 1, cy + 1)
            elif nx == -1: e = (cx, cy + 1, cx, cy)
            elif ny == 1: e = (cx + 1, cy + 1, cx, cy + 1)
            else: e = (cx, cy, cx + 1, cy)
            EDGES.append(e + (-nx, -ny, (cx + nx, cy + ny)))
EIDX = {(e[6], (e[4], e[5])): i for i, e in enumerate(EDGES)}


def ray_hit(px, py, dx, dy):
    """Exact float DDA: (edge index, t along ray, u along the edge 0..1)."""
    cx, cy = int(px), int(py)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    tdx = abs(1 / dx) if dx else 1e30; tdy = abs(1 / dy) if dy else 1e30
    tx = ((cx + 1 - px) if dx > 0 else (px - cx)) * tdx
    ty = ((cy + 1 - py) if dy > 0 else (py - cy)) * tdy
    while True:
        if tx < ty:
            cx += sx; t = tx; tx += tdx
            if wall(cx, cy):
                i = EIDX[((cx, cy), (-sx, 0))]; hy = py + t * dy
                e = EDGES[i]; u = (hy - e[1]) / (e[3] - e[1]); return i, t, u
        else:
            cy += sy; t = ty; ty += tdy
            if wall(cx, cy):
                i = EIDX[((cx, cy), (0, -sy))]; hx = px + t * dx
                e = EDGES[i]; u = (hx - e[0]) / (e[2] - e[0]); return i, t, u


def build_pvs(n=6, angles=1440, lo=40 / 256, hi=216 / 256):
    """Per open cell: edges seen by sampled rays from an n x n grid of positions in it."""
    pvs = {}
    for cy in range(MH):
        for cx in range(MW):
            if wall(cx, cy): continue
            s = set()
            for i in range(n):
                for j in range(n):
                    px = cx + lo + (hi - lo) * i / (n - 1); py = cy + lo + (hi - lo) * j / (n - 1)
                    for a in range(angles):
                        th = 2 * math.pi * (a + 0.5) / angles
                        s.add(ray_hit(px, py, math.cos(th), math.sin(th))[0])
            pvs[(cx, cy)] = sorted(s)
    return pvs


def exact(px, py, k):
    out = []
    for x in range(W):
        dx, dy = RCS.ray(k, x)
        i, t, u = ray_hit(px, py, dx, dy)      # ray = f + c r, so t is the perpendicular depth z
        out.append((i, K / t, u))
    return out


def frame(px, py, k, pvs, affine=True, zn=0.1):
    a = k * math.pi / 8; f = (math.cos(a), math.sin(a)); r = (-f[1], f[0])
    col = [None] * W; st = dict(listed=0, culled=0, offscreen=0, hidden=0, drawn=0)
    def proj(gx, gy):
        dx, dy = gx - px, gy - py
        return dx * f[0] + dy * f[1], dx * r[0] + dy * r[1]
    lst = pvs[(int(px), int(py))]; st["listed"] = len(lst)
    def dist(i):                                 # nearest point of the edge to the player
        x0, y0, x1, y1 = EDGES[i][:4]
        qx = min(max(px, min(x0, x1)), max(x0, x1)); qy = min(max(py, min(y0, y1)), max(y0, y1))
        return (qx - px) ** 2 + (qy - py) ** 2
    left = W
    for i in sorted(lst, key=dist):
        if left == 0: break
        x0, y0, x1, y1, nx, ny, _ = EDGES[i]
        if (px - x0) * nx + (py - y0) * ny <= 0: st["culled"] += 1; continue
        (z0, s0), (z1, s1) = proj(x0, y0), proj(x1, y1); u0, u1 = 0.0, 1.0
        if z0 < zn and z1 < zn: st["offscreen"] += 1; continue
        if z0 < zn: q = (zn - z0) / (z1 - z0); z0, s0, u0 = zn, s0 + q * (s1 - s0), q
        if z1 < zn: q = (zn - z1) / (z0 - z1); z1, s1, u1 = zn, s1 + q * (s0 - s1), 1 - q
        X = lambda z, s: (s / z / PLANE + 1) * W / 2 - 0.5
        xa, xb = X(z0, s0), X(z1, s1)
        if xa > xb: xa, xb, z0, z1, u0, u1 = xb, xa, z1, z0, u1, u0
        ca, cb = max(0, math.ceil(xa)), min(W - 1, math.floor(xb))
        if ca > cb: st["offscreen"] += 1; continue
        # 8.8 height stepping between the edge's screen ends (h = K / z, linear in x)
        ha, hb = K / z0, K / z1
        span = max(xb - xa, 1e-6)
        step = round(256 * (hb - ha) / span); h = round(256 * (ha + (ca - xa) * (hb - ha) / span))
        ustep = (u1 - u0) / span; u = u0 + (ca - xa) * ustep
        any_ = False
        for c in range(ca, cb + 1):
            if col[c] is None:
                if affine is True: uu = u
                elif affine:                             # exact every `affine` columns, linear between
                    def pu(cc):
                        q = min(max((cc - xa) / span, 0), 1); iz = (1 - q) / z0 + q / z1; return ((1 - q) * u0 / z0 + q * u1 / z1) / iz
                    c0 = ca + (c - ca) // affine * affine; c1 = min(c0 + affine, cb)
                    uu = pu(c0) if c1 == c0 else pu(c0) + (pu(c1) - pu(c0)) * (c - c0) / (c1 - c0)
                else:                            # perspective-correct, for comparison
                    q = (c - xa) / span; iz = (1 - q) / z0 + q / z1; uu = ((1 - q) * u0 / z0 + q * u1 / z1) / iz
                col[c] = (i, h / 256, min(max(uu, 0), 0.999)); left -= 1; any_ = True
            h += step; u += ustep
        st["drawn" if any_ else "hidden"] += 1
    return col, st


def compare(px, py, k, pvs, **kw):
    ex = exact(px, py, k); got, st = frame(px, py, k, pvs, **kw)
    face = hmax = umax = 0; hsum = 0; holes = 0
    for (ei, eh, eu), g in zip(ex, got):
        if g is None: holes += 1; continue
        gi, gh, gu = g
        if gi != ei: face += 1; continue
        dh = abs(min(gh, 255) - min(eh, 255)); hmax = max(hmax, dh); hsum += dh
        du = abs(int(gu * 32) - int(eu * 32)); umax = max(umax, du)
    st.update(face=face, holes=holes, hmax=hmax, umax=umax)
    return st


VIEWS = [(549, 1096, k) for k in range(16)] + [(2176, 640, 3), (1251, 1914, 10)]

if __name__ == "__main__":
    pvs = build_pvs()
    sizes = [len(v) for v in pvs.values()]
    print(f"edges {len(EDGES)}; PVS per cell: mean {sum(sizes) / len(sizes):.1f}, max {max(sizes)}, total {sum(sizes)}")
    rnd = random.Random(1)
    opens = [c for c in pvs]
    rand = []
    for _ in range(300):
        cx, cy = rnd.choice(opens)
        rand.append((cx * 256 + rnd.randrange(40, 217), cy * 256 + rnd.randrange(40, 217), rnd.randrange(16)))
    for name, views in (("test views", VIEWS), ("300 random", rand)):
        for affine in (True, 8, 4, False):
            R = [compare(px / 256, py / 256, k, pvs, affine=affine) for px, py, k in views]
            tot = lambda f: sum(r[f] for r in R)
            mx = lambda f: max(r[f] for r in R)
            print(f"{name:11s} {('affine' if affine is True else f'sub{affine}  ' if affine else 'persp ')}: listed {tot('listed') / len(R):.1f} culled {tot('culled') / len(R):.1f}"
                  f" offscreen {tot('offscreen') / len(R):.1f} hidden {tot('hidden') / len(R):.1f} drawn {tot('drawn') / len(R):.1f} (max {mx('drawn')});"
                  f" wrong-face cols {tot('face')} holes {tot('holes')}; height err max {mx('hmax'):.2f}px; texel err max {mx('umax')}/32"
                  f"; frames with texel err>1: {sum(r['umax'] > 1 for r in R)}")
