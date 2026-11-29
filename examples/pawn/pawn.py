#!/usr/bin/env python3
"""Ray-traced chess pawn, built from stacked sections of a surface of
revolution, with a cylindrical monochrome checkerboard texture.

Sections, bottom to top (radius / radii, height), from a 2004 VideoCore
chess renderer:
    CYLINDER 12.5 6     CONIC 12.5 7 3     CYLINDER 7 5     CIRCLE 7
    CONIC 5 3 13        CONIC 3 7.5 2      CONIC 7.5 4.5 2  SPHERE 7

Usage:  python3 examples/pawn/pawn.py [outdir]
Writes a view looking down at 35 degrees, rolled so the pawn lies along the
screen's diagonal:
  pawn.png        large preview (checkerboard plus a little shading)
  pawn-casio.png  the fx-7000G's 95x63 screen, black and white, outlined
"""
import math, os, sys
from PIL import Image

SECTIONS = [('CYLINDER', 12.5, 6), ('CONIC', 12.5, 7, 3), ('CYLINDER', 7, 5),
            ('CIRCLE', 7), ('CONIC', 5, 3, 13), ('CONIC', 3, 7.5, 2),
            ('CONIC', 7.5, 4.5, 2), ('SPHERE', 7)]

CHECK_SECTORS = 8      # checker squares around the axis
CHECK_HEIGHT = 4.5     # height of a checker square

def build(sections):
    """Turn the list into primitives with absolute heights (y up from 0)."""
    prims, y, last_r = [], 0.0, 0.0
    for s in sections:
        kind = s[0]
        if kind == 'CYLINDER':
            r, h = s[1], s[2]; prims.append(('frustum', y, y + h, r, r)); y += h; last_r = r
        elif kind == 'CONIC':
            r0, r1, h = s[1], s[2], s[3]; prims.append(('frustum', y, y + h, r0, r1)); y += h; last_r = r1
        elif kind == 'CIRCLE':
            prims.append(('disk', y, s[1]))            # flat disk at the current height
        elif kind == 'SPHERE':
            r = s[1]                                   # sits on the last radius, joining smoothly
            cy = y + math.sqrt(max(r * r - last_r * last_r, 0))
            prims.append(('sphere', cy, r))
    return prims

def hit(prims, o, d):
    """Nearest hit of ray o + t d: returns (t, point, normal) or None."""
    best = None
    ox, oy, oz = o; dx, dy, dz = d
    for p in prims:
        if p[0] == 'frustum':
            _, y0, y1, r0, r1 = p
            k = (r1 - r0) / (y1 - y0)                  # r(y) = r0 + k (y - y0)
            # x^2 + z^2 = (r0 + k(oy + t dy - y0))^2
            c0 = r0 + k * (oy - y0)
            a = dx * dx + dz * dz - (k * dy) ** 2
            b = 2 * (ox * dx + oz * dz - c0 * k * dy)
            c = ox * ox + oz * oz - c0 * c0
            if abs(a) < 1e-12: continue
            disc = b * b - 4 * a * c
            if disc < 0: continue
            sq = math.sqrt(disc)
            for t in sorted(((-b - sq) / (2 * a), (-b + sq) / (2 * a))):
                if t <= 1e-6: continue
                y = oy + t * dy
                if y0 <= y <= y1 and c0 + k * t * dy >= 0:
                    x, z = ox + t * dx, oz + t * dz
                    rr = math.hypot(x, z) or 1e-9
                    n = (x / rr, -k, z / rr)
                    if best is None or t < best[0]: best = (t, (x, y, z), n)
                    break
        elif p[0] == 'disk':
            _, yd, R = p
            if abs(dy) < 1e-12: continue
            t = (yd - oy) / dy
            if t <= 1e-6: continue
            x, z = ox + t * dx, oz + t * dz
            if x * x + z * z <= R * R and (best is None or t < best[0]):
                best = (t, (x, yd, z), (0, 1 if dy < 0 else -1, 0))
        elif p[0] == 'sphere':
            _, cy, r = p
            lx, ly, lz = ox, oy - cy, oz
            b = lx * dx + ly * dy + lz * dz
            a = dx * dx + dy * dy + dz * dz
            disc = b * b - a * (lx * lx + ly * ly + lz * lz - r * r)
            if disc < 0: continue
            t = (-b - math.sqrt(disc)) / a
            if t > 1e-6 and (best is None or t < best[0]):
                x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
                best = (t, (x, y, z), (x / r, (y - cy) / r, z / r))
    return best

def checker(point):
    x, y, z = point
    sector = int(math.floor((math.atan2(z, x) + math.pi) / (2 * math.pi) * CHECK_SECTORS))
    band = int(math.floor(y / CHECK_HEIGHT))
    return (sector + band) % 2

def norm(v):
    l = math.sqrt(sum(c * c for c in v)); return tuple(c / l for c in v)

def camera(elev_deg, dist, look_y, roll_deg=0):
    """Camera on a sphere around (0, look_y, 0), elevation from horizontal,
    rolled about its view direction by roll_deg (to lay the pawn across the
    screen's diagonal)."""
    e = math.radians(elev_deg)
    o = (0.0, look_y + dist * math.sin(e), -dist * math.cos(e))
    f = norm((0 - o[0], look_y - o[1], 0 - o[2]))
    up = (0, 1, 0) if elev_deg < 89.9 else (0, 0, 1)
    r = norm((up[1] * f[2] - up[2] * f[1], up[2] * f[0] - up[0] * f[2], up[0] * f[1] - up[1] * f[0]))
    u = (f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0])
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    r, u = (tuple(c * r[k] - s * u[k] for k in range(3)), tuple(s * r[k] + c * u[k] for k in range(3)))
    return o, f, r, u

def render(prims, view, w, h, fov, shade, outline=False):
    o, f, r, u = view
    light = norm((-0.5, 0.8, -0.4))
    img = Image.new('L', (w, h), 0)
    scale = math.tan(math.radians(fov) / 2)
    miss = [[False] * w for _ in range(h)]
    for j in range(h):
        for i in range(w):
            sx = (2 * (i + 0.5) / w - 1) * scale * w / h
            sy = (1 - 2 * (j + 0.5) / h) * scale
            d = norm(tuple(f[k] + sx * r[k] + sy * u[k] for k in range(3)))
            res = hit(prims, o, d)
            if res is None:
                miss[j][i] = True
                v = 0.5 if shade else 1.0                       # background
            else:
                c = checker(res[1])
                if shade:
                    lam = max(0.0, sum(res[2][k] * light[k] for k in range(3)))
                    v = (0.25 + 0.75 * lam) * (0.35 + 0.65 * c)
                else:
                    v = 0.0 if c else 1.0                       # black or white square
            img.putpixel((i, j), int(255 * max(0, min(1, v))))
    if outline:     # black where the pawn borders the background
        for j in range(h):
            for i in range(w):
                if not miss[j][i] and any(0 <= j + a < h and 0 <= i + b < w and miss[j + a][i + b]
                                          for a, b in ((0, 1), (0, -1), (1, 0), (-1, 0))):
                    img.putpixel((i, j), 0)
    return img

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    prims = build(SECTIONS)
    top = prims[-1][1] + prims[-1][2]
    print('primitives:'); [print('  ', p) for p in prims]
    print(f'height {top:.2f}')
    # looking down at 35 degrees, rolled so the pawn lies along the 95x63
    # screen's diagonal (atan(63/95) is about 34 degrees)
    view = camera(35, 95, top / 2, -34)
    render(prims, view, 400, 265, 27, True, True).save(os.path.join(out, 'pawn.png'))
    render(prims, view, 95, 63, 27, False, True).resize((95 * 4, 63 * 4), Image.NEAREST) \
        .save(os.path.join(out, 'pawn-casio.png'))
    print('wrote pawn.png and pawn-casio.png')

if __name__ == '__main__':
    main()
