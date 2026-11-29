#!/usr/bin/env python3
"""Model of the compact fx-7000G pawn renderer, written the way the
calculator program works, to check framing and cost before writing BASIC.

- Orthographic: every ray has the same direction, looking down at 35
  degrees; the view is rolled -25 degrees. Pixel (I,J) sets the ray's start.
- Ray marching: step through the pawn's bounding cylinder, testing at
  each point whether it is inside, using the radius profile r(y).
- Checkerboard: 12 sectors (tan^-1 only covers half a turn, but opposite
  sectors have the same colour), bands 3 tall.
- Outline: a ray that misses but comes within EDGE of the surface is dark.
"""
import math, sys
from PIL import Image

STEP, EDGE = 0.35, 0.45
E = math.radians(35); ROLL = math.radians(-25)
CE, SE, CR, SR = math.cos(E), math.sin(E), math.cos(ROLL), math.sin(ROLL)
K = 2 * 95 * math.tan(math.radians(13.5)) / 63     # world units per pixel
YC = 43.36 / 2                                     # middle of the pawn
HEAD_Y = 31 + math.sqrt(7 * 7 - 4.5 * 4.5)

def mx(a, b): return (a + b + abs(a - b)) / 2
def mn(a, b): return (a + b - abs(a - b)) / 2

def margin(h, rho):
    """rho - r(h): negative inside the pawn."""
    if h < 0: return 99
    if h > 31: return math.sqrt(rho * rho + (h - HEAD_Y) ** 2) - 7      # head
    if h <= 14: r = mx(7, mn(12.5, 7 + (9 - h) * 11 / 6))             # base
    else:       r = mx(7.1538 - h / 6.5, mn(2.25 * h - 57.75, 51 - 1.5 * h))   # stem, collar
    head = math.sqrt(rho * rho + (h - HEAD_Y) ** 2) - 7
    return mn(rho - r, head)

def pixel(i, j, stats):
    sx, sy = (i - 48) * K, (j - 32) * K
    a = CR * sx + SR * sy; b = CR * sy - SR * sx
    if abs(a) > 12.5: return 'bg'
    zmax = math.sqrt(12.5 * 12.5 - a * a)
    t0 = (-zmax - b * SE) / CE; t1 = (zmax - b * SE) / CE
    best = 99; t = t0
    while t <= t1:
        stats[0] += 1
        h = YC + b * CE - t * SE; z = b * SE + t * CE
        rho = math.sqrt(a * a + z * z)
        m = margin(h, rho)
        if m < 0:
            sector = int((math.degrees(math.atan(z / (a + 1e-4))) + 90) / 30)
            return 'dark' if (sector + int(h / 3)) % 2 else 'light'
        best = min(best, m); t += STEP
    return 'edge' if best < EDGE else 'bg'

def main():
    stats = [0]
    img = Image.new('L', (95, 63), 255)
    for i in range(1, 96):
        for j in range(1, 64):
            p = pixel(i, j, stats)
            if p in ('dark', 'edge'): img.putpixel((i - 1, 63 - j), 0)
    out = sys.argv[1] if len(sys.argv) > 1 else 'pawn-model.png'
    img.resize((95 * 4, 63 * 4), Image.NEAREST).save(out)
    print(f'{stats[0]} march steps in all, {stats[0] / 5985:.1f} per pixel')

if __name__ == '__main__':
    main()
