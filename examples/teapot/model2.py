"""Utah teapot, much closer to the real thing: Python model of the FX-8000G
program, written the way the calculator works.

Shapes come from Newell's 1975 Bezier data (in his units: height 3.15):
- body: the profile r(y) is two quadratics fitted to the two body curves
  (within .015 and .026 of the real curves);
- rim: the little lip, a half-ellipse ring at r 1.38..1.5 above y 2.4;
- lid: r = .75 + .55 cos(600(y - 2.42)) degrees, within about .07 of the
  real curve, from r 1.3 down to the knob's neck;
- knob: a neck of radius .2 and a squashed ball (radius .36, .15 tall);
- spout: a tube along three straight pieces through the midpoints of the
  real spout's inner and outer curves, its radius tapering .41, .30, .19 and
  flaring to .30 at the tip;
- handle: a tube along four pieces through the real handle's centre line,
  .15 thick, and .25 deep (front to back).
Orthographic rays look down at 25 degrees; x is fixed along a ray, so the
spout is only tested for rays right of x = 1.3 and the handle left of -1.4.
Body and lid have a 12-sector checkerboard, .3 tall; rim, knob, spout and
handle are white; misses next to a hit are outline.
"""
import math
from PIL import Image
fr = lambda v: v - int(v)
DZ = .07                      # march step in z
TE = math.tan(math.radians(25)); CE = math.cos(math.radians(25))
UNIT = .068                   # teapot units per pixel
XC, YC = .15, 1.2             # what the middle of the screen looks at

SPOUT = [(1.7, .862, .412), (2.404, 1.197, .296), (2.63, 1.765, .194), (3.0, 2.25, .30)]
HANDLE = [(-1.55, 2.138), (-2.519, 2.095), (-2.85, 1.8), (-2.634, 1.254), (-1.95, .75)]

def tube(A, B, Z, x0, y0, x1, y1, r0, r1, depth):
    ax, ay = x1 - x0, y1 - y0
    s = ((A - x0) * ax + (B - y0) * ay) / (ax * ax + ay * ay)
    s = min(1, max(0, s))
    r = r0 + (r1 - r0) * s
    d2 = (A - x0 - s * ax) ** 2 + (B - y0 - s * ay) ** 2
    return d2 / (r * r) + (Z / (depth or r)) ** 2 < 1

def trace(M, N, stats=None):
    A = UNIT * (M - 48) + XC
    if A < -3.05 or A > 3.35: return 0
    B0 = YC + UNIT * (N - 32) / CE           # y where the ray crosses z = 0
    if B0 - .956 > 3.15 or B0 + .956 < .15: return 0
    Z = 2.05
    while Z >= -2.05:
        if stats is not None: stats[0] += 1
        B = B0 + Z * TE
        R = math.sqrt(A * A + Z * Z)
        if .15 <= B <= .9 and R < -.9117 * B * B + 1.6647 * B + 1.2451: return 3
        if .9 < B <= 2.4 and R < -.1476 * B * B + .1357 * B + 2.012: return 3
        if B > 2.4 and ((R - 1.44) / .06) ** 2 + ((B - 2.4) / .1) ** 2 < 1: return 1        # rim
        if 2.4 <= B <= 2.7 and R < (1.3 if B < 2.42 else .75 + .55 * math.cos(math.radians(600 * (B - 2.42)))): return 3
        if 2.7 < B < 2.9 and R < .2: return 1                                              # neck
        if (R / .36) ** 2 + ((B - 3.0) / .15) ** 2 < 1: return 1                           # knob
        if abs(Z) < .42 and A > 1.3:
            for (x0, y0, r0), (x1, y1, r1) in zip(SPOUT, SPOUT[1:]):
                if tube(A, B, Z, x0, y0, x1, y1, r0, r1, 0): return 1
        if abs(Z) < .26 and A < -1.4:
            for (x0, y0), (x1, y1) in zip(HANDLE, HANDLE[1:]):
                if tube(A, B, Z, x0, y0, x1, y1, .15, .15, .25): return 1
        Z -= DZ
    return 0

def colour(M, N, stats=None):
    """0 miss, 1 white, 2 black (checker squares are worked out here)."""
    A = UNIT * (M - 48) + XC
    k = trace(M, N, stats)
    if k != 3: return k
    # find the hit point again for the checker (the calculator keeps it)
    B0 = YC + UNIT * (N - 32) / CE; Z = 2.05
    while True:
        B = B0 + Z * TE
        if trace_hit(A, B, Z): break
        Z -= DZ
    sec = int(math.degrees(math.atan(Z / A)) / 30 + 3) if A else 0
    return 2 if (sec + int(B / .3)) % 2 == 0 else 1

def trace_hit(A, B, Z):
    R = math.sqrt(A * A + Z * Z)
    return ((.15 <= B <= .9 and R < -.9117 * B * B + 1.6647 * B + 1.2451) or
            (.9 < B <= 2.4 and R < -.1476 * B * B + .1357 * B + 2.012) or
            (2.4 <= B <= 2.7 and R < (1.3 if B < 2.42 else .75 + .55 * math.cos(math.radians(600 * (B - 2.42))))))

def render():
    stats = [0]; img = Image.new('L', (95, 63), 255); px = img.load()
    for I in range(1, 96):
        for J in range(1, 64):
            W = colour(I, J, stats)
            if W == 2 or (W == 0 and any(trace(I + a, J + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))):
                px[I - 1, 63 - J] = 0
    print(stats[0], 'march steps,', round(stats[0] / 5985, 1), 'per pixel (outline re-traces not counted)')
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('utah-model.png')
