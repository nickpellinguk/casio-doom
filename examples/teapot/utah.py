"""Utah teapot reference renderer (Python), refining model2.py's shapes.

Same orthographic march as the calculator version, but each hit reports
which part it is and where on it, so that:
- the handle and spout are thinner (closer to Newell's patches) and carry a
  checkerboard too: stripes along the tube and two halves around it;
- the spout thins towards its end, which is cut off flat at the top;
- the knob has a few broad sectors and an outline;
- an outline is drawn wherever a part meets the background *or* a part
  behind it (handle against body, spout against body, knob against lid).
"""
import math
from PIL import Image

TE = math.tan(math.radians(25)); CE = math.cos(math.radians(25))
UNIT, XC, YC = .068, .15, 1.2
DZ = .03

# spout centre line (x, y) and radius, through the midpoints of Newell's
# inner and outer spout curves; it thins all the way to the end, which is
# cut off flat at SPOUT_TOP
SPOUT = [(1.7, .862, .35), (2.15, .981, .30), (2.404, 1.197, .25), (2.537, 1.472, .20),
         (2.63, 1.765, .17), (2.758, 2.038, .15), (3.0, 2.25, .13), (3.25, 2.42, .12)]
SPOUT_TOP = 2.3           # the pouring end is cut off flat at this height
SPOUT_DEPTH = .8          # front-to-back depth as a fraction of the radius
HANDLE = [(-1.55, 2.138), (-2.1, 2.13), (-2.519, 2.095), (-2.78, 1.98), (-2.85, 1.8),
          (-2.8, 1.5), (-2.634, 1.254), (-2.35, .98), (-1.95, .75)]
HR, HD = .1, .18          # handle: half thickness, half depth

def tube(A, B, Z, pts, r_of, depth):
    """Index-plus-fraction along the polyline if inside, else None."""
    for k in range(len(pts) - 1):
        x0, y0 = pts[k][:2]; x1, y1 = pts[k + 1][:2]
        ax, ay = x1 - x0, y1 - y0
        s = ((A - x0) * ax + (B - y0) * ay) / (ax * ax + ay * ay)
        if s < -.05 or s > 1.05: continue
        s = min(1, max(0, s)); r = r_of(k, s)
        d2 = (A - x0 - s * ax) ** 2 + (B - y0 - s * ay) ** 2
        if d2 / (r * r) + (Z / depth(r)) ** 2 < 1: return k + s
    return None

def part_at(A, B, Z):
    R = math.hypot(A, Z)
    if .15 <= B <= .9 and R < -.9117 * B * B + 1.6647 * B + 1.2451: return 'body', None
    if .9 < B <= 2.4 and R < -.1476 * B * B + .1357 * B + 2.012: return 'body', None
    if B > 2.4 and ((R - 1.44) / .06) ** 2 + ((B - 2.4) / .1) ** 2 < 1: return 'rim', None
    if 2.4 <= B <= 2.7 and R < (1.3 if B < 2.42 else .75 + .55 * math.cos(math.radians(600 * (B - 2.42)))): return 'lid', None
    if 2.7 < B < 2.9 and R < .2: return 'knob', None
    if (R / .36) ** 2 + ((B - 3.0) / .15) ** 2 < 1: return 'knob', None
    if A > 1.3 and abs(Z) < .4 and B < SPOUT_TOP:
        u = tube(A, B, Z, SPOUT, lambda k, s: SPOUT[k][2] + (SPOUT[k + 1][2] - SPOUT[k][2]) * s, lambda r: SPOUT_DEPTH * r)
        if u is not None: return 'spout', u
    if A < -1.4 and abs(Z) < HD:
        u = tube(A, B, Z, HANDLE, lambda k, s: HR, lambda r: HD)
        if u is not None: return 'handle', u
    return None, None

def trace(A, B0):
    Z = 2.05
    while Z >= -2.05:
        B = B0 + Z * TE
        p, u = part_at(A, B, Z)
        if p: return p, u, B, Z
        Z -= DZ
    return None, None, 0, 0

def shade(p, u, A, B, Z):
    if p == 'rim': return 1
    if p in ('spout', 'handle'):
        along = int(u * (1.0 if p == 'spout' else 1.0))       # one band per piece
        side = 1 if Z > 0 else 0                               # front / back halves... front shows
        across = 1 if (B > 0 and (p == 'handle')) else 0
        return (along + side) % 2
    if p == 'knob':                                           # four broad sectors, no bands
        return int(math.degrees(math.atan(Z / A)) / 45 + 2) % 2 if A else 1
    sec = int(math.degrees(math.atan(Z / A)) / 30 + 3) if A else 0
    band = int(B / .3)
    return 0 if (sec + band) % 2 == 0 else 1

def render(w=95, h=63, scale=1):
    hits = {}
    for i in range(w):
        for j in range(h):
            A = (UNIT / scale) * (i + .5 - w / 2) + XC
            B0 = YC + (UNIT / scale) * (h / 2 - j - .5) / CE
            hits[i, j] = trace(A, B0)
    img = Image.new('L', (w, h), 255); px = img.load()
    rank = {'body': 0, 'lid': 0, 'rim': 0, 'knob': 1, 'spout': 1, 'handle': 1}
    for (i, j), (p, u, B, Z) in hits.items():
        nb = [hits.get((i + a, j + b), (None,))[0] for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        if p is None:
            if any(nb): px[i, j] = 0
            continue
        # outline round the small parts where they meet anything else
        if rank[p] == 1 and any(q is not None and q != p for q in nb): px[i, j] = 0; continue
        A = (UNIT / scale) * (i + .5 - w / 2) + XC
        px[i, j] = 255 * shade(p, u, A, B, Z)
    return img

if __name__ == '__main__':
    render().resize((380, 252), Image.NEAREST).save('utah-ref.png')
