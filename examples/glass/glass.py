"""Glass sphere on a checkerboard: refraction test renderer, crisp black and white.

A solid glass ball rests on a checkerboard floor. A ray that hits the ball
bends going in (Snell's law, index IOR), crosses the ball, bends again coming
out, and carries on to the floor, so the ball shows the checks magnified and
flipped. The camera looks down steeply enough that the horizon (where the
checks would turn to noise) is off the top of the screen. A thin black ring
marks the ball's edge.
"""
import math
from PIL import Image, ImageDraw

C, RAD = (0.0, 1.0, 0.0), 1.0     # ball centre and radius (resting on the floor y=0)
CHECK = 1.0                        # check size
IOR = 1.5
EYE = (0.0, 4.0, -5.0)
PITCH, FOV = -35.0, 50.0
TABLE = 99.0                       # radius of the checkered table
MIRROR = False                     # True: a mirror ball instead of glass
SHADOW = None                      # unit vector towards the light: white checks in the ball's shadow return 2
XOFF = 0.0                         # board shift in x (CHECK/2 centres a check on x=0)
RIM = .97                          # rays this close to the edge (as sin) are drawn black

def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def mad(a, d, t): return (a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t)
def norm(a): l = math.sqrt(dot(a, a)); return (a[0] / l, a[1] / l, a[2] / l)

def refract(d, n, eta):
    """d, n unit, n against d; eta = n1/n2. None on total internal reflection."""
    c = -dot(d, n); k = 1 - eta * eta * (1 - c * c)
    if k < 0: return None
    return norm(mad(tuple(eta * x for x in d), n, eta * c - math.sqrt(k)))

SKY = None                         # (white below, dithered below) elevations (sin) for a shaded sky

def floor(p, d):
    if d[1] >= 0:
        if not SKY: return 1
        return 1 if d[1] < SKY[0] else 2 if d[1] < SKY[1] else 0
    t = -p[1] / d[1]; x, z = p[0] + t * d[0], p[2] + t * d[2]
    if x * x + z * z > TABLE * TABLE: return 0                  # off the table: black
    c = (math.floor((x + XOFF) / CHECK) + math.floor(z / CHECK)) % 2
    if c and SHADOW:
        oc = sub((x, 0.0, z), C); b = dot(oc, SHADOW); e = dot(oc, oc) - RAD * RAD
        if b < 0 and b * b - e > 0: return 2
    return c

def trace(p, d):
    oc = sub(p, C); b = dot(oc, d); c = dot(oc, oc) - RAD * RAD; disc = b * b - c
    if disc <= 0 or b > 0: return floor(p, d)
    t = -b - math.sqrt(disc); q = mad(p, d, t); n = norm(sub(q, C))
    if -dot(d, n) < math.sqrt(1 - RIM * RIM): return 0           # edge ring
    if MIRROR: return floor(q, mad(d, n, -2 * dot(d, n)))         # chrome: reflect off the surface
    d2 = refract(d, n, 1 / IOR)
    # inside: second hit, along d2 from q
    t2 = -2 * dot(sub(q, C), d2); q2 = mad(q, d2, t2); n2 = norm(sub(q2, C))
    d3 = refract(d2, tuple(-x for x in n2), IOR)
    if d3 is None: return 0
    return floor(q2, d3)

DITHER = lambda i, j: (i + j) % 2     # shade of a shadowed white check

def render(w=95, h=63, ss=1, **o):
    g = globals(); old = {k: g[k] for k in o}; g.update(o)
    f = (w / 2) / math.tan(math.radians(FOV / 2))
    cp, sp = math.cos(math.radians(PITCH)), math.sin(math.radians(PITCH))
    img = Image.new('L', (w, h)); px = img.load()
    for i in range(w):
        for j in range(h):
            acc = 0
            for a in range(ss):
                for b in range(ss):
                    x = (i + (a + .5) / ss - w / 2) / f; y = (h / 2 - (j + (b + .5) / ss)) / f
                    d = norm((x, y * cp + sp, cp - y * sp))
                    v = trace(EYE, d)
                    acc += DITHER(i, j) if v == 2 else v
            px[i, j] = int(255 * acc / ss / ss)
    g.update(old)
    return img

B = dict(CHECK=.6, C=(.3, 1.5, .3), EYE=(0.0, 3.5, -5.0), PITCH=-22.0)
V = {
 '1 aimed at the ball': dict(B),
 '2 as 1, table radius 6': dict(B, TABLE=6.0),
 '3 as 2, table radius 4': dict(B, TABLE=4.0),
 '4 as 2, index 1.33': dict(B, TABLE=6.0, IOR=1.33),
 '5 as 2, ball on the table': dict(B, TABLE=6.0, C=(.3, 1.0, .3), PITCH=-25.0),
 '6 as 2, closer': dict(B, TABLE=6.0, EYE=(0.0, 3.0, -3.8), PITCH=-22.0),
}

if __name__ == '__main__':
    sheet = Image.new('L', (600, 630), 255); dr = ImageDraw.Draw(sheet)
    for n, (name, o) in enumerate(V.items()):
        im = render(**o).resize((285, 189), Image.NEAREST)
        x, y = (n % 2) * 300 + 7, (n // 2) * 210 + 18
        sheet.paste(im, (x, y)); dr.text((x, y - 14), name, fill=0)
    sheet.save('glass-variants.png')
    render(570, 378, 2, **V['2 as 1, table radius 6']).save('glass.png')
