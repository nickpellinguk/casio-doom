"""Vector circles and ellipses: the integer model the native code mirrors.

One quadrant is generated as a list of step codes (bit 0: x moves out by 1, bit 1: y moves in by 1), from (0, ry)
to (rx, 0); it is then walked four times, mirrored, from the centre's top and bottom. Circles: the midpoint
(Bresenham) octant, mirrored about the diagonal into the quadrant. Ellipses: the midpoint ellipse in two regions
(x-major while the edge is flat, then y-major), all in integers (scaled by 4). Each pixel is plotted once (the
quadrants' shared axis points are skipped by two of them), so shapes XOR exactly.
"""
import numpy as np

W, H = 96, 64


def circle_octant(r):
    """Points of the midpoint circle's first octant, (0, r) to the diagonal (x <= y)."""
    x, y, d = 0, r, 1 - r
    pts = [(x, y)]
    while x < y:
        if d < 0: d += 2*x + 3
        else: d += 2*(x - y) + 5; y -= 1
        x += 1
        pts.append((x, y))
    return [p for p in pts if p[0] <= p[1]]


def circle_codes(r):
    O = circle_octant(r)
    F = [1 | (2 if O[i][1] != O[i + 1][1] else 0) for i in range(len(O) - 1)]
    x, y = O[-1]
    J = [] if x == y else [3]                            # the junction: (x, x + 1) -> (x + 1, x)
    return F + J + [2 | (c >> 1) for c in reversed(F)]


def ellipse_codes(rx, ry):
    """The midpoint ellipse's quadrant, (0, ry) to (rx, 0), as step codes (all arithmetic in integers, x4)."""
    a2, b2 = rx*rx, ry*ry
    x, y = 0, ry
    codes = []
    d = 4*b2 - 4*a2*ry + a2                              # 4 (b2 - a2 ry + a2 / 4)
    dx, dy = 0, 2*a2*y                                   # 2 b2 x, 2 a2 y
    while dx < dy:                                       # region 1: x moves every step
        if d < 0:
            x += 1; dx += 2*b2; d += 4*(dx + b2); codes.append(1)
        else:
            x += 1; y -= 1; dx += 2*b2; dy -= 2*a2; d += 4*(dx - dy + b2); codes.append(3)
    # region 2: y moves every step; d2 = b2 (x + 1/2)^2 + a2 (y - 1)^2 - a2 b2, x4
    d = b2*(2*x + 1)**2 + 4*a2*(y - 1)**2 - 4*a2*b2
    while y > 0:
        if d > 0:
            y -= 1; dy -= 2*a2; d += 4*(a2 - dy); codes.append(2)
        else:
            y -= 1; x += 1; dx += 2*b2; dy -= 2*a2; d += 4*(dx - dy + a2); codes.append(3)
    codes += [1]*(rx - x)                                # thin ellipses stop short of the tip: close it along the axis
    return codes


def quadrant_points(codes, rx, ry):
    x, y = 0, ry; pts = [(x, y)]
    for c in codes:
        x += c & 1; y -= c >> 1; pts.append((x, y))
    assert pts[-1] == (rx, 0), (pts[-1], rx)
    return pts


def plot_shape(img, cx, cy, rx, ry, codes=None):
    """XOR the shape into img (H x W, 1 = ink), each pixel once; off-screen pixels are dropped."""
    if codes is None: codes = circle_codes(rx) if rx == ry else ellipse_codes(rx, ry)
    pts = quadrant_points(codes, rx, ry)
    nz = next(k for k, p in enumerate(pts) if p[1] == 0)   # the first point on the x axis
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        for k, (x, y) in enumerate(pts):
            if sx < 0 and k == 0: continue               # (0, ry): the +x quadrants have it
            if sy < 0 and k >= nz: break                 # the axis (y = 0): the top quadrants have it
            px, py = cx + sx*x, cy - sy*y
            if 0 <= px < img.shape[1] and 0 <= py < img.shape[0]: img[py, px] ^= 1
    return img


# ---------------------------------------------------------------- checks against the textbook versions

def textbook_circle(r):
    s = set(); x, y, d = 0, r, 1 - r
    while x <= y:
        for a, b in ((x, y), (y, x)):
            for sa in (1, -1):
                for sb in (1, -1): s.add((sa*a, sb*b))
        if d < 0: d += 2*x + 3
        else: d += 2*(x - y) + 5; y -= 1
        x += 1
    return s


def textbook_ellipse(rx, ry):
    """The float midpoint ellipse (the usual published form)."""
    s = set(); x, y = 0, ry
    a2, b2 = rx*rx, ry*ry
    def add(x, y):
        for sa in (1, -1):
            for sb in (1, -1): s.add((sa*x, sb*y))
    d1 = b2 - a2*ry + 0.25*a2; dx, dy = 2*b2*x, 2*a2*y
    while dx < dy:
        add(x, y)
        if d1 < 0: x += 1; dx += 2*b2; d1 += dx + b2
        else: x += 1; y -= 1; dx += 2*b2; dy -= 2*a2; d1 += dx - dy + b2
    d2 = b2*(x + 0.5)**2 + a2*(y - 1)**2 - a2*b2
    while y >= 0:
        add(x, y)
        if d2 > 0: y -= 1; dy -= 2*a2; d2 += a2 - dy
        else: y -= 1; x += 1; dx += 2*b2; dy -= 2*a2; d2 += dx - dy + a2
    return s


def check():
    for r in range(0, 70):
        codes = circle_codes(r); pts = quadrant_points(codes, r, r)
        mine = {(sx*x, sy*y) for x, y in pts for sx in (1, -1) for sy in (1, -1)}
        assert mine == textbook_circle(r), r
        img = plot_shape(np.zeros((200, 200), np.uint8), 100, 100, r, r, codes)   # each pixel once
        assert img.sum() == len(mine), r
    for rx in range(1, 60):
        for ry in range(1, 45):
            codes = ellipse_codes(rx, ry); pts = quadrant_points(codes, rx, ry)
            mine = {(sx*x, sy*y) for x, y in pts for sx in (1, -1) for sy in (1, -1)}
            tb = textbook_ellipse(rx, ry)
            assert tb <= mine and all(y == 0 for x, y in mine - tb), (rx, ry)   # (plus the closed tips)
            img = plot_shape(np.zeros((200, 200), np.uint8), 100, 100, rx, ry, codes)
            assert img.sum() == len(mine), (rx, ry)
    print("circles r 0..69: the textbook pixel sets; ellipses up to 59 x 44: the textbook sets with their tips closed; each pixel once")


if __name__ == "__main__":
    check()


def ellipse_codes_adds(rx, ry):
    """ellipse_codes with additions only, as the native generator does it: E = 4 dx + 1 and F = 4 dy (dx, dy even,
    so E < F is dx < dy), region 2's start value tracked through region 1 (x: + 4 dx + 8 b2; y: - 4 dy + 12 a2), d
    offset by 2^31 so its sign tests are unsigned compares. The squares come from a table; a2 ry by ry additions."""
    B = 1 << 31
    a2, b2 = rx*rx, ry*ry
    C1, K1, C2, K2, K3 = 4*b2, 8*b2, 4*a2, 8*a2, 12*a2
    H = 0
    for _ in range(ry): H += C2                            # 4 a2 ry
    F = 2*H; E0 = 1; Ex = 0                               # F = 4 dy; E0 = 4 dx + 1; Ex = 4 dx
    D = B + C1 - H + a2                                   # 4 (b2 - a2 ry + a2 / 4)
    D2 = B + b2 - F + C2                                  # region 2's value at (0, ry)
    x, y, codes = 0, ry, []
    def xmove(track):
        nonlocal D2, E0, Ex, x
        if track: D2 += Ex + K1
        E0 += K1; Ex += K1; x += 1
    def ymove(track):
        nonlocal D2, F, y
        if track: D2 += -F + K3
        F -= K2; y -= 1
    while not F < E0:                                     # dx < dy
        if D < B:                                         # d < 0
            xmove(True); D += E0 + C1 - 1; codes.append(1)
        else:
            xmove(True); ymove(True); D += E0 - F + C1 - 1; codes.append(3)
    D = D2
    while y > 0:
        if D >= B + 1:                                    # d > 0
            ymove(False); D += C2 - F; codes.append(2)
        else:
            xmove(False); ymove(False); D += E0 - F + C2 - 1; codes.append(3)
    return codes + [1]*(rx - x)


def check_adds():
    for rx in range(1, 65):
        for ry in range(1, 65):
            assert ellipse_codes_adds(rx, ry) == ellipse_codes(rx, ry), (rx, ry)
    print("additions-only ellipse generator: identical codes for 1..64 x 1..64")


# ---------------------------------------------------------------- rotated ellipses: sine-table polygons
#
# An ellipse (semi-axes a, b <= 63) turned by phi (0..255 = a whole turn) is a polygon of N = 32 vertices,
# k stepping round a 256-entry sine table S (x128, clamped to 127). The ellipse is
# the sum of two circles turning opposite ways, radii (a + b) / 2 and (a - b) / 2 (see ellipse_poly), so the
# coefficients are exact integers and each vertex is four table products. The second half of the vertices is
# the first's mirror through the centre (k + 128: -dx, -dy). Every product is a quarter-square one,
# p q = f(p + q) - f(p - q), f(n) = n^2 / 4 on |n| <= 253. The sides are Bresenham lines without their last
# pixel, so each vertex is drawn once.

S = [max(-127, min(127, round(128*np.sin(2*np.pi*k/256)))) for k in range(256)]
QSQ = [n*n//4 for n in range(254)]


def qmul(p, q):
    return QSQ[abs(p + q)] - QSQ[abs(p - q)]


def poly_step(a, b): return 8


def ellipse_poly(cx, cy, a, b, phi):
    """Two counter-rotating circles: with P = a + b, Q = a - b (exact),
    dx = (P cos(k + phi) + Q cos(k - phi)) / 2,  dy = (P sin(k + phi) - Q sin(k - phi)) / 2."""
    P, Q = a + b, a - b
    st = poly_step(a, b)
    half = []
    for k in range(0, 128, st):
        u, v = (k + phi) & 255, (k - phi) & 255
        half.append(((qmul(P, S[(u + 64) & 255]) + qmul(Q, S[(v + 64) & 255]) + 128) >> 8,
                     (qmul(P, S[u]) - qmul(Q, S[v]) + 128) >> 8))
    return [(cx + dx, cy - dy) for dx, dy in half] + [(cx - dx, cy + dy) for dx, dy in half]


def line_pixels(x0, y0, x1, y1):
    """Bresenham from (x0, y0) towards (x1, y1), without the last pixel."""
    dx, dy = abs(x1 - x0), abs(y1 - y0); sx, sy = (1 if x1 >= x0 else -1), (1 if y1 >= y0 else -1)
    ymaj = dy > dx
    maj, mnr = (dy, dx) if ymaj else (dx, dy)
    e = maj >> 1; x, y = x0, y0; out = []
    for _ in range(maj):
        out.append((x, y))
        e -= mnr
        if e < 0:
            e += maj
            if ymaj: x += sx
            else: y += sy
        if ymaj: y += sy
        else: x += sx
    return out


def plot_poly(img, vs):
    for i in range(len(vs)):
        for px, py in line_pixels(*vs[i], *vs[(i + 1) % len(vs)]):
            if 0 <= px < img.shape[1] and 0 <= py < img.shape[0]: img[py, px] ^= 1
    return img


def check_poly():
    worst, holes = 0.0, 0
    for a in range(1, 64, 3):
        for b in range(1, 64, 4):
            for phi in range(0, 256, 9):
                vs = ellipse_poly(0, 0, a, b, phi)
                t = 2*np.pi*phi/256
                for x, y in vs:      # how far each vertex is off the true ellipse
                    u, v = x*np.cos(t) - y*np.sin(t), x*np.sin(t) + y*np.cos(t)
                    r = np.hypot(u/a, v/b); worst = max(worst, abs(r - 1)*min(a, b) if r else 0)
                pix = [p for i in range(len(vs)) for p in line_pixels(*vs[i], *vs[(i + 1) % len(vs)])]
                holes += len(pix) - len(set(pix))
    print(f"polygon ellipses: vertices within {worst:.2f} px (along the minor axis) of the true curve; "
          f"pixels hit twice (XOR holes) over the sweep: {holes}")
