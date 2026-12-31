"""Exact integer model of the native Boing ball: native.py must match it pixel for pixel.

Units are quarter pixels from the ball's centre: X right, Y down (screen), Z toward the viewer. Unit vectors are
signed bytes scaled to RQ = 88, the radius (22 px).

Per frame:
  1. A (the spin axis), E1, E2 (9 signed bytes) from the path table: the tumble's path is a table, the drawing is
     live.
  2. U[i] = cos(15i) E1 + sin(15i) E2 for i < 12, U[i + 12] = -U[i]. Every product by a fixed constant is a
     ROM table KT[c][b] (rounded half away from 0, so KT[c][-b] = -KT[c][b]).
  3. For each of the 11 edge circles, its 24 points, in the order that keeps the circle's region on the left
     seen from outside:
       parallel l:  P[i] = s_l A + c_l U[i]
       meridian j:  P[i] = cos(15i) U[3j] - sin(15i) A        (P[i + 12] = -P[i])
  4. Each segment with an end in front (Z > 0) is drawn as row toggles. A segment crossing Z = 0 is cut at the
     interpolated point (FT, MT tables), whose limb angle (0..255, anticlockwise from +X seen with Y up) comes
     from ASIN; the cut point becomes LIMB[angle] exactly, so the limb arcs close the region at the same vertex.
     Leaving the front starts an arc, coming back ends one.
  5. The limb is the XOR of the arcs (anticlockwise, start to end) and a constant term. It is walked once round
     with the ends marked in FLIP[256], a piece every LIMBSTEP angles and at each end.
  6. A segment toggles, at each row whose centre Yc = 4 row - 126 is in [Y0, Y1) (ends ordered by Y), the
     column s >> 8, s = 64 X + SOFF stepped by the slope; FINISH XORs each band's bytes along the rows.
"""
import math, os
import numpy as np

W, H = 96, 64
RQ = int(os.environ.get("BOING_RQ", 88))     # radius, quarter pixels (88: the centred demo; the bounce sets less)
NP = 24
NPK = ([12, 24, 24, 24, 24, 24, 12] if RQ > 80 else [12, 12, 24, 24, 24, 12, 12]) + [24] * 4
# points a circle: the small parallels take every other U (67.5; and 45 when the ball is small enough that their
# chords still fit the 32-entry tables)
NF = 96
LIMBSTEP = 4


def r(x): return int(math.floor(x + 0.5))
def rs(x): return int(math.copysign(math.floor(abs(x) + 0.5), x))     # half away from 0: rs(-x) = -rs(x)
def sb(b): return b - 256 if b >= 128 else b


# ---- fixed-constant multiplies: KT[key][b & 255] = rs(c * signed b)
CONSTS = {n: math.sin(math.radians(15 * n)) for n in range(1, 6)}             # sin 15 .. sin 75
CONSTS.update({"s22": math.sin(math.radians(22.5)), "s67": math.sin(math.radians(67.5))})
KEYS = [1, 2, 3, 4, 5, "s22", "s67"]                                          # sin 45 is key 3
KT = {k: [rs(CONSTS[k] * sb(b)) for b in range(256)] for k in KEYS}


def kmul(n, b):
    """sin(15 n) * b for n in 0..6, by the tables."""
    if n == 0: return 0
    if n == 6: return b
    return KT[n][b & 255]


def cmul(i, b):        # cos(15 i) * b, i in 0..11
    if i > 6: return -kmul(i - 6, b)
    return kmul(6 - i, b)


def smul(i, b):        # sin(15 i) * b, i in 0..11
    return kmul(12 - i if i > 6 else i, b)


# (sign of s_l, |s_l| key, c_l key) for the latitudes -67.5 .. 67.5 (None: the factor is 1)
LATS = [(-1, "s67", "s22"), (-1, 3, 3), (-1, "s22", "s67"), (0, None, None), (1, "s22", "s67"), (1, 3, 3), (1, "s67", "s22")]


def lmul(key, b): return b if key is None else KT[key][b & 255]


# ---- clipping and the limb
FT = [[min(16, r(16 * pz / den)) if den else 0 for den in range(32)] for pz in range(32)]        # FT[pz][den]
MT = [[r(f * (d - 64 if d >= 32 else d) / 16) for d in range(64)] for f in range(17)]             # MT[f][d & 63]
ASIN = [min(32, r(math.asin(min(1.0, k / RQ)) * 128 / math.pi)) for k in range(128)]             # 0..32 (an octant)
LX = [r(RQ * math.cos(2 * math.pi * a / 256)) for a in range(256)]
LY = [r(-RQ * math.sin(2 * math.pi * a / 256)) for a in range(256)]                              # Y down


def angle(x, yd):
    """Limb angle 0..255 of (x, Y down), anticlockwise from +X seen with Y up."""
    y = -yd; ax, ay = abs(x), abs(y)
    a = ASIN[ay] if ay <= ax else 64 - ASIN[ax]
    if x >= 0 and y >= 0: return a & 255
    if x < 0 and y >= 0: return (128 - a) & 255
    if x < 0: return (128 + a) & 255
    return (256 - a) & 255


# ---- segments
SLOPE = [[r(64 * dx / dy) if dy else 0 for dx in range(32)] for dy in range(32)]   # SLOPE[dy][|dx|]
ROW0 = [-((-(sb(y) + 126)) // 4) for y in range(256)]                              # ceil((y + 126) / 4)
T0 = [4 * ROW0[y] - 126 - sb(y) for y in range(256)]                               # Yc(ROW0) - y, 0..3
SOFF = 64 * 190 + 255                                                             # column = s >> 8 = ceil((x + 190) / 4)


def toggles_segment(T, x0, y0, x1, y1):
    if y1 < y0: x0, y0, x1, y1 = x1, y1, x0, y0
    r0, r1 = ROW0[y0 & 255], ROW0[y1 & 255]
    if r0 == r1: return
    dx = x1 - x0; sl = SLOPE[y1 - y0][abs(dx)]
    if dx < 0: sl = -sl
    s = (64 * x0 + SOFF + sl * T0[y0 & 255]) & 0xFFFF
    for row in range(r0, r1):
        T[row, s >> 8] ^= True
        s = (s + 4 * sl) & 0xFFFF


def limb_seg(T, a0, a1):
    toggles_segment(T, LX[a0 & 255], LY[a0 & 255], LX[a1 & 255], LY[a1 & 255])


# ---- the tumble path
def orient_bytes(f):
    s = 2 * math.pi * f / 24; p = 2 * math.pi * f / NF
    if RQ == 88: tilt = math.radians(35 + 20 * math.sin(2 * p))
    else:                                                         # the bounce: a wilder tumble, the axis
        p = 2 * p                                                 # sweeping round twice a loop and nodding
        tilt = math.radians(55 + 45 * math.sin(1.5 * p))          # from 10 to 100 degrees
    A = np.array([math.sin(tilt) * math.cos(p), math.cos(tilt), math.sin(tilt) * math.sin(p)])
    u = np.cross(A, [0, 0, 1.0]); u /= np.linalg.norm(u); w = np.cross(A, u)
    E1 = math.cos(s) * u + math.sin(s) * w; E2 = np.cross(A, E1)
    out = []
    for v in (A, E1, E2): out += [r(RQ * v[0]), r(-RQ * v[1]), r(RQ * v[2])]
    return out


def frame_u(Ab, E1b, E2b):
    U = [tuple(cmul(i, E1b[c]) + smul(i, E2b[c]) for c in range(3)) for i in range(12)]
    return U + [tuple(-v for v in u) for u in U]


def circle_points(Ab, U, k):
    """The 24 points (x, y, z) of circle k: 0..6 the parallels, 7..10 the meridians."""
    if k < 7:
        sg, sk, ck = LATS[k]
        sa = [sg * lmul(sk, c) if sg else 0 for c in Ab]
        st = NP // NPK[k]
        return [tuple(sa[c] + lmul(ck, U[st * i][c]) for c in range(3)) for i in range(NPK[k])]
    u = U[3 * (k - 7)]
    half = [tuple(cmul(i, u[c]) - smul(i, Ab[c]) for c in range(3)) for i in range(12)]
    return half + [tuple(-v for v in p) for p in half]


def cut(f_, b_):
    """The limb angle where segment front f_ -> back b_ crosses Z = 0."""
    assert f_[2] - b_[2] < 32 and abs(b_[0] - f_[0]) < 32 and abs(b_[1] - f_[1]) < 32, "past the tables"
    fr = FT[f_[2]][f_[2] - b_[2]]
    mx = f_[0] + MT[fr][(b_[0] - f_[0]) & 63]
    my = f_[1] + MT[fr][(b_[1] - f_[1]) & 63]
    return angle(mx, my)


def render(f, T=None):
    """The toggle bitmap (H, W) of frame f; the picture is its XOR along each row."""
    o = orient_bytes(f)
    Ab, E1b, E2b = o[0:3], o[3:6], o[6:9]
    U = frame_u(Ab, E1b, E2b)
    if T is None: T = np.zeros((H, W), bool)
    state = 1                                    # the limb's term before angle 0
    flip = [0] * 256
    for k in range(11):
        pts = circle_points(Ab, U, k)
        front = [p[2] > 0 for p in pts]
        if all(front):
            if k < 7 and LATS[k][0] < 0: state ^= 1           # its region is outside the polygon: a whole limb too
        elif not any(front):
            if k < 7:
                sg, sk, _ = LATS[k]
                state ^= int(Ab[2] > (sg * lmul(sk, RQ) if sg else 0))   # the region holds the front: A.z > d
            else:
                state ^= int(U[3 * (k - 7) + 6][2] > 0)       # a meridian on the limb: its normal toward us
        start, first_end = None, None
        n = len(pts)
        for i in range(n):
            p, q = pts[i], pts[(i + 1) % n]
            fp, fq = p[2] > 0, q[2] > 0
            if not fp and not fq: continue
            if fp != fq:
                a = cut(p, q) if fp else cut(q, p)
                flip[a] ^= 1
                m = (LX[a], LY[a], 0)
                if fp: q = m; start = a                          # leaving the front: an arc starts
                else:
                    p = m                                        # coming back: it ends
                    if start is not None: state ^= int(start > a); start = None
                    else: first_end = a
            toggles_segment(T, p[0], p[1], q[0], q[1])
        if start is not None and first_end is not None:
            state ^= int(start > first_end)                       # the arc round the walk's starting point
    cur = 0
    for a in range(256):
        if flip[a]:
            if state: limb_seg(T, cur, a)
            state ^= 1; cur = a
        if a % LIMBSTEP == LIMBSTEP - 1:
            if state: limb_seg(T, cur, a + 1)
            cur = a + 1
    return T


def picture(T): return np.logical_xor.accumulate(T, axis=1)[:, :W]


# ---- the ring and the bounce
RINGQ = RQ + 5                     # the black ring's radius, quarter pixels (1.25 px out)


def ring_toggles(T=None):
    """The ring: a filled 64-gon, its toggles (XORed with the ball's, it leaves a black rim)."""
    if T is None: T = np.zeros((H, W + 1), bool)
    pts = [(r(RINGQ * math.cos(2 * math.pi * k / 64)), r(-RINGQ * math.sin(2 * math.pi * k / 64))) for k in range(64)]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]): toggles_segment(T, x0, y0, x1, y1)
    return T


def extent():
    """Rows and columns the centred ball's and ring's toggles can reach."""
    T = ring_toggles()
    rows, cols = np.nonzero(T)
    return rows.min(), rows.max(), cols.min(), cols.max()


def bounce_path(T=8, frac=0.75):
    """(dx, dy) pixel offsets a frame. Gravity points at the floor; the ball travels along it with a fixed speed and
    bounces off it in parabolas of period T frames. When it reaches the wall ahead (at whatever height), that wall
    becomes the floor: bottom (moving right), right (moving up), top (moving left), left (moving down). Its velocity
    resets there: it rebounds straight off the new floor and falls all the way back to it before bouncing on.
    Each leg's speed is chosen so the ball meets the wall ahead at frac of its bounce height, on the way down,
    after one or more whole bounces; then every leg starts the same way and the loop closes."""
    r0, r1, c0, c1 = extent()
    x0, x1 = -c0, W - c1                  # toggles may reach column 96 (never shown, never read)
    y0, y1 = -r0, H - 1 - r1
    rx, ry = x1 - x0, y1 - y0             # room across and up
    hb, hs = 0.9 * ry, 0.6 * rx           # bounce heights: floor at the bottom or top, floor at a side
    ab, as_ = frac * hb, frac * hs        # where the ball meets the wall ahead
    tdown = T * (1 + math.sqrt(1 - frac)) / 2                     # when a bounce falls back to frac of its height
    legs = [((x0, y1), (1, 0), (0, -1), rx, hb, as_), ((x1, y1), (0, -1), (-1, 0), ry, hs, ab),
            ((x1, y0), (-1, 0), (0, 1), rx, hb, as_), ((x0, y0), (0, 1), (1, 0), ry, hs, ab)]
    out = []
    for (cx, cy), (ux, uy), (nx, ny), room, hh, start in legs:
        k = 1 if room > 40 else 1                                 # whole bounces before the one that meets the wall
        n = round(k * T + tdown)                                  # frames on this leg
        v = (room - start) / (k * T + tdown)
        for t in range(n):
            ph = (t / T) % 1.0; h = 4 * hh * ph * (1 - ph)
            al = start + v * t
            out.append((r(cx + ux * al + nx * h), r(cy + uy * al + ny * h)))
    return out


def shifted(T, dx, dy):
    """T (H, W + 1) moved by dx columns and dy rows (nothing falls off: the path keeps it on screen)."""
    S = np.zeros_like(T)
    rows, cols = np.nonzero(T)
    S[rows + dy, cols + dx] = True
    return S


def screen(k, path):
    """Frame k of the bounce: the spin's frame k mod NF at the path's position k mod len(path)."""
    T = np.zeros((H, W + 1), bool); render(k % NF, T); ring_toggles(T)
    dx, dy = path[k % len(path)]
    return picture(shifted(T, dx, dy))


if __name__ == "__main__":
    import model as M
    bad = []
    for f in range(NF):
        img = picture(render(f)); ins, c = M.exact(f); bad.append(int((img != c)[ins].sum()))
    print("mismatch vs exact: mean", np.mean(bad), "max", max(bad))
