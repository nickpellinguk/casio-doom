#!/usr/bin/env python3
"""Desk lamps and balls: a 2D vector-art short drawn in real time on the fx-7000G, from external ROM.

An original homage to the idea of a playful desk lamp. Each lamp is a rig: a base, two arm rods
and a shade, posed per frame by a few bytes (base position, base tilt, two arm angles, shade
angle). Every rig point is its parent plus r (cos, sin) of (bone angle + a fixed offset), read from
a quarter-scale-free sine table for that radius: no multiplies, straight-line lookups.

Drawing is the edge-flag fill from examples/solids: each polygon edge toggles one pixel per row in
a band buffer, and a running xor along each band (8 bytes at a time) fills it while it streams to
the LCD. Shapes therefore combine by xor: the black shade gets a white bulb mouth by drawing the
mouth polygon inside it, and overlapping rods leave small white hinge pins at the joints.

The integer model here and the native code match bit for bit.
"""
import math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples", "solids")]
import extrom
from asm import Asm, CMD, DAT
import solids as S

BIT = S.BIT
FLOOR = 60                     # floor row (base bottom)
XB = 127                       # x bias: column = high byte of the 8.8 x

# ---------------------------------------------------------------- the rig
# A part's points are (u, v) in pixels in the part's frame: u along its angle, v to its left (up
# when the angle is 0). A rig point is (parent point, bone, r, alpha): parent + r dir(bone + alpha).
BASE = [(-11, 0), (11, 0), (7, 5), (-7, 5)]
SHADE = [(-5, -2), (-1, -3), (11, -8), (11, 8), (-1, 3), (-5, 2)]
MOUTH = [(8, -5), (10.5, -6.5), (10.5, 6.5), (8, 5)]
L1, L2, ROD = 18, 15, 1.0      # arm lengths, rod half-thickness


def polar(u, v):
    r = math.hypot(u, v)
    return r, round(math.atan2(v, u)*128/math.pi) & 255


class Rig:
    """Points (index, parent, bone, radius, alpha) in evaluation order; bones: 0 base tilt, 1 lower
    arm, 2 upper arm, 3 shade. Point 0 is the base origin (from the pose). Polygons index points."""
    def __init__(self, scale=1.0, arms=(L1, L2)):
        """scale: base, rods and shade; arms: arm lengths in pixels (unscaled)."""
        self.pts, self.polys, self.radii = [None], [], []
        def add(parent, bone, u, v):
            r, al = polar(u*scale, v*scale)
            q = round(r*4)/4                                # radii on a quarter-pixel grid
            if q not in self.radii: self.radii.append(q)
            self.pts.append((parent, bone, q, al)); return len(self.pts) - 1
        base = [add(0, 0, u, v) for u, v in BASE]
        j0 = add(0, 0, 0, 5)
        j1 = add(j0, 1, arms[0]/scale, 0)
        j2 = add(j1, 2, arms[1]/scale, 0)
        rod = lambda a, b, bone: [add(a, bone, 0, -ROD), add(b, bone, 0, -ROD), add(b, bone, 0, ROD), add(a, bone, 0, ROD)]
        r1, r2 = rod(j0, j1, 1), rod(j1, j2, 2)
        shade = [add(j2, 3, u, v) for u, v in SHADE]
        mouth = [add(j2, 3, u, v) for u, v in MOUTH]
        self.polys = [base, r1, r2, shade, mouth]


def table(r):
    """r sin(2 pi t / 256) in 8.8 pixels, 16-bit."""
    return [round(r*256*math.sin(2*math.pi*t/256)) & 0xFFFF for t in range(256)]


def points(rig, pose, T):
    """pose = (x 8.8 incl. bias, y 8.8, tilt, arm1, arm2, shade). Screen y grows downwards."""
    x0, y0, *ang = pose
    P = [(x0 & 0xFFFF, y0 & 0xFFFF)]
    for parent, bone, r, al in rig.pts[1:]:
        t = T[r]; a = (ang[bone] + al) & 255
        x, y = P[parent]
        P.append(((x + t[(a + 64) & 255]) & 0xFFFF, (y - t[a]) & 0xFFFF))
    return P


BALLTAB = None


def frame(rigs, poses):
    global BALLTAB
    BALLTAB = BALLTAB or BallSprite.table()
    buf = [[0]*256 for _ in range(8)]   # columns 96-255: off screen, never shown
    for rig, pose in zip(rigs, poses):
        if rig is BallSprite:
            t = BALLTAB[32*pose[1]:]
            for band in (0, 1):
                for c in range(16): buf[6 + band][pose[0] + c] ^= t[16*band + c]
            continue
        T = {r: table(r) for r in rig.radii}
        P = points(rig, pose, T)
        for poly in rig.polys:
            for k in range(len(poly)):
                edge8(buf, P[poly[k]], P[poly[(k + 1) % len(poly)]])
    img = [[0]*96 for _ in range(64)]
    for band in range(8):
        acc = 0
        for c in range(96):
            acc ^= buf[band][c]
            for r in range(8):
                if acc & BIT[r]: img[band*8 + r][c] = 1
    return img


# ---------------------------------------------------------------- edges, in whole pixels
def edge8(buf, A_, B_):
    """Toggle one pixel per row from the top vertex's row (exclusive of the bottom one). Vertices snap
    to whole pixels (the high bytes); x steps by q = |dx| // |n| a row plus a Bresenham carry from the
    remainder, all in 8 bits."""
    (ax, ay), (bx, by) = [(p[0] >> 8, p[1] >> 8) for p in (A_, B_)]
    n = (by - ay) & 0xFF
    if n == 0: return
    if n & 0x80: n, dx, x, row = -n & 0xFF, (ax - bx) & 0xFF, bx, by
    else: dx, x, row = (bx - ax) & 0xFF, ax, ay
    sg = 1
    if dx & 0x80: dx, sg = -dx & 0xFF, 0xFF
    q, r = divmod(dx, n)
    q = -q & 0xFF if sg == 0xFF else q
    e = (256 - n) & 0xFF                          # err - n, so that err >= n shows as a carry
    for rr in range(row, row + n):
        buf[(rr & 0xFF) >> 3][x] ^= BIT[rr & 7]
        e += r
        if e > 255: e = (e - 256 - n) & 0xFF; x = (x + sg) & 0xFF
        x = (x + q) & 0xFF


def emit_edge8(a):
    """Native edge8, at label "edge": A in bank 0 $18-$1B (x lo, x hi, y lo, y hi), B in $1C-$1F; uses
    the high bytes only. One 7-step divmod per edge (|dx| < 128), then per row: toggle, err += r and
    x += q, plus the sign on the carry. Labels R0-R7 for ROWT."""
    a.label("edge")
    a.movrr(0x44, 0x1F); a.subrr(0x44, 0x1B); a.an(0x44, 0xFF); a.jmp("eret", cc="NZ", neg=True)   # n
    a.movrr(0x40, 0x1D); a.subrr(0x40, 0x19)                                    # dx
    a.movrr0(0x15, 0x44); a.movrr(0x4F, 0x15); a.an(0x4F, 0x80); a.jmp("eA", cc="NZ", neg=True)
    a.inv(0x44); a.sb(0x44, 0xFF); a.inv(0x40); a.sb(0x40, 0xFF)                # B on top
    a.movrr(0x57, 0x1D); a.movrr(0x4A, 0x1F); a.jmp("eS")
    a.label("eA"); a.movrr(0x57, 0x19); a.movrr(0x4A, 0x1B)
    a.label("eS")
    a.movrr0(0x16, 0x4A); a.movrr0(0x12, 0x44); a.movrr0(0x03, 0x44)            # top row, |n|, n
    a.ld0(0x07, 1); a.ld(0x45, 0)
    a.movrr0(0x15, 0x40); a.movrr(0x4F, 0x15); a.an(0x4F, 0x80); a.jmp("ep", cc="NZ", neg=True)
    a.inv(0x40); a.sb(0x40, 0xFF); a.ld0(0x07, 0xFF); a.ld(0x45, 1)              # |dx|, sign
    a.label("ep")
    a.movrr0(0x04, 0x40); a.movrr(0x4B, 0x04); a.subrr(0x4B, 0x03)               # steep: q 0, r |dx|
    a.jmp("dv", cc="C", neg=True); a.ld0(0x06, 0); a.jmp("qr")
    a.label("dv")
    a.ld(0x4B, 0); a.rou(0x40)                       # bit 7 is 0: 7 steps; borrow = inverted bit
    for i in range(7):
        a.rou(0x40); a.rou(0x4B); a.subrr(0x4B, 0x03)
        a.jmp(f"dq{i}", cc="C", neg=True); a.addrr(0x4B, 0x03); a.stc()
        a.label(f"dq{i}")
    a.rou(0x40); a.inv(0x40); a.an(0x40, 0x7F)        # q; remainder in $4B
    a.an(0x45, 0xFF); a.jmp("qp", cc="NZ", neg=True); a.inv(0x40); a.sb(0x40, 0xFF)
    a.label("qp"); a.movrr0(0x06, 0x40); a.movrr0(0x04, 0x4B)                    # q, r (bank 0)
    a.label("qr")
    a.ld(0x56, 0); a.subrr(0x56, 0x03)                                          # err - n
    a.ld(0x78, ROWT >> 8); a.ld_ro(0x7A, 0x16)                # buffer page of the top row
    a.ld(0x78, (ROWT >> 8) + 1); a.ld_ro(0x4C, 0x16); a.movrr0(0x14, 0x4C)
    a.ld(0x78, (ROWT >> 8) + 2); a.ld_ro(0x4D, 0x16)
    a.movrr0(0x13, 0x7A); a.movrr(0x78, 0x13); a.ld0(0x38, 1)
    a.movrr(0x4E, 0x12)                                       # rows
    a.ijmp(0x14, 0x4D)
    for k in range(8):
        a.label(f"R{k}")
        a.movrr0(0x3A, 0x57); a.ld_ro(0x5D, 0x3A); a.xr(0x5D, BIT[k]); a.st_inc(0x5D, 2)
        a.addrr(0x56, 0x04); a.jmp(f"nc{k}", cc="C", neg=True); a.subrr(0x56, 0x03); a.addrr(0x57, 0x07)
        a.label(f"nc{k}"); a.addrr(0x57, 0x06)
        a.sb(0x4E, 1); a.jmp("wdone", cc="NZ", neg=True)
    a.sb(0x78, 0xFF); a.sb(0x7A, 0xFF); a.jmp("R0")
    a.label("wdone"); a.ld0(0x38, 0)
    a.label("eret"); a.rtn()


# ---------------------------------------------------------------- animation
class Ball:
    """A ball: a disc of NB points about the pose origin, plus a white spot that rolls with it
    (bone 0 = spin; the spot's own points use bone 1, posed at 0, so the spot stays round)."""
    NB = 10
    def __init__(self, r=4.5):
        self.pts, self.radii = [None], []
        def add(parent, bone, rad, al):
            q = round(rad*4)/4
            if q not in self.radii: self.radii.append(q)
            self.pts.append((parent, bone, q, al & 255)); return len(self.pts) - 1
        rim = [add(0, 0, r, round(256*k/self.NB)) for k in range(self.NB)]
        c = add(0, 0, r*0.5, 0)
        spot = [add(c, 1, 1.5, 64*k + 32) for k in range(4)]
        self.polys = [rim, spot]


class BallSprite:
    """A striped ball, pre-rendered: NP roll phases of a D x D ball (black outline, a black stripe band
    through the centre, side-on to the viewer), stored as edge flags (each column xor its left
    neighbour) for bands 6 and 7, 16 columns each. The ball sits on the floor, so its rows are fixed:
    drawing it is 4 x (8-byte load, xrm, store). Pose: (column, phase)."""
    NP, D, TOP = 32, 12, 48
    pts, polys, radii = [], [], []

    @classmethod
    def image(cls, ph):
        D, r = cls.D, cls.D/2
        th = 2*math.pi*ph/cls.NP
        tilt = math.radians(0)
        n = (math.cos(tilt), 0.0, math.sin(tilt))                 # stripe plane normal, at phase 0
        img = [[0]*D for _ in range(D)]
        for y in range(D):
            for x in range(D):
                u, v = (x + 0.5 - r)/r, (y + 0.5 - r)/r
                d2 = u*u + v*v
                if d2 >= 1: continue
                if d2 > (1 - 1.1/r)**2: img[y][x] = 1; continue  # outline
                w = math.sqrt(1 - d2)
                cu, sv = math.cos(-th), math.sin(-th)               # undo the roll (about the view axis)
                pu, pv = u*cu - v*sv, u*sv + v*cu
                if abs(pu*n[0] + pv*n[1] + w*n[2]) < 0.3: img[y][x] = 1
        return img

    @classmethod
    def table(cls):
        """Per phase: band 6 then band 7, 16 bytes each (edge flags)."""
        out = bytearray()
        for ph in range(cls.NP):
            img = cls.image(ph)
            cols = []
            for x in range(16):
                c = 0
                for y in range(cls.D):
                    if x < cls.D and img[y][x]: c |= 1 << y
                cols.append(c)
            flags = [cols[x] ^ (cols[x - 1] if x else 0) for x in range(16)]
            for band in (0, 1):
                out += bytes(sum(BIT[k] for k in range(8) if (f >> (8*band + k)) & 1) for f in flags)
        return bytes(out)


BIG_HOP = ((0, 100, 15, -60),                     # rest: tilt, arm1, arm2, shade
           (6, 122, -12, -95),                     # crouch
           (-8, 84, 48, -20),                      # spring
           (-3, 98, 25, -50),                      # fly
           (5, 118, -5, -85))                      # land
SMALL_HOP = ((0, 96, 40, -50),                    # short arms: a shallower fold, the head bobs
             (5, 108, 18, -78),
             (-6, 86, 58, -18),
             (-2, 92, 48, -40),
             (4, 104, 26, -70))


def hop_pose(t, x, poses=None):
    """One hop cycle, t in 0..1: crouch, spring, fly, land. Angles in degrees (0 = right, 90 = up),
    facing right: lower arm up and a little back, upper arm forward, shade pointing down ahead.
    Returns (x, lift, tilt, arm1, arm2, shade) in pixels and degrees."""
    def ease(a, b, u): u = max(0.0, min(1.0, u)); return a + (b - a)*(3*u*u - 2*u*u*u)
    REST, CROUCH, SPRING, FLY, LAND = poses or BIG_HOP
    keys = [(0.0, REST, 0), (0.22, CROUCH, 0), (0.36, SPRING, 0), (0.58, FLY, 1), (0.8, LAND, 0), (1.0, REST, 0)]
    for (t0, p0, l0), (t1, p1, l1) in zip(keys, keys[1:]):
        if t0 <= t <= t1: break
    u = (t - t0)/(t1 - t0)
    tilt, arm1, arm2, shade = (ease(a, b, u) for a, b in zip(p0, p1))
    lift = 16*math.sin(math.pi*(t - 0.36)/(0.8 - 0.36)) if 0.36 < t < 0.8 else 0.0
    return x, lift, tilt, arm1, arm2, shade


def sequence(nhops=2, per=24, x0=32, dx=14):
    """Hops to the right and back: per frames a hop; poses as bytes."""
    out = []
    xs = [x0 + dx*i for i in range(nhops + 1)]
    path = list(zip(xs, xs[1:])) + list(zip(xs[::-1], xs[::-1][1:]))
    for a, b in path:
        flip = b < a
        for k in range(per):
            t = k/per
            x = a + (b - a)*max(0.0, min(1.0, (t - 0.3)/0.55))
            _, lift, tilt, arm1, arm2, shade = hop_pose(t, x)
            if flip:                # facing left: mirror the angles
                tilt, arm1, arm2, shade = -tilt, 180 - arm1, 180 - arm2, 180 - shade
            q = lambda d: round(d*256/360) & 255
            out.append((round(x*256) + XB, round((FLOOR - lift)*256), q(tilt), q(arm1), q(arm2), q(shade)))
    return out


def scene(n=120):
    """Big lamp watching, small lamp hopping after a rolling ball. Returns per-rig pose lists."""
    q = lambda d: round(d*256/360) & 255
    P = lambda x, y, *ang: (round(x*256) + XB, round(y*256), *(q(a) for a in ang))
    small, big, ball = Rig(0.84, arms=(11, 10)), Rig(1.2, arms=(28, 24)), BallSprite   # tall parent, squat child (film scale)
    # ball: rolls in from the right and slows to x 86 by frame 40, is bumped at 88, rolls off right
    def bx(f):
        if f < 40: u = f/40; return 114 - 28*(1 - (1 - u)**2)
        if f < 88: return 86
        u = (f - 88)/32; return 86 + 24*(1 - (1 - u)**2)
    sb, ss, sl = [], [], []
    for f in range(n):
        x = bx(f)
        sl.append((round(x - BallSprite.D/2), round(x/(BallSprite.D/2)*BallSprite.NP/(2*math.pi)) % BallSprite.NP))
        # big lamp at x 15: rest pose, shade turning to follow the ball
        look = -60 + max(-20, min(25, (x - 86)*0.6))
        sb.append(P(15, FLOOR, 0, 100, 15, look))
        # small lamp: waits at 48, then two hops (24 frames each) to 62
        if 40 <= f < 88:
            k, t = divmod(f - 40, 24); a, b = 48 + 7*k, 55 + 7*k
            hx = a + (b - a)*max(0.0, min(1.0, (t/24 - 0.3)/0.55))
            _, lift, tilt, a1, a2, sh = hop_pose(t/24, hx, SMALL_HOP); lift *= 0.8
        else:
            hx = 48 if f < 40 else 62; tilt, a1, a2, sh = SMALL_HOP[0]; lift = 0; sh += 12 if f < 40 else 0
        ss.append(P(hx, FLOOR - lift, tilt, a1, a2, sh))
    return [big, small, ball], [sb, ss, sl]


def tween(keys, f):
    """keys: [(frame, (values...))], eased (smoothstep) between neighbours, held past the ends."""
    if f <= keys[0][0]: return keys[0][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f <= f1:
            u = (f - f0)/(f1 - f0); u = u*u*(3 - 2*u)
            return tuple(a + (b - a)*u for a, b in zip(v0, v1))
    return keys[-1][1]


def shot1():
    """Shot 1: Sr sits just left of centre, facing right. A ball rolls in and stops by its base; Sr
    looks down at it, puzzled, arches forward to peer off into the distance to the right, pulls its
    head back, confused, then leans down and flicks the ball gently away to the right."""
    q = lambda d: round(d*256/360) & 255
    P = lambda x, y, *ang: (round(x*256) + XB, round(y*256), *(q(a) for a in ang))
    sr = Rig(1.2, arms=(28, 24))
    REST, LOOK, PEER, BACK, DOWN = (0, 100, 15, -60), (0, 100, 0, -95), (-4, 78, 28, -5), (3, 112, 30, -40), (0, 95, -17, -80)
    keys = [(0, REST), (30, REST),
            (40, LOOK), (52, LOOK), (56, (0, 100, 0, -86)), (61, LOOK), (66, LOOK),          # puzzled
            (80, PEER), (86, (-4, 78, 30, 2)), (93, PEER), (97, PEER),                       # peer away
            (104, BACK), (108, (3, 112, 30, -30)), (112, (3, 112, 30, -50)), (116, BACK), (122, BACK),
            (136, DOWN), (141, (0, 96, -15, -96)),                                          # lean down, wind up
            (144, (0, 98, -8, -38)), (160, REST), (176, REST)]                             # flick, settle
    def bx(f):
        if f < 26: u = f/26; return 114 - 52*(1 - (1 - u)**2)
        if f < 143: return 62
        u = min(1.0, (f - 143)/30); return 62 + 54*(1 - (1 - u)**2)
    S_, B_ = [], []
    for f in range(176):
        S_.append(P(40, FLOOR, *tween(keys, f)))
        x = bx(f)
        B_.append((round(x - BallSprite.D/2), round(x/(BallSprite.D/2)*BallSprite.NP/(2*math.pi)) % BallSprite.NP))
    return [sr, BallSprite], [S_, B_]


def previs(rigs, seqs, path, ms=125):
    """Render the model straight to a GIF (no emulator): quick timing checks."""
    from PIL import Image
    out = []
    for k in range(len(seqs[0])):
        img = frame(rigs, [sq[k] for sq in seqs])
        im = Image.new("L", (96, 64), 200)
        im.putdata([40 if v else 200 for row in img for v in row])
        out.append(im.resize((288, 192), Image.NEAREST).convert("P"))
    out[0].save(path, save_all=True, append_images=out[1:], duration=ms, loop=0)


# ---------------------------------------------------------------- native
CODE, EDGE = 0x8000, 0xB140
TAB = 0x1000                   # per radius: r sin, lo page then hi page
ROWT = S.ROWT                  # per row: buffer page, walk entry lo, hi (the shared edge walker reads it here)
FTAB = 0xB400                  # poses: x lo, x hi, y lo, y hi, tilt, arm1, arm2, shade
BUF = S.BUF
BALLT = 0x0400                 # ball sprite: 32 phases x 2 bands x 16 edge-flag bytes
VREC = 0x4A00                  # rig points: x lo, x hi, y lo, y hi


def build_code(rigs, nf, start=0, loop=True):
    """Per frame: read each rig's pose, compute its points, walk its polygons' edges, then fill and stream.
    bank1 $6A/$6B pose pointer, $69 frames left."""
    a = Asm(CODE)
    radii = sorted({r for rig in rigs for r in rig.radii})
    page = lambda t, hi: (TAB >> 8) + 2*radii.index(t) + hi
    def tob0(d0, s1): a.movrr0(d0, s1); a.movrr0(d0 + 1, s1 + 1)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(8): a.ld(0x70 + k, 0)
    for b in range(8):                                        # clear the edge-flag buffer
        a.ldw(2, (BUF + b)*256); a.ld(0x47, 12)
        a.label(f"clr{b}"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp(f"clr{b}", cc="NZ")
    p0 = FTAB + 8*len(rigs)*start                         # 8 bytes a rig a frame
    a.ld(0x6A, p0 & 0xFF); a.ld(0x6B, p0 >> 8); a.ld(0x69, nf - start)
    a.label("A")
    a.ld0(0x38, 0); a.ld0(0x02, 0)                            # I0 lo for lookups; slope cache empty
    base = 0
    for rig in rigs:
        a.movrr0(0x39, 0x6A); a.movrr0(0x1E, 0x6B); a.movrr(0x79, 0x1E)
        a.ldm(0x20, 0x27, ireg=1, bank1=False)                # pose
        a.movrr(0x6A, 0x39); a.movrr0(0x1E, 0x79); a.movrr(0x6B, 0x1E)
        if rig is BallSprite:                                 # pose: x, x+1, table lo, hi
            a.movrr(0x5E, 0x22); a.movrr0(0x39, 0x5E); a.movrr(0x79, 0x23)
            for band in (6, 7):
                a.movrr(0x5E, 0x21); a.movrr0(0x38, 0x5E); a.movrr(0x5E, 0x20); a.movrr0(0x3A, 0x5E)
                a.ld(0x78, BUF + band); a.ld(0x7A, BUF + band)
                for g in range(2):
                    a.ldm(0x48, 0x4F, ireg=1); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
                    a.xrm(0x48, 0x08); a.stm(0x48, 0x4F, ireg=2)
            continue
        adr = VREC + 4*base - 1
        a.ld0(0x3A, adr & 0xFF); a.ld(0x7A, adr >> 8)
        for k in range(4): a.movrr(0x58 + k, 0x20 + k)
        a.stm(0x58, 0x5B, ireg=2)
        for parent, bone, r, al in rig.pts[1:]:
            a.ldw(1, VREC + 4*(base + parent)); a.ldm(0x58, 0x5B, ireg=1, bank1=True)
            for off, op, acc in ((64, a.addm, 0x58), (0, a.subm, 0x5A)):
                a.ld(0x40, (al + off) & 255); a.addrr(0x40, 0x24 + bone); a.movrr0(0x14, 0x40)
                a.ld(0x78, page(r, 0)); a.ld_ro(0x42, 0x14); a.ld(0x78, page(r, 1)); a.ld_ro(0x43, 0x14)
                tob0(0x10 + (acc & 7), 0x42); op(acc, 0x10 + (acc & 7))
            a.stm(0x58, 0x5B, ireg=2)
        a.label(f"pts{len(a.labels)}") if base else a.label("Pt")
        for poly in rig.polys:                                # edges are symmetric: each vertex
            for k in range(len(poly) + 1):                    # loads once, alternating A and B
                slot = 0x1C if k & 1 else 0x18
                a.ldw(1, VREC + 4*(base + poly[k % len(poly)])); a.ldm(slot, slot + 3, ireg=1, bank1=False)
                if k: a.cal(EDGE)
        base += len(rig.pts)
    a.label("Ed")
    for half in (0, 1):                                       # fill, stream, clear behind
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4*half, 4*half + 4):
            a.ldw(0, (BUF + b)*256 + 1); a.ldw(2, (BUF + b)*256); a.ld0(0x30, 0); a.ld(0x47, 12)
            a.label(f"f{b}")
            a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
            for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
            a.movrr0(0x30, 0x4F)
            a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"f{b}", cc="NZ")
    a.label("B")
    if not loop: a.jmp("B")
    a.sb(0x69, 1); a.jmp("A", cc="NZ")
    a.ld(0x6A, FTAB & 0xFF); a.ld(0x6B, FTAB >> 8); a.ld(0x69, nf)
    a.jmp("A")
    e = Asm(EDGE); emit_edge8(e)
    return a, e, radii


def build(rigs, seqs, start=0, loop=True, name="rom-lamps"):
    nf = len(seqs[0])
    a, e, radii = build_code(rigs, nf, start, loop)
    code, ecode = a.assemble(), e.assemble()
    assert CODE + len(code) <= 0x9FD0 and EDGE + len(ecode) <= FTAB, (len(code), len(ecode))
    tabs = b"".join(bytes(v & 0xFF for v in table(r)) + bytes(v >> 8 for v in table(r)) for r in radii)
    assert TAB + len(tabs) <= 0x4000
    rowt = bytes(BUF + (r >> 3) for r in range(256)) + \
        bytes(e.labels[f"R{r & 7}"] & 0xFF for r in range(256)) + bytes(e.labels[f"R{r & 7}"] >> 8 for r in range(256))
    def rec(rig, p):
        if rig is BallSprite:
            t = BALLT + 32*p[1]; return bytes([p[0] & 0xFF, (p[0] + 1) & 0xFF, t & 0xFF, t >> 8, 0, 0, 0, 0])
        x, y, *ang = p; return bytes([x & 0xFF, x >> 8, y & 0xFF, y >> 8, *ang])
    poses = b"".join(rec(rig, p) for f in zip(*seqs) for rig, p in zip(rigs, f))
    assert FTAB + len(poses) <= 0xC000
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (EDGE, ecode), (TAB, tabs), (ROWT, rowt), (FTAB, poses), (BALLT, BallSprite.table())])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code) + len(ecode)


def record_gif(rigs, seqs, path, seconds=12, ms=90):
    """Run the loop in fxbench and keep, in order, the shots that show a whole model frame."""
    from PIL import Image
    dst, labels, _ = build(rigs, seqs, name="rom-lamps-gif")
    rec = os.path.join(ROOT, "out", "lamps-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "lamps-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 300\nrecord {rec} 10\nwait {seconds*1000}\nrecord off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    want = {bytes(v for row in frame(rigs, [sq[k] for sq in seqs]) for v in row): k for k in range(len(seqs[0]))}
    out, last = [], None
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        b = bytes(1 if im.getpixel((3*x + 1, 3*y + 1)) < 128 else 0 for y in range(64) for x in range(96))
        k = want.get(b)
        if k is not None and k != last: out.append(im.convert("P")); last = k
    out[0].save(path, save_all=True, append_images=out[1:], duration=ms, loop=0)
    return len(out)


if __name__ == "__main__":
    if "previs" in sys.argv[1:]:
        previs(*shot1(), os.path.join(ROOT, "out", "shot1-previs.gif")); sys.exit()
    if "gif" in sys.argv[1:]:
        rigs, seqs = shot1()
        print(record_gif(rigs, seqs, os.path.join(ROOT, "media", "lamps-shot1.gif"), seconds=15, ms=125), "frames"); sys.exit()
    sys.path.insert(0, os.path.join(ROOT, "examples", "teapot"))
    import teaplay as TP
    rigs, seqs = shot1()
    ok = True
    for k in (0, 20, 45, 85, 108, 136, 144, 165):
        dst, labels, ncode = build(rigs, seqs, k, loop=False)
        cyc, img = TP.shoot(dst, labels)
        want = frame(rigs, [sq[k] for sq in seqs])
        diff = sum(int(img[y, x]) != want[y][x] for y in range(64) for x in range(96))
        ok &= diff == 0
        print(f"frame {k:3d}: {cyc:,} cycles ({910000/cyc:.1f} fps), pixels unlike the model: {diff}")
    print(f"code {ncode} B; all exact: {ok}")
