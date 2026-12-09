#!/usr/bin/env python3
"""Milestone 3: flight. The ship flies past and turns, the player pitches and rolls with the
cursor keys, and a star field streams by.

The world moves, not the player. Everything is a 16-bit vector in view space (units U):

  the ship's three axis vectors (columns of its matrix, 1.0 = $7000), its position P,
  and NSTARS stars.

Per frame, all on the calculator:

1. Motion. The ship turns about its own axes (Minsky pairs between its columns) and moves
   along its nose. The player's speed moves P and the stars towards the camera, and the
   arrow keys turn every vector by a Minsky pair in view space: (X, Y) to roll, (Y, Z) to
   pitch. Tidying runs one step a frame, in turn by a frame counter: take a column's part
   along another out, or pull a column's length back towards 1, both by quarter-square
   multiplies of high bytes. A ship that leaves the bubble comes back from a table of
   starting places, which also resets its axes.
2. Vertices. mat.py's chain gives M v for four vertices at a time; V = (M v) >> 3 + P.
   Each vertex gets an outcode (x and y frustum planes, and a near plane), and those inside
   are projected: t = |X| 128 / Z by a 7-step restoring division, then a table gives the
   pixel. The screen spans |X| < Z and |1.5 Y| < Z (F = 48).
3. Faces. Back faces are culled in model space: e = M^T q, with q = P scaled to 6 bits by a
   shift s, by nine quarter-square multiplies. Then the depth-row chain of ship.py, with e as
   its row, gives n . e for every face, and a face is visible when that is below its
   threshold for this s.
4. Edges. Every vertex in front of the near plane is projected, off screen too: the division
   gets two more quotient bits, and a vertex more than 120 pixels from the centre is far.
   lines2.py draws each edge from its on-screen end (or its first on-screen pixel), counted
   to the screen edge, so there is no clipping in 3D. Edges with both ends beyond one plane
   are skipped, and so (for now) are edges with a far end. A ship with a vertex behind the
   near plane is not drawn.
5. Stars. Faked in screen space with bytes: (sx, sy) in half-pixels and a depth class. Roll turns
   them by the same Minsky pair as the 3D vectors, pitch shifts them, and flying forward streams
   them outwards by |s| >> 3 whenever their class's speed accumulator overflows. No division.

The Python model follows the same integer steps, so the LCD is compared pixel for pixel.

    python3 examples/space/flight.py          # check frames, cycles; build the looping ROM
    python3 examples/space/flight.py gif      # also record examples/space/flight.gif
    python3 examples/space/flight.py station  # the station instead; "both": the ship around the station
    python3 examples/space/flight.py model    # the model alone: drift, culling, a GIF in out/
"""
import math, os, random, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
import ship
import clipline as CL
import lines2 as L
import station as ST
from ship import ONE, line, s16

MODE = next((m for m in ("both", "station") if m in sys.argv[1:]), "ship")
DOCKING = MODE != "ship"                    # the station is there: status line, gauge, docking

NSTARS = 12
SPEED = {"ship": 48, "station": 32, "both": 32}[MODE]    # the player's starting speed, U per frame
SMAX, DOCKV = 48, 16                         # the throttle's top speed; the fastest docking speed
ZN = 256                                    # the near plane: Z < 256 is out
KEYS = {"left": 0x08, "right": 0x10, "up": 0x20, "down": 0x40, "fast": 0x02, "slow": 0x04}   # GRAPH, RANGE: throttle
FAR = 320                                   # t >= FAR: the vertex is too far off screen to draw from


# ---------------------------------------------------------------- integer helpers

def asr(v, n): return s16(v) >> n


def code(V):
    X, Y, Z = V
    Y15 = s16(Y + asr(Y, 1))
    c = 0
    if s16(X - Z) >= 0: c |= 1
    if s16(X + Z) < 0: c |= 2
    if s16(Y15 - Z) >= 0: c |= 4
    if s16(Y15 + Z) < 0: c |= 8
    if ((Z >> 8) & 0xFF) - 1 & 0x80: c |= 16           # Z hi - 1 < 0 as a byte
    return c


def div128(a, z):
    """t = min(127, floor(a 128 / z)) as the 7-step division computes it (a <= z)."""
    r, q = a, 0
    for k in range(1, 8):
        r = (r << 1) & 0xFFFF
        if r >= z: r -= z; q |= 0x80 >> k
    return q


def pix(t): return (48 * t + 64) >> 7
_SOLID = True                  # (solid drawing: inside points unclamped, as p16 gives them)
TXP = bytes(min(255 if _SOLID else 95, 48 + pix(t)) for t in range(256))
TXN = bytes(max(0, 48 - pix(t)) for t in range(256))
TYP = bytes((32 - pix(t)) & 0xFF if _SOLID else max(0, 32 - pix(t)) for t in range(256))
TYN = bytes(min(255 if _SOLID else 63, 32 + pix(t)) for t in range(256))


def project(V):
    X, Y, Z = V
    tx = div128(abs(X), Z); ty = div128(abs(Y), Z)
    return (TXP if X >= 0 else TXN)[tx], (TYP if Y >= 0 else TYN)[ty]


def div_ext(a, z):
    """t = a 128 / z with two more quotient bits (a < 4 z), or None when t >= FAR."""
    t = 0
    if a >= 2 * z: a -= 2 * z; t += 256
    if a >= z: a -= z; t += 128
    if a >= z: return None
    t += div128(a, z)
    return None if t >= FAR else t


PIX = bytes(pix(t) for t in range(FAR))


def project_ext(V):
    """Offset screen coordinates (x + 80, y + 96), or None when far off screen."""
    X, Y, Z = V
    tx = div_ext(abs(X), Z); ty = div_ext(abs(Y), Z)
    if tx is None or ty is None: return None
    return (128 + PIX[tx] if X >= 0 else 128 - PIX[tx]), (128 - PIX[ty] if Y >= 0 else 128 + PIX[ty])


# ---------------------------------------------------------------- clipping long lines in 3D
# Only edges with an end far off screen (t >= FAR) or behind the near plane come here. Bisection
# walks from a point that projects to one that doesn't; a midpoint is kept when it is inside the
# guard frustum (|X|, |Y| < 2 Z and Z >= 256), where t < 256 and projx always succeeds.
CLIPN = 14                                          # halvings: the end lands within 1/16384 of the edge


def mid(g, b): return [(x >> 1) + (y >> 1) + (x & y & 1) for x, y in zip(g, b)]


def inside(P):
    X, Y, Z = P
    if ((Z >> 8) & 0xFF) - 1 & 0x80: return False
    return (abs(X) & 0xFFFF) >> 1 < (Z & 0xFFFF) and (abs(Y) & 0xFFFF) >> 1 < (Z & 0xFFFF)


def bisect(g, b):
    for _ in range(CLIPN):
        m = mid(g, b)
        if inside(m): g = m
        else: b = m
    return g


def clip_edge(A, B, pa, pb):
    """Screen ends ((x, y), code) for the visible part of A-B, or None. pa, pb: A's, B's screen
    point when it has one (an end that projects keeps the vertex stage's point)."""
    def end(P): return project_ext(P), code(P)
    if pa is not None: CLIPS["one end"] += 1; return (pa, code(A)), end(bisect(A, B))
    if pb is not None: CLIPS["one end"] += 1; return end(bisect(B, A)), (pb, code(B))
    m1 = mid(A, B)
    for k, i in enumerate((m1, mid(A, m1), mid(m1, B))):
        if inside(i): CLIPS[("middle", "quarter", "three quarters")[k]] += 1; return end(bisect(i, A)), end(bisect(i, B))
    CLIPS["missed"] += 1
    return None


CLIPS = dict.fromkeys(("one end", "middle", "quarter", "three quarters", "missed"), 0)   # clip cases seen


def draw_line(fb, pa, pb):
    for x, y in CL.ref(pa[0] - L.OX, pa[1] - L.OY, pb[0] - L.OX, pb[1] - L.OY): fb[y, x] = 1


# ---------------------------------------------------------------- culling in model space

def scale_of(P):
    """s with every |P_i| >> s < 64, and q_i = sign(P_i) (|P_i| >> s)."""
    m = 0
    for p in P: m |= abs(p)
    hi, lo = m >> 8, m & 0xFF
    s = (hi.bit_length() + 2) if hi else max(0, lo.bit_length() - 6)
    return s, [(-1 if p < 0 else 1) * (abs(p) >> s) for p in P]


def faces_visible(o, cols, P):
    m = [[cols[j][i] >> 8 for j in range(3)] for i in range(3)]        # m[i][j]: hb of row i, col j
    s, q = scale_of(P)
    e = [s16(sum(m[i][j] * q[i] for i in range(3))) for j in range(3)]
    eh = [((v >> 7) + 128) % 256 - 128 for v in e]
    return [sum(eh[j] * n[j] for j in range(3)) - o.TH[s][f] < 0 for f, n in enumerate(o.NORMS)], s


# ---------------------------------------------------------------- docking

DOCK_NAMES = ["BEHIND", "APPROACH", "LINED UP", "OFF AXIS", "DOCKED", "CRASH"]
TX0 = 2                                             # the status line's left edge (rows 57-61)
# The camera in the station's frame is c = -M^T P / 6272 model units (hb 112 x V = 56 v + P), and the
# culling already makes e = M^T q with q = P >> s. So c = -e 2^s / 6272, and the slot's limits become
# per-s thresholds on -e.
UNIT = 112 * 112 // 2
ZT, XT, YT, RT = ([min(32767, (k * UNIT) >> sh) for sh in range(11)] for k in (ST.ZF + 5, 14, 4, 64))
# (ZT: the front face plus the near plane's 256 units, so the check comes as the face can no longer be drawn)


def dock_state(cols, P, speed):
    """0 behind the station, 1 approach (in the cone and level), 2 lined up (in the cone, not level),
    3 off axis, 4 docked (in the slot, level, slow), 5 crash. The NM-320 does the same sums."""
    m = [[cols[j][i] >> 8 for j in range(3)] for i in range(3)]
    s, q = scale_of(P)
    cx, cy, cz = (s16(-s16(sum(m[i][j] * q[i] for i in range(3)))) for j in range(3))
    ax, ay = abs(sb8(cols[0][0] >> 8)), abs(sb8(cols[0][1] >> 8))
    level = ay < ax >> 2
    if cz <= 0: return 0
    if cz > ZT[s]:
        cone = abs(cx) < cz >> 3 and abs(cy) < cz >> 3
        return 1 if cone and level else 2 if cone else 3
    if abs(cx) >= RT[s] or abs(cy) >= RT[s]: return 3      # beside the station, not at it
    return 4 if abs(cx) < XT[s] and abs(cy) < YT[s] and level and speed <= DOCKV else 5


RESPN = 20                                          # frames of RESPAWN after a respawn
GX = 58                                             # the speed gauge: frame at GX + 1 and GX + 27, bar from GX + 2


def draw_gauge(fb, speed):
    fb[57:62, GX + 1] = 1; fb[57:62, GX + 27] = 1     # the ends
    fb[57, GX + 2 + DOCKV // 2] = fb[61, GX + 2 + DOCKV // 2] = 1   # the docking limit
    fb[58:61, GX + 2:GX + 2 + speed // 2] = 1          # the bar: 1 pixel per 2 units


def band_columns(fb, x, y, n=32):                   # n columns of fb's band holding row y, as bytes
    b = y & ~7
    return bytes(sum(int(fb[b + r, x + c]) << (7 - r) for r in range(8)) for c in range(n))


def msg_columns(name, x=TX0, y=57):                # 32 columns of text as bytes of its band (bit 0x80: top row)
    fb = np.zeros((64, 96), np.uint8); ST.text(fb, name, x, y)
    b = y & ~7
    return bytes(sum(int(fb[b + r, x + c]) << (7 - r) for r in range(8)) for c in range(32))


# The sequences: docking is the slot's rectangle rushing outwards (SEQSEG, frames 1-14), then DOCKED
# to DEND; a crash shows CRASH from CRS to CEND. Then the next spawn.
def rect_segs(k):
    out = []
    for j in range(3):
        g = 1.35 ** (k + 4 * j) * 0.6
        hw, hh = 14 * g, 4 * g
        if hw > 140: continue
        x0, x1, y0, y1 = round(48 - hw), round(48 + hw), round(32 - hh), round(32 + hh)
        cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, 95), max(y0, 0), min(y1, 63)
        for y in (y0, y1):
            if 0 <= y < 64 and cx0 <= cx1: out.append((cx0, y, cx1, y))
        for x in (x0, x1):
            if 0 <= x < 96 and cy0 <= cy1: out.append((x, cy0, x, cy1))
    return out


SEQSEG = [rect_segs(k) for k in range(14)]
DEND, CRS, CEND = 40, 64, 84
SEQ_OUTER = 16                                      # the sequence frames' delay: 16 x 256 turns, about 94k cycles


# ---------------------------------------------------------------- tidying

def sb8(v): return ((v + 128) & 0xFF) - 128


def dot_hb(a, b): return s16(sum((a[i] >> 8) * (b[i] >> 8) for i in range(3)))


TIDY = [("orth", 2, 1), ("orth", 2, 0), ("orth", 1, 0), ("norm", 2, 2), ("norm", 1, 1), ("norm", 0, 0)]


def tidy(c, k):
    """One step a frame, in turn: take out a column's part along another (the nose is kept
    as the reference), or pull a column's length back towards 1. Products of high bytes by
    the quarter-square multiply; the step sizes are about 3/4 of the exact correction."""
    op, a, b = TIDY[k]
    d = dot_hb(c[a], c[b])
    if op == "orth":
        dq, sh = sb8(d >> 5), 1
    else:
        dq, sh = sb8(s16(d - 12544) >> 5), 2
    for i in range(3):
        c[b][i] = s16(c[b][i] - asr(dq * (c[a][i] >> 8), sh))


# ---------------------------------------------------------------- the world

def axes(yaw, pitch, roll):
    """Columns (model x, y, z in view space) for a ship turned by yaw, pitch, roll."""
    cy, sy, cp, sp, cr, sr = (f(v) for v in (yaw, pitch, roll) for f in (math.cos, math.sin))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    R = Ry @ Rx @ Rz
    return [[int(round(R[i][j] * ONE)) for i in range(3)] for j in range(3)]


SHIP_SPAWNS = [  # (columns, P): the ship comes in from ahead, nose towards the player, off to one side
    (axes(math.radians(172), math.radians(4), 0.3), [900, 200, 5200]),
    (axes(math.radians(190), math.radians(-3), -0.5), [-1100, -300, 5600]),
    (axes(math.radians(178), math.radians(8), 1.2), [300, -800, 4800]),
    (axes(math.radians(165), math.radians(-6), 2.4), [1300, 500, 6000]),
]
SIDE_SPAWNS = [  # with the station: well off to one side of it, so the two don't overlap on screen
    (axes(math.radians(160), math.radians(4), 0.3), [-4200, 600, 5600]),
    (axes(math.radians(200), math.radians(-3), -0.5), [4400, -500, 6000]),
    (axes(math.radians(170), math.radians(10), 1.2), [-3800, -1400, 5200]),
    (axes(math.radians(195), math.radians(-8), 2.4), [4000, 1200, 6400]),
]
STATION_SPAWNS = [  # the front (docking) face towards the player, a little askew
    (axes(math.radians(180), math.radians(3), 0.2), [1200, 400, 11000]),
    (axes(math.radians(170), math.radians(-5), 1.1), [-2000, -600, 12000]),
    (axes(math.radians(186), math.radians(6), 2.0), [600, -1200, 10500]),
    (axes(math.radians(176), math.radians(-2), 0.7), [-900, 900, 11500]),
]


SHIP3 = [(0, 0, 62), (-10, 14, 6), (10, 14, 6), (-58, 0, -22), (58, 0, -22), (-16, 10, -34),
         (16, 10, -34), (-16, -8, -34), (16, -8, -34), (-10, -10, 2), (10, -10, 2)]   # as solid.py's


def edge_sides(o):
    """Per edge, for f1 and f2: is the face's interior on the positive side of va -> vb (n x d)?"""
    if getattr(o, "SIDES", None) is None:
        V = [np.array(v, float) for v in o.VERTS]
        out = []
        for va, vb, f1, f2 in o.EDGES:
            r = []
            for f in (f1, f2):
                on = list(range(len(o.VERTS) - 4, len(o.VERTS))) if f1 == f2 else list(o.FACES[f][1])
                c = sum(V[i] for i in on) / len(on)
                r.append(bool(np.cross(np.array(o.NORMS[f], float), V[vb] - V[va]) @ (c - V[va]) > 0))
            out.append(tuple(r))
        o.SIDES = out
    return o.SIDES


RIGHT_K = 1


class Obj:
    """One kind of object: its model, how it moves, where it starts."""
    def __init__(self, kind):
        self.kind = kind
        if kind == "station":                   # the Lantern: hull faces and edges, then the slot on the front
            V = list(ST.VERTS)
            F, E = ship.hull(V)
            front = next(f for f, (n, _) in enumerate(F) if n == (0, 0, 60))
            V += ST.SLOT
            E = E + [(24 + i, 24 + (i + 1) % 4, front, front) for i in range(4)]
        elif _SOLID:                            # the solid ship: three strips across the top and the bottom
            V = list(SHIP3); F, E = ship.hull(V)
        else:
            V, F, E = ship.VERTS, ship.FACES, ship.EDGES
        self.VERTS, self.FACES, self.EDGES, self.NORMS = V, F, E, [n for n, _ in F]
        self.SIDES = None                             # each edge runs so f1's interior is on its positive side
        self.EDGES = [(va, vb, f1, f2) if s1 else (vb, va, f1, f2)
                      for (va, vb, f1, f2), (s1, _) in zip(E, edge_sides(self))]
        self.SIDES = None
        ship_ = kind == "ship"
        self.TURNS = [((0, 1), 5), ((1, 2), 7)] if ship_ else [((0, 1), 6)]   # Minsky shifts: own roll, own pitch
        self.VSH = 3 if ship_ else 1                  # V = (M v) >> VSH + P
        self.MOVE = 2 if ship_ else None              # the ship moves (nose hb) >> MOVE a frame
        self.ZLO, self.ZHI = (-8, 39) if ship_ else (-24, 60)   # respawn unless ZLO <= Z hb < ZHI
        self.SPAWNS = (SIDE_SPAWNS if MODE == "both" else SHIP_SPAWNS) if ship_ else STATION_SPAWNS
        DF = [np.array(n) @ np.array(V[min(on)]) for n, on in F]       # n . v on each face
        self.TH = [[max(-16000, min(16000, round(-(16 >> self.VSH) * 7 * 112 * d / 128 / 2 ** s))) for d in DF]
                   for s in range(10)]
        # a respawn of the station (or of the ship alone) also resets the player's speed
        self.resets = not ship_ or MODE == "ship"


OBJS = [Obj(k) for k in {"ship": ["ship"], "station": ["station"], "both": ["ship", "station"]}[MODE]]
MAIN = len(OBJS) - 1                                # the station when there is one: drawn last, docked with

# The stars are faked in screen space, 8 bits: (sx, sy) in half-pixels from the centre (Y up), and a
# depth class c. Each class has an accumulator: (4 speed) >> c a frame; when it overflows, that class's
# stars stream outwards by |s| >> 3. Roll is the same Minsky pair as the 3D vectors; pitch moves sy by
# SPITCH (one Minsky step, 1/16 rad, is 3 pixels at F = 48).
SPITCH, NCLS = 6, 4
rng = random.Random(3)
STARTAB = []                                        # new stars: near the centre, far away
for _ in range(32):
    STARTAB.append([rng.choice((-1, 1)) * rng.randint(8, 28), rng.choice((-1, 1)) * rng.randint(6, 20), rng.randrange(NCLS)])


def asr4b(v): return v >> 4                        # signed byte >> 4 (floor)


def stream(v): return v + (abs(v) >> 3) * (1 if v >= 0 else -1)


def star_step(stars, sacc, keys, speed, stark):
    """Keys, streaming, respawn for the 8-bit stars; returns the new respawn index."""
    flags = []
    for c in range(NCLS):
        sacc[c] += (4 * speed) >> c
        flags.append(sacc[c] >= 256); sacc[c] &= 0xFF
    for k, st in enumerate(stars):
        x, y, c = st
        if keys & KEYS["left"]: x = x + asr4b(y); y = y - asr4b(x)
        if keys & KEYS["right"]: x = x - asr4b(y); y = y + asr4b(x)
        if keys & KEYS["up"]: y -= SPITCH
        if keys & KEYS["down"]: y += SPITCH
        if flags[c]: x, y = stream(x), stream(y)
        assert -128 <= x < 128 and -128 <= y < 128
        if not (-96 <= x < 96 and -64 <= y < 64):
            x, y, c = STARTAB[stark]; stark = (stark + 1) % len(STARTAB)
        st[:] = [x, y, c]
    return stark


def star_pixel(st): return 48 + (st[0] >> 1), 31 - (st[1] >> 1)


class World:
    def __init__(self):
        self.bodies = [[[c[:] for c in o.SPAWNS[0][0]], o.SPAWNS[0][1][:], 1] for o in OBJS]   # cols, P, next spawn
        rs = random.Random(7)
        self.stars = [[rs.randint(-90, 90), rs.randint(-60, 60), rs.randrange(NCLS)] for _ in range(NSTARS)]
        self.sacc = [0] * NCLS
        self.stark = 0
        self.frame = 0
        self.speed = SPEED
        self.seq = self.shown = 0
        self.respt, self.msg, self.docked = 0, False, 0          # RESPAWN countdown; it shows; dockings

    # the main object (the station, if any): what the dock check and the placed checks use
    cols = property(lambda w: w.bodies[MAIN][0], lambda w, v: w.bodies[MAIN].__setitem__(0, v))
    P = property(lambda w: w.bodies[MAIN][1], lambda w, v: w.bodies[MAIN].__setitem__(1, v))

    def copy(self):
        w = World.__new__(World)
        w.bodies = [[[c[:] for c in cs], P[:], sp] for cs, P, sp in self.bodies]
        w.stars = [s[:] for s in self.stars]; w.sacc = self.sacc[:]
        w.stark, w.frame, w.speed = self.stark, self.frame, self.speed
        w.seq, w.shown = self.seq, self.shown
        w.respt, w.msg, w.docked = self.respt, self.msg, self.docked
        return w

    def vectors(self):
        return [v for cs, P, _ in self.bodies for v in cs + [P]]

    def respawn(self, k=MAIN):
        o, b = OBJS[k], self.bodies[k]
        cs, P = o.SPAWNS[b[2]]
        b[0] = [col[:] for col in cs]; b[1] = P[:]
        b[2] = (b[2] + 1) % len(o.SPAWNS)
        if o.resets: self.speed = SPEED
        if o.kind == "station": self.respt = RESPN

    def step(self, keys=0):
        self.shown = 0
        if self.seq:                                    # docked or crashed: a sequence frame, no flight
            self.shown = self.seq; self.seq += 1
            if self.seq not in (DEND, CEND): return
            self.seq = 0; self.shown = 0; self.respawn()
        else:
            self.step_flight(keys)
            if DOCKING:
                st = dock_state(self.cols, self.P, self.speed)
                if st == 4: self.seq = 1; self.docked += 1
                elif st == 5: self.seq = CRS
        if DOCKING:                                     # the status line shows RESPAWN while it counts down
            self.msg = self.respt > 0
            if self.respt: self.respt -= 1

    def step_flight(self, keys):
        for o, (c, P, _) in zip(OBJS, self.bodies):
            for (p, q), n in o.TURNS:                                       # own turn
                for i in range(3):
                    c[p][i] = s16(c[p][i] - asr(c[q][i], n))
                    c[q][i] = s16(c[q][i] + asr(c[p][i], n))
            for i in range(3 if o.MOVE is not None else 0):                 # along the nose
                P[i] = s16(P[i] + asr(c[2][i] >> 8, o.MOVE))
        for v in [b[1] for b in self.bodies]:                               # the player's speed
            v[2] = s16(v[2] - self.speed)
        for key, (a, b), sgn in (("left", (0, 1), -1), ("right", (0, 1), 1),
                                 ("up", (1, 2), 1), ("down", (1, 2), -1)):
            if keys & KEYS[key]:
                for v in self.vectors():
                    if sgn > 0:
                        v[a] = s16(v[a] - asr(v[b], 4)); v[b] = s16(v[b] + asr(v[a], 4))
                    else:
                        v[a] = s16(v[a] + asr(v[b], 4)); v[b] = s16(v[b] - asr(v[a], 4))
        self.stark = star_step(self.stars, self.sacc, keys, self.speed, self.stark)
        if keys & KEYS["fast"] and self.speed < SMAX: self.speed += 2        # the throttle
        if keys & KEYS["slow"] and self.speed >= 2: self.speed -= 2
        for b in self.bodies: tidy(b[0], self.frame % 6)
        for k, o in enumerate(OBJS):
            X, Y, Z = ((v >> 8) for v in self.bodies[k][1])                 # high bytes, signed
            if Z < o.ZLO or Z >= o.ZHI or not -35 <= X < 35 or not -35 <= Y < 35:
                self.respawn(k)
        self.frame += 1

    def draw(self):
        fb = np.zeros((64, 96), np.uint8)
        if self.shown:
            if self.shown <= len(SEQSEG):
                for x0, y0, x1, y1 in SEQSEG[self.shown - 1]: draw_line(fb, (x0 + L.OX, y0 + L.OY), (x1 + L.OX, y1 + L.OY))
            else:
                if self.shown >= CRS: ST.text(fb, "CRASH", 38, 27)
                else: ST.text(fb, "DOCKED", 36, 17); ST.text(fb, f"TOTAL {self.docked % 100:02d}", 32, 33)
            return fb
        if DOCKING:
            ST.text(fb, "RESPAWN" if self.msg else DOCK_NAMES[dock_state(self.cols, self.P, self.speed)], TX0, 57)
            draw_gauge(fb, self.speed)
        for s in self.stars:                        # (solid: xored, as a pair of toggles)
            x, y = star_pixel(s)
            fb[y, x] = fb[y, x] ^ 1 if SOLID else 1
        if SOLID:                                   # the solids filled, then stars and status xored in
            buf = SD.Buf()
            for o, (cols, P, _) in zip(OBJS, self.bodies): draw_solid(buf, o, cols, P)
            return fb ^ buf.image()
        for o, (cols, P, _) in zip(OBJS, self.bodies):
            draw_obj(fb, o, cols, P)
        return fb


def draw_obj(fb, o, cols, P):
    m = [[cols[j][i] >> 8 for j in range(3)] for i in range(3)]
    V = []
    for v in o.VERTS:
        acc = [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]
        V.append([s16(asr(a, o.VSH) + p) for a, p in zip(acc, P)])
    def scode(v):                                   # behind: 16; else the screen bits of its point
        if code(v) & 16: return code(v)             # behind: the full outcode, so its side bits still cull
        x, y = proj16(v)
        return (1 if x > 95 else 2 if x < 0 else 0) | (4 if y < 0 else 8 if y > 63 else 0)
    codes = [scode(v) for v in V]
    andc = 0xFF
    for c in codes: andc &= c
    if andc: return
    vis, _ = faces_visible(o, cols, P)
    pts = [(lambda p: (p[0] + L.OX, p[1] + L.OY))(project(v)) if not c else
           None if c & 16 else project_ext(v) for v, c in zip(V, codes)]
    for va, vb, f1, f2 in o.EDGES:
        if not (vis[f1] or vis[f2]): continue
        if codes[va] & codes[vb]: continue
        if pts[va] is None or pts[vb] is None:                    # far or behind: clip in 3D
            ab = clip_edge(V[va], V[vb], pts[va], pts[vb])
            if ab is None: continue
            (pa, ca), (pb, cb) = ab
            if ca & cb: continue
            draw_line(fb, pa, pb)
        else:
            draw_line(fb, pts[va], pts[vb])


# ---------------------------------------------------------------- solid drawing (solid.py's scheme)
# Edges become toggles in an edge-flag buffer that a running xor fills on its way to the LCD. Faces
# are clipped only at the near plane, by the same bisection as the wireframe's clip, from the end in
# front (so either face gets the same point); every point in front projects to 16-bit screen
# coordinates, and the walk clips to the screen per row (columns left of the screen go to column 0).
SOLID = True
import solid as SD


def div16(a, z):
    """floor(a 128 / z) for any a, z > 0: the projection's t without a cap."""
    return (a << 7) // z


def proj16(V):
    X, Y, Z = V
    tx, ty = div16(abs(X), Z), div16(abs(Y), Z)
    return (48 + pix(tx) if X >= 0 else 48 - pix(tx)), (32 - pix(ty) if Y >= 0 else 32 + pix(ty))


def near_cut(G, B):
    """Where G-B (G in front, B behind) crosses the near plane Z = 256: G + (B - G) n / D, with
    n = Gz - 256 and D = Gz - Bz (both halved when D needs 16 bits), per coordinate rounded
    towards G."""
    n, D = G[2] - 256, G[2] - B[2]
    if D >= 32768: n, D = n >> 1, D >> 1
    out = []
    for g, b in zip(G[:2], B[:2]):
        q = abs(b - g) * n // D
        out.append(g + q if b >= g else g - q)
    return out + [256]


def face_colours(o):
    if o.kind == "station":                     # as solid.station(): match flight's hull faces to ST.FACES
        ref = SD.station().faces
        out = []
        for n, _ in o.FACES:
            k = max(range(len(ref)), key=lambda f: np.array(n) @ ref[f][1])
            out.append(ref[k][2])
        return out
    out = []                                    # as solid.ship(): the middle strip black on top, white below
    for n, _ in o.FACES:
        n = np.array(n, float) / np.linalg.norm(n); middle = abs(n[0]) < .1
        out.append(bool(middle) if n[1] > .2 else bool(not middle) if n[1] < -.2 else False)
    return out


for _o in OBJS: _o.BLACK = face_colours(_o)


def draw_solid(buf, o, cols, P):
    m = [[cols[j][i] >> 8 for j in range(3)] for i in range(3)]
    V = []
    for v in o.VERTS:
        acc = [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]
        V.append([s16(asr(a, o.VSH) + p) for a, p in zip(acc, P)])
    def scode(v):                                   # behind: 16; else the screen bits of its point
        if code(v) & 16: return code(v)             # behind: the full outcode, so its side bits still cull
        x, y = proj16(v)
        return (1 if x > 95 else 2 if x < 0 else 0) | (4 if y < 0 else 8 if y > 63 else 0)
    codes = [scode(v) for v in V]
    andc = 0xFF
    for c in codes: andc &= c
    if andc: return
    vis, _ = faces_visible(o, cols, P)
    pts = [None if c & 16 else proj16(v) for v, c in zip(V, codes)]
    cuts = [[None, None] for _ in o.FACES]
    def seg(va, vb):
        if pts[va] is not None and pts[vb] is not None: return pts[va], pts[vb]
        if pts[va] is None and pts[vb] is None: return None
        g, b = (va, vb) if pts[va] is not None else (vb, va)
        c = proj16(near_cut(V[g], V[b]))
        return (pts[g], c)
    sd = edge_sides(o)
    def bnd(A, B, s):                                # a boundary A-B; its face's interior on side s of A -> B:
        if s ^ (B[1] > A[1]) ^ RIGHT_K:              # its right-hand edge, so one column on (the span covers it)
            A, B = (A[0] + 1, A[1]), (B[0] + 1, B[1])
        SD.boundary(buf, A, B)
    for e, (va, vb, f1, f2) in enumerate(o.EDGES):
        if f1 == f2:                                 # the slot: a decal on its face (white: its cuts are the slot's)
            sides, nb, isline = [None, None], int(bool(vis[f1])), False
        else:
            sides = [o.BLACK[f] if vis[f] else None for f in (f1, f2)]
            nb = sides.count(True)
            isline = sides[0] == sides[1] and sides[0] is not None or set(sides) == {False, None}
        if not nb and not isline: continue
        s = seg(va, vb)
        if s is None: continue
        A, B = s if pts[va] is not None else s[::-1]   # va's end, vb's end
        if (pts[va] is None) != (pts[vb] is None):  # crosses the near plane: the cut closes its black faces
            for f, sf in {f1: sd[e][0], f2: sd[e][1]}.items():
                if vis[f] and (o.BLACK[f] or f1 == f2):
                    cuts[f][0 if (pts[va] is not None) == sf else 1] = s[1]   # where its winding leaves, re-enters
        both = codes[va] & codes[vb]                # both beyond one plane: nothing on screen, except
        if nb == 1 and not both & ~2: bnd(A, B, sd[e][0] if f1 == f2 or sides[0] else sd[e][1])   # a boundary off the left (column 0's toggles)
        if isline and not both: SD.line(buf, *s)
    for f, c in enumerate(cuts):                     # the near plane's cut closes each black face (and the slot)
        if None not in c: bnd(c[0], c[1], True)
    return




def drift(cols):
    """Worst departure of the axes from orthonormal (fraction of ONE)."""
    A = np.array(cols, float) / ONE
    return float(np.abs(A @ A.T - np.eye(3)).max())



# ---------------------------------------------------------------- the NM-320 code

from asm import Asm, CMD, DAT
import extrom as XR
import mat
from mat import ACCS, M
from ship import HOOK, MISC, CODE, ROWHI, DATA, FB, LINE, CHAIN, CHAINZ
LTABS, LENTS, PIXA = 0x3C00, 0x3D00, 0x3E00         # the line tables, entries, PIX (FAR bytes)

SUBS = 0xA100                                     # the shared routines
TXPA, TXNA, TYPA, TYNA, SQL, SQH, SHL, SHH = (0xA800 + 0x100 * k for k in range(8))
STARTA, TIDYT, DESC = 0xB000, 0xB150, 0x3880     # DESC: the objects' descriptors (DESCN bytes each, 32 apart)
# Each object's tables: DATA its batches, THT its thresholds (64 bytes per s), OFFT THT + 64 s (lo, then hi),
# EDGT its edges (va, vb, f1, f2), SPAWNA its starting places. The ship flying with the station has its
# tables in low ROM.
HIGH = dict(DATA=DATA, THT=0xBC00, OFFT=0xB168, EDGT=0xB200, SPAWNA=0xB180)
LOW = dict(DATA=0x2800, THT=0x3100, OFFT=0x3340, EDGT=0x2CA0, SPAWNA=0x3380)
for _o in OBJS: _o.A = LOW if (_o.kind == "ship" and MODE == "both") else HIGH
DKT, MSG, MSG1 = 0xBE40, 0x2E00, 0x2F00                          # ZT, XT, YT, RT (lo then hi, 11 each); the status lines
RIX, SEGT = 0xBEA0, 0x3000
CLIPC = 0x3400                                     # the 3D clip's code (rarely run)                         # per sequence frame: segments' address, 4 count; the segments
BITY = ROWHI + 0xC0
# RAM
VEC = 0x4800                                       # per object cols (18) and P (6); then the stars (4 each)
STARS = VEC + 24 * len(OBJS)
SPKS = (0x4B81, 0x4B87)                            # each object's next spawn (32 k)
CUR, DESCN = 0x4BC0, 23                            # the descriptor of the object being drawn
VXYZ, VCODE, VSX, VSY, VIS = 0x4A00, 0x4AB0, 0x4AD0, 0x4AF0, 0x4B10   # up to 28 vertices, 20 faces
TC, STK, THR = 0x4B80, 0x4B82, 0x4B30
SACC = 0x4B90                                      # the star classes' accumulators (NCLS)
SPDA, DOCKE, SEQA, RESPA, DOCKN = 0x4B83, 0x4B88, 0x4B84, 0x4B85, 0x4B86
CLG, CLB, CLM, CLI, CLA, CLE = 0x4BA0, 0x4BA6, 0x4BAC, 0x4BB2, 0x4BB8, 0x4BBC   # the 3D clip's points                       # the speed; e (3 x 2 bytes) and s for the dock check
assert VXYZ & 0xFF == 0 and (VCODE & 0xFF) + 32 <= 0x100
# registers
# Array ops (ADM, SBM, ...) need the two runs' first registers equal in their low 3 bits,
# so temporaries are picked to match: TK(r) is the bank-1 pair that lines up with r.
W = 0x20                                           # bank 0: the vector being tested / projected
WZ2 = 0x2A                                         # bank 0: a copy of its Z that lines up with Y
T, TX, TY = 0x46, 0x44, 0x42                        # bank 1 pairs: scratch, x tests, y tests
SX, SY, Q, CNT, R, CODER, SC = 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4F, 0x45
MA, MB, MS, MP = 0x5B, 0x5C, 0x5D, 0x5E             # the multiply
TK = lambda r: 0x40 + (r & 7)
CCA, CCB = L.CA, L.CB                              # bank 0: the edge's end codes (0: on screen)
Z2 = 0x2C                                          # bank 0: 2 Z (lines up with R)
QH = 0x4E                                          # bank 1: the quotient's high bit
VC = 0x08                                          # bank 0: the vertex codes in the edge stage
KEYR = 0x59


def or1(a, reg, imm): a._reg_imm(0x06, reg, imm)


def ld16(a, dst, src):                              # bank-1 pair <- bank-0 pair
    a.movrr(dst, src); a.movrr(dst + 1, src + 1)


def asrn(a, lo, n):
    """Bank-1 pair >>= n, arithmetic: (v + $8000) >> n - ($8000 >> n)."""
    hi = lo + 1
    while n >= 4:
        a.xr(hi, 0x80); a.didm(hi, lo); a.sb(hi, 8); n -= 4
    if n:
        a.xr(hi, 0x80)
        for _ in range(n): a.rod(hi); a.rod(lo)
        a.an(hi, 0xFF >> n); a.sb(hi, 0x80 >> n)


def loadw(a, addr):                                 # W <- the vector at addr, and Z again at WZ2
    a.ldw(1, addr); a.ldm_io(WZ2, WZ2 + 1, 1, 4); a.ldm(W, W + 5, ireg=1, bank1=False)


def t_x1(a): ld16(a, TX, W); a.subm(TX, W + 4, 2); a.bit_i(TX + 1, 0x80)     # NZ: X - Z >= 0
def t_x2(a): ld16(a, TX, W); a.addm(TX, W + 4, 2); a.an(TX + 1, 0x80)        # NZ: X + Z < 0
def _y15(a): ld16(a, TY, W + 2); asrn(a, TY, 1); a.addm(TY, W + 2, 2)
def t_y1(a): _y15(a); a.subm(TY, WZ2, 2); a.bit_i(TY + 1, 0x80)
def t_y2(a): _y15(a); a.addm(TY, WZ2, 2); a.an(TY + 1, 0x80)
def t_z(a): a.movrr(T, W + 5); a.sb(T, 1); a.an(T, 0x80)
TESTS = {1: t_x1, 2: t_x2, 4: t_y1, 8: t_y2, 16: t_z}


def emit_subs(a, line_entry):
    # outcode: W -> CODER
    a.label("outcode"); a.ld(CODER, 0)
    def setbit(bit, nz):                        # nz: the flags say outside when NZ
        a.jmp(f"oc{bit}", cc="NZ", neg=nz); or1(a, CODER, bit); a.label(f"oc{bit}")
    ld16(a, TX, W); a.subm(TX, W + 4, 2); a.bit_i(TX + 1, 0x80); setbit(1, True)       # X - Z >= 0
    a.addm(TX, W + 4, 2); a.addm(TX, W + 4, 2); a.an(TX + 1, 0x80); setbit(2, True)    # X + Z < 0
    _y15(a); a.subm(TY, WZ2, 2); a.bit_i(TY + 1, 0x80); setbit(4, True)
    a.addm(TY, WZ2, 2); a.addm(TY, WZ2, 2); a.an(TY + 1, 0x80); setbit(8, True)
    t_z(a); setbit(16, True)
    a.rtn()
    # div: Q = R 128 / Z (R <= Z)
    a.label("div")                              # each step: a test subtract, the borrow into Q
    for k in range(1, 8):
        a.biu(R); a.rou(R + 1)
        a.tsbm(R, W + 4, 2); a.jmp(f"dk{k}", cc="C")
        if k < 7: a.subm(R, W + 4, 2)           # no borrow, so C is clear again
        else: a.clc()
        a.label(f"dk{k}"); a.rou(Q)
    a.inv(Q); a.an(Q, 0x7F)
    a.rtn()
    # project: W (inside) -> SX, SY
    a.label("project")
    for c, out, (tp, tn) in ((0, SX, (TXPA, TXNA)), (2, SY, (TYPA, TYNA))):
        ld16(a, R, W + c); a.bit_i(R + 1, 0x80); a.jmp(f"pn{c}", cc="NZ", neg=True)
        a.cal("div"); a.movrr0(0x26, Q); a.ldw(1, tp); a.ld_ro(out, 0x26, ireg=1); a.jmp(f"pd{c}")
        a.label(f"pn{c}"); a.cmpm(R, R + 1)
        a.cal("div"); a.movrr0(0x26, Q); a.ldw(1, tn); a.ld_ro(out, 0x26, ireg=1)
        a.label(f"pd{c}")
    a.rtn()
    # mul: MP = MA MB (signed bytes, |MA| + |MB| < 256), by quarter squares
    a.label("mul"); a.ld(MS, 0)
    for r in (MA, MB):
        a.bit_i(r, 0x80); a.jmp(f"mu{r}", cc="NZ"); a.cmp(r); a.xr(MS, 1); a.label(f"mu{r}")
    a.movrr0(0x11, MB); a.movrr0(0x10, MA); a.movrr(MP, 0x10); a.addrr(MP, 0x11)
    a.movrr0(0x10, MP); a.ldw(1, SQL); a.ld_ro(MP, 0x10, ireg=1); a.ldw(1, SQH); a.ld_ro(MP + 1, 0x10, ireg=1)
    a.subrr(MA, 0x11); a.jmp("mud", cc="C", neg=True); a.cmp(MA); a.label("mud")
    a.movrr0(0x10, MA); a.ldw(1, SQL); a.ld_ro(MA, 0x10, ireg=1); a.ldw(1, SQH); a.ld_ro(MB, 0x10, ireg=1)
    a.movrr0(0x16, MA); a.movrr0(0x17, MB); a.subm(MP, 0x16, 2)
    a.an(MS, 1); a.jmp("mup", cc="NZ", neg=True); a.cmpm(MP, MP + 1); a.label("mup")
    a.rtn()
    # projx: W (Z >= 256) -> SX, SY offset coordinates; CODER |= $20 when far
    a.label("projx")
    ld16(a, TX, W + 4); a.addm(TX, W + 4, 2); a.movrr0(Z2, TX); a.movrr0(Z2 + 1, TX + 1)
    for c, out, sgn in ((0, SX, 1), (2, SY, -1)):
        ld16(a, R, W + c); a.bit_i(R + 1, 0x80); a.ld(SC, 0); a.jmp(f"jpx{c}", cc="NZ")
        a.cmpm(R, R + 1); a.ld(SC, 1)
        a.label(f"jpx{c}"); a.ld(QH, 0); a.ld(TY, 0)
        a.tsbm(R, Z2, 2); a.jmp(f"jpa{c}", cc="C"); a.subm(R, Z2, 2); a.ld(QH, 1)
        a.label(f"jpa{c}")
        a.tsbm(R, W + 4, 2); a.jmp(f"jpb{c}", cc="C"); a.subm(R, W + 4, 2); a.ld(TY, 0x80)
        a.tsbm(R, W + 4, 2); a.jmp("pfar", cc="C", neg=True)
        a.label(f"jpb{c}")
        a.cal("div"); a.movrr0(0x26, TY); a.orrr(Q, 0x26)
        a.ldw(1, PIXA); a.an(QH, 1); a.jmp(f"jpl{c}", cc="NZ", neg=True)
        a.movrr0(0x26, Q); a.movrr(TY, 0x26); a.an(TY, 0xC0); a.jmp("pfar", cc="NZ")   # t >= 320
        a.ldw(1, PIXA + 256)
        a.label(f"jpl{c}")
        a.movrr0(0x26, Q); a.ld_ro(TY, 0x26, ireg=1); a.movrr0(0x26, TY)
        a.ld(out, 128)
        neg = (sgn > 0)                                                # x: X < 0 subtracts; y: Y >= 0 subtracts
        a.an(SC, 1); a.jmp(f"jps{c}", cc="NZ" if neg else "NZ", neg=not neg)
        a.addrr(out, 0x26); a.jmp(f"jpe{c}")
        a.label(f"jps{c}"); a.subrr(out, 0x26)
        a.label(f"jpe{c}")
    a.rtn()
    a.label("pfar"); or1(a, CODER, 0x20); a.rtn()


def emit_tidy(a):
    """One tidying step. $1D, $1E: columns a, b as byte offsets (6 j); $1F: 0 orth, 1 norm; $1A: VEC + 24 k, low."""
    a.label("tidy")
    for off, dst in ((0x1D, 0x00), (0x1E, 0x08)):
        a.movrr(T, off); a.addrr(T, 0x1A); a.movrr0(0x39, T); a.ld(0x79, VEC >> 8)
        a.ldm(dst, dst + 5, ireg=1, bank1=False)
    D = 0x68
    a.ld(D, 0); a.ld(D + 1, 0)
    for i in range(3):
        a.movrr(MA, 0x01 + 2 * i); a.movrr(MB, 0x09 + 2 * i); a.cal("mul")
        a.movrr0(0x10, MP); a.movrr0(0x11, MP + 1); a.addm(D, 0x10, 2)
    a.movrr(T, 0x1F); a.an(T, 1); a.jmp("tyo", cc="NZ", neg=True)
    a.ld0(0x10, 12544 & 0xFF); a.ld0(0x11, 12544 >> 8); a.subm(D, 0x10, 2)
    a.label("tyo")
    asrn(a, D, 5)
    for i in range(3):
        a.movrr0(0x12, D); a.movrr(MA, 0x12); a.movrr(MB, 0x01 + 2 * i); a.cal("mul")
        asrn(a, MP, 1)
        a.movrr(T, 0x1F); a.an(T, 1); a.jmp(f"ty{i}", cc="NZ", neg=True); asrn(a, MP, 1); a.label(f"ty{i}")
        t = TK(0x08 + 2 * i)
        a.movrr0(0x12, MP); a.movrr0(0x13, MP + 1); a.movrr(t, 0x12); a.movrr(t + 1, 0x13)
        a.subm0(0x08 + 2 * i, t, 2)
    a.movrr(T, 0x1E); a.addrr(T, 0x1A); a.movrr0(0x3A, T); a.ld(0x7A, VEC >> 8); a.sbw(2, 1)
    a.stm(0x08, 0x0D, ireg=2, bank1=False)
    a.rtn()


def emit_edge(a, line_entry):
    """One edge: $30, $31 = its vertices. Skipped when both are beyond one plane or one is far."""
    a.label("edge")
    a.ldw(1, VCODE); a.ld_ro(T, 0x30, ireg=1); a.movrr0(CCA, T); a.ld_ro(T, 0x31, ireg=1); a.movrr0(CCB, T)
    a.movrr(T, CCA); a.andrr(T, CCB); a.jmp("eskip", cc="NZ")
    a.movrr(T, CCA); a.orrr(T, CCB); a.an(T, 0x30); a.jmp("eclip", cc="NZ")     # far or behind: clip in 3D
    for tab, (ra, rb) in ((VSX, (L.XA, L.XB)), (VSY, (L.YA, L.YB))):
        a.ldw(1, tab); a.ld_ro(T, 0x30, ireg=1); a.movrr0(ra, T); a.ld_ro(T, 0x31, ireg=1); a.movrr0(rb, T)
    a.jmp(line_entry)
    a.label("eskip"); a.rtn()


def emit_clip(a, line_entry):
    """clip_edge, step for step. Only edges with a far or behind end come here."""
    def cvx(src, dst):                              # RAM dst <- VXYZ[bank-0 src]
        a.movrr(T, src); a.movrr0(0x16, T); a.ldw(2, dst - 1); a.cal("cvx")
    def copy(src, dst):
        a.ldw(1, src); a.ldm(0x10, 0x15, ireg=1, bank1=False); a.ldw(2, dst - 1); a.stm(0x10, 0x15, ireg=2, bank1=False)
    def stored(v, x, y, c):                         # an end's vertex-stage point and code
        for tab, r in ((VSX, x), (VSY, y), (VCODE, c)):
            a.ldw(1, tab); a.ld_ro(T, v, ireg=1); a.movrr0(r, T)
    def clipped(x, y, c):
        a.movrr0(x, SX); a.movrr0(y, SY); a.movrr0(c, CODER)
    a.label("eclip")
    a.ldw(2, CLE); a.st_io(EC, 2, 0)                # the edge loop's counter: W overlaps it
    a.movrr(T, CCA); a.an(T, 0x30); a.jmp("ecab", cc="NZ")
    cvx(0x30, CLG); cvx(0x31, CLB); a.cal("cbis")   # A projects, B doesn't
    clipped(L.XB, L.YB, CCB); stored(0x30, L.XA, L.YA, CCA); a.jmp("ecdr")
    a.label("ecab")
    a.movrr(T, CCB); a.an(T, 0x30); a.jmp("ecbb", cc="NZ")
    cvx(0x31, CLG); cvx(0x30, CLB); a.cal("cbis")   # B projects, A doesn't
    clipped(L.XA, L.YA, CCA); stored(0x31, L.XB, L.YB, CCB); a.jmp("ecdr")
    a.label("ecbb")                                 # neither: look for an inside point at 1/2, 1/4, 3/4
    cvx(0x30, CLG); cvx(0x31, CLB); a.cal("cmid"); a.cal("cin"); a.an(0x5E, 0xFF); a.jmp("ecf", cc="NZ")
    copy(CLM, CLB); a.cal("cmid"); a.cal("cin"); a.an(0x5E, 0xFF); a.jmp("ecf", cc="NZ")
    copy(CLB, CLG); cvx(0x31, CLB); a.cal("cmid"); a.cal("cin"); a.an(0x5E, 0xFF); a.jmp("ecf", cc="NZ")
    a.jmp("ecx")
    a.label("ecf")
    copy(CLM, CLI)
    copy(CLI, CLG); cvx(0x30, CLB); a.cal("cbis")
    a.movrr0(0x10, SX); a.movrr0(0x11, SY); a.movrr0(0x12, CODER); a.ldw(2, CLA - 1); a.stm(0x10, 0x12, ireg=2, bank1=False)
    copy(CLI, CLG); cvx(0x31, CLB); a.cal("cbis")
    clipped(L.XB, L.YB, CCB)
    a.ldw(1, CLA); a.ldm(L.XA, L.YA, ireg=1, bank1=False); a.ld_io(CCA, 1, 2)
    a.label("ecdr")
    a.ldw(1, CLE); a.ld_io(EC, 1, 0)
    a.movrr(T, CCA); a.andrr(T, CCB); a.jmp("ecr", cc="NZ")
    a.jmp(line_entry)
    a.label("ecx")
    a.ldw(1, CLE); a.ld_io(EC, 1, 0)
    a.label("ecr"); a.rtn()
    # cvx: RAM (I2 + 1) <- the vertex bank-0 $16 (6 bytes of VXYZ)
    a.label("cvx")
    a.movrr(T, 0x16); a.addrr(T, 0x16); a.addrr(T, 0x16); a.movrr0(0x17, T); a.addrr(T, 0x17)
    a.movrr0(0x39, T); a.ld(0x79, VXYZ >> 8)
    a.ldm(0x10, 0x15, ireg=1, bank1=False); a.stm(0x10, 0x15, ireg=2, bank1=False); a.rtn()
    # cmid: CLM <- mid(CLG, CLB) = g >> 1 + b >> 1 + (g & b & 1), per coordinate
    a.label("cmid")
    a.ldw(1, CLG); a.ldm(0x48, 0x4D, ireg=1)
    a.ldw(1, CLB); a.ldm(0x50, 0x55, ireg=1)
    for i in range(3):
        g, b, k = 0x48 + 2 * i, 0x50 + 2 * i, 0x5B + i
        a.movrr0(0x16, g); a.movrr0(0x17, b); a.movrr(k, 0x16); a.andrr(k, 0x17); a.an(k, 1)
        asrn(a, g, 1); asrn(a, b, 1)
        a.movrr0(0x10 + 2 * i, b); a.movrr0(0x11 + 2 * i, b + 1); a.addm(g, 0x10 + 2 * i, 2)
        a.an(k, 1); a.jmp(f"cm{i}", cc="NZ", neg=True); a.adm_i(g, g + 1, 1); a.label(f"cm{i}")
    a.ldw(2, CLM - 1); a.stm(0x48, 0x4D, ireg=2); a.rtn()
    # cin: $5E <- 1 when CLM is inside the guard frustum: Z >= 256, |X| >> 1 < Z, |Y| >> 1 < Z
    a.label("cin"); a.ld(0x5E, 0)
    loadw(a, CLM)
    t_z(a); a.jmp("cinx", cc="NZ")
    for p, z in ((TX, W + 4), (TY, WZ2)):
        ld16(a, p, W if p == TX else W + 2)
        a.bit_i(p + 1, 0x80); a.jmp(f"ci{p:x}", cc="NZ"); a.cmpm(p, p + 1); a.label(f"ci{p:x}")
        a.an(p + 1, 0xFF); a.rod(p + 1); a.rod(p)
        a.tsbm(p, z, 2); a.jmp("cinx", cc="C", neg=True)
    a.ld(0x5E, 1)
    a.label("cinx"); a.rtn()
    # cbis: bisect CLG (inside) towards CLB (outside) CLIPN times; project CLG -> SX, SY, CODER
    a.label("cbis"); a.ld(0x5F, CLIPN)
    a.label("cbl"); a.cal("cmid"); a.cal("cin"); a.an(0x5E, 0xFF); a.jmp("cbb", cc="NZ", neg=True)
    copy(CLM, CLG); a.jmp("cbn")
    a.label("cbb"); copy(CLM, CLB)
    a.label("cbn"); a.sb(0x5F, 1); a.jmp("cbl", cc="NZ")
    loadw(a, CLG); a.cal("outcode"); a.cal("projx"); a.rtn()


# ---------------------------------------------------------------- the solid drawing, natively
# draw_solid step for step. SOLC: the routines. VXL.. (RAM): each vertex's 16-bit screen point, at
# the same low byte as its VCODE entry. CUTN, CUTP: per face, the near-plane cuts so far (2 points).
SOLC = (0x36F0, 0xA520, 0xB8A0, 0x3180 if MODE != "both" else 0x9E00, 0x2AA0, 0xBED0, 0x8700)   # p16, ncut; the edge pass; the walker; its fast rows; the left split; the right; mu16, dv32
SOLE = (0x3880, 0xA800, 0xBC00, 0x3400 if MODE != "both" else 0x9FD0, 0x2CA0, 0xC000, 0x8800)
SOLT = [(0x3100 if MODE != "both" else 0x2A00) + 0x50 * k for k in range(len(OBJS))]   # per object: EACT (a byte per edge), FBLK (per face)
VXL, VXH, VYL, VYH = 0x4DB0, 0x4DD0, 0x4DF0, 0x4E10
CUTN, CUTP = 0x4C00, 0x4C20
PX, PY = 0x64, 0x6C                                 # bank 1: p16's point
MODE_ = 0x5C                                        # bank 1: the walker's mode, 0 boundary, 1 line
assert VXL & 0xFF == VCODE & 0xFF and CUTN & 0xFF == 0


def edge_act(o, e):
    """Bits 2 (v1 + 2 v2) .. +1: what edge e draws for each visibility of its faces (1 boundary of f2,
    3 boundary of f1 or the slot, 2 line)."""
    va, vb, f1, f2 = o.EDGES[e]
    out = 0
    for v1 in (0, 1):
        for v2 in (0, 1):
            if f1 == f2: act = 1 if v1 and v2 else 0
            else:
                sides = [o.BLACK[f1] if v1 else None, o.BLACK[f2] if v2 else None]
                nb = sides.count(True)
                isline = sides[0] == sides[1] and sides[0] is not None or set(sides) == {False, None}
                act = (1 if nb == 1 else 0) | (2 if isline else 0)
                if nb == 1 and sides[0]: act = 3          # a boundary of f1 (its interior on the edge's + side)
            if f1 == f2 and act: act = 3
            out |= act << (2 * (v1 + 2 * v2))
    return out


def solid_tables():
    out = []
    for k, o in enumerate(OBJS):
        t = bytes(edge_act(o, e) for e in range(len(o.EDGES))) + bytes(int(b) for b in o.BLACK)
        assert len(t) <= 0x50
        out.append((SOLT[k], t))
    return out


def emit_solid(ac, ab, aa, ad, ae, af, ag):
    a = ac
    def mov16(dst1, src1, via=0x14):                # bank-1 pair <- bank-1 pair
        a.movrr0(via, src1); a.movrr0(via + 1, src1 + 1); a.movrr(dst1, via); a.movrr(dst1 + 1, via + 1)

    # p16: W (Z >= 256) -> PX, PY: t = |X| 128 / Z (whole part by subtraction, then 7 bits by div),
    # pix = (3 t + 4) >> 3, x = 48 +- pix, y = 32 -+ pix
    a.label("p16")
    for c, out, base, sub_if_pos, tp, tn in ((0, PX, 48, False, TXPA, TXNA), (2, PY, 32, True, TYPA, TYNA)):
        ld16(a, R, W + c); a.ld(SC, 0); a.bit_i(R + 1, 0x80); a.jmp(f"p6p{c}", cc="NZ")
        a.cmpm(R, R + 1); a.ld(SC, 1)
        a.label(f"p6p{c}"); a.ld(QH, 0)
        a.label(f"p6i{c}"); a.tsbm(R, W + 4, 2); a.jmp(f"p6f{c}", cc="C")
        a.subm(R, W + 4, 2); a.sb(QH, -(1) & 0xFF); a.jmp(f"p6i{c}")
        a.label(f"p6f{c}"); a.cal("div")
        a.an(QH, 0xFF); a.jmp(f"p6w{c}", cc="NZ")      # t < 128: the projection tables, as inside
        a.movrr0(0x26, Q); a.an(SC, 0xFF); a.jmp(f"p6t{c}", cc="NZ")
        a.ldw(1, tp); a.jmp(f"p6u{c}")
        a.label(f"p6t{c}"); a.ldw(1, tn)
        a.label(f"p6u{c}"); a.ld_ro(out, 0x26, ireg=1); a.ld(out + 1, 0)
        if c:                                       # 32 - pix can go below 0
            a.bit_i(out, 0x80); a.jmp(f"p6e{c}", cc="NZ"); a.ld(out + 1, 0xFF)
        a.jmp(f"p6e{c}")
        a.label(f"p6w{c}")
        U = 0x54
        a.movrr0(0x14, Q); a.movrr(U, 0x14); a.biu(U); a.movrr0(0x14, QH); a.movrr(U + 1, 0x14)
        a.rod(U + 1); a.rod(U)                       # t = QH 128 + Q
        a.movrr0(0x14, U); a.movrr0(0x15, U + 1); a.addm(U, 0x14, 2); a.addm(U, 0x14, 2); a.adm_i(U, U + 1, 4)
        a.shr16(U, U + 1, 3)
        a.movrr0(0x14, U); a.movrr0(0x15, U + 1); a.ld(out, base); a.ld(out + 1, 0)
        a.an(SC, 0xFF); a.jmp(f"p6s{c}", cc="NZ" if sub_if_pos else "NZ", neg=sub_if_pos)
        a.addm(out, 0x14, 2); a.jmp(f"p6e{c}")
        a.label(f"p6s{c}"); a.subm(out, 0x14, 2)
        a.label(f"p6e{c}")
    a.rtn()

    # the edges: per edge, what it draws (EACT by its faces' visibility), its ends (a near-plane
    # cut for an end behind, noted for the faces it closes), then the walker; then each face's cut
    def ldpt(v0, dst):                              # bank-0 dst..dst+3 <- vertex (bank-0 v0)'s point
        a.movrr(0x59, v0); a.sb(0x59, -(VXL & 0xFF) & 0xFF); a.movrr0(0x39, 0x59); a.ld(0x79, VXL >> 8)
        for k in range(4): a.ld_io(dst + k, 1, 0x20 * k)
    a = ab
    a.label("sedges")
    a.ldm_fill(0x10, 0x17, 0); a.ldw(2, CUTN - 1)
    for _ in range(3): a.stm(0x10, 0x17, ireg=2, bank1=False)
    a.ldw(1, CUR); a.ld_io(EC, 1, D_EC)
    a.label("sel")
    a.ldw(2, CLE); a.st_io(EC, 2, 0); a.ld0(0x36, 0)           # $36: 1 when the ends run vb, va (va behind)
    iset(a, 1, D_EDGT); a.ldm_ro(0x40, EC, 4, ireg=1)
    for k in range(4): a.movrr0(0x30 + k, 0x40 + k)          # va, vb, f1, f2 (bank 0)
    a.movrr(0x59, EC); a.shr(0x59, 2); a.movrr0(0x26, 0x59); iset(a, 1, D_EACT); a.ld_ro(0x47, 0x26, ireg=1)
    a.ldw(1, VIS)
    a.ld_ro(0x59, 0x32, ireg=1); a.an(0x59, 0xFF); a.jmp("sa1", cc="NZ", neg=True); a.shr(0x47, 2); a.label("sa1")
    a.ld_ro(0x59, 0x33, ireg=1); a.an(0x59, 0xFF); a.jmp("sa2", cc="NZ", neg=True); a.shr(0x47, 4); a.label("sa2")
    a.an(0x47, 3); a.jmp("zsnx", cc="NZ", neg=True)
    a.movrr0(0x34, 0x47)
    a.ldw(1, VCODE); a.ld_ro(0x56, 0x30, ireg=1); a.ld_ro(0x57, 0x31, ireg=1)
    a.movrr0(0x26, 0x57); a.movrr0(0x27, 0x56); a.movrr(0x58, 0x27); a.andrr(0x58, 0x26)     # both
    a.bit_i(0x58, 16); a.jmp("zsnx", cc="NZ", neg=True)        # both behind
    a.bit_i(0x56, 16); a.jmp("sab", cc="NZ", neg=True)
    a.bit_i(0x57, 16); a.jmp("sbb", cc="NZ", neg=True)
    ldpt(0x30, 0x18); ldpt(0x31, 0x1C); a.jmp("sdr")
    def cvx(src, dst):
        a.movrr(T, src); a.movrr0(0x16, T); a.ldw(2, dst - 1); a.cal("cvx")
    a.label("sab"); cvx(0x31, CLG); cvx(0x30, CLB); a.movrr(0x59, 0x31); a.movrr0(0x35, 0x59); a.ld0(0x36, 1); a.jmp("scut")
    a.label("sbb"); cvx(0x30, CLG); cvx(0x31, CLB); a.movrr(0x59, 0x30); a.movrr0(0x35, 0x59)
    a.label("scut"); a.cal("ncut")
    a.ld(0x5B, 0); a.movrr(0x59, 0x32); a.subrr(0x59, 0x33); a.jmp("scd", cc="NZ"); a.ld(0x5B, 1)
    a.label("scd")
    a.movrr(0x5A, 0x36)                                         # the slot: 0 where f's winding leaves the
    a.movrr(0x59, 0x32); a.movrr0(0x26, 0x59); a.cal("cutf")    # near plane (f1 runs va -> vb, f2 back)
    a.an(0x5B, 0xFF); a.jmp("sce", cc="NZ")
    a.movrr(0x5A, 0x36); a.xr(0x5A, 1)
    a.movrr(0x59, 0x33); a.movrr0(0x26, 0x59); a.cal("cutf")
    a.label("sce")
    for k, r in enumerate((PX, PX + 1, PY, PY + 1)): a.movrr0(0x1C + k, r)
    ldpt(0x35, 0x18)
    a.label("sdr")
    a.movrr(0x59, 0x34); a.an(0x59, 1); a.jmp("sln", cc="NZ", neg=True)
    a.movrr0(0x27, 0x58); a.movrr(0x59, 0x27); a.an(0x59, 0xFD); a.jmp("zsnx", cc="NZ")
    a.movrr(0x59, 0x34); a.shr(0x59, 1); a.xorrr(0x59, 0x36); a.xr(0x59, 1); a.cal("radj")   # its side, as the ends run
    a.ld(MODE_, 0); a.cal("sw"); a.jmp("zsnx")
    a.label("sln"); a.an(0x58, 0xFF); a.jmp("zsnx", cc="NZ")
    a.ld(MODE_, 1); a.cal("sw")
    a.label("zsnx")
    a.ldw(1, CLE); a.ld_io(EC, 1, 0); a._reg_imm(0x0B, EC, 4); a.jmp("sel", cc="C", neg=True)
    # each face with two cuts: the cut closes it
    a.ldw(1, CUR); a.ld_io(0x26, 1, D_NF2); a.movrr(0x5E, 0x26); a.shr(0x5E, 1); a.ld(0x5B, 0)
    a.label("zscl")
    a.movrr0(0x26, 0x5B); a.ldw(1, CUTN); a.ld_ro(0x59, 0x26, ireg=1); a.sb(0x59, 2); a.jmp("scn", cc="NZ")
    a.movrr(0x4D, 0x26); a.shl(0x4D, 3); a.sb(0x4D, -(CUTP & 0xFF) & 0xFF); a.movrr0(0x39, 0x4D); a.ld(0x79, CUTP >> 8)
    a.ldm_io(0x18, 0x1F, 1, 0); a.ld(0x59, 0); a.cal("radj"); a.ld(MODE_, 0); a.cal("sw")
    a.label("scn"); a.sb(0x5B, -(1) & 0xFF); a.sb(0x5E, 1); a.jmp("zscl", cc="NZ")
    a.rtn()
    # radj: a boundary A ($18) -> B ($1C) whose face is on side $59 (0/1, with RIGHT_K): if that makes it
    # the face's right-hand edge, one column on, so the span covers it (SD's toggle at x starts a span)
    a.label("radj")
    a.movrr(0x42, 0x1E); a.movrr(0x43, 0x1F); a.subm(0x42, 0x1A, 2)
    a.bit_i(0x43, 0x80); a.jmp("rj1", cc="NZ", neg=True); a.xr(0x59, 1)          # B below A
    a.label("rj1"); a.an(0x59, 0xFF); a.jmp("rjr", cc="NZ", neg=True)
    for r in (0x18, 0x1C):
        a.ad(r, 1); a.jmp(f"rj{r}", cc="C", neg=True); a.ad(r + 1, 1); a.label(f"rj{r}")
    a.label("rjr"); a.rtn()

    # cutf: face (bank-0 $26) visible, and black or (bank-1 $5B) the slot: note PX, PY as its next cut
    a.label("cutf")
    a.ldw(1, VIS); a.ld_ro(0x59, 0x26, ireg=1); a.an(0x59, 0xFF); a.jmp("cfr", cc="NZ", neg=True)
    a.an(0x5B, 0xFF); a.jmp("cfa", cc="NZ")
    iset(a, 1, D_FBLK); a.ld_ro(0x59, 0x26, ireg=1); a.an(0x59, 0xFF); a.jmp("cfr", cc="NZ", neg=True)
    a.label("cfa")
    a.ldw(1, CUTN); a.ld_ro(0x59, 0x26, ireg=1); a.sb(0x59, 2); a.jmp("cfr", cc="C", neg=True)
    a.sb(0x59, -(3) & 0xFF); a.movrr(0x4D, 0x26); a.movrr0(0x3A, 0x4D); a.ld(0x7A, CUTN >> 8)
    a.movrr0(0x27, 0x59); a.st_io(0x27, 2, 0)                  # the count, n + 1
    a.shl(0x4D, 3); a.sb(0x4D, -(CUTP & 0xFF) & 0xFF); a.an(0x5A, 0xFF); a.jmp("cfb", cc="NZ", neg=True); a.sb(0x4D, -(4) & 0xFF)
    a.label("cfb")
    a.movrr0(0x3A, 0x4D)
    for k, r in enumerate((PX, PX + 1, PY, PY + 1)): a.movrr0(0x10 + k, r)
    a.stm_io(0x10, 0x13, 2, 0)
    a.label("cfr"); a.rtn()

    # sw: the edge A (bank 0 $18: x, $1A: y) to B ($1C, $1E), 16-bit, as boundary or line toggles
    # (SD.boundary, SD.line), each row clipped: left of the screen to column 0, right of it dropped
    a = aa
    a.label("sw16")                                  # (the 16-bit set-up; "sw" below tries 8 bits first)
    a.movrr(0x4A, 0x1E); a.movrr(0x4B, 0x1F); a.subm(0x4A, 0x1A, 2)        # N = yb - ya
    a.movrr(0x40, 0x1C); a.movrr(0x41, 0x1D); a.subm(0x40, 0x18, 2)        # DX = xb - xa
    a.bit_i(0x4B, 0x80); a.jmp("swa", cc="NZ")
    a.cmpm(0x4A, 0x4B); a.cmpm(0x40, 0x41)                                 # B on top
    a.movrr(0x50, 0x1C); a.movrr(0x51, 0x1D); a.movrr(0x42, 0x1E); a.movrr(0x43, 0x1F); a.jmp("swt")
    a.label("swa"); a.movrr(0x50, 0x18); a.movrr(0x51, 0x19); a.movrr(0x42, 0x1A); a.movrr(0x43, 0x1B)
    a.label("swt")
    a.an(0x4A, 0xFF); a.jmp("swn", cc="NZ"); a.an(0x4B, 0xFF); a.jmp("swn", cc="NZ")
    # level: a line's one row, lo .. hi
    a.an(MODE_, 0xFF); a.jmp("swr", cc="NZ", neg=True)
    a.bit_i(0x43, 0x80); a.jmp("swr", cc="NZ", neg=True); a.an(0x43, 0xFF); a.jmp("swr", cc="NZ")
    a.movrr0(0x10, 0x42); a.movrr(0x59, 0x10); a.sb(0x59, 64); a.jmp("swr", cc="C", neg=True)
    a.bit_i(0x41, 0x80); a.jmp("swlp", cc="NZ")
    a.movrr(0x44, 0x1C); a.movrr(0x45, 0x1D); a.movrr(0x46, 0x18); a.movrr(0x47, 0x19); a.jmp("swlq")
    a.label("swlp"); a.movrr(0x44, 0x18); a.movrr(0x45, 0x19); a.movrr(0x46, 0x1C); a.movrr(0x47, 0x1D)
    a.label("swlq"); a.adm_i(0x46, 0x47, 1)
    a.movrr0(0x16, 0x42); a.movrr(0x59, 0x16); a.sb(0x59, -(0xC0) & 0xFF); a.movrr0(0x17, 0x59)
    a.cal("rowp"); a.jmp("lh")
    a.label("swn")
    a.ld(0x4E, 0); a.bit_i(0x41, 0x80); a.jmp("swp", cc="NZ"); a.cmpm(0x40, 0x41); a.ld(0x4E, 1)
    a.label("swp")
    # rows: r1 = min(rt + n, 64), r0 = max(rt, 0), k = r0 - rt
    mov16(0x48, 0x42); a.movrr0(0x10, 0x4A); a.movrr0(0x11, 0x4B); a.addm(0x48, 0x10, 2)
    a.bit_i(0x49, 0x80); a.jmp("swr", cc="NZ", neg=True)
    a.an(0x49, 0xFF); a.jmp("swc", cc="NZ"); a.an(0x48, 0xFF); a.jmp("swr", cc="NZ", neg=True)
    a.movrr0(0x10, 0x48); a.movrr(0x59, 0x10); a.sb(0x59, 65); a.jmp("swd", cc="C")
    a.label("swc"); a.ld(0x48, 64)
    a.label("swd"); a.ld(0x6C, 0); a.ld(0x6D, 0)
    a.bit_i(0x43, 0x80); a.jmp("swq", cc="NZ")
    mov16(0x6C, 0x42); a.cmpm(0x6C, 0x6D); a.ld(0x42, 0); a.jmp("swk")
    a.label("swq"); a.an(0x43, 0xFF); a.jmp("swr", cc="NZ")
    a.movrr0(0x10, 0x42); a.movrr(0x59, 0x10); a.sb(0x59, 64); a.jmp("swr", cc="C", neg=True)
    a.label("swk")
    a.movrr0(0x10, 0x48); a.movrr(0x4C, 0x10); a.movrr0(0x11, 0x42); a.subrr(0x4C, 0x11)       # rows
    a.movrr0(0x16, 0x42); a.movrr(0x59, 0x16); a.sb(0x59, -(0xC0) & 0xFF); a.movrr0(0x17, 0x59)         # r0, r0 + $C0
    a.movrr0(0x0A, 0x4A); a.movrr0(0x0B, 0x4B)                                                # N (bank 0)
    a.movrr0(0x02, 0x40); a.movrr0(0x03, 0x41)                                                # |dx| -> RM
    a.ld0(0x00, 0); a.ld0(0x01, 0); a.ld(0x4F, 1)                                             # steep: q = 0
    a.tsbm(0x4A, 0x02, 2); a.jmp("sws", cc="C", neg=True)
    a.ld(0x4F, 0)                                                                             # shallow
    a.label("sws")
    a.ld0(0x08, 1); a.ld0(0x09, 0); a.an(0x4E, 0xFF); a.jmp("sx1", cc="NZ", neg=True); a.ld0(0x08, 0xFF); a.ld0(0x09, 0xFF)
    a.label("sx1")
    a.ld(0x52, 0); a.ld(0x53, 0)
    a.an(0x6C, 0xFF); a.jmp("swm", cc="NZ"); a.an(0x6D, 0xFF); a.jmp("swf", cc="NZ", neg=True)
    a.label("swm")                                                    # from above the screen: k |dx| / n
    a.movrr0(0x10, 0x40); a.movrr0(0x11, 0x41); a.ld0(0x12, 0); a.ld0(0x13, 0)
    a.cal("mu16"); a.cal("dv32")
    mov16(0x52, 0x6A)
    a.an(0x4E, 0xFF); a.jmp("swh", cc="NZ", neg=True); a.cmpm(0x68, 0x69)
    a.label("swh"); a.movrr0(0x10, 0x68); a.movrr0(0x11, 0x69); a.addm(0x50, 0x10, 2)
    # both ends on screen or to its right (0 <= x < 240) and n < 256: the fast rows
    a.label("swf")
    a.ld(0x46, 0); a.an(MODE_, 0xFF); a.jmp("swy", cc="NZ", neg=True)   # a boundary or a steep line that misses the
    a.an(0x4F, 0xFF); a.jmp("swz", cc="NZ", neg=True)          # fast rows: drop its rows right of the screen,
    a.label("swy"); a.ld(0x46, 1)                              # split off those left of it (br)
    a.label("swz")
    a.movrr(0x59, 0x19); a.orrr(0x59, 0x1D); a.orrr(0x59, 0x0B); a.jmp("swo", cc="NZ")
    for r in (0x18, 0x1C): a.movrr(0x59, r); a.sb(0x59, 240); a.jmp("swo", cc="C", neg=True)
    a.jmp("fw")
    a.label("swo"); a.an(0x46, 0xFF); a.jmp("br", cc="NZ"); a.jmp("swl0")
    a.label("swl0")                                  # the rows in 16 bits; shallow: q, rm = |dx| / n
    a.an(0x4F, 0xFF); a.jmp("swl", cc="NZ")
    a.movrr(0x68, 0x02); a.movrr(0x69, 0x03); a.ld(0x6A, 0); a.ld(0x6B, 0); a.cal("dv32")
    a.movrr0(0x02, 0x6A); a.movrr0(0x03, 0x6B)
    a.an(0x4E, 0xFF); a.jmp("swg", cc="NZ", neg=True); a.cmpm(0x68, 0x69)
    a.label("swg"); a.movrr0(0x00, 0x68); a.movrr0(0x01, 0x69)
    a.label("swl")
    a.cal("rowp")
    a.an(MODE_, 0xFF); a.jmp("swli", cc="NZ")
    a.cal("tg"); a.cal("step"); a.jmp("swnx")
    a.label("swli")
    a.movrr0(0x12, 0x50); a.movrr0(0x13, 0x51); a.cal("step"); a.movrr0(0x0C, 0x50); a.movrr0(0x0D, 0x51)
    a.an(0x4F, 0xFF); a.jmp("swl2", cc="NZ", neg=True)
    a.movrr(0x44, 0x12); a.movrr(0x45, 0x13); a.movrr(0x46, 0x12); a.movrr(0x47, 0x13); a.adm_i(0x46, 0x47, 1)
    a.jmp("swl4")
    a.label("swl2"); a.an(0x4E, 0xFF); a.jmp("swl3", cc="NZ")
    a.movrr(0x44, 0x12); a.movrr(0x45, 0x13); a.movrr(0x46, 0x0C); a.movrr(0x47, 0x0D); a.jmp("swl4")
    a.label("swl3")
    a.movrr(0x44, 0x0C); a.movrr(0x45, 0x0D); a.adm_i(0x44, 0x45, 1)
    a.movrr(0x46, 0x12); a.movrr(0x47, 0x13); a.adm_i(0x46, 0x47, 1)
    a.label("swl4"); a.cal("lh"); a.movrr(0x50, 0x0C); a.movrr(0x51, 0x0D)
    a.label("swnx")
    a._reg_imm(0x0B, 0x16, 0xFF); a._reg_imm(0x0B, 0x17, 0xFF)
    a.sb(0x4C, 1); a.jmp("swl", cc="NZ")
    a.label("swr"); a.rtn()

    # ncut: CLG (in front) - CLB (behind) where it crosses Z = 256 -> PX, PY. Per coordinate
    # g +- |b - g| n / D (n = Gz - 256, D = Gz - Bz, halved if D >= 32768); then t = |X| >> 1
    a = ad
    a.label("ncut")
    a.ldw(1, CLG); a.ldm(0x48, 0x4D, ireg=1); a.ldw(1, CLB); a.ldm(0x50, 0x55, ireg=1)
    a.movrr0(0x14, 0x4C); a.movrr0(0x15, 0x4D); a.subm(0x54, 0x14, 2); a.cmpm(0x54, 0x55)     # D ($58 is BOTH)
    mov16(0x5A, 0x4C); a.sb(0x5B, 1)                                                          # n
    a.bit_i(0x55, 0x80); a.jmp("nch", cc="NZ"); a.shr16(0x54, 0x55, 1); a.shr16(0x5A, 0x5B, 1)
    a.label("nch"); a.movrr0(0x0A, 0x54); a.movrr0(0x0B, 0x55)
    a.ld(T, 0); a.cal("nax"); a.movrr0(W, 0x48); a.movrr0(W + 1, 0x49)
    mov16(0x48, 0x4A); mov16(0x50, 0x52); a.cal("nax"); a.movrr0(W + 2, 0x48); a.movrr0(W + 3, 0x49)
    a.movrr0(W + 4, T); a.ld(T, 1); a.movrr0(W + 5, T); a.jmp("p16")           # (X, Y, 256)
    a = ac                                          # (block 1 has the room)
    a.label("nax")                                  # g ($48) +- |b - g| n / D, in place
    a.movrr0(0x10, 0x48); a.movrr0(0x11, 0x49); a.subm(0x50, 0x10, 2)
    a.ld(SC, 0); a.bit_i(0x51, 0x80); a.jmp("ncp", cc="NZ"); a.cmpm(0x50, 0x51); a.ld(SC, 1)
    a.label("ncp")
    a.movrr0(0x10, 0x50); a.movrr0(0x11, 0x51); a.movrr0(0x12, T); a.movrr0(0x13, T); mov16(0x6C, 0x5A)
    a.cal("mu16"); a.cal("dv32"); a.movrr0(0x10, 0x68); a.movrr0(0x11, 0x69)
    a.an(SC, 0xFF); a.jmp("ncs", cc="NZ"); a.addm(0x48, 0x10, 2); a.rtn()
    a.label("ncs"); a.subm(0x48, 0x10, 2)
    a.rtn()
    a = ad

    # fw: the rows with byte Bresenham (biased: E = err - n, carry = step), x + 8 the column's offset
    E_ = 0x4D
    a.label("fw")
    a.ldw(1, ROWHI); a.ld_ro(0x78, 0x16, ireg=1); a.ld_ro(0x55, 0x17, ireg=1); a.ld_ro(0x54, 0x17, ireg=1)   # rowp, inline
    a.movrr0(0x04, 0x40); a.movrr(0x59, 0x0A); a.cmp(0x59); a.movrr0(0x05, 0x59)          # |dx|, -n (bank 0)
    a.ld(0x48, 1); a.an(0x4E, 0xFF); a.jmp("fw2", cc="NZ", neg=True); a.ld(0x48, 0xFF)       # the x step (bank 1)
    a.label("fw2")
    a.movrr0(0x10, 0x52); a.movrr(E_, 0x10); a.addrr(E_, 0x05)                           # E = err - n
    a.movrr0(0x38, 0x50); a.ad(0x38, 8)                                                   # I0: the column's byte
    def tog():
        a.ld_io(0x15, 0, 0); a.xrm0(0x15, 0x55, 1); a.st_io(0x15, 0, 0)
    def tog2():                                     # x and x + 1 together
        a.ldm_io(0x14, 0x15, 0, 0); a.xrm0(0x14, 0x54, 2); a.stm_io(0x14, 0x15, 0, 0)
    def steep(w):
        a.addrr(E_, 0x04); a.jmp(f"{w}n", cc="C", neg=True); a.addm0(0x38, 0x48, 1); a.addrr(E_, 0x05); a.label(f"{w}n")
    def shallow(w):
        a.addrr(E_, 0x04)
        a.label(f"{w}s"); a.addm0(0x38, 0x48, 1); a.addrr(E_, 0x05); a.jmp(f"{w}s", cc="C")
    def nextrow(w):                                 # the count's sb leaves C clear for the rotates
        a.sb(0x4C, 1); a.jmp("fwr", cc="NZ", neg=True); a.rod(0x54); a.rod(0x55); a.jmp(w, cc="C", neg=True)
        a.ld(0x54, 0x80); a.ld(0x55, 0x80); a.sb(0x78, 0xFF); a.jmp(w)
    a.an(MODE_, 0xFF); a.jmp("fwl", cc="NZ")
    a.an(0x4F, 0xFF); a.jmp("fbs", cc="NZ", neg=True)
    a.label("fbt"); tog(); steep("fbt"); nextrow("fbt")                                 # boundary, steep
    a.label("fbs"); tog(); shallow("fbs"); nextrow("fbs")                               # boundary, shallow
    a.label("fwl"); a.an(0x4F, 0xFF); a.jmp("fls", cc="NZ", neg=True)
    a.label("flt"); tog2(); steep("flt"); nextrow("flt")                                # line, steep: x, x + 1
    a.label("fls"); a.an(0x4E, 0xFF); a.jmp("flu", cc="NZ", neg=True); a.ad(0x38, 1)   # line, shallow: going left, + 1
    a.label("flu"); tog(); shallow("flu"); tog(); nextrow("flu")
    a.label("fwr"); a.rtn()

    # bx: a boundary's rows left of the screen (x < 0) are column 0's toggles: count them with one
    # division, toggle column 0 down that run, and walk only the rest (the fast rows if they fit)
    a = ae
    def add_k(reg):                                 # bank-0 row register += k ($45)
        a.movrr(0x59, reg); a.movrr0(0x11, 0x45); a.addrr(0x59, 0x11); a.movrr0(reg, 0x59)
    a.label("bx")
    a.bit_i(0x51, 0x80); a.jmp("bxb", cc="NZ")
    a.an(0x4E, 0xFF); a.jmp("bxa", cc="NZ")                    # x < 0 going left: all left
    a.movrr(0x59, 0x02); a.orrr(0x59, 0x03); a.jmp("bxa", cc="NZ", neg=True)
    mov16(0x6C, 0x50); a.cmpm(0x6C, 0x6D); a.cal("bxk")        # k = rows still left: ceil((-x n - err) / |dx|)
    a.jmp("bxa", cc="C", neg=True)
    a.movrr0(0x10, 0x4C); a.movrr(0x44, 0x10); a.movrr0(0x10, 0x45); a.movrr(0x4C, 0x10)
    a.an(MODE_, 0xFF); a.jmp("bxc", cc="NZ"); a.cal("c0r")     # a steep line's rows left draw nothing
    a.label("bxc")
    a.movrr0(0x10, 0x44); a.movrr(0x4C, 0x10); a.movrr0(0x11, 0x45); a.subrr(0x4C, 0x11)
    a.cal("bxr")
    a.movrr(0x52, 0x02); a.movrr(0x53, 0x03); a.movrr0(0x12, 0x6A); a.movrr0(0x13, 0x6B); a.subm(0x52, 0x12, 2)
    a.sb(0x52, 1); a.jmp("bxe", cc="C", neg=True); a.sb(0x53, 1)
    a.label("bxe"); a.ld(0x50, 0); a.ld(0x51, 0)               # there: x = 0 + r / n, err = r mod n, r = k |dx| - M
    a.an(0x4F, 0xFF); a.jmp("bxf", cc="NZ")
    mov16(0x68, 0x52); a.ld(0x6A, 0); a.ld(0x6B, 0); a.cal("dv32"); mov16(0x50, 0x68); mov16(0x52, 0x6A)
    a.jmp("bxf")
    a.label("bxb")                                  # x >= 0 going left: rows from k on are left
    a.an(0x4E, 0xFF); a.jmp("bxf", cc="NZ", neg=True)
    a.movrr(0x59, 0x19); a.orrr(0x59, 0x1D); a.bit_i(0x59, 0x80); a.jmp("bxf", cc="NZ")   # neither end left
    mov16(0x6C, 0x50); a.adm_i(0x6C, 0x6D, 1); a.cal("bxk")
    a.jmp("bxf", cc="C", neg=True)
    a.movrr(0x46, 0x16); a.movrr(0x47, 0x17); a.cal("bxr")
    a.movrr0(0x10, 0x4C); a.movrr(0x44, 0x10); a.movrr0(0x11, 0x45); a.subrr(0x44, 0x11)
    a.movrr0(0x10, 0x44); a.movrr(0x4C, 0x10); a.an(MODE_, 0xFF); a.jmp("bxd", cc="NZ"); a.cal("c0r")
    a.label("bxd")
    a.movrr0(0x16, 0x46); a.movrr0(0x17, 0x47); a.movrr0(0x10, 0x45); a.movrr(0x4C, 0x10)
    a.label("bxf")                                  # the fast rows: n, |dx| < 256 and every x walked < 240
    a.an(0x4B, 0xFF); a.jmp("swl0", cc="NZ"); a.an(0x41, 0xFF); a.jmp("swl0", cc="NZ")
    a.an(0x51, 0xFF); a.jmp("swl0", cc="NZ"); a.movrr0(0x10, 0x50); a.movrr(0x59, 0x10); a.sb(0x59, 240); a.jmp("swl0", cc="C", neg=True)
    a.an(0x4E, 0xFF); a.jmp("fw", cc="NZ")
    for r in (0x18, 0x1C):                          # going right: the ends (one may be left)
        a.movrr(0x59, r + 1); a.bit_i(0x59, 0x80); a.jmp(f"bxg{r}", cc="NZ", neg=True)
        a.an(0x59, 0xFF); a.jmp("swl0", cc="NZ"); a.movrr(0x59, r); a.sb(0x59, 240); a.jmp("swl0", cc="C", neg=True)
        a.label(f"bxg{r}")
    a.jmp("fw")
    # bxk: k ($45) = ceil((A n - err) / |dx|), A in $6C; C set when k < rows ($4C). N stays n.
    a.label("bxk")
    a.movrr0(0x10, 0x4A); a.movrr0(0x11, 0x4B); a.ld0(0x12, 0); a.ld0(0x13, 0); a.cal("mu16")
    mov16(0x46, 0x52); a.adm_i(0x46, 0x47, 1); a.movrr0(0x10, 0x46); a.movrr0(0x11, 0x47); a.subm(0x68, 0x10, 4)
    a.movrr0(0x0A, 0x40); a.movrr0(0x0B, 0x41)                 # / |dx|: floor((M - 1) / |dx|) + 1
    a.tsbm(0x6A, 0x0A, 2); a.jmp("bko", cc="C", neg=True)
    a.cal("dv32")
    a.an(0x69, 0xFF); a.jmp("bko", cc="NZ"); a.bit_i(0x68, 0x80); a.jmp("bko", cc="NZ", neg=True)
    a.movrr0(0x10, 0x68); a.movrr(0x45, 0x10); a.sb(0x45, 0xFF)
    a.movrr0(0x0A, 0x4A); a.movrr0(0x0B, 0x4B)
    a.movrr0(0x10, 0x45); a.movrr(0x59, 0x10); a.movrr0(0x11, 0x4C); a.subrr(0x59, 0x11); a.rtn()
    a.label("bko"); a.movrr0(0x0A, 0x4A); a.movrr0(0x0B, 0x4B); a.clc(); a.rtn()
    a.label("bxr"); add_k(0x16); add_k(0x17); a.rtn()        # the row += k
    a.label("bxa"); a.an(MODE_, 0xFF); a.jmp("c0r", cc="NZ", neg=True); a.rtn()
    a.label("c0r")                                  # column 0 down $4C rows from row $16
    a.cal("rowp"); a.ld0(0x38, 8)
    a.label("c0l"); tog(); nextrow("c0l")

    # br: rows with x >= 96 draw nothing for a boundary or a steep line. Going right, stop at the
    # first; going left from there, skip to the first row back on screen (x = 95 + ...). Then bx.
    a = af
    def g96(lo, hi, yes, no):                       # the 16-bit x (bank 1 lo, hi): >= 96 -> yes, else on to no
        a.bit_i(hi, 0x80); a.jmp(no, cc="NZ", neg=True); a.an(hi, 0xFF); a.jmp(yes, cc="NZ")
        a.movrr0(0x10, lo); a.movrr(0x59, 0x10); a.sb(0x59, 96); a.jmp(yes, cc="C", neg=True); a.label(no)
    a.label("br")
    a.an(0x4E, 0xFF); a.jmp("brl", cc="NZ")
    g96(0x50, 0x51, "brx", "brq")                     # going right, starting right of the screen: nothing
    for r in (0x18, 0x1C):                          # an end right of the screen: the rows up to it
        a.movrr(0x46, r); a.movrr(0x47, r + 1); g96(0x46, 0x47, "brt", f"brn{r}")
    a.jmp("bx")
    a.label("brt")
    a.ld(0x6C, 96); a.ld(0x6D, 0); a.movrr0(0x14, 0x50); a.movrr0(0x15, 0x51); a.subm(0x6C, 0x14, 2)
    a.cal("bxk"); a.jmp("bx", cc="C", neg=True)
    a.movrr0(0x10, 0x45); a.movrr(0x4C, 0x10); a.jmp("bx")
    a.label("brl")                                  # going left from x >= 96: skip k rows
    g96(0x50, 0x51, "brs", "brv"); a.jmp("bx"); a.label("brs")
    mov16(0x6C, 0x50); a.sb(0x6C, 95); a.jmp("brb", cc="C", neg=True); a.sb(0x6D, 1)
    a.label("brb"); a.cal("bxk"); a.jmp("brx", cc="C", neg=True)
    a.movrr0(0x11, 0x45); a.subrr(0x4C, 0x11); a.cal("bxr")
    a.movrr(0x52, 0x02); a.movrr(0x53, 0x03); a.movrr0(0x12, 0x6A); a.movrr0(0x13, 0x6B); a.subm(0x52, 0x12, 2)
    a.sb(0x52, 1); a.jmp("bre", cc="C", neg=True); a.sb(0x53, 1)
    a.label("bre"); a.ld(0x50, 95); a.ld(0x51, 0)              # x = 95 - r / n, err = r mod n
    a.an(0x4F, 0xFF); a.jmp("bx", cc="NZ")
    mov16(0x68, 0x52); a.ld(0x6A, 0); a.ld(0x6B, 0); a.cal("dv32"); mov16(0x52, 0x6A)
    a.movrr0(0x10, 0x68); a.movrr0(0x11, 0x69); a.subm(0x50, 0x10, 2); a.jmp("bx")
    a.label("brx"); a.rtn()
    a = aa

    a.label("step")                                  # err += rm, x += sx q; a carry past n: x += sx
    a.addm(0x52, 0x02, 2); a.addm(0x50, 0x00, 2); a.tsbm(0x52, 0x0A, 2); a.jmp("stx", cc="C")
    a.subm(0x52, 0x0A, 2); a.addm(0x50, 0x08, 2)
    a.label("stx"); a.rtn()
    a.label("rowp")                                  # row (bank 0 $16) -> its band's page in I0, its bit
    a.ldw(1, ROWHI); a.ld_ro(0x78, 0x16, ireg=1); a.ld_ro(0x55, 0x17, ireg=1); a.ld_ro(0x54, 0x17, ireg=1); a.rtn()
    a.label("tg")                                    # toggle column X ($50, 16-bit): < 0 -> 0, > 95 dropped
    a.bit_i(0x51, 0x80); a.jmp("tgp", cc="NZ")
    a.ld0(0x38, 8); a.jmp("tgt")
    a.label("tgp"); a.an(0x51, 0xFF); a.jmp("tgr", cc="NZ")
    a.movrr0(0x14, 0x50); a.movrr(0x59, 0x14); a.sb(0x59, 96); a.jmp("tgr", cc="C", neg=True)
    a.sb(0x59, -(104) & 0xFF); a.movrr0(0x38, 0x59)
    a.label("tgt"); a.ld_io(0x15, 0, 0); a.xrm0(0x15, 0x55, 1); a.st_io(0x15, 0, 0)
    a.label("tgr"); a.rtn()
    a.label("lh")                                    # a line's row: lo ($44) and hi ($46), if hi >= 1 and lo <= 95
    a.bit_i(0x47, 0x80); a.jmp("lhr", cc="NZ", neg=True)
    a.an(0x47, 0xFF); a.jmp("lh1", cc="NZ"); a.an(0x46, 0xFF); a.jmp("lhr", cc="NZ", neg=True)
    a.label("lh1")
    a.bit_i(0x45, 0x80); a.jmp("lh2", cc="NZ", neg=True)
    a.an(0x45, 0xFF); a.jmp("lhr", cc="NZ")
    a.movrr0(0x14, 0x44); a.movrr(0x59, 0x14); a.sb(0x59, 96); a.jmp("lhr", cc="C", neg=True)
    a.label("lh2")
    mov16(0x50, 0x44); a.cal("tg"); mov16(0x50, 0x46); a.cal("tg")
    a.label("lhr"); a.rtn()
    a = ag
    a.label("mu16")                                  # P ($68, 4 bytes) = k ($6C) x bank-0 $10 (4 bytes)
    a.ldm_fill(0x68, 0x6B, 0); a.ld(0x4D, 16)
    a.an(0x6D, 0xFF); a.jmp("mul6", cc="NZ")              # k < 256: its 8 bits only
    a.movrr0(0x14, 0x6C); a.movrr(0x6D, 0x14); a.ld(0x4D, 8)
    a.label("mul6")
    a.biu(0x68); a.rou(0x69); a.rou(0x6A); a.rou(0x6B); a.biu(0x6C); a.rou(0x6D)
    a.jmp("mun", cc="C", neg=True); a.addm(0x68, 0x10, 4)
    a.label("mun"); a.sb(0x4D, 1); a.jmp("mul6", cc="NZ"); a.rtn()
    a.label("dv32")                                  # P / N (bank 0 $0A): quotient $68, remainder $6A
    a.ld(0x4D, 16)
    a.an(0x6B, 0xFF); a.jmp("dvl", cc="NZ")                # P < 256 N: a quotient below 256, so the first 8
    a.byum(0x68, 0x6B); a.tsbm(0x6A, 0x0A, 2); a.jmp("dv8", cc="C")   # steps only shift: a byte shift, 8 steps
    a.bydm(0x6B, 0x68); a.jmp("dvl")
    a.label("dv8"); a.ld(0x4D, 8)
    a.label("dvl")
    a.biu(0x68); a.rou(0x69); a.rou(0x6A); a.rou(0x6B)
    a.tsbm(0x6A, 0x0A, 2); a.jmp("dvn", cc="C"); a.subm(0x6A, 0x0A, 2); or1(a, 0x68, 1)
    a.label("dvn"); a.sb(0x4D, 1); a.jmp("dvl", cc="NZ"); a.rtn()
    # sw: both ends on screen (bytes, y < 64, x < 240) and not level: the fast rows' inputs in 8 bits
    a.label("sw")
    a.movrr(0x59, 0x19); a.orrr(0x59, 0x1B); a.orrr(0x59, 0x1D); a.orrr(0x59, 0x1F); a.jmp("sw16", cc="NZ")
    for r, lim in ((0x1A, 64), (0x1E, 64), (0x18, 240), (0x1C, 240)):
        a.movrr(0x59, r); a.sb(0x59, lim); a.jmp("sw16", cc="C", neg=True)
    a.movrr(0x4A, 0x1E); a.subrr(0x4A, 0x1A); a.jmp("s8z", cc="NZ", neg=True)   # N = yb - ya; 0: level
    a.jmp("s8a", cc="C", neg=True)
    a.cmp(0x4A); top, bot = (0x1C, 0x1E), 0x18                  # B on top
    a.movrr(0x59, top[1]); a.movrr(0x50, top[0]); a.movrr(0x40, bot); a.subrr(0x40, top[0]); a.jmp("s8b")
    a.label("s8a")
    a.movrr(0x59, 0x1A); a.movrr(0x50, 0x18); a.movrr(0x40, 0x1C); a.subrr(0x40, 0x18)
    a.label("s8b")                                  # |dx|, its sign; row, row + $C0
    a.ld(0x4E, 0); a.jmp("s8c", cc="C", neg=True); a.cmp(0x40); a.ld(0x4E, 1)
    a.label("s8c")
    a.movrr0(0x16, 0x59); a.sb(0x59, 0x40); a.movrr0(0x17, 0x59)
    a.movrr0(0x0A, 0x4A); a.ld0(0x0B, 0); a.movrr0(0x10, 0x4A); a.movrr(0x4C, 0x10)
    a.ld(0x52, 0); a.ld(0x4F, 1); a.movrr0(0x11, 0x40); a.movrr(0x59, 0x10); a.subrr(0x59, 0x11)
    a.jmp("fw", cc="C", neg=True); a.ld(0x4F, 0); a.jmp("fw")  # steep: |dx| <= n
    a.label("s8z"); a.jmp("sw16")
    a = aa


def line_code():
    a = L.build_lines(LINE, LTABS, LENTS)
    a.assemble()
    return a


def subs():
    entry = line_code().labels["line"]
    a = Asm(SUBS); emit_subs(a, entry); emit_tidy(a); emit_edge(a, entry)
    a.clip = Asm(CLIPC); a.clip.labels = a.labels; emit_clip(a.clip, entry)     # one label table
    a.sol = [Asm(o) for o in SOLC]
    for b in a.sol: b.labels = a.labels
    if SOLID: emit_solid(*a.sol)
    a.assemble(); a.clip.assemble()
    for b in a.sol: b.assemble()
    return a


def col(j, i): return W + 6 * j + 2 * i               # bank-0 copy of the columns at $20


def emit_mulr(a, ra, rb):                          # MP = ra * rb (bank-1 regs, kept)
    a.movrr0(0x12, ra); a.movrr(MA, 0x12); a.movrr0(0x12, rb); a.movrr(MB, 0x12); a.cal("mul")


def emit_motion(a, sl, keys):
    """Own turns, own motion, speed, keys, tidying, respawns."""
    if DOCKING:
        a.ldw(1, SEQA); a.ld_io(0x10, 1, 0); a.an0(0x10, 0xFF); a.jmp("seq", cc="NZ")
    for k, o in enumerate(OBJS):
        base = VEC + 24 * k
        for (p, q), n in o.TURNS:
            assert q == p + 1
            assert n > 4
            a.ldw(1, base + 6 * p); a.ldw(2, base + 6 * p - 1); a.ld0(0x1B, n - 4); a.cal("turn")
        if o.MOVE is None: continue
        a.ldw(1, base)
        a.ldm(0x20, 0x27, ireg=1, bank1=False); a.ldm(0x28, 0x2F, ireg=1, bank1=False); a.ldm(0x30, 0x37, ireg=1, bank1=False)
        for i in range(3):
            t = TK(0x32 + 2 * i)
            a.movrr(t, col(2, i) + 1); a.ld(t + 1, 0); a.bit_i(t, 0x80); a.jmp(f"mv{k}{i}", cc="NZ")
            a.ld(t + 1, 0xFF); a.label(f"mv{k}{i}")
            asrn(a, t, o.MOVE); a.addm0(0x32 + 2 * i, t, 2)
        a.ldw(2, base - 1)
        a.stm(0x20, 0x27, ireg=2, bank1=False); a.stm(0x28, 0x2F, ireg=2, bank1=False); a.stm(0x30, 0x37, ireg=2, bank1=False)
    a.ldw(1, SPDA); a.ld_io(0x10, 1, 0); a.movrr(0x44, 0x10); a.ld(0x45, 0)
    for z, step, cnt in ((VEC + 22, 24, len(OBJS)),):                          # speed: each P's Z
        a.ldw(1, z); a.ldw(2, z - 1); a.ld(CNT, cnt)
        a.label(f"spd{step}")
        a.ldm(0x24, 0x25, ireg=1, bank1=False); a.subm0(0x24, 0x44, 2); a.stm(0x24, 0x25, ireg=2, bank1=False)
        a.adw(1, step - 2); a.adw(2, step - 2); a.sb(CNT, 1); a.jmp(f"spd{step}", cc="NZ")
    if keys is None:
        a.pst("KO", 0x44); a.gst_ki(KEYR)
    else:
        a.ld(KEYR, keys)
    for key, p, sgn in (("left", 0, -1), ("right", 0, 1), ("up", 1, 1), ("down", 1, -1)):
        a.bit_i(KEYR, KEYS[key]); a.jmp(f"k{key}", cc="NZ")
        a.ldw(1, VEC + 2 * p); a.ldw(2, VEC + 2 * p - 1); a.cal("kt+" if sgn > 0 else "kt-")
        a.label(f"k{key}")
    emit_star_motion(a)
    # the throttle: +-2 a frame, 0 to SMAX
    a.bit_i(KEYR, KEYS["fast"]); a.jmp("tfast", cc="NZ")
    a.ldw(1, SPDA); a.ld_io(0x10, 1, 0); a.movrr(T, 0x10); a.sb(T, SMAX); a.jmp("tfast", cc="C", neg=True)
    a.movrr(T, 0x10); a.sb(T, -2 & 0xFF); a.movrr0(0x10, T); a.st_io(0x10, 1, 0)
    a.label("tfast")
    a.bit_i(KEYR, KEYS["slow"]); a.jmp("tslow", cc="NZ")
    a.ldw(1, SPDA); a.ld_io(0x10, 1, 0); a.movrr(T, 0x10); a.sb(T, 2); a.jmp("tslow", cc="C")
    a.movrr0(0x10, T); a.st_io(0x10, 1, 0)
    a.label("tslow")
    # tidying: one step a frame for each object; TC steps through the 4-byte entries of TIDYT
    a.ldw(1, TC); a.ld_io(0x1C, 1, 0)
    a.ldw(1, TIDYT); a.ld_ro(T, 0x1C, ireg=1); a.movrr0(0x1D, T)
    a.adw(1, 1); a.ld_ro(T, 0x1C, ireg=1); a.movrr0(0x1E, T)
    a.adw(1, 1); a.ld_ro(T, 0x1C, ireg=1); a.movrr0(0x1F, T)
    for k in range(len(OBJS)):
        a.ld0(0x1A, (VEC + 24 * k) & 0xFF); a.cal("tidy")
    a.movrr(T, 0x1C); a.sb(T, 0xFC); a.sb(T, 24); a.jmp("tcw", cc="C", neg=True); a.sb(T, 0xE8); a.label("tcw")
    a.movrr0(0x1C, T); a.ldw(1, TC); a.st_io(0x1C, 1, 0)
    for k, o in enumerate(OBJS): emit_respawn(a, k, o)


def emit_star_motion(a):
    """star_step: the class flags, then per star keys, streaming and respawn (bytes: sx, sy, flag, 0)."""
    F, V = 0x56, 0x54                               # bank 1: the class flags; (4 speed) >> c
    a.ldw(1, SPDA); a.ld_io(0x10, 1, 0); a.movrr(V, 0x10); a.biu(V); a.biu(V); a.ld(F, 0)
    a.ldw(1, SACC); a.ldw(2, SACC - 1); a.ld(CNT, NCLS)
    a.label("scl")                                  # class c's carry into F: class 0 ends in bit NCLS - 1
    a.ldm(0x55, 0x55, ireg=1); a.movrr0(0x10, V); a.addrr(0x55, 0x10); a.rou(F)
    a.stm(0x55, 0x55, ireg=2); a.rod(V); a.an(V, 0x7F)
    a.sb(CNT, 1); a.jmp("scl", cc="NZ")
    X, Y, t = 0x50, 0x51, 0x55
    def asr4(r):                                    # t <- r >> 4, signed
        a.movrr0(0x10, r); a.movrr(t, 0x10); a.xr(t, 0x80); a.swp(t); a.an(t, 0x0F); a.sb(t, 8)
    def add(r, neg=False):                          # r +-= t
        a.movrr0(0x10, t); (a.subrr if neg else a.addrr)(r, 0x10)
    AK = 0x57                                       # bank 1: the turn keys held
    a.movrr0(0x10, KEYR); a.movrr(AK, 0x10)
    a.an(AK, KEYS["left"] | KEYS["right"] | KEYS["up"] | KEYS["down"])
    a.ldw(1, STARS); a.ldw(2, STARS - 1); a.ld(CNT, NSTARS)
    a.label("stl")
    a.ldm(X, X + 3, ireg=1)
    a.an(AK, 0xFF); a.jmp("sxd", cc="NZ", neg=True)    # no turn keys: skip all four tests
    a.bit_i(KEYR, KEYS["left"]); a.jmp("sxl", cc="NZ"); asr4(Y); add(X); asr4(X); add(Y, True); a.label("sxl")
    a.bit_i(KEYR, KEYS["right"]); a.jmp("sxr", cc="NZ"); asr4(Y); add(X, True); asr4(X); add(Y); a.label("sxr")
    a.bit_i(KEYR, KEYS["up"]); a.jmp("sxu", cc="NZ"); a.sb(Y, SPITCH); a.label("sxu")
    a.bit_i(KEYR, KEYS["down"]); a.jmp("sxd", cc="NZ"); a.sb(Y, -SPITCH & 0xFF); a.label("sxd")
    a.movrr0(0x10, X + 2); a.movrr0(0x11, F); a.movrr(t, 0x11); a.andrr(t, 0x10); a.jmp("sxn", cc="NZ", neg=True)
    for r in (X, Y):                                # stream: r += sign(r) (|r| >> 3)
        a.movrr0(0x10, r); a.movrr(t, 0x10); a.bit_i(t, 0x80); a.jmp(f"sp{r:x}", cc="NZ")
        a.cmp(t); a.rod(t); a.rod(t); a.rod(t); a.an(t, 0x1F); a.cmp(t); a.jmp(f"sa{r:x}")
        a.label(f"sp{r:x}"); a.rod(t); a.rod(t); a.rod(t); a.an(t, 0x1F)
        a.label(f"sa{r:x}"); add(r)
    a.jmp("sxs")
    a.label("sxn"); a.an(AK, 0xFF); a.jmp("snx", cc="NZ", neg=True)   # not moved: it can't have left
    a.label("sxs")                                  # off screen: -96 <= x < 96, -64 <= y < 64
    a.movrr0(0x10, X); a.movrr(t, 0x10); a.xr(t, 0x80); a.sb(t, 32); a.jmp("srs", cc="C"); a.sb(t, 192); a.jmp("srs", cc="C", neg=True)
    a.movrr0(0x10, Y); a.movrr(t, 0x10); a.xr(t, 0x80); a.sb(t, 64); a.jmp("srs", cc="C"); a.sb(t, 128); a.jmp("srs", cc="C", neg=True)
    a.jmp("snx")
    a.label("srs")                                  # a new star from STARTA (4 bytes each), STK steps by 4
    a.ldw(0, STK); a.ld_io(0x38, 0, 0); a.ld(0x78, STARTA >> 8); a.ldm(X, X + 3, ireg=0)
    a.ldw(0, STK); a.ld_io(0x10, 0, 0); a.movrr(t, 0x10); a.sb(t, -4 & 0xFF); a.an(t, 0x7F)
    a.movrr0(0x10, t); a.st_io(0x10, 0, 0)
    a.label("snx")
    a.stm(X, X + 3, ireg=2)
    a.sb(CNT, 1); a.jmp("stl", cc="NZ")


def emit_turn(a):
    """Minsky turn of columns c, c + 1 (I1 at column c, I2 one before): a -= b >> n; b += a >> n
    on each row, n - 4 in bank 0 $1B (n > 4: a nibble shift, then single bits)."""
    A_, B_, t = 0x20, 0x28, 0x40
    def shift():
        asrn(a, t, 4); a.movrr(0x4C, 0x1B)
        lab = f"tsh{next(_lab)}"; a.label(lab)
        asrn(a, t, 1); a.sb(0x4C, 1); a.jmp(lab, cc="NZ")
    a.label("turn"); a.ld(CNT, 3)
    a.label("tnl")
    a.ldm(A_, A_ + 1, ireg=1, bank1=False); a.ldm_io(B_, B_ + 1, 1, 4)
    ld16(a, t, B_); shift(); a.subm0(A_, t, 2)
    ld16(a, t, A_); shift(); a.addm0(B_, t, 2)
    a.stm(A_, A_ + 1, ireg=2, bank1=False); a.st_io(B_, 2, 5); a.st_io(B_ + 1, 2, 6)
    a.sb(CNT, 1); a.jmp("tnl", cc="NZ"); a.rtn()


def emit_keyturn(a):
    """The player's turn on every vector: the pair at I1 (I2 one before), 6 bytes apart.
    kt+: a -= b >> 4; b += a >> 4. kt-: a += b >> 4; b -= a >> 4."""
    for sgn in "+-":
        ops = (a.subm0, a.addm0) if sgn == "+" else (a.addm0, a.subm0)
        a.label(f"kt{sgn}"); a.ld(CNT, 4 * len(OBJS))
        a.label(f"ktl{sgn}")
        a.ldm(W, W + 3, ireg=1, bank1=False)
        t = TK(W); ld16(a, t, W + 2); asrn(a, t, 4); ops[0](W, t, 2)
        t = TK(W + 2); ld16(a, t, W); asrn(a, t, 4); ops[1](W + 2, t, 2)
        a.stm(W, W + 3, ireg=2, bank1=False)
        a.adw(1, 2); a.adw(2, 2); a.sb(CNT, 1); a.jmp(f"ktl{sgn}", cc="NZ"); a.rtn()


import itertools
_lab = itertools.count()


def emit_respawn(a, k, o):
    """Object k comes back from its table of starting places when it leaves the bubble."""
    base, spawna = VEC + 24 * k, o.A["SPAWNA"]
    a.ldw(1, base + 18); a.ldm(0x10, 0x15, ireg=1, bank1=False)
    for reg, lo, span in ((0x15, 128 + o.ZLO, o.ZHI - o.ZLO), (0x11, 93, 70), (0x13, 93, 70)):
        a.movrr(T, reg); a.xr(T, 0x80); a.sb(T, lo); a.jmp(f"resp{k}", cc="C"); a.sb(T, span); a.jmp(f"resp{k}", cc="C", neg=True)
    a.jmp(f"noresp{k}")
    a.label(f"resp{k}")
    a.ldw(1, SPKS[k]); a.ld_io(0x10, 1, 0)
    a.ld(0x78, spawna >> 8); a.movrr(T, 0x10); a.sb(T, -(spawna & 0xFF) & 0xFF); a.movrr0(0x38, T)
    a.ld(0x79, spawna >> 8); a.sb(T, -(24) & 0xFF); a.movrr0(0x39, T)
    a.ldw(2, base - 1); a.bup()
    a.movrr(T, 0x10); a.sb(T, -(32) & 0xFF); a.an(T, 0x7F); a.movrr0(0x10, T); a.ldw(1, SPKS[k]); a.st_io(0x10, 1, 0)
    if o.resets: a.ldw(1, SPDA); a.ld0(0x10, SPEED); a.st_io(0x10, 1, 0)
    if o.kind == "station": a.ldw(1, RESPA); a.ld0(0x10, RESPN); a.st_io(0x10, 1, 0)
    a.label(f"noresp{k}")


LT = KEYR                                          # bank 1: the loops' scratch (the keys are done by then)
VC6, VCV = KEYR, 0x5A                              # bank 1: the vertex loop's 6v and VCODE + v (outcode, project keep them)
EC = 0x20                                          # bank 0: the edge loop's 4e (the edge and line code keep it)
LEND = 0x5B                                        # bank 1: a batch loop's end (low byte of I1)
# The descriptor at CUR: what the render routine needs to know about the object being drawn.
D_VEC, D_P, D_DATA, D_VEND, D_FLAGS, D_VC6, D_VCV, D_NRM, D_NEND, D_OFFT, D_NF2, D_EC, D_EDGT, D_EACT, D_FBLK = \
    0, 2, 4, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, 19, 21
F_SH2, F_DOCK = 1, 2                               # flags: V = (M v) >> 3 (else >> 1); the docking object


def descriptor(k, o):
    vb, nb = ship.batches(o.VERTS), ship.batches(o.NORMS)
    data = o.A["DATA"]; nrm = data + 168 * len(vb); nend = nrm + 168 * len(nb)
    for start, n in ((data, len(vb)), (nrm, len(nb))):      # a loop ends on I1's low byte: no earlier match
        assert all((start + 168 * j) & 0xFF != (start + 168 * n) & 0xFF for j in range(1, n))
    assert o.VSH in (1, 3) and len(o.VERTS) <= 28 and len(o.EDGES) <= 64 and o.A["THT"] & 63 == 0
    w = lambda v: [v & 0xFF, v >> 8]
    d = (w(VEC + 24 * k) + w(VEC + 24 * k + 18) + w(data) + [nrm & 0xFF, (F_SH2 if o.VSH == 3 else 0) | (F_DOCK if o.kind == "station" else 0),
         6 * (len(o.VERTS) - 1), (VCODE & 0xFF) + len(o.VERTS) - 1] + w(nrm) + [nend & 0xFF] + w(o.A["OFFT"]) +
         [2 * len(o.NORMS), 4 * (len(o.EDGES) - 1)] + w(o.A["EDGT"]) + w(SOLT[k]) + w(SOLT[k] + len(o.EDGES)))
    assert len(d) == DESCN
    return bytes(d)


def iset(a, i, k):                                 # I<i> <- the descriptor's word k (bank 0 $11: scratch)
    a.ldw(i, CUR); a.ld_io(0x11, i, k + 1); a.ld_io(0x38 + i, i, k); a.movrr(0x78 + i, 0x11)


def cur(a, dst, k, i=1):                           # bank-1 dst <- the descriptor's byte k, through I<i>
    a.ldw(i, CUR); a.ld_io(0x11, i, k); a.movrr(dst, 0x11)


def skip(a):                                       # all beyond one edge (edges behind the near plane are clipped)
    a.an(0x6F, 0xFF); a.jmp("oret", cc="NZ")


def emit_render(a, lab):
    """Draw the object whose descriptor is at CUR: a subroutine, called for each object."""
    a.label("obj")
    iset(a, 1, D_VEC)                               # the matrix: m_ij = high byte of column j, row i
    a.ldm(0x20, 0x27, ireg=1, bank1=False); a.ldm(0x28, 0x2F, ireg=1, bank1=False); a.ldm(0x30, 0x31, ireg=1, bank1=False)
    for i in range(3):
        for j in range(3): a.movrr(M[3 * i + j], col(j, i) + 1)
    ship.emit_chain_bytes(a)
    # the vertices, four to a batch: matgo reads a batch through I1, which ends on the next one
    cur(a, LEND, D_VEND); iset(a, 1, D_DATA); a.ldw(2, VXYZ - 1)
    a.label("vbl")
    a.cal(lab["matgo"])
    for acc in ACCS: ship.emit_unpack(a, acc)
    for i in range(4):
        for acc in ACCS: a.stm(acc + 2 * i, acc + 2 * i + 1, ireg=2)
    a.movrr0(0x11, LEND); a.movrr(LT, 0x39); a.subrr(LT, 0x11); a.jmp("vbl", cc="NZ")
    # V = (M v) >> 1 (>> 2 more for VSH 3) + P, in place
    cur(a, 0x4F, D_FLAGS); cur(a, LT, D_VCV); a.sb(LT, (VCODE & 0xFF) - 1)      # LT: the vertex count
    iset(a, 0, D_P); a.ldm(0x10, 0x15, ireg=0, bank1=False)                    # (after cur: it uses $11)
    a.ldw(1, VXYZ); a.ldw(2, VXYZ - 1)
    a.label("vsl")
    a.ldm(0x48, 0x4D, ireg=1)
    for c in range(3): asrn(a, 0x48 + 2 * c, 1)
    a.bit_i(0x4F, F_SH2); a.jmp("vsh", cc="NZ")
    for c in range(3): asrn(a, 0x48 + 2 * c, 2)
    a.label("vsh")
    for c in range(3): a.addm(0x48 + 2 * c, 0x10 + 2 * c, 2)
    a.stm(0x48, 0x4D, ireg=2)
    a.sb(LT, 1); a.jmp("vsl", cc="NZ")
    # each vertex: outcode, then project it if it is on screen or off to one side
    a.ld(0x6E, 0); a.ld(0x6F, 0xFF)
    cur(a, VC6, D_VC6); cur(a, VCV, D_VCV)                                         # last vertex first
    a.label("vl")
    a.movrr0(0x39, VC6); a.ld(0x79, VXYZ >> 8)                                    # I1 <- VXYZ + 6v
    if SOLID:                                       # near plane only; the screen bits from the 16-bit point
        a.ldm_io(WZ2, WZ2 + 1, 1, 4); a.ldm(W, W + 5, ireg=1, bank1=False)
        t_z(a); a.jmp("vcb", cc="NZ", neg=True)
        a.cal("outcode"); a.jmp("vcs")             # behind: the full outcode, so its side bits still cull
        a.label("vcb")
        a.cal("p16"); a.ld(CODER, 0)
        for r, lim, lo_bit, hi_bit in ((PX, 96, 2, 1), (PY, 64, 4, 8)):
            a.movrr0(0x26, r + 1); a.movrr(T, 0x26); a.an(T, 0xFF); a.jmp(f"vc0{r}", cc="NZ", neg=True)
            a.an(T, 0x80); a.jmp(f"vcn{r}", cc="NZ")
            or1(a, CODER, hi_bit); a.jmp(f"vcd{r}")
            a.label(f"vcn{r}"); or1(a, CODER, lo_bit); a.jmp(f"vcd{r}")
            a.label(f"vc0{r}"); a.movrr0(0x26, r); a.movrr(T, 0x26); a.sb(T, lim); a.jmp(f"vcd{r}", cc="C")
            or1(a, CODER, hi_bit)
            a.label(f"vcd{r}")
        a.label("vcs")
        a.movrr0(0x26, CODER); a.orrr(0x6E, 0x26); a.andrr(0x6F, 0x26)
        a.movrr0(0x3A, VCV); a.ld(0x7A, VCODE >> 8); a.st_io(0x26, 2, 0)
        a.bit_i(CODER, 16); a.jmp("vnp", cc="NZ", neg=True)
        a.ld(0x7A, VXL >> 8)
        for r, off in ((PX, 0), (PX + 1, 0x20), (PY, 0x40), (PY + 1, 0x60)): a.movrr0(0x26, r); a.st_io(0x26, 2, off)
        a.jmp("vnp")
    a.ldm_io(WZ2, WZ2 + 1, 1, 4); a.ldm(W, W + 5, ireg=1, bank1=False); a.cal("outcode")
    a.movrr0(0x26, CODER); a.orrr(0x6E, 0x26); a.andrr(0x6F, 0x26)
    a.movrr0(0x3A, VCV); a.ld(0x7A, VCODE >> 8)
    a.movrr0(0x26, CODER); a.st_io(0x26, 2, 0)
    a.an(CODER, 0xFF); a.jmp("vpi", cc="NZ")
    a.cal("project"); a.sb(SX, -L.OX & 0xFF); a.sb(SY, -L.OY & 0xFF); a.jmp("vps")   # inside: the 7-step division
    a.label("vpi")
    a.bit_i(CODER, 16); a.jmp("vnp", cc="NZ", neg=True)          # behind the near plane: no projection
    a.cal("projx")
    a.movrr0(0x3A, VCV); a.ld(0x7A, VCODE >> 8)
    a.movrr0(0x26, CODER); a.st_io(0x26, 2, 0)                    # projx can mark it far
    a.label("vps")
    a.movrr0(0x3A, VCV); a.ld(0x7A, VCODE >> 8)
    a.movrr0(0x26, SX); a.st_io(0x26, 2, VSX - VCODE)
    a.movrr0(0x26, SY); a.st_io(0x26, 2, VSY - VCODE)
    a.label("vnp")
    a.sb(VCV, 1); a.sb(VC6, 6); a.jmp("vl", cc="C", neg=True)
    # nothing to draw: done (the station still needs e for the dock check)
    a.ldw(1, CUR); a.ld_io(0x10, 1, D_FLAGS); a.an0(0x10, F_DOCK); a.jmp("odk", cc="NZ")
    skip(a)
    a.label("odk")
    # faces: e = M^T q (the matrix registers again: the vertex stage used them)
    iset(a, 1, D_VEC)
    a.ldm(0x20, 0x27, ireg=1, bank1=False); a.ldm(0x28, 0x2F, ireg=1, bank1=False); a.ldm(0x30, 0x31, ireg=1, bank1=False)
    for i in range(3):
        for j in range(3): a.movrr(M[3 * i + j], col(j, i) + 1)
    iset(a, 1, D_P); a.ldm(0x60, 0x65, ireg=1); a.ld(0x66, 0)
    for i in range(3):
        a.bit_i(0x61 + 2 * i, 0x80); a.jmp(f"pa{i}", cc="NZ"); a.cmpm(0x60 + 2 * i, 0x61 + 2 * i); or1(a, 0x66, 1 << i)
        a.label(f"pa{i}")
    for r, off in ((0x68, 1), (0x69, 0)):
        a.movrr0(0x10, 0x60 + off); a.movrr(r, 0x10)
        for i in (1, 2): a.movrr0(0x10, 0x60 + 2 * i + off); a.orrr(r, 0x10)
    a.an(0x68, 0xFF); a.jmp("shh", cc="NZ")
    a.movrr0(0x10, 0x69); a.ldw(1, SHL); a.ld_ro(0x6A, 0x10, ireg=1); a.jmp("shd")
    a.label("shh"); a.movrr0(0x10, 0x68); a.ldw(1, SHH); a.ld_ro(0x6A, 0x10, ireg=1)
    a.label("shd")
    a.movrr0(0x14, 0x6A); a.movrr(0x6B, 0x14)
    a.label("shl"); a.an(0x6B, 0xFF); a.jmp("shx", cc="NZ", neg=True)
    for i in range(3): a.rod(0x61 + 2 * i); a.rod(0x60 + 2 * i); a.an(0x61 + 2 * i, 0x7F)
    a.sb(0x6B, 1); a.jmp("shl")
    a.label("shx")
    for i in range(3):
        a.bit_i(0x66, 1 << i); a.jmp(f"qs{i}", cc="NZ"); a.cmp(0x60 + 2 * i); a.label(f"qs{i}")
    E = (0x50, 0x52, 0x54)
    for j in range(3):
        a.ld(E[j], 0); a.ld(E[j] + 1, 0)
        for i in range(3):
            emit_mulr(a, M[3 * i + j], 0x60 + 2 * i)
            a.movrr0(0x10 + 2 * j, MP); a.movrr0(0x11 + 2 * j, MP + 1); a.addm(E[j], 0x10 + 2 * j, 2)
        a.ldw(2, DOCKE + 2 * j - 1); a.stm(E[j], E[j] + 1, ireg=2)          # e, for the dock check (the station is last)
        a.biu(E[j]); a.rou(E[j] + 1)
    a.movrr0(0x10, 0x6A); a.ldw(2, DOCKE + 6); a.st_io(0x10, 2, 0)        # s, for the dock check
    skip(a)
    a.movrr0(0x10, 0x6A); iset(a, 1, D_OFFT); a.ld_ro(T, 0x10, ireg=1)     # this s's thresholds to THR
    a.adw(1, 9); a.ld_ro(T + 1, 0x10, ireg=1); a.movrr0(0x11, T + 1); a.movrr(0x78, 0x11); a.movrr(0x79, 0x11)
    a.movrr0(0x38, T); a.ldw(2, CUR); a.ld_io(0x12, 2, D_NF2); a.addrr(T, 0x12); a.movrr0(0x39, T)
    a.ldw(2, THR - 1); a.bup()
    # the faces: +-eh_j as 16-bit forms in bank 0 ($00, $08, $10 and $18, $20, $28), then the object's
    # baked face routine: n . eh by its normals' digits, less the threshold, sign -> VIS
    P_ = 0x6C
    for j in range(3):
        a.movrr0(FPOS + 8 * j, E[j] + 1); a.movrr(P_, FPOS + 8 * j); a.ld(P_ + 1, 0)
        a.bit_i(P_, 0x80); a.jmp(f"fx{j}", cc="NZ"); a.ld(P_ + 1, 0xFF); a.label(f"fx{j}")
        a.movrr0(FPOS + 8 * j + 1, P_ + 1); a.cmpm(P_, P_ + 1)
        a.movrr0(FNEG + 8 * j, P_); a.movrr0(FNEG + 8 * j + 1, P_ + 1)
    a.ldw(0, THR); a.ldw(2, VIS - 1)
    if len(OBJS) == 1: a.cal(f"fc0")
    else:
        st = next(k for k, o in enumerate(OBJS) if o.kind == "station")
        a.ldw(1, CUR); a.ld_io(0x32, 1, D_FLAGS); a.an0(0x32, F_DOCK); a.jmp("fcs", cc="NZ")   # ($10 holds a form)
        a.cal(f"fc{1 - st}"); a.jmp("fcd")
        a.label("fcs"); a.cal(f"fc{st}")
        a.label("fcd")
    if SOLID: a.cal("sedges"); a.label("oret"); a.rtn(); return
    # edges (EDGT: va, vb, f1, f2), drawn when either face is visible
    a.ldw(1, CUR); a.ld_io(EC, 1, D_EC)                 # last edge first
    a.label("el")
    iset(a, 1, D_EDGT); a.ldm_ro(0x40, EC, 4, ireg=1)
    a.ldw(1, VIS)
    a.movrr0(0x26, 0x42); a.ld_ro(LT, 0x26, ireg=1); a.an(LT, 0xFF); a.jmp("edr", cc="NZ")
    a.movrr0(0x26, 0x43); a.ld_ro(LT, 0x26, ireg=1); a.an(LT, 0xFF); a.jmp("esk", cc="NZ", neg=True)
    a.label("edr"); a.movrr0(0x30, 0x40); a.movrr0(0x31, 0x41); a.cal("edge")
    a.label("esk")
    a._reg_imm(0x0B, EC, 4); a.jmp("el", cc="C", neg=True)          # SB (bank 0)
    a.label("oret"); a.rtn()


FACEC = 0x38C0                                     # the face routines (low ROM)
FPOS, FNEG, FACC = 0x00, 0x18, 0x60                # bank 0 +eh, -eh forms (8 apart); bank 1 accumulator


def naf(n):                                        # non-adjacent form: {bit: +-1}
    out, b = {}, 0
    while n:
        if n & 1:
            d = 2 - (n & 3); out[b] = d; n -= d
        n >>= 1; b += 1
    return out


def emit_faces(a, k, o):
    """Object k's face routine: for each face, FACC = n . eh by Horner over its normal's digits,
    then FACC - threshold (I0: THR) and its sign (0 or $FF) to (++I2)."""
    a.label(f"fc{k}")
    for f, n in enumerate(o.NORMS):
        digs = [naf(c) for c in n]
        top = max((b for d in digs for b in d), default=0)
        a.ld(FACC, 0); a.ld(FACC + 1, 0)
        for b in range(top, -1, -1):
            if b < top: a.biu(FACC); a.rou(FACC + 1)
            for j in range(3):
                if b in digs[j]: a.addm(FACC, (FPOS if digs[j][b] > 0 else FNEG) + 8 * j, 2)
        a.cal("ftl")
    a.rtn()


def emit_ftl(a):                                   # a face's tail: less its threshold ((I0)+), sign -> (++I2)
    a.label("ftl"); a.ldm(0x30, 0x31, ireg=0, bank1=False); a.subm(FACC, 0x30, 2)
    a.ld(LT, 0); a.bit_i(FACC + 1, 0x80); a.jmp("ftv", cc="NZ"); a.ld(LT, 0xFF)
    a.label("ftv"); a.st_inc(LT, 2); a.rtn()


def emit_frame(a):
    """Each object through the render routine, then the stars (and the dock check)."""
    for k in range(len(OBJS)):
        a.ldw(0, DESC + 32 * k - 1); a.ldw(1, DESC + 32 * k - 1 + DESCN); a.ldw(2, CUR - 1); a.bup()
        a.cal("obj")
    # stars
    a.label("stars")
    a.ldw(2, STARS); a.ld(0x6E, NSTARS)
    a.label("sl")
    a.ldm(SX, SY, ireg=2); a.adw(2, 2)                  # x = 48 + sx >> 1, y = 31 - sy >> 1
    a.xr(SX, 0x80); a.rod(SX); a.an(SX, 0x7F); a.sb(SX, 16)
    a.xr(SY, 0x80); a.rod(SY); a.an(SY, 0x7F); a.cmp(SY); a.sb(SY, -95 & 0xFF)
    a.movrr0(0x10, SY); a.ldw(1, ROWHI); a.ld_ro(0x78, 0x10, ireg=1)
    a.ldw(1, BITY); a.ld_ro(SC, 0x10, ireg=1)
    a.sb(SX, -8 & 0xFF); a.movrr0(0x38, SX)
    if SOLID:                                           # xored: toggles at x and x + 1
        for off in (0, 1): a.ld_io(0x15, 0, off); a.xrm0(0x15, SC, 1); a.st_io(0x15, 0, off)
    else: a.ld_io(0x15, 0, 0); a.orm0(0x15, SC, 1); a.st_io(0x15, 0, 0)
    a.sb(0x6E, 1); a.jmp("sl", cc="NZ")
    if DOCKING: emit_dock(a)


def emit_dock(a):
    """The dock check (dock_state, step for step), then its status line ORed into band 7."""
    def state(k, last=False):
        if k in (4, 5): a.ld0(0x10, 1 if k == 4 else CRS); a.ldw(2, SEQA); a.st_io(0x10, 2, 0)
        if k == 4: a.ld_io(0x10, 2, DOCKN - SEQA); a.adbm_i(0x10, 0x10, 1); a.st_io(0x10, 2, DOCKN - SEQA)   # BCD
        a.ld(0x4C, 32 * k)
        if not last: a.jmp("dqt")
    def table(off, lo):                                 # bank-0 pair lo <- the s-th entry of a DKT table
        a.ldw(1, DKT + off); a.ld_ro(0x4C, 0x1E, ireg=1); a.movrr0(lo, 0x4C)
        a.ldw(1, DKT + off + 11); a.ld_ro(0x4C, 0x1E, ireg=1); a.movrr0(lo + 1, 0x4C)
    def absw(p):
        a.bit_i(p + 1, 0x80); a.jmp(f"dqa{p:x}", cc="NZ"); a.cmpm(p, p + 1); a.label(f"dqa{p:x}")
    a.ldw(1, DOCKE); a.ldm(0x40, 0x46, ireg=1)        # e (x, y, z) and s
    for p in (0x40, 0x42, 0x44): a.cmpm(p, p + 1)     # c = -e
    a.movrr0(0x1E, 0x46)
    # level: |ay| < |ax| >> 2, from the high bytes of column 0's x and y -> bank 1 $4B (0 or 1)
    a.ldw(1, VEC + 24 * MAIN); a.ld_io(0x10, 1, 1); a.movrr(0x48, 0x10); a.ld_io(0x10, 1, 3); a.movrr(0x49, 0x10)
    for r in (0x48, 0x49):
        a.bit_i(r, 0x80); a.jmp(f"dqb{r:x}", cc="NZ"); a.cmp(r); a.label(f"dqb{r:x}")
    a.an(0x48, 0xFC); a.rod(0x48); a.rod(0x48)
    a.movrr0(0x11, 0x49); a.ld(0x4B, 0); a.subrr(0x48, 0x11)
    a.jmp("dql", cc="C"); a.jmp("dql", cc="NZ", neg=True); a.ld(0x4B, 1)
    a.label("dql")
    # behind: cz <= 0
    a.bit_i(0x45, 0x80); a.jmp("dq0", cc="NZ", neg=True)
    a.ld0(0x14, 1); a.ld0(0x15, 0); a.tsbm(0x44, 0x14, 2); a.jmp("dq0", cc="C")
    # far: ZT[s] < cz
    a.movrr0(0x18, 0x44); a.movrr0(0x19, 0x45)
    a.ldw(1, DKT); a.ld_ro(0x48, 0x1E, ireg=1); a.ldw(1, DKT + 11); a.ld_ro(0x49, 0x1E, ireg=1)
    absw(0x40); absw(0x42)
    a.tsbm(0x48, 0x18, 2); a.jmp("dqn", cc="C", neg=True)
    ld16(a, 0x4C, 0x18); asrn(a, 0x4C, 3)             # the cone: |cx|, |cy| < cz >> 3
    a.movrr0(0x10, 0x4C); a.movrr0(0x11, 0x4D); a.movrr0(0x12, 0x4C); a.movrr0(0x13, 0x4D)
    a.tsbm(0x40, 0x10, 2); a.jmp("dq3", cc="C", neg=True)
    a.tsbm(0x42, 0x12, 2); a.jmp("dq3", cc="C", neg=True)
    a.an(0x4B, 0xFF); a.jmp("dq2", cc="NZ", neg=True); state(1)
    a.label("dq2"); state(2)
    a.label("dq3"); state(3)
    a.label("dq0"); state(0)
    a.label("dqn")                                      # close: beside the station?
    table(66, 0x10); table(66, 0x12)
    a.tsbm(0x40, 0x10, 2); a.jmp("dq3", cc="C", neg=True)
    a.tsbm(0x42, 0x12, 2); a.jmp("dq3", cc="C", neg=True)
    table(22, 0x10); table(44, 0x12)                    # in the slot, level and slow?
    a.tsbm(0x40, 0x10, 2); a.jmp("dq5", cc="C", neg=True)
    a.tsbm(0x42, 0x12, 2); a.jmp("dq5", cc="C", neg=True)
    a.an(0x4B, 0xFF); a.jmp("dq5", cc="NZ", neg=True)
    a.ldw(1, SPDA); a.ld_io(0x10, 1, 0); a.movrr(0x4C, 0x10); a.sb(0x4C, DOCKV + 1); a.jmp("dq5", cc="C", neg=True)
    state(4)
    a.label("dq5"); state(5, last=True)
    a.label("dqt")                                      # OR the 32 columns of MSG + 32 k into band 7
    a.ldw(1, RESPA); a.ld_io(0x10, 1, 0); a.an0(0x10, 0xFF); a.jmp("dqs", cc="NZ", neg=True)
    a.movrr(T, 0x10); a.sb(T, 1); a.movrr0(0x10, T); a.st_io(0x10, 1, 0)       # RESPAWN instead, counting down
    a.ld0(0x39, MSG1 & 0xFF); a.ld(0x79, MSG1 >> 8); a.jmp("dqb")
    a.label("dqs"); a.movrr0(0x39, 0x4C); a.ld(0x79, MSG >> 8)
    a.label("dqb")
    bl = (lambda a_, d: (a_.ldw(0, d), a_.ldw(2, d - 1), a_.cal("blitx"))) if SOLID else blit
    bl(a, FB + 7 * 256 + 8 + TX0)
    a.ld0(0x39, (MSG1 + 64) & 0xFF); a.ld(0x79, MSG1 >> 8)                       # the speed gauge
    bl(a, FB + 7 * 256 + 8 + GX)
    a.ldw(1, SPDA); a.ld_io(0x10, 1, 0); a.movrr(T, 0x10); a.an(T, 0xFE); a.rod(T)
    a.an(T, 0xFF); a.jmp("dqx", cc="NZ", neg=True)
    if SOLID:                                           # the bar as toggles at its two ends
        def tog():
            a.ld_io(0x10, 0, 0); a.movrr(0x48, 0x10); a.xr(0x48, 0x38); a.movrr0(0x10, 0x48); a.st_io(0x10, 0, 0)
        a.ldw(0, FB + 7 * 256 + 8 + GX + 2); tog()
        a.sb(T, -(8 + GX + 2) & 0xFF); a.movrr0(0x38, T); tog()
        a.jmp("dqx")
    a.ldw(0, FB + 7 * 256 + 8 + GX + 2); a.ldw(2, FB + 7 * 256 + 8 + GX + 1)
    a.label("dqf"); a.ldm(0x48, 0x48, ireg=0); or1(a, 0x48, 0x38); a.stm(0x48, 0x48, ireg=2)
    a.sb(T, 1); a.jmp("dqf", cc="NZ")
    a.label("dqx")


def blit(a, dst):                                  # OR 32 bytes from I1 into the frame buffer at dst
    a.ldw(0, dst); a.ldw(2, dst - 1); a.cal("blit")


def emit_blitx(a):                                 # XOR 32 bytes from I1 into the frame buffer at I0 (I2 = I0 - 1)
    a.label("blitx"); a.ld(0x5B, 4)
    a.label("blx")
    a.ldm(0x10, 0x17, ireg=1, bank1=False); a.ldm(0x48, 0x4F, ireg=0)
    a.xrm0(0x10, 0x48, 8); a.stm(0x10, 0x17, ireg=2, bank1=False)
    a.sb(0x5B, 1); a.jmp("blx", cc="NZ"); a.rtn()


def emit_blit(a):
    a.label("blit"); a.ld(0x5B, 4)
    a.label("bll")
    a.ldm(0x10, 0x17, ireg=1, bank1=False); a.ldm(0x48, 0x4F, ireg=0)
    a.orm0(0x10, 0x48, 8); a.stm(0x10, 0x17, ireg=2, bank1=False)
    a.sb(0x5B, 1); a.jmp("bll", cc="NZ"); a.rtn()


def emit_seq(a):
    # A sequence frame: n = SEQ (bank 0 $10), SEQ + 1; at DEND or CEND, SEQ = 0 and the next spawn.
    a.label("seq")
    a.movrr(T, 0x10); a.sb(T, -1 & 0xFF); a.movrr0(0x11, T); a.st_io(0x11, 1, 0)
    for end in (DEND, CEND):
        a.movrr(T, 0x11); a.sb(T, end); a.jmp("sqe", cc="NZ", neg=True)
    a.movrr(T, 0x10); a.sb(T, len(SEQSEG) + 1); a.jmp("sqt", cc="C", neg=True)
    # the rectangles: RIX[n - 1] = segments' address, 4 count; each segment through the line code
    a.movrr(T, 0x10); a.sb(T, 1); a.movrr0(0x10, T)
    a.movrr(T, 0x10); a.addrr(T, 0x10); a.addrr(T, 0x10); a.movrr0(0x10, T)     # 3 (n - 1)
    a.ldw(1, RIX); a.ld_ro(T, 0x10, ireg=1); a.movrr0(0x21, T)
    a.ldw(1, RIX + 1); a.ld_ro(T, 0x10, ireg=1); a.movrr0(0x22, T)
    a.ldw(1, RIX + 2); a.ld_ro(T, 0x10, ireg=1); a.movrr0(EC, T)
    a.label("sql")
    a._reg_imm(0x0B, EC, 4); a.jmp("sqw", cc="C")                  # SB (bank 0): the next segment, if any
    a.movrr(T, 0x21); a.movrr0(0x39, T); a.movrr(0x79, 0x22)
    a.ldm_ro(0x40, EC, 4, ireg=1)
    for r, src in ((L.XA, 0x40), (L.YA, 0x41), (L.XB, 0x42), (L.YB, 0x43)): a.movrr0(r, src)
    a.ld0(CCA, 0); a.ld0(CCB, 0); a.cal(line_code().labels["line"])
    a.jmp("sql")
    a.label("sqt")                                      # DOCKED or CRASH, centred
    a.ld(0x79, MSG >> 8)
    a.movrr(T, 0x10); a.sb(T, CRS); a.jmp("sqd", cc="C")
    a.ld0(0x39, (MSG + 7 * 32) & 0xFF); blit(a, FB + 3 * 256 + 8 + 38); a.jmp("sqw")
    a.label("sqd"); a.ld0(0x39, (MSG + 6 * 32) & 0xFF); blit(a, FB + 2 * 256 + 8 + 36)
    a.ld0(0x39, (MSG1 + 32) & 0xFF); a.ld(0x79, MSG1 >> 8); blit(a, FB + 4 * 256 + 8 + 32)
    for x, tens in ((56, True), (60, False)):           # the count, BCD, one digit at a time
        a.ldw(1, DOCKN); a.ld_io(0x10, 1, 0); a.movrr(T, 0x10)
        if tens: a.swp(T)
        a.an(T, 0x0F); a.biu(T); a.biu(T); a.sb(T, -((MSG1 + 96) & 0xFF) & 0xFF)
        a.movrr0(0x39, T); a.ld(0x79, MSG1 >> 8)
        a.ldw(0, FB + 4 * 256 + 8 + x); a.ldw(2, FB + 4 * 256 + 8 + x - 1)
        a.ldm(0x10, 0x13, ireg=1, bank1=False); a.ldm(0x48, 0x4B, ireg=0)
        a.orm0(0x10, 0x48, 4); a.stm(0x10, 0x13, ireg=2, bank1=False)
    a.jmp("sqw")
    a.label("sqw")                                      # pace the sequence like a flight frame
    a.ld(0x4C, SEQ_OUTER)
    a.label("sqo"); a.ld(0x4D, 0)
    a.label("sqi"); a.sb(0x4D, 1); a.jmp("sqi", cc="NZ")
    a.sb(0x4C, 1); a.jmp("sqo", cc="NZ")
    a.jmp("lcd")
    a.label("sqe")
    a.ld0(0x11, 0); a.st_io(0x11, 1, 0); a.jmp(f"resp{MAIN}")


INITA = 0x2770                                     # the starting world's vectors (ROM, written per build)


def star_bytes(st): return bytes((st[0] & 0xFF, st[1] & 0xFF, 1 << (NCLS - 1 - st[2]), 0))


def init_vectors(w):                               # the vectors, then the stars
    return (b"".join(bytes((c & 0xFF, (c >> 8) & 0xFF)) for v in w.vectors() for c in v) +
            b"".join(star_bytes(st) for st in w.stars))


def build_code(w, keys=None, loop=True):
    lab = ship.misc().labels
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(2, FB + 7); a.ld(0x46, 8)
    a.label("clb"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("clr"); a.stm(0x70, 0x73, ireg=2); a.stm(0x74, 0x77, ireg=2)
    a.sb(0x47, 1); a.jmp("clr", cc="NZ")
    a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp("clb", cc="NZ")
    ship.emit_chains_init(a, lab)
    n = len(init_vectors(w))                            # the world's vectors and stars, from INITA
    a.ldw(0, INITA - 1); a.ldw(1, INITA - 1 + n); a.ldw(2, VEC - 1); a.bup()
    a.ldw(2, TC); a.st_imm(2, 4 * (w.frame % 6), "w")
    for k, b in enumerate(w.bodies): a.ldw(2, SPKS[k]); a.st_imm(2, 32 * b[2], "w")
    a.ldw(2, STK); a.st_imm(2, 4 * w.stark, "w")
    for c in range(NCLS): a.ldw(2, SACC + c); a.st_imm(2, w.sacc[c], "w")
    a.ldw(2, SPDA); a.st_imm(2, w.speed, "w")
    a.ldw(2, SEQA); a.st_imm(2, w.seq, "w")
    a.ldw(2, RESPA); a.st_imm(2, w.respt, "w")
    a.ldw(2, DOCKN); a.st_imm(2, int(str(w.docked % 100), 16), "w")      # BCD
    a.label("A")
    emit_motion(a, None, keys)
    emit_frame(a)
    a.jmp("lcdf" if SOLID else "lcd")
    if DOCKING: emit_seq(a); emit_blit(a)
    if SOLID: emit_blitx(a)
    emit_render(a, lab)
    emit_turn(a); emit_keyturn(a)
    a.faces = Asm(FACEC); a.faces.labels = a.labels      # the ship's baked face routines in low ROM; the station's here
    emit_ftl(a)
    for k, o in enumerate(OBJS): emit_faces(a.faces if o.kind == "ship" else a, k, o)
    a.label("lcd")
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(0, FB + 8); a.ldw(2, FB + 7)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"fb{half}"); a.ld0(0x38, 8); a.ld0(0x3A, 7); a.ld(0x47, 12)
        a.label(f"f{half}")
        a.ldm(0x48, 0x4F, ireg=0); a.swpm(0x48, 0x08, 8)              # rows top first -> the LCD's order
        a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"f{half}", cc="NZ")
        a.sb(0x78, -1 & 0xFF); a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp(f"fb{half}", cc="NZ")
    if SOLID:                                           # the running xor along each row fills the solids
        a.jmp("B")
        a.label("lcdf")
        a.ldm_fill(0x70, 0x77, 0)
        a.ldw(0, FB + 8); a.ldw(2, FB + 7)
        for half in (0, 1):
            p1 = (0x4 << 1) | half
            a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
            a.ld(0x46, 4)
            a.label(f"lfx{half}"); a.ld0(0x38, 8); a.ld0(0x3A, 7); a.ld(0x47, 12); a.ld0(0x30, 0)
            a.label(f"lfy{half}")
            a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
            for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
            a.movrr0(0x30, 0x4F); a.swpm(0x48, 0x08, 8)
            a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"lfy{half}", cc="NZ")
            a.sb(0x78, -1 & 0xFF); a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp(f"lfx{half}", cc="NZ")
        a.jmp("B")
    a.label("B")
    a.jmp("A" if loop else "B")
    for k, v in subs().labels.items():
        assert k not in a.labels, k
        a.labels[k] = v
    return a, [b"".join(ship.batches(o.VERTS)) for o in OBJS]          # (the normals are baked into code)


def segt():
    return bytes(v + o for f in SEQSEG for sg in f for v, o in zip(sg, (L.OX, L.OY, L.OX, L.OY)))


def rix():
    out, a_ = bytearray(), SEGT
    for f in SEQSEG:
        out += bytes((a_ & 0xFF, a_ >> 8, 4 * len(f))); a_ += 4 * len(f)
    assert a_ <= CLIPC
    return bytes(out)


def dif(cols):                                      # solid: columns as toggles, for the running xor to rebuild
    if not SOLID: return cols
    assert cols[-1] == 0
    return bytes(c ^ p for c, p in zip(cols, b"\0" + cols[:-1]))


def msg1():                                        # RESPAWN, TOTAL, the gauge's frame, the digits (4 bytes each)
    fb = np.zeros((64, 96), np.uint8); draw_gauge(fb, 0)
    dig = b""
    for d in "0123456789":
        f = np.zeros((64, 96), np.uint8); ST.text(f, d, 0, 33); dig += band_columns(f, 0, 33, 4)
    return msg_columns("RESPAWN") + msg_columns("TOTAL", 32, 33) + band_columns(fb, GX, 57) + dig


def tables():
    sq = [n * n // 4 for n in range(256)]
    bl = lambda x: x.bit_length()
    per = []
    for k, o in enumerate(OBJS):
        A = o.A
        th = bytearray(64 * 9)
        assert 2 * len(o.NORMS) < 64
        for s_ in range(9):
            th[64 * s_ + 1:64 * s_ + 1 + 2 * len(o.NORMS)] = b"".join(bytes((t & 0xFF, (t >> 8) & 0xFF)) for t in o.TH[s_])
        spawn = bytearray(128)
        for j, (cs, P) in enumerate(o.SPAWNS):
            spawn[32 * j + 1:32 * j + 25] = b"".join(bytes((c & 0xFF, (c >> 8) & 0xFF)) for v in cs + [P] for c in v)
        T_ = A["THT"]
        per += [(A["SPAWNA"], bytes(spawn)), (T_, bytes(th)),
                (A["OFFT"], bytes((T_ + 64 * j) & 0xFF for j in range(9)) + bytes((T_ + 64 * j) >> 8 for j in range(9))),
                (A["EDGT"], bytes(x for e in o.EDGES for x in e)), (DESC + 32 * k, descriptor(k, o))]
    star = b"".join(star_bytes(v) for v in STARTAB)
    return [(TXPA, TXP), (TXNA, TXN), (TYPA, TYP), (TYNA, TYN),
            (SQL, bytes(v & 0xFF for v in sq)), (SQH, bytes(v >> 8 for v in sq)),
            (SHL, bytes(max(0, bl(x) - 6) for x in range(256))), (SHH, bytes(bl(x) + 2 for x in range(256))),
            (STARTA, bytes(star)),
            (TIDYT, b"".join(bytes((6 * ca, 6 * cb, op == "norm", 0)) for op, ca, cb in TIDY)),
            (DKT, bytes(b for t in (ZT, XT, YT, RT) for b in [v & 0xFF for v in t] + [v >> 8 for v in t])),
            (MSG, b"".join(dif(msg_columns(n)) for n in DOCK_NAMES) + msg_columns("DOCKED", 36, 17) + msg_columns("CRASH", 38, 27)),
            (MSG1, dif(msg1()[:32]) + msg1()[32:64] + dif(msg1()[64:96]) + msg1()[96:]),
            (RIX, rix()), (SEGT, segt()), (BITY, bytes(L.BIT[y & 7] for y in range(64))), (PIXA, PIX)] + per


def build(w, keys=None, loop=True, name="rom-flight"):
    a, data = build_code(w, keys, loop)
    la = line_code(); lcode = la.assemble()
    code_ = a.assemble(); ncode = len(code_); faces = a.faces.assemble()
    assert FACEC + len(faces) <= LTABS, hex(FACEC + len(faces))
    assert CODE + ncode <= (0x9E00 if MODE == "both" else 0x9FD0), hex(CODE + ncode)
    sb_ = subs(); sub = sb_.assemble(); clipc = sb_.clip.assemble(); solc = [b.assemble() for b in sb_.sol]
    for o, e, c in zip(SOLC, SOLE, solc): assert o + len(c) <= e, (hex(o), hex(o + len(c)))
    assert CLIPC + len(clipc) <= DESC, hex(CLIPC + len(clipc))
    assert SUBS + len(sub) <= TXPA, hex(SUBS + len(sub))
    rows = bytes((FB >> 8) + (y >> 3) for y in range(64)) + bytes(y & 7 for y in range(64)) + bytes(8 * (y & 7) for y in range(64))
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(MISC, ship.misc().assemble())] + mat.pages() +
             [(CODE, code_), (FACEC, faces), (SUBS, sub), (CLIPC, clipc), (ROWHI, rows)] + [(o.A["DATA"], d) for o, d in zip(OBJS, data)] + [
              (LINE, lcode), (LTABS, L.tables()), (LENTS, L.entries(la.labels)), (INITA, init_vectors(w))] + tables() +
             (list(zip(SOLC, solc)) + solid_tables() if SOLID else []))
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, ncode, len(sub)


def run(dst, labels, extra_env=None, shot=True):
    from PIL import Image
    pgm = os.path.join(ROOT, "out", "flight.pgm")
    sc = os.path.join(ROOT, "out", "flight.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 3000\nscale 1\nshot {pgm}\n")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", **(extra_env or {}))
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    ram = next((bytes.fromhex(l[4:]) for l in err.splitlines() if l.startswith("RAM ")), None)
    return cyc, (np.array(Image.open(pgm)) < 128).astype(np.uint8), ram, err


def record_gif(path, script, ms=100, world=None):
    from PIL import Image
    dst, labels, _, _ = build(world or World(), name="rom-flight-gif")
    rec = os.path.join(ROOT, "out", "flight-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "flight-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 200\nrecord {rec} {ms}\n" + script + "record off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


GIF_SCRIPT = """wait 4000
hold 2500
press LEFT
wait 2500
hold 1200
press UP
wait 3000
hold 2000
press RIGHT
wait 2000
hold 1000
press DOWN
wait 4000
"""


STATION_GIF = """wait 3000
hold 1500
press RANGE
wait 3000
hold 300
press LEFT
wait 3000
hold 1500
press GRAPH
wait 6000
"""


def dock_demo():
    """On the axis, slow, with the spin coming round level as the camera reaches the slot."""
    w = World(); w.cols = axes(math.radians(180), 0, 1.6); w.P = [100, -60, 56 * 85]; w.speed = 12
    return w


def keys_at(k):
    """The key schedule the checks use: a roll, a pitch, then both at once."""
    turn = (KEYS["left"] if 100 <= k < 160 else KEYS["up"] if 220 <= k < 260 else
            KEYS["down"] | KEYS["right"] if 400 <= k < 430 else 0)
    if MODE == "ship": return turn
    return turn | (KEYS["slow"] if 300 <= k < 312 else KEYS["fast"] if 480 <= k < 486 else 0)


CLIP_CASES = [
    ([[3264, 8589, -27160], [-26118, -10009, -6305], [-11370, 25458, 6685]], [1138, -1738, 2846]),
    ([[-19909, 6222, 19672], [16896, 20607, 10582], [-11842, 18940, -17975]], [577, -177, 3651]),
    ([[-19497, -3697, 20695], [5748, -28087, 398], [20221, 4420, 19841]], [-1127, -1049, 3295]),
]


def dock_cases():
    """Worlds placed around the slot, so the checks reach every dock state."""
    out = []
    for roll in (0.0, 0.6):
        for dx, dy in ((0, 0), (500, 0), (0, 150), (1500, 900)):
            for cz in (75, 50, -8):                    # the camera's model z: far, in the slot's depth, behind
                for speed in (12, 30):
                    w = World(); w.cols = axes(math.radians(180), 0, roll)
                    w.P = [dx, dy, 56 * cz]; w.speed = speed; w.docked = 9      # a docking carries to 10
                    out.append(w)
    for n in (1, 2, 7, 13, 14, 15, 30, 39, 64, 70, 83):  # sequence frames, the last of each respawning
        w = World(); w.seq = n; w.docked = 37; out.append(w)
    for r in (1, 5, RESPN):                            # RESPAWN counting down
        w = World(); w.respt = r; out.append(w)
    for cs, P in CLIP_CASES:                           # found by search: both ends out, inside at 1/4 or 3/4, or nowhere
        w = World(); w.cols = [c[:] for c in cs]; w.P = P[:]; w.speed = 0; out.append(w)
    w = dock_demo()                                    # closing on the slot: long lines clipped
    for k in range(98):
        w.step(0)
        if k >= 60 and k % 3 == 0: out.append(w.copy())
    return out


if __name__ == "__main__" and "model" not in sys.argv[1:]:
    for o in OBJS: print(f"{o.kind}: {len(o.VERTS)} vertices, {len(o.FACES)} faces, {len(o.EDGES)} edges")
    print(f"{MODE}: {NSTARS} stars")
    w, states, drifts = World(), [], []
    for k in range(600):
        states.append(w.copy()); w.step(keys_at(k)); drifts.append(drift(w.cols))
    print(f"model: worst departure from orthonormal over 600 frames {max(drifts):.3f}")
    cycles, worst = [], 0
    for k in range(0, 600, 9):
        want = states[k].copy(); want.step(keys_at(k)); fb = want.draw()
        dst, labels, ncode, nsub = build(states[k], keys=keys_at(k), loop=False, name="rom-flight-test")
        cyc, img, _, _ = run(dst, labels)
        diff = int((img[:64, :96] != fb).sum())
        worst = max(worst, diff); cycles.append(cyc)
    if DOCKING:
        seen, dworst = [], 0
        for st in dock_cases():
            want = st.copy(); want.step(0); fb = want.draw(); seen.append(dock_state(want.cols, want.P, want.speed))
            dst, labels, _, _ = build(st, keys=0, loop=False, name="rom-flight-test")
            _, img, ram, _ = run(dst, labels, extra_env={"BENCH_RAM": f"{SEQA:04X},3"})
            dworst = max(dworst, int((img[:64, :96] != fb).sum()))
            assert tuple(ram[:3]) == (want.seq, want.respt, int(str(want.docked % 100), 16)), (st.seq, tuple(ram[:3]))
        print(f"{len(seen)} dock cases checked, pixels unlike the model: worst {dworst}; states",
              {DOCK_NAMES[k]: seen.count(k) for k in sorted(set(seen))})
    print("clip cases in the checked frames:", CLIPS)
    cs = sorted(cycles)
    print(f"{len(cycles)} frames checked, pixels unlike the model: worst {worst}")
    if DOCKING:
        seen = [dock_state(st.cols, st.P, st.speed) for st in states]
        print("dock states over 600 frames:", {DOCK_NAMES[k]: seen.count(k) for k in sorted(set(seen))},
              "speeds", sorted(set(st.speed for st in states)))
    print(f"cycles: min {cs[0]:,}, median {cs[len(cs) // 2]:,}, max {cs[-1]:,}; "
          f"fps at 910 kHz: {910000 / cs[-1]:.1f} .. {910000 / cs[len(cs) // 2]:.1f} .. {910000 / cs[0]:.1f}")
    print(f"code {ncode} bytes, routines {nsub} bytes")
    dst, _, _, _ = build(World(), name=f"rom-flight-{MODE}")
    print(f"looping ROM: {os.path.relpath(dst, ROOT)}")
    if "gif" in sys.argv[1:]:
        gif = {"ship": "flight.gif", "station": "flight-station.gif", "both": "flight-both.gif"}[MODE]
        if MODE == "ship":
            print("gif frames:", record_gif(os.path.join(HERE, gif), GIF_SCRIPT))
        else:
            print("gif frames:", record_gif(os.path.join(HERE, gif), STATION_GIF))
            if MODE == "station": print("docking gif frames:", record_gif(os.path.join(HERE, "flight-dock.gif"), "wait 26000\n",
                                                    world=dock_demo()))


if __name__ == "__main__" and sys.argv[1:2] == ["model"]:
    # the model alone: tidying's effect on drift, culling against exact geometry, a GIF
    from PIL import Image
    real_tidy = tidy
    for on in (False, True):
        tidy = real_tidy if on else (lambda c, k: None)
        w, worst = World(), 0
        for k in range(3000):
            w.step(KEYS["right"] if k % 300 < 40 else KEYS["up"] if k % 500 < 30 else 0)
            worst = max(worst, drift(w.cols))
        print(f"tidying {'on ' if on else 'off'}: worst departure from orthonormal over 3000 frames {worst:.3f}")
    w = World(); bad = tot = shown = 0
    for k in range(3000):
        w.step(KEYS["right"] if k % 300 < 40 else KEYS["up"] if k % 500 < 30 else 0)
        m = np.array([[w.cols[j][i] >> 8 for j in range(3)] for i in range(3)], float)
        o = OBJS[MAIN]
        V = [m @ np.array(v) / 2 ** o.VSH + np.array(w.P) for v in o.VERTS]
        if min(v[2] for v in V) < 300: continue
        shown += 1
        vis, _ = faces_visible(o, w.cols, w.P)
        for f, (n, on) in enumerate(o.FACES):
            exact = (m @ np.array(n)) @ V[min(on)] < 0
            tot += 1; bad += exact != vis[f]
    print(f"culling: {bad} of {tot} face tests differ from exact geometry ({shown} frames with the ship in front)")
    w, frames = World(), []
    for k in range(600):
        w.step(keys_at(k))
        frames.append(Image.fromarray((1 - w.draw()) * 255).resize((288, 192), Image.NEAREST))
    frames[0].save(os.path.join(ROOT, "out", "flight-model.gif"), save_all=True, append_images=frames[1:], duration=70, loop=0)
