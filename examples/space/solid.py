#!/usr/bin/env python3
"""Solid rendering with edge flags, clipped for close-ups: the Python model.

Everything is drawn into one edge-flag buffer (one byte per column per 8-row band, plus spare
columns) and filled by a running xor along each row as it goes to the screen. Edges become
toggles, chosen per edge by what it borders:

    boundary   a visible black face's edge: one toggle per row, at x(r); the fill paints the face.
               An edge between two visible black faces is toggled twice and cancels.
    line       an edge whose two sides would look the same (white face and background, two
               white faces, two black faces): two toggles per row, so it fills as a one-pixel line
               (white over black). Steep: x and x + 1. Shallow: where the row's run starts and
               where it steps to the next row. Level: the ends of the run.
    decal      a polygon on a face (the station's slot): its boundary, drawn when the face shows;
               it inverts what is under it.

Rows run from an edge's top vertex to its bottom one (exclusive); x(r) = x_top + sx floor((r -
top) |dx| / n) (Bresenham), so a clipped edge is the same pixels as the unclipped one.

Clipping:
    near plane    each visible face's polygon is clipped in 3D against z = NEAR before it is
                  projected; the cut adds an edge along the near plane, drawn as a boundary (black
                  faces) so the face stays closed. Edges are clipped as segments, the same way from
                  either face, so shared edges still cancel exactly.
    top, bottom   rows outside 0..63 are skipped: the walk starts at row 0 with x and the error
                  from one division.
    right         toggles at x > 95 change nothing on screen (the row's xor has finished): dropped.
    left          the fill starts each row outside at column 0, so every crossing left of the
                  screen must still flip it: toggles at x < 0 go to column 0. A boundary's off-left
                  rows then toggle column 0 for a run of rows, which is a bit mask per band (at most
                  8 byte xors, however many rows); a line's two toggles both land there and cancel.

The camera can go inside the station's slot: the slot is an inside-out box (normals inwards),
drawn (in place of the slot's decal) only while the camera is within its cross-section, where its
walls project inside the slot.

    python3 examples/space/solid.py            # check the clipping; write solid-model.gif
"""
import math, os, sys, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import station as ST
import ship as SH

W, H = 96, 64
F = ST.F                                   # focal length in pixels (station.py's camera)
NEAR = 4.0                                 # near plane, model units
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]   # LCD bit of row r in its band


# ---------------------------------------------------------------- objects

class Solid:
    """Convex polyhedron: verts, faces as (vertex loop, outward normal, black), decals as
    (face index, vertex loop of extra points). Normals point away from the viewable side."""
    def __init__(self, verts, faces, decals=()):
        self.verts = [np.array(v, float) for v in verts]
        self.faces = faces
        self.decals = decals
        self.edges = {}
        for f, (ix, _, _) in enumerate(faces):
            for a, b in zip(ix, ix[1:] + ix[:1]):
                self.edges.setdefault(tuple(sorted((a, b))), []).append(f)


def station():
    """The Lantern: alternating black and white bevels and waist, a white front with the slot."""
    faces = []
    for f, (ix, n) in enumerate(ST.FACES):
        if f == 0 or f == len(ST.FACES) - 1: black = False                 # end hexagons
        else: black = ((f - 1) // 3 + (f - 1) % 3) % 2 == 0                 # bevel, waist, bevel: checkered
        faces.append((list(ix), n, black))
    verts = list(ST.VERTS) + list(ST.SLOT)
    s0 = len(ST.VERTS)
    return Solid(verts, faces, decals=[(0, [s0, s0 + 1, s0 + 2, s0 + 3])])


TUNNEL_D = 40                                   # the slot's depth behind the front face


def tunnel():
    """The slot's inside, seen from within: a box with normals pointing inwards; black floor and
    roof, white walls, a white back wall."""
    (x0, y0, z), (x1, y1, _) = ST.SLOT[0], ST.SLOT[2]
    zb = z - TUNNEL_D
    v = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (x0, y0, zb), (x1, y0, zb), (x1, y1, zb), (x0, y1, zb)]
    P = [np.array(p, float) for p in v]
    c = sum(P) / 8
    faces = []
    for ix, black in (([0, 1, 5, 4], True), ([3, 2, 6, 7], True), ([0, 3, 7, 4], False),
                      ([1, 2, 6, 5], False), ([4, 5, 6, 7], False)):
        q = [P[i] for i in ix]
        n = np.cross(q[1] - q[0], q[2] - q[0]); n /= np.linalg.norm(n)
        if n @ (sum(q) / 4 - c) > 0: n = -n                                 # inwards
        faces.append((ix, n, black))
    return Solid(v, faces)


SHIP3 = [(0, 0, 62), (-10, 14, 6), (10, 14, 6), (-58, 0, -22), (58, 0, -22), (-16, 10, -34),
         (16, 10, -34), (-16, -8, -34), (16, -8, -34), (-10, -10, 2), (10, -10, 2)]


def ship():
    """The ship with its ridge and keel split in two, so the top and the bottom are each three
    strips across: black down the middle of the top with white either side, the bottom the other
    way round; the back white."""
    faces = []
    hf, _ = SH.hull(SHIP3)
    for ni, on in hf:
        P = [np.array(SHIP3[i], float) for i in on]
        n = np.array(ni, float); n /= np.linalg.norm(n)
        c = sum(P) / len(P); u = P[0] - c; u /= np.linalg.norm(u); w = np.cross(n, u)
        ix = sorted(on, key=lambda i: math.atan2((SHIP3[i] - c) @ w, (SHIP3[i] - c) @ u))
        middle = abs(n[0]) < .1
        black = bool(middle) if n[1] > .2 else bool(not middle) if n[1] < -.2 else False
        faces.append((ix, n, black))
    return Solid(SHIP3, faces)


def placed(o, M, P):
    """A copy of o turned by M (columns: its axes in the world) and moved to P."""
    q = Solid([M @ v + P for v in o.verts], [(ix, M @ n, b) for ix, n, b in o.faces],
              [(f, ix) for f, ix in o.decals])
    return q


def rot(axis, a):
    c, s_ = math.cos(a), math.sin(a)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    R = np.eye(3); R[i, i] = c; R[j, j] = c; R[i, j] = -s_; R[j, i] = s_
    return R


def ship_pass(t):
    """The ship comes at us from far off, rolling and yawing, and passes close by on the left,
    its wing sweeping through the near plane."""
    M = rot(2, 2.5 * t) @ rot(1, math.pi + .8 * t) @ rot(0, .3 * t)
    P = np.array([-45 * t, 6 - 10 * t, 420 * (1 - t) - 20])
    return placed(SHP, M, P)


# ---------------------------------------------------------------- camera and projection

def view(R, cam, p):
    """Model point -> camera space (x right, y up, z forward); R rows are the camera's axes."""
    return R @ (p - cam)


def project(v):
    return (int(round(W / 2 + F * v[0] / v[2])), int(round(H / 2 - F * v[1] / v[2])))


def clip_near(a, b):
    """The point where segment a-b crosses z = NEAR, computed the same whichever way round."""
    if (a[2], a[0], a[1]) > (b[2], b[0], b[1]): a, b = b, a
    t = (NEAR - a[2]) / (b[2] - a[2])
    return a + t * (b - a)


# ---------------------------------------------------------------- toggles

class Buf:
    def __init__(self):
        self.b = np.zeros((8, W + 2), np.uint8)       # column W: off the right (dropped)
        self.left_runs = 0                            # boundary rows sent to column 0 as masks
        self.cuts = 0                                 # near-plane cuts closing a face

    def tog(self, r, x):
        if 0 <= r < H: self.b[r >> 3, min(max(x, 0), W)] ^= BIT[r & 7]

    def col0(self, r0, r1):                           # rows r0..r1-1 at column 0: a mask per band
        for band in range(r0 >> 3, ((r1 - 1) >> 3) + 1):
            m = 0
            for r in range(max(r0, 8 * band), min(r1, 8 * band + 8)): m |= BIT[r & 7]
            self.b[band, 0] ^= m
        self.left_runs += 1

    def image(self):
        img = np.zeros((H, W), np.uint8)
        for band in range(8):
            acc = 0
            for c in range(W):
                acc ^= self.b[band, c]
                for r in range(8):
                    if acc & BIT[r]: img[8 * band + r, c] = 1
        return img


def rows_of(A, B):
    """The edge's top vertex, n, |dx|, sx: rows top .. top + n - 1."""
    (xa, ya), (xb, yb) = A, B
    if yb < ya: (xa, ya), (xb, yb) = (xb, yb), (xa, ya)
    n = yb - ya; dx = xb - xa
    return xa, ya, n, abs(dx), (1 if dx >= 0 else -1)


def visible_rows(xt, rt, n, adx, sx):
    """(first row, x there, err there, last row + 1) of the rows on screen; the start costs one
    division (k |dx| / n) when the edge begins above the screen."""
    r0, r1 = max(rt, 0), min(rt + n, H)
    if r0 >= r1: return None
    k = r0 - rt
    q, err = divmod(k * adx, n)
    return r0, xt + sx * q, err, r1


def boundary(buf, A, B):
    xt, rt, n, adx, sx = rows_of(A, B)
    if n == 0: return
    v = visible_rows(xt, rt, n, adx, sx)
    if not v: return
    r, x, err, r1 = v
    # split the rows into: off left (a column-0 run), on screen (walked), off right (nothing).
    # The model walks them all; the native code jumps the off-screen stretches with a division.
    run0 = None
    while r < r1:
        if x < 0:
            if run0 is None: run0 = r
        else:
            if run0 is not None: buf.col0(run0, r); run0 = None
            if x <= W - 1: buf.tog(r, x)
        err += adx
        while err >= n: err -= n; x += sx
        r += 1
    if run0 is not None: buf.col0(run0, r1)


def line(buf, A, B):
    xt, rt, n, adx, sx = rows_of(A, B)
    if n == 0:
        if 0 <= rt < H:
            lo, hi = sorted((A[0], B[0]))
            if hi >= 0 and lo <= W - 1: buf.tog(rt, lo); buf.tog(rt, hi + 1)
        return
    v = visible_rows(xt, rt, n, adx, sx)
    if not v: return
    r, x, err, r1 = v
    steep = adx <= n
    while r < r1:
        a_ = x; err += adx
        while err >= n: err -= n; x += sx
        if steep: p, q = a_, a_ + 1
        else: o = sx < 0; p, q = a_ + o, x + o
        if max(p, q) >= 1 and min(p, q) <= W - 1: buf.tog(r, p); buf.tog(r, q)   # both off left: they'd cancel
        r += 1


# ---------------------------------------------------------------- a frame

def draw(buf, obj, R, cam, decals=True):
    V = [view(R, cam, p) for p in obj.verts]
    vis = []
    for ix, n, _ in obj.faces:
        p = obj.verts[ix[0]]
        vis.append(n @ (cam - p) > 0)                      # facing the camera
    # per edge: what it borders
    def seg(a, b):
        """The edge a-b clipped to z >= NEAR, projected; None if wholly behind."""
        pa, pb = V[a], V[b]
        if pa[2] < NEAR and pb[2] < NEAR: return None
        if pa[2] < NEAR: pa = clip_near(pa, pb)
        if pb[2] < NEAR: pb = clip_near(pa, pb)
        return project(pa), project(pb)
    for (a, b), fs in obj.edges.items():
        s = seg(a, b)
        if s is None: continue
        sides = [(obj.faces[f][2] if vis[f] else None) for f in fs] + [None] * (2 - len(fs))
        # True black, False white, None hidden (or open: the slot's mouth)
        nb = sum(1 for c in sides if c is True)
        if nb == 1: boundary(buf, *s)
        if sides[0] == sides[1] and sides[0] is not None or set(sides) == {False, None}:
            line(buf, *s)
        if sides == [True, True]: pass                     # two black faces: boundaries cancel; the line shows white
    # the near plane's cut through each visible black face closes it
    for f, (ix, n, black) in enumerate(obj.faces):
        if not (vis[f] and black): continue
        cut = []
        for a, b in zip(ix, ix[1:] + ix[:1]):
            if (V[a][2] < NEAR) != (V[b][2] < NEAR): cut.append(project(clip_near(V[a], V[b])))
        if len(cut) == 2: boundary(buf, *cut); buf.cuts += 1
    if decals:
        for f, ix in obj.decals:
            if not vis[f]: continue
            for a, b in zip(ix, ix[1:] + ix[:1]):
                s = seg(a, b)
                if s: boundary(buf, *s)
            pts = [V[i] for i in ix]
            cut = [project(clip_near(p, q)) for p, q in zip(pts, pts[1:] + pts[:1]) if (p[2] < NEAR) != (q[2] < NEAR)]
            if len(cut) == 2: boundary(buf, *cut)


def in_slot(cam):
    (x0, y0, z), (x1, y1, _) = ST.SLOT[0], ST.SLOT[2]
    return x0 < cam[0] < x1 and y0 < cam[1] < y1 and cam[2] > z - TUNNEL_D


def frame(objs, R, cam):
    buf = Buf()
    for o in objs:
        if o is TUN and not in_slot(cam): continue
        draw(buf, o, R, cam, decals=not in_slot(cam))                # the tunnel shows the slot itself
    return buf.image(), buf


STA, TUN, SHP = station(), tunnel(), ship()


# ---------------------------------------------------------------- a reference: per-pixel parity

def reference(objs, R, cam):
    """Pixel centres inside an odd number of visible black faces (and decals), from the clipped
    projected polygons: no lines, no rounding of the walk. Fill leaks show as long row runs."""
    img = np.zeros((H, W), np.uint8)
    ys, xs = np.mgrid[0:H, 0:W]; px, py = xs + .5, ys + .5
    def fill(poly):
        if len(poly) < 3: return
        inside = np.zeros((H, W), bool)
        for (xa, ya), (xb, yb) in zip(poly, poly[1:] + poly[:1]):
            if ya == yb: continue
            c = ((ya <= ys) & (ys < yb)) | ((yb <= ys) & (ys < ya))
            xi = xa + (ys - ya) * (xb - xa) / (yb - ya)
            inside ^= c & (xi <= xs)
        img[:] ^= inside
    for o in objs:
        if o is TUN and not in_slot(cam): continue
        V = [view(R, cam, p) for p in o.verts]
        polys = [(ix, black) for f, (ix, n, black) in enumerate(o.faces) if n @ (cam - o.verts[ix[0]]) > 0 and black]
        if not in_slot(cam):
            polys += [(ix, True) for f, ix in o.decals if o.faces[f][1] @ (cam - o.verts[o.faces[f][0][0]]) > 0]
        for ix, _ in polys:
            P = [V[i] for i in ix]; out = []
            for p, q in zip(P, P[1:] + P[:1]):
                if p[2] >= NEAR: out.append(p)
                if (p[2] < NEAR) != (q[2] < NEAR): out.append(clip_near(p, q))
            fill([project(p) for p in out])
    return img


# ---------------------------------------------------------------- the fly-in

def look(cam, target, roll=0.0):
    f = np.array(target, float) - cam; f /= np.linalg.norm(f)
    r = np.cross([0, 1, 0], f); r /= np.linalg.norm(r); u = np.cross(f, r)
    c, s = math.cos(roll), math.sin(roll)
    return np.array([c * r + s * u, -s * r + c * u, f])


def path(t):
    """t in 0..1: swing in from the left, close on the slot, enter it."""
    if t < .6:
        a = t / .6
        cam = np.array([-260 * (1 - a) ** 2, 40 * (1 - a), 120 + 260 * (1 - a)])
        tgt = np.array([0, 0, ST.ZF]) * a + np.array([0, 0, 0]) * (1 - a)
    else:
        a = (t - .6) / .4
        cam = np.array([0, 0, 120 - 80 * a])
        tgt = np.array([0, 0, -100.0])
    return cam, look(cam, tgt, roll=.25 * math.sin(6 * t))


def views():
    """Cases aimed at the clipping: vertices far off left, off the top, behind the camera."""
    out = [("fly-in %.2f" % t, *path(t), [STA, TUN]) for t in np.linspace(0, 1, 25)]
    for name, cam, tgt in (("hull off the left", (-150, 0, 60), (-60, 0, -40)),
                           ("close, off the top", (20, 110, 30), (0, 0, 0)),
                           ("through the bevel", (-40, 20, 80), (40, -10, 40)),
                           ("grazing the waist", (-75, 5, 0), (0, 5, -200)),
                           ("in the slot", (3, 1, 40), (3, 1, -100)),
                           ("slot mouth, turned", (8, -2, 62), (-40, 0, 20))):
        out.append((name, np.array(cam, float), look(np.array(cam, float), tgt, .4), [STA, TUN]))
    for name, cam, tgt in (("ship, wing off the left", (-30, 25, 70), (40, 0, 0)),
                           ("ship, wing behind us", (30, 18, 0), (-40, 0, 10)),
                           ("ship, under the wing", (-50, -12, -10), (60, 10, -5))):
        out.append((name, np.array(cam, float), look(np.array(cam, float), tgt, -.3), [SHP]))
    cam0, R0 = np.zeros(3), np.eye(3)
    for t in np.linspace(0, 1, 25):
        out.append(("ship pass %.2f" % t, cam0, R0, [ship_pass(t)]))
    for k in range(8):                                        # tumbling at middle distance: the strips
        M = rot(0, .9 + .5 * k) @ rot(1, .7 * k) @ rot(2, .3 * k)
        out.append(("ship tumbling %d" % k, cam0, R0, [placed(SHP, M, np.array([0, 0, 150.0]))]))
    for t in (.3, .6, .8):                                    # the ship crossing in front of the station
        cam = np.array([10, 15, 300.0]); R = look(cam, (0, 0, 0))
        out.append(("ship over station %.1f" % t, cam, R,
                    [STA, placed(SHP, rot(1, 1.2 + t) @ rot(2, .4), np.array([120 - 240 * t, 20, 180]))]))
    return out


def main():
    from PIL import Image
    ims, worst = [], 0
    for name, cam, R, objs in views():
        img, buf = frame(objs, R, cam)
        ref = reference(objs, R, cam)
        # compare fills only: lines are extra pixels on top, so mask them out by rendering without lines
        global line
        keep = line; line = lambda *a: None
        fill_img, _ = frame(objs, R, cam); line = keep
        d = fill_img != ref
        longest = max((max((len(list(g)) for v, g in itertools.groupby(row) if v), default=0) for row in d), default=0)
        worst = max(worst, longest)
        print(f"{name:20s} fill pixels unlike the reference {int(d.sum()):4d}, longest run in a row {longest:2d}, "
              f"left runs {buf.left_runs}, near cuts {buf.cuts}")
        ims.append(img)
    print("worst run of wrong pixels in a row:", worst, "(a fill leak would run to the screen's edge)")
    pics = [Image.fromarray(np.where(x[:63, :95], 30, 215).astype(np.uint8)).resize((285, 189), Image.NEAREST) for x in ims]
    pics[0].save(os.path.join(HERE, "solid-model.gif"), save_all=True, append_images=pics[1:], duration=300, loop=0)


if __name__ == "__main__":
    main()
