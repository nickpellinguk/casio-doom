#!/usr/bin/env python3
"""The zone renderer redesigned around stepping and precalculation (a Python prototype with a cost model).

As zonescreenxor.py (windows as column spans, faces and openings as quads cut to them, XOR toggles, owner
corners), but:
  - Sector lists: per zone and per 1/16 turn of view, the portal tree pruned offline to the nodes and sides
    that can be seen (sampled poses, window extents in X only): most of the walk's tests never happen.
  - Vertices once a frame: a grid vertex's camera c, z come from the grid tables (adds); then log z, its
    screen X (4 fractional bits) and S = 491520 / z. A side whose two ends are clean (z >= NEAR,
    z > |c >> 2|) is projected by those alone; the others are clipped to the planes by a fraction t, and
    a clipped end's heights move by t too.
  - Heights: y = 128 +- round(S |eye - h| / 1024) (quarter rows), S as EXP's 9-bit mantissa and a shift
    taken off its log (an 8 x 16 multiply), kept per vertex and height. Clipping: 8-bit fractions.
  - Edges: exact Bresenham from one divide (q, r = divmod(dy, dc)); columns off the screen's left by one
    multiply and divide; clamps only when an end is outside YMIN..YMAX.
The cost model prices each operation in NM-320 cycles from this session's measurements (see COST).

    python3 examples/stellar/zonestep.py          # build the sector lists, then compare and price the walk
"""
import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dungeon as D, zoneint as M, zonepolyint as PI, zoneportal as ZP
import zonescreenxor as X
from zonescreenbyte import TREEB, SIDEP, XW
YMIN, YMAX = -1, 256                              # edge y clamps: on the screen (0..255), or just above / below it
from zoneint import W, H

NS = 16                                           # view sectors
OPS = {}
def op(k, n=1): OPS[k] = OPS.get(k, 0) + n

# ---------------------------------------------------------------- tree parsing
def parse(tb):
    """TREEB bytes -> [(offset, depth, g_op, sides)] in order."""
    out, o = [], 0
    while o < len(tb):
        d, sk, g, n = tb[o:o + 4]; out.append((o, d, g, list(tb[o + 4:o + 4 + n]))); o += 4 + n
    return out


def serialise(nodes):
    """[(depth, g_op, sides)] -> TREEB bytes (skip: to the next node of depth <= this one's)."""
    sizes = [4 + len(s) for _, _, s in nodes]; out = bytearray()
    for i, (d, g, s) in enumerate(nodes):
        j = i + 1
        while j < len(nodes) and nodes[j][0] > d: j += 1
        out += bytes([d, sum(sizes[i:j]), g, len(s)] + s)
    return bytes(out)


# ---------------------------------------------------------------- offline: sector lists
def sector(a): return (a * NS // M.NA) % NS


def reach(px, pz, a, z0):
    """Window extents in X only: {node offset}, {(offset, side)} that can draw at this pose."""
    tabs = M.frame_tables(px, pz, a); proj = {}
    def project(g):
        if g not in proj:
            ax, pos, E0, E1 = SIDEP[g][:4]; proj[g] = PI.project_ends(M.corner(tabs, *E0), M.corner(tabs, *E1))
        return proj[g]
    tb = TREEB[z0]; nodes, sides, stack, o = set(), set(), [], 0
    while o < len(tb):
        depth, skip, g_op, n = tb[o:o + 4]
        del stack[depth:]
        win = stack[depth - 1] if depth else (-64, XW + 64)
        if depth:
            ax, pos, E0, E1, a0, a1 = SIDEP[g_op][:6]
            d, along = (2 * px - 512 * pos, pz) if ax == 0 else (2 * pz - 512 * pos, px)
            if not (abs(d) < M.NEAR + 8 and 256 * a0 - 8 <= along <= 256 * a1 + 8):
                p = project(g_op)
                if p is None or p["X"][1] <= p["X"][0]: o += skip; continue
                win = (max(win[0], p["X"][0] - 32), min(win[1], p["X"][1] + 32))
                if win[0] >= win[1]: o += skip; continue
        stack.append(win); nodes.add(o)
        for g in tb[o + 4:o + 4 + n]:
            p = project(g)
            if p is not None and p["X"][0] - 32 <= win[1] and p["X"][1] + 32 >= win[0]: sides.add((o, g))
        o += 4 + n
    return nodes, sides


def build_sectors(step=64, na=6):
    """Per (zone, sector): the pruned tree. Poses every step/256 cell over the zone (0.1 cell in from its
    walls), na angles across the sector (its ends included)."""
    out = {}
    for z0, (x0, z0_, x1, z1) in enumerate(ZP.ZONES):
        xs = list(range(256 * x0 + 26, 256 * (x1 + 1) - 25, step)) + [256 * (x1 + 1) - 26]
        zs = list(range(256 * z0_ + 26, 256 * (z1 + 1) - 25, step)) + [256 * (z1 + 1) - 26]
        nodes = parse(TREEB[z0])
        for s in range(NS):
            rn, rs = set(), set()
            for k in range(na):
                a = (s * M.NA // NS + k * (M.NA // NS) // (na - 1)) % M.NA
                for px in xs:
                    for pz in zs:
                        if ZP.ZONE_OF.get((px >> 8, pz >> 8)) != z0: continue
                        n_, s_ = reach(px, pz, a, z0); rn |= n_; rs |= s_
            out[(z0, s)] = serialise([(d, g, [x for x in sd if (o, x) in rs]) for o, d, g, sd in nodes if o in rn])
    return out


def sectors():
    fn = os.path.join(HERE, "zonestep_sectors%s.pkl" % ("_ramps" if D.RAMPS else ""))
    if os.path.exists(fn): return pickle.load(open(fn, "rb"))
    out = build_sectors(); pickle.dump(out, open(fn, "wb")); return out


# ---------------------------------------------------------------- per frame
L_S = round(256 * np.log2(491520))                # S = 491520 / z (16-bit: z >= NEAR): y = S (eye - h) / 1024
YQ = 16383                                        # vertex y (quarter rows) clamped to +-YQ (16-bit edge maths)


def clean_cz(c, z):
    """In front (z >= NEAR) and within the three planes' reach: |c| about 4 z (X within 16 bits)."""
    q = c >> 2
    return z >= M.NEAR and z - q > 0 and z + q > 0


def vertex_cz(c, z):
    """A camera-space point (clean, or on the clip planes) -> log z, X, S as EXP's 9-bit mantissa and a shift
    straight from its log (no EXP): S = (256 + SM) 2^(i - 8), SM = EXPM[f] - 256, SN = 18 - i."""
    lz = M.LOG(z)
    xv = M.EXP(M.LOG(abs(c)) - lz + M.LX) if c else 0
    return dict(c=c, z=z, clean=True, lz=lz, X=M.X0 - xv if c < 0 else M.X0 + xv, t=0, **s_parts(L_S - lz))


def s_parts(L):
    i, f = L >> 8, L & 255
    return dict(SM=M.EXPM[f] - 256, SN=18 - i)


def vertex_of(tabs, E):
    """Grid vertex E -> its camera c, z; when clean, log z, X, S as well."""
    c, z = M.corner(tabs, *E)
    return vertex_cz(c, z) if clean_cz(c, z) else dict(c=c, z=z, clean=False)


def lerp8(a, d, t):
    """a + d t / 256 (t 8 bits), the product rounded toward 0: an 8 x 16 multiply."""
    v = (abs(d) * t) >> 8
    return a - v if d < 0 else a + v


def clip_side(va, vb):
    """A side with an end not clean: the part with z >= NEAR, z -+ (c >> 2) >= 0, or None. Its ends as points,
    each with t (8 fractional bits, < 1, rounded inward: up): how far it moved toward the other end (its heights
    move as far)."""
    (ca, za), (cb, zb) = (va["c"], va["z"]), (vb["c"], vb["z"])
    ta = tb = 0
    for f in (lambda c, z: z - M.NEAR, lambda c, z: z - (c >> 2), lambda c, z: z + (c >> 2)):
        fa, fb = f(ca, za), f(cb, zb)
        if fa < 0 and fb < 0: return None
        if fa < 0: ta = max(ta, -((fa << 8) // (fb - fa)))
        if fb < 0: tb = max(tb, -((fb << 8) // (fa - fb)))
    if ta + tb >= 256: return None
    out = []
    for t, (c0, z0), (c1, z1) in ((ta, (ca, za), (cb, zb)), (tb, (cb, zb), (ca, za))):
        p = vertex_cz(lerp8(c0, c1 - c0, t), max(M.NEAR, lerp8(z0, z1 - z0, t))) if t else vertex_cz(c0, z0)
        p["t"] = t; out.append(p)
    return out


def project_side(tabs, g, vertex):
    """Side g -> dict(X (left end first), true, orig, V (the ends' points), hs) or None. vertex: E -> its values."""
    E0, E1 = SIDEP[g][2:4]; va, vb = vertex(E0), vertex(E1); op("side")
    if va["clean"] and vb["clean"]: vs = (va, vb)
    else:
        op("side_clip"); vs = clip_side(va, vb)
        if vs is None: return None
    o = (0, 1) if vs[0]["X"] <= vs[1]["X"] else (1, 0); vs = [vs[k] for k in o]
    return dict(X=[v["X"] for v in vs], true=[v["t"] == 0 for v in vs], orig=o, V=vs, hs=SIDEP[g][6],
                clean=va["clean"] and vb["clean"])


def yq(v, eyh, h, h1=None):
    """Height h's y (quarter rows) at end point v; h1: the same edge's height at the other end (a clipped
    end's height moves by its t)."""
    op("height_calc")
    if v["t"] and h1 is not None and h1 != h: h = lerp8(h, h1 - h, v["t"]); op("height_clip")
    e, n = eyh - h, v["SN"]
    y = min(YQ, (((256 + v["SM"]) * abs(e)) + (1 << (n - 1))) >> n)          # (256 |e|: a byte move)
    return 128 - y if e < 0 else 128 + y


def edge(P, Q):
    """P, Q (column, y) with P.x < Q.x -> {column on the screen: y}: Bresenham, y at column ca + k =
    y_P + floor((2k + 1) dy / 2 dc) (the column's centre), clamped to YMIN..YMAX. Off the screen's left:
    the first column's y by one multiply and divide."""
    (ca, ya), (cb, yb) = P, Q
    dc, dy = cb - ca, yb - ya; op("edge")
    q, r = divmod(dy, dc)
    k0 = max(0, -ca)
    if k0: op("skip")
    y, f = divmod((2 * k0 + 1) * dy, 2 * dc); y += ya
    out = {}
    for c in range(ca + k0, min(cb, W)):
        out[c] = max(YMIN, min(YMAX, y)); y += q; f += 2 * r; op("step")
        if f >= 2 * dc: f -= 2 * dc; y += 1
    return out


def render(px, pz, a, eyh, SEC, stats=None):
    OPS.clear()
    tabs = M.frame_tables(px, pz, a); op("setup")
    z0 = ZP.ZONE_OF[(px >> 8, pz >> 8)]
    tog = np.zeros((H + 1, W), bool)
    V, proj = {}, {}

    def vertex(E):
        if E not in V:
            op("vertex"); V[E] = vertex_of(tabs, E)
            if V[E]["clean"]: op("vertex_clean")
        return V[E]

    def project(g):
        if g not in proj: proj[g] = project_side(tabs, g, vertex)
        return proj[g]

    YC = {}                                       # a clean vertex's y per height (zonestepnative.py: 4 slots, enough)

    def y8(p, k, h, h1=None):
        op("height")
        if not p["clean"]: return yq(p["V"][k], eyh, h, h1)
        key = (id(p["V"][k]), h)
        if key not in YC: YC[key] = yq(p["V"][k], eyh, h, h1)
        return YC[key]

    def col(Xv): return (Xv + 8) >> 4

    def quad_cols(p, lo, hi, lo1=None, hi1=None):
        if lo1 is None: lo1, hi1 = lo, hi
        if p["orig"][0] == 1: lo, hi, lo1, hi1 = lo1, hi1, lo, hi      # (a ramp's end-1 slots belong to the side's end 1)
        ca, cb = col(p["X"][0]), col(p["X"][1])
        if cb <= ca or cb <= 0 or ca >= W: return {}, {}
        H_ = M.HEIGHTS; hs = p["hs"]
        t = edge((ca, y8(p, 0, H_[hs[hi]], H_[hs[hi1]])), (cb, y8(p, 1, H_[hs[hi1]], H_[hs[hi]])))
        b = edge((ca, y8(p, 0, H_[hs[lo]], H_[hs[lo1]])), (cb, y8(p, 1, H_[hs[lo1]], H_[hs[lo]])))
        return t, b

    def cut(t, b, win):
        out = {}
        for c in t:
            if c in win:
                op("column"); lo, hi = max(t[c], win[c][0]), min(b[c], win[c][1])
                if lo < hi: out[c] = (lo, hi)
        return out

    def T(c, v): tog[min(max((v + 2) >> 2, 0), H), c] ^= True; op("toggle")

    tb = SEC[(z0, sector(a))]
    screen = {c: (0, 4 * H - 1) for c in range(W)}
    stack, o = [], 0
    while o < len(tb):
        depth, skip, g_op, n = tb[o:o + 4]; op("node")
        sides = tb[o + 4:o + 4 + n]
        del stack[depth:]
        win = stack[depth - 1] if depth else screen
        if depth:
            ax, pos, E0, E1, a0, a1, hs, opn = SIDEP[g_op][:8]
            d, along = (2 * px - 512 * pos, pz) if ax == 0 else (2 * pz - 512 * pos, px)
            if not (abs(d) < M.NEAR and 256 * a0 <= along <= 256 * a1):
                p = project(g_op)
                if p is None or p["X"][1] <= p["X"][0]: o += skip; continue
                win = cut(*quad_cols(p, opn[0], opn[1]), win)
                if not win: o += skip; continue
        stack.append(win)
        for g in sides:
            p = project(g)
            if p is None: continue
            ax, pos, E0, E1, a0, a1, hs, opn, faces, creases, ends = SIDEP[g]
            if p["X"][1] > p["X"][0]:
                for f in faces:
                    for c, (lo, hi) in cut(*quad_cols(p, *f), win).items(): T(c, lo); T(c, hi)
                for sl, cond in creases:
                    hgt = M.HEIGHTS[hs[sl]]
                    if cond == 1 and not hgt >= eyh or cond == 2 and not hgt <= eyh: continue
                    ca, cb = col(p["X"][0]), col(p["X"][1])
                    if cb <= ca: continue
                    for c, v in edge((ca, y8(p, 0, hgt)), (cb, y8(p, 1, hgt))).items():
                        if c in win and win[c][0] <= v <= win[c][1]: T(c, 4 * (v >> 2)); T(c, 4 * (v >> 2) + 4)
            for k in (0, 1):
                if not p["true"][k]: continue
                cc = p["X"][k] >> 4
                if cc not in win: continue
                rg = win[cc]; op("corner")
                for ht, lt in X.OWN[(g, p["orig"][k])]:
                    ya = max(rg[0], max(YMIN, min(YMAX, y8(p, k, M.HEIGHTS[ht]))))
                    yb = min(rg[1], max(YMIN, min(YMAX, y8(p, k, M.HEIGHTS[lt]))))
                    a_, b_ = max(0, (ya + 2) >> 2), min(H, (yb + 2) >> 2)
                    if b_ > a_: T(cc, 4 * a_); T(cc, 4 * b_)
        o += 4 + n
    global LAST_TOG; LAST_TOG = tog
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)
    if stats is not None: stats.append(dict(OPS))
    return img


def render_lines(px, pz, a, eyh, SEC, stats=None):
    """render() with line-defined windows: a window is pieces (x0, x1, top line, bottom line), a line a
    stepped edge ({column: y}) or a constant. A cut picks, per end, the binding line from the two lines' values
    at the range's end columns; where they disagree, the lines cross: split there."""
    OPS.clear()
    tabs = M.frame_tables(px, pz, a); op("setup")
    z0 = ZP.ZONE_OF[(px >> 8, pz >> 8)]
    tog = np.zeros((H + 1, W), bool)
    V, proj = {}, {}

    def vertex(E):
        if E not in V:
            op("vertex"); V[E] = vertex_of(tabs, E)
            if V[E]["clean"]: op("vertex_clean")
        return V[E]

    def project(g):
        if g not in proj: proj[g] = project_side(tabs, g, vertex)
        return proj[g]

    YC = {}                                       # a clean vertex's y per height (zonestepnative.py: 4 slots, enough)

    def y8(p, k, h, h1=None):
        op("height")
        if not p["clean"]: return yq(p["V"][k], eyh, h, h1)
        key = (id(p["V"][k]), h)
        if key not in YC: YC[key] = yq(p["V"][k], eyh, h, h1)
        return YC[key]

    def col(Xv): return (Xv + 8) >> 4

    def quad_cols(p, lo, hi, lo1=None, hi1=None):
        if lo1 is None: lo1, hi1 = lo, hi
        if p["orig"][0] == 1: lo, hi, lo1, hi1 = lo1, hi1, lo, hi      # (a ramp's end-1 slots belong to the side's end 1)
        ca, cb = col(p["X"][0]), col(p["X"][1])
        if cb <= ca or cb <= 0 or ca >= W: return {}, {}
        H_ = M.HEIGHTS; hs = p["hs"]
        t = edge((ca, y8(p, 0, H_[hs[hi]], H_[hs[hi1]])), (cb, y8(p, 1, H_[hs[hi1]], H_[hs[hi]])))
        b = edge((ca, y8(p, 0, H_[hs[lo]], H_[hs[lo1]])), (cb, y8(p, 1, H_[hs[lo1]], H_[hs[lo]])))
        return t, b

    def val(L, c): return L if isinstance(L, int) else L[c]

    def bind(A, B, x0, x1, top):                 # [(x0, x1, line)]: the binding one of A, B (top: the larger)
        def win_(c):                             # 1: A binds, -1: B, 0: either
            d = val(A, c) - val(B, c); return 0 if d == 0 else ((d > 0) == top) * 2 - 1
        out = []
        while x0 < x1:
            op("lend"); e0, e1 = win_(x0), win_(x1 - 1)
            if e0 * e1 >= 0:                     # the ends agree: one line the whole way
                w = e0 or e1
                if any(win_(c) == -w for c in range(x0, x1)) and w: op("lend_wrong")
                out.append((x0, x1, A if w >= 0 else B)); break
            op("split"); c = x0                  # they cross: the first column the other line binds
            while win_(c) != e1: c += 1
            out.append((x0, c, A if e0 > 0 else B)); x0 = c
        return out

    def cut(t, b, win):
        if not t: return []
        lo_, hi_ = min(t), max(t) + 1; out = []
        for x0, x1, tl, bl in win:
            xs, xe = max(x0, lo_), min(x1, hi_)
            if xs >= xe: continue
            tops, bots = bind(t, tl, xs, xe, True), bind(b, bl, xs, xe, False)
            cuts = sorted({xs, xe} | {u for u, _, _ in tops} | {u for u, _, _ in bots})
            for u, v in zip(cuts, cuts[1:]):
                T_ = next(L for a_, b_, L in tops if a_ <= u < b_); B_ = next(L for a_, b_, L in bots if a_ <= u < b_)
                op("piece"); out.append((u, v, T_, B_))
        if not any(val(tl, c) < val(bl, c) for x0, x1, tl, bl in out for c in range(x0, x1)): return []
        return out

    def cols(win):                               # {column: (top, bottom)}, for faces, creases, corners
        return {c: (val(tl, c), val(bl, c)) for x0, x1, tl, bl in win for c in range(x0, x1)}

    def face(t, b, win):
        out = {}
        for c, (wt, wb) in cols(win).items():
            if c in t:
                op("column"); lo, hi = max(t[c], wt), min(b[c], wb)
                if lo < hi: out[c] = (lo, hi)
        return out

    def T(c, v): tog[min(max((v + 2) >> 2, 0), H), c] ^= True; op("toggle")

    tb = SEC[(z0, sector(a))]
    screen = [(0, W, 0, 4 * H - 1)]
    stack, o = [], 0
    while o < len(tb):
        depth, skip, g_op, n = tb[o:o + 4]; op("node")
        sides = tb[o + 4:o + 4 + n]
        del stack[depth:]
        win = stack[depth - 1] if depth else screen
        if depth:
            ax, pos, E0, E1, a0, a1, hs, opn = SIDEP[g_op][:8]
            d, along = (2 * px - 512 * pos, pz) if ax == 0 else (2 * pz - 512 * pos, px)
            if not (abs(d) < M.NEAR and 256 * a0 <= along <= 256 * a1):
                p = project(g_op)
                if p is None or p["X"][1] <= p["X"][0]: o += skip; continue
                win = cut(*quad_cols(p, opn[0], opn[1]), win)
                if not win: o += skip; continue
        stack.append(win)
        for g in sides:
            p = project(g)
            if p is None: continue
            ax, pos, E0, E1, a0, a1, hs, opn, faces, creases, ends = SIDEP[g]
            wc = cols(win)
            if p["X"][1] > p["X"][0]:
                for f in faces:
                    for c, (lo, hi) in face(*quad_cols(p, *f), win).items(): T(c, lo); T(c, hi)
                for sl, cond in creases:
                    hgt = M.HEIGHTS[hs[sl]]
                    if cond == 1 and not hgt >= eyh or cond == 2 and not hgt <= eyh: continue
                    ca, cb = col(p["X"][0]), col(p["X"][1])
                    if cb <= ca: continue
                    for c, v in edge((ca, y8(p, 0, hgt)), (cb, y8(p, 1, hgt))).items():
                        if c in wc and wc[c][0] <= v <= wc[c][1]: T(c, 4 * (v >> 2)); T(c, 4 * (v >> 2) + 4)
            for k in (0, 1):
                if not p["true"][k]: continue
                cc = p["X"][k] >> 4
                if cc not in wc: continue
                rg = wc[cc]; op("corner")
                for ht, lt in X.OWN[(g, p["orig"][k])]:
                    ya = max(rg[0], max(YMIN, min(YMAX, y8(p, k, M.HEIGHTS[ht]))))
                    yb = min(rg[1], max(YMIN, min(YMAX, y8(p, k, M.HEIGHTS[lt]))))
                    a_, b_ = max(0, (ya + 2) >> 2), min(H, (yb + 2) >> 2)
                    if b_ > a_: T(cc, 4 * a_); T(cc, 4 * b_)
        o += 4 + n
    img = ~np.logical_xor.accumulate(tog[:H], axis=0)
    if stats is not None: stats.append(dict(OPS))
    return img




# ---------------------------------------------------------------- cost model (NM-320 cycles)
# Measured (zonestepnative.py, fxbench and its per-address profile) where marked; the rest are estimates
# of tight code (instructions x 10).
COST = dict(
    setup=23000,          # grid tables (4 x 30 adds, 4 lanes a SIMD add) + per-height logs: measured 23k
    node=300,             # read a node, window pointer, the camera-in-opening test (~30 instructions)
    vertex=640,           # measured: once a frame, c, z by one 8-byte add of two-lane tables, the clean test
    vertex_clean=2060,    # measured: + LOG z, LOG |c|, EXP (X), EXP (S)
    side=2500,            # measured: the records, order, columns by a nibble shift, the per-side edge setup
    side_clip=11000,      # measured (profile): 3 planes, a divide an end clipped, two points, their vertex maths
    height=440,           # measured: a clean vertex's y cache lookup (4 slots)
    height_calc=1800,     # measured: a miss: S (eye - h), one 16 x 16 multiply, round, clamp, store
    height_clip=1600,     # measured: a clipped end's height moved by t: one more multiply
    edge=2200,            # measured: dy, q and r by one divide, the first column from them, the loop setup
    skip=3900,            # measured: an edge's start off the screen: a multiply and a divide
    step=110,             # measured: per edge column, Bresenham (125 with clamps)
    column=200,           # per column: the window clamp; toggles below
    toggle=40,            # (4 of the 8-instruction table toggle: the other half is in column)
    corner=400,           # a corner line: window pair, its merged spans' toggles
    fill=89000,           # XOR fill + LCD: measured (unchanged here)
)


def price(st):
    return {k: st.get(k, 0) * COST[k] for k in COST if k != "fill"} | {"fill": COST["fill"]}


def test_lines(n=80):
    """render_lines against render over the walk: pixels, and the window work."""
    SEC = sectors(); bad = 0; tot = {}
    for i in range(n):
        p = M.pose(i / n); want = render(*p, SEC); ops0 = dict(OPS)
        got = render_lines(*p, SEC); bad += int((got != want).sum())
        for k, v in OPS.items(): tot[k] = tot.get(k, 0) + v
        tot["columns before"] = tot.get("columns before", 0) + ops0.get("column", 0)
    print("pixels differ:", bad); print({k: tot[k] for k in sorted(tot)})


if __name__ == "__main__" and sys.argv[1:2] == ["lines"]:
    test_lines(); sys.exit()
if __name__ == "__main__":
    SEC = sectors()
    st, d, dsec, cyc = [], [], [], []
    for i in range(80):
        pose = M.pose(i / 80)
        a = render(*pose, SEC, st)
        b = X.render(*pose)
        d.append(int((a != b).sum()))
        # the sector lists alone (full tree, same stepping): what pruning changed
        full = {(z, s): TREEB[z] for z in range(len(ZP.ZONES)) for s in range(NS)}
        dsec.append(int((render(*pose, full) != a).sum()))
        cyc.append(sum(price(st[-1]).values()))
    print(f"against zonescreenxor.py: {np.mean(d):.1f} pixels a frame (max {max(d)})")
    print(f"sector lists against the full trees: {np.mean(dsec):.1f} pixels a frame (max {max(dsec)})")
    ks = [k for k in COST]
    mean = {k: np.mean([price(s)[k] for s in st]) for k in ks}
    worst = int(np.argmax(cyc)); wp = price(st[worst])
    print(f"\nestimated cycles a frame: mean {np.mean(cyc):.0f}, slowest {max(cyc)} (pose {worst}/80), fastest {min(cyc)}")
    print(f"at 910k cycles a second: {910e3 / np.mean(cyc):.1f} fps mean, {910e3 / max(cyc):.1f} worst\n")
    print(f"{'stage':12s}{'count (worst)':>15s}{'cycles (worst)':>16s}{'mean':>10s}")
    for k in sorted(ks, key=lambda k: -wp[k]):
        print(f"{k:12s}{st[worst].get(k, 0) if k != 'fill' else 1:15d}{wp[k]:16.0f}{mean[k]:10.0f}")
