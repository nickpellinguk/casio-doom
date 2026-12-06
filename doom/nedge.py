#!/usr/bin/env python3
"""Walls by edges: the fixed-point model (and the native code, below).

Replaces the span caster's phase 1 (casts, spans) with: per open cell, a static list of the wall
edges visible from it (wseg.build_pvs), nearest first; per frame, each grid vertex projected once
(24-bit tables of (g*256 - p) * cos / sin, LOG/EXP) to a column boundary; each edge fills the columns
[b0, b1) not yet filled with its face (axis | sign, log distance from the LA tables) - exactly what
phase 2 reads from a cast. Phase 2 is unchanged.

Projection of a vertex d = (gx*256 - px, gy*256 - py):  z = d.f, s = d.r  (f = (c8, s8)/127,
r = (-s8, c8)/127), both >> 4; x16 = 752 +- EXP(LOG|s| - LOG z + LS) (1/16 column); b = ceil(x16/16)
in [0, 95]. z <= 0 (behind): the edge runs to the screen side (b0 = 0 for its first vertex, b1 = 95
for its second): the edges are wound so a front face always runs left to right.
"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import zfix as M, wseg as WS, rcast as RCS, nwalls as NW

W = M.W
NV = 17                                             # vertex v = gy * 17 + gx
TRIG = [(round(127 * math.cos(k * math.pi / 8)), round(127 * math.sin(k * math.pi / 8))) for k in range(16)]
BEHIND = 0xFF


def fa_of(e):
    """Face byte as CASTX writes it: axis (0 x, 1 y) | $80 if the ray runs negative along it."""
    nx, ny = e[4], e[5]
    if nx: return 0x00 if nx < 0 else 0x80
    return 0x01 if ny < 0 else 0x81


def cell_lists():
    """Per open cell: edge ids, nearest first (from the cell centre: a static order)."""
    pvs = WS.build_pvs()
    out = {}
    for (cx, cy), lst in pvs.items():
        ccx, ccy = cx + 0.5, cy + 0.5
        def dist(i):
            x0, y0, x1, y1 = WS.EDGES[i][:4]
            qx = min(max(ccx, min(x0, x1)), max(x0, x1)); qy = min(max(ccy, min(y0, y1)), max(y0, y1))
            return ((qx - ccx) ** 2 + (qy - ccy) ** 2, i)
        out[(cx, cy)] = sorted(lst, key=dist)
    return out


LISTS = None


def lists():
    global LISTS
    if LISTS is None: LISTS = cell_lists()
    return LISTS


def tables(px, py, k):
    c8, s8 = TRIG[k]
    tab = lambda p, m: [(g * 256 - p) * m for g in range(17)]
    return tab(px, c8), tab(py, s8), tab(px, -s8), tab(py, c8)       # ZX, ZY, SX, SY


# angles: 2048 to the turn. ATN[t >> 2] = the angle (from the nearer axis) of a direction with
# log2|minor| - log2|major| = -t/256; OCT: by (dx < 0, dy < 0, steep) the base angle and the sign of u
ATN = [min(255, round(2048 / (2 * math.pi) * math.atan(2 ** (-4 * i / 256)))) for i in range(768)]
OCT = {}
for nx_ in (0, 1):
    for ny_ in (0, 1):
        for st in (0, 1):
            q = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[(nx_, ny_)]       # quadrant, counter-clockwise from +x (y down = +)
            lo = q * 512; flat_up = q in (0, 2)                                    # angle grows from the x axis in quadrants 0, 2
            if flat_up: OCT[nx_, ny_, st] = (lo, 1) if not st else (lo + 512, -1)
            else: OCT[nx_, ny_, st] = (lo + 512, -1) if not st else (lo, 1)
AW = 200                                            # COLB covers relative angles -AW..AW
G = 47.5 / M.PLANE
COLB = [max(0, min(95, math.ceil(47 + G * math.tan(2 * math.pi * (A - AW) / 2048) - 1e-9))) for A in range(2 * AW + 1)]


def vangle(dx, dy):
    """World angle (2048 to the turn) of (dx, dy) by logs and the ATN table."""
    lx, ly = M.ilog(abs(dx)), M.ilog(abs(dy))
    st = ly > lx; t = (ly - lx) if st else (lx - ly)
    u = ATN[t >> 2] if t >> 2 < 768 else 0
    base, sg = OCT[int(dx < 0), int(dy < 0), int(st)]
    return (base + sg * u) & 2047


def vertex(v, k):
    gx, gy = v % NV, v // NV
    A = (vangle(gx * 256 - PXY[0], gy * 256 - PXY[1]) - 128 * k + AW) & 2047
    if A <= 2 * AW: return COLB[A]
    if A < 512 + AW: return 95
    if A <= 1536 + AW: return BEHIND
    return 0


PXY = [0, 0]


def vertex_old(v, T):
    ZX, ZY, SX, SY = T
    gx, gy = v % NV, v // NV
    z = ZX[gx] + ZY[gy]; s = SX[gx] + SY[gy]
    if z <= 0: return BEHIND
    z16 = z >> 4
    if z16 == 0: return BEHIND
    neg = s < 0; s16 = (-s if neg else s) >> 4
    q = M.ilog(s16) - M.ilog(z16) + M.LS
    off = min(M.iexp(q), 768)
    x16 = 752 - off if neg else 752 + off
    return 0 if x16 <= 0 else min(95, (x16 + 15) >> 4)


def faces(px, py, k, stats=None):
    """-> per column (edge id, FA, la) or None; as the native code fills them."""
    PXY[:] = [px, py]
    cache = {}
    def vx(v):
        if v not in cache: cache[v] = vertex(v, k)
        return cache[v]
    col = [None] * W; left = W; n = 0
    for i in lists()[(px >> 8, py >> 8)]:
        if left == 0: break
        n += 1
        x0, y0, x1, y1 = WS.EDGES[i][:4]
        a, b = vx(y0 * NV + x0), vx(y1 * NV + x1)
        if a == BEHIND and b == BEHIND: continue
        if a == BEHIND: a = 0
        if b == BEHIND: b = 95
        for c in range(a, b):
            if col[c] is None: col[c] = i; left -= 1
    if stats is not None: stats.append((n, len(cache)))
    return col


def face_of(i, px, py):
    """The phase-2 face (axis, sign, D) of edge i, seen from (px, py)."""
    e = WS.EDGES[i]; fa = fa_of(e)
    if fa & 1 == 0: X = e[0]; s = -1 if fa & 0x80 else 1; return (0, s, (X * 256 - px) * s)
    Y = e[1]; s = -1 if fa & 0x80 else 1; return (1, s, (Y * 256 - py) * s)


def model_cv(px, py, k):
    T = RCS.log_tables(k); col = faces(px, py, k)
    return [None if col[x] is None else __import__("nspan").column(face_of(col[x], px, py), px, py, T, x) for x in range(W)]


def runs(col):
    out = []
    for x in range(W):
        if x and col[x] == col[x - 1]: out[-1][1] = x + 1
        else: out.append([x, x + 1, col[x]])
    return out


def h88(face, px, py, T, x):
    """9.7 height at column x: EXP(e + 7.0), 0 if e < 0."""
    axis, s, D = face
    la = (NW.lgi(D) + NW.BIAS) & 0xFFFF
    L = (la + T[x][axis]) & 0xFFFF
    e = (RCS.LKH + NW.BIAS - L) & 0xFFFF; e -= 0x10000 if e & 0x8000 else 0
    return 0 if e < 0 else M.iexp(e + 1792)                  # (9.7: up to 511, unclamped near the walls)


def step_of(h0, h1, n):
    if n < 2: return 0
    d = h1 - h0; m = M.iexp(M.ilog(abs(d)) - M.ilog(n - 1))
    return -m if d < 0 else m


def model_step(px, py, k):
    """Phase 2 by runs: heights stepped linearly (8.8, clamped) between exact ends."""
    import nspan as SP
    T = RCS.log_tables(k); col = faces(px, py, k); out = [None] * W
    for c0, c1, i in runs(col):
        f = face_of(i, px, py)
        h0, h1 = h88(f, px, py, T, c0), h88(f, px, py, T, c1 - 1); st = step_of(h0, h1, c1 - c0); h = h0
        for x in range(c0, c1):
            out[x] = SP.column(f, px, py, T, x, min(255, h >> 7))
            h = max(0, min(0xFFFF, h + st))
    return out


def check(views):
    import nspan as SP
    _, ZM = NW.data_blobs(); NW.ZM = ZM
    bad = hole = 0; st = []
    for px, py, k in views:
        T = RCS.log_tables(k)
        col = faces(px, py, k, st)
        want = SP.spec(px, py, k, ZM)
        for x in range(W):
            if col[x] is None: hole += 1; continue
            if SP.column(face_of(col[x], px, py), px, py, T, x) != want[x]: bad += 1
    print(f"{len(views)} views: {bad} of {W * len(views)} columns differ from the span caster, {hole} holes;"
          f" edges/frame {sum(s[0] for s in st) / len(st):.1f} (max {max(s[0] for s in st)}),"
          f" vertices/frame {sum(s[1] for s in st) / len(st):.1f} (max {max(s[1] for s in st)})")


def random_views(n=300, seed=1):
    import random
    rnd = random.Random(seed); opens = list(lists())
    out = []
    for _ in range(n):
        cx, cy = rnd.choice(opens)
        out.append((cx * 256 + rnd.randrange(40, 217), cy * 256 + rnd.randrange(40, 217), rnd.randrange(16)))
    return out


def check_step(views):
    import nspan as SP
    _, ZM = NW.data_blobs(); NW.ZM = ZM
    hd = cd = 0; hm = 0
    for px, py, k in views:
        a, b = model_cv(px, py, k), model_step(px, py, k)
        for (pa, ca), (pb, cb) in zip(a, b):
            if (pa, ca) != (pb, cb): cd += 1
    print(f"stepped vs exact heights: {cd} of {W * len(views)} columns differ")


if __name__ == "__main__":
    check(WS.VIEWS)
    check(random_views())
    check_step(WS.VIEWS); check_step(random_views())


# ================================================================ native
import native as N
from asm import Asm
from mac import *
import nspan as SP

GT = 0x5000                                         # RAM: ZX +0, ZY +$40, SX +$80, SY +$C0 (3 bytes x 17)
MASK = 0x5200                                       # RAM: column -> the frame tag that filled it
TAGA, OFS = 0x52F0, 0x52F4                          # RAM: the frame tag; LA offsets (-2cx, -2cy, +2cx, +2cy)
VT, VX = 0x4600, 0x4700                             # RAM: vertex -> tag, column boundary (or BEHIND)
LC = 0x4400                                         # RAM: grid line (x: g, y: $20 + g) -> tag, +$40 sign flag, +$80/$C0 log lo/hi
LAP0 = 0x5600
RC0, RC1, RE, NRA = 0x5700, 0x5800, 0x5900, 0x52F8   # RAM: runs (first column, end column, edge); the run count
INR, NR = 0x0F, 0x10                                # bank 0: a run is open; runs so far
WHERE = {}
# bank 0
TG, EID, B0, B1, COL, VI, VB, WI = 0x20, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x21
KA, NX, NY, ST, LI = 0x1A, 0x0C, 0x0D, 0x0E, 0x1D
OZX, OSX, OZY, OSY, LZ, NG, TMP = 0x10, 0x14, 0x08, 0x18, 0x0A, 0x0F, 0x1F
# bank 1 (kept through LOG/EXP: not $57..$5C, $5F)
TG1, FAE, LALO, LAHI, LEFT = 0x56, 0x53, 0x54, 0x55, 0x5D


def data():
    """-> {name: (bytes, page-safe)}"""
    L_ = lists(); keys = sorted(L_, key=lambda c: c[1] * 16 + c[0])
    blob = bytearray(); off = {}
    for c in keys: off[c] = len(blob); blob += bytes(L_[c]) + b"\xff"
    E_ = WS.EDGES
    def lb(e):
        fa = fa_of(e)
        if fa == 0x00: return (LAP0 & 0xFF) + 2 * e[0] - 2
        if fa == 0x80: return 0x30 - 2 * e[0]
        if fa == 0x01: return 0x60 + 2 * e[1] - 2
        return 0x90 - 2 * e[1]
    d = {"LST": (bytes(blob), False),
         "EV0": (bytes(e[1] * NV + e[0] for e in E_), True), "EV1": (bytes(e[3] * NV + e[2] for e in E_), True),
         "EFA": (bytes(fa_of(e) for e in E_), True), "EW": (bytes((fa_of(e) & 1) | ((fa_of(e) >> 6) & 2) for e in E_), True),
         "ELB": (bytes(lb(e) & 0xFF for e in E_), True),
         "VGX": (bytes(v % NV for v in range(170)), True), "VGY": (bytes(v // NV for v in range(170)), True),
         "ATN": (bytes(ATN), "pages"), "COLB": (bytes(COLB), False), "HC": (bytes(__import__("nspan").hcode(h) for h in range(256)), "pages"),
         "OCTL": (bytes(OCT[i >> 2, (i >> 1) & 1, i & 1][0] & 0xFF for i in range(8)), True),
         "OCTH": (bytes(OCT[i >> 2, (i >> 1) & 1, i & 1][0] >> 8 for i in range(8)), True),
         "OCTS": (bytes(int(OCT[i >> 2, (i >> 1) & 1, i & 1][1] < 0) for i in range(8)), True),
         "KALO": (bytes(((AW - 128 * k) & 2047) & 0xFF for k in range(16)), True),
         "KAHI": (bytes(((AW - 128 * k) & 2047) >> 8 for k in range(16)), True)}
    return d, off, keys


def fix_lists(where, off, keys):
    """Cell -> list address tables (need the list blob's address)."""
    lo = bytearray(144); hi = bytearray(144)
    for c in keys:
        a_ = where["LST"] + off[c]; i = c[1] * 16 + c[0]; lo[i] = a_ & 0xFF; hi[i] = a_ >> 8
    return {"CLO": bytes(lo), "CHI": bytes(hi)}


def emit_init(a):
    """EDINIT: clear the vertex tags and the column mask, tag = 1."""
    a.label("EDINIT")
    a.ld(0x57, 0)
    for base, n in ((VT, 170), (MASK, 96), (LC, 0x30)):
        a.ldw(2, base - 1); a.ld(0x5E, n); lp = L("ei"); a.label(lp); a.st_inc(0x57, 2); a.sb(0x5E, 1); a.jmp(lp, cc="NZ")
    a.ld(0x57, 1); a.ldw(2, TAGA - 1); a.st_inc(0x57, 2)
    a.rtn()


def emit_edges(a):
    """EDGES: fill FA, FL, FH per column (as phase 1 of the span caster), by the cell's edge list."""
    w = WHERE
    a.label("EDGES")
    # the frame tag (wrapping to 0: clear and restart at 1)
    a.ldw(0, TAGA); a.ld0(TMP, 0); a.ld_ro(0x57, TMP); a.sb(0x57, 0xFF); a.jmp("ed_t1", cc="NZ")
    a.cal("EDINIT"); a.ld(0x57, 1)
    a.label("ed_t1")
    a.ldw(2, TAGA - 1); a.st_inc(0x57, 2); a.movrr0(TG, 0x57); a.movrr(TG1, TG)
    a.movrr0(TMP, N.KVIEW); a.ldw(0, w["KALO"]); a.ld_ro(0x57, TMP); a.movrr0(KA, 0x57)
    a.ldw(0, w["KAHI"]); a.ld_ro(0x57, TMP); a.movrr0(KA + 1, 0x57)
    # LA offsets: -2cx, -2cy, +2cx, +2cy
    a.ldw(2, OFS - 1)
    for i, p in enumerate((N.PX + 1, N.PY + 1)):
        a.movrr(0x57, p); a.addrr(0x57, p); a.movrr0(0x0C + i, 0x57); a.ld(0x58, 0); a.subrr(0x58, 0x0C + i); a.st_inc(0x58, 2)
    a.movrr(0x57, 0x0C); a.st_inc(0x57, 2); a.movrr(0x57, 0x0D); a.st_inc(0x57, 2)
    # the cell's list
    a.ldw(0, w["CLO"]); a.ld_ro(0x58, SP.CELL0); a.movrr0(0x39, 0x58); a.ldw(0, w["CHI"]); a.ld_ro(0x79, SP.CELL0)
    a.ld(LEFT, W); a.ld0(NR, 0)
    a.label("ed_lp")
    a.ldm(EID, EID, ireg=1, bank1=False)
    a.movrr(0x57, EID); a.xr(0x57, 0xFF); a.an(0x57, 0xFF); a.jmp("ed_nx", cc="NZ")
    a.label("ed_end"); a.movrr(0x57, NR); a.ldw(2, NRA - 1); a.st_inc(0x57, 2); a.rtn()
    a.label("ed_nx")
    a.ldw(0, w["EV0"]); a.ld_ro(0x57, EID); a.movrr0(VI, 0x57); a.cal("ed_vx"); a.movrr(0x57, VB); a.movrr0(B0, 0x57)
    a.ldw(0, w["EV1"]); a.ld_ro(0x57, EID); a.movrr0(VI, 0x57); a.cal("ed_vx")
    # behind: b0 -> 0, b1 -> 95 (both: skip)
    nb1 = L("nb"); a.movrr(0x57, VB); a.xr(0x57, BEHIND); a.an(0x57, 0xFF); a.jmp(nb1, cc="NZ")
    a.movrr(0x57, B0); a.xr(0x57, BEHIND); a.an(0x57, 0xFF); a.jmp("ed_lp", cc="NZ", neg=True)
    a.ld0(VB, 95)
    a.label(nb1)
    a.movrr(0x57, VB); a.movrr0(B1, 0x57)
    nb0 = L("nb"); a.movrr(0x57, B0); a.xr(0x57, BEHIND); a.an(0x57, 0xFF); a.jmp(nb0, cc="NZ"); a.ld0(B0, 0)
    a.label(nb0)
    a.movrr(0x57, B0); a.subrr(0x57, B1); a.jmp("ed_lp", cc="C", neg=True)                        # b0 >= b1: nothing
    # fill [b0, b1): runs of columns not yet filled
    a.movrr(0x57, B0); a.movrr0(COL, 0x57); a.ldw(0, MASK); a.ld0(INR, 0)
    a.label("ed_f")
    sk, fi = L("fs"), L("fi")
    a.ld_ro(0x57, COL); a.xorrr(0x57, TG); a.an(0x57, 0xFF); a.jmp(fi, cc="NZ")
    test8(a, INR); a.jmp(sk, cc="NZ", neg=True); a.cal("ed_cl"); a.jmp(sk)
    a.label(fi)
    SP.st_ro(a, TG1, COL, 0)
    op = L("op"); test8(a, INR); a.jmp(op, cc="NZ")
    a.movrr(0x57, COL); a.ldw(2, RC0); SP.st_ro(a, 0x57, NR, 2); a.movrr(0x57, EID); a.ldw(2, RE); SP.st_ro(a, 0x57, NR, 2); a.ld0(INR, 1)
    a.label(op)
    a.sb(LEFT, 1); a.jmp(sk, cc="NZ")
    a.ad(COL, 1); a.cal("ed_cl"); a.jmp("ed_end")
    a.label(sk)
    a.ad(COL, 1); a.movrr(0x57, COL); a.xorrr(0x57, B1); a.an(0x57, 0xFF); a.jmp("ed_f", cc="NZ")
    test8(a, INR); a.jmp("ed_lp", cc="NZ", neg=True); a.cal("ed_cl"); a.jmp("ed_lp")
    a.label("ed_cl")                                                      # close the run at COL
    a.movrr(0x57, COL); a.ldw(2, RC1); SP.st_ro(a, 0x57, NR, 2); a.ad(NR, 1); a.ld0(INR, 0); a.rtn()
    emit_vertex(a)


def emit_vertex(a):
    """ed_vx: vertex VI -> VB (column boundary 0..95, or BEHIND), cached per frame: the world angle by
    LOG|dx|, LOG|dy| and ATN; less the view's; COLB."""
    w = WHERE
    a.label("ed_vx")
    a.ldw(0, VT); a.ld_ro(0x57, VI); a.xorrr(0x57, TG); a.an(0x57, 0xFF); a.jmp("ed_vc", cc="NZ")
    a.ldw(0, VX); a.ld_ro(0x57, VI); a.movrr0(VB, 0x57); a.rtn()
    a.label("ed_vc")
    for (tab, hi, p, s_, flag, val, lpair, lofs) in (("VGX", 0x41, N.PX, 0x00, NX, 4, LZ, 0), ("VGY", 0x43, N.PY, 0x02, NY, 2, None, 0x20)):
        lo = hi - 1
        a.ldw(0, w[tab]); a.ld_ro(hi, VI)
        a.movrr0(LI, hi)
        if lofs: a.ad(LI, lofs)
        miss, dn = L("lm"), L("ld")
        a.ldw(0, LC); a.ld_ro(0x57, LI); a.xorrr(0x57, TG); a.an(0x57, 0xFF); a.jmp(miss, cc="NZ")
        a.ldw(0, LC + 0x40); a.ld_ro(0x57, LI); a.movrr0(flag, 0x57)
        a.ldw(0, LC + 0x80); a.ld_ro(0x57, LI); a.movrr0(0x02, 0x57); a.ldw(0, LC + 0xC0); a.ld_ro(0x57, LI); a.movrr0(0x03, 0x57)
        a.jmp(dn)
        a.label(miss)
        a.ld(lo, 0); a.subm(lo, p, 2)
        a.ld0(flag, 0); a.movrr0(TMP, hi); test8(a, TMP, 0x80); ps = L("ps"); a.jmp(ps, cc="NZ", neg=True)
        a.ld0(flag, val); a.movrr0(s_, lo); a.movrr0(s_ + 1, hi); a.ld(lo, 0); a.ld(hi, 0); a.subm(lo, s_, 2)
        a.label(ps)
        a.movrr0(0x00, lo); a.movrr0(0x01, hi); a.cal("LOG")
        a.ldw(0, LC); SP.st_ro(a, TG1, LI, 0)
        a.movrr(0x57, flag); a.ldw(0, LC + 0x40); SP.st_ro(a, 0x57, LI, 0)
        a.movrr(0x57, 0x02); a.ldw(0, LC + 0x80); SP.st_ro(a, 0x57, LI, 0)
        a.movrr(0x57, 0x03); a.ldw(0, LC + 0xC0); SP.st_ro(a, 0x57, LI, 0)
        a.label(dn)
        if lpair: a.movrr(0x42, 0x02); a.movrr0(lpair, 0x42); a.movrr(0x43, 0x03); a.movrr0(lpair + 1, 0x43)
    # t = |lx - ly|, steep = ly > lx
    a.ld0(ST, 0); a.movrr(0x42, LZ); a.movrr(0x43, LZ + 1); a.subm(0x42, 0x02, 2); fl = L("fl"); a.jmp(fl, cc="C", neg=True)
    a.ld0(ST, 1); a.movrr(0x42, 0x02); a.movrr(0x43, 0x03); a.subm(0x42, LZ, 2)
    a.label(fl)
    for _ in range(2): a.clc(); a.rodm(0x43, 0x42)
    a.ld(0x44, 0); a.movrr0(TMP, 0x43); a.movrr(0x57, TMP); a.sb(0x57, 3); uz = L("uz"); a.jmp(uz, cc="C", neg=True)
    a.sb(0x43, (-(w["ATN"] >> 8)) & 0xFF); a.movrr0(0x38, 0x42); a.movrr0(TMP, 0x43); a.movrr(0x78, TMP); a.ldm(0x44, 0x44, ireg=0)
    a.label(uz)
    a.movrr(0x57, NX); a.addrr(0x57, NY); a.addrr(0x57, ST); a.movrr0(WI, 0x57)
    a.ldw(0, w["OCTL"]); a.ld_ro(0x42, WI); a.ldw(0, w["OCTH"]); a.ld_ro(0x43, WI); a.ldw(0, w["OCTS"]); a.ld_ro(0x45, WI)
    a.addm(0x42, KA, 2)
    a.movrr0(0x02, 0x44); a.ld0(0x03, 0)
    sp = L("sp"); dn = L("dn"); a.an(0x45, 1); a.jmp(sp, cc="NZ"); a.addm(0x42, 0x02, 2); a.jmp(dn)
    a.label(sp); a.subm(0x42, 0x02, 2)
    a.label(dn); a.an(0x43, 7)                                             # A = angle - view + AW (mod 2048)
    def lt(v, lab):                                                        # A < v -> lab
        a.ld0(0x02, v & 0xFF); a.ld0(0x03, v >> 8); a.tsbm(0x42, 0x02, 2); a.jmp(lab, cc="C")
    lt(2 * AW + 1, "ed_cb"); lt(512 + AW, "ed_95"); lt(1536 + AW + 1, "ed_bh")
    a.ld0(VB, 0); a.jmp("ed_st")
    a.label("ed_95"); a.ld0(VB, 95); a.jmp("ed_st")
    a.label("ed_cb")
    a.ld0(0x02, w["COLB"] & 0xFF); a.ld0(0x03, w["COLB"] >> 8); a.addm(0x42, 0x02, 2)
    a.movrr0(0x38, 0x42); a.movrr0(TMP, 0x43); a.movrr(0x78, TMP); a.ldm(VB, VB, ireg=0, bank1=False); a.jmp("ed_st")
    a.label("ed_bh"); a.ld0(VB, BEHIND)
    a.label("ed_st")
    a.ldw(0, VT); SP.st_ro(a, TG1, VI, 0)
    a.movrr(0x57, VB); a.ldw(0, VX); SP.st_ro(a, 0x57, VI, 0)
    a.rtn()


# phase 2 by runs: bank 0
RI, RN, RX0, RX1, SGN, HA0 = 0x20, 0x21, 0x2A, 0x2B, 0x2F, 0x2C           # run index, count, first, last column; step sign; height 9.7
LAK4, LAK6 = 0x24, 0x26                                               # la, twice (for the two fields' subtracts)
STP, CNT = 0x4C, 0x5D                                                 # bank 1: the step; columns left in the run


def emit_rec(a):
    """p2_rec: bank0 $1B = x -> bank1 $48,$49 = RB + 10 x."""
    a.label("p2_rec")
    a.movrr(0x48, 0x1B); a.ld(0x49, 0); a.clc(); a.roum(0x48, 0x49)
    a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
    for _ in range(2): a.clc(); a.roum(0x48, 0x49)
    a.addm(0x48, 0x00, 2); a.addm(0x48, SP.RB, 2)
    a.rtn()


def emit_p2e(a):
    """P2E: per run: exact 9.7 heights at its two ends, the step between; per column the stepped
    height's code, then nspan's phase 2 (grey, flat, textured: EXP, TEX) for the column."""
    w = WHERE; T_ = SP.T
    a.label("P2E")
    a.ldw(0, NRA); a.ld0(TMP, 0); a.ld_ro(0x57, TMP); a.movrr0(RN, 0x57); a.ld0(RI, 0)
    a.label("pe_lp")
    a.movrr(0x57, RI); a.xorrr(0x57, RN); a.an(0x57, 0xFF); a.jmp("pe_go", cc="NZ"); a.rtn()
    a.label("pe_go")
    a.ldw(0, RC0); a.ld_ro(0x57, RI); a.movrr0(RX0, 0x57)
    a.ldw(0, RC1); a.ld_ro(0x58, RI); a.subrr(0x58, RX0); a.movrr0(TMP, 0x58); a.movrr(CNT, TMP)   # (CNT = c1 - c0)
    a.ldw(0, RC1); a.ld_ro(0x57, RI); a.sb(0x57, 1); a.movrr0(RX1, 0x57)
    a.ldw(0, RE); a.ld_ro(0x57, RI); a.movrr0(EID, 0x57)
    # la (as the edge pass used to)
    a.ldw(0, w["EW"]); a.ld_ro(0x57, EID); a.movrr0(0x1B, 0x57)
    a.ldw(0, OFS); a.ld_ro(0x58, 0x1B); a.ldw(0, w["ELB"]); a.ld_ro(0x57, EID); a.movrr0(TMP, 0x58); a.addrr(0x57, TMP)
    a.movrr0(TMP, 0x57); a.ldw(0, LAP0); a.ld_ro(0x58, TMP); a.ad(TMP, 1); a.ld_ro(0x59, TMP)
    for d in (LAK4, LAK6): a.movrr0(d, 0x58); a.movrr0(d + 1, 0x59)
    # dispatch: (swap, axis)
    a.ldw(0, w["EFA"]); a.ld_ro(0x57, EID); a.an(0x57, 1); a.movrr0(TMP, 0x57)
    a.movrr0(0x1B, N.KVIEW); a.movrr(0x58, 0x1B); a.an(0x58, 4); a.jmp("pe_s1", cc="NZ")
    test8(a, TMP); a.jmp("pe_00", cc="NZ", neg=True); a.jmp("pe_01")
    a.label("pe_s1"); test8(a, TMP); a.jmp("pe_10", cc="NZ", neg=True); a.jmp("pe_11")
    for sw in (0, 1):
        for axis in (0, 1): emit_run(a, sw, axis)
    emit_rec(a)


def emit_run(a, sw, axis):
    LDA, LDB, LSA, LSB, BA, BB, XP, HH, HS, HB, HP, MX, MY = (SP.LDA, SP.LDB, SP.LSA, SP.LSB, SP.BA, SP.BB, SP.XP,
                                                              SP.HH, SP.HS, SP.HB, SP.HP, SP.MX, SP.MY)
    T_ = SP.T
    tag = f"{sw}{axis}"
    a.label(f"pe_{tag}")
    F = axis ^ sw
    LD, LS, BF, BO = (LDA, LSA, BA, BB) if F == 0 else (LDB, LSB, BB, BA)
    EF, LAK = (0x44, LAK4) if F == 0 else (0x46, LAK6)
    LAD = 0x40 | (LS & 7)
    def height(xr):                                                      # bank0 xr = x -> $00,$01 = 9.7 height
        mov8(a, 0x1B, xr); a.cal("p2_rec")
        a.movrr0(0x38, 0x48); a.movrr0(TMP, 0x49); a.movrr(0x78, TMP); a.ldm(LDA, LDB + 1, ireg=0, bank1=False)
        a.ld(EF, SP.LKB & 0xFF); a.ld(EF + 1, SP.LKB >> 8); a.subm(EF, LD, 2); a.subm(EF, LAK, 2)
        z, dn = L("hz"), L("hd")
        a.movrr0(TMP, EF + 1); test8(a, TMP, 0x80); a.jmp(z, cc="NZ")
        a.movrr0(0x02, EF); a.movrr0(0x03, EF + 1); a.ad(0x03, 7); a.cal("EXP"); a.jmp(dn)
        a.label(z); a.ld0(0x00, 0); a.ld0(0x01, 0)
        a.label(dn)
    height(RX1); a.movrr(STP, 0x00); a.movrr(STP + 1, 0x01)                  # h1
    height(RX0); a.movrr(0x58, 0x00); a.movrr0(HA0, 0x58); a.movrr(0x58, 0x01); a.movrr0(HA0 + 1, 0x58)   # h0
    a.movrr0(0x39, 0x48); a.movrr0(TMP, 0x49); a.movrr(0x79, TMP)              # I1: the first column's record
    # step = (h1 - h0) / (n - 1) by logs
    a.ld0(SGN, 0); a.subm(STP, HA0, 2)
    sp, one, st = L("sp"), L("one"), L("st")
    a.movrr(0x57, RX1); a.xorrr(0x57, RX0); a.an(0x57, 0xFF); a.jmp(one, cc="NZ", neg=True)
    a.movrr0(0x00, STP); a.movrr0(0x01, STP + 1); a.movrr0(TMP, STP + 1); test8(a, TMP, 0x80); a.jmp(sp, cc="NZ", neg=True)
    a.ld0(SGN, 1); N.neg16(a, 0x00)
    a.label(sp)
    a.cal("LOG"); a.movrr(0x42, 0x02); a.movrr(0x43, 0x03)
    a.movrr(0x57, RX1); a.subrr(0x57, RX0); a.movrr0(0x00, 0x57); a.ld0(0x01, 0); a.cal("LOG")
    a.subm(0x42, 0x02, 2); a.movrr0(0x02, 0x42); a.movrr0(0x03, 0x43); a.cal("EXP")
    a.movrr(STP, 0x00); a.movrr(STP + 1, 0x01)
    test8(a, SGN); a.jmp(st, cc="NZ", neg=True)
    a.movrr(0x58, 0x00); a.movrr0(0x04, 0x58); a.movrr(0x58, 0x01); a.movrr0(0x05, 0x58)
    a.ld(STP, 0); a.ld(STP + 1, 0); a.subm(STP, 0x04, 2); a.jmp(st)
    a.label(one); a.ld(STP, 0); a.ld(STP + 1, 0)
    a.label(st)
    # the columns
    a.movrr(0x57, RX0); a.movrr0(XP, 0x57); a.addrr(0x57, RX0); a.movrr0(0x3A, 0x57); a.ld(0x7A, N.CV >> 8)
    lp, nx, gy = L("pc"), L("pn"), L("pg")
    a.label(lp)
    a.ldm(LDA, LDB + 1, ireg=1, bank1=False); a.ldm(LSA, BB, ireg=1, bank1=False)
    a.movrr(0x5A, HA0); a.movrr(0x5B, HA0 + 1); a.clc(); a.roum(0x5A, 0x5B)
    ok = L("hk"); a.jmp(ok, cc="C", neg=True); a.ld(0x5B, 0xFF)
    a.label(ok)
    a.movrr0(0x38, 0x5B); a.ld(0x78, WHERE["HC"] >> 8); a.ldm(HH, HH, ireg=0)
    a.movrr0(T_, HH); a.movrr(0x57, T_); a.sb(0x57, SP.EGREY); a.jmp(gy, cc="C")
    fl = L("fl"); a.sb(0x57, SP.EFLAT - SP.EGREY); a.jmp(fl, cc="C", neg=True)
    a.movrr(HP, BF); a.an(HP, 7)
    for _ in range(3): a.clc(); a.rou(HP)
    a.sb(HP, 0xFA); a.cal("ns_tx"); a.jmp(nx)
    a.label(fl)
    a.movrr(LAD, LAK); a.movrr(LAD + 1, LAK + 1)
    a.xr(LAD + 1, 0x80); a.addm(LAD, LS, 2)
    a.movrr0(0x02, LAD); a.movrr0(0x03, LAD + 1); a.cal("EXP")
    a.movrr(0x57, BO); a.movrr0(T_, 0x57); SP.xr0rr(a, T_, MY if axis == 0 else MX)
    a.movrr(HS, T_); a.movrr(HB, BF); a.movrr(HP, N.PY if axis == 0 else N.PX)
    a.cal("TEX"); a.jmp(nx)
    a.label(gy); a.movrr(0x57, XP); a.an(0x57, 3); a.sb(0x57, (-SP.grey_page(0)) & 0xFF); a.st_inc(0x57, 2); a.st_inc(HH, 2)
    a.label(nx)
    # next: step (clamped to 0..$FFFF)
    a.addm0(HA0, STP, 2)
    cy, dn = L("cy"), L("sd")
    a.jmp(cy, cc="C")
    test8(a, SGN); a.jmp(dn, cc="NZ", neg=True); a.ld0(HA0, 0); a.ld0(HA0 + 1, 0); a.jmp(dn)
    a.label(cy); test8(a, SGN); a.jmp(dn, cc="NZ"); a.ld0(HA0, 0xFF); a.ld0(HA0 + 1, 0xFF)
    a.label(dn)
    a.ad(XP, 1); a.sb(CNT, 1); a.jmp(lp, cc="NZ")
    a.ad(RI, 1); a.jmp("pe_lp")
