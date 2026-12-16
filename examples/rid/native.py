#!/usr/bin/env python3
"""Rhombicosidodecahedron on the fx-7000G, from 154 stored views and the solid's symmetries.

See sym.py for the idea: every orientation is one of NV stored view directions (one Ih cell, 1/120
of the sphere) seen through a screen turn and maybe a mirror. Native, per frame:

  1. Plan: 3 bytes (view, angle byte, mirror).
  2. Turn. A view stores its three axes as 2D screen vectors e_k (1/16 px) and phi e_k (f_k, 1/8 px),
     signed bytes in offset binary (+128). c and s come from a 256-entry sine table (offset binary),
     a mirror negates the x parts. Each of the 24 products is a quarter-square lookup:
     a b = T[A + B] - T[A - B + 256] with A, B offset binary, T[t] = floor((t - 256)^2 / q): the
     9-bit index is a byte add whose carry (or borrow) picks the table's page. q = 32 gives e'
     in 8.8 pixels (x 254/256), q = 16 does the same for f.
  3. Vertices. Every vertex coordinate of the solid is a + b phi with small integers (1, phi,
     phi^2 = 1 + phi, phi^3 = 1 + 2 phi, 2 phi, 2 + phi), so a vertex is centre + a sum of e' and
     f' terms: unrolled 16-bit adds, no multiplies.
  4. Black faces: 32 visibility bits from the view; a visible one's edges go through the solids
     demo's edge walkers (one toggle per row; every edge belongs to exactly one black face).
  5. Outline: the view's list of silhouette edges, drawn as OR-ed Bresenham lines into an overlay
     (column c at $80 + c in each band page), so meeting lines cannot cancel.
  6. Fill each band row by a running xor, OR the overlay in, stream to the LCD, clear behind.

Keys: left / right spin it on the screen (3/256 of a turn a frame), up / down tumble it forwards /
backwards along the plan. With no key held it holds still. The plan is stored as three 240-byte columns (view, angle,
mirror) indexed by the frame number.

model() here is the bit-exact integer model; the checks compare the emulator's LCD with it.

    python3 examples/rid/native.py         build, check frames, leave out/rom-rid looping
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples", "solids"),
                os.path.join(ROOT, "examples", "teapot"), os.path.join(ROOT, "examples", "space")]
import extrom
from asm import Asm, CMD, DAT, _byte1_reg1, _byte1_for_reg
import solids as S
import rid, sym
import lines as L

PHI = rid.PHI
CODE, EDGE = 0x8000, 0xB140
QE, QF = 0x0000, 0x0400                # quarter-square tables (lo, lo, hi, hi pages)
ROWT = S.ROWT                          # $0800: row -> band page
FACES = 0xA0A0                         # the black faces' unrolled edge calls (code must sit at $1000 up)
CTAB = 0x0E00                          # fedge's cell entries by row: per set, a lo page and a hi page
SINT, VLO, VHI, ETA, ETB = 0x0A00, 0x0B00, 0x0C00, 0x0D00, 0x0D80   # the edge ends share a page
LINE, XT, GPAGE, YLO, LROWS, LIM = 0x1800, 0x3C00, 0x3D20, 0x3DA0, 0x3E20, 0x3F00   # space/lines.py
PLAN = 0xB880                          # views, angles, mirrors: NF bytes each
VIEW_FREE = [(0x3480, 0x3C00), (0xAB50, 0xB120), (0xBB50, 0xC000), (0x9680, 0x9FD0)]   # view records go here
VREC = 0x5000
OFB = 0x4800                           # outline buffer: band b at OFB + 256 b, column c at + 8 + c
BUF = S.BUF
CX, CY = S.CX, S.CY


# ---------------------------------------------------------------- data

def solid():
    """Raw vertices (coords in 1, phi...), their (a, b) per axis, edges, black faces and edges."""
    V, N, black, edges = rid.model()
    raw = V / np.linalg.norm(V[0]) * math.sqrt(2 + PHI ** 6)
    vals = {0: (0, 0), 1: (1, 0), PHI: (0, 1), PHI ** 2: (1, 1), PHI ** 3: (1, 2), 2 * PHI: (0, 2), 2 + PHI: (2, 1)}
    ab = []
    for v in raw:
        row = []
        for c in v:
            m = next(k for k in vals if abs(abs(c) - k) < 1e-6)
            sg = 1 if c >= 0 else -1
            row.append((sg * vals[m][0], sg * vals[m][1]))
        ab.append(row)
    unit = rid.R / math.sqrt(2 + PHI ** 6)
    bfaces = [f for f in range(62) if black[f]]
    fedges = {f: [(va, vb) for va, vb, w, k in edges if k == f] for f in bfaces}
    return raw, ab, unit, N, black, edges, bfaces, fedges


def ob(x):
    return int(max(-127, min(127, round(x)))) + 128


def views_data():
    raw, ab, unit, N, black, edges, bfaces, fedges = solid()
    G = sym.group()
    U, _ = sym.views(G)
    out = []
    for u in U:
        Q = sym.lookat(u)
        comps = []
        for k in range(3):
            e = unit * Q[:2, k]
            comps += [ob(16 * e[0]), ob(16 * e[1]), ob(8 * PHI * e[0]), ob(8 * PHI * e[1])]
        z = (N @ Q.T)[:, 2]
        vis = [zz > 0 for zz in z]
        bits = [0, 0, 0, 0]
        for j, f in enumerate(bfaces):
            if vis[f]: bits[j >> 3] |= 1 << (j & 7)
        lines = [i for i, (va, vb, w, k) in enumerate(edges) if vis[k] != vis[w]]
        out.append((comps, bits, lines))
    return out, sym.plan(G, U)


def qtab(q):
    vals = [(t - 256) ** 2 // q for t in range(512)]
    return bytes(v & 0xFF for v in vals) + bytes(v >> 8 for v in vals)


SINB = [ob(127 * math.sin(2 * math.pi * i / 256)) for i in range(256)]


# ---------------------------------------------------------------- integer model

def prod(q, A, B):
    T = lambda t: (t - 256) ** 2 // q
    return T(A + B) - T(A - B + 256)


def verts(view, ang, mir):
    raw, ab, unit, N, black, edges, bfaces, fedges = SOL
    comps, bits, lines = VIEWS_D[view]
    comps = list(comps)
    if mir:
        for k in range(3): comps[4 * k] = (256 - comps[4 * k]) & 255; comps[4 * k + 2] = (256 - comps[4 * k + 2]) & 255
    c, s = SINB[(ang + 64) & 255], SINB[ang]
    ep = []
    for k in range(3):
        for j, q in ((0, 32), (2, 16)):
            x, y = comps[4 * k + j], comps[4 * k + j + 1]
            ep.append(((prod(q, c, x) - prod(q, s, y)) & 0xFFFF, (prod(q, s, x) + prod(q, c, y)) & 0xFFFF))
    vn = []
    for row in ab:
        x, y = CX, CY
        for k, (a, b) in enumerate(row):
            x += a * ep[2 * k][0] + b * ep[2 * k + 1][0]
            y -= a * ep[2 * k][1] + b * ep[2 * k + 1][1]
        vn.append((x & 0xFFFF, y & 0xFFFF))
    return vn


def model(view, ang, mir):
    raw, ab, unit, N, black, edges, bfaces, fedges = SOL
    comps, bits, lines = VIEWS_D[view]
    vn = verts(view, ang, mir)
    buf = [[0] * 98 for _ in range(8)]
    over = np.zeros((64, 97), np.uint8)
    for j, f in enumerate(bfaces):
        if bits[j >> 3] >> (j & 7) & 1:
            for va, vb in fedges[f]: edge_h(buf, vn[va], vn[vb])
    for i in lines:
        va, vb, w, k = edges[i]; line(over, vn[va][0] >> 8, vn[va][1] >> 8, vn[vb][0] >> 8, vn[vb][1] >> 8)
    img = np.zeros((64, 96), np.uint8)
    for band in range(8):
        acc = 0
        for col in range(96):
            acc ^= buf[band][col]
            for r in range(8):
                if acc & S.BIT[r]: img[band * 8 + r, col] = 1
    return img | over[:, :96]


HALF = lambda v: ((v + 0x40) >> 7) & 0xFF          # 8.8 -> nearest half pixel (a byte: on screen)


def edge_walk(A, B):
    """The native 1-bit (half-pixel) edge: (row, column) toggles. Ends rounded to half pixels;
    rows whose centres the edge crosses; slope from the half-pixel deltas; the accumulator preset
    from x's half (f) and the half-row distance to the first centre (D), mirrored for -x."""
    ha, hb = (HALF(A[0]), HALF(A[1])), (HALF(B[0]), HALF(B[1]))
    if hb[1] < ha[1]: A, B, ha, hb = B, A, hb, ha
    r0, r1 = (ha[1] + 1) >> 1, (hb[1] + 1) >> 1
    if r1 <= r0: return []
    dy = hb[1] - ha[1]; dx = hb[0] - ha[0]; sx = 1 if dx >= 0 else -1; dx = abs(dx)
    f = 1 - (ha[0] & 1); D = 1 + (ha[1] & 1)
    h = ((dx << 1) if D == 2 else dx) + (dy if f else 0) >> 1
    off, e = divmod(h, dy)
    x = ((ha[0] + 1) >> 1 if sx > 0 else ha[0] >> 1) + sx * off
    q, rm = divmod(dx, dy); out = []
    for r in range(r0, r1):
        out.append((r, x)); x += sx * q; e += rm
        if e >= dy: e -= dy; x += sx
    return out


def edge_h(buf, A, B):
    for r, x in edge_walk(A, B): S.toggle(buf, r, x)


# ---------------------------------------------------------------- native

def line(fb, xa, ya, xb, yb):
    """space/ship.py's Bresenham, which space/lines.py draws pixel for pixel."""
    dx, dy = xb - xa, yb - ya
    ax, ay = abs(dx), abs(dy)
    sgn = lambda v: -1 if v < 0 else 1
    if ax >= ay:
        (x, y), d = ((xb, yb), -sgn(dy)) if dx < 0 else ((xa, ya), sgn(dy))
        if dy == 0: d = 0
        err = ax >> 1
        for _ in range(ax + 1):
            fb[y, x] = 1
            err -= ay
            if err < 0: err += ax; y += d
            x += 1
    else:
        (x, y), d = ((xb, yb), -sgn(dx)) if dy < 0 else ((xa, ya), sgn(dx))
        err = ay >> 1
        for _ in range(ay + 1):
            fb[y, x] = 1
            err -= ax
            if err < 0: err += ay; x += d
            y += 1


def line_blob():
    return L.build(LINE, XT, (LROWS, LIM, XT, (GPAGE, GPAGE + 64), (YLO, YLO + 64)))


def xr_as(a, src):                                # @AS (bank 1 $40 + AS/2) ^= src (bank 0)
    a.raw(0x07, _byte1_reg1(src, False), 0x10)


def pst_as(a, reg):                               # AS <- reg (bank 1)
    a.raw(0xC6, _byte1_for_reg(0xC6, reg) & 0x7F)


FSETS = [(sx, sh) for sx in (1, -1) for sh in (False, True)]


def emit_fedge(a):
    """A black face's edge, half-pixel ends: bank 0 $18-$1B = A (x, hx, y, hy), $1C-$1F = B, where
    x, y are whole pixels and hx, hy half pixels (rounded). As edge_walk: one toggle per row whose
    centre the edge crosses, slope from the half-pixel deltas, the accumulator preset from x's half
    and the half-row distance to the first row centre. The 16 columns from the edge's left end
    sit in bank 1 $40-$4F, picked by the AS port (AS = 2 j); cells unrolled per band row k (bits in
    bank 0 $00-$07), one set per (direction, steep or shallow)."""
    ASV, E, N, LO1, Q, DX, TL, TH, H, R1 = 0x68, 0x69, 0x6A, 0x6B, 0x6D, 0x60, 0x61, 0x62, 0x6C, 0x6E
    REM0, NB0, SQ0, SX20, ADX0, N0, R0B, OFF0 = 0x10, 0x11, 0x12, 0x13, 0x14, 0x17, 0x08, 0x09
    a.label("vh")                                                   # a vertex record: x, hx, y, hy
    a.movrr0(0x34, 0x59); a.movrr0(0x35, 0x5B)
    a.addm(0x58, 0x30); a.addm(0x5A, 0x32)                          # + 1/4 pixel, then the halves
    for r in (0x58, 0x59, 0x5A, 0x5B): a.rou(r)
    a.movrr(0x58, 0x34); a.movrr(0x5A, 0x35)
    a.stm(0x58, 0x5B, ireg=2); a.rtn()
    a.label("fedge")
    a.movrr(H, 0x1F); a.subrr(H, 0x1B); a.jmp("fB", cc="C")
    paths = [("A", 0x18, 0x1C), ("B", 0x1C, 0x18)]
    for p, T, Bt in paths:
        if p == "B": a.label("fB"); a.cmp(H)
        a.jmp("fret", cc="NZ", neg=True)                                       # dy = 0
        a.movrr0(N0, H); a.cmp(H); a.movrr0(NB0, H)                 # dy, -dy
        for rr, src in ((N, T + 3), (R1, Bt + 3)):                  # rows: (hy + 1) >> 1
            a.movrr(rr, src); a.sb(rr, 0xFF); a.clc(); a.rod(rr)
        a.movrr0(R0B, N); a.movrr0(0x15, R1); a.cmp(N); a.addrr(N, 0x15)   # n = r1 - r0
        a.jmp("fret", cc="NZ", neg=True)
        a.movrr(DX, Bt + 1); a.subrr(DX, T + 1); a.jmp(f"f{p}n", cc="C")
        for sx in (1, -1):
            q = f"f{p}{'p' if sx > 0 else 'n'}"
            if sx < 0: a.label(f"f{p}n"); a.cmp(DX)
            a.movrr0(ADX0, DX)
            a.movrr(H, ADX0)                                        # h = (D dx + f dy) >> 1
            a.bit_i(T + 3, 1); a.jmp(q + "d1", cc="NZ"); a.addrr(H, ADX0)
            a.label(q + "d1")
            a.bit_i(T + 1, 1); a.jmp(q + "f0", cc="NZ", neg=True); a.addrr(H, N0)
            a.label(q + "f0"); a.clc(); a.rod(H)
            a.ld0(OFF0, 0)                                          # off = h div dy; E = h mod dy - dy
            a.label(q + "dv"); a.subrr(H, N0); a.jmp(q + "dd", cc="C"); a.ad(OFF0, 1); a.jmp(q + "dv")
            a.label(q + "dd")
            a.movrr0(0x15, H); a.movrr(E, 0x15)
            a.movrr(ASV, T + 1)                                     # m: (hx + 1) >> 1, or hx >> 1
            if sx > 0: a.sb(ASV, 0xFF)
            a.clc(); a.rod(ASV)
            col = T if sx > 0 else Bt
            if sx > 0: a.addrr(ASV, OFF0)
            else: a.subrr(ASV, OFF0)
            a.subrr(ASV, col)
            a.movrr0(0x15, ASV); a.addrr(ASV, 0x15)                 # AS = 2 (c0 - left)
            a.movrr(LO1, col); a.sb(LO1, 0xFF)
            a.ld0(SX20, 2 if sx > 0 else 0xFE)
            a.movrr(TL, N0); a.subrr(TL, ADX0); a.jmp(q + "sh", cc="C")    # dy < dx: shallow
            a.jmp(f"t{FSETS.index((sx, False))}")
            a.label(q + "sh")
            a.movrr(TL, ADX0); a.ld(Q, 0)                               # dx = q dy + rem
            a.label(q + "qv"); a.subrr(TL, N0); a.jmp(q + "qd", cc="C"); a.sb(Q, 0xFF); a.jmp(q + "qv")
            a.label(q + "qd"); a.addrr(TL, N0); a.movrr0(REM0, TL)
            a.movrr0(0x15, Q); a.addrr(Q, 0x15)
            if sx < 0: a.cmp(Q)
            a.movrr0(SQ0, Q)
            a.jmp(f"t{FSETS.index((sx, True))}")
    for s_ in range(len(FSETS)):
        yt = R0B
        a.label(f"t{s_}")
        a.ld(0x7A, (CTAB >> 8) + 2 * s_); a.ld0(0x3A, 0); a.ld_ro(TL, yt, ireg=2)   # cell entry by row
        a.sb(0x7A, 0xFF); a.ld_ro(TH, yt, ireg=2)
        a.ld(0x78, ROWT >> 8); a.ld0(0x38, 0); a.ld_ro(DX, yt)            # band page
        a.movrr0(0x15, DX); a.movrr(0x78, 0x15)
        a.movrr0(0x38, LO1)
        a.ldm(0x40, 0x47, ireg=0); a.ldm(0x48, 0x4F, ireg=0)
        pst_as(a, ASV)
        a.movrr0(0x16, TL); a.ijmp(0x16, TH)
    a.label("fret"); a.rtn()
    for s_, (sx, sh) in enumerate(FSETS):
        c = f"c{s_}"
        for k in range(8):
            a.label(f"{c}_{k}")
            xr_as(a, k)
            a.sb(N, 1); a.jmp(c + "fin", cc="NZ", neg=True)
            if sh:
                a.addrr(ASV, SQ0)
                a.addrr(E, REM0); a.jmp(f"{c}n{k}", cc="C", neg=True)
                a.addrr(ASV, SX20); a.addrr(E, NB0)
                a.label(f"{c}n{k}"); pst_as(a, ASV)
            else:
                a.addrr(E, ADX0); a.jmp(f"{c}n{k}", cc="C", neg=True)
                a.addrr(ASV, SX20); pst_as(a, ASV); a.addrr(E, NB0)
                a.label(f"{c}n{k}")
        a.stmd(0x4F, 0x48, ireg=0); a.stmd(0x47, 0x40, ireg=0)            # next band
        a.sb(0x78, 0xFF)
        a.ldm(0x40, 0x47, ireg=0); a.ldm(0x48, 0x4F, ireg=0)
        a.jmp(f"{c}_0")
        a.label(c + "fin"); a.stmd(0x4F, 0x48, ireg=0); a.stmd(0x47, 0x40, ireg=0); a.rtn()


def ctab(labels):
    """Per cell set: a page of entry low bytes by row, then a page of high bytes."""
    out = b""
    for s_ in range(len(FSETS)):
        ads = [labels[f"c{s_}_{y & 7}"] for y in range(256)]
        out += bytes(a & 0xFF for a in ads) + bytes(a >> 8 for a in ads)
    return out


def build_code(first=0, loop=True, stop=None):
    raw, ab, unit, N, black, edges, bfaces, fedges = SOL
    g = Asm(EDGE); emit_fedge(g); g.assemble(); G = g.labels
    a = Asm(CODE)
    FI, AOFF, LPL, LPH = 0x6F, 0x2E, 0x63, 0x2C               # frame index (bank 1), the keys' spin (bank 0)
    LN = line_blob()[0].labels["line"]
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(8): a.ld(0x70 + k, 0)
    for b in range(8):                                        # clear edge flags and overlay
        a.ldw(2, (BUF + b) * 256); a.ld(0x47, 12)
        a.label(f"clr{b}"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp(f"clr{b}", cc="NZ")
        a.ldw(2, (OFB >> 8) * 256 + 256 * b - 1); a.ld(0x47, 14)
        a.label(f"clo{b}"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp(f"clo{b}", cc="NZ")
    p = PLAN + 3 * first
    a.ld(FI, first); a.ld0(AOFF, 0)

    a.label("A")
    if stop == "etest":
        for k in range(8): a.ld0(k, S.BIT[k])
        for (x0, y0, x1, y1) in ETEST:
            a.ld0(0x18, x0); a.ld0(0x19, y0); a.ld0(0x1A, x1); a.ld0(0x1B, y1)
            a.cal(G["fedge"])
        a.jmp("B")
    if stop == "astest":
        for r in range(0x40, 0x50): a.ld(r, 0)
        a.ld(0x68, 6); pst_as(a, 0x68); a.ld0(0x00, 0x55); a.ld0(0x01, 0x0F)
        xr_as(a, 0); xr_as(a, 1)
        a.ld(0x68, 0x22); pst_as(a, 0x68); xr_as(a, 0)
        a.ldw(2, 0x4BFF); a.stm(0x40, 0x47, ireg=2); a.stm(0x48, 0x4F, ireg=2)
        a.stm(0x50, 0x57, ireg=2); a.stm(0x58, 0x5F, ireg=2)
        a.jmp("B")
    a.ld0(0x38, 0)
    a.movrr0(0x34, FI)                                        # view, angle, mirror (bank 1)
    for k in range(3): a.ldw(1, PLAN + NF * k); a.ld_ro(0x50 + k, 0x34, ireg=1)
    a.addrr(0x51, AOFF)
    a.movrr0(0x34, 0x50)
    a.ld(0x78, VLO >> 8); a.ld_ro(0x53, 0x34); a.ld(0x78, VHI >> 8); a.ld_ro(0x54, 0x34)
    a.movrr0(0x39, 0x53); a.movrr0(0x35, 0x54); a.movrr(0x79, 0x35)
    for k in range(3): a.ldm(0x04 + 8 * k, 0x07 + 8 * k, ireg=1, bank1=False)    # comps in the gaps
    a.ldm(0x64, 0x67, ireg=1)
    a.movrr(LPL, 0x39); a.movrr0(LPH, 0x79)                   # the line list follows
    a.movrr0(0x34, 0x51); a.ld(0x78, SINT >> 8); a.ld_ro(0x55, 0x34)
    a.ad(0x34, 64); a.ld_ro(0x56, 0x34)
    a.movrr0(0x32, 0x56); a.movrr0(0x33, 0x55)               # c, s (bank 0, offset binary)
    a.an(0x52, 0xFF); a.jmp("nomir", cc="NZ", neg=True)
    for k in range(3): a.cmp(0x04 + 8 * k); a.cmp(0x06 + 8 * k)
    a.label("nomir")
    a.label("Pr")
    n = [0]

    def term(sign, A_, B_, diff, P, tgt):
        n[0] += 1; l1, l2 = f"q{n[0]}a", f"q{n[0]}b"
        a.movrr(0x57, A_); (a.subrr if diff else a.addrr)(0x57, B_)
        a.jmp(l1, cc="C")
        a.ld(0x78, (P >> 8) + (0 if diff else 0) + (1 if diff else 0)); a.jmp(l2)
        a.label(l1); a.ld(0x78, (P >> 8) + (0 if diff else 1))
        a.label(l2)
        a.movrr0(0x34, 0x57); pr = 0x58 + (tgt & 7)
        a.ld_ro(pr, 0x34); a.sb(0x78, 0xFE); a.ld_ro(pr + 1, 0x34)
        (a.addm0 if sign > 0 else a.subm0)(tgt, pr, 2)

    C0, S0 = 0x32, 0x33
    for k in range(3):
        for j, P in ((0, QE), (2, QF)):
            ex, ey = 0x04 + 8 * k + j, 0x05 + 8 * k + j
            tx = 8 * (2 * k + j // 2); ty = tx + 2           # slots at 8n: x, then y
            for t in (tx, ty): a.ld0(t, 0); a.ld0(t + 1, 0)
            term(+1, C0, ex, False, P, tx); term(-1, C0, ex, True, P, tx)
            term(-1, S0, ey, False, P, tx); term(+1, S0, ey, True, P, tx)
            term(+1, S0, ex, False, P, ty); term(-1, S0, ex, True, P, ty)
            term(+1, C0, ey, False, P, ty); term(-1, C0, ey, True, P, ty)
    a.label("Pv")
    if stop == "Pv":
        a.ldw(2, 0x4BFF)
        for r0 in range(0, 0x30, 8): a.stm(r0, r0 + 7, ireg=2, bank1=False)
        a.jmp("B")
    a.ld0(0x3A, (VREC - 1) & 0xFF); a.ld(0x7A, (VREC - 1) >> 8)
    for r, v in ((0x30, 0x40), (0x31, 0), (0x32, 0x40), (0x33, 0)): a.ld0(r, v)
    for row in ab:
        a.ld(0x58, CX & 0xFF); a.ld(0x59, CX >> 8); a.ld(0x5A, CY & 0xFF); a.ld(0x5B, CY >> 8)
        for k, (ca, cb) in enumerate(row):
            for c_, src in ((ca, 16 * k), (cb, 16 * k + 8)):
                for _ in range(abs(c_)):
                    (a.addm if c_ > 0 else a.subm)(0x58, src); (a.subm if c_ > 0 else a.addm)(0x5A, src + 2)
        a.cal(G["vh"])
    a.label("Pe")
    if stop == "Pe": a.jmp("B")
    a.ld(0x79, VREC >> 8)

    def call(va, vb, entry):
        a.ld0(0x39, 4 * va); a.ldm_io(0x18, 0x1B, 1, 0)
        a.ld0(0x39, 4 * vb); a.ldm_io(0x1C, 0x1F, 1, 0)
        a.cal(entry)

    for k in range(8): a.ld0(k, S.BIT[k])                     # row bits for the cells
    main = a; a.cal(FACES); a = Asm(FACES)
    if stop == "dbg0":
        a.ldw(2, 0x4BFF); a.ld0(0x18, 0x77); a.stm(0x18, 0x1F, ireg=2, bank1=False); a.stm(0x60, 0x67, ireg=2); a.rtn()

    for j, f in enumerate(bfaces):
        a.bit_i(0x64 + (j >> 3), 1 << (j & 7)); a.jmp(f"bf{j}", cc="NZ")
        for va, vb in fedges[f]: call(va, vb, G["fedge"])
        a.label(f"bf{j}")
    if stop == "dbgf":
        a.ldw(2, 0x4BFF); a.stm(0x18, 0x1F, ireg=2, bank1=False); a.stm(0x60, 0x67, ireg=2)
    a.rtn(); faces, a = a, main
    a.label("Pl")
    if stop in ("Pl", "dbgf", "dbg0"): a.jmp("B")
    a.label("LL")
    a.movrr0(0x39, LPL); a.movrr(0x79, LPH)
    a.ldm(0x17, 0x17, ireg=1, bank1=False)
    a.movrr(LPL, 0x39); a.movrr0(LPH, 0x79)
    a.movrr(0x57, 0x17); a.sb(0x57, 0xFF); a.jmp("LD", cc="NZ", neg=True)
    a.ld0(0x38, 0); a.ld(0x78, ETA >> 8); a.ld_ro(0x58, 0x17); a.ld0(0x38, ETB & 0xFF); a.ld_ro(0x59, 0x17)
    a.ld(0x79, VREC >> 8)
    a.movrr0(0x39, 0x58); a.ld_io(L.XA, 1, 0); a.ld_io(L.YA, 1, 2)
    a.movrr0(0x39, 0x59); a.ld_io(L.XB, 1, 0); a.ld_io(L.YB, 1, 2)
    a.cal(LN); a.jmp("LL")
    a.label("LD")
    a.label("Pf")
    if stop == "Pf": a.jmp("B")
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4 * half, 4 * half + 4):
            pg = (BUF + b) * 256
            a.ldw(0, pg + 1); a.ldw(2, pg); a.ldw(1, OFB + 256 * b + 8)
            a.ld0(0x30, 0); a.ld(0x47, 12)
            a.label(f"f{b}")
            a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
            for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
            a.movrr0(0x30, 0x4F)
            a.ldm(0x00, 0x07, ireg=1, bank1=False); a.orm(0x48, 0x00, 8)
            a.stmd(0x77, 0x70, ireg=1); a.adw(1, 8)                    # clear the overlay behind
            a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
            a.sb(0x47, 1); a.jmp(f"f{b}", cc="NZ")
    a.label("B")
    if not loop: a.jmp("B")
    # the arrow keys: left / right spin it on the screen, up / down tumble it on / back; no key, it holds still
    a.pst("KO", 0x44); a.gst_ki(0x59)
    for key, d in ((0x08, 3), (0x10, -3)):
        a.bit_i(0x59, key); a.jmp(f"ks{key}", cc="NZ"); a.ad(AOFF, d & 0xFF); a.label(f"ks{key}")
    a.bit_i(0x59, 0x40); a.jmp("kfw", cc="NZ")
    a.an(FI, 0xFF); a.jmp("kd0", cc="NZ", neg=True); a.sb(FI, 1); a.jmp("A")
    a.label("kd0"); a.ld(FI, NF - 1); a.jmp("A")
    a.label("kfw"); a.bit_i(0x59, 0x20); a.jmp("A", cc="NZ"); a.sb(FI, 0xFF)
    a.sb(FI, NF); a.jmp("A", cc="C", neg=True)
    a.sb(FI, -NF & 0xFF); a.jmp("A")
    return a, g, faces


def build(first=0, loop=True, name="rom-rid", stop=None):
    raw, ab, unit, N, black, edges, bfaces, fedges = SOL
    a, g, fc = build_code(first, loop, stop)
    code, gcode, fcode = a.assemble(), g.assemble(), fc.assemble()
    assert FACES + len(fcode) <= VIEW_FREE[1][0], len(fcode)
    assert CODE + len(code) <= VIEW_FREE[3][0], len(code)
    rowt = bytes(BUF + (r >> 3) for r in range(256))
    sint = bytes(SINB)
    eta = bytes(4 * va for va, vb, w, k in edges).ljust(256, b"\0")
    etb = bytes(4 * vb for va, vb, w, k in edges).ljust(256, b"\0")
    plan = bytes(vi for vi, _, _ in PLAN_D) + bytes(ang for _, ang, _ in PLAN_D) + bytes(int(m) for _, _, m in PLAN_D)
    assert PLAN + len(plan) <= VIEW_FREE[2][0] and EDGE + len(gcode) <= PLAN
    la, lcode = line_blob()
    assert LINE + len(lcode) <= VIEW_FREE[0][0], hex(LINE + len(lcode))
    xt, gpage, ylo, lim = L.tables(la.labels)
    lrows = bytes((OFB >> 8) + (y >> 3) for y in range(64)) + bytes(y & 7 for y in range(64)) + bytes(8 * (y & 7) for y in range(64))
    blobs, vlo, vhi, reg, adr, cur = [], [], [], 0, VIEW_FREE[0][0], b""
    for comps, bits, lines in VIEWS_D:
        r = bytes(comps) + bytes(bits) + bytes(lines) + b"\xff"
        if adr + len(r) > VIEW_FREE[reg][1]:
            blobs.append((adr - len(cur), cur)); cur = b""; reg += 1; adr = VIEW_FREE[reg][0]
        vlo.append(adr & 0xFF); vhi.append(adr >> 8); cur += r; adr += len(r)
    blobs.append((adr - len(cur), cur))
    nview = sum(len(b) for _, b in blobs)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (EDGE, gcode), (QE, qtab(32)), (QF, qtab(16)), (ROWT, rowt), (CTAB, ctab(g.labels)), (FACES, fcode),
                        (SINT, sint), (VLO, bytes(vlo).ljust(256, b"\0")),
                        (VHI, bytes(vhi).ljust(256, b"\0")), (ETA, eta[:128]), (ETB, etb[:128]), (PLAN, plan),
                        (LINE, lcode), (XT, xt), (GPAGE, gpage), (YLO, ylo), (LROWS, lrows), (LIM, lim)] + blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code) + len(gcode), nview


ETEST = [(10, 5, 14, 15)]
SOL = solid()
VIEWS_D, PLAN_D = views_data()
NF = len(PLAN_D)

if __name__ == "__main__":
    import teaplay as TP
    for k in (0, 37, 90, 151, 222):
        dst, labels, ncode, nview = build(k, loop=False, name="rom-rid-test")
        cyc, img = TP.shoot(dst, labels)
        want = model(*PLAN_D[k])
        diff = int((img[:64, :96] != want).sum())
        print(f"frame {k}: {cyc:,} cycles ({910000 / cyc:.1f} fps), pixels unlike the model: {diff}")
    print(f"code {ncode} B; {len(VIEWS_D)} views in {nview} B; plan {3 * NF} B")
    dst, *_ = build()
    print(f"looping ROM: {os.path.relpath(dst, ROOT)}")


def record_gif(path, seconds=56, ms=210):
    """Run the looping ROM in fxbench; keep shots that match a model frame; one pass of the plan."""
    import subprocess
    from PIL import Image
    dst, labels, _, _ = build(name="rom-rid-gif")
    rec = os.path.join(ROOT, "out", "rid-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "rid-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 300\nhold {seconds * 1000}\nrecord {rec} 10\npress UP\nrecord off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                   env=dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}"))
    want = [model(*PLAN_D[k]).tobytes() for k in range(NF)]
    cap, torn = {}, 0
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L")
        b = (np.array(im)[1::3, 1::3][:64, :96] < 128).astype(np.uint8).tobytes()
        if b in want: cap.setdefault(b, im)
        else: torn += 1
    missing = [k for k in range(NF) if want[k] not in cap]
    fr = [cap[want[k]] for k in range(NF) if want[k] in cap]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr), missing, torn
