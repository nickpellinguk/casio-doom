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

model() here is the bit-exact integer model; the checks compare the emulator's LCD with it.

    python3 examples/rid/native.py         build, check frames, leave out/rom-rid looping
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples", "solids"),
                os.path.join(ROOT, "examples", "teapot")]
import extrom
from asm import Asm, CMD, DAT
import solids as S
import rid, sym

PHI = rid.PHI
CODE, EDGE = 0x8000, 0xB140
QE, QF = 0x0000, 0x0400                # quarter-square tables (lo, lo, hi, hi pages)
ROWT = S.ROWT                          # $0800: row -> band page, then the walker entry pages
BITT, SINT, VLO, VHI, ETA, ETB = 0x1300, 0x1400, 0x1500, 0x1600, 0x1700, 0x1800
PLAN, VIEWS = 0x1900, 0x1C00
VREC = 0x4A00
BUF = S.BUF
CX, CY = S.CX, S.CY
OVL = 0x80                             # overlay offset in each band page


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
            for va, vb in fedges[f]: S.edge(buf, vn[va], vn[vb])
    for i in lines:
        va, vb, w, k = edges[i]; line(over, vn[va], vn[vb])
    img = np.zeros((64, 96), np.uint8)
    for band in range(8):
        acc = 0
        for col in range(96):
            acc ^= buf[band][col]
            for r in range(8):
                if acc & S.BIT[r]: img[band * 8 + r, col] = 1
    return img | over[:, :96]


# ---------------------------------------------------------------- native

def line(over, A, B):
    """Major-axis Bresenham between the pixels of two 8.8 points, pixels set (native order)."""
    x, y, x1, y1 = A[0] >> 8, A[1] >> 8, B[0] >> 8, B[1] >> 8
    dx, dy = abs(x1 - x), abs(y1 - y)
    sx, sy = (1 if x1 >= x else -1), (1 if y1 >= y else -1)
    if dx >= dy:
        n, err = dx, dx >> 1
        for i in range(n + 1):
            over[y, x] = 1
            if i == n: return
            x += sx; err -= dy
            if err < 0: err += dx; y += sy
    else:
        n, err = dy, dy >> 1
        for i in range(n + 1):
            over[y, x] = 1
            if i == n: return
            y += sy; err -= dx
            if err < 0: err += dy; x += sx


def emit_line(a):
    """OR the line() from A ($18-$1B) to B ($1C-$1F) into the overlay. The band page and bit are
    looked up only when y changes."""
    X, Y, DX, DY, E, N, T, PG = 0x50, 0x51, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59
    SX0, SY0, DX0, DY0, BT0 = 0x10, 0x11, 0x12, 0x13, 0x16

    def ypage():
        a.movrr0(0x14, Y); a.ld(0x78, ROWT >> 8); a.ld0(0x38, 0); a.ld_ro(PG, 0x14)
        a.ld(0x78, BITT >> 8); a.ld_ro(0x5A, 0x14)
        a.movrr0(0x15, PG); a.movrr(0x7A, 0x15); a.movrr0(BT0, 0x5A)

    def plot():
        a.movrr0(0x3A, X); a.ad(0x3A, OVL); a.ld_dec(T, 2); a.orrr(T, BT0); a.st_inc(T, 2)

    a.label("line")
    a.movrr(X, 0x19); a.movrr(Y, 0x1B)
    a.movrr(DX, 0x1D); a.subrr(DX, 0x19); a.ld0(SX0, 1); a.jmp("lxp", cc="C", neg=True)
    a.cmp(DX); a.ld0(SX0, 0xFF)
    a.label("lxp")
    a.movrr(DY, 0x1F); a.subrr(DY, 0x1B); a.ld0(SY0, 1); a.jmp("lyp", cc="C", neg=True)
    a.cmp(DY); a.ld0(SY0, 0xFF)
    a.label("lyp")
    a.movrr0(DX0, DX); a.movrr0(DY0, DY)
    ypage()
    a.movrr(T, DX0); a.subrr(T, DY0); a.jmp("lym", cc="C")
    a.movrr(N, DX0); a.sb(N, 0xFF); a.movrr(E, DX0); a.clc(); a.rod(E)
    a.label("LX"); plot()
    a.sb(N, 1); a.jmp("LR", cc="NZ", neg=True)
    a.addrr(X, SX0)
    a.subrr(E, DY0); a.jmp("LX", cc="C", neg=True)
    a.addrr(E, DX0); a.addrr(Y, SY0); ypage(); a.jmp("LX")
    a.label("lym")
    a.movrr(N, DY0); a.sb(N, 0xFF); a.movrr(E, DY0); a.clc(); a.rod(E)
    a.label("LY"); plot()
    a.sb(N, 1); a.jmp("LR", cc="NZ", neg=True)
    a.addrr(Y, SY0); ypage()
    a.subrr(E, DX0); a.jmp("LY", cc="C", neg=True)
    a.addrr(E, DY0); a.addrr(X, SX0); a.jmp("LY")
    a.label("LR"); a.rtn()


def build_code(first=0, loop=True, stop=None):
    raw, ab, unit, N, black, edges, bfaces, fedges = SOL
    g = Asm(EDGE); S.emit_edge(g); g.assemble(); G = g.labels
    a = Asm(CODE)
    PPL, PPH, FC, LPL, LPH = 0x6E, 0x2E, 0x6F, 0x6C, 0x2C
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    for k in range(8): a.ld(0x70 + k, 0)
    for b in range(8):                                        # clear edge flags and overlay
        a.ldw(2, (BUF + b) * 256); a.ld(0x47, 12)
        a.label(f"clr{b}"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp(f"clr{b}", cc="NZ")
        a.ldw(2, (BUF + b) * 256 + OVL - 1); a.ld(0x47, 13)
        a.label(f"clo{b}"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp(f"clo{b}", cc="NZ")
    p = PLAN + 3 * first
    a.ld(PPL, p & 0xFF); a.ld0(PPH, p >> 8); a.ld(FC, NF - first)

    a.label("A")
    a.ld0(0x38, 0)
    a.movrr0(0x39, PPL); a.movrr(0x79, PPH)                   # I1 = plan pointer
    a.ldm(0x50, 0x52, ireg=1)                                 # view, angle, mirror (bank 1)
    a.movrr(PPL, 0x39); a.movrr0(PPH, 0x79)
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
    for row in ab:
        a.ld(0x58, CX & 0xFF); a.ld(0x59, CX >> 8); a.ld(0x5A, CY & 0xFF); a.ld(0x5B, CY >> 8)
        for k, (ca, cb) in enumerate(row):
            for c_, src in ((ca, 16 * k), (cb, 16 * k + 8)):
                for _ in range(abs(c_)):
                    (a.addm if c_ > 0 else a.subm)(0x58, src); (a.subm if c_ > 0 else a.addm)(0x5A, src + 2)
        a.stm(0x58, 0x5B, ireg=2)
    a.label("Pe")
    if stop == "Pe": a.jmp("B")
    a.ld(0x79, VREC >> 8)

    def call(va, vb, entry):
        a.ld0(0x39, 4 * va); a.ldm(0x18, 0x1B, ireg=1, bank1=False)
        a.ld0(0x39, 4 * vb); a.ldm(0x1C, 0x1F, ireg=1, bank1=False)
        a.cal(entry)

    for j, f in enumerate(bfaces):
        a.bit_i(0x64 + (j >> 3), 1 << (j & 7)); a.jmp(f"bf{j}", cc="NZ")
        for va, vb in fedges[f]: call(va, vb, G["edge"])
        a.label(f"bf{j}")
    a.label("Pl")
    if stop == "Pl": a.jmp("B")
    a.label("LL")
    a.movrr0(0x39, LPL); a.movrr(0x79, LPH)
    a.ldm(0x17, 0x17, ireg=1, bank1=False)
    a.movrr(LPL, 0x39); a.movrr0(LPH, 0x79)
    a.movrr(0x57, 0x17); a.sb(0x57, 0xFF); a.jmp("LD", cc="NZ", neg=True)
    a.ld0(0x38, 0); a.ld(0x78, ETA >> 8); a.ld_ro(0x58, 0x17); a.ld(0x78, ETB >> 8); a.ld_ro(0x59, 0x17)
    a.ld(0x79, VREC >> 8)
    a.movrr0(0x39, 0x58); a.ldm(0x18, 0x1B, ireg=1, bank1=False)
    a.movrr0(0x39, 0x59); a.ldm(0x1C, 0x1F, ireg=1, bank1=False)
    a.cal("line"); a.jmp("LL")
    a.label("LD")
    a.label("Pf")
    if stop == "Pf": a.jmp("B")
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        for b in range(4 * half, 4 * half + 4):
            pg = (BUF + b) * 256
            a.ldw(0, pg + 1); a.ldw(2, pg); a.ldw(1, pg + OVL)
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
    a.sb(FC, 1); a.jmp("A", cc="NZ")
    a.ld(PPL, PLAN & 0xFF); a.ld0(PPH, PLAN >> 8); a.ld(FC, NF)
    a.jmp("A")
    emit_line(a)
    return a, g


def build(first=0, loop=True, name="rom-rid", stop=None):
    raw, ab, unit, N, black, edges, bfaces, fedges = SOL
    a, g = build_code(first, loop, stop)
    code, gcode = a.assemble(), g.assemble()
    assert CODE + len(code) <= 0x9FD0, len(code)
    rowt = bytes(BUF + (r >> 3) for r in range(256))
    for w in S.WALKERS:
        rowt += bytes(g.labels[f"{w}{r & 7}"] & 0xFF for r in range(256)) + bytes(g.labels[f"{w}{r & 7}"] >> 8 for r in range(256))
    bitt = bytes(S.BIT[r & 7] for r in range(256))
    sint = bytes(SINB)
    eta = bytes(4 * va for va, vb, w, k in edges).ljust(256, b"\0")
    etb = bytes(4 * vb for va, vb, w, k in edges).ljust(256, b"\0")
    plan = bytes(x for vi, ang, mir in PLAN_D for x in (vi, ang, int(mir)))
    assert PLAN + len(plan) <= VIEWS
    recs, vlo, vhi, adr = b"", [], [], VIEWS
    for comps, bits, lines in VIEWS_D:
        r = bytes(comps) + bytes(bits) + bytes(lines) + b"\xff"
        vlo.append(adr & 0xFF); vhi.append(adr >> 8); recs += r; adr += len(r)
    assert adr <= 0x4000, hex(adr)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (EDGE, gcode), (QE, qtab(32)), (QF, qtab(16)), (ROWT, rowt),
                        (BITT, bitt), (SINT, sint), (VLO, bytes(vlo).ljust(256, b"\0")),
                        (VHI, bytes(vhi).ljust(256, b"\0")), (ETA, eta), (ETB, etb), (PLAN, plan), (VIEWS, recs)])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code) + len(gcode), adr - VIEWS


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
    open(sc, "w").write(f"wait 2500\npress AC\nscale 3\nwait 300\nrecord {rec} 10\nwait {seconds * 1000}\nrecord off\n")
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
