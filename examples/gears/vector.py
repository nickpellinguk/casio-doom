#!/usr/bin/env python3
"""Gears, the vector player: tween.py's model on the NM-320, view turning while LEFT / RIGHT are held.

RAM (2K): FB, the screen, column-major (column x at FB + 8x, band b at + b, LCD bytes); TB, the fill
buffer (TW columns of toggles, the same layout); PTS, the working points (per gear x1, y1, x2, y2 of
n each and x0, y0 of n/4) then the back offsets (ox, oy per gear).

ROM: per key pair (k, k+1) the PTS bytes interleaved with their differences (a, b - a); TJ, 9 pages
of (d * j) / 8 for a signed byte d; PX, a page of in-byte prefix XORs (and at PXI, the same inverted,
for a column whose rows above have left the fill on); row and column tables; the gear order per view.

A frame: clear FB; per gear, far to near, fill its back outline (OR), front outline (clear), front
bore (OR), back bore (clear), then draw the front outline and bore; then FB to the LCD.
A fill: walk the polygon, toggling in TB per column crossed (a running remainder steps y without
dividing), then per column a prefix XOR of the toggles through PX/PXI, merged into FB.
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
from asm import Asm, CMD, DAT
import extrom as X
import tween as T

HOOK, CODE = 0x7138, 0x1800
FB, TB = 0x4000, 0x4300
TW = T.TW
NS = T.SUB * (T.NK - 1) + 1                     # view positions
NG = [80, 40, 40]                               # ring points per gear
GSIZE = [4 * n + n // 2 for n in NG]
PTS = TB + 8 * TW
GBASE = [PTS, PTS + GSIZE[0], PTS + GSIZE[0] + GSIZE[1]]
OFF = PTS + sum(GSIZE)
NPTS = OFF + 6 - PTS                            # 726
assert OFF + 6 <= 0x4780, hex(OFF)              # the stack sits above
PXP, PXIP, TJP, QP, RP, ORDP, KPP = 0x02, 0x12, 0x03, 0x0C, 0x0D, 0x0E, 0x11
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]
# bank 0 state
S, TT, SH0, PREVS, GREG, CMAX, OUTER = 0x20, 0x21, 0x22, 0x25, 0x26, 0x27, 0x28
AX, AY, BX, BY, CNT, IDX, IDXN, PH = range(0x00, 0x08)
NREG, FX0, FY0, OX, OY, CMIN = 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F

_n = [0]
def L(s): _n[0] += 1; return f"{s}{_n[0]}"


def mov00(a, dst, src): a.movrr(0x5C, src); a.movrr0(dst, 0x5C)


# ---------------------------------------------------------------- tables
def tables():
    t = {}
    px = bytearray(256)
    for v in range(256):
        acc, out = 0, 0
        for w in range(8):
            acc ^= 1 if v & BIT[w] else 0
            if acc: out |= BIT[w]
        px[v] = out
    t[PXP] = bytes(px); t[PXIP] = bytes(x ^ 0xFF for x in px)
    for j in range(T.SUB + 1): t[TJP + j] = bytes(T.tj(d, j) & 255 for d in range(256))
    q = bytearray(256)
    for co in range(TW): q[co], q[64 + co] = (TB + 8 * co) & 255, (TB + 8 * co) >> 8
    for r in range(64): q[128 + r], q[192 + r] = r >> 3, BIT[r & 7]
    t[QP] = bytes(q)
    r = bytearray(256)
    for x in range(96): r[x], r[128 + x] = (FB + 8 * x) & 255, (FB + 8 * x) >> 8
    t[RP] = bytes(r)
    K = T.Keys()
    for i in range(3): t[ORDP + i] = bytes(K.at(s)[1][i] for s in range(NS)) + bytes(256 - NS)
    return t, K


def key_bytes(K, k):
    """The PTS image of key k: per gear x1 y1 x2 y2 x0 y0, then the offsets."""
    out = bytearray()
    for g in range(3):
        for key in ("x1", "y1", "x2", "y2", "x0", "y0"): out += bytes(int(v) for v in K.keys[k][g][key])
    for g in range(3): out += bytes(int(v) & 255 for v in K.keys[k][g]["off"])
    assert len(out) == NPTS
    return bytes(out)


def pts_bytes(pts):
    """The PTS image of tween.Keys.at(s)[0]."""
    out = bytearray()
    for g in range(3):
        for key in ("x1", "y1", "x2", "y2", "x0", "y0"): out += bytes(pts[g][key])
    for g in range(3): out += bytes(v & 255 for v in pts[g]["off"])
    return bytes(out)


# ---------------------------------------------------------------- routines
def emit_tween(a):
    """TWEEN: PTS from the key pair around S (k = S / 8, j = S % 8; the last view is pair 9, j = 8)."""
    a.label("TWEEN")
    a.movrr(0x40, S); a.an(0x40, 0xF8); a.rod(0x40); a.rod(0x40); a.rod(0x40)    # k
    a.movrr(0x41, S); a.an(0x41, 0x07)                                            # j
    a.movrr(0x42, 0x5D) if False else None
    a.movrr0(0x10, 0x40); a.movrr(0x42, 0x10); a.sb(0x42, T.NK - 1); a.jmp("tw1", cc="NZ")
    a.ld(0x40, T.NK - 2); a.ld(0x41, T.SUB)
    a.label("tw1")
    a.movrr0(0x10, 0x40)
    a.ldw(1, KPP << 8); a.ld_ro(0x42, 0x10, 1); a.ldw(1, (KPP << 8) + 16); a.ld_ro(0x43, 0x10, 1)
    a.movrr0(0x38, 0x42); a.movrr0(0x11, 0x43); a.movrr(0x78, 0x11)              # I0: the pair
    a.ldw(1, TJP << 8); a.movrr0(0x11, 0x41); a.addrr(0x79, 0x11)                 # I1: TJ page j
    a.ldw(2, PTS - 1)
    a.ld0(OUTER, 6)
    a.label("tw_o"); a.ld(0x44, NPTS // 6)
    a.label("tw_i"); a.ldm(0x10, 0x11, ireg=0, bank1=False)
    a.ld_ro(0x45, 0x11, 1); a.addrr(0x45, 0x10); a.st_inc(0x45, 2)
    a.sb(0x44, 1); a.jmp("tw_i", cc="NZ")
    a.movrr(0x46, OUTER); a.sb(0x46, 1); a.movrr0(OUTER, 0x46); a.jmp("tw_o", cc="NZ")
    a.rtn()


def emit_edge(a):
    """EDGE: toggles for the edge (AX, AY)-(BX, BY) (x in 1/2 px, y in 1/4 px) in TB, columns from CMIN.
    Keeps BX, BY, CNT..PH, NREG..CMIN, I1, I2."""
    X0, Y0, X1, Y1, NEG, ADY, DXR, CO, STEP2 = 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10
    CEND = 0x16
    Y, REM = 0x48, 0x49
    a.label("EDGE")
    a.movrr(0x42, BX); a.subrr(0x42, AX); a.jmp("e_ret", cc="NZ", neg=True)
    a.jmp("e_sw", cc="C")
    mov00(a, X0, AX); mov00(a, Y0, AY); mov00(a, X1, BX); mov00(a, Y1, BY); a.jmp("e_go")
    a.label("e_sw"); mov00(a, X0, BX); mov00(a, Y0, BY); mov00(a, X1, AX); mov00(a, Y1, AY)
    a.label("e_go")
    a.movrr(0x43, X1); a.subrr(0x43, X0); a.movrr0(DXR, 0x43)                     # dx
    a.ld0(NEG, 0)
    a.movrr(0x44, Y1); a.subrr(0x44, Y0); a.jmp("e_dp", cc="C", neg=True)
    a.ld0(NEG, 1); a.movrr(0x44, Y0); a.subrr(0x44, Y1)
    a.label("e_dp"); a.movrr0(ADY, 0x44); a.addrr(0x44, ADY); a.movrr0(STEP2, 0x44)   # |dy|, 2|dy|
    a.movrr(0x45, X0); a.an(0x45, 0xFE); a.rod(0x45)                              # c
    a.movrr(0x46, X1); a.an(0x46, 0xFE); a.rod(0x46); a.movrr0(CEND, 0x46)       # cend
    a.movrr(0x47, X0); a.an(0x47, 0xFE); a.rod(0x47)
    a.subrr(0x47, CEND); a.jmp("e_ret", cc="NZ", neg=True)                        # no column centre crossed
    a.movrr0(0x11, 0x45); a.movrr(0x47, 0x11); a.subrr(0x47, CMIN); a.movrr0(CO, 0x47)
    mov00(a, 0x17, Y0); a.movrr(Y, 0x17); a.ld(REM, 0)
    a.movrr(0x47, X0); a.an(0x47, 1); a.jmp("e_col", cc="NZ")                     # x0 odd: the first centre is x0
    emit_step(a, ADY, "e_s1")
    a.label("e_col")
    # row = (y + 1) >> 2 (none for 64): toggle TB[co * 8 + row >> 3] ^= BIT[row & 7]
    a.movrr0(0x11, Y); a.movrr(0x4A, 0x11); a.sb(0x4A, 0xFF); a.jmp("e_nx", cc="NZ", neg=True)
    a.an(0x4A, 0xFC); a.rod(0x4A); a.rod(0x4A)
    a.movrr0(0x11, 0x4A); a.movrr(0x4B, 0x11); a.sb(0x4B, 64); a.jmp("e_nx", cc="NZ", neg=True)
    a.ldw(0, (QP << 8) + 128); a.ld_ro(0x4B, 0x11, 0)
    a.ldw(0, (QP << 8) + 192); a.ld_ro(0x4C, 0x11, 0)
    a.ldw(0, QP << 8); a.ld_ro(0x4D, CO, 0)
    a.ldw(0, (QP << 8) + 64); a.ld_ro(0x4E, CO, 0)
    a.movrr0(0x12, 0x4B); a.orrr(0x4D, 0x12)
    a.movrr0(0x38, 0x4D); a.movrr0(0x13, 0x4E); a.movrr(0x78, 0x13)
    a.ld_io(0x14, 0, 0); a.movrr(0x4F, 0x14); a.movrr0(0x15, 0x4C); a.xorrr(0x4F, 0x15)
    a.movrr0(0x14, 0x4F); a.st_io(0x14, 0, 0)
    a.label("e_nx")
    a.sb(0x45, 0xFF)                                                              # c + 1
    a.movrr0(0x11, 0x45); a.movrr(0x4B, 0x11); a.subrr(0x4B, CEND); a.jmp("e_ret", cc="NZ", neg=True)
    a.ad(CO, 1)
    emit_step(a, STEP2, "e_s2")
    a.jmp("e_col")
    a.label("e_ret"); a.rtn()


def emit_step(a, stepreg, tag):
    """y + (step * sign) / dx, as a running remainder in [0, dx): Y, REM (bank 1), NEG, DXR (bank 0)."""
    Y, REM, NEG, DXR = 0x48, 0x49, 0x0C, 0x0E
    a.movrr(0x4B, NEG); a.sb(0x4B, 0); a.jmp(tag + "n", cc="NZ")
    a.addrr(REM, stepreg)
    a.label(tag + "p"); a.movrr0(0x17, REM); a.movrr(0x4B, 0x17); a.subrr(0x4B, DXR)
    a.jmp(tag + "x", cc="C")
    a.movrr0(0x17, 0x4B); a.movrr(REM, 0x17); a.sb(Y, 0xFF); a.jmp(tag + "p")
    a.label(tag + "n"); a.movrr0(0x17, REM); a.movrr(0x4B, 0x17); a.subrr(0x4B, stepreg)
    a.jmp(tag + "m", cc="C", neg=True)
    a.addrr(REM, DXR); a.sb(Y, 1); a.jmp(tag + "n")
    a.label(tag + "m"); a.movrr0(0x17, 0x4B); a.movrr(REM, 0x17)
    a.label(tag + "x")


def emit_line(a):
    """LINE: (AX >> 1, AY >> 2) to (BX >> 1, BY >> 2) into FB, Bresenham, both ends.
    Keeps BX, BY, CNT..PH, NREG..CMIN, I1, I2."""
    X1, Y1, DX, DY, SX, SY = 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D
    XC, YC, ERR = 0x52, 0x53, 0x54
    a.label("LINE")
    for dst, src, m, n in ((XC, AX, 0xFE, 1), (YC, AY, 0xFC, 2), (0x40, BX, 0xFE, 1), (0x41, BY, 0xFC, 2)):
        a.movrr(dst, src); a.an(dst, m)
        for _ in range(n): a.rod(dst)
    a.movrr0(X1, 0x40); a.movrr0(Y1, 0x41)
    for d, s1, c1, sreg, tag in ((DX, XC, X1, SX, "lx"), (DY, YC, Y1, SY, "ly")):
        a.movrr0(0x11, s1); a.movrr(0x42, c1); a.subrr(0x42, 0x11)                # c1 - c0
        a.ld0(sreg, 1); a.jmp(tag, cc="C", neg=True)
        a.ld0(sreg, 0xFF); a.movrr(0x42, 0x11); a.subrr(0x42, c1)
        a.label(tag); a.movrr0(d, 0x42)
    a.movrr(ERR, DX); a.subrr(ERR, DY)
    a.label("l_px")
    a.movrr0(0x12, XC); a.movrr0(0x13, YC)
    a.ldw(0, RP << 8); a.ld_ro(0x43, 0x12, 0); a.ldw(0, (RP << 8) + 128); a.ld_ro(0x44, 0x12, 0)
    a.ldw(0, (QP << 8) + 128); a.ld_ro(0x45, 0x13, 0); a.ldw(0, (QP << 8) + 192); a.ld_ro(0x46, 0x13, 0)
    a.movrr0(0x14, 0x45); a.orrr(0x43, 0x14)
    a.movrr0(0x38, 0x43); a.movrr0(0x14, 0x44); a.movrr(0x78, 0x14)
    a.ld_io(0x15, 0, 0); a.movrr(0x47, 0x15); a.movrr0(0x16, 0x46); a.orrr(0x47, 0x16)
    a.movrr0(0x15, 0x47); a.st_io(0x15, 0, 0)
    a.movrr(0x47, 0x12); a.subrr(0x47, X1); a.jmp("l_go", cc="NZ")
    a.movrr(0x47, 0x13); a.subrr(0x47, Y1); a.jmp("l_ret", cc="NZ", neg=True)
    a.label("l_go")
    a.movrr0(0x10, ERR); a.movrr(0x55, 0x10); a.addrr(0x55, 0x10); a.movrr0(0x11, 0x55)   # e2
    a.movrr(0x56, 0x11); a.addrr(0x56, DY); a.an(0x56, 0x80); a.jmp("l_c2", cc="NZ")   # e2 + dy < 0: no x step
    a.subrr(ERR, DY); a.addrr(XC, SX)
    a.label("l_c2")
    a.movrr(0x57, DX); a.subrr(0x57, 0x11); a.an(0x57, 0x80); a.jmp("l_px", cc="NZ")  # dx - e2 < 0: no y step
    a.addrr(ERR, DX); a.addrr(YC, SY); a.jmp("l_px")
    a.label("l_ret"); a.rtn()


def emit_scan(a, mode):
    """SCANOR / SCANCLR: columns CMIN .. CMAX - 1: TB column (zeroed after) prefix-XORed, merged into FB."""
    lab = "SCAN" + mode
    a.label(lab)
    a.movrr(0x5F, CMAX); a.subrr(0x5F, CMIN); a.jmp(lab + "r", cc="NZ", neg=True)
    a.jmp(lab + "r", cc="C")
    a.ldw(0, TB)
    a.ldw(2, RP << 8); a.ld_ro(0x40, CMIN, 2); a.ldw(2, (RP << 8) + 128); a.ld_ro(0x41, CMIN, 2)
    a.movrr0(0x39, 0x40); a.movrr0(0x11, 0x41); a.movrr(0x79, 0x11)
    a.ldw(2, PXP << 8)
    for r in range(0x10, 0x18): a.ld0(r, 0)
    a.label(lab + "c")
    a.ldm_io(0x00, 0x07, 0, 0); a.stm_io(0x10, 0x17, 0, 0); a.adw(0, 8)
    a.ldm_io(0x08, 0x0F, 1, 0)
    a.ld(0x7A, PXP)
    for b in range(8):
        a.ld_ro(0x40 + b, b, 2)
        if b < 7:
            a.movrr0(0x18, 0x40 + b); a.an0(0x18, 0x10); a.ld(0x7A, PXP); a.orrr(0x7A, 0x18)
    if mode == "OR": a.orm0(0x08, 0x40)
    else: a.invm(0x40, 0x47); a.andm0(0x08, 0x40)
    a.stm_io(0x08, 0x0F, 1, 0); a.adw(1, 8)
    a.sb(0x5F, 1); a.jmp(lab + "c", cc="NZ")
    a.label(lab + "r"); a.rtn()


def emit_minmax(a, g, ring_off, n, tag):
    """CMIN / CMAX (bank 0) = (min x + OX) >> 1, (max x + OX) >> 1 over the n bytes at GBASE[g] + ring_off."""
    a.ldw(0, GBASE[g] + ring_off)
    a.ldm(0x40, 0x40, ireg=0); a.movrr0(0x14, 0x40); a.movrr0(0x15, 0x40)
    a.ld(0x42, n - 1)
    a.label(tag)
    a.ldm(0x40, 0x40, ireg=0); a.movrr0(0x16, 0x40)
    a.movrr(0x41, 0x16); a.subrr(0x41, 0x14); a.jmp(tag + "a", cc="C", neg=True); a.movrr0(0x14, 0x40)
    a.label(tag + "a")
    a.movrr(0x41, 0x15); a.subrr(0x41, 0x16); a.jmp(tag + "b", cc="C", neg=True); a.movrr0(0x15, 0x40)
    a.label(tag + "b"); a.sb(0x42, 1); a.jmp(tag, cc="NZ")
    for src, dst in ((0x14, CMIN), (0x15, CMAX)):
        a.movrr(0x43, src); a.addrr(0x43, OX); a.an(0x43, 0xFE); a.rod(0x43); a.movrr0(dst, 0x43)


def emit_walk(a, g, kind, handler, tag):
    """Walk gear g's polygon (kind "prof": the tooth outline at the gear's shift; "bore"), calling
    handler for each edge (AX, AY)-(BX, BY), the closing edge last. Points get (OX, OY) added."""
    n = NG[g]; base = GBASE[g]
    if kind == "prof":
        a.ldw(1, base); a.ldw(2, base + 2 * n)
        a.ld(0x50, n); a.subrr(0x50, SH0 + g)                                     # idx = n - shift
        a.movrr0(IDX, 0x50); a.sb(0x50, n); a.jmp(tag + "i", cc="NZ"); a.ld0(IDX, 0)
        a.label(tag + "i")
        a.movrr(0x50, IDX); a.ad(IDX, 0) if False else None
        a.ld(0x50, n); a.addrr(0x50, IDX); a.movrr0(IDXN, 0x50)
        a.ld0(PH, 0); a.ld0(NREG, n); a.ld0(CNT, n - 1)
    else:
        a.ldw(1, base + 4 * n)
        a.ld0(IDX, 0); a.ld0(IDXN, n // 4); a.ld0(NREG, n // 4); a.ld0(CNT, n // 4 - 1)

    def fetch():
        if kind == "prof":
            r2 = L(tag + "r"); done = L(tag + "f")
            a.movrr(0x5A, PH); a.sb(0x5A, 1); a.sb(0x5A, 2); a.jmp(r2, cc="C")
            a.ld_ro(0x50, IDX, 1); a.ld_ro(0x51, IDXN, 1); a.jmp(done)
            a.label(r2); a.ld_ro(0x50, IDX, 2); a.ld_ro(0x51, IDXN, 2)
            a.label(done)
        else:
            a.ld_ro(0x50, IDX, 1); a.ld_ro(0x51, IDXN, 1)
        a.addrr(0x50, OX); a.addrr(0x51, OY); a.movrr0(BX, 0x50); a.movrr0(BY, 0x51)

    def advance():
        a.ad(IDX, 1); a.ad(IDXN, 1)
        if kind == "prof":
            w = L(tag + "w")
            a.movrr(0x5A, IDX); a.subrr(0x5A, NREG); a.jmp(w, cc="NZ")
            a.ld0(IDX, 0); a.ld0(IDXN, n)
            a.label(w); a.ad(PH, 1); a.an0(PH, 3)

    fetch(); mov00(a, FX0, BX); mov00(a, FY0, BY)
    a.label(tag + "l")
    mov00(a, AX, BX); mov00(a, AY, BY)
    advance(); fetch(); a.cal(handler)
    a.movrr(0x5B, CNT); a.sb(0x5B, 1); a.movrr0(CNT, 0x5B); a.jmp(tag + "l", cc="NZ")
    mov00(a, AX, BX); mov00(a, AY, BY); mov00(a, BX, FX0); mov00(a, BY, FY0); a.cal(handler)


def emit_gear(a, g):
    """G<g>: paint gear g."""
    n = NG[g]
    a.label(f"G{g}")
    a.ldw(0, OFF + 2 * g); a.ld_io(0x10, 0, 0); a.ld_io(0x11, 0, 1)
    for step, (kind, off, mode) in enumerate((("prof", True, "OR"), ("prof", False, "CLR"),
                                               ("bore", False, "OR"), ("bore", True, "CLR"))):
        tag = f"g{g}s{step}"
        if off: mov00(a, OX, 0x10); mov00(a, OY, 0x11)
        else: a.ld0(OX, 0); a.ld0(OY, 0)
        emit_minmax(a, g, 2 * n if kind == "prof" else 4 * n, n if kind == "prof" else n // 4, tag + "m")
        emit_walk(a, g, kind, "EDGE", tag + "e")
        a.cal("SCAN" + mode)
        a.ldw(0, OFF + 2 * g); a.ld_io(0x10, 0, 0); a.ld_io(0x11, 0, 1)
    a.ld0(OX, 0); a.ld0(OY, 0)
    emit_walk(a, g, "prof", "LINE", f"g{g}lp")
    emit_walk(a, g, "bore", "LINE", f"g{g}lb")
    a.rtn()


def emit_lcd(a):
    """LCD: the column-major FB to the screen, band by band (as sectors/native.py)."""
    a.label("LCD")
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld0(0x19, 4 * half)
        a.label(f"lb{half}")
        a.ldw(0, FB); mov00(a, 0x18, 0x19); a.ld(0x66, 3)
        a.label(f"lc{half}"); a.ld(0x67, 4)
        a.label(f"lg{half}")
        for i in range(8): a.ld_ro(0x48 + i, 0x18); a.ad(0x18, 8)
        a.stlem(0x48, 0x4F, DAT); a.sb(0x67, 1); a.jmp(f"lg{half}", cc="NZ")
        a.sb(0x78, 0xFF); a.sb(0x66, 1); a.jmp(f"lc{half}", cc="NZ")
        a.ad(0x19, 1); a.movrr(0x6F, 0x19); a.sb(0x6F, 4 * half + 4); a.jmp(f"lb{half}", cc="NZ")
    a.rtn()


def emit_main(a, stop_after, s0):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldw(2, TB - 1); a.ld(0x45, TW)                                              # TB starts clear
    for r in range(8): a.ld(0x48 + r, 0)
    a.label("m_tb"); a.stm(0x48, 0x4F, ireg=2); a.sb(0x45, 1); a.jmp("m_tb", cc="NZ")
    a.ld0(S, s0); a.ld0(TT, 0); a.ld0(PREVS, 0xFF); a.ld0(SH0, 0); a.ld0(SH0 + 1, 0); a.ld0(SH0 + 2, 0)
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.label("loop")
    # keys: LEFT / RIGHT held turn the view a step a frame
    a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x10, 0x45)
    a.movrr(0x46, 0x10); a.an(0x46, 0x08); a.jmp("k_r", cc="NZ", neg=True)
    a.movrr(0x47, S); a.sb(0x47, 0); a.jmp("k_r", cc="NZ", neg=True); a.sb(0x47, 1); a.movrr0(S, 0x47)
    a.label("k_r")
    a.movrr(0x46, 0x10); a.an(0x46, 0x10); a.jmp("k_x", cc="NZ", neg=True)
    a.movrr(0x47, S); a.sb(0x47, NS - 1); a.jmp("k_x", cc="NZ", neg=True); a.ad(S, 1)
    a.label("k_x")
    a.movrr(0x47, S); a.subrr(0x47, PREVS); a.jmp("m_nt", cc="NZ", neg=True)
    a.cal("TWEEN"); mov00(a, PREVS, S)
    a.label("m_nt")
    a.ldw(2, FB - 1); a.ld(0x45, 96)
    for r in range(8): a.ld(0x48 + r, 0)
    a.label("m_cl"); a.stm(0x48, 0x4F, ireg=2); a.sb(0x45, 1); a.jmp("m_cl", cc="NZ")
    for i in range(3):
        a.ldw(0, (ORDP + i) << 8); a.ld_ro(0x40, S, 0); a.movrr0(GREG, 0x40)
        d1, d2, dx = L("o"), L("o"), L("o")
        a.movrr(0x41, GREG); a.sb(0x41, 0); a.jmp(d1, cc="NZ"); a.cal("G0"); a.jmp(dx)
        a.label(d1); a.sb(0x41, 1); a.jmp(d2, cc="NZ"); a.cal("G1"); a.jmp(dx)
        a.label(d2); a.cal("G2")
        a.label(dx)
    a.cal("LCD")
    a.label("A")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.ad(TT, 1)
    a.ad(SH0, 1); a.movrr(0x47, SH0); a.sb(0x47, NG[0]); a.jmp("m_s1", cc="NZ"); a.ld0(SH0, 0)
    a.label("m_s1")
    for g in (1, 2):
        lab = L("m_s")
        a.movrr(0x47, SH0 + g); a.sb(0x47, 0); a.jmp(lab, cc="NZ"); a.ld0(SH0 + g, NG[g])
        a.label(lab); a.movrr(0x47, SH0 + g); a.sb(0x47, 1); a.movrr0(SH0 + g, 0x47)
    a.label("B")
    a.jmp("loop")
    a.label("halt"); a.jmp("halt")


def build(stop_after=None, s0=NS // 2, name="rom-gears-vector"):
    t, K = tables()
    a = Asm(CODE)
    emit_main(a, stop_after, s0)
    emit_tween(a); emit_edge(a); emit_line(a); emit_scan(a, "OR"); emit_scan(a, "CLR")
    for g in range(3): emit_gear(a, g)
    emit_lcd(a)
    code = a.assemble()
    pairs = []
    for k in range(T.NK - 1):
        A, B = key_bytes(K, k), key_bytes(K, k + 1)
        pairs.append(bytes(v for i in range(NPTS) for v in (A[i], (B[i] - A[i]) & 255)))
    free = [[CODE + len(code), 0x4000]] + [list(r) for r in X.high_free()]
    addr = []
    for p in pairs:
        r = next(r for r in free if r[1] - r[0] >= len(p)); addr.append(r[0]); r[0] += len(p)
    kp = bytearray(256)
    for k, ad in enumerate(addr): kp[k], kp[16 + k] = ad & 255, ad >> 8
    t[KPP] = bytes(kp)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, fn), "wb").write(open(os.path.join(ROOT, "rom", fn), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in X.KEEP): rom1[o] = 0xFF
    X.place(rom1, [(CODE, code)] + [(p << 8, d) for p, d in t.items()] + list(zip(addr, pairs)))
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    left = sum(r[1] - r[0] for r in free)
    return a.labels, dst, len(code), K, left


def read_pgm(path):
    d = open(path, "rb").read(); parts = d.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    return (np.frombuffer(parts[3], np.uint8)[:w * h].reshape(h, w) < 128)[:64, :96]


def run(nframes, keys="", s0=NS // 2, ram=None):
    labels, dst, cs, K, left = build(stop_after=nframes, s0=s0)
    shot = os.path.join(ROOT, "out", "gearsv.pgm")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_REGS=f"{S:x},{TT:x}", BENCH_RAM2K="1")
    if ram: env["BENCH_RAM"] = ram
    sc = os.path.join(ROOT, "out", "gearsv.txt")
    open(sc, "w").write(f"wait 2500\n{keys}wait {3000 + nframes * 600}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    rd, rm = {}, None
    for l in out.splitlines():
        if l.startswith("REGS "):
            for tok in l.split()[1:]:
                k, v = tok.split("="); rd[int(k, 16)] = int(v, 16)
        if l.startswith("RAM "): rm = bytes(int(v, 16) for v in l.split()[1:])
    return cyc, read_pgm(shot), rd, rm, (cs, left), K, out


if __name__ == "__main__":
    ok = True
    for n, keys, s0 in ((0, "", NS // 2), (1, "", NS // 2), (3, "", 0), (2, "", NS - 1), (5, "", 13)):
        cyc, got, rd, rm, sizes, K, err = run(n, keys, s0)
        if S not in rd: print(err[-1500:]); sys.exit(1)
        s, t = rd[S], rd[TT]
        want = T.frame(K, s, t)
        diff = int((got != want).sum()); ok &= diff == 0
        print(f"after {n} frames: view {s} time {t}: pixel diffs {diff}   {cyc} cycles"
              + (f" = {910000 / cyc:.2f} fps" if cyc and cyc > 0 else ""), flush=True)
    print(f"code {sizes[0]} bytes, ROM left {sizes[1]}; all exact: {ok}")
