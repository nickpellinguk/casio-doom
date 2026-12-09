#!/usr/bin/env python3
"""The clipping line drawer's cells on the NM-320 (the walk of clipline.py).

The frame buffer: band b at page FB/256 + b, column c at offset c + 8, as in lines.py, but
row k of a band is now bit $80 >> k, top first. The LCD wants rows 3, 2, 1, 0, 7, 6, 5, 4
(low nibble first), so the copy to the LCD swaps nibbles (one SWPM per 8 bytes, about 3.5K
cycles a frame). In return a row step is one shift, and the band edge is its carry.

Every line is walked from its first visible pixel in direction (su, sv): su along the major
axis, sv along the minor. There are eight cell sets, (x- or y-major) x (su) x (sv), each one
pixel wide in its own direction, so the cells no longer carry a (column, row) grid.

x-major: the row is a mask register M, so a cell is per column j of the 8-byte block
(bank 0 $00-$07) only:

    G_j:  OR   R_j, M           the pixel
          SB   ERR, AMIN        (or ADD ERR, -AMIN for sv = down: see below)
          JMP  C -> H_{j+su}    a minor step next
          (falls through to G_{j+su})
    H_j:  ROD M / BIU M         the step: down a right shift, up a left shift
          CAL  C, band          the mask fell off the byte: next band
          OR   R_j, M
          ADD  ERR, DIFF        DIFF = AMAJ - AMIN; a carry means no step
          JMP  C -> G_{j+su}
          (falls through to H_{j+su})

ROD rotates through carry (there is no plain right shift), so going down H must be entered
with C = 0: the down G uses ADD ERR, -AMIN, whose carry is the inverse of SB's borrow, so
G reaches H on NC. BIU shifts in a 0 whatever C is. A horizontal line (AMIN = 0) takes
the up cells, which never step.

The chain for su = +1 is G_0 .. G_7 and then the block stub; for su = -1 it is G_7 .. G_0.
Blocks are aligned to the line's last pixel, so the block stub's count is the only end test.
The band stub ends the line's drawing when the band leaves the screen: M = 0 (the cells
then draw nothing), and the line stops at its current block's end.

y-major: the column is the register the AS port points at (bank 1 $40-$47, AS = 2 j), and
the 8 bank-0 registers $00-$07 hold BIT[0..7], so a cell is per row k only:

    G_k:  OR   @AS, B_k
          SB   ERR, AMIN
          JMP  C -> H_{k+su}
    H_k:  SB   ASV, -2 sv       the column step
          PST  AS, ASV
    H_k': OR   @AS, B_k
          ADD  ERR, DIFF
          JMP  C -> G_{k+su}

At each band edge the stub re-centres the block on the line's column (j = 0 going right,
j = 7 going left), so within a band the column never leaves the block. The stub also ends
the line when the column has gone off screen; pixels drawn in the meantime land in the
8 guard columns each side. The band count ends the line, the rows past its end masked off.
"""
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from asm import Asm, _byte1_reg1, _byte2_reg2, _byte1_for_reg
import clipline as CL

FB = 0x4000
W = 96
BIT = [0x80 >> k for k in range(8)]           # row k of a band, top first (the LCD copy swaps nibbles)

# bank 0
AMIN, DIFF, NAMIN, T0 = 0x11, 0x12, 0x13, 0x16
# bank 1
ERR, CNT, BC, M, T1 = 0x68, 0x69, 0x6B, 0x6C, 0x6D
ASV = 0x14                                       # bank 0, y-major: 2 j, the AS port's value
LIMLO = 0x6A                                     # bank 1, y-major: the end band's LIM entry (low byte)
BLK = 0x40                                       # y-major block, bank 1 $40-$47


def or0rr(a, dst, src):                          # dst(bank 0) |= src(bank 1)  (Yreg OR)
    a.raw(0x0E, _byte1_reg1(dst, False), _byte2_reg2(src))


def or_as(a, src):                               # @AS(bank 1 $40 + AS/2) |= src(bank 0)
    a.raw(0x06, _byte1_reg1(src, False), 0x10)


def pst_as(a, reg):                              # AS <- reg
    op = 0xC6 if reg >= 0x40 else 0xCE
    a.raw(op, _byte1_for_reg(op, reg) & 0x7F)


def xname(su, sv): return "x" + ("r" if su > 0 else "l") + ("d" if sv > 0 else "u")
def yname(su, sv): return "y" + ("d" if su > 0 else "u") + ("r" if sv > 0 else "l")


def emit_x(a, su, sv):
    n = xname(su, sv)
    js = list(range(8)) if su > 0 else list(range(7, -1, -1))
    first = js[0]
    nxt = lambda j: f"{n}G{j + su}" if 0 <= j + su < 8 else f"{n}Gs"
    nxh = lambda j: f"{n}H{j + su}" if 0 <= j + su < 8 else f"{n}Hs"
    for j in js:
        a.label(f"{n}G{j}")
        or0rr(a, j, M)
        if sv > 0: a.addrr(ERR, NAMIN); a.jmp(nxh(j), cc="C", neg=True)
        else: a.subrr(ERR, AMIN); a.jmp(nxh(j), cc="C")
    a.label(f"{n}Gs"); x_block(a, su, f"{n}G{first}", False)
    for j in js:
        a.label(f"{n}H{j}")
        if sv > 0: a.rod(M)
        else: a.biu(M)
        a.cal("band_d" if sv > 0 else "band_u", cc="C")
        or0rr(a, j, M)
        a.addrr(ERR, DIFF); a.jmp(nxt(j), cc="C")
    a.label(f"{n}Hs"); x_block(a, su, f"{n}H{first}", sv > 0)


def x_block(a, su, back, clear):
    a.stmd(7, 0, ireg=0, bank1=False)                # I0 back to the block's base
    a.sb(CNT, 1); a.jmp("lret", cc="NZ", neg=True)
    if su > 0: a.adw(0, 8)
    else: a.sbw(0, 8)
    a.ldm(0, 7, ireg=0, bank1=False)
    if clear: a.clc()
    a.jmp(back)


def emit_y(a, su, sv):
    n = yname(su, sv)
    ks = list(range(8)) if su > 0 else list(range(7, -1, -1))
    first = ks[0]
    nxt = lambda k: f"{n}G{k + su}" if 0 <= k + su < 8 else f"{n}Gs"
    nxh = lambda k: f"{n}H{k + su}" if 0 <= k + su < 8 else f"{n}Hs"
    for k in ks:
        a.label(f"{n}G{k}")
        or_as(a, k); a.subrr(ERR, AMIN); a.jmp(nxh(k), cc="C")
    a.label(f"{n}Gs"); y_band(a, su, sv, f"{n}G{first}", False)
    for k in ks:
        a.label(f"{n}H{k}")
        a.ad(ASV, 2 * sv); pst_as(a, ASV)
        a.label(f"{n}H{k}b")
        or_as(a, k); a.addrr(ERR, DIFF); a.jmp(nxt(k), cc="C")
    a.label(f"{n}Hs"); y_band(a, su, sv, f"{n}H{first}b", True)


def y_band(a, su, sv, back, step):
    """At the band edge: end, or re-centre the block on the column and move a band.
    I1 points at the page of HALF (HALF[2 j] = j - 16) and LIM."""
    a.sb(CNT, 1); a.jmp("yfin", cc="NZ", neg=True)
    if step: a.ad(ASV, 2 * sv)                                    # the column after this step
    a.ld_ro(T1, ASV, ireg=1); a.addrr(T1, 0x38)                   # I0 lo + j - 16: the column
    a.sb(T1, W); a.jmp("yoff", cc="C", neg=True)                 # off either side ends the line
    a.sb(T1, -(W + 8) if sv > 0 else -(W + 1))                    # new I0 lo: base + 8
    a.stmd(BLK + 7, BLK, ireg=0, bank1=True)
    a.movrr0(0x38, T1); a.sb(0x78, -su & 0xFF)
    a.ldm(BLK, BLK + 7, ireg=0, bank1=True)
    a.ld0(ASV, 0 if sv > 0 else 14); pst_as(a, ASV)
    a.jmp(back)


def emit_common(a):
    a.label("lret"); a.rtn()
    for nm, p, m in (("band_d", 0xFF, 0x80), ("band_u", 0x01, 0x01)):
        a.label(nm)
        a.sb(BC, 1); a.jmp("xoff", cc="C")
        a.ld(M, m)
        a.stmd(7, 0, ireg=0, bank1=False); a.sb(0x78, p)
        a.ldm(0, 7, ireg=0, bank1=False)
        a.rtn()
    a.label("xoff"); a.ld(M, 0); a.ld(CNT, 1); a.ld(BC, 0); a.rtn()
    a.label("yoff"); a.stmd(BLK + 7, BLK, ireg=0, bank1=True); a.rtn()
    a.label("yfin")                                # walked & LIM | orig
    a.movrr0(0x39, LIMLO); a.ldm(0, 7, ireg=1, bank1=False)
    a.andm(BLK, 0, 8)
    a.sbw(0, 8); a.ldm(0, 7, ireg=0, bank1=False)
    a.orm(BLK, 0, 8)
    a.stmd(BLK + 7, BLK, ireg=0, bank1=True)
    a.rtn()


def build_engine(org):
    a = Asm(org)
    for su in (1, -1):
        for sv in (1, -1):
            emit_x(a, su, sv)
    for su in (1, -1):
        for sv in (1, -1):
            emit_y(a, su, sv)
    emit_common(a)
    return a


LIM_OFF = 0x20


def tables():
    """One page: HALF[2 j] = j - 16 (j = -1 .. 8, by AS value), BIT[0..7] at $18, and LIM at
    $20: per row r, 8 copies of the rows <= r (down) then >= r (up)."""
    page = bytearray(256)
    for j in range(-1, 9): page[(2 * j) & 0xFF] = (j - 16) & 0xFF
    page[0x18:0x20] = bytes(BIT)
    page[LIM_OFF:LIM_OFF + 64] = bytes(sum(BIT[:r + 1]) for r in range(8) for _ in range(8))
    page[LIM_OFF + 64:LIM_OFF + 128] = bytes(sum(BIT[r:]) for r in range(8) for _ in range(8))
    page[ROWBIT:ROWBIT + 64] = bytes(BIT[v & 7] for v in range(64))
    return bytes(page)


# ---------------------------------------------------------------- the setup

XA, YA, XB, YB = 0x18, 0x19, 0x1A, 0x1B          # bank 0: the end points (inputs), offset coordinates
CA, CB = 0x1C, 0x1D                               # bank 0: 0 promises that end is on screen (else: test it)
OX, OY = 80, 96                                   # screen (x, y) = (X - OX, Y - OY)
# setup registers, bank 1 (the cells' own are set last)
PA, QA, PB, QB, AMJ, AMN, U, V = range(0x60, 0x68)
LOM, HIM, LON, HIN, CNTP, YM, DN, TT = range(0x48, 0x50)
SUN, SVN, CC, K, H = 0x6E, 0x6F, 0x6A, 0x6B, 0x6C
R16, R16H, MB, MC = 0x40, 0x41, 0x42, 0x43        # multiply / divide
S0 = 0x0F                                        # bank 0 scratch


def or1(a, reg, imm): a._reg_imm(0x06, reg, imm)
def mov1(a, d, s): a.movrr0(S0, s); a.movrr(d, S0)
def sub1(a, d, s): a.movrr0(S0, s); a.subrr(d, S0)          # d -= s; C: borrow
def add1(a, d, s): a.movrr0(S0, s); a.addrr(d, S0)
def jneg(a, reg, lab): a.bit_i(reg, 0x80); a.jmp(lab, cc="NZ", neg=True)   # jump when reg < 0


def on_screen(a, p, q, off):
    """Jump to off unless LOM <= p <= HIM and LON <= q <= HIN."""
    for v, lo, hi in ((p, LOM, HIM), (q, LON, HIN)):
        mov1(a, TT, v); sub1(a, TT, lo); a.jmp(off, cc="C")
        mov1(a, TT, hi); sub1(a, TT, v); a.jmp(off, cc="C")


def emit_mul(a):
    """R16 = $08 * MB (8 x 8 bits, unsigned); MB is used up."""
    a.label("ls_mul")
    a.ld(R16, 0); a.ld(R16H, 0); a.ld0(0x09, 0); a.ld(MC, 8)
    a.label("ls_ml")
    a.biu(R16); a.rou(R16H); a.biu(MB); a.jmp("ls_mn", cc="C", neg=True)
    a.addm(R16, 0x08, 2)
    a.label("ls_mn"); a.sb(MC, 1); a.jmp("ls_ml", cc="NZ")
    a.rtn()


def emit_div(a):
    """R16 / $09 (R16H < $09): the quotient in R16, the remainder in R16H."""
    a.label("ls_div"); a.ld(MC, 8)
    a.label("ls_dl")
    a.biu(R16); a.rou(R16H); a.jmp("ls_ds", cc="C")
    a.tsbm(R16H, 0x09, 1); a.jmp("ls_dn", cc="C")
    a.label("ls_ds"); a.subrr(R16H, 0x09); or1(a, R16, 1)
    a.label("ls_dn"); a.sb(MC, 1); a.jmp("ls_dl", cc="NZ")
    a.rtn()


AX_, AY_ = 0x60, 0x61                             # bank 1: |dx|, |dy| (the first test only)
AMJ0, S1 = 0x0E, 0x0D                             # bank 0: amaj, scratch
DIV8 = 0x80                                       # in the entries page: v >> 3


def emit_setup(a, tabs, ents):
    """line: (XA, YA) - (XB, YB), offset coordinates (each 8 .. 248). Draws the part on screen.

    One path per (major axis, which end is the start), so the coordinates are read where
    they are and the screen edges are immediates. The major axis's low end is the start.
    Case A, the start on screen: walk from it. Case B, the end on screen: walk back from it
    (Bresenham reversed, err = amaj - 1 - amaj/2). Case C, neither: ls_c finds the first
    pixel on screen by a multiply and two divisions. The count runs to the major edge or
    the line's end; the cells' stubs end it at the minor edge."""
    a.label("line")
    for r, s0, s1 in ((AX_, XB, XA), (AY_, YB, YA)):
        a.movrr(r, s0); a.subrr(r, s1); a.jmp(f"ls_ab{r}", cc="C", neg=True); a.cmp(r); a.label(f"ls_ab{r}")
    a.movrr0(S0, AY_); a.subrr(AX_, S0); a.jmp("ls_Y1", cc="C")
    for ym in (0, 1):
        Pa, Qa, Pb, Qb = (XA, YA, XB, YB) if not ym else (YA, XA, YB, XB)
        LO, LN, LOn, LNn = (OX, 96, OY, 64) if not ym else (OY, 64, OX, 96)
        a.label(f"ls_Y{ym}")
        a.movrr(AMJ, Pb); a.subrr(AMJ, Pa); a.jmp(f"ls_{ym}1", cc="C")
        for sw in (0, 1):
            Ps, Qs, Pe, Qe = (Pa, Qa, Pb, Qb) if not sw else (Pb, Qb, Pa, Qa)
            p = f"ls_{ym}{sw}"
            a.label(p)
            if sw: a.cmp(AMJ)
            a.movrr0(AMJ0, AMJ)
            a.ld(DN, 0); a.movrr(AMN, Qe); a.subrr(AMN, Qs); a.jmp(p + "d", cc="C", neg=True)
            a.cmp(AMN); a.ld(DN, 8)
            a.label(p + "d")
            a.movrr(ERR, AMJ0); a.clc(); a.rod(ERR)                                # amaj / 2
            Cs, Ce = (CA, CB) if not sw else (CB, CA)
            # case A: the start on screen
            a.an0(Cs, 0xFF); a.jmp(p + "a", cc="NZ", neg=True)
            a.movrr(TT, Ps); a.sb(TT, LO); a.sb(TT, LN); a.jmp(p + "b", cc="C", neg=True)
            a.movrr(TT, Qs); a.sb(TT, LOn); a.sb(TT, LNn); a.jmp(p + "b", cc="C", neg=True)
            a.label(p + "a")
            a.movrr(U, Ps); a.sb(U, LO); a.movrr(V, Qs); a.sb(V, LOn)
            a.movrr0(S1, U); a.ld(CNTP, LN - 1); a.subrr(CNTP, S1)               # to the edge
            mov1(a, SVN, DN)
            a.jmp(f"ls_m{ym}p")
            # case B: the end on screen
            a.label(p + "b")
            a.an0(Ce, 0xFF); a.jmp(p + "e", cc="NZ", neg=True)
            a.movrr(TT, Pe); a.sb(TT, LO); a.sb(TT, LN); a.jmp(p + "c", cc="C", neg=True)
            a.movrr(TT, Qe); a.sb(TT, LOn); a.sb(TT, LNn); a.jmp(p + "c", cc="C", neg=True)
            a.label(p + "e")
            a.movrr0(S1, ERR); a.movrr(ERR, AMJ0); a.subrr(ERR, S1); a.sb(ERR, 1)
            a.movrr(U, Pe); a.sb(U, LO); a.movrr(V, Qe); a.sb(V, LOn)
            a.movrr0(S1, U); a.movrr(CNTP, S1)
            mov1(a, SVN, DN); a.xr(SVN, 8)
            a.jmp(f"ls_m{ym}n")
            # case C: to the shared search
            a.label(p + "c")
            a.movrr(PA, Ps); a.movrr(QA, Qs)
            for r, v in ((LOM, LO), (HIM, LO + LN - 1), (LON, LOn), (HIN, LOn + LNn - 1), (YM, ym)): a.ld(r, v)
            a.jmp("ls_c")
        # count = min(amaj, to the edge) + 1
        for d in "pn":
            a.label(f"ls_m{ym}{d}")
            a.subrr(CNTP, AMJ0); a.jmp(f"ls_ma{ym}{d}", cc="C", neg=True)
            a.addrr(CNTP, AMJ0); a.jmp(f"ls_mb{ym}{d}")
            a.label(f"ls_ma{ym}{d}"); a.movrr(CNTP, AMJ0)
            a.label(f"ls_mb{ym}{d}"); a.sb(CNTP, -1 & 0xFF)
            a.jmp(f"ls_go{ym}{d}")
    emit_case_c(a)
    for su in (1, -1):
        emit_cells_x(a, tabs, ents, su)
        emit_cells_y(a, tabs, ents, su)
    emit_ent(a, tabs, ents)
    a.label("ls_x"); a.rtn()
    emit_mul(a); emit_div(a)


def emit_case_c(a):
    """Neither end on screen. PA, QA: the start; LOM .. HIM, LON .. HIN: the screen; AMJ, AMN,
    DN, ERR = amaj / 2. n = max(to the major edge, to the minor edge); k, err from
    (n amin + c) / amaj with c = amaj - 1 - amaj / 2."""
    a.label("ls_c")
    a.movrr0(S1, ERR); a.movrr(CC, AMJ0); a.subrr(CC, S1); a.sb(CC, 1)
    mov1(a, TT, HIM); sub1(a, TT, PA); a.jmp("ls_x", cc="C")                      # starts past the far edge
    a.ld(U, 0); mov1(a, TT, PA); sub1(a, TT, LOM); a.jmp("ls_k", cc="C", neg=True)
    mov1(a, U, LOM); sub1(a, U, PA)                                               # U: n along the major axis
    a.label("ls_k")
    a.ld(K, 0)
    mov1(a, TT, QA); sub1(a, TT, LON); a.jmp("ls_k1", cc="C", neg=True)
    a.an(DN, 8); a.jmp("ls_x", cc="NZ")
    mov1(a, K, LON); sub1(a, K, QA); a.jmp("ls_kn")
    a.label("ls_k1")
    mov1(a, TT, HIN); sub1(a, TT, QA); a.jmp("ls_n", cc="C", neg=True)
    a.an(DN, 8); a.jmp("ls_x", cc="NZ", neg=True)
    mov1(a, K, QA); sub1(a, K, HIN)
    a.label("ls_kn")                                                              # n >= (K amaj - c) / amin
    a.an(AMN, 0xFF); a.jmp("ls_x", cc="NZ", neg=True)
    a.movrr0(0x08, AMJ); mov1(a, MB, K); a.cal("ls_mul")
    a.movrr0(0x08, CC); a.ld0(0x09, 0); a.subm(R16, 0x08, 2)
    a.movrr0(0x08, AMN); a.addm(R16, 0x08, 2)
    a.ld0(0x08, 1); a.subm(R16, 0x08, 2)                                          # + amin - 1: the ceiling
    mov1(a, TT, R16H); sub1(a, TT, AMN); a.jmp("ls_x", cc="C", neg=True)          # n > 255: never on screen
    a.movrr0(0x09, AMN); a.cal("ls_div")
    mov1(a, TT, U); sub1(a, TT, R16); a.jmp("ls_n", cc="C", neg=True); mov1(a, U, R16)
    a.label("ls_n")
    a.movrr(CNTP, AMJ0); sub1(a, CNTP, U); a.jmp("ls_x", cc="C")                  # n > amaj; CNTP: amaj - n
    a.movrr0(0x08, AMN); mov1(a, MB, U); a.cal("ls_mul")
    a.movrr0(0x08, CC); a.ld0(0x09, 0); a.addm(R16, 0x08, 2)
    a.movrr0(0x09, AMJ); a.cal("ls_div")
    a.movrr(ERR, AMJ0); a.sb(ERR, 1); sub1(a, ERR, R16H)
    add1(a, U, PA); mov1(a, V, QA)
    a.an(DN, 8); a.jmp("ls_vm", cc="NZ")
    add1(a, V, R16); a.jmp("ls_vd")
    a.label("ls_vm"); sub1(a, V, R16)
    a.label("ls_vd")
    on_screen(a, U, V, "ls_x")
    mov1(a, TT, HIM); sub1(a, TT, U)                                              # to the edge
    mov1(a, MB, CNTP); sub1(a, MB, TT); a.jmp("ls_cm", cc="C"); mov1(a, CNTP, TT)
    a.label("ls_cm"); a.sb(CNTP, -1 & 0xFF)
    sub1(a, U, LOM); sub1(a, V, LON)
    mov1(a, SVN, DN)
    a.an(YM, 1); a.jmp("ls_go1p", cc="NZ"); a.jmp("ls_go0p")


def emit_regs(a):
    """The cells' AMIN, DIFF, NAMIN from AMJ0, AMN."""
    a.movrr0(AMIN, AMN); a.movrr(TT, AMJ0); a.subrr(TT, AMIN); a.movrr0(DIFF, TT)
    a.movrr0(NAMIN, AMN); a.cmp(NAMIN)


ROWBIT = 0xA0                                     # in the tables page: BIT[v & 7] by row v


def emit_cells_x(a, tabs, ents, su):
    """x-major, walking su: U column, V row, CNTP pixels, SVN 0 (down) or 8 (up)."""
    a.label("ls_go0" + ("p" if su > 0 else "n"))
    emit_regs(a)
    a.an(AMN, 0xFF); a.jmp(f"ls_xh{su}", cc="NZ"); a.ld(SVN, 8); a.label(f"ls_xh{su}")   # flat: the up cells
    a.movrr0(0x10, CNTP); a.ldw(1, ents + DIV8 + 7); a.ld_ro(CNT, 0x10, ireg=1)          # blocks
    a.movrr(TT, 0x10)
    if su > 0: a.cmp(TT)
    else: a.sb(TT, 1)
    a.an(TT, 7); a.movrr0(0x15, TT)                                                       # j0
    a.movrr0(S1, U); a.movrr(MB, S1); a.subrr(MB, 0x15); a.sb(MB, -8 & 0xFF); a.movrr0(0x38, MB)   # base + 8
    a.movrr0(0x10, V); a.ldw(1, ents + DIV8); a.ld_ro(MB, 0x10, ireg=1)                  # band
    a.movrr0(S1, MB); a.movrr(0x78, S1); a.sb(0x78, -(FB >> 8) & 0xFF)
    a.movrr(BC, S1); a.an(SVN, 8); a.jmp(f"ls_xb{su}", cc="NZ"); a.cmp(BC); a.sb(BC, -7 & 0xFF)
    a.label(f"ls_xb{su}")
    a.ldw(1, tabs + ROWBIT); a.ld_ro(M, 0x10, ireg=1)
    a.movrr(MB, 0x15); a.movrr0(S1, SVN); a.addrr(MB, S1)
    if su < 0: a.sb(MB, -16 & 0xFF)
    a.movrr0(0x10, MB)                                                                   # 16 su + 8 sv + j0
    a.ldm(0, 7, ireg=0, bank1=False)
    a.jmp("ls_ent")


def emit_cells_y(a, tabs, ents, su):
    """y-major, walking su: U row, V column."""
    a.label("ls_go1" + ("p" if su > 0 else "n"))
    emit_regs(a)
    a.movrr0(S1, CNTP); a.movrr(TT, S1); a.sb(TT, 1)
    if su < 0: a.cmp(TT)
    a.movrr0(S1, U); a.addrr(TT, S1)                                                     # the end row
    a.movrr0(0x10, TT); a.movrr(MB, 0x10); a.an(MB, 7); a.biu(MB); a.biu(MB); a.biu(MB)
    a.sb(MB, -(LIM_OFF + 64 * (su < 0)) & 0xFF); a.movrr0(S1, MB); a.movrr(LIMLO, S1)
    a.ldw(1, ents + DIV8); a.ld_ro(TT, 0x10, ireg=1)                                    # end band
    a.movrr0(0x10, U); a.ld_ro(MB, 0x10, ireg=1)                                         # start band
    a.movrr0(S1, MB); a.movrr(0x78, S1); a.sb(0x78, -(FB >> 8) & 0xFF)
    a.subrr(TT, S1)
    if su < 0: a.cmp(TT)
    a.movrr0(S1, TT); a.movrr(CNT, S1); a.sb(CNT, -1 & 0xFF)
    a.movrr0(S1, V); a.movrr(MB, S1); a.sb(MB, -8 & 0xFF); a.ld0(ASV, 0)
    a.an(SVN, 8); a.jmp(f"ls_yb{su}", cc="NZ", neg=True); a.sb(MB, 7); a.ld0(ASV, 14)
    a.label(f"ls_yb{su}"); a.movrr0(0x38, MB); pst_as(a, ASV)
    a.movrr(MB, 0x10); a.an(MB, 7); a.movrr0(S1, SVN); a.addrr(MB, S1)
    a.sb(MB, -(32 + 16 * (su < 0)) & 0xFF); a.movrr0(0x10, MB)                            # 32 + 16 su + 8 sv + k0
    a.ldm(BLK, BLK + 7, ireg=0, bank1=True)                                               # MB is BLK + 2: last
    a.ldw(1, tabs + 0x18); a.ldm(0, 7, ireg=1, bank1=False)
    a.jmp("ls_ent")


def emit_ent(a, tabs, ents):
    a.label("ls_ent")
    a.ldw(1, ents); a.ld_ro(TT, 0x10, ireg=1); a.movrr0(0x15, TT)
    a.ldw(1, ents + 64); a.ld_ro(TT, 0x10, ireg=1)
    a.ldw(1, tabs)                                                                # the y cells' HALF and LIM
    a.ijmp(0x15, TT)


def entries(labels):
    """ENT: the entry cell's address by 8 (combo) + j0 or k0, low bytes then high bytes.
    Combos: x-major (su, sv) = (+, +), (+, -), (-, +), (-, -), then y-major the same."""
    ad = []
    for name in (xname, yname):
        for su in (1, -1):
            for sv in (1, -1):
                ad += [labels[f"{name(su, sv)}G{j}"] for j in range(8)]
    return bytes(x & 0xFF for x in ad) + bytes(x >> 8 for x in ad) + bytes(v >> 3 for v in range(128))


def build_lines(org, tabs, ents):
    a = build_engine(org)
    emit_setup(a, tabs, ents)
    return a


# ---------------------------------------------------------------- the test harness

HOOK, CODE, ENGINE, TABS = 0x7138, 0x8800, 0xA100, 0xB200


def emit_line(a, p, eng):
    """Load the registers for plan p (from clipline.plan) and call into the cells."""
    u, v, su, sv, amaj, amin, err, count, case, ymajor = p
    assert amaj < 256
    if amin == 0: sv = -1 if not ymajor else sv
    a.ld0(AMIN, amin); a.ld0(DIFF, (amaj - amin) & 0xFF); a.ld0(NAMIN, -amin & 0xFF)
    a.ld(ERR, err)
    if not ymajor:
        e = u + su * (count - 1)
        m = (count + 7) // 8
        base = e - 8 * m + 1 if su > 0 else e + 8 * (m - 1)
        j0 = u - base
        addr = FB + 256 * (v >> 3) + base + 8
        a.ldw(0, addr); a.ldm(0, 7, ireg=0, bank1=False)
        a.ld(M, BIT[v & 7]); a.ld(CNT, m)
        a.ld(BC, 7 - (v >> 3) if sv > 0 else v >> 3)
        if sv > 0: a.clc()
        a.cal(eng[f"{xname(su, sv)}G{j0}"])
    else:
        e = u + su * (count - 1)
        base = v if sv > 0 else v - 7
        addr = FB + 256 * (u >> 3) + base + 8
        a.ldw(0, addr); a.ldm(BLK, BLK + 7, ireg=0, bank1=True)
        a.ldw(1, TABS + 0x18); a.ldm(0, 7, ireg=1, bank1=False); a.ldw(1, TABS)
        a.ld(LIMLO, LIM_OFF + 64 * (su < 0) + 8 * (e & 7))
        a.ld(CNT, abs((e >> 3) - (u >> 3)) + 1)
        a.ld0(ASV, 0 if sv > 0 else 14); pst_as(a, ASV)
        a.cal(eng[f"{yname(su, sv)}G{u & 7}"])


def build(lines, name="rom-lines2", ends=False):
    """lines: plans (the cells alone, entered by emit_line) or, with ends, end points in
    offset coordinates (through the setup)."""
    import extrom as XR
    eng = build_lines(ENGINE, TABS, TABS + 0x100)
    eng.assemble()
    ent = entries(eng.labels)
    ecode = eng.assemble()
    a = Asm(CODE)
    a.pst("IE", 0)
    a.ldw(2, FB - 1); a.ld(0x41, 8); a.ld(0x40, 0)
    a.label("clr")
    for _ in range(4):
        a.ld(0x42, 64)
        a.label(f"c{_}"); a.st_inc(0x40, 2); a.sb(0x42, 1); a.jmp(f"c{_}", cc="NZ")
    a.sb(0x41, 1); a.jmp("clr", cc="NZ")
    a.label("A")
    for p in lines:
        if ends:
            for r, v in zip((XA, YA, XB, YB), p): a.ld0(r, v)
            on = lambda x, y: OX <= x < OX + 96 and OY <= y < OY + 64
            a.ld0(CA, 0 if on(p[0], p[1]) else 1); a.ld0(CB, 0 if on(p[2], p[3]) else 1)
            a.cal(eng.labels["line"])
        else:
            emit_line(a, p, eng.labels)
    a.label("B"); a.jmp("B")
    code = a.assemble()
    assert CODE + len(code) < 0x9FD0, hex(len(code))
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    r = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(r); XR.place(r, [(CODE, code), (ENGINE, ecode), (TABS, tables()), (TABS + 0x100, ent)])
    r[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(r)
    return dst, a.labels, len(ecode)


def run(dst, labels):
    sc = os.path.join(ROOT, "out", "lines2.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 1500\n")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_RAM="4000,800")
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH "))
    ram = bytes.fromhex(next(l[4:] for l in err.splitlines() if l.startswith("RAM ")).replace(" ", ""))
    return cyc, ram


def pixels(ram):
    out, stray = set(), 0
    for b in range(8):
        for o in range(256):
            byte = ram[256 * b + o]
            if not byte: continue
            if not 8 <= o < 104:
                if not o < 112: stray += 1
                continue
            for k in range(8):
                if byte & BIT[k]: out.add((o - 8, 8 * b + k))
    return out, stray


def lines_for(seed, n, span=120):
    rnd = random.Random(seed)
    out = []
    while len(out) < n:
        def pt():
            if rnd.random() < 0.5: return rnd.randrange(CL.W), rnd.randrange(CL.H)
            return rnd.randrange(-span, CL.W + span), rnd.randrange(-span, CL.H + span)
        l = (*pt(), *pt())
        p = CL.plan(*l)
        if p is None or p[4] > 255: continue
        out.append((l, p))
    return out


def test(batches=40, n=12):
    bad, cyc_all, pix_all = 0, 0, 0
    for s in range(batches):
        ls = lines_for(s, n)
        want = set()
        for l, p in ls: want |= CL.walk(p)[0]
        dst, labels, esize = build([p for _, p in ls])
        cyc, ram = run(dst, labels)
        got, stray = pixels(ram)
        npix = sum(p[7] for _, p in ls)
        cyc_all += cyc; pix_all += npix
        if got != want or stray:
            bad += 1
            print(f"batch {s}: {len(want ^ got)} pixels differ, {stray} stray bytes")
            if bad == 1:
                for l, p in ls:
                    w = CL.walk(p)[0]
                    if not w <= got: print("  missing from", l, p)
                extra = got - want
                if extra: print("  extra e.g.", sorted(extra)[:8])
    print(f"engine {esize} bytes; {batches} batches, {bad} bad; {cyc_all / pix_all:.1f} cycles per pixel "
          f"(incl. harness loads), {pix_all} pixels")
    return bad


def test_ends(batches=200, n=12, seed=0):
    """End points through the setup, against ship.line's pixels clipped to the screen."""
    bad, cyc_all, pix_all = 0, 0, 0
    rnd = random.Random(seed)
    for s in range(batches):
        ls = []
        for _ in range(n):
            r = rnd.random()
            if r < 0.3:
                ls.append(tuple(rnd.randrange(OX, OX + 96) if i % 2 == 0 else rnd.randrange(OY, OY + 64) for i in range(4)))
            else:
                ls.append(tuple(rnd.randrange(8, 249) for _ in range(4)))
        want = set()
        for l in ls: want |= CL.ref(l[0] - OX, l[1] - OY, l[2] - OX, l[3] - OY)
        dst, labels, esize = build(ls, ends=True)
        cyc, ram = run(dst, labels)
        got, stray = pixels(ram)
        cyc_all += cyc; pix_all += len(want)
        if got != want or stray:
            bad += 1
            if bad <= 3:
                print(f"batch {s}: {len(want ^ got)} pixels differ, {stray} stray bytes")
                for l in ls:
                    w = CL.ref(l[0] - OX, l[1] - OY, l[2] - OX, l[3] - OY)
                    if not w <= got: print("  missing from", l, CL.plan(l[0] - OX, l[1] - OY, l[2] - OX, l[3] - OY))
    print(f"lines {esize} bytes; {batches} batches, {bad} bad; {cyc_all / max(1, pix_all):.1f} cycles per pixel drawn")
    return bad


if __name__ == "__main__":
    sys.exit(1 if test() or test_ends() else 0)
