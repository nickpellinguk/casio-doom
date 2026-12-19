"""Sectors, natively: the renderer of nmodel.py on the NM-320 (one frame; the game loop comes next).

Tables (external ROM, page aligned, read through I2 with the index as the offset):
  EXP, LT, LG (the log of |h - eye|), MAP (each cell's sector record offset, 0 = solid), TGT (per row:
  its LCD bit, and at +128 the low byte of its toggle stub), PX and PB (per toggle byte: the prefix XOR of
  its rows, and $FF if the last row ends up set), CJ (8 pages, one per side boundary, indexed by the
  half-column, then a page of 255s), and the static sector types and course heights.
RAM: the frame buffer FB (column x at FB + 8x, band b at + b, LCD bytes) and FRAM: DK (the forward
boundary depths), the sector records ([floor+64, ceiling+64, dark, door, L, S of the floor, L, S of the
ceiling]), the courses ([height+64, L, S]) and the door slats ([L, S]).
Registers: game state in bank 1 $70-$77; per column, toggles in bank 1 $48-$4F, the column's state in
bank 0 $20-$37, the current cell's record in bank 0 $00-$07 and the next cell's in $08-$0F.
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import nmodel as NM

CODE, STUBS = 0x8000, 0x8F00
EXPP, LTP, LGP, MAPP, TGP, PXP, PBP, CJP, SROMP = 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x20
FB, FRAM = 0x4400, 0x4800                 # (the stack lives near $52F5 and grows up: keep clear)
FRAMP = FRAM >> 8
SECT0, COUR0, SLAT0 = 0x40, 0xC0, 0xE0
BIAS = 64
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]
# game state (bank 1)
G_IDX, G_FACE, G_FF, G_DOOR, G_EYE, G_SF, G_SR = 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76
# column state (bank 0)
CUR, KF, JP, YT, YB, TS, BS, LTV, TT, NIDX, SIDE, NMAP, WLT, WA, WB, ROW, COL, II, SL, PFI, PFS, HASW, WCOL, ITER = range(0x20, 0x38)
WNI, WSD = 0x1C, 0x1B
NT = len(NM.TYPES)


def lcd_col_bits(bits):
    return [sum(BIT[r] for r in range(8) if (bits >> (8 * b + r)) & 1) for b in range(8)]


def tables():
    t = {}
    t[EXPP] = bytes(NM.EXP)
    t[LTP] = bytes(NM.LT)
    t[LGP] = bytes(NM.L)
    t[MAPP] = bytes((SECT0 + 8 * c) if c else 0 for c in NM.CELL)
    tg = bytearray(256)
    for y in range(65):
        tg[y] = BIT[y & 7] if y < 64 else 0
    t[TGP] = tg                                                 # stub bytes are filled in once the stubs are placed
    px, pb = bytearray(256), bytearray(256)
    for v in range(256):
        p, out = 0, 0
        for r in range(8):
            p ^= 1 if v & BIT[r] else 0
            if p: out |= BIT[r]
        px[v] = out ^ 0xFF; pb[v] = 0xFF if out & BIT[7] else 0
    t[PXP], t[PBP] = bytes(px), bytes(pb)
    for j in range(NM.NJ):
        t[CJP + j] = bytes([NM.CJ[i][j] for i in range(48)] + [255] * 208)
    t[CJP + NM.NJ] = bytes([255] * 256)
    s = bytearray()
    for name in NM.TYPES:
        f, ce, dark, door = NM.SECT[name]
        s += bytes([f + BIAS, ce + BIAS, dark, door])
    s += bytes([h + BIAS for h in NM.COURSES])
    t[SROMP] = bytes(s)
    return t


STEPS = [(NM.STEP_F[f] & 0xFF, NM.STEP_R[f] & 0xFF) for f in range(4)]
DOORF = next(NM.SECT[n][0] for n in NM.TYPES if NM.SECT[n][3])


def mov00(a, dst, src):                                        # bank0 <- bank0
    a.movrr(0x5C, src); a.movrr0(dst, 0x5C)


def mov11(a, dst, src):                                        # bank1 <- bank1
    a.movrr0(0x1F, src); a.movrr(dst, 0x1F)


_n = [0]
def L(s):
    _n[0] += 1; return f"{s}{_n[0]}"


def emit_stubs():
    s = Asm(STUBS)
    for b in range(8):
        s.label(f"st{b}"); s.xorrr(0x48 + b, 0x11); s.rtn()
    code = s.assemble()
    return code, [s.labels[f"st{b}"] & 0xFF for b in range(8)]


def emit_tg(a):
    """TG: toggle row bank0 $10 (0..64) in the bank-1 toggles $48-$4F."""
    a.label("TG")
    a.ld_ro(0x5E, 0x10, 1); a.movrr0(0x11, 0x5E)               # its bit
    a.movrr(0x5F, 0x10); a.sb(0x5F, 0x80); a.movrr0(0x12, 0x5F)  # row + 128
    a.ld_ro(0x5F, 0x12, 1); a.movrr0(0x12, 0x5F)               # its stub
    a.ld(0x5D, STUBS >> 8); a.ijmp(0x12, 0x5D)


def tg_reg(a, r):                                              # toggle the row in bank-0 r
    mov00(a, 0x10, r); a.cal("TG")


def emit_proj(a):
    """PROJ: row (bank0 ROW) of the height with log bank1 $60 and sign $61, at the depth whose LT is LTV."""
    a.label("PROJ")
    mov11(a, 0x62, 0x61); a.sb(0x62, 2); a.jmp("pj_lv", cc="NZ", neg=True)
    mov11(a, 0x62, 0x60); a.addrr(0x62, LTV); a.jmp("pj_big", cc="C")
    a.movrr0(0x1F, 0x62); a.ld(0x7A, EXPP); a.ld_ro(0x63, 0x1F, 2); a.jmp("pj_sg")
    a.label("pj_big"); a.ld(0x63, 255)
    a.label("pj_sg"); mov11(a, 0x62, 0x61); a.sb(0x62, 1); a.jmp("pj_bl", cc="NZ", neg=True)
    a.ld(0x62, 32); a.movrr0(0x1F, 0x63); a.subrr(0x62, 0x1F); a.jmp("pj_a", cc="C", neg=True); a.ld(0x62, 0)
    a.label("pj_a"); a.movrr0(ROW, 0x62); a.rtn()
    a.label("pj_bl"); mov11(a, 0x62, 0x63); a.sb(0x62, 32); a.jmp("pj_b64", cc="C", neg=True)
    a.sb(0x62, 0xC0); a.movrr0(ROW, 0x62); a.rtn()
    a.label("pj_b64"); a.ld0(ROW, 64); a.rtn()
    a.label("pj_lv"); a.ld0(ROW, 32); a.rtn()


def bound(a, r, up, lo):
    """The boundary at bank-0 row r between spans of colours up (above) and lo (below), both bank 0."""
    sk = L("bd")
    a.movrr(0x62, r); a.sb(0x62, 1); a.jmp(sk, cc="C")
    a.movrr(0x63, r); a.sb(0x63, 64); a.jmp(sk, cc="C", neg=True)
    a.movrr0(0x10, 0x62); a.cal("TG")
    a.movrr(0x62, up); a.subrr(0x62, lo); a.jmp(sk, cc="NZ")
    tg_reg(a, r)
    a.label(sk)


def emit_spans(a):
    """SPT: top span from YT to ROW, colour COL.  SPB: bottom span from ROW to YB, colour COL."""
    a.label("SPT")
    a.movrr(0x62, YT); a.subrr(0x62, ROW); a.jmp("spt_g", cc="C"); a.rtn()
    a.label("spt_g")
    a.movrr(0x62, TS); a.xr(0x62, 0xFF); a.jmp("spt_b", cc="NZ")
    a.movrr(0x62, COL); a.an(0x62, 0xFF); a.jmp("spt_s", cc="NZ", neg=True)
    a.ld0(0x10, 0); a.cal("TG"); a.jmp("spt_s")
    a.label("spt_b"); bound(a, YT, TS, COL)
    a.label("spt_s"); mov00(a, TS, COL); mov00(a, YT, ROW); a.rtn()

    a.label("SPB")
    a.movrr(0x62, ROW); a.subrr(0x62, YB); a.jmp("spb_g", cc="C"); a.rtn()
    a.label("spb_g")
    a.movrr(0x62, BS); a.xr(0x62, 0xFF); a.jmp("spb_z", cc="NZ", neg=True)
    bound(a, YB, COL, BS)
    a.label("spb_z")
    a.movrr(0x62, ROW); a.an(0x62, 0xFF); a.jmp("spb_s", cc="NZ")
    a.movrr(0x62, COL); a.an(0x62, 0xFF); a.jmp("spb_s", cc="NZ", neg=True)
    a.ld0(0x10, 0); a.cal("TG")
    a.label("spb_s"); mov00(a, BS, COL); mov00(a, YB, ROW); a.rtn()


def emit_courses(a):
    """COURSES: block seams between bank-0 $3C (a) and $3D (b), exclusive, for course heights strictly
    between bank-0 $3E and $3F (biased), at depth LTV."""
    a.label("COURSES")
    a.ld0(0x3A, 0); a.ld0(0x1A, COUR0); a.ld0(0x19, len(NM.COURSES))
    a.label("co_l")
    a.ld(0x7A, FRAMP); a.ld_ro(0x64, 0x1A, 2)                    # its height
    a.movrr(0x62, 0x17); a.movrr0(0x1E, 0x64); a.subrr(0x62, 0x1E); a.jmp("co_n", cc="C", neg=True)   # lo < h
    mov11(a, 0x62, 0x64); a.subrr(0x62, 0x1D); a.jmp("co_n", cc="C", neg=True)                       # h < hi
    a.ad(0x1A, 1); a.ld_ro(0x60, 0x1A, 2); a.ad(0x1A, 1); a.ld_ro(0x61, 0x1A, 2); a.sbw(2, 0) if False else None
    a.movrr(0x65, 0x1A); a.sb(0x65, 2); a.movrr0(0x1A, 0x65)
    a.cal("PROJ")
    a.movrr(0x62, 0x15); a.subrr(0x62, ROW); a.jmp("co_n", cc="C", neg=True)                         # a < row
    a.movrr(0x62, ROW); a.subrr(0x62, 0x16); a.jmp("co_n", cc="C", neg=True)                         # row < b
    a.movrr(0x62, ROW); a.sb(0x62, 1); a.movrr0(0x10, 0x62); a.cal("TG")
    tg_reg(a, ROW)
    a.label("co_n"); a.ad(0x1A, 3); a.movrr(0x62, 0x19); a.sb(0x62, 1); a.movrr0(0x19, 0x62); a.jmp("co_l", cc="NZ")
    a.rtn()


def emit_slats(a):
    """SLATS: the door's slat lines between bank-0 $3C (a, inclusive) and $3D (b), at depth LTV."""
    a.label("SLATS")
    a.ld0(0x1A, SLAT0); a.ld0(0x19, 8)
    a.label("sl_l")
    a.ld0(0x3A, 0); a.ld(0x7A, FRAMP); a.ld_ro(0x60, 0x1A, 2); a.ad(0x1A, 1); a.ld_ro(0x61, 0x1A, 2); a.ad(0x1A, 1)
    a.cal("PROJ")
    a.movrr(0x62, ROW); a.subrr(0x62, 0x15); a.jmp("sl_n", cc="C")                                  # row >= a
    a.movrr(0x62, ROW); a.subrr(0x62, 0x16); a.jmp("sl_n", cc="C", neg=True)                         # row < b
    tg_reg(a, ROW); a.movrr(0x62, ROW); a.sb(0x62, 0xFF); a.movrr0(0x10, 0x62); a.cal("TG")
    a.label("sl_n"); a.movrr(0x62, 0x19); a.sb(0x62, 1); a.movrr0(0x19, 0x62); a.jmp("sl_l", cc="NZ")
    a.rtn()


def emit_ls(a):
    """LS: the log and sign of bank-1 $68 (a biased height) against the eye: $69, $6A."""
    a.label("LS")
    mov11(a, 0x6B, 0x68); a.movrr0(0x1F, G_EYE); a.subrr(0x6B, 0x1F)   # h - eye
    a.jmp("ls_nz", cc="NZ"); a.ld(0x69, 0); a.ld(0x6A, 2); a.rtn()
    a.label("ls_nz"); mov11(a, 0x6C, 0x6B); a.an(0x6C, 0x80); a.jmp("ls_neg", cc="NZ"); a.ld(0x6A, 0); a.jmp("ls_l")
    a.label("ls_neg"); a.ld(0x6A, 1); a.inv(0x6B); a.sb(0x6B, 0xFF)          # -(h - eye)
    a.label("ls_l"); a.movrr0(0x1F, 0x6B); a.ld(0x78, LGP); a.ld0(0x38, 0); a.ld_ro(0x69, 0x1F, 0); a.rtn()


def emit_setup(a):
    """The frame tables from the game state."""
    a.label("SETUP")
    # forward boundaries
    a.ldw(2, FRAM - 1); a.ld(0x62, 16); a.movrr0(0x1F, G_FF); a.subrr(0x62, 0x1F)
    for _ in range(16): a.st_inc(0x62, 2); a.sb(0x62, 0xF0)
    a.ld(0x62, 255)
    for _ in range(16): a.st_inc(0x62, 2)
    # sector records
    a.ldw(2, FRAM + SECT0 + 8 - 1); a.ldw(1, (SROMP << 8)); a.ld0(0x1A, NT)
    a.label("se_l")
    a.ldm(0x60, 0x63, ireg=1)
    mov11(a, 0x68, 0x63); a.an(0x68, 0xFF); a.jmp("se_nd", cc="NZ", neg=True)
    mov11(a, 0x61, 0x60); a.movrr0(0x1F, G_DOOR); a.addrr(0x61, 0x1F)
    a.label("se_nd")
    mov11(a, 0x68, 0x60); a.cal("LS"); mov11(a, 0x64, 0x69); mov11(a, 0x65, 0x6A)
    mov11(a, 0x68, 0x61); a.cal("LS"); mov11(a, 0x66, 0x69); mov11(a, 0x67, 0x6A)
    for r in range(0x60, 0x68): a.st_inc(r, 2)
    a.movrr(0x62, 0x1A); a.sb(0x62, 1); a.movrr0(0x1A, 0x62); a.jmp("se_l", cc="NZ")
    # courses
    a.ldw(2, FRAM + COUR0 - 1); a.ld0(0x1A, len(NM.COURSES))
    a.label("co_s")
    a.ldm(0x68, 0x68, ireg=1); a.st_inc(0x68, 2); a.cal("LS"); a.st_inc(0x69, 2); a.st_inc(0x6A, 2)
    a.movrr(0x62, 0x1A); a.sb(0x62, 1); a.movrr0(0x1A, 0x62); a.jmp("co_s", cc="NZ")
    # door slats: base + 3k, k = 1..8
    a.ldw(2, FRAM + SLAT0 - 1); a.ld(0x6D, DOORF + BIAS); a.movrr0(0x1F, G_DOOR); a.addrr(0x6D, 0x1F); a.ld0(0x1A, 8)
    a.label("sl_s")
    a.sb(0x6D, 256 - NM.SLAT); mov11(a, 0x68, 0x6D); a.cal("LS"); a.st_inc(0x69, 2); a.st_inc(0x6A, 2)
    a.movrr(0x62, 0x1A); a.sb(0x62, 1); a.movrr0(0x1A, 0x62); a.jmp("sl_s", cc="NZ")
    a.rtn()


def load_rec(a, mapreg, first):
    """Bank-0 first..first+7 <- the sector record whose offset is in bank-0 mapreg."""
    mov00(a, 0x3A, mapreg); a.ld(0x7A, FRAMP); a.ldm(first, first + 7, ireg=2, bank1=False); a.ld0(0x3A, 0)


def emit_column(a):
    """COLUMN: one column into the toggles, then the prefix pass into FB through I0."""
    a.label("COLUMN")
    a.ldm_fill(0x48, 0x4F, 0)
    a.ld0(YT, 0); a.ld0(YB, 64); a.ld0(TS, 0xFF); a.ld0(BS, 0xFF); a.ld0(KF, 0); a.ld0(JP, CJP); a.ld0(HASW, 0)
    a.ld0(ITER, 40)
    a.movrr0(CUR, G_IDX)
    a.ld0(0x3A, 0); a.ld(0x7A, MAPP); a.ld_ro(0x62, CUR, 2); a.movrr0(0x15, 0x62); load_rec(a, 0x15, 0x00)
    a.label("c_step")
    a.ld(0x7A, FRAMP); a.ld_ro(0x65, KF, 2)                          # df
    a.movrr(0x7A, JP); a.ld_ro(0x64, II, 2)                          # dl
    mov11(a, 0x66, 0x64); a.movrr0(0x1E, 0x65); a.subrr(0x66, 0x1E); a.jmp("c_fw", cc="C", neg=True)
    a.movrr0(TT, 0x64); a.movrr(0x62, CUR); a.addrr(0x62, SL); a.movrr0(NIDX, 0x62); a.ad(JP, 1); a.ld0(SIDE, 1); a.jmp("c_t")
    a.label("c_fw")
    a.movrr0(TT, 0x65); a.movrr(0x62, CUR); a.movrr0(0x1E, G_SF); a.addrr(0x62, 0x1E); a.movrr0(NIDX, 0x62); a.ad(KF, 1); a.ld0(SIDE, 0)
    a.label("c_t")
    a.movrr(0x62, TT); a.xr(0x62, 0xFF); a.jmp("c_far", cc="NZ", neg=True)
    a.movrr(0x62, TT); a.an(0x62, 0xFF); a.jmp("c_t1", cc="NZ"); a.ld0(TT, 1)
    a.label("c_t1")
    a.ld(0x7A, LTP); a.ld_ro(0x62, TT, 2); a.movrr0(LTV, 0x62)
    # this cell's floor and ceiling
    a.movrr(0x60, 0x04); a.movrr(0x61, 0x05); a.cal("PROJ")
    a.movrr(0x62, ROW); a.subrr(0x62, YT); a.jmp("c_f1", cc="C", neg=True); mov00(a, ROW, YT)
    a.label("c_f1"); a.ld0(COL, 0); a.cal("SPB")
    a.movrr(0x60, 0x06); a.movrr(0x61, 0x07); a.cal("PROJ")
    a.movrr(0x62, YB); a.subrr(0x62, ROW); a.jmp("c_c1", cc="C", neg=True); mov00(a, ROW, YB)
    a.label("c_c1"); a.ld0(COL, 0); a.cal("SPT")
    a.movrr(0x62, YT); a.subrr(0x62, YB); a.jmp("c_done", cc="C", neg=True)
    # the next cell
    a.ld(0x7A, MAPP); a.ld_ro(0x62, NIDX, 2); a.movrr0(NMAP, 0x62)
    a.movrr(0x62, 0x02); a.an(0x62, 0xFF); a.ld0(WCOL, 1); a.jmp("c_w1", cc="NZ", neg=True); a.ld0(WCOL, 0)
    a.label("c_w1")
    a.movrr(0x62, NMAP); a.an(0x62, 0xFF); a.jmp("c_open", cc="NZ")
    # a wall
    mov00(a, WA, YT); mov00(a, WB, YB); mov00(a, WNI, NIDX); mov00(a, WSD, SIDE); mov00(a, WLT, LTV); a.ld0(HASW, 1)
    mov00(a, ROW, YB); mov00(a, COL, WCOL); a.cal("SPT"); mov00(a, 0x17, 0x00); mov00(a, 0x1D, 0x01); a.jmp("c_done")
    a.label("c_open")
    load_rec(a, NMAP, 0x08)
    # a riser: the next floor higher
    a.movrr(0x62, 0x00); a.subrr(0x62, 0x08); a.jmp("c_nr", cc="C", neg=True)
    a.movrr(0x60, 0x0C); a.movrr(0x61, 0x0D); a.cal("PROJ")
    a.movrr(0x62, ROW); a.subrr(0x62, YT); a.jmp("c_r1", cc="C", neg=True); mov00(a, ROW, YT)
    a.label("c_r1"); mov00(a, COL, WCOL); a.cal("SPB")
    a.label("c_nr")
    # a lintel or a door: the next ceiling lower
    a.movrr(0x62, 0x09); a.subrr(0x62, 0x01); a.jmp("c_nl", cc="C", neg=True)
    a.movrr(0x60, 0x0E); a.movrr(0x61, 0x0F); a.cal("PROJ")
    a.movrr(0x62, YB); a.subrr(0x62, ROW); a.jmp("c_l1", cc="C", neg=True); mov00(a, ROW, YB)
    a.label("c_l1"); mov00(a, 0x15, YT); mov00(a, 0x16, ROW)
    a.movrr(0x62, 0x0B); a.an(0x62, 0xFF); a.jmp("c_lint", cc="NZ", neg=True)
    a.ld0(COL, 1); a.cal("SPT"); a.cal("SLATS"); a.jmp("c_nl")
    a.label("c_lint"); mov00(a, COL, WCOL); a.cal("SPT"); mov00(a, 0x17, 0x09); mov00(a, 0x1D, 0x01); a.cal("COURSES")
    a.label("c_nl")
    a.movrr(0x62, YT); a.subrr(0x62, YB); a.jmp("c_done", cc="C", neg=True)
    mov00(a, CUR, NIDX); load_rec(a, NMAP, 0x00)
    a.movrr(0x62, ITER); a.sb(0x62, 1); a.movrr0(ITER, 0x62); a.jmp("c_step", cc="NZ")
    a.label("c_far")
    a.label("c_done")
    a.movrr(0x62, YT); a.subrr(0x62, YB); a.jmp("c_d1", cc="C", neg=True)
    mov00(a, ROW, YB); a.ld0(COL, 0); a.cal("SPT")
    a.label("c_d1")
    a.movrr(0x62, TS); a.xr(0x62, 0xFF); a.jmp("c_d2", cc="NZ", neg=True)
    a.movrr(0x62, BS); a.xr(0x62, 0xFF); a.jmp("c_d2", cc="NZ", neg=True)
    bound(a, YT, TS, BS)
    a.label("c_d2")
    a.movrr(0x62, HASW); a.an(0x62, 0xFF); a.jmp("c_nw", cc="NZ", neg=True)
    mov00(a, 0x15, WA); mov00(a, 0x16, WB); mov00(a, LTV, WLT); a.cal("COURSES")
    a.movrr(0x62, PFS); a.xr(0x62, 0xFF); a.jmp("c_pf", cc="NZ", neg=True)
    a.movrr(0x62, PFI); a.subrr(0x62, WNI); a.jmp("c_sm", cc="NZ")
    a.movrr(0x62, PFS); a.subrr(0x62, WSD); a.jmp("c_pf", cc="NZ", neg=True)
    a.label("c_sm"); tg_reg(a, WA); tg_reg(a, WB)
    a.label("c_pf"); mov00(a, PFI, WNI); mov00(a, PFS, WSD); a.jmp("c_px")
    a.label("c_nw"); a.ld0(PFS, 0xFF)
    a.label("c_px")
    # the prefix pass: toggles -> column bytes $50-$57 -> FB
    a.ld0(0x13, 0); a.ld0(0x3A, 0)
    for b in range(8):
        a.label(f"c_p{b}"); a.movrr0(0x14, 0x48 + b)
        a.ld(0x7A, PXP); a.ld_ro(0x50 + b, 0x14, 2); a.xorrr(0x50 + b, 0x13)
        a.ld(0x7A, PBP); a.ld_ro(0x58, 0x14, 2); a.xorrr(0x58, 0x13); a.movrr0(0x13, 0x58)
    a.label("c_st"); a.stm(0x50, 0x57, ireg=0)
    a.label("c_rt"); a.rtn()


def emit_render(a):
    """RENDER: all 96 columns, x = 95 down to 0."""
    a.label("RENDER")
    a.cal("SETUP")
    a.ldw(1, TGP << 8); a.ldw(0, FB + 8 * 95 - 1); a.ld0(PFS, 0xFF)
    mov11(a, 0x62, G_FACE)
    a.ld0(II, 47); a.movrr0(SL, G_SR)
    a.label("r_r"); a.cal("COLUMN"); a.label("r_r2"); a.sbw(0, 16)
    a.movrr(0x62, II); a.sb(0x62, 1); a.movrr0(II, 0x62); a.jmp("r_r", cc="C", neg=True)
    a.ld0(II, 0); a.movrr(0x62, 0x00) if False else None
    mov11(a, 0x62, G_SR); a.inv(0x62); a.sb(0x62, 0xFF); a.movrr0(SL, 0x62)
    a.label("r_l"); a.cal("COLUMN"); a.sbw(0, 16)
    a.ad(II, 1); a.movrr(0x62, II); a.sb(0x62, 48); a.jmp("r_l", cc="NZ")
    a.rtn()


def emit_lcd(a):
    """LCD: the column-major FB to the screen, band by band."""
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


def emit_main(a, state):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    idx, face, ff, door, eye = state
    a.ld(G_IDX, idx); a.ld(G_FACE, face); a.ld(G_FF, ff); a.ld(G_DOOR, door); a.ld(G_EYE, eye + BIAS)
    a.ld(G_SF, STEPS[face][0]); a.ld(G_SR, STEPS[face][1])
    a.label("A")
    a.cal("RENDER"); a.cal("LCD")
    a.label("B")
    a.label("halt"); a.jmp("halt")


def build(state, name="rom-sectors-test"):
    stub_code, stub_lo = emit_stubs()
    t = tables()
    tg = bytearray(t[TGP])
    for y in range(65): tg[128 + y] = stub_lo[min(y, 63) >> 3]
    t[TGP] = bytes(tg)
    a = Asm(CODE)
    emit_main(a, state)
    emit_tg(a); emit_proj(a); emit_spans(a); emit_courses(a); emit_slats(a); emit_ls(a); emit_setup(a)
    emit_column(a); emit_render(a); emit_lcd(a)
    code = a.assemble()
    assert CODE + len(code) <= STUBS, hex(len(code))
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    blobs = [(CODE, code), (STUBS, stub_code)] + [(p << 8, d) for p, d in t.items()]
    extrom.place(rom1, blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code)


def bench(dst, script, env):
    sc = os.path.join(ROOT, "out", "sectors.txt"); open(sc, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                          env=dict(os.environ, **env)).stderr


def shoot(state, extra_env=None):
    from PIL import Image
    dst, labels, ncode = build(state)
    shot = os.path.join(ROOT, "out", "sectors.pgm")
    env = {"BENCH_A": f"{labels['A']:04X}", "BENCH_B": f"{labels['B']:04X}"}
    env.update(extra_env or {})
    err = bench(dst, f"wait 2500\npress AC\nwait 6000\nscale 1\nshot {shot}\n", env)
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    return (np.array(Image.open(shot)) >= 128).astype(np.uint8)[:64, :96], cyc, ncode, err


def model_at(state):
    g = NM.Game()
    g.idx, g.face, g.ff, g.door, g.eye = state
    return g.render()


def tour_states():
    g = NM.Game(); out = []
    for k in NM.tour_keys():
        g.step(k); out.append((g.idx, g.face, g.ff, g.door, g.eye))
    return out


if __name__ == "__main__":
    sts = tour_states()
    picks = [int(v) for v in sys.argv[1:]] or [0, 20, 40, 60, 80, 100, 120, 140]
    for n in picks:
        got, cyc, ncode, err = shoot(sts[n])
        want = model_at(sts[n])
        print(f"frame {n} {sts[n]}: {int((got != want).sum())} pixels unlike the model, {cyc} cycles, code {ncode} B")
