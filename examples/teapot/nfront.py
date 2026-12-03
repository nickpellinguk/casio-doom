#!/usr/bin/env python3
"""The whole teapot frame on the NM-320: front end (nspec.py's integer arithmetic) and back end
(native.py's walk / fill / merge / LCD), measured on fxbench and checked against nspec bit for bit.

From three angle bytes in ROM, per frame:
  matrix (sine table, 8x8 products) -> six 256-entry 16-bit screen tables (additions only)
  -> facing per normal cell -> part order by depth -> per part: screen box, then per grid:
  vertices (3 lookups + 2 adds per coordinate) into RAM, quad codes, then every grid edge once,
  cut into a segment (doom's LOG / EXP for the slope) and walked into the image and mask buffers
  -> fill / merge -> LCD.

RAM: $4000-$4BFF frame, image, mask (native.py); $4C00-$57FF screen tables (lo/hi pages);
$5800-$5BFF vertices (4 bytes each, 256 max); $5C00 quad codes (a zero row before and after);
$5D00 facing per cell. Scratch in the frame's unused band tails: part order at $4070, the
segment record (and a zero record after it) at $4170.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "doom"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "frak")]
import nspec as S
import native as NB
import extrom
from asm import Asm, CMD
from mac import mov8
import importlib.util
_spec = importlib.util.spec_from_file_location("doomnative", os.path.join(ROOT, "doom", "native.py"))
DN = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DN)

F, G, M = NB.F, NB.G, NB.M
CODE = 0x8000
TP = 0x4C                                     # table (c, a): lo page TP + 4a + 2c, hi page + 1
VB, QC, FACE = 0x5800, 0x5C00, 0x5D00
ORDER, SLOT = 0x4070, 0x4170
DN.LOGM, DN.EXPM, DN.LJLO, DN.LLZ, DN.EJLO = 0xB200, 0xB300, 0xB400, 0xB500, 0xB600
SINP, VLO, VHI, ROWT, ROWB, CELLS = 0xB700, 0xB800, 0xB900, 0xBA00, 0xBB00, 0xBC00
PARTS, ANG = 0xBF00, 0xBF40
DATA = [(0x3000, 0x3900), (0xA0A0, 0xB120), (0xB140, 0xB200)]      # model grids (and after the code)


def shr(a, reg, k):
    for _ in range(k): a.clc(); a.rod(reg)


def zero_test(a, r0, tmp=0x57):           # NZ from bank-0 r0
    a.movrr(tmp, r0); a.an(tmp, 0xFF)


def sign_test(a, r0, tmp=0x57):           # NZ if bank-0 r0 is negative
    a.movrr(tmp, r0); a.an(tmp, 0x80)


def build_code():
    a = Asm(CODE)
    n = [0]

    def L(s):
        n[0] += 1; return f"{s}_{n[0]}"

    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.label("A")
    for r in range(0x68, 0x70): a.ld(r, 0)                   # (stay zero: clear uses them)
    a.ldw(2, F*256 - 1); a.ld(0x64, 128)
    a.label("clrF"); a.stm(0x68, 0x6F, ireg=2); a.sb(0x64, 1); a.jmp("clrF", cc="NZ")
    a.ldw(2, SLOT + 8 - 1); a.stm(0x68, 0x6F, ireg=2)        # the zero record after the slot

    # ---------------------------------------------------------------- matrix
    a.label("matrix")
    a.ldw(0, ANG); a.ldm(0x10, 0x12, ireg=0, bank1=False)    # yaw, elevation, roll
    a.ldw(0, SINP)
    for dst, src, cos in ((0x18, 0x10, 0), (0x19, 0x10, 1), (0x1A, 0x11, 0), (0x1B, 0x11, 1),
                          (0x1C, 0x12, 0), (0x1D, 0x12, 1)):
        mov8(a, 0x1F, src)
        if cos: a.ad(0x1F, 64)
        a.ld_ro(0x40, 0x1F); a.movrr0(dst, 0x40)
    sy, cy, se, ce, sr, cr = 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D

    def mul(x, y, dst=None):                                  # MULS(x, y) -> bank-0 $34 (or dst)
        mov8(a, 0x34, x); mov8(a, 0x35, y); a.cal("smul")
        if dst is not None: mov8(a, dst, 0x34)

    mul(se, sy, 0x2D); mul(se, cy, 0x2E)                       # t1, t2
    t1, t2 = 0x2D, 0x2E
    mul(sy, ce, 0x27); mov8(a, 0x28, se); mul(cy, ce, 0x29)    # v
    # right = (cy cr - t1 sr, ce sr, -sy cr - t2 sr)
    mul(cy, cr, 0x2F); mul(t1, sr); a.movrr(0x57, 0x2F); a.subrr(0x57, 0x34); a.movrr0(0x21, 0x57)
    mul(ce, sr, 0x22)
    mul(sy, cr, 0x2F); mul(t2, sr); a.ld(0x57, 0); a.subrr(0x57, 0x2F); a.subrr(0x57, 0x34); a.movrr0(0x23, 0x57)
    # -up = (t1 cr + cy sr, -ce cr, t2 cr - sy sr)
    mul(t1, cr, 0x2F); mul(cy, sr); a.movrr(0x57, 0x2F); a.addrr(0x57, 0x34); a.movrr0(0x24, 0x57)
    mul(ce, cr); a.ld(0x57, 0); a.subrr(0x57, 0x34); a.movrr0(0x25, 0x57)
    mul(t2, cr, 0x2F); mul(sy, sr); a.movrr(0x57, 0x2F); a.subrr(0x57, 0x34); a.movrr0(0x26, 0x57)

    # ---------------------------------------------------------------- screen tables
    a.label("tables")
    for c in (0, 1):
        for ax in range(3):
            off = S.OFF[c] if ax == c else 0
            lo = TP + 4*ax + 2*c
            mov8(a, 0x34, (0x21, 0x24)[c] + ax); a.ld0(0x35, S.K[ax])
            a.ld(0x50, off & 0xFF); a.ld(0x51, (off >> 8) & 0xFF); a.ld(0x52, off >> 16)
            a.ldw(1, lo*256 - 1); a.ldw(2, (lo + 1)*256 - 1)
            a.cal("tbl")

    # ---------------------------------------------------------------- facing per cell
    a.label("facing")
    for ax in range(3):                                       # VT_a[i] = (i - 15) v_a at VB + 32a + i
        mov8(a, 0x10, 0x27 + ax); a.ld0(0x11, 0)
        sign_test(a, 0x10); k = L("vs"); a.jmp(k, cc="NZ", neg=True); a.ld0(0x11, 0xFF); a.label(k)
        a.ld(0x50, 0); a.ld(0x51, 0); a.ld(0x70, 15)
        k = L("vm"); a.label(k); a.subm(0x50, 0x10, 2); a.sb(0x70, 1); a.jmp(k, cc="NZ")
        a.ldw(1, VB + 32*ax - 1); a.ldw(2, VB + 256 + 32*ax - 1); a.ld(0x70, 31)
        k = L("vt"); a.label(k); a.st_inc(0x50, 1); a.st_inc(0x51, 2); a.addm(0x50, 0x10, 2)
        a.sb(0x70, 1); a.jmp(k, cc="NZ")
    a.ldw(1, CELLS); a.ldw(2, FACE - 1); a.ld(0x70, 0); a.ld0(0x38, 0)
    a.label("cell")
    a.ldm(0x10, 0x12, ireg=1, bank1=False)
    a.ld(0x78, VB >> 8); a.ld_ro(0x50, 0x10); a.ld_ro(0x40, 0x11); a.ld_ro(0x42, 0x12)
    a.ld(0x78, (VB >> 8) + 1); a.ld_ro(0x51, 0x10); a.ld_ro(0x41, 0x11); a.ld_ro(0x43, 0x12)
    a.movrr0(0x18, 0x40); a.movrr0(0x19, 0x41); a.addm(0x50, 0x18, 2)
    a.movrr0(0x18, 0x42); a.movrr0(0x19, 0x43); a.addm(0x50, 0x18, 2)
    a.ld(0x44, 0)
    a.movrr0(0x18, 0x51); sign_test(a, 0x18); a.jmp("cst", cc="NZ")
    a.movrr0(0x19, 0x50); a.movrr(0x57, 0x18); a.orrr(0x57, 0x19); a.an(0x57, 0xFF); a.jmp("cst", cc="NZ", neg=True)
    a.ld(0x44, 0xFF)
    a.label("cst"); a.st_inc(0x44, 2)
    a.sb(0x70, 1); a.jmp("cell", cc="NZ")

    # ---------------------------------------------------------------- part order
    a.label("depth")
    a.ldw(1, PARTS); a.ldw(2, VB + 0x210 - 1); a.ld(0x70, 6)
    a.label("dp")
    a.ldm(0x08, 0x0F, ireg=1, bank1=False)
    a.ld(0x4E, 0); a.ld(0x4F, 0)
    for ax in range(3):
        a.movrr(0x57, 0x08 + ax); a.xr(0x57, 0x80); a.movrr0(0x34, 0x57); mov8(a, 0x35, 0x27 + ax)
        a.cal("smul"); a.addm(0x4E, 0x36, 2)
    a.xr(0x4F, 0x80); a.st_inc(0x4E, 2); a.st_inc(0x4F, 2)   # biased, so unsigned compares work
    a.sb(0x70, 1); a.jmp("dp", cc="NZ")
    a.ldw(2, ORDER - 1); a.ld(0x70, 6)
    a.label("sel")
    a.ld0(0x10, 0xFF); a.ld0(0x11, 0xFF); a.ld0(0x12, 0); a.ld0(0x14, 0)
    a.ldw(0, VB + 0x210); a.ld(0x71, 6)
    a.label("sel2")
    a.ldm(0x50, 0x51, ireg=0)
    a.tsbm(0x50, 0x10, 2); a.jmp("sel3", cc="C", neg=True)
    a.movrr0(0x10, 0x50); a.movrr0(0x11, 0x51); mov8(a, 0x12, 0x14)
    a.label("sel3")
    a.ad(0x14, 1); a.sb(0x71, 1); a.jmp("sel2", cc="NZ")
    a.movrr(0x44, 0x12); a.st_inc(0x44, 2)
    a.movrr(0x57, 0x12); a.addrr(0x57, 0x12); a.sb(0x57, 256 - 0x0F); a.movrr0(0x39, 0x57); a.ld(0x79, (VB + 0x200) >> 8)
    a.ld(0x44, 0xFF); a.st_inc(0x44, 1); a.st_inc(0x44, 1)
    a.sb(0x70, 1); a.jmp("sel", cc="NZ")

    # ---------------------------------------------------------------- parts
    a.ld0(0x26, 0); a.ld(0x75, 6)
    a.label("part")
    a.ldw(0, ORDER); a.ld_ro(0x40, 0x26)                    # p
    a.movrr0(0x18, 0x40); a.addrr(0x40, 0x18); a.movrr0(0x18, 0x40); a.addrr(0x40, 0x18)
    a.movrr0(0x18, 0x40); a.addrr(0x40, 0x18)                # 8p
    a.movrr0(0x38, 0x40); a.ld(0x78, PARTS >> 8)
    a.ldm(0x08, 0x0F, ireg=0, bank1=False)                  # ux uy uz rad ngrids ptr lo, hi, -
    mov8(a, 0x10, 0x08); mov8(a, 0x11, 0x09); mov8(a, 0x12, 0x0A)
    mov8(a, 0x2B, 0x0D); mov8(a, 0x2C, 0x0E); a.movrr(0x76, 0x0C)
    a.ld0(0x27, 0); zero_test(a, 0x26); k = L("k"); a.jmp(k, cc="NZ", neg=True); a.ld0(0x27, 1); a.label(k)
    a.cal("xform")
    # box, on high bytes biased by 96: c0 $41, c1 $42, r0 $43, r1 $44
    for hb, lo_r, hi_r, lim in ((0x51, 0x41, 0x42, 95), (0x53, 0x43, 0x44, S.H)):
        a.movrr0(0x18, hb); a.movrr(0x40, 0x18); a.sb(0x40, 256 - 96); a.movrr0(0x18, 0x40)
        a.movrr(lo_r, 0x18); a.subrr(lo_r, 0x0B); a.sb(lo_r, 96)
        k = L("c0"); a.jmp(k, cc="C", neg=True); a.ld(lo_r, 0); a.label(k)
        a.movrr(hi_r, 0x18); a.addrr(hi_r, 0x0B); a.sb(hi_r, 96); a.jmp("pskip", cc="C")
        a.movrr0(0x19, hi_r); a.movrr(0x57, 0x19); a.sb(0x57, lim)
        k = L("c1"); a.jmp(k, cc="C"); a.ld(hi_r, lim - 1); a.label(k)
        a.movrr0(0x19, lo_r); a.movrr(0x57, 0x19); a.sb(0x57, lim); a.jmp("pskip", cc="C", neg=True)
    # header: kind, nb, nch, pgoff, lo
    mov8(a, 0x13, 0x27)
    a.movrr0(0x18, 0x43); a.movrr(0x45, 0x18); shr(a, 0x45, 3)          # b0
    a.movrr0(0x18, 0x44); a.movrr(0x46, 0x18); shr(a, 0x46, 3)          # r1 >> 3
    a.movrr0(0x18, 0x45); a.subrr(0x46, 0x18); a.sb(0x46, 0xFF); a.movrr0(0x14, 0x46)   # nb
    a.movrr0(0x18, 0x41); a.movrr0(0x19, 0x42); a.movrr(0x46, 0x19); a.subrr(0x46, 0x18)
    a.sb(0x46, 256 - 8); shr(a, 0x46, 3); a.movrr0(0x15, 0x46)          # nch
    a.movrr0(0x19, 0x45); a.movrr(0x46, 0x19); shr(a, 0x46, 1); a.movrr0(0x16, 0x46)   # pgoff
    a.movrr(0x46, 0x19); a.an(0x46, 1); a.ld(0x47, 0)
    k = L("lo"); a.jmp(k, cc="NZ", neg=True); a.ld(0x47, 0x80); a.label(k)
    a.addrr(0x47, 0x18); a.sb(0x47, 0xFF); a.movrr0(0x17, 0x47)          # lo = (b0 & 1) 128 + 1 + c0
    zero_test(a, 0x27); k = L("first"); a.jmp(k, cc="NZ", neg=True)
    a.ld0(0x07, G); a.cal("clear"); a.ld0(0x07, M); a.cal("clear")
    a.label(k)

    # ---------------------------------------------------------------- grids
    a.label("grid")
    mov8(a, 0x39, 0x2B); a.movrr(0x79, 0x2C)
    a.ldm(0x21, 0x23, ireg=1, bank1=False)                  # R*N, (R-1)*N, N
    a.ldw(2, VB - 1); a.movrr(0x70, 0x21)
    a.label("vtx")
    a.ldm(0x10, 0x12, ireg=1, bank1=False); a.cal("xform"); a.stm(0x50, 0x53, ireg=2)
    a.sb(0x70, 1); a.jmp("vtx", cc="NZ")
    a.ldw(2, QC - 1); a.movrr(0x70, 0x23)
    a.label("qz0"); a.st_inc(0x68, 2); a.sb(0x70, 1); a.jmp("qz0", cc="NZ")
    a.ldw(0, FACE); a.movrr(0x70, 0x22)
    a.label("quad")
    a.ldm(0x10, 0x11, ireg=1, bank1=False); a.ld_ro(0x40, 0x10); a.andrr(0x40, 0x11); a.st_inc(0x40, 2)
    a.sb(0x70, 1); a.jmp("quad", cc="NZ")
    a.movrr(0x70, 0x23)
    a.label("qz1"); a.st_inc(0x68, 2); a.sb(0x70, 1); a.jmp("qz1", cc="NZ")
    mov8(a, 0x2B, 0x39); a.movrr0(0x2C, 0x79)                # next grid

    # edges: idx $24; counters (bank 1) $70 all, $71 meridians left, $73 N-1-j, $74 j
    a.ld0(0x24, 0); a.movrr(0x70, 0x21); a.movrr(0x71, 0x22)
    a.movrr(0x73, 0x23); a.sb(0x73, 1); a.ld(0x74, 0)
    a.label("eg")
    a.ldw(0, QC)
    a.ld_ro(0x40, 0x24)
    a.movrr(0x57, 0x24); a.addrr(0x57, 0x23); a.movrr0(0x1C, 0x57)
    a.ld_ro(0x41, 0x1C); a.movrr0(0x1D, 0x41); a.xorrr(0x40, 0x1D); a.an(0x40, 3)
    a.jmp("emer", cc="NZ", neg=True)
    a.movrr0(0x2A, 0x40); mov8(a, 0x28, 0x24)
    a.movrr(0x57, 0x24); a.sb(0x57, 0xFF)
    a.movrr0(0x1F, 0x73); a.movrr(0x46, 0x1F); a.an(0x46, 0xFF); a.jmp("eg1", cc="NZ")
    a.subrr(0x57, 0x23)
    a.label("eg1"); a.movrr0(0x29, 0x57); a.cal("edge")
    a.label("emer")
    a.movrr0(0x1F, 0x71); a.movrr(0x46, 0x1F); a.an(0x46, 0xFF); a.jmp("enx", cc="NZ", neg=True)
    a.sb(0x71, 1)
    a.ldw(0, QC)
    a.movrr(0x57, 0x24); a.addrr(0x57, 0x23); a.movrr0(0x1C, 0x57); a.ld_ro(0x41, 0x1C)
    a.sb(0x57, 1)
    a.movrr0(0x1F, 0x74); a.movrr(0x46, 0x1F); a.an(0x46, 0xFF); a.jmp("eg2", cc="NZ")
    a.addrr(0x57, 0x23)
    a.label("eg2"); a.movrr0(0x1D, 0x57); a.ld_ro(0x40, 0x1D)
    a.movrr0(0x1D, 0x41); a.xorrr(0x40, 0x1D); a.an(0x40, 3); a.jmp("enx", cc="NZ", neg=True)
    a.movrr0(0x2A, 0x40); mov8(a, 0x28, 0x24); mov8(a, 0x29, 0x1C); a.cal("edge")
    a.label("enx")
    a.ad(0x24, 1)
    a.movrr0(0x1F, 0x73); a.movrr(0x46, 0x1F); a.an(0x46, 0xFF); a.jmp("enj", cc="NZ")
    a.movrr(0x73, 0x23); a.sb(0x73, 1); a.ld(0x74, 0); a.jmp("enk")
    a.label("enj"); a.sb(0x73, 1); a.sb(0x74, 0xFF)
    a.label("enk")
    a.sb(0x70, 1); a.jmp("eg", cc="NZ")
    a.sb(0x76, 1); a.jmp("grid", cc="NZ")

    # part done: fill or merge
    zero_test(a, 0x27); a.jmp("pmerge", cc="NZ")
    a.ld0(0x07, F); a.ld0(0x00, 0); a.cal("fill"); a.jmp("pskip")
    a.label("pmerge"); a.cal("merge")
    a.label("pskip")
    a.ad(0x26, 1); a.sb(0x75, 1); a.jmp("part", cc="NZ")
    a.label("done")
    NB.lcd(a)
    a.label("B"); a.jmp("B")

    # ---------------------------------------------------------------- subroutines
    # smul: bank-0 $34 x $35 (signed; smulu: $35 unsigned) -> $36,$37 product, $34 = product >> 7
    a.label("smul")
    a.movrr(0x76, 0x34); a.xorrr(0x76, 0x35)
    a.movrr(0x74, 0x35); sign_test(a, 0x35); a.jmp("sm_a", cc="NZ", neg=True)
    a.ld(0x74, 0); a.subrr(0x74, 0x35); a.jmp("sm_a")
    a.label("smulu")
    a.movrr(0x76, 0x34); a.movrr(0x74, 0x35)
    a.label("sm_a")
    mov8(a, 0x32, 0x34); sign_test(a, 0x34); a.jmp("sm_b", cc="NZ", neg=True)
    a.ld(0x57, 0); a.subrr(0x57, 0x34); a.movrr0(0x32, 0x57)
    a.label("sm_b")
    a.ld0(0x33, 0); a.ld(0x72, 0); a.ld(0x73, 0); a.ld(0x75, 8)
    a.label("sm_l")
    a.clc(); a.rou(0x72); a.rou(0x73); a.rou(0x74); a.jmp("sm_n", cc="C", neg=True)
    a.addm(0x72, 0x32, 2)
    a.label("sm_n"); a.sb(0x75, 1); a.jmp("sm_l", cc="NZ")
    a.an(0x76, 0x80); a.jmp("sm_p", cc="NZ", neg=True)
    a.movrr0(0x32, 0x72); a.movrr0(0x33, 0x73); a.ld(0x72, 0); a.ld(0x73, 0); a.subm(0x72, 0x32, 2)
    a.label("sm_p")
    a.movrr0(0x36, 0x72); a.movrr0(0x37, 0x73)
    a.clc(); a.rou(0x72); a.rou(0x73); a.movrr0(0x34, 0x73)
    a.rtn()

    # tbl: $34 matrix entry, $35 K, bank-1 $50-$52 offset; IY / IZ one below the lo / hi pages
    a.label("tbl")
    a.cal("smulu")
    mov8(a, 0x10, 0x36); mov8(a, 0x11, 0x37); a.ld0(0x12, 0)
    sign_test(a, 0x37); a.jmp("tb_s", cc="NZ", neg=True); a.ld0(0x12, 0xFF)
    a.label("tb_s")
    a.ld(0x70, 128)
    a.label("tb_d"); a.subm(0x50, 0x10, 3); a.sb(0x70, 1); a.jmp("tb_d", cc="NZ")
    a.ld(0x70, 0)
    a.label("tb_u"); a.st_inc(0x51, 1); a.st_inc(0x52, 2); a.addm(0x50, 0x10, 3)
    a.sb(0x70, 1); a.jmp("tb_u", cc="NZ")
    a.rtn()

    # xform: bank-0 $10-$12 (u) -> bank-1 $50,$51 screen x, $52,$53 screen y (8.8)
    a.label("xform")
    a.ld0(0x38, 0)
    for c, (d, tmp) in enumerate(((0x50, 0x18), (0x52, 0x1A))):
        for ax in range(3):
            lo = TP + 4*ax + 2*c
            if ax == 0:
                a.ld(0x78, lo); a.ld_ro(d, 0x10); a.ld(0x78, lo + 1); a.ld_ro(d + 1, 0x10)
            else:
                a.ld(0x78, lo); a.ld_ro(0x40, 0x10 + ax); a.ld(0x78, lo + 1); a.ld_ro(0x41, 0x10 + ax)
                a.movrr0(tmp, 0x40); a.movrr0(tmp + 1, 0x41); a.addm(d, tmp, 2)
    a.rtn()

    # edge: vertices $28, $29, toggles $2A (bit 1 image, bit 0 mask), kind $27
    def vload(v, dst, bank1):
        a.ldw(0, VLO); a.ld_ro(0x44, v); a.ld(0x78, VHI >> 8); a.ld_ro(0x45, v)
        a.movrr0(0x38, 0x44); a.movrr0(0x1F, 0x45); a.movrr(0x78, 0x1F)
        a.ldm(dst, dst + 3, ireg=0, bank1=bank1)

    a.label("edge")
    vload(0x28, 0x18, False); vload(0x29, 0x40, True)        # X0 Y0 in $18-$1B, X1 Y1 in $40-$43
    a.movrr0(0x1C, 0x42); a.movrr0(0x1D, 0x43); a.subm(0x42, 0x1A, 2)   # Y1 -> $1C; dy
    a.movrr0(0x1F, 0x43); sign_test(a, 0x1F); a.jmp("ed_o", cc="NZ", neg=True)
    a.movrr(0x46, 0x28); a.movrr(0x47, 0x29); a.movrr0(0x28, 0x47); a.movrr0(0x29, 0x46); a.jmp("edge")
    a.label("ed_o")
    a.movrr(0x46, 0x1B); a.movrr(0x47, 0x1A); a.sb(0x47, 129); a.jmp("ed_j0", cc="C"); a.sb(0x46, 0xFF)
    a.label("ed_j0")
    a.movrr0(0x10, 0x46); sign_test(a, 0x10); a.jmp("ed_j0b", cc="NZ", neg=True); a.ld(0x46, 0)
    a.label("ed_j0b")
    a.movrr(0x47, 0x1D); a.movrr(0x44, 0x1C); a.sb(0x44, 129); a.jmp("ed_j1", cc="C"); a.sb(0x47, 0xFF)
    a.label("ed_j1")
    a.movrr0(0x10, 0x47); sign_test(a, 0x10); a.jmp("ed_r", cc="NZ")
    a.movrr(0x57, 0x10); a.sb(0x57, 64); a.jmp("ed_j1b", cc="C"); a.ld(0x47, 63)
    a.label("ed_j1b")
    a.movrr0(0x10, 0x46); a.subrr(0x47, 0x10); a.jmp("ed_r", cc="C"); a.an(0x47, 0xFF); a.jmp("ed_r", cc="NZ", neg=True)
    a.movrr0(0x11, 0x47)                                      # j0 $10, n $11
    a.subm(0x40, 0x18, 2); a.movrr0(0x12, 0x41)               # dx; sign in $12
    sign_test(a, 0x12); a.jmp("ed_p", cc="NZ", neg=True)
    a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41); a.ld(0x40, 0); a.ld(0x41, 0); a.subm(0x40, 0x00, 2)
    a.label("ed_p")
    for r in (0x34, 0x35, 0x36, 0x37): a.ld0(r, 0)
    a.movrr0(0x1C, 0x40); a.movrr(0x46, 0x1C); a.movrr0(0x1D, 0x41); a.orrr(0x46, 0x1D); a.an(0x46, 0xFF)
    a.jmp("ed_rec", cc="NZ", neg=True)
    a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41); a.cal("LOG"); a.movrr(0x44, 0x02); a.movrr(0x45, 0x03)
    a.movrr0(0x00, 0x42); a.movrr0(0x01, 0x43); a.cal("LOG")
    mov8(a, 0x1C, 0x02); mov8(a, 0x1D, 0x03); a.subm(0x44, 0x1C, 2)    # D = log |dx| - log dy
    a.movrr(0x57, 0x11); a.sb(0x57, 2); a.jmp("ed_f", cc="C")
    a.movrr0(0x02, 0x44); a.movrr0(0x03, 0x45); a.ad(0x03, 8); a.cal("EXP")
    mov8(a, 0x34, 0x00); mov8(a, 0x35, 0x01)
    a.label("ed_f")
    a.ld(0x42, 0x80); a.movrr(0x43, 0x10); a.subm(0x42, 0x1A, 2)       # fr = j0 256 + 128 - Y0
    a.movrr0(0x1C, 0x42); a.movrr(0x46, 0x1C); a.movrr0(0x1D, 0x43); a.orrr(0x46, 0x1D); a.an(0x46, 0xFF)
    a.jmp("ed_sg", cc="NZ", neg=True)
    a.movrr0(0x00, 0x42); a.movrr0(0x01, 0x43); a.cal("LOG")
    mov8(a, 0x1C, 0x02); mov8(a, 0x1D, 0x03); a.addm(0x44, 0x1C, 2)
    a.movrr0(0x02, 0x44); a.movrr0(0x03, 0x45); a.cal("EXP")
    mov8(a, 0x36, 0x00); mov8(a, 0x37, 0x01)
    a.label("ed_sg")
    sign_test(a, 0x12); a.jmp("ed_rec", cc="NZ", neg=True)
    a.ld(0x44, 0); a.ld(0x45, 0); a.subm(0x44, 0x34, 2); a.movrr0(0x34, 0x44); a.movrr0(0x35, 0x45)
    a.ld(0x46, 0); a.ld(0x47, 0); a.subm(0x46, 0x36, 2); a.movrr0(0x36, 0x46); a.movrr0(0x37, 0x47)
    a.label("ed_rec")
    a.movrr(0x46, 0x18); a.movrr(0x47, 0x19); a.addm(0x46, 0x36, 2)
    a.ld0(0x1E, 127); a.ld0(0x1F, 0); a.addm(0x46, 0x1E, 2)            # X = X0 + off + 127
    a.movrr(0x57, 0x10); a.addrr(0x57, 0x10); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C)
    a.movrr0(0x38, 0x57); a.ld(0x78, ROWT >> 8); a.ldm(0x08, 0x0B, ireg=0, bank1=False)
    mov8(a, 0x0A, 0x11); mov8(a, 0x0C, 0x34); mov8(a, 0x0D, 0x35); a.movrr0(0x0E, 0x46)
    a.ld(0x78, ROWB >> 8); a.ld0(0x38, 0); a.ld_ro(0x44, 0x10); a.movrr0(0x1C, 0x44); a.addrr(0x47, 0x1C)
    a.movrr0(0x0F, 0x47)
    a.ldw(2, SLOT - 1); a.stm(0x08, 0x0F, ireg=2, bank1=False)
    a.movrr(0x57, 0x2A); a.an(0x57, 2); a.jmp("ed_m", cc="NZ", neg=True)
    zero_test(a, 0x27); a.jmp("ed_g", cc="NZ")
    a.ld0(0x07, F); a.jmp("ed_w")
    a.label("ed_g"); a.ld0(0x07, G)
    a.label("ed_w"); a.ldw(1, SLOT); a.cal("walk")
    a.label("ed_m")
    a.movrr(0x57, 0x2A); a.an(0x57, 1); a.jmp("ed_r", cc="NZ", neg=True)
    zero_test(a, 0x27); a.jmp("ed_r", cc="NZ", neg=True)
    a.ld0(0x07, M); a.ldw(1, SLOT); a.cal("walk")
    a.label("ed_r"); a.rtn()

    DN.emit_log(a); DN.emit_exp(a)
    NB.emit_backend(a)
    return a


# ---------------------------------------------------------------- data

def data(parts, labels, view, code_end):
    ent = [labels[f"R{k}"] for k in range(8)]
    rowt = bytes(b for j in range(64) for b in (ent[j & 7] & 0xFF, ent[j & 7] >> 8, 0, j >> 4))
    rowb = bytes(((j >> 3) & 1)*128 for j in range(64))
    cells = bytes(b for nn in S.N15 for b in (nn[0] + 15, nn[1] + 15 + 32, nn[2] + 15 + 64))
    free = [(code_end, 0x9FD0)] + list(DATA)
    blobs, prec = [], b""
    for name, ref, rad, gs in parts:
        g = b"".join(bytes([R*N, (R - 1)*N, N]) + bytes(c for v in vs for c in v) + bytes(c for q in qs for c in q)
                     for R, N, vs, qs in gs)
        k = next(i for i, (lo, hi) in enumerate(free) if hi - lo >= len(g))
        lo, hi = free[k]; free[k] = (lo + len(g), hi)
        blobs.append((lo, g))
        prec += bytes([*ref, rad, len(gs), lo & 0xFF, lo >> 8, 0])
    blobs += [(SINP, bytes(v & 0xFF for v in S.SIN)), (VLO, bytes((4*i) & 0xFF for i in range(256))),
              (VHI, bytes((VB >> 8) + (4*i >> 8) for i in range(256))), (ROWT, rowt), (ROWB, rowb),
              (CELLS, cells), (PARTS, prec), (ANG, bytes(S.angles(view))),
              (DN.LOGM, bytes(DN.M.LOGM)), (DN.EXPM, bytes(v - 256 for v in DN.M.EXPM))]
    blobs += DN.log_tables(labels) + DN.exp_tables(labels)
    return blobs


def build(parts, view):
    a = build_code(); code = a.assemble()
    assert CODE + len(code) <= 0x9FD0, len(code)
    dst = os.path.join(ROOT, "out", "rom-teapot-f"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    extrom.wipe(rom1)
    extrom.place(rom1, [(CODE, code)] + data(parts, a.labels, view, CODE + len(code)))
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code)


SECTIONS = [("A", "clear frame"), ("matrix", "matrix"), ("tables", "tables"), ("tbl", "tables"),
            ("facing", "facing"), ("depth", "order"), ("part", "part setup"), ("grid", "vertices"),
            ("vtx", "vertices"), ("xform", "vertices"), ("quad", "quad codes"), ("eg", "edge loop"),
            ("edge", "segments"), ("LOG", "log/exp"), ("smul", "multiply"), ("done", "LCD copy"),
            ("B", None), ("clear", "clear"), ("fill", "fill"), ("merge", "fill + merge"),
            ("walk", "walk setup"), ("R0", "walk rows"), ("wret", "walk setup")]


def visible(ram):
    return np.array([ram[(b >> 1)*256 + (b & 1)*128 + 1 + x] for b in range(8) for x in range(96)])


def profile(view, parts=None):
    parts = parts or S.model()
    dst, labels, ncode = build(parts, view)
    pf = os.path.join(ROOT, "out", "teapot-fprof.txt")
    cyc, ram = NB.run(dst, labels, pf)
    plan = S.frame(parts, view)
    want = NB.expected(plan)
    ok = np.array_equal(visible(ram), visible(want))
    marks = sorted((labels[l], n) for l, n in SECTIONS)
    per = {}
    for line in open(pf):
        adr, c = line.split(); adr, c = int(adr, 16), int(c)
        if not CODE <= adr < 0xA000: continue
        nm = next((nm for m, nm in reversed(marks) if m <= adr), None)
        if nm: per[nm] = per.get(nm, 0) + c
    return dict(view=view, cycles=cyc, exact=ok, per=per, code=ncode, ram=ram, want=want,
                segs=sum(len(p[5]) + len(p[6]) for p in plan))


if __name__ == "__main__":
    from PIL import Image
    parts = S.model(); shots = []
    views = S.E.VIEWS if len(sys.argv) < 2 else [S.E.VIEWS[int(k)] for k in sys.argv[1:]]
    for v in views:
        r = profile(v, parts)
        per = "  ".join(f"{k} {c/1000:.0f}k" for k, c in sorted(r['per'].items(), key=lambda kv: -kv[1]))
        print(f"{str(v):16s} {r['cycles']:9,} cycles ({910000/r['cycles']:.2f} fps)  exact={r['exact']}  "
              f"{r['segs']} segments, code {r['code']} B | {per}", flush=True)
        shots.append(np.hstack([NB.to_image(r['ram']), np.full((64, 2), 128, np.uint8), NB.to_image(r['want'])]))
    sheet = np.vstack([np.vstack([s, np.full((2, s.shape[1]), 128, np.uint8)]) for s in shots])
    Image.fromarray(sheet).resize((sheet.shape[1]*3, sheet.shape[0]*3), Image.NEAREST).save(
        os.path.join(HERE, "nfront-views.png"))
