#!/usr/bin/env python3
"""The whole teapot frame on the NM-320: front end (nspec.py's integer arithmetic) and back end
(native.py's walk / fill / merge / LCD), measured on fxbench and checked against nspec bit for bit.

From three angle bytes in ROM, per frame:
  matrix (sine table, 8x8 products) -> six 256-entry 16-bit screen tables (additions only)
  -> facing per normal cell -> part order by depth -> per part: screen box, then per grid:
  quad codes, each vertex ring's front arc (from the rows' front runs), and only inside the arcs:
  vertices (3 lookups + 2 adds per coordinate) into RAM, quad codes, then every grid edge once,
  cut into a Bresenham segment (24-bit error term, no division) and walked into the image and mask buffers
  -> fill / merge -> LCD.

RAM: $4000-$4BFF frame, image, mask (native.py); $4C00-$57FF screen tables (lo/hi pages);
$5800-$5BFF vertices (4 bytes each, 256 max); $5C00 quad codes (a zero row before and after);
$5D00 facing per cell. Scratch in the frame's unused band tails: part order at $4070, the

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

F, G, M = NB.F, NB.G, NB.M
CODE = 0x8000
TP = 0x4C                                     # table (c, a): lo page TP + 4a + 2c, hi page + 1
VB, QC, FACE, ARC, ARQ = 0x5800, 0x5C00, 0x5D00, 0x5B80, 0x5BC0
ORDER = 0x4070
ROWT, ROWB, T3LO, T3HI = 0xB200, 0xB500, 0xBA00, 0xBB00                 # row -> walker entry lo / hi / page offset; band base
SINP, VLO, VHI, CELLS = 0xB700, 0xB800, 0xB900, 0xBC00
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
    a.ldm(0x40, 0x45, ireg=1)                                 # R*N, (R-1)*N, N, R, next grid lo, hi
    a.movrr0(0x21, 0x40); a.movrr0(0x22, 0x41); a.movrr0(0x23, 0x42); a.movrr0(0x25, 0x43)
    a.movrr0(0x2B, 0x44); a.movrr0(0x2C, 0x45)
    # quad codes (a zero row before and after)
    a.ldw(2, QC - 1); a.movrr(0x70, 0x23)
    a.label("qz0"); a.st_inc(0x68, 2); a.sb(0x70, 1); a.jmp("qz0", cc="NZ")
    # quad codes row by row, tracking each row's front run: count $45, runs $46, start $47 (bank 1)
    a.ld0(0x2F, 0); a.ldw(0, FACE); a.movrr(0x72, 0x25); a.sb(0x72, 1); a.ld0(0x31, 0)
    a.label("qrow")
    a.ld(0x45, 0); a.ld(0x46, 0); a.ld0(0x1C, 0); a.ld0(0x1D, 0); a.movrr(0x70, 0x23)
    a.label("quad")
    a.ldm(0x10, 0x11, ireg=1, bank1=False); a.ld_ro(0x40, 0x10); a.andrr(0x40, 0x11); a.st_inc(0x40, 2)
    a.an(0x40, 0xFF); a.jmp("qz", cc="NZ", neg=True)
    a.sb(0x45, 0xFF); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp("qz", cc="NZ")
    a.sb(0x46, 0xFF); a.movrr(0x47, 0x1C)
    a.label("qz")
    a.movrr0(0x1D, 0x40); a.ad(0x1C, 1); a.sb(0x70, 1); a.jmp("quad", cc="NZ")
    # row span (vertex form): none -> (0, 0); one cyclic run of c -> (start, c + 1); else (0, N)
    a.movrr0(0x1F, 0x45); zero_test(a, 0x1F); a.jmp("qs_st", cc="NZ", neg=True)
    a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp("qs_1", cc="NZ", neg=True)        # last quad front:
    a.movrr(0x57, 0x3A); a.subrr(0x57, 0x23); a.sb(0x57, 0xFF); a.movrr0(0x1E, 0x57)
    a.ldw(0, QC); a.ld_ro(0x44, 0x1E); a.ldw(0, FACE)        # ... and first quad front: one run less
    a.an(0x44, 0xFF); a.jmp("qs_1", cc="NZ", neg=True); a.sb(0x46, 1)
    a.label("qs_1")
    a.movrr0(0x1E, 0x46); a.movrr(0x57, 0x1E); a.sb(0x57, 1); a.jmp("qs_f", cc="NZ")
    a.sb(0x45, 0xFF); a.jmp("qs_st")
    a.label("qs_f"); a.ld(0x47, 0); a.movrr(0x45, 0x23)
    a.label("qs_st")
    a.ldw(0, ARQ); a.movrr0(0x1E, 0x47); a.movrr(0x44, 0x1E)
    mov8(a, 0x1E, 0x31); a.movrr0(0x1F, 0x45)
    a.cal("qs_put")
    a.ldw(0, FACE); a.ad(0x31, 2)
    a.sb(0x72, 1); a.jmp("qrow", cc="NZ")
    a.movrr(0x70, 0x23)
    a.label("qz1"); a.st_inc(0x68, 2); a.sb(0x70, 1); a.jmp("qz1", cc="NZ")
    mov8(a, 0x08, 0x39); a.movrr0(0x09, 0x79)                # the grid's vertices (ROM)

    # ring arcs: ring i = cyclic hull of row spans i - 1 and i (rows -1 and R - 1 empty)
    a.label("arcs")
    a.ldw(2, ARC - 1); a.ld0(0x31, 0); a.movrr(0x72, 0x25)
    a.ld0(0x2D, 0); a.ld0(0x2E, 0)                            # previous row span
    a.label("ar_ring")
    a.ld0(0x10, 0); a.ld0(0x11, 0)
    a.movrr0(0x1F, 0x72); a.movrr(0x57, 0x1F); a.sb(0x57, 1); a.jmp("ar_h", cc="NZ", neg=True)
    a.ldw(0, ARQ); a.ld_ro(0x40, 0x31); mov8(a, 0x1C, 0x31); a.ad(0x1C, 1); a.ld_ro(0x41, 0x1C)
    a.movrr0(0x10, 0x40); a.movrr0(0x11, 0x41)
    a.label("ar_h")
    a.cal("hull")
    a.st_inc(0x44, 2); a.st_inc(0x45, 2)
    mov8(a, 0x2D, 0x10); mov8(a, 0x2E, 0x11); a.ad(0x31, 2)
    a.sb(0x72, 1); a.jmp("ar_ring", cc="NZ")

    # vertices: each ring's arc, as one or two runs
    a.label("vtx")
    a.ld0(0x2F, 0); a.ld0(0x31, 0); a.movrr(0x72, 0x25)
    a.label("vr")
    a.ldw(0, ARC); a.ld_ro(0x44, 0x31); mov8(a, 0x1C, 0x31); a.ad(0x1C, 1); a.ld_ro(0x45, 0x1C)
    a.movrr0(0x1D, 0x45); zero_test(a, 0x1D); a.jmp("vnx", cc="NZ", neg=True)
    a.movrr(0x46, 0x23); a.movrr0(0x1F, 0x44); a.subrr(0x46, 0x1F); a.movrr0(0x1E, 0x46)   # N - s
    a.movrr(0x57, 0x2F); a.addrr(0x57, 0x1F); a.movrr0(0x1C, 0x57)                      # base + s
    a.movrr(0x47, 0x1D); a.subrr(0x47, 0x1E); a.jmp("vle", cc="C"); a.an(0x47, 0xFF); a.jmp("vle", cc="NZ", neg=True)
    a.movrr0(0x33, 0x47); a.movrr(0x70, 0x1E); a.cal("xspan")
    mov8(a, 0x1C, 0x2F); a.movrr(0x70, 0x33); a.cal("xspan"); a.jmp("vnx")
    a.label("vle"); a.movrr(0x70, 0x1D); a.cal("xspan")
    a.label("vnx")
    a.movrr(0x57, 0x2F); a.addrr(0x57, 0x23); a.movrr0(0x2F, 0x57); a.ad(0x31, 2)
    a.sb(0x72, 1); a.jmp("vr", cc="NZ")

    # edges, ring by ring over each arc: idx $24; bank 1: $70 count, $73 N-1-j, $74 j, $72 rings left
    a.label("edges")
    a.ld0(0x2F, 0); a.ld0(0x31, 0); a.movrr(0x72, 0x25)
    a.label("er")
    a.ldw(0, ARC); a.ld_ro(0x44, 0x31); mov8(a, 0x1C, 0x31); a.ad(0x1C, 1); a.ld_ro(0x70, 0x1C)
    a.movrr0(0x1D, 0x70); zero_test(a, 0x1D); a.jmp("enr", cc="NZ", neg=True)
    a.movrr0(0x1F, 0x44); a.movrr(0x57, 0x2F); a.addrr(0x57, 0x1F); a.movrr0(0x24, 0x57)
    a.movrr(0x74, 0x1F); a.movrr(0x73, 0x23); a.sb(0x73, 1); a.subrr(0x73, 0x1F)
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
    a.movrr0(0x1F, 0x72); a.movrr(0x46, 0x1F); a.sb(0x46, 1); a.jmp("enx", cc="NZ", neg=True)   # last ring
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
    a.movrr(0x73, 0x23); a.sb(0x73, 1); a.ld(0x74, 0); mov8(a, 0x24, 0x2F); a.jmp("enk")
    a.label("enj"); a.sb(0x73, 1); a.sb(0x74, 0xFF)
    a.label("enk")
    a.sb(0x70, 1); a.jmp("eg", cc="NZ")
    a.label("enr")
    a.movrr(0x57, 0x2F); a.addrr(0x57, 0x23); a.movrr0(0x2F, 0x57); a.ad(0x31, 2)
    a.sb(0x72, 1); a.jmp("er", cc="NZ")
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

    # qs_put: ARQ[$1E] = bank-1 $44 (start), ARQ[$1E + 1] = $1F (length); IZ kept
    a.label("qs_put")
    a.movrr(0x42, 0x3A); a.movrr0(0x1C, 0x7A); a.movrr(0x43, 0x1C)
    a.movrr(0x57, 0x1E); a.sb(0x57, 256 - ((ARQ & 0xFF) - 1)); a.movrr0(0x3A, 0x57); a.ld(0x7A, ARQ >> 8)
    a.st_inc(0x44, 2); a.movrr(0x44, 0x1F); a.st_inc(0x44, 2)
    a.movrr0(0x3A, 0x42); a.movrr0(0x1C, 0x43); a.movrr(0x7A, 0x1C)
    a.rtn()

    # hull: cyclic hull of spans ($2D start, $2E length) and ($10, $11) over N -> bank-1 $44, $45
    a.label("hull")
    zero_test(a, 0x2E); a.jmp("hl_b", cc="NZ")
    a.movrr(0x44, 0x10); a.movrr(0x45, 0x11); a.rtn()
    a.label("hl_b")
    zero_test(a, 0x11); a.jmp("hl_c", cc="NZ")
    a.movrr(0x44, 0x2D); a.movrr(0x45, 0x2E); a.rtn()
    a.label("hl_c")
    for (s1, l1, s2, l2, dst) in ((0x2D, 0x2E, 0x10, 0x11, 0x46), (0x10, 0x11, 0x2D, 0x2E, 0x47)):
        k = L("hd")
        a.movrr(dst, s2); a.subrr(dst, s1); a.jmp(k, cc="C", neg=True); a.addrr(dst, 0x23)   # d = (s2 - s1) mod N
        a.label(k); a.addrr(dst, l2)                                                          # d + L2
        k = L("hm"); a.movrr0(0x1F, dst); a.movrr(0x57, 0x1F); a.subrr(0x57, l1); a.jmp(k, cc="C", neg=True)
        a.movrr(dst, l1)                                                                      # max(L1, d + L2)
        a.label(k)
    a.movrr0(0x1E, 0x46); a.movrr0(0x1F, 0x47); a.movrr(0x57, 0x1F); a.subrr(0x57, 0x1E)
    a.jmp("hl_2", cc="C")
    a.movrr(0x44, 0x2D); a.movrr(0x45, 0x1E); a.jmp("hl_n")
    a.label("hl_2"); a.movrr(0x44, 0x10); a.movrr(0x45, 0x1F)
    a.label("hl_n")
    a.movrr0(0x1F, 0x45); a.movrr(0x57, 0x1F); a.subrr(0x57, 0x23); a.jmp("hl_r", cc="C")
    a.ld(0x44, 0); a.movrr(0x45, 0x23)
    a.label("hl_r"); a.rtn()

    # xspan: transform $70 vertices from index $1C (ROM base $08,$09) into the vertex buffer
    a.label("xspan")
    a.ldw(0, T3LO); a.ld_ro(0x40, 0x1C); a.ld(0x78, T3HI >> 8); a.ld_ro(0x41, 0x1C); a.addm(0x40, 0x08, 2)
    a.movrr0(0x39, 0x40); a.movrr0(0x1F, 0x41); a.movrr(0x79, 0x1F)
    a.ldw(0, VLO); a.ld_ro(0x40, 0x1C); a.ld(0x78, VHI >> 8); a.ld_ro(0x41, 0x1C)
    a.sb(0x40, 1); a.jmp("xs_1", cc="C", neg=True); a.sb(0x41, 1)
    a.label("xs_1"); a.movrr0(0x3A, 0x40); a.movrr0(0x1F, 0x41); a.movrr(0x7A, 0x1F)
    a.label("xs_l")
    a.ldm(0x10, 0x12, ireg=1, bank1=False); a.cal("xform"); a.stm(0x50, 0x53, ireg=2)
    a.sb(0x70, 1); a.jmp("xs_l", cc="NZ")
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
    a.subm(0x40, 0x18, 2); a.subm(0x42, 0x1A, 2)              # dx, dy
    a.movrr0(0x1F, 0x43); sign_test(a, 0x1F); a.jmp("ed_o", cc="NZ", neg=True)
    a.addm0(0x18, 0x40, 2); a.addm0(0x1A, 0x42, 2)           # upward: start at the other end
    for r in (0x00, 0x01, 0x02, 0x03): a.movrr0(r, 0x40 + r)
    for r in (0x40, 0x41, 0x42, 0x43): a.ld(r, 0)
    a.subm(0x40, 0x00, 2); a.subm(0x42, 0x02, 2)
    a.label("ed_o")
    # j0 = hi(Y0 + 127) in $46, j1 = hi(Y0 + dy + 127) in $47
    a.movrr(0x46, 0x1B); a.movrr(0x47, 0x1A); a.sb(0x47, 129); a.jmp("ed_j0", cc="C"); a.sb(0x46, 0xFF)
    a.label("ed_j0")
    a.movrr(0x44, 0x1A); a.movrr(0x45, 0x1B); a.movrr0(0x1C, 0x42); a.movrr0(0x1D, 0x43)
    a.addm(0x44, 0x1C, 2)                                     # Y1
    a.movrr0(0x1D, 0x45); a.movrr(0x47, 0x1D); a.sb(0x44, 129); a.jmp("ed_j1", cc="C"); a.sb(0x47, 0xFF)
    a.label("ed_j1")
    a.movrr0(0x10, 0x46); a.movrr0(0x11, 0x47)
    a.movrr(0x57, 0x10); a.an(0x57, 0x80); a.jmp("ed_cl", cc="NZ")
    a.movrr(0x57, 0x11); a.an(0x57, 0xC0); a.jmp("ed_cl", cc="NZ")
    a.subrr(0x47, 0x10); a.jmp("ed_r", cc="C"); a.an(0x47, 0xFF); a.jmp("ed_r", cc="NZ", neg=True)
    a.ld0(0x2E, 0); a.jmp("ed_n")
    a.label("ed_cl")                                          # clipped: j0c $10, skipped rows $2E
    a.ld0(0x2E, 0); sign_test(a, 0x10); a.jmp("ed_c1", cc="NZ", neg=True)
    a.ld(0x57, 0); a.subrr(0x57, 0x10); a.movrr0(0x2E, 0x57); a.ld0(0x10, 0)
    a.label("ed_c1")
    sign_test(a, 0x11); a.jmp("ed_r", cc="NZ")
    a.movrr(0x57, 0x11); a.sb(0x57, 64); a.jmp("ed_c2", cc="C"); a.ld(0x47, 63)
    a.label("ed_c2")
    a.subrr(0x47, 0x10); a.jmp("ed_r", cc="C"); a.an(0x47, 0xFF); a.jmp("ed_r", cc="NZ", neg=True)
    a.label("ed_n")
    a.movrr0(0x0A, 0x47)                                      # rows
    a.ld0(0x1C, 0); a.movrr0(0x1D, 0x42); a.movrr0(0x1E, 0x43)          # D = 256 dy
    a.movrr0(0x34, 0x42); a.movrr0(0x35, 0x43); a.ld0(0x36, 0)          # dy for the start product
    a.movrr0(0x12, 0x41); a.ld0(0x0D, 0xFF)                   # dx sign; column step +1
    a.movrr(0x48, 0x18); a.xr(0x48, 0x80); a.an(0x48, 0xF0); a.clc(); a.rod(0x48)    # a << 3
    sign_test(a, 0x12); a.jmp("ed_p", cc="NZ", neg=True)
    a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41); a.ld(0x40, 0); a.ld(0x41, 0); a.subm(0x40, 0x00, 2)
    a.ld0(0x0D, 1); a.movrr0(0x1F, 0x48); a.ld(0x48, 0x80); a.subrr(0x48, 0x1F)       # (16 - a) << 3
    a.label("ed_p")
    a.ld0(0x04, 0); a.movrr0(0x05, 0x40); a.movrr0(0x06, 0x41)                       # A = 256 |dx|
    a.movrr0(0x3C, 0x40); a.movrr0(0x3D, 0x41); a.ld0(0x3E, 0)                       # |dx| for the product
    a.movrr(0x4B, 0x19); a.movrr(0x45, 0x18); a.sb(0x45, 0x80); a.jmp("ed_c", cc="C"); a.sb(0x4B, 0xFF)
    a.label("ed_c")                                           # column $4B
    a.ld(0x49, 0x80); a.subrr(0x49, 0x1A); a.an(0x49, 0xF0); a.clc(); a.rod(0x49)    # f << 3
    # e = 16 (a' dy + f |dx|): five shift-add steps on both nibbles
    a.ld(0x44, 0); a.ld(0x45, 0); a.ld(0x46, 0)
    for k in range(5):
        if k: a.clc(); a.rou(0x44); a.rou(0x45); a.rou(0x46)
        a.rou(0x48); a.jmp(f"mw{k}a", cc="C", neg=True); a.addm(0x44, 0x34, 3)
        a.label(f"mw{k}a")
        a.rou(0x49); a.jmp(f"mw{k}b", cc="C", neg=True); a.addm(0x44, 0x3C, 3)
        a.label(f"mw{k}b")
    for _ in range(4): a.clc(); a.rou(0x44); a.rou(0x45); a.rou(0x46)
    sign_test(a, 0x12); a.jmp("ed_e", cc="NZ", neg=True)
    a.ld0(0x34, 1); a.ld0(0x35, 0); a.subm(0x44, 0x34, 3)
    a.label("ed_e"); a.cal("norm")
    zero_test(a, 0x2E); a.jmp("ed_sd", cc="NZ", neg=True)
    a.label("ed_sk")
    a.addm(0x44, 0x04, 3); a.cal("norm"); a.movrr(0x57, 0x2E); a.sb(0x57, 1); a.movrr0(0x2E, 0x57)
    a.an(0x57, 0xFF); a.jmp("ed_sk", cc="NZ")
    a.label("ed_sd")
    a.movrr0(0x3C, 0x44); a.movrr0(0x3D, 0x45); a.movrr0(0x3E, 0x46)
    # entry, page offset, band base, by j0c ($10)
    a.ld0(0x38, 0)
    a.ld(0x78, ROWT >> 8); a.ld_ro(0x44, 0x10); a.movrr0(0x08, 0x44)
    a.ld(0x78, (ROWT >> 8) + 1); a.ld_ro(0x44, 0x10); a.movrr0(0x09, 0x44)
    a.ld(0x78, (ROWT >> 8) + 2); a.ld_ro(0x44, 0x10); a.movrr0(0x0B, 0x44)
    a.ld(0x78, ROWB >> 8); a.ld_ro(0x44, 0x10); a.movrr0(0x1F, 0x44); a.addrr(0x4B, 0x1F)
    a.movrr0(0x0C, 0x4B)
    a.movrr(0x57, 0x2A); a.an(0x57, 2); a.jmp("ed_m", cc="NZ", neg=True)
    zero_test(a, 0x27); a.jmp("ed_g", cc="NZ")
    a.ld0(0x07, F); a.jmp("ed_w")
    a.label("ed_g"); a.ld0(0x07, G)
    a.label("ed_w"); a.cal("walk")
    a.label("ed_m")
    a.movrr(0x57, 0x2A); a.an(0x57, 1); a.jmp("ed_r", cc="NZ", neg=True)
    zero_test(a, 0x27); a.jmp("ed_r", cc="NZ", neg=True)
    a.ld0(0x07, M); a.cal("walk")
    a.label("ed_r"); a.rtn()

    # norm: while e ($44-$46) >= D ($1C-$1E): e -= D, column ($4B) -= step ($0D)
    a.label("norm")
    a.tsbm(0x44, 0x1C, 3); a.jmp("nm_r", cc="C")
    a.subm(0x44, 0x1C, 3); a.subrr(0x4B, 0x0D); a.jmp("norm")
    a.label("nm_r"); a.rtn()

    # walk: one segment. Entry $08,$09, rows $0A, page offset $0B, column + base $0C, step $0D,
    # e $3C-$3E, A $04-$06, D $1C-$1E; buffer page base $07. Each row: toggle, e += A, normalise.
    a.label("walk")
    a.movrr(0x4C, 0x3C); a.movrr(0x4D, 0x3D); a.movrr(0x4E, 0x3E); a.movrr(0x55, 0x0C); a.movrr(0x5E, 0x0A)
    a.movrr(0x78, 0x0B); a.addrr(0x78, 0x07); a.movrr(0x7A, 0x0B); a.addrr(0x7A, 0x07)
    a.ld0(0x38, 1); a.movrr(0x5D, 0x09); a.ijmp(0x08, 0x5D)
    for k in range(8):
        a.label(f"R{k}")
        a.movrr0(0x3A, 0x55); a.ld_ro(0x58, 0x3A); a.xr(0x58, NB.BIT[k]); a.st_inc(0x58, 2)
        a.addm(0x4C, 0x04, 3)
        a.label(f"W{k}"); a.tsbm(0x4C, 0x1C, 3); a.jmp(f"V{k}", cc="C")
        a.subm(0x4C, 0x1C, 3); a.subrr(0x55, 0x0D); a.jmp(f"W{k}")
        a.label(f"V{k}"); a.sb(0x5E, 1); a.jmp("wret", cc="NZ", neg=True)
    a.sb(0x55, 0x80)
    a.movrr0(0x0E, 0x55); a.movrr(0x57, 0x0E); a.an(0x57, 0x80); a.jmp("R0", cc="NZ")
    a.sb(0x78, 0xFF); a.sb(0x7A, 0xFF); a.jmp("R0")
    a.label("wret"); a.rtn()

    NB.emit_backend(a, walk=False)
    return a


# ---------------------------------------------------------------- data

def data(parts, labels, view, code_end):
    ent = [labels[f"R{k}"] for k in range(8)]
    rowt = bytes([ent[j & 7] & 0xFF for j in range(64)] + [0]*192 + [ent[j & 7] >> 8 for j in range(64)] + [0]*192
                 + [j >> 4 for j in range(64)])
    rowb = bytes(((j >> 3) & 1)*128 for j in range(64))
    cells = bytes(b for nn in S.N15 for b in (nn[0] + 15, nn[1] + 15 + 32, nn[2] + 15 + 64))
    free = [(code_end, 0x9FD0)] + list(DATA)
    blobs, prec = [], b""
    for name, ref, rad, gs in parts:
        size = sum(6 + 3*R*N + 2*(R - 1)*N for R, N, vs, qs in gs)
        k = next(i for i, (lo, hi) in enumerate(free) if hi - lo >= size)
        lo, hi = free[k]; free[k] = (lo + size, hi)
        g = b""
        for R, N, vs, qs in gs:
            nxt = lo + len(g) + 6 + 3*R*N + 2*(R - 1)*N
            g += bytes([R*N, (R - 1)*N, N, R, nxt & 0xFF, nxt >> 8]) + bytes(c for q in qs for c in q) + bytes(c for v in vs for c in v)
        blobs.append((lo, g))
        prec += bytes([*ref, rad, len(gs), lo & 0xFF, lo >> 8, 0])
    blobs += [(SINP, bytes(v & 0xFF for v in S.SIN)), (VLO, bytes((4*i) & 0xFF for i in range(256))),
              (VHI, bytes((VB >> 8) + (4*i >> 8) for i in range(256))),
              (T3LO, bytes((3*i) & 0xFF for i in range(256))), (T3HI, bytes(3*i >> 8 for i in range(256))), (ROWT, rowt), (ROWB, rowb),
              (CELLS, cells), (PARTS, prec), (ANG, bytes(S.angles(view)))]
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
            ("facing", "facing"), ("depth", "order"), ("part", "part setup"), ("grid", "quad codes"), ("arcs", "arcs"), ("qs_put", "arcs"), ("hull", "arcs"), ("vtx", "vertices"), ("xspan", "vertices"), ("xform", "vertices"), ("quad", "quad codes"), ("edges", "edge loop"),
            ("edge", "segments"), ("norm", "segments"), ("walk", "walk setup"), ("smul", "multiply"), ("done", "LCD copy"),
            ("B", None), ("clear", "clear"), ("fill", "fill"), ("merge", "fill + merge"),
            ("R0", "walk rows"), ("wret", "walk setup")]


def visible(ram):
    return np.array([ram[(b >> 1)*256 + (b & 1)*128 + 1 + x] for b in range(8) for x in range(96)])


def profile(view, parts=None):
    parts = parts or S.model()
    dst, labels, ncode = build(parts, view)
    pf = os.path.join(ROOT, "out", "teapot-fprof.txt")
    cyc, ram = NB.run(dst, labels, pf)
    plan = S.frame(parts, view)
    want = S.expected(plan)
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
