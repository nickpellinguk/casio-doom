#!/usr/bin/env python3
"""zonestep.py natively: vertices, clipping, heights and edges.

VTX: vertex id (bank-1 $5F) -> its 16-byte record at VREC + 16 id:
    +0 c (2), +2 z (2), +4 clean, +5 X (2), +7 S (2), +9 log z (2), +11 t (2)
  c, z: one 8-byte add of two-lane corner tables; clean: z >= NEAR, z -+ (c >> 2) > 0; then VCZ:
  log z, X = X0 +- EXP(LOG |c| - lz + LX), S = EXP(L_S - lz).
CLIP: two records (not both clean) -> the side's part within the planes, as two records TRA, TRB with
  their t (FDIV), or none.
YQ: a record, a height h and the edge's other-end height h1 -> y (quarter rows): h moved by t (MULS),
  y = 128 + clamp((S (eye - h) >> 2 + 128) >> 8) (MULS).
EDGE: (ca, ya), (cb, yb) -> the screen's columns: Bresenham (DIV for the step; when it starts left of the
  screen, MULS and FDIV for the first column), y clamped to YMIN..YMAX.

    python3 examples/stellar/zonestepnative.py       # the walk's poses: every side's edges against zonestep.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zonenative as ZN
from zonenative import N, Asm, L, ld16, mov16, add16, sub16, test8, M, neg16
from zonenative import PX, EYH
import zonepolynative as B
from zonepolynative import b1, set_ireg, ld_ptr, st_ptr, CODE, CODE2, POSE
import zonescreennative as SN
import zonescreenflat as F
import zoneportal as ZP
import zonestep as S
from zonescreenbyte import SIDEP, YMIN, YMAX

VIJ = 0x1500                                      # ROM: per vertex id, 8 i and 8 j
VTI, VTJ, VST = 0x5000, 0x5100, 0x5200            # RAM: corner tables (30 x 8 bytes: c lane, z lane); their starts, steps
VREC = 0x5601                                     # RAM: 16 bytes a vertex (from $5601: the record - 1 is a page offset)
TRA, TRB = 0x5B01, 0x5B11                         # RAM: a clipped side's two end records
JP, OPV = 0x5A90, 0x5A92                          # RAM: (test) the job pointer, the output pointer
JOBS, OUT = 0x8100, 0x4000                        # (test) ROM jobs; RAM output

VERTS = sorted({e for sp in F.SIDEP for e in sp[2:4]})
VID = {v: k for k, v in enumerate(VERTS)}


def vtables():
    assert len(VERTS) <= 128
    return [(VIJ, bytes(b for i, j in VERTS for b in (8 * i, 8 * j)))]


def emit_vsetup(a):
    """The corner tables, two lanes an entry: VTI[i] = (CX[i], ZX[i]), VTJ[j] = (CZ[j], ZZ[j]), each lane
    8 T + 2^24 (32-bit): a corner is one 8-byte add, c and z its lanes' bytes 1, 2 (= (T + T') >> 5, the
    bias and the lanes' carries above them)."""
    a.movrr(0x57, ZN.ANG + 1); a.an(0x57, 3); a.sb(0x57, (-(ZN.SINT >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)
    a.movrr(0x78, 0x1D); a.movrr(0x57, ZN.ANG); a.movrr0(0x38, 0x57)
    a.ldm(0x60, 0x60, ireg=0, bank1=True)                                # $60 = sn
    a.movrr(0x57, ZN.ANG + 1); a.sb(0x57, 0xFF); a.an(0x57, 3); a.sb(0x57, (-(ZN.SINT >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)
    a.movrr(0x78, 0x1D); a.movrr(0x57, ZN.ANG); a.movrr0(0x38, 0x57)
    a.ldm(0x61, 0x61, ireg=0, bank1=True)                                # $61 = cs
    a.ld(0x62, 0); a.movrr0(0x1D, 0x60); a.subrr(0x62, 0x1D)            # $62 = -sn
    def x8(r):
        for _ in range(3): a.biu(r); a.rou(r + 1); a.rou(r + 2); a.rou(r + 3)
    for off, p, k in ((0, PX, 0x61), (4, PX, 0x60), (8, ZN.PZ, 0x62), (12, ZN.PZ, 0x61)):
        mov16(a, ZN.T1, p); a.movrr0(ZN.KP, k); a.cal("MUL")             # -(p k)
        a.ld(0x53, 0); a.ld(0x5B, 0); sx = L("sx"); a.bit_i(0x52, 0x80); a.jmp(sx, cc="NZ"); a.ld(0x53, 0xFF)
        a.label(sx); x8(0x50); a.sb(0x53, 0xFF)                          # 8 T + 2^24
        a.ld(0x58, 0); b1(a, 0x59, k); a.ld(0x5A, 0); sk = L("sk"); a.bit_i(0x59, 0x80); a.jmp(sk, cc="NZ")
        a.ld(0x5A, 0xFF); a.ld(0x5B, 0xFF)
        a.label(sk); x8(0x58)                                            # 8 (256 k)
        a.ldw(2, VST + off - 1); a.stm(0x50, 0x53, ireg=2)
        a.ldw(2, VST + 16 + off - 1); a.stm(0x58, 0x5B, ireg=2)
    for t, o in ((VTI, 0), (VTJ, 8)):
        a.ldw(0, VST + o); a.ldm(0x48, 0x4F, ireg=0, bank1=True)
        a.ldw(0, VST + 16 + o); a.ldm(0x00, 0x07, ireg=0, bank1=False)
        a.ldw(2, t - 1); a.ld(0x5E, 30); lp = L("vt"); a.label(lp)
        a.stm(0x48, 0x4F, ireg=2); a.addm(0x48, 0x00, 4); a.addm(0x4C, 0x04, 4)
        a.sb(0x5E, 1); a.jmp(lp, cc="NZ")


def sar2(a, dst, src):                            # bank-0 pair dst = src >> 2 (arithmetic)
    a.movrr(0x40, src); a.movrr(0x41, src + 1)
    for _ in range(2): b1(a, 0x42, 0x41); a.biu(0x42); a.rod(0x41); a.rod(0x40)
    a.movrr0(dst, 0x40); a.movrr0(dst + 1, 0x41)


def emit_vtx(a):
    """VTX: vertex bank-1 $5F -> its record. VCZ: c (bank-1 $49, $4A), z ($4D, $4E), I2 = a record - 1 ->
    the record (clean). Both keep $64..$77, I1."""
    a.label("VTX")
    b1(a, 0x57, 0x5F); a.shl(0x57, 1); a.movrr0(0x38, 0x57); a.ld(0x78, VIJ >> 8); a.ldm(0x5C, 0x5D, ireg=0, bank1=True)
    a.movrr0(0x38, 0x5C); a.ld(0x78, VTI >> 8); a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    a.movrr0(0x38, 0x5D); a.ld(0x78, VTJ >> 8); a.ldm(0x00, 0x07, ireg=0, bank1=False)
    a.addm(0x48, 0x00, 8)                                                        # c: $49, $4A; z: $4D, $4E
    b1(a, 0x60, 0x5F); a.shl(0x60, 4); b1(a, 0x61, 0x5F); a.shr(0x61, 4); a.sb(0x61, (-((VREC - 1) >> 8)) & 0xFF)
    set_ireg(a, 2, 0x60, 0x61); a.stm(0x49, 0x4A, ireg=2); a.stm(0x4D, 0x4E, ireg=2)
    def st(r, k): a.st_io(r, 2, k - 3)
    a.ld0(0x1C, 0); st(0x1C, 11); st(0x1C, 12)                                   # t = 0
    no = L("vn")
    a.bit_i(0x4E, 0x80); a.jmp(no, cc="NZ", neg=True)                           # z < 0
    a.movrr(0x57, 0x4E); a.an(0x57, 0xFF); hz = L("vh"); a.jmp(hz, cc="NZ")
    a.movrr(0x57, 0x4D); a.sb(0x57, M.NEAR); a.jmp(no, cc="C")                   # z < NEAR
    a.label(hz)
    # z - (c >> 2) > 0 and z + (c >> 2) > 0
    a.movrr0(0x08, 0x49); a.movrr0(0x09, 0x4A); sar2(a, 0x0C, 0x08)               # bank 0 $0C:$0D = c >> 2
    a.movrr0(0x0A, 0x4D); a.movrr0(0x0B, 0x4E)                                   # z
    for op_ in ("sub", "add"):
        mov16(a, 0x0E, 0x0A); (sub16 if op_ == "sub" else add16)(a, 0x0E, 0x0C)
        test8(a, 0x0F, 0x80); a.jmp(no, cc="NZ")
        nz = L("vq"); test8(a, 0x0F); a.jmp(nz, cc="NZ"); test8(a, 0x0E); a.jmp(no, cc="NZ", neg=True)
        a.label(nz)
    a.jmp("VC_b")
    a.label(no); a.ld0(0x1C, 0); st(0x1C, 4); a.rtn()
    a.label("VCZ")
    a.stm(0x49, 0x4A, ireg=2); a.stm(0x4D, 0x4E, ireg=2)
    a.label("VC_b")
    # |c| -> $44, $45
    b1(a, 0x44, 0x49); b1(a, 0x45, 0x4A); ps = L("vp"); a.bit_i(0x4A, 0x80); a.jmp(ps, cc="NZ")
    a.movrr0(0x04, 0x49); a.movrr0(0x05, 0x4A); a.ld(0x44, 0); a.ld(0x45, 0); a.subm(0x44, 0x04, 2)
    a.label(ps)
    # log z; L_S - lz, LX - lz
    a.movrr0(0x00, 0x4D); a.movrr0(0x01, 0x4E); a.cal("LOG"); st(0x02, 9); st(0x03, 10)
    a.ld(0x52, S.L_S & 0xFF); a.ld(0x53, S.L_S >> 8); a.subm(0x52, 0x02, 2)
    a.ld(0x62, M.LX & 0xFF); a.ld(0x63, M.LX >> 8); a.subm(0x62, 0x02, 2)
    # X = X0 +- EXP(LOG |c| + LX - lz)
    a.movrr0(0x00, 0x44); a.movrr0(0x01, 0x45); a.ld(0x40, M.X0 & 0xFF); a.ld(0x41, M.X0 >> 8)
    z0, nz = L("vz"), L("vy")
    a.movrr(0x57, 0x44); a.an(0x57, 0xFF); a.jmp(nz, cc="NZ"); a.movrr(0x57, 0x45); a.an(0x57, 0xFF); a.jmp(z0, cc="NZ", neg=True)
    a.label(nz)
    a.cal("LOG"); a.addm(0x62, 0x02, 2); a.movrr0(0x02, 0x62); a.movrr0(0x03, 0x63); a.cal("EXP")
    ng = L("vx"); a.bit_i(0x4A, 0x80); a.jmp(ng, cc="NZ", neg=True); a.addm(0x40, 0x00, 2); a.jmp(z0)
    a.label(ng); a.subm(0x40, 0x00, 2)
    a.label(z0); a.movrr0(0x04, 0x40); a.movrr0(0x05, 0x41); st(0x04, 5); st(0x05, 6)
    # S
    a.movrr0(0x02, 0x52); a.movrr0(0x03, 0x53); a.cal("EXP"); st(0x00, 7); st(0x01, 8)
    a.ld0(0x1C, 1); st(0x1C, 4); a.rtn()


def emit_yq(a):
    """YQ: record at bank-1 $6E:$6F, h bank-0 $20:$21, h1 $22:$23 -> bank-0 $24:$25 = y. (Uses bank 0
    $00..$1F, $26..$2B, bank 1 $40..$5F, I0.)"""
    a.label("YQ")
    set_ireg(a, 0, 0x6E, 0x6F); a.ld_io(0x28, 0, 11); a.ld_io(0x29, 0, 12); a.ld_io(0x2A, 0, 7); a.ld_io(0x2B, 0, 8)
    dn = L("yd")
    test8(a, 0x28); nz = L("yt"); a.jmp(nz, cc="NZ"); test8(a, 0x29); a.jmp(dn, cc="NZ", neg=True)
    a.label(nz)
    mov16(a, 0x10, 0x22); sub16(a, 0x10, 0x20); test8(a, 0x10); a.jmp(nz + "m", cc="NZ"); test8(a, 0x11); a.jmp(dn, cc="NZ", neg=True)
    a.label(nz + "m")
    mov16(a, 0x12, 0x28); a.clc(); a.rodm(0x13, 0x12)                             # t >> 1
    a.cal("MULS"); a.clc(); a.roum(0x14, 0x17); add16(a, 0x20, 0x16)               # h += (h1 - h) (t >> 1) >> 15
    a.label(dn)
    mov16(a, 0x10, EYH); sub16(a, 0x10, 0x20); mov16(a, 0x12, 0x2A); a.cal("MULS")  # S (eye - h)
    for k in range(4): a.movrr(0x48 + k, 0x14 + k)
    a.ld0(0x18, 0); a.ld0(0x19, 2); a.ld0(0x1A, 0); a.ld0(0x1B, 0); a.addm(0x48, 0x18, 4)   # + 512
    for _ in range(2): b1(a, 0x4F, 0x4B); a.biu(0x4F); a.rod(0x4B); a.rod(0x4A); a.rod(0x49)   # >> 10: $49..$4B
    ok, lo, hi = L("yo"), L("yl"), L("yh")
    b1(a, 0x57, 0x4B); a.an(0x57, 0xFF); a.jmp(lo + "n", cc="NZ")
    b1(a, 0x57, 0x4A); a.an(0x57, 0xC0); a.jmp(ok, cc="NZ", neg=True); a.jmp(hi)
    a.label(lo + "n"); a.bit_i(0x4B, 0x80); a.jmp(hi, cc="NZ")
    b1(a, 0x57, 0x4B); a.xr(0x57, 0xFF); a.jmp(lo, cc="NZ")
    b1(a, 0x57, 0x4A); a.an(0x57, 0xC0); a.xr(0x57, 0xC0); a.jmp(ok, cc="NZ", neg=True)
    a.label(lo); a.ld(0x49, 0x00); a.ld(0x4A, 0xC0); a.jmp(ok)
    a.label(hi); a.ld(0x49, 0xFF); a.ld(0x4A, 0x3F)
    a.label(ok); a.movrr0(0x24, 0x49); a.movrr0(0x25, 0x4A); ZN.addi16(a, 0x24, 128); a.rtn()


def emit_clip(a):
    """CLIP: records at bank-1 $68:$69 (A), $6A:$6B (B) -> TRA, TRB and bank-1 $5F = 1, or $5F = 0 (none).
    Planes z - NEAR, z - (c >> 2), z + (c >> 2): tA = max ceil(-fa << 16 / (fb - fa)) over fa < 0, tB likewise."""
    a.label("CLIP")
    for rp, r in ((0x68, 0x20), (0x6A, 0x24)):                                  # ca, za; cb, zb (bank 0)
        set_ireg(a, 0, rp, rp + 1)
        for k in range(4): a.ld_io(r + k, 0, k)
    a.ld(0x64, 0); a.ld(0x65, 0); a.ld(0x66, 0); a.ld(0x67, 0)                  # tA, tB
    none = L("cn")
    for pl in range(3):
        for z_, c_, f in ((0x22, 0x20, 0x28), (0x26, 0x24, 0x2A)):
            mov16(a, f, z_)
            if pl == 0: ZN.addi16(a, f, -M.NEAR)
            else:
                sar2(a, 0x0C, c_)
                (sub16 if pl == 1 else add16)(a, f, 0x0C)
        nb, done = L("cb"), L("cd")
        test8(a, 0x29, 0x80); a.jmp(nb, cc="NZ", neg=True)                       # fa < 0
        test8(a, 0x2B, 0x80); a.jmp(none, cc="NZ")
        for fp, fq, tr in ((0x28, 0x2A, 0x64), (0x2A, 0x28, 0x66)):
            if fp == 0x2A: a.label(nb); test8(a, 0x2B, 0x80); a.jmp(done, cc="NZ", neg=True)
            # q = ceil(-fp << 16 / (fq - fp)): n = (-fp) << 16 + d - 1
            mov16(a, 0x18, fq); sub16(a, 0x18, fp)
            mov16(a, 0x16, fp); neg16(a, 0x16); mov16(a, 0x14, 0x18); ZN.addi16(a, 0x14, -1)
            a.cal("FDIV")
            mx = L("cx"); src = 0x08 | (tr & 7)                                  # (array: same low bits)
            mov16(a, src, 0x10); a.tsbm(tr, src, 2); a.jmp(mx, cc="C", neg=True)     # t >= q: keep (unsigned)
            a.movrr(tr, src); a.movrr(tr + 1, src + 1)
            a.label(mx)
            if fp == 0x28: a.jmp(nb)
        a.label(done)
    # tA + tB >= 65536: none
    a.movrr0(0x08, 0x64); a.movrr0(0x09, 0x65); a.movrr(0x40, 0x08); a.movrr(0x41, 0x09)
    a.movrr0(0x08, 0x66); a.movrr0(0x09, 0x67); a.addm(0x40, 0x08, 2); a.jmp(none, cc="C")
    # the points
    for tr, (cp, zp, cq, zq), rec in ((0x64, (0x20, 0x22, 0x24, 0x26), TRA), (0x66, (0x24, 0x26, 0x20, 0x22), TRB)):
        a.movrr0(0x0C, tr); a.movrr0(0x0D, tr + 1); mov16(a, 0x2C, cp); mov16(a, 0x2A, zp)
        sk = L("ct"); test8(a, 0x0C); a.jmp(sk + "y", cc="NZ"); test8(a, 0x0D); a.jmp(sk, cc="NZ", neg=True)
        a.label(sk + "y")
        for d_, p_, q_ in ((0x2C, cp, cq), (0x2A, zp, zq)):
            mov16(a, 0x10, q_); sub16(a, 0x10, p_); a.movrr0(0x12, tr); a.movrr0(0x13, tr + 1); a.clc(); a.rodm(0x13, 0x12)
            a.cal("MULS"); a.clc(); a.roum(0x14, 0x17); add16(a, d_, 0x16)
        nr = L("cz"); mov16(a, 0x0E, 0x2A); ZN.addi16(a, 0x0E, -M.NEAR); test8(a, 0x0F, 0x80); a.jmp(nr, cc="NZ", neg=True)
        ld16(a, 0x2A, M.NEAR)
        a.label(nr)
        a.label(sk)
        a.movrr(0x49, 0x2C); a.movrr(0x4A, 0x2D); a.movrr(0x4D, 0x2A); a.movrr(0x4E, 0x2B)
        a.ldw(2, rec - 1); a.cal("VCZ")
        a.movrr0(0x0C, tr); a.movrr0(0x0D, tr + 1); a.st_io(0x0C, 2, 11 - 3); a.st_io(0x0D, 2, 12 - 3)
    a.ld(0x5F, 1); a.rtn()
    a.label(none); a.ld(0x5F, 0); a.rtn()


def emit_edge(a):
    """EDGE: bank-0 $20:$21 ca, $22:$23 ya, $24:$25 cb, $26:$27 yb (cb > ca) -> at OPV: the count n of the
    screen's columns, then (n > 0) the first column, then each column's y + $8000 (2 bytes)."""
    a.label("EDGE")
    ld_ptr(a, 0x6E, OPV); set_ireg(a, 2, 0x6E, 0x6F)
    empty = L("ee")
    jneg = lambda r, yes: (test8(a, r + 1, 0x80), a.jmp(yes, cc="NZ"))
    # cb <= 0 or ca >= W: none
    mov16(a, 0x08, 0x24); ZN.addi16(a, 0x08, -1); jneg(0x08, empty)
    mov16(a, 0x08, 0x20); ZN.addi16(a, 0x08, -96); jneg(0x08, empty + "c"); a.jmp(empty)
    a.label(empty + "c")
    # start = max(ca, 0) (bank 1 $6D), k0 = start - ca ($2A:$2B), end = min(cb, 96): n ($6C)
    ld16(a, 0x2A, 0); a.ld(0x6D, 0); p = L("es"); jneg(0x20, p); a.movrr(0x6D, 0x20); a.jmp(p + "d")
    a.label(p); mov16(a, 0x2A, 0x20); neg16(a, 0x2A)
    a.label(p + "d")
    mov16(a, 0x08, 0x24); ZN.addi16(a, 0x08, -96); e = L("ec"); jneg(0x08, e); a.ld(0x6C, 96); a.jmp(e + "d")
    a.label(e); a.movrr(0x6C, 0x24)
    a.label(e + "d"); a.movrr0(0x1C, 0x6D); a.subrr(0x6C, 0x1C)                    # n = end - start
    # dc, dy; q, r = divmod(dy, dc)
    mov16(a, 0x28, 0x24); sub16(a, 0x28, 0x20); sub16(a, 0x26, 0x22)                    # dy -> $26 (DIV, FDIV use $2C)
    mov16(a, 0x14, 0x26); a.ld0(0x16, 0); s = L("eg"); jneg(0x14, s + "n"); a.jmp(s)
    a.label(s + "n"); a.ld0(0x16, 0xFF)
    a.label(s)
    mov16(a, 0x18, 0x28); a.cal("DIV")
    for k in range(4): a.movrr(0x64 + k, 0x10 + k)                                 # q $64:$65, r $66:$67
    # the first column: y0, f = divmod((2 k0 + 1) dy, 2 dc)
    k0 = L("ek")
    mov16(a, 0x18, 0x28); add16(a, 0x18, 0x18)
    test8(a, 0x2A); a.jmp(k0, cc="NZ"); test8(a, 0x2B); a.jmp(k0, cc="NZ")
    mov16(a, 0x14, 0x26); a.ld0(0x16, 0); s = L("eh"); jneg(0x14, s + "n"); a.jmp(s)
    a.label(s + "n"); a.ld0(0x16, 0xFF)
    a.label(s); a.cal("DIV"); a.jmp(k0 + "d")
    a.label(k0)
    mov16(a, 0x10, 0x2A); add16(a, 0x10, 0x10); ZN.addi16(a, 0x10, 1); mov16(a, 0x12, 0x26); a.cal("MULS")
    mov16(a, 0x18, 0x28); add16(a, 0x18, 0x18); a.cal("FDIV")
    a.label(k0 + "d")
    add16(a, 0x10, 0x22)                                                          # y0 + ya
    a.movrr(0x60, 0x10); a.movrr(0x61, 0x11); a.xr(0x61, 0x80)                      # y + $8000
    a.movrr(0x62, 0x12); a.movrr(0x63, 0x13)                                       # f
    # loop registers (bank 0): q $00:$01, 2 r $02:$03, 2 dc $0A:$0B, YMIN $08:$09, YMAX + 1 $10:$11, YMAX $12:$13
    a.movrr0(0x00, 0x64); a.movrr0(0x01, 0x65); a.movrr0(0x02, 0x66); a.movrr0(0x03, 0x67); add16(a, 0x02, 0x02)
    mov16(a, 0x0A, 0x28); add16(a, 0x0A, 0x0A)
    ld16(a, 0x08, (YMIN + 0x8000) & 0xFFFF); ld16(a, 0x10, YMAX + 1 + 0x8000); ld16(a, 0x12, YMAX + 0x8000)
    a.stm(0x6C, 0x6C, ireg=2); a.stm(0x6D, 0x6D, ireg=2)
    lp, st_, nx = L("el"), L("ew"), L("ex")
    a.label(lp)
    a.tsbm(0x60, 0x08, 2); lo = L("elo"); a.jmp(lo, cc="C")
    a.tsbm(0x60, 0x10, 2); hi = L("ehi"); a.jmp(hi, cc="C", neg=True)
    a.stm(0x60, 0x61, ireg=2); a.jmp(st_)
    a.label(lo); a.stm(0x08, 0x09, ireg=2, bank1=False); a.jmp(st_)
    a.label(hi); a.stm(0x12, 0x13, ireg=2, bank1=False)
    a.label(st_)
    a.addm(0x60, 0x00, 2); a.addm(0x62, 0x02, 2); a.tsbm(0x62, 0x0A, 2); a.jmp(nx, cc="C")
    a.subm(0x62, 0x0A, 2); a.sb(0x60, 0xFF); a.jmp(nx, cc="C"); a.sb(0x61, 0xFF)
    a.label(nx); a.sb(0x6C, 1); a.jmp(lp, cc="NZ")
    a.jmp(empty + "r")
    a.label(empty); a.ld(0x6C, 0); a.stm(0x6C, 0x6C, ireg=2)
    a.label(empty + "r"); a.movrr(0x6E, 0x3A); b1(a, 0x6F, 0x7A); st_ptr(a, 0x6E, OPV); a.rtn()


def emit_jobs(a):
    """(test) Per job (ROM): ids E0, E1, edge count, then per edge h0, h1 (the side's end order); $FF ends.
    Out: 1 (projected) or 0; then per edge EDGE's stream (or 0 when cb <= ca)."""
    a.ld(0x60, JOBS & 0xFF); a.ld(0x61, JOBS >> 8); st_ptr(a, 0x60, JP)
    a.ld(0x60, (OUT - 1) & 0xFF); a.ld(0x61, (OUT - 1) >> 8); st_ptr(a, 0x60, OPV)
    a.label("J")
    ld_ptr(a, 0x60, JP); set_ireg(a, 1, 0x60, 0x61); a.ldm(0x70, 0x72, ireg=1, bank1=True)
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); st_ptr(a, 0x60, JP)
    b1(a, 0x57, 0x70); a.xr(0x57, 0xFF); a.jmp("JD", cc="NZ", neg=True)
    for v in (0x70, 0x71): b1(a, 0x5F, v); a.cal("VTX")
    # the records: VREC + 16 id
    for v, rp in ((0x70, 0x68), (0x71, 0x6A)):
        b1(a, rp, v); a.shl(rp, 4); b1(a, rp + 1, v); a.shr(rp + 1, 4); a.sb(rp + 1, (-(VREC >> 8)) & 0xFF); a.sb(rp, 0xFF)
    both, go = L("jb"), L("jg")
    for rp in (0x68, 0x6A):
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x1C, 0, 4); test8(a, 0x1C); a.jmp(both + "c", cc="NZ", neg=True)
    a.jmp(go)
    a.label(both + "c")
    a.cal("CLIP"); b1(a, 0x57, 0x5F); a.an(0x57, 0xFF); a.jmp("JN", cc="NZ", neg=True)
    a.ld(0x68, TRA & 0xFF); a.ld(0x69, TRA >> 8); a.ld(0x6A, TRB & 0xFF); a.ld(0x6B, TRB >> 8)
    a.label(go)
    # left end first: X
    a.ld(0x73, 0)
    set_ireg(a, 0, 0x68, 0x69); a.ld_io(0x20, 0, 5); a.ld_io(0x21, 0, 6)
    set_ireg(a, 0, 0x6A, 0x6B); a.ld_io(0x22, 0, 5); a.ld_io(0x23, 0, 6)
    sw = L("js"); mov16(a, 0x08, 0x22); sub16(a, 0x08, 0x20); test8(a, 0x09, 0x80); a.jmp(sw, cc="NZ", neg=True)
    a.ld(0x73, 1)
    for k in range(2): b1(a, 0x57, 0x68 + k); b1(a, 0x68 + k, 0x6A + k); b1(a, 0x6A + k, 0x57)
    a.label(sw)
    def out1(v): ld_ptr(a, 0x6E, OPV); set_ireg(a, 2, 0x6E, 0x6F); a.ld(0x57, v); a.stm(0x57, 0x57, ireg=2); a.movrr(0x6E, 0x3A); b1(a, 0x6F, 0x7A); st_ptr(a, 0x6E, OPV)
    out1(1)
    a.label("JE")
    a.an(0x72, 0xFF); a.jmp("J", cc="NZ", neg=True); a.sb(0x72, 1)
    ld_ptr(a, 0x60, JP); set_ireg(a, 1, 0x60, 0x61); a.ldm(0x2C, 0x2F, ireg=1, bank1=False)   # h0 $2C:$2D, h1 $2E:$2F
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); st_ptr(a, 0x60, JP)
    ns = L("jn"); a.an(0x73, 0xFF); a.jmp(ns, cc="NZ", neg=True)
    for k in range(2): a.movrr(0x64 + k, 0x2E + k); a.movrr(0x66 + k, 0x2C + k)       # hL, hR -> bank 1 $64, $66
    a.jmp(ns + "d")
    a.label(ns)
    for k in range(2): a.movrr(0x64 + k, 0x2C + k); a.movrr(0x66 + k, 0x2E + k)
    a.label(ns + "d")
    # yL, yR (bank 1 $74..$77)
    for rp, h, h1, dst in ((0x68, 0x64, 0x66, 0x74), (0x6A, 0x66, 0x64, 0x76)):
        b1(a, 0x6E, rp); b1(a, 0x6F, rp + 1)
        a.movrr0(0x20, h); a.movrr0(0x21, h + 1); a.movrr0(0x22, h1); a.movrr0(0x23, h1 + 1)
        a.cal("YQ"); a.movrr(dst, 0x24); a.movrr(dst + 1, 0x25)
    # columns: (X + 8) >> 4 (arithmetic)
    for rp, dst in ((0x68, 0x20), (0x6A, 0x24)):
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x08, 0, 5); a.ld_io(0x09, 0, 6); ZN.addi16(a, 0x08, 8)
        a.movrr(0x40, 0x08); a.movrr(0x41, 0x09)
        for _ in range(4): b1(a, 0x42, 0x41); a.biu(0x42); a.rod(0x41); a.rod(0x40)
        a.movrr0(dst, 0x40); a.movrr0(dst + 1, 0x41)
    a.movrr0(0x22, 0x74); a.movrr0(0x23, 0x75); a.movrr0(0x26, 0x76); a.movrr0(0x27, 0x77)
    z = L("jz"); mov16(a, 0x08, 0x24); sub16(a, 0x08, 0x20); test8(a, 0x09, 0x80); a.jmp(z, cc="NZ")
    test8(a, 0x09); a.jmp(z + "g", cc="NZ"); test8(a, 0x08); a.jmp(z, cc="NZ", neg=True)
    a.label(z + "g"); a.cal("EDGE"); a.jmp("JE")
    a.label(z); out1(0); a.jmp("JE")
    a.label("JN")                                                                 # none: skip the edges
    out1(0)
    ld_ptr(a, 0x60, JP); b1(a, 0x57, 0x72); a.shl(0x57, 2); a.movrr0(0x1C, 0x57); a.addrr(0x60, 0x1C)
    c_ = L("jc"); a.jmp(c_, cc="C", neg=True); a.sb(0x61, 0xFF)
    a.label(c_); st_ptr(a, 0x60, JP); a.jmp("J")
    a.label("JD")


def jobs_of(pose):
    """The pose's sector list: every side (and opening) as a job; and zonestep's expected output stream."""
    tabs = M.frame_tables(*pose[:3]); eyh = pose[3]; Hh = M.HEIGHTS
    SEC = S.sectors(); z0 = ZP.ZONE_OF[(pose[0] >> 8, pose[1] >> 8)]
    nodes = S.parse(SEC[(z0, S.sector(pose[2]))])
    gs = []
    for o, d, g, sd in nodes:
        if d: gs.append(g)
        gs += sd
    out, V = [], {}
    def vertex(E):
        if E not in V: V[E] = S.vertex_of(tabs, E)
        return V[E]
    for g in gs:
        sp = SIDEP[g]; hs = sp[6]; edges = []
        for f in sp[8]:
            lo, hi = f[0], f[1]; lo1, hi1 = (f[2], f[3]) if len(f) > 2 else (lo, hi)
            edges += [(Hh[hs[hi]], Hh[hs[hi1]]), (Hh[hs[lo]], Hh[hs[lo1]])]
        for sl, cond in sp[9]: edges.append((Hh[hs[sl]], Hh[hs[sl]]))
        if sp[7][0] != 255: edges += [(Hh[hs[sp[7][1]]],) * 2, (Hh[hs[sp[7][0]]],) * 2]
        jobs = bytes([VID[sp[2]], VID[sp[3]], len(edges)]) + b"".join(bytes([h0 & 255, h0 >> 8, h1 & 255, h1 >> 8]) for h0, h1 in edges)
        want = bytearray(); out.append((jobs, want))
        p = S.project_side(tabs, g, vertex)
        if p is None: want.append(0); continue
        want.append(1)
        for h0, h1 in edges:
            hL, hR = (h0, h1) if p["orig"] == (0, 1) else (h1, h0)
            yL, yR = S.yq(p["V"][0], eyh, hL, hR), S.yq(p["V"][1], eyh, hR, hL)
            ca, cb = (p["X"][0] + 8) >> 4, (p["X"][1] + 8) >> 4
            if cb <= ca: want.append(0); continue
            e = S.edge((ca, yL), (cb, yR))
            if not e: want.append(0); continue
            want += bytes([len(e), min(e)]) + b"".join(bytes([(y + 0x8000) & 255, (y + 0x8000) >> 8]) for c, y in sorted(e.items()))
    chunks, cj, cw = [], b"", b""                                      # (the output buffer: 4 KB)
    for j, w in out:
        if len(cw) + len(w) > 3800: chunks.append((cj + b"\xFF", cw)); cj, cw = b"", b""
        cj += j; cw += bytes(w)
    return chunks + [(cj + b"\xFF", cw)]


def build(pose, jobs, name="rom-zonestepv"):
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    emit_vsetup(a)
    emit_jobs(a)
    a.label("B"); a.jmp("B")
    emit_vtx(a); emit_yq(a); emit_clip(a); emit_edge(a); SN.emit_arith(a)
    b = Asm(CODE2); B.emit_subs(b)
    a.labels.update(b.labels); b.labels.update(a.labels)
    code, code2 = a.assemble(), b.assemble()
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert JOBS + len(jobs) <= 0xA000
    dst = ZN.make_rom([(CODE, code), (CODE2, code2), (POSE, ZN.pose_bytes([pose])), (JOBS, jobs), (SN.QSQ, SN.qsq_bytes())]
                      + ZN.rom_tables(a.labels) + vtables(), name)
    return dst, a.labels, len(code)


def test(ts):
    ok = True
    for t in ts:
        pose = M.pose(t)
        for ci, (jobs, want) in enumerate(jobs_of(pose)):
            dst, lab, n = build(pose, jobs)
            cyc, d = N.run(dst, lab, ram=(OUT, len(want)))
            got = bytes(d) if d else b""
            bad = next((k for k in range(len(want)) if k >= len(got) or got[k] != want[k]), None)
            ok &= bad is None
            print(f"pose {t} ({ci}): {len(want)} out bytes, {cyc} cycles" + ("" if bad is None else f"; first difference at byte {bad}: got {got[bad:bad + 8].hex()} want {want[bad:bad + 8].hex()}"))
    print("edges exact:", ok)


if __name__ == "__main__":
    test([float(x) for x in sys.argv[1:]] or [i / 10 for i in range(10)])
