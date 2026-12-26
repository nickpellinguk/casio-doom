#!/usr/bin/env python3
"""Native zonescreenflat.py for the NM-320: windows and faces as convex screen polygons.

The tree walk, side projection (SPROJ), fill pass and LCD are zonepolynative.py's. New here:
  MUL88 / MULS   signed 16 x 16-bit products by quarter squares (table in ROM at QSQ);
  FDIV           floor(n / d): n signed 32-bit, d 16-bit > 0 -> quotient (16) and remainder;
  YPT, QUAD      a height's y at a side's end; a face's (or opening's) quad;
  CLIPW          Sutherland-Hodgman against a window, CLIPS a segment, COLR a column's range;
  EDGE           an edge's rows column by column (one FDIV to start, one for the step), for toggles
                 and (in the finish) crease pixels.
RAM: windows per depth at WINB + 128 d (n, then n points of x, y: 2 bytes each); clip buffers; crease
segments and corner spans for the finish.

    python3 examples/stellar/zonescreennative.py arith    # MULS, FDIV on random values
    python3 examples/stellar/zonescreennative.py frame    # whole frames against zonescreenflat.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zonenative as ZN
from zonenative import N, Asm, L, ld16, mov16, add16, sub16, test8, M, add24, sub24, mov24, ld24, neg24, jneg24, jzero24
from zonenative import jlt16, jpos, jzero
import zonepolynative as B
from zonepolynative import b1, ld_ptr, st_ptr, set_ireg, CODE, CODE2
import zonescreenflat as F

QSQ = 0x0800                                     # ROM (data reads below $1800 are fine): n n / 4 for n < 512: low bytes (2 pages), then high bytes


def qsq_bytes(): return bytes((n * n // 4) & 0xFF for n in range(512)) + bytes((n * n // 4) >> 8 for n in range(512))


def S(r): return 0x40 | (r & 7)


def neg32(a, r):                                 # bank-0 r..r+3 = -itself
    s_ = S(r)
    for k in range(4): a.ld(s_ + k, 0)
    a.subm(s_, r, 4)
    for k in range(4): a.movrr0(r + k, s_ + k)


def neg16b(a, r):                                # bank-0 pair = -itself
    s_ = S(r); a.ld(s_, 0); a.ld(s_ + 1, 0); a.subm(s_, r, 2); a.movrr0(r, s_); a.movrr0(r + 1, s_ + 1)


def jneg16(a, r, yes): test8(a, r + 1, 0x80); a.jmp(yes, cc="NZ")


def rd(a, r):                                     # bank-1 r <- the record byte at CURP; CURP += 1
    ld_ptr(a, 0x60, CURP); a.movrr0(0x38, 0x60); a.movrr0(0x1D, 0x61); a.movrr(0x78, 0x1D)
    a.ldm(r, r, ireg=0, bank1=True); a.movrr(0x60, 0x38); b1(a, 0x61, 0x78); st_ptr(a, 0x60, CURP)


def emit_arith(a):
    # MUL88: bank-1 $5E:$5F = $5C * $5D (unsigned bytes) = q($5C + $5D) - q(|$5C - $5D|). (Uses $57, $1E, $1F, I0.)
    a.label("MUL88")
    a.movrr0(0x00, 0x5D); a.ld0(0x01, 0)
    b1(a, 0x48, 0x5C); a.ld(0x49, QSQ >> 8); a.addm(0x48, 0x00, 2)
    a.movrr0(0x38, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x78, 0x1D); a.ldm(0x5E, 0x5E, ireg=0, bank1=True)
    a.movrr0(0x38, 0x48); a.movrr(0x78, 0x1D); a.sb(0x78, 0xFE); a.ldm(0x5F, 0x5F, ireg=0, bank1=True)
    ab = L("ma"); b1(a, 0x57, 0x5C); a.subrr(0x57, 0x00); a.jmp(ab, cc="C", neg=True); a.cmp(0x57)
    a.label(ab); a.movrr0(0x38, 0x57); a.ld(0x78, QSQ >> 8); a.ldm(0x1E, 0x1E, ireg=0, bank1=False)
    a.movrr0(0x38, 0x57); a.ld(0x78, (QSQ >> 8) + 2); a.ldm(0x1F, 0x1F, ireg=0, bank1=False)
    a.subm(0x5E, 0x1E, 2); a.rtn()
    # MULS: bank-0 $14..$17 = $10:$11 * $12:$13 (signed). (Uses $18..$1A, $1E, $1F, bank-1 $40.., $56..$5F, I0.)
    a.label("MULS")
    a.ld(0x56, 0)
    for r in (0x10, 0x12):
        p = L("mp"); test8(a, r + 1, 0x80); a.jmp(p, cc="NZ", neg=True); a.xr(0x56, 1)
        neg16b(a, r)
        a.label(p)
    a.movrr(0x58, 0x10); a.movrr(0x59, 0x11); a.movrr(0x5A, 0x12); a.movrr(0x5B, 0x13)
    b1(a, 0x5C, 0x58); b1(a, 0x5D, 0x5A); a.cal("MUL88")
    a.movrr0(0x14, 0x5E); a.movrr0(0x15, 0x5F); a.ld0(0x16, 0); a.ld0(0x17, 0)
    for x, y_, at in ((0x58, 0x5B, 1), (0x59, 0x5A, 1), (0x59, 0x5B, 2)):
        sk = L("mz")
        b1(a, 0x57, x); a.an(0x57, 0xFF); a.jmp(sk, cc="NZ", neg=True)
        b1(a, 0x57, y_); a.an(0x57, 0xFF); a.jmp(sk, cc="NZ", neg=True)
        b1(a, 0x5C, x); b1(a, 0x5D, y_); a.cal("MUL88")
        a.movrr0(0x18, 0x5E); a.movrr0(0x19, 0x5F); a.ld0(0x1A, 0)
        if at == 1: add24(a, 0x15, 0x18)
        else: add16(a, 0x16, 0x18)
        a.label(sk)
    dn = L("md"); a.an(0x56, 0xFF); a.jmp(dn, cc="NZ", neg=True); neg32(a, 0x14)
    a.label(dn); a.rtn()
    # SMB: bank-0 $14..$17 = bank-1 $5C (signed byte) * bank-0 $12:$13 (signed). Unsigned |a| * b,
    # less |a| << 16 when b < 0, then the sign of a. (Uses $56, $58, $59, $5C..$5F and MUL88's.)
    a.label("SMB")
    a.ld(0x56, 0); p = L("bp"); a.bit_i(0x5C, 0x80); a.jmp(p, cc="NZ"); a.ld(0x56, 1); a.xr(0x5C, 0xFF); a.sb(0x5C, 0xFF)
    a.label(p)
    a.movrr(0x5D, 0x12); a.cal("MUL88"); b1(a, 0x58, 0x5E); b1(a, 0x59, 0x5F)
    a.movrr(0x5D, 0x13); g = L("bg"); a.an(0x5D, 0xFF); a.jmp(g, cc="NZ")
    a.movrr0(0x14, 0x58); a.movrr0(0x15, 0x59); a.ld0(0x16, 0); a.ld0(0x17, 0); a.jmp(g + "s")
    a.label(g); a.cal("MUL88"); a.movrr0(0x16, 0x59); a.ld0(0x17, 0); a.addm(0x5E, 0x16, 2)
    a.bit_i(0x5D, 0x80); a.jmp(g + "p", cc="NZ"); a.movrr0(0x1C, 0x5C); a.subrr(0x5F, 0x1C)
    a.label(g + "p")
    a.movrr0(0x14, 0x58); a.movrr0(0x15, 0x5E); a.movrr0(0x16, 0x5F); a.ld0(0x17, 0)
    a.bit_i(0x5F, 0x80); a.jmp(g + "s", cc="NZ"); a.ld0(0x17, 0xFF)
    a.label(g + "s"); a.an(0x56, 0xFF); a.jmp(g + "d", cc="NZ", neg=True); neg32(a, 0x14)
    a.label(g + "d"); a.rtn()
    # FDIV: bank-0 $10:$11 = floor(n / d), $12:$13 = n - q d: n $14..$17 (signed), d $18:$19 (> 0).
    # (Uses $08..$0B, bank-1 $48..$4D, $56, $57.)
    a.label("FDIV")
    a.ld(0x56, 0); p = L("fp"); test8(a, 0x17, 0x80); a.jmp(p, cc="NZ", neg=True); a.ld(0x56, 1); neg32(a, 0x14)
    a.label(p)
    for k in range(4): a.movrr(0x48 + k, 0x14 + k)
    a.ld0(0x08, 0); a.ld0(0x09, 0); mov16(a, 0x0A, 0x18); a.clc(); a.rodm(0x0B, 0x08)     # d << 15
    a.ld(0x4C, 0); a.ld(0x4D, 0); a.ld(0x57, 16)
    a.label("FD_lp")
    a.clc(); a.roum(0x4C, 0x4D)
    a.tsbm(0x48, 0x08, 4); a.jmp("FD_sk", cc="C"); a.subm(0x48, 0x08, 4); a.sb(0x4C, 0xFF)
    a.label("FD_sk"); a.clc(); a.rodm(0x0B, 0x08); a.sb(0x57, 1); a.jmp("FD_lp", cc="NZ")
    a.movrr0(0x10, 0x4C); a.movrr0(0x11, 0x4D); a.movrr0(0x12, 0x48); a.movrr0(0x13, 0x49)
    a.an(0x56, 0xFF); a.jmp("FD_rt", cc="NZ", neg=True)
    neg16b(a, 0x10)                                                                # n < 0: q = -qt, then
    rz = L("fz"); a.an(0x48, 0xFF); a.jmp(rz, cc="NZ"); a.an(0x49, 0xFF); a.jmp(rz, cc="NZ"); a.rtn()
    a.label(rz)                                                                    # rem != 0: q - 1, r = d - rt
    ZN.addi16(a, 0x10, -1); mov16(a, 0x2C, 0x18); sub16(a, 0x2C, 0x12); mov16(a, 0x12, 0x2C)
    a.label("FD_rt"); a.rtn()
    # DIV: bank-0 $10:$11 = floor(n / d), $12:$13 = n - q d: n $14..$16 (signed 24-bit), d $18:$19 (> 0,
    # < 2^15), |q| < 2^16. Steps by the quotient's size: none when |n| < d, 4 when |n| >> 4 < d, 8 when
    # |n| >> 8 < d, else 16. (Uses bank-1 $44..$46, $4A..$4D, $56, $14:$15.)
    a.label("DIV")
    a.ld(0x56, 0); p = L("dp"); test8(a, 0x16, 0x80); a.jmp(p, cc="NZ", neg=True); a.ld(0x56, 1); neg24(a, 0x14)
    a.label(p)
    a.movrr(0x4A, 0x14); a.movrr(0x4B, 0x15); a.movrr(0x4C, 0x15); a.movrr(0x4D, 0x16)
    a.movrr(0x57, 0x18); a.movrr0(0x14, 0x57); a.movrr(0x57, 0x19); a.movrr0(0x15, 0x57)    # d -> $14:$15
    a.tsbm(0x4C, 0x14, 2); a.jmp("DV_16", cc="C", neg=True)
    # q < 256: as many steps as it can have bits. n < d: none; n >> 4 < d: 4; else 8
    b1(a, 0x44, 0x4A); b1(a, 0x45, 0x4B); b1(a, 0x46, 0x4D); a.an(0x46, 0xFF); a.jmp("DV_4t", cc="NZ")
    a.tsbm(0x44, 0x14, 2); a.jmp("DV_4t", cc="C", neg=True)
    b1(a, 0x4C, 0x4A); b1(a, 0x4D, 0x4B); a.ld(0x4A, 0); a.ld(0x4B, 0); a.jmp("DV_d")      # q = 0, r = n
    a.label("DV_4t")
    b1(a, 0x44, 0x4A); b1(a, 0x45, 0x4B); b1(a, 0x46, 0x4D); a.didm(0x46, 0x44)
    a.an(0x46, 0xFF); a.jmp("DV_8s", cc="NZ")
    a.tsbm(0x44, 0x14, 2); a.jmp("DV_8s", cc="C", neg=True)
    b1(a, 0x4C, 0x44); b1(a, 0x4D, 0x45); b1(a, 0x4B, 0x4A); a.shl(0x4B, 4); a.ld(0x57, 4); a.clc(); a.jmp("DV_8")
    a.label("DV_8s")
    b1(a, 0x4B, 0x4A); a.ld(0x57, 8); a.clc()
    a.label("DV_8")
    a.roum(0x4B, 0x4D); a.tsbm(0x4C, 0x14, 2); s8 = L("d8"); a.jmp(s8, cc="C")
    a.subm(0x4C, 0x14, 2); a.xr(0x4B, 1); a.sb(0x57, 1); a.jmp("DV_8", cc="NZ")
    a.jmp("DV_e8")
    a.label(s8); a.clc(); a.sb(0x57, 1); a.jmp("DV_8", cc="NZ")
    a.label("DV_e8"); b1(a, 0x4A, 0x4B); a.ld(0x4B, 0); a.jmp("DV_d")
    a.label("DV_16")
    b1(a, 0x4C, 0x4D); a.ld(0x4D, 0); a.ld(0x57, 16)
    a.label("DV_l")
    a.roum(0x4A, 0x4D); a.tsbm(0x4C, 0x14, 2); s16 = L("d16"); a.jmp(s16, cc="C")
    a.subm(0x4C, 0x14, 2); a.xr(0x4A, 1); a.sb(0x57, 1); a.jmp("DV_l", cc="NZ"); a.jmp("DV_d")
    a.label(s16); a.clc(); a.sb(0x57, 1); a.jmp("DV_l", cc="NZ")
    a.label("DV_d")                                                                # n < 0: in bank 1, by complements
    a.an(0x56, 0xFF); a.jmp("DV_r", cc="NZ", neg=True)
    rz, ic = L("dz"), L("dc")
    a.inv(0x4A); a.inv(0x4B)
    a.an(0x4C, 0xFF); a.jmp(rz, cc="NZ"); a.an(0x4D, 0xFF); a.jmp(rz, cc="NZ")
    a.sb(0x4A, 0xFF); a.jmp("DV_r", cc="C"); a.sb(0x4B, 0xFF); a.jmp("DV_r")          # r = 0: q = -q
    a.label(rz)                                                                    # else q = -q - 1 = ~q, r = d - r
    a.inv(0x4C); a.inv(0x4D); a.addm(0x4C, 0x14, 2); a.sb(0x4C, 0xFF); a.jmp("DV_r", cc="C"); a.sb(0x4D, 0xFF)
    a.label("DV_r")
    for k in range(4): a.movrr0(0x10 + k, 0x4A + k)
    a.rtn()


def test_arith(n=40, seed=1):
    import random
    rng = random.Random(seed)
    cases = []
    for _ in range(n):
        x, y = rng.randrange(-30000, 30000), rng.choice([rng.randrange(-300, 300), rng.randrange(-30000, 30000)])
        d = rng.choice([rng.randrange(1, 40), rng.randrange(1, 32767)])
        q = rng.randrange(-32000, 32000); nn = q * d + rng.randrange(0, d)
        cases.append((x, y, nn, d))
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A"); a.ldw(2, 0x5500 - 1)
    for x, y, nn, d in cases:
        ld16(a, 0x10, x & 0xFFFF); ld16(a, 0x12, y & 0xFFFF); a.cal("MULS")
        for k in range(4): a.movrr(0x48 + k, 0x14 + k)
        a.stm(0x48, 0x4B, ireg=2)
        ld16(a, 0x14, nn & 0xFFFF); ld16(a, 0x16, (nn >> 16) & 0xFFFF); ld16(a, 0x18, d); a.cal("FDIV")
        for k in range(4): a.movrr(0x48 + k, 0x10 + k)
        a.stm(0x48, 0x4B, ireg=2)
    a.label("B"); a.jmp("B")
    emit_arith(a)
    dst = ZN.make_rom([(CODE, a.assemble()), (QSQ, qsq_bytes())], "rom-zonetest")
    cyc, ram = N.run(dst, a.labels, ram=(0x5500, 8 * n))
    bad = 0
    for k, (x, y, nn, d) in enumerate(cases):
        r = ram[8 * k:8 * k + 8]
        p = int.from_bytes(bytes(r[:4]), "little", signed=True)
        q = int.from_bytes(bytes(r[4:6]), "little", signed=True); rm = int.from_bytes(bytes(r[6:8]), "little")
        if p != x * y or q != nn // d or rm != nn % d:
            bad += 1
            if bad <= 4: print("case", (x, y, nn, d), "got", p, q, rm, "want", x * y, nn // d, nn % d)
    print(f"arith: {n} cases, {bad} differ, {cyc / n:.0f} cycles a case")




# ---------------------------------------------------------------- the clipper
# A polygon is n, then n points of (x byte, y lo, y hi), within one 64-byte block of a page.
WA, WB = 0x5A00, 0x5A40                          # the polygon being clipped; the next one
SVA, SCA = 0x5A80, 0x5AD0                        # per point: the side value (4 bytes); its class (1 > 0, 0, $80 < 0)
BBX = 0x5AF0                                     # WA's bounds: min x, max x, min y (2), max y (2)
NPT = 20
# bank 0: A $22 (x), $20:$21 (y); B $23, $24:$25; P $28, $26:$27; Q $29, $2A:$2B; the result $02, $03:$04
# (a multi-byte run stays within an aligned group of 8)
AX, AY, BX, BY, PX_, PY_, QX_, QY_ = 0x22, 0x20, 0x23, 0x24, 0x28, 0x26, 0x29, 0x2A
OX, OY = 0x02, 0x03
# bank 1: $60 edge index, $61 window count, $62:$63 window, $64 j, $65 n, $66 next j, $67 vertical edge,
# $68 the vertical edge's sense (1: x <= AX inside); $68..$6B, $6C..$6F side values (AT_LINE)
WI, WN, WLO, WHI, PJ, PN, PJN, VERT, SENSE = 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68


def pt_lo(a, dst, j, base_lo):                   # bank-1 dst = base_lo + 1 + 3 j (j bank 1)
    b1(a, dst, j); a.movrr0(0x1C, j); a.addrr(dst, 0x1C); a.addrr(dst, 0x1C); a.sb(dst, (-(base_lo + 1)) & 0xFF)


YOF = {OX: OY, 0x0C: 0x0D, AX: AY, BX: BY, PX_: PY_, QX_: QY_}


def ld_pt(a, lo, hi, x):                         # bank-0 x, y (YOF[x]) <- the point at bank-1 lo : page hi (a constant or "63")
    a.movrr0(0x38, lo)
    if isinstance(hi, str): b1(a, 0x78, int(hi, 16))
    else: a.ld(0x78, hi)
    y = YOF[x]; a.ld_io(x, 0, 0); a.ld_io(y, 0, 1); a.ld_io(y + 1, 0, 2)


def bd16(a, dst, x, y):                          # bank-0 pair dst = x - y (bytes, |x - y| < 128)
    p = L("bd"); a.movrr(0x57, x); a.subrr(0x57, y); a.movrr0(dst, 0x57); a.ld0(dst + 1, 0)
    a.bit_i(0x57, 0x80); a.jmp(p, cc="NZ"); a.ld0(dst + 1, 0xFF)
    a.label(p)


def mov8_0(a, d, s_): a.movrr(0x57, s_); a.movrr0(d, 0x57)


def mov32_0(a, d, s_):
    for k in range(4): mov8_0(a, d + k, s_ + k)


def asr32(a, r):                                 # bank-1 r..r+3 >>= 1 (arithmetic)
    p, dn = L("as"), L("ad")
    a.bit_i(r + 3, 0x80); a.jmp(p, cc="NZ"); a.stc(); a.rodm(r + 3, r); a.jmp(dn)
    a.label(p); a.clc(); a.rodm(r + 3, r)
    a.label(dn)


def swap3(a, x, y):                              # bank-0 points (x, YOF[x])
    for u, v in ((x, y), (YOF[x], YOF[y]), (YOF[x] + 1, YOF[y] + 1)):
        a.movrr(0x48, u); mov8_0(a, u, v); a.movrr0(v, 0x48)


def canon_pq(a, swapped=None):
    """P <= Q (x, then y); swapped(a) emits code run when they're swapped."""
    sw, dn = L("cs"), L("cd")
    a.movrr(0x57, QX_); a.subrr(0x57, PX_); a.jmp(sw, cc="C"); a.jmp(dn, cc="NZ")
    jlt16(a, QY_, PY_, sw); a.jmp(dn)
    a.label(sw); swap3(a, PX_, QX_)
    if swapped: swapped(a)
    a.label(dn)


def add_half(a, dreg):
    """bank-0 $14..$17 += (bank-0 pair dreg) >> 1 (dreg >= 0); ($0C..$0F, bank-1 $44..$47)"""
    mov16(a, 0x0C, dreg); a.clc(); a.rodm(0x0D, 0x0C); a.ld0(0x0E, 0); a.ld0(0x0F, 0)
    for k in range(4): a.movrr(0x44 + k, 0x14 + k)
    a.addm(0x44, 0x0C, 4)
    for k in range(4): a.movrr0(0x14 + k, 0x44 + k)


def emit_clipper(a):
    # SIDEV: bank-0 $14..$17 = the side value of P for the edge A -> B (VERT, SENSE set)
    a.label("SIDEV")
    sl = L("sl"); a.an(VERT, 0xFF); a.jmp(sl, cc="NZ", neg=True)
    s2, sx = L("s2"), L("sx")
    a.an(SENSE, 0xFF); a.jmp(s2, cc="NZ", neg=True)
    a.movrr(0x57, AX); a.subrr(0x57, PX_); a.jmp(sx)
    a.label(s2); a.movrr(0x57, PX_); a.subrr(0x57, AX)
    a.label(sx); a.movrr0(0x14, 0x57); a.ld(0x56, 0); p = L("sp"); a.bit_i(0x57, 0x80); a.jmp(p, cc="NZ"); a.ld(0x56, 0xFF)
    a.label(p)
    for k in (1, 2, 3): a.movrr0(0x14 + k, 0x56)
    a.rtn()
    # sloped: P within the edge's columns and above or below both its ends -> the sign alone (+-1)
    a.label(sl)
    sw, iy = L("sw"), L("si")
    a.ld(0x56, 0); a.movrr(0x57, BX); a.subrr(0x57, AX); a.jmp(sw, cc="C")
    a.movrr(0x57, PX_); a.subrr(0x57, AX); a.jmp("SIDEF", cc="C"); a.movrr(0x57, BX); a.subrr(0x57, PX_); a.jmp("SIDEF", cc="C"); a.jmp(iy)
    a.label(sw); a.ld(0x56, 0xFF)
    a.movrr(0x57, PX_); a.subrr(0x57, BX); a.jmp("SIDEF", cc="C"); a.movrr(0x57, AX); a.subrr(0x57, PX_); a.jmp("SIDEF", cc="C")
    a.label(iy)
    a.movrr(0x40, PY_); a.movrr(0x41, PY_ + 1); a.subm(0x40, AY, 2)
    a.movrr(0x44, PY_); a.movrr(0x45, PY_ + 1); a.subm(0x44, BY, 2)
    up = L("su")
    a.bit_i(0x41, 0x80); a.jmp(up, cc="NZ")
    a.bit_i(0x45, 0x80); a.jmp("SIDEF", cc="NZ")                                # P below both: -sgn(BX - AX)
    b1(a, 0x57, 0x56); a.xr(0x57, 0xFF); a.jmp(up + "o")
    a.label(up)
    a.bit_i(0x45, 0x80); a.jmp("SIDEF", cc="NZ", neg=True)                      # P above both (not on): sgn
    for r in (0x40, 0x44):
        z = L("sz"); a.an(r, 0xFF); a.jmp(z, cc="NZ"); a.an(r + 1, 0xFF); a.jmp("SIDEF", cc="NZ", neg=True)
        a.label(z)
    b1(a, 0x57, 0x56)
    a.label(up + "o")
    for k in (1, 2, 3): a.movrr0(0x14 + k, 0x57)
    a.ld0(0x14, 1); a.an(0x57, 0xFF); a.jmp(up + "r", cc="NZ", neg=True); a.ld0(0x14, 0xFF)
    a.label(up + "r"); a.rtn()
    a.label("SIDEF")
    a.movrr(0x5C, BX); a.subrr(0x5C, AX); mov16(a, 0x12, PY_); sub16(a, 0x12, AY); a.cal("SMB"); mov32_0(a, 0x0C, 0x14)
    a.movrr(0x5C, PX_); a.subrr(0x5C, AX); mov16(a, 0x12, BY); sub16(a, 0x12, AY); a.cal("SMB")
    for k in range(4): a.movrr(0x44 + k, 0x0C + k)
    a.subm(0x44, 0x14, 4)
    for k in range(4): a.movrr0(0x14 + k, 0x44 + k)
    a.rtn()
    # APPEND: the point OX, OY onto WB unless it repeats WB's last
    a.label("APPEND")
    a.ldw(0, WB); a.ldm(0x69, 0x69, ireg=0, bank1=True)
    ap = L("ap"); a.an(0x69, 0xFF); a.jmp(ap, cc="NZ", neg=True)
    b1(a, 0x6A, 0x69); a.sb(0x6A, 1); pt_lo(a, 0x6B, 0x6A, WB & 0xFF); ld_pt(a, 0x6B, WB >> 8, 0x0C)
    for k in range(3):
        a.movrr(0x57, OX + k); a.subrr(0x57, 0x0C + k); a.jmp(ap, cc="NZ")
    a.rtn()
    a.label(ap)
    pt_lo(a, 0x6B, 0x69, WB & 0xFF); a.movrr0(0x38, 0x6B); a.ld(0x78, WB >> 8)
    for k in range(3): a.st_io(OX + k, 0, k)
    a.sb(0x69, 0xFF); a.ldw(0, WB); a.movrr0(0x1D, 0x69); a.st_io(0x1D, 0, 0); a.rtn()
    # ATX: the result = PQ at x = AX
    a.label("ATX")
    canon_pq(a)
    a.movrr(0x5C, AX); a.subrr(0x5C, PX_); mov16(a, 0x12, QY_); sub16(a, 0x12, PY_); a.cal("SMB")
    a.movrr(0x57, QX_); a.subrr(0x57, PX_); a.movrr0(0x18, 0x57); a.ld0(0x19, 0)
    add_half(a, 0x18); a.cal("DIV")
    mov8_0(a, OX, AX); mov16(a, OY, PY_); add16(a, OY, 0x10); a.rtn()
    # ATL: the result = PQ where the side value goes from sp ($68..$6B) to sq ($6C..$6F)
    a.label("ATL")
    def swpq():
        for p_, q_ in ((PX_, QX_), (PY_, QY_), (PY_ + 1, QY_ + 1)):
            a.movrr(0x40, p_); a.movrr(0x41, q_); a.movrr0(p_, 0x41); a.movrr0(q_, 0x40)
    a.cal("SIDEF")                                                              # the exact sp, sq
    for k in range(4): a.movrr(0x68 + k, 0x14 + k)
    swpq(); a.cal("SIDEF"); swpq()
    for k in range(4): a.movrr(0x6C + k, 0x14 + k)
    def swap_s(a):
        for k in range(4): b1(a, 0x48 + k, 0x68 + k)
        for k in range(4): b1(a, 0x68 + k, 0x6C + k)
        for k in range(4): b1(a, 0x6C + k, 0x48 + k)
    canon_pq(a, swap_s)
    def d_of():                                  # bank-0 $0C..$0F = sp - sq
        for k in range(4): a.movrr0(0x0C + k, 0x6C + k)
        for k in range(4): b1(a, 0x44 + k, 0x68 + k)
        a.subm(0x44, 0x0C, 4)
        for k in range(4): a.movrr0(0x0C + k, 0x44 + k)
    hl, hd = L("hl"), L("hd")
    a.label(hl); d_of()
    ng = L("hn"); test8(a, 0x0F, 0x80); a.jmp(ng, cc="NZ", neg=True); neg32(a, 0x0C)
    a.label(ng)
    big = L("hb"); test8(a, 0x0F); a.jmp(big, cc="NZ"); test8(a, 0x0E); a.jmp(big, cc="NZ")
    a.movrr(0x57, 0x0D); a.sb(0x57, 4); a.jmp(hd, cc="C")
    a.label(big); asr32(a, 0x68); asr32(a, 0x6C); a.jmp(hl)
    a.label(hd)
    d_of(); b1(a, 0x57, 0x68); a.movrr0(0x06, 0x57); b1(a, 0x57, 0x69); a.movrr0(0x07, 0x57)   # sp16 -> $06:$07
    pd = L("pd"); test8(a, 0x0F, 0x80); a.jmp(pd, cc="NZ", neg=True); neg16b(a, 0x0C); neg16b(a, 0x06)
    a.label(pd)
    a.movrr(0x6E, 0x0C); a.movrr(0x6F, 0x0D)                                  # d
    nz = L("nz"); a.an(0x6E, 0xFF); a.jmp(nz, cc="NZ"); a.an(0x6F, 0xFF); a.jmp(nz, cc="NZ")
    mov8_0(a, OX, PX_); mov16(a, OY, PY_); a.rtn()
    a.label(nz)
    a.movrr(0x5C, QX_); a.subrr(0x5C, PX_); mov16(a, 0x12, 0x06); a.cal("SMB")
    a.movrr0(0x18, 0x6E); a.movrr0(0x19, 0x6F); add_half(a, 0x18); a.movrr0(0x18, 0x6E); a.movrr0(0x19, 0x6F); a.cal("DIV")
    a.movrr(0x57, PX_)
    a.movrr(0x57, 0x10); a.movrr0(0x1C, 0x57); a.movrr(0x57, PX_)
    mov8_0(a, OX, PX_); a.movrr(0x57, OX); a.addrr(0x57, 0x10); a.movrr0(OX, 0x57)
    mov16(a, 0x10, QY_); sub16(a, 0x10, PY_); mov16(a, 0x12, 0x06); a.cal("MULS")
    a.movrr0(0x18, 0x6E); a.movrr0(0x19, 0x6F); add_half(a, 0x18); a.movrr0(0x18, 0x6E); a.movrr0(0x19, 0x6F); a.cal("DIV")
    mov16(a, OY, PY_); add16(a, OY, 0x10); a.rtn()
    # BBOX: WA's bounds -> BBX (min x, max x, min y, max y)
    a.label("BBOX")
    a.ldw(0, WA); a.ldm(0x69, 0x69, ireg=0, bank1=True)
    a.ld_io(0x10, 0, 0); a.ld_io(0x12, 0, 1); a.ld_io(0x13, 0, 2)
    mov8_0(a, 0x11, 0x10); mov16(a, 0x14, 0x12)                    # min x $10, max x $11, min y $12:$13, max y $14:$15
    a.label("BB_l"); a.sb(0x69, 1); a.jmp("BB_d", cc="NZ", neg=True)
    a.adw(0, 3); a.ld_io(0x18, 0, 0); a.ld_io(0x1A, 0, 1); a.ld_io(0x1B, 0, 2)
    n1, n2, n3, n4 = L("b1"), L("b2"), L("b3"), L("b4")
    a.movrr(0x57, 0x18); a.subrr(0x57, 0x10); a.jmp(n1, cc="C", neg=True); mov8_0(a, 0x10, 0x18)
    a.label(n1); a.movrr(0x57, 0x11); a.subrr(0x57, 0x18); a.jmp(n2, cc="C", neg=True); mov8_0(a, 0x11, 0x18)
    a.label(n2); jlt16(a, 0x1A, 0x12, n3); a.jmp(n4)
    a.label(n3); mov16(a, 0x12, 0x1A)
    a.label(n4); n5 = L("b5"); jlt16(a, 0x14, 0x1A, n5); a.jmp("BB_l")
    a.label(n5); mov16(a, 0x14, 0x1A); a.jmp("BB_l")
    a.label("BB_d")
    ZN.stv(a, 0x10, BBX, 6); a.rtn()
    # CLIP: WA clipped to the window at WLO:WHI (n, then n points), in WA
    a.label("CLIP")
    a.ldw(0, WA); a.ldm(0x69, 0x69, ireg=0, bank1=True); a.an(0x69, 0xFF); a.jmp("CL_end", cc="NZ", neg=True)
    a.cal("BBOX")
    a.movrr0(0x38, WLO); b1(a, 0x78, WHI); a.ldm(WN, WN, ireg=0, bank1=True); a.ld(WI, 0)
    a.label("CL_e")
    b1(a, 0x57, WI); a.movrr0(0x1C, WN); a.subrr(0x57, 0x1C); a.jmp("CL_end", cc="NZ", neg=True)
    a.ldw(0, WA); a.ldm(PN, PN, ireg=0, bank1=True); a.an(PN, 0xFF); a.jmp("CL_end", cc="NZ", neg=True)
    def win_pt(j, x):                            # bank-0 x, y <- window point j (bank 1)
        pt_lo(a, 0x69, j, 0); b1(a, 0x57, 0x69); a.movrr0(0x1C, WLO); a.addrr(0x57, 0x1C); b1(a, 0x69, 0x57)
        ld_pt(a, 0x69, "63", x)
    win_pt(WI, AX)
    b1(a, 0x6A, WI); a.sb(0x6A, 0xFF); b1(a, 0x57, 0x6A); a.movrr0(0x1C, WN); a.subrr(0x57, 0x1C)
    w0 = L("w0"); a.jmp(w0, cc="NZ"); a.ld(0x6A, 0)
    a.label(w0); win_pt(0x6A, BX)
    a.ld(VERT, 0); a.ld(SENSE, 0); nv = L("nv")
    a.movrr(0x57, AX); a.subrr(0x57, BX); a.jmp(nv, cc="NZ"); a.ld(VERT, 1)
    jlt16(a, AY, BY, nv + "s"); a.jmp(nv)
    a.label(nv + "s"); a.ld(SENSE, 1)
    a.label(nv)
    # the bounds' corner farthest out: all in -> this edge leaves WA as it is
    sk, cut = L("sk"), L("ct")
    ZN.ldv(a, 0x10, BBX, 6)
    vv = L("vv"); a.an(VERT, 0xFF); a.jmp(vv, cc="NZ", neg=True)
    s0 = L("s0"); a.an(SENSE, 0xFF); a.jmp(s0, cc="NZ", neg=True)
    a.movrr(0x57, AX); a.subrr(0x57, 0x11); a.jmp(cut, cc="C"); a.jmp(sk)          # max x <= AX
    a.label(s0); a.movrr(0x57, 0x10); a.subrr(0x57, AX); a.jmp(cut, cc="C"); a.jmp(sk)   # min x >= AX
    a.label(vv)
    c1, c2 = L("c1"), L("c2")
    mov16(a, PY_, 0x14); a.movrr(0x57, AX); a.subrr(0x57, BX); a.jmp(c1, cc="C", neg=True); mov16(a, PY_, 0x12)   # BX > AX: min y
    a.label(c1)
    mov8_0(a, PX_, 0x10); jlt16(a, AY, BY, c2 + "y"); a.jmp(c2)
    a.label(c2 + "y"); mov8_0(a, PX_, 0x11)                                         # BY > AY: max x
    a.label(c2)
    a.cal("SIDEV"); test8(a, 0x17, 0x80); a.jmp(cut, cc="NZ")
    a.label(sk); a.sb(WI, 0xFF); a.jmp("CL_e")
    a.label(cut)
    # one pass: P = the previous point (class $51), Q = the next (from I1), first point and class kept
    FPT, PPT = SVA, SVA + 3                                                        # (CPT = PPT + 3)
    def ld3(off, x):
        y = YOF[x]; a.ld_io(x, 0, off); a.ld_io(y, 0, off + 1); a.ld_io(y + 1, 0, off + 2)
    def st3(off, x):
        y = YOF[x]; a.st_io(x, 0, off); a.st_io(y, 0, off + 1); a.st_io(y + 1, 0, off + 2)
    a.movrr(0x52, 0x39); b1(a, 0x53, 0x79)                                         # (I1 is the walk's)
    a.ldw(0, WB); a.ld0(0x1D, 0); a.st_io(0x1D, 0, 0)
    a.ldw(1, WA + 1); a.ldm(PX_, PX_, ireg=1, bank1=False); a.ldm(PY_, PY_ + 1, ireg=1, bank1=False)
    a.ldw(0, FPT); st3(0, PX_); st3(3, PX_)
    a.cal("SCLS"); b1(a, 0x50, 0x56); b1(a, 0x51, 0x56); b1(a, PJ, PN)
    a.label("CL_o")
    lst, hv = L("cl"), L("ch")
    a.sb(PJ, 1); a.jmp(lst, cc="NZ", neg=True)
    a.ldm(PX_, PX_, ireg=1, bank1=False); a.ldm(PY_, PY_ + 1, ireg=1, bank1=False); a.cal("SCLS"); a.jmp(hv)
    a.label(lst); a.ldw(0, FPT); ld3(0, PX_); b1(a, 0x56, 0x50)
    a.label(hv)
    b1(a, 0x54, 0x56); a.ldw(0, PPT); st3(3, PX_)
    ni = L("ni"); a.bit_i(0x51, 0x80); a.jmp(ni, cc="NZ", neg=True)
    a.ldw(0, PPT); ld3(0, OX); a.cal("APPEND")
    a.label(ni)
    nx = L("nx")
    b1(a, 0x57, 0x51); a.movrr0(0x1C, 0x54); a.orrr(0x57, 0x1C); a.xr(0x57, 0x81); a.jmp(nx, cc="NZ")
    a.ldw(0, PPT); ld3(0, PX_); ld3(3, QX_)
    vl = L("vl"); a.an(VERT, 0xFF); a.jmp(vl, cc="NZ", neg=True); a.cal("ATX"); a.cal("APPEND"); a.jmp(nx)
    a.label(vl); a.cal("ATL"); a.cal("APPEND")
    a.label(nx)
    a.ldw(0, PPT); ld3(3, 0x0C); st3(0, 0x0C); b1(a, 0x51, 0x54)
    a.an(PJ, 0xFF); a.jmp("CL_o", cc="NZ")
    a.movrr0(0x39, 0x52); b1(a, 0x79, 0x53); a.jmp("CL_w")
    # SCLS: bank-1 $56 = the class of P ($80 out, 0 on, 1 in)
    a.label("SCLS"); a.cal("SIDEV")
    a.ld(0x56, 0x80); cz = L("cz"); test8(a, 0x17, 0x80); a.jmp(cz, cc="NZ")
    a.ld(0x56, 0); a.movrr(0x57, 0x14)
    for k in (1, 2, 3): a.orrr(0x57, 0x14 + k)
    a.jmp(cz, cc="NZ", neg=True); a.ld(0x56, 1)
    a.label(cz); a.rtn()
    # the wrap: drop a last point equal to the first
    a.label("CL_w")
    a.ldw(0, WB); a.ldm(0x69, 0x69, ireg=0, bank1=True)
    a.label("CL_wl")
    b1(a, 0x57, 0x69); a.sb(0x57, 2); a.jmp("CL_cp", cc="C")                     # n < 2
    b1(a, 0x6A, 0x69); a.sb(0x6A, 1); pt_lo(a, 0x6B, 0x6A, WB & 0xFF); ld_pt(a, 0x6B, WB >> 8, 0x0C)
    a.ldw(0, WB + 1); a.ldm(OX, OX + 2, ireg=0, bank1=False)   # (OX, OY consecutive)
    for k in range(3):
        a.movrr(0x57, OX + k); a.subrr(0x57, 0x0C + k); a.jmp("CL_cp", cc="NZ")
    a.sb(0x69, 1); a.jmp("CL_wl")
    a.label("CL_cp")
    a.ldw(0, WB); a.movrr0(0x1D, 0x69); a.st_io(0x1D, 0, 0)
    a.ldw(0, WB); a.ldw(2, WA - 1)
    for _ in range(8): a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2)
    a.ldw(0, WA); a.ldm(0x69, 0x69, ireg=0, bank1=True); a.an(0x69, 0xFF); a.jmp("CL_end", cc="NZ", neg=True)
    a.cal("BBOX"); a.sb(WI, 0xFF); a.jmp("CL_e")
    a.label("CL_end")
    a.ldw(0, WA); a.ldm(0x69, 0x69, ireg=0, bank1=True); b1(a, 0x57, 0x69); a.sb(0x57, 3); ok = L("ok")
    a.jmp(ok, cc="C", neg=True); a.ldw(0, WA); a.ld0(0x1D, 0); a.st_io(0x1D, 0, 0)
    a.label(ok); a.rtn()


def poly_bytes(P): return bytes([len(P)]) + b"".join(bytes([x, y & 0xFF, (y >> 8) & 0xFF]) for x, y in P)


def test_clip(n=30, seed=1):
    import random
    import zonescreenbyte as SB
    rng = random.Random(seed)
    scr = [(0, 0), (96, 0), (96, 256), (0, 256)]
    def quad():
        x0 = rng.randrange(-5, 90); x1 = rng.randrange(x0 + 1, 102)
        ys = sorted(rng.randrange(-500, 500) for _ in range(2)) + sorted(rng.randrange(-500, 500) for _ in range(2))
        q = [(x0, ys[0]), (x1, ys[2]), (x1, ys[3]), (x0, ys[1])]
        return [(min(max(x, 0), 96), y) for x, y in q]
    cases = []
    while len(cases) < n:
        w = SB.clip(quad(), scr)
        if rng.random() < .6 and w: w = SB.clip(quad(), w) or w
        if not w: continue
        p = quad(); cases.append((p, w, SB.clip(p, w)))
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    rom = bytearray(); WROM = 0x9000
    for k, (p, w, want) in enumerate(cases):
        wa = WROM + 64 * k; rom += poly_bytes(w).ljust(64, b"\0")
        a.ldw(0, WROM + 64 * n + 64 * k); a.ldw(2, WA - 1)
        for _ in range(8): a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2)
        a.ld(WLO, wa & 0xFF); a.ld(WHI, wa >> 8); a.cal("CLIP")
        a.ldw(0, WA); a.ldw(2, 0x4000 + 64 * k - 1)
        for _ in range(8): a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.stm(0x48, 0x4F, ireg=2)
    for p, w, want in cases: rom += poly_bytes(p).ljust(64, b"\0")
    a.label("B"); a.jmp("B")
    emit_arith(a); emit_clipper(a)
    dst = ZN.make_rom([(CODE, a.assemble()), (WROM, bytes(rom)), (QSQ, qsq_bytes())], "rom-zonetest")
    cyc, ram = N.run(dst, a.labels, ram=(0x4000, 64 * n))
    bad = 0
    for k, (p, w, want) in enumerate(cases):
        r = ram[64 * k:]; m = r[0]
        got = [(r[1 + 3 * i], int.from_bytes(bytes(r[2 + 3 * i:4 + 3 * i]), "little", signed=True)) for i in range(min(m, NPT))]
        if got != want:
            bad += 1
            if bad <= 3: print("case", k, "\n  poly", p, "\n  win ", w, "\n  want", want, "\n  got ", got)
    print(f"clip: {n} cases, {bad} differ, {cyc / n:.0f} cycles a clip")


if __name__ == "__main__" and sys.argv[1:2] == ["clip"]:
    test_clip(30, 1); test_clip(30, 2)
if __name__ == "__main__" and sys.argv[1:2] == ["arith"]:
    test_arith(40, 1); test_arith(40, 2)


# ---------------------------------------------------------------- the frame
from zonepolynative import (SIDXH, SIDXL, SIDEPT, POSE, NDEP, NSKIP, NGOP, NCNT, GID, CURS, CODE3,
                            emit_proj, emit_subs, build_data, emit_zone, emit_frame_start)
from zonenative import PX, PZ, EYH, jneg24, XR, neg16
SCRW = 0x8700                                    # ROM: the screen window (x0, x1, then 96 pairs: 0, 255)
WINB = 0x5500                                    # depth d's window at WINB + 64 d
WPT = 0x5980                                     # per depth: its window's address
CURP, FCNT, KEND, DRAWN, NODE = 0x59A0, 0x59A2, 0x59A3, 0x59A4, 0x59A6   # (NODE: the node, then the side cursor)
RG, COLV, RGN, ENDC = 0x59AA, 0x59AE, 0x59AF, 0x59B2   # corner: the window's y range at the column; the column; found; (TOGS)
SVP = 0x59D0                                     # a crease: P's side value
SEGS = 0x59C0                                    # a crease: P, Q kept across a crossing (+6 flag); +8: its byte points
Q16 = 0x5B00                                     # a quad while X16: 4 x (X lo, X hi, y lo, y hi)
CODE4 = 0x8100                                   # ROM $8100..$87FF: the fourth code block


def jneg16(a, r, yes): test8(a, r + 1, 0x80); a.jmp(yes, cc="NZ")


def i0_of(a, lo0, hi0):                          # I0 <- bank-0 pair
    a.movrr(0x57, lo0); a.movrr0(0x38, 0x57); a.movrr(0x57, hi0); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)


def slot_i0(a):                                  # I0 <- the current slot
    ld_ptr(a, 0x60, CURS); set_ireg(a, 0, 0x60, 0x61)


from zonepolynative import (SLOT, NXT, CA, ZA, CB, ZB, SA, SB, NUM, DEN, TMP, TMP2, MZA, MZB, TRUA, TRUB, XA, XB,
                            LZA, LZB, sar3, jbelow_near)


VIDT0, VIDT1 = 0x0F00, 0x1700                    # ROM: per side, its ends' vertex ids
VCUR = 0x5A94                                     # RAM: the current side's two vertex ids
VFLG, VLZL, VLZH, VMZL, VMZH, VXL, VXH = 0x5C00, 0x5C80, 0x5D00, 0x5D80, 0x5E00, 0x5E80, 0x5B80   # RAM: per vertex
                                                  # (flag 1: lz, mz made this frame; 3: X too)


def vid_tables():
    vs = sorted({e for sp in F.SIDEP for e in sp[2:4]}); vid = {v: k for k, v in enumerate(vs)}
    assert len(vs) <= 128 and len(F.SIDEP) <= 256
    return [(VIDT0, bytes(vid[sp[2]] for sp in F.SIDEP)), (VIDT1, bytes(vid[sp[3]] for sp in F.SIDEP))]


# SPROJ (zonepolynative.py's, with a tighter tail: column bytes by nibble shift, the slot by block stores)
def emit_proj_s(a):
    """SPROJ: side bank-1 GID -> its slot (made now if not yet); bank-1 $5E:$5F = the slot's address
    (high byte $FF: not seen). Keeps I1, I2 and $70..$77."""
    def vid(k): a.ldw(0, VCUR); a.ld_io(0x1F, 0, k)
    def rd(arr, dst0): a.ldw(0, arr); a.ld_ro(0x57, 0x1F, ireg=0); a.movrr0(dst0, 0x57)
    def at(arr):
        a.movrr(0x57, 0x1F)
        if arr & 0xFF: a.xr(0x57, arr & 0xFF)
        a.movrr0(0x38, 0x57); a.ld(0x78, arr >> 8)
    def flag(v): at(VFLG); a.ld0(0x1C, v); a.st_io(0x1C, 0, 0)
    def lzm(k, tr, lz, mz, sub):
        miss, done, plain = L("vm"), L("vd"), L("vp")
        a.an(tr, 0xFF); a.jmp(plain, cc="NZ", neg=True)
        vid(k); a.ldw(0, VFLG); a.ld_ro(0x57, 0x1F, ireg=0); a.an(0x57, 0xFF); a.jmp(miss, cc="NZ", neg=True)
        for arr, r in ((VLZL, lz), (VLZH, lz + 1), (VMZL, mz), (VMZH, mz + 1)): rd(arr, r)
        a.jmp(done)
        a.label(miss); a.cal(sub)
        for arr, r in ((VLZL, lz), (VLZH, lz + 1), (VMZL, mz), (VMZH, mz + 1)): at(arr); a.st_io(r, 0, 0)
        flag(1); a.jmp(done)
        a.label(plain); a.cal(sub)
        a.label(done)
    def proj(k, tr, x, sub):
        miss, done, plain = L("xm"), L("xd"), L("xp")
        a.an(tr, 0xFF); a.jmp(plain, cc="NZ", neg=True)
        vid(k); a.ldw(0, VFLG); a.ld_ro(0x57, 0x1F, ireg=0); a.xr(0x57, 3); a.jmp(miss, cc="NZ")
        rd(VXL, x); rd(VXH, x + 1); a.jmp(done)
        a.label(miss); a.cal(sub); mov16(a, x, TMP)
        at(VXL); a.st_io(x, 0, 0); at(VXH); a.st_io(x + 1, 0, 0); flag(3); a.jmp(done)
        a.label(plain); a.cal(sub); mov16(a, x, TMP)
        a.label(done)
    a.label("SPROJ")
    a.movrr0(0x38, GID); a.ld(0x78, SIDXH >> 8); a.ldm(0x5F, 0x5F, ireg=0, bank1=True)
    a.an(0x5F, 0xFF); new = L("pn"); a.jmp(new, cc="NZ", neg=True)
    a.movrr0(0x38, GID); a.ld(0x78, SIDXL >> 8); a.ldm(0x5E, 0x5E, ireg=0, bank1=True); a.rtn()
    a.label(new)
    b1(a, 0x57, GID); a.addrr(0x57, 0x1D); a.sb(0x57, (-(SIDEPT & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
    a.ld(0x78, SIDEPT >> 8); a.ldm(0x48, 0x49, ireg=0, bank1=True)
    b1(a, 0x76, 0x48); b1(a, 0x77, 0x49)                                         # the record address
    a.movrr0(0x38, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x78, 0x1D)
    a.ldm(0x68, 0x6F, ireg=0, bank1=True)
    a.movrr0(0x38, GID); a.ld(0x78, VIDT0 >> 8); a.ldm(0x58, 0x58, ireg=0, bank1=True)
    a.movrr0(0x38, GID); a.ld(0x78, VIDT1 >> 8); a.ldm(0x59, 0x59, ireg=0, bank1=True); st_ptr(a, 0x58, VCUR)
    for k in range(4): b1(a, 0x60 + k, 0x6A + k)
    for ci, cj, c, z in ((0x60, 0x61, CA, ZA), (0x62, 0x63, CB, ZB)):
        a.movrr0(0x1D, ci); a.movrr(0x5C, 0x1D); a.movrr0(0x1D, cj); a.movrr(0x5D, 0x1D)
        a.cal("CORNER"); mov16(a, c, 0x04); mov16(a, z, 0x06)
    for c, z, dst in ((CA, ZA, SA), (CB, ZB, SB)):
        sar3(a, TMP, z); mov16(a, TMP2, z); sub16(a, TMP2, TMP)
        mov16(a, dst, c); sub16(a, dst, TMP2)
        mov16(a, NUM if dst == SA else DEN, c); neg16(a, NUM if dst == SA else DEN)
        sub16(a, NUM if dst == SA else DEN, TMP2)
    q1, q2, q3 = L("q1"), L("q2"), L("q3")
    jpos(a, SA, q1); a.jmp(q2)
    a.label(q1); jpos(a, SB, "PJ_none")
    a.label(q2); jpos(a, NUM, q3); a.jmp(q3 + "n")
    a.label(q3); jpos(a, DEN, "PJ_none")
    a.label(q3 + "n")
    n0, n1 = L("n0"), L("n1")
    jbelow_near(a, ZA, n0); a.jmp(n1)
    a.label(n0); jbelow_near(a, ZB, "PJ_none")
    a.label(n1)
    a.ld(TRUA, 1); a.ld(TRUB, 1)
    for zp, zq, tw, tr in ((ZA, ZB, "TWA", TRUA), (ZB, ZA, "TWB", TRUB)):
        sk = L("nr")
        jbelow_near(a, zp, sk + "y"); a.jmp(sk)
        a.label(sk + "y")
        ld16(a, NUM, M.NEAR); sub16(a, NUM, zp); mov16(a, DEN, zq); sub16(a, DEN, zp)
        a.cal(tw); ld16(a, zp, M.NEAR); a.ld(tr, 0)
        a.label(sk)
    lzm(0, TRUA, LZA, MZA, "LZM"); lzm(1, TRUB, LZB, MZB, "LZMB")
    for sg in (1, -1):
        for c, mz, dst in ((CA, MZA, SA), (CB, MZB, SB)):
            mov16(a, dst, c)
            if sg < 0: neg16(a, dst)
            sub16(a, dst, mz)
        p0, p1, dn = L("s0"), L("s1"), L("sd")
        jpos(a, SA, p0); jpos(a, SB, p1); a.jmp(dn)
        a.label(p0); jpos(a, SB, "PJ_none")
        mov16(a, NUM, SA); mov16(a, DEN, SA); sub16(a, DEN, SB)
        a.cal("TWA"); a.ld(TRUA, 0); a.cal("LZM"); a.jmp(dn)
        a.label(p1)
        mov16(a, NUM, SB); mov16(a, DEN, SB); sub16(a, DEN, SA)
        a.cal("TWB"); a.ld(TRUB, 0); a.cal("LZMB")
        a.label(dn)
    proj(0, TRUA, XA, "PROJ"); proj(1, TRUB, XB, "PROJB")
    # left end first
    a.ld(0x6C, 0); ok = L("sw")
    jlt16(a, XB, XA, ok + "y"); a.jmp(ok)
    a.label(ok + "y"); a.cal("SWAP"); mov16(a, TMP, XA); mov16(a, XA, XB); mov16(a, XB, TMP); a.ld(0x6C, 1)
    a.label(ok)
    a.ld0(0x00, 7); a.ld0(0x01, 0)
    for x, dst in ((XA, 0x64), (XB, 0x65)):                                      # c = (X + 7) >> 4 (low byte)
        a.movrr(0x40, x); a.movrr(0x41, x + 1); a.addm(0x40, 0x00, 2); a.didm(0x41, 0x40); b1(a, dst, 0x40)
    # the slot
    ZN.ldv(a, 0x04, NXT); a.movrr(0x5E, 0x04); a.movrr(0x5F, 0x05)
    a.movrr0(0x38, GID); a.ld(0x78, SIDXL >> 8); a.movrr0(0x1D, 0x5E); a.st_io(0x1D, 0, 0)
    a.ld(0x78, SIDXH >> 8); a.movrr0(0x1D, 0x5F); a.st_io(0x1D, 0, 0)
    a.movrr(0x57, 0x04); a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x5F); a.movrr(0x78, 0x1D)
    a.movrr0(0x1D, 0x64); a.st_io(0x1D, 0, 0); a.stm(0x65, 0x67, ireg=0)                 # c0, c1, true0, true1
    a.stm(XA, XB + 1, ireg=0, bank1=False); a.stm(LZA, LZB + 1, ireg=0, bank1=False)     # X0, X1, lz0, lz1
    a.stm(0x6C, 0x6C, ireg=0); a.stm(0x76, 0x77, ireg=0)                                 # swapped, record
    a.ld0(0x1D, 0)
    for k in range(4): a.st_io(0x1D, 0, 23 + 8 * k - 14)
    ZN.addi16(a, 0x04, SLOT); ZN.stv(a, 0x04, NXT); a.rtn()
    a.label("PJ_none")
    a.movrr0(0x38, GID); a.ld(0x78, SIDXH >> 8); a.ld0(0x1D, 0xFF); a.st_io(0x1D, 0, 0); a.ld(0x5F, 0xFF); a.rtn()


def emit_vy(a):
    """VY: bank-0 $0C:$0D = the y (quarter rows) of the height in slot bank-1 $6F at end $6E of the current
    side, made once (slot + 16 + 8 s: y0, y1; + 23: bit k+1 made)."""
    VYA = 0x5A92                                  # RAM: the cache entry's address while VYC runs
    a.label("VY")
    ld_ptr(a, 0x60, CURS)                         # entry = slot + 16 + 8 s
    b1(a, 0x57, 0x6F); a.shl(0x57, 3); a.sb(0x57, 0xF0); a.movrr0(0x1C, 0x57); a.addrr(0x60, 0x1C)
    k = L("va"); a.jmp(k, cc="C", neg=True); a.sb(0x61, 0xFF)
    a.label(k); st_ptr(a, 0x60, VYA); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x2A, 0, 7)
    k1, mk = L("k1"), L("vm")
    a.an(0x6E, 0xFF); a.jmp(k1, cc="NZ")
    a.movrr(0x57, 0x2A); a.an(0x57, 1); a.jmp(mk, cc="NZ", neg=True); a.ld_io(0x0C, 0, 0); a.ld_io(0x0D, 0, 1); a.rtn()
    a.label(k1); a.movrr(0x57, 0x2A); a.an(0x57, 2); a.jmp(mk, cc="NZ", neg=True); a.ld_io(0x0C, 0, 2); a.ld_io(0x0D, 0, 3); a.rtn()
    a.label(mk)
    slot_i0(a); a.ld_io(0x2A, 0, 13); a.ld_io(0x2B, 0, 14)
    a.movrr(0x57, 0x2A); a.movrr0(0x1C, 0x6F); a.addrr(0x57, 0x1C); a.movrr0(0x38, 0x57); a.movrr(0x57, 0x2B); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ld_io(0x2C, 0, 9); a.movrr(0x57, 0x2C); a.shl(0x57, 2); b1(a, 0x5D, 0x57)      # LDH offset
    a.cal("VYC"); a.jmp("VY_st")
    # VYH: the same for the height id at bank-1 $5D (4 h), not cached
    a.label("VYH")
    a.label("VYC")
    slot_i0(a); l1 = L("l1"); a.an(0x6E, 0xFF); a.jmp(l1, cc="NZ")
    a.ld_io(ZN.LZC, 0, 8); a.ld_io(ZN.LZC + 1, 0, 9); a.jmp(l1 + "d")
    a.label(l1); a.ld_io(ZN.LZC, 0, 10); a.ld_io(ZN.LZC + 1, 0, 11)
    a.label(l1 + "d")
    # y = 128 +- (EXP(L - lz + LY - 5.0) + 1) >> 1, clamped to [-512, 508] (zonescreenxor's ybyte)
    a.movrr0(0x38, 0x5D); a.ld(0x78, ZN.LDH >> 8); a.ldm(0x02, 0x03, ireg=0, bank1=False); a.ldm(0x48, 0x49, ireg=0, bank1=True)
    a.an(0x49, 0xFF); z = L("vz"); a.jmp(z, cc="NZ")
    K = (M.LY - 1280) & 0xFFFF
    a.movrr(0x44, 0x02); a.movrr(0x45, 0x03); a.subm(0x44, ZN.LZC, 2)
    a.ld0(0x04, K & 0xFF); a.ld0(0x05, K >> 8); a.addm(0x44, 0x04, 2)
    a.movrr0(0x02, 0x44); a.movrr0(0x03, 0x45); a.cal("EXP")                          # $00:$01
    big, ng = L("vb"), L("vn")
    a.movrr(0x57, 0x01); a.sb(0x57, 0x05); a.jmp(big, cc="C", neg=True)              # >= 1280: v >= 640, clamped either way
    a.movrr(0x40, 0x00); a.movrr(0x41, 0x01); k = L("vr"); a.sb(0x40, 0xFF); a.jmp(k, cc="C"); a.sb(0x41, 0xFF)
    a.label(k); a.clc(); a.rodm(0x41, 0x40)                                          # v = (e + 1) >> 1
    a.an(0x48, 0xFF); a.jmp(ng, cc="NZ")
    a.ld0(0x00, 128); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2)                          # 128 + v
    cl = L("vc"); b1(a, 0x57, 0x41); a.sb(0x57, 2); a.jmp(big + "p", cc="C", neg=True)
    a.an(0x41, 0xFF); a.jmp(cl, cc="NZ", neg=True)
    b1(a, 0x57, 0x40); a.sb(0x57, 0xFD); a.jmp(big + "p", cc="C", neg=True)
    a.label(cl); a.movrr0(0x0C, 0x40); a.movrr0(0x0D, 0x41); a.rtn()
    a.label(ng)
    a.movrr0(0x00, 0x40); a.movrr0(0x01, 0x41); a.ld(0x40, 128); a.ld(0x41, 0); a.subm(0x40, 0x00, 2)
    a.movrr0(0x0C, 0x40); a.movrr0(0x0D, 0x41); a.rtn()
    a.label(big); a.an(0x48, 0xFF); a.jmp(big + "p", cc="NZ", neg=True)
    ld16(a, 0x0C, (-512) & 0xFFFF); a.rtn()
    a.label(big + "p"); ld16(a, 0x0C, 508); a.rtn()
    a.label(z); ld16(a, 0x0C, 128); a.rtn()
    a.label("VY_st")
    ld_ptr(a, 0x60, VYA); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x2A, 0, 7)
    s1 = L("s1"); a.an(0x6E, 0xFF); a.jmp(s1, cc="NZ")
    a.st_io(0x0C, 0, 0); a.st_io(0x0D, 0, 1); a.movrr(0x57, 0x2A)
    a.movrr(0x57, 0x2A)
    a.ld0(0x2B, 1); a.jmp(s1 + "f")
    a.label(s1); a.st_io(0x0C, 0, 2); a.st_io(0x0D, 0, 3); a.ld0(0x2B, 2)
    a.label(s1 + "f"); a.movrr(0x57, 0x2A); a.orrr(0x57, 0x2B); a.movrr0(0x2A, 0x57); a.st_io(0x2A, 0, 7); a.rtn()


def emit_quad(a):
    """QUAD: WA = the current side's quad of slots bank-1 $6C (lo), $6D (hi); $6B = 1: an opening (ends not
    true taken to the screen's sides). Cut to the screen's sides while X16, then bytes."""
    a.label("QUAD")
    for i, (k, sl) in enumerate(((0, 0x6D), (1, 0x65), (1, 0x64), (0, 0x6C))):     # (end 1: $64 lo, $65 hi)
        a.ld(0x6E, k); b1(a, 0x6F, sl); a.cal("VY")
        slot_i0(a); a.ld_io(0x0E, 0, 4 + 2 * k); a.ld_io(0x0F, 0, 5 + 2 * k)
        a.ldw(0, Q16 + 4 * i); a.st_io(0x0E, 0, 0); a.st_io(0x0F, 0, 1); a.st_io(0x0C, 0, 2); a.st_io(0x0D, 0, 3)
    def at(i, j, x):
        a.ld(0x69, (Q16 + 4 * i) & 0xFF); a.ld(0x6A, (Q16 + 4 * j) & 0xFF); ld16(a, 0x28, x); a.cal("AT16")
    def X(i, r): a.ldw(0, Q16 + 4 * i); a.ld_io(r, 0, 0); a.ld_io(r + 1, 0, 1)
    nx = L("qx")
    a.an(0x6B, 0xFF); a.jmp(nx, cc="NZ", neg=True)
    e0, e1 = L("e0"), L("e1")
    slot_i0(a); a.ld_io(0x0E, 0, 2); test8(a, 0x0E); a.jmp(e0, cc="NZ")
    X(0, 0x0C); jpos(a, 0x0C, e0 + "y"); a.jmp(e0)
    a.label(e0 + "y"); at(0, 1, 0); at(3, 2, 0)
    a.label(e0)
    slot_i0(a); a.ld_io(0x0E, 0, 3); test8(a, 0x0E); a.jmp(e1, cc="NZ")
    X(1, 0x0C); ld16(a, 0x0E, F.XW); jlt16(a, 0x0C, 0x0E, e1 + "y"); a.jmp(e1)
    a.label(e1 + "y"); at(1, 0, F.XW); at(2, 3, F.XW)
    a.label(e1)
    a.label(nx)
    c0, c1 = L("c0"), L("c1")
    X(0, 0x0C); jneg16(a, 0x0C, c0 + "y"); a.jmp(c0)
    a.label(c0 + "y"); at(0, 1, 0); at(3, 2, 0)
    a.label(c0)
    X(1, 0x0C); ld16(a, 0x0E, F.XW); jlt16(a, 0x0E, 0x0C, c1 + "y"); a.jmp(c1)
    a.label(c1 + "y"); at(1, 0, F.XW); at(2, 3, F.XW)
    a.label(c1)
    # WA = 4, then per point (x = (X + 8) >> 4, y lo, y hi); points 0, 3 share x, so do 1, 2
    a.ld0(0x01, 8); a.ld0(0x02, 0); a.ld(0x45, 4); a.ldw(2, WA - 1); a.stm(0x45, 0x45)
    a.ldw(0, Q16)
    a.ldm(0x41, 0x44, ireg=0); a.addm(0x41, 0x01, 2); a.didm(0x42, 0x41); b1(a, 0x46, 0x41)
    a.stm(0x41, 0x41); a.stm(0x43, 0x44)
    a.ldm(0x41, 0x44, ireg=0); a.addm(0x41, 0x01, 2); a.didm(0x42, 0x41)
    a.stm(0x41, 0x41); a.stm(0x43, 0x44)
    a.ldm(0x42, 0x45, ireg=0); a.stm(0x41, 0x41); a.stm(0x44, 0x45)
    a.ldm(0x42, 0x45, ireg=0); a.stm(0x46, 0x46); a.stm(0x44, 0x45)
    a.rtn()
    # AT16: point at Q16 low byte $69 = PQ (the other $6A) at X16 = $28:$29
    a.label("AT16")
    for lo, r in ((0x69, 0x20), (0x6A, 0x24)):
        a.movrr0(0x38, lo); a.ld(0x78, Q16 >> 8)
        for k in range(4): a.ld_io(r + k, 0, k)
    sw, dn, eq = L("w"), L("wd"), L("we")
    mov16(a, 0x0C, 0x24); sub16(a, 0x0C, 0x20); jneg16(a, 0x0C, sw); jzero(a, 0x0C, eq); a.jmp(dn)
    a.label(eq); jlt16(a, 0x26, 0x22, sw); a.jmp(dn)
    a.label(sw)
    for u, v in ((0x20, 0x24), (0x21, 0x25), (0x22, 0x26), (0x23, 0x27)):
        a.movrr(0x48, u); mov8_0(a, u, v); a.movrr0(v, 0x48)
    a.label(dn)
    mov16(a, 0x10, 0x28); sub16(a, 0x10, 0x20); mov16(a, 0x12, 0x26); sub16(a, 0x12, 0x22); a.cal("MULS")
    mov16(a, 0x18, 0x24); sub16(a, 0x18, 0x20); add_half(a, 0x18); a.cal("FDIV")
    add16(a, 0x10, 0x22)
    a.movrr0(0x38, 0x69); a.ld(0x78, Q16 >> 8)
    a.st_io(0x28, 0, 0); a.st_io(0x29, 0, 1); a.st_io(0x10, 0, 2); a.st_io(0x11, 0, 3); a.rtn()


def bytept(a, i, dst):
    """Q16 point i -> (x = (X + 8) >> 4, y) at dst."""
    a.ldw(0, Q16 + 4 * i); a.ld_io(0x0C, 0, 0); a.ld_io(0x0D, 0, 1); a.ld_io(0x0E, 0, 2); a.ld_io(0x0F, 0, 3)
    ZN.addi16(a, 0x0C, 8); a.movrr(0x40, 0x0C); a.movrr(0x41, 0x0D); a.shr16(0x40, 0x41, 4)
    a.movrr0(0x0C, 0x40)
    a.ldw(0, dst); a.st_io(0x0C, 0, 0); a.st_io(0x0E, 0, 1); a.st_io(0x0F, 0, 2)



CWP, CHLD, BSV = 0x5A80, 0x5A82, 0x5A84
TPG, TBT = 0x1500, 0x1600                         # ROM: per byte y, its toggle row's bitmap page and bit (row 64: dummy)


def tog_tables():
    rows = [min((v + 2) >> 2, 64) for v in range(256)]
    pg = bytes(ZN.BM + (r >> 3) if r < 64 else ZN.DUMMY for r in rows)
    bt = bytes(((0x8 >> (r % 4)) << (4 * ((r % 8) // 4))) if r < 64 else 1 for r in rows)
    return [(TPG, pg), (TBT, bt)]
CT = 0x3740                                       # ROM: corner spans: address lo, hi per side for end 0, then end 1; data
NG = len(F.SIDEP) if hasattr(F, "SIDEP") else 0


def corner_tables():
    import zonescreenxor as SX
    lo = [[0] * NG for _ in range(2)]; hi = [[0] * NG for _ in range(2)]; data = bytearray()
    for g in range(NG):
        for e in (0, 1):
            adr = CT + 4 * NG + len(data); lo[e][g], hi[e][g] = adr & 0xFF, adr >> 8
            sp = SX.OWN.get((g, e), [])
            data += bytes([len(sp)] + [v for t in sp for v in t])
    return [(CT, bytes(lo[0] + hi[0] + lo[1] + hi[1]) + bytes(data))]           # the window's pair pointer; the child window; B edge kept


def emit_cols(a):
    """Windows as column spans: x0, x1, then (top, bottom) bytes per column (255, 0: empty).
    DDAS: the edge P -> Q (PX < QX): bank-1 $48:$49 = y at PX's centre, $4A:$4B = r; bank-0 $08..$0B = steps,
    $12:$13 = 2 dx.
    COLS: WA's quad against window WLO:WHI, column by column: $50 = 0 toggles its top and bottom; 1 writes
    the clamped pairs as the window at CHLD ($55 = 1: not empty).
    CRS: the crease P -> Q: dots where the window's top <= y <= bottom."""
    a.label("DDAS")
    a.movrr(0x4D, QX_); a.subrr(0x4D, PX_)                                         # columns
    a.movrr0(0x18, 0x4D); a.movrr(0x57, 0x18); a.addrr(0x57, 0x18); a.movrr0(0x18, 0x57)   # 2 dx
    a.ld0(0x19, 0); k = L("dx"); a.jmp(k, cc="C", neg=True); a.ld0(0x19, 1)
    a.label(k)
    a.movrr(0x4E, QY_); a.movrr(0x4F, QY_ + 1); a.subm(0x4E, PY_, 2)                 # dy
    a.movrr0(0x16, 0x4E); a.movrr0(0x17, 0x4F); a.addm(0x4E, 0x16, 2)               # 2 dy
    a.movrr0(0x14, 0x4E); a.movrr0(0x15, 0x4F); a.ld0(0x16, 0)
    full, done, pos = L("df"), L("dd"), L("dp")
    a.bit_i(0x4F, 0x80); a.jmp(pos, cc="NZ"); a.ld0(0x16, 0xFF)
    # shallow (|dy| < dx): sq = 0 or -1, sr = 2 dy or 2 dy + 2 dx, no divide
    a.xr(0x4F, 0xFF); a.jmp(full, cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0xFF); a.jmp(full, cc="NZ")
    a.addrr(0x4E, 0x18); a.jmp(full, cc="C", neg=True)
    a.ld0(0x08, 0xFF); a.ld0(0x09, 0xFF); a.movrr0(0x0A, 0x4E); a.ld0(0x0B, 0)        # sq = -1, sr = 2 dy + 2 dx
    b1(a, 0x4A, 0x4E); a.shr(0x4A, 1); a.jmp("DD_t")                                  # r = dy + dx

    a.label(pos)
    a.an(0x4F, 0xFF); a.jmp(full, cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0xFF); a.jmp(full, cc="NZ")
    a.subrr(0x4E, 0x18); a.jmp(full, cc="C", neg=True); a.addrr(0x4E, 0x18)
    a.ld0(0x08, 0); a.ld0(0x09, 0); a.movrr0(0x0A, 0x4E); a.ld0(0x0B, 0)              # sq = 0, sr = 2 dy
    b1(a, 0x4A, 0x4E); a.shr(0x4A, 1); a.movrr0(0x1C, 0x4D); a.addrr(0x4A, 0x1C)     # r = dy + dx
    a.label("DD_t"); a.ld(0x4B, 0)                                                   # q = 0: y = PY
    a.movrr(0x57, 0x18); a.movrr0(0x12, 0x57); a.ld0(0x13, 0); a.movrr(0x48, PY_); a.movrr(0x49, PY_ + 1); a.rtn()
    a.label(full); b1(a, 0x5D, 0x4D); a.cal("DIV"); b1(a, 0x4D, 0x5D)               # sq $10:$11, sr $12:$13
    a.label(done)
    mov16(a, 0x08, 0x10); mov16(a, 0x0A, 0x12)                                      # (the steps)
    # q = sq >> 1 (+ 1 if sq odd), r = sr >> 1 (+ dx if sq even); Y = PY + q
    a.movrr(0x48, 0x10); a.movrr(0x49, 0x11); a.bit_i(0x49, 0x80); sg = L("es"); a.jmp(sg, cc="NZ"); a.stc(); a.jmp(sg + "c")
    a.label(sg); a.clc()
    a.label(sg + "c"); a.rodm(0x49, 0x48)
    a.movrr(0x4A, 0x12); a.movrr(0x4B, 0x13); a.clc(); a.rodm(0x4B, 0x4A)
    od, dn = L("eo"), L("en")
    a.movrr(0x57, 0x10); a.an(0x57, 1); a.jmp(od, cc="NZ")
    b1(a, 0x57, 0x4D); a.movrr0(0x1C, 0x57); a.ld0(0x1D, 0)
    b1(a, 0x57, 0x4D); a.movrr0(0x02, 0x57); a.ld0(0x03, 0); a.addm(0x4A, 0x02, 2); a.jmp(dn)   # even: r += dx
    a.label(od); a.sb(0x48, 0xFF); a.jmp(dn, cc="C"); a.sb(0x49, 0xFF)                    # odd: q += 1
    a.label(dn)
    mov16(a, 0x12, 0x18)                                                            # 2 dx -> $12:$13
    mov16(a, 0x00, PY_); a.addm(0x48, 0x00, 2)
    a.rtn()

    def span_setup(ex):                          # $5A = xa, $5B = xb -> $54 = c0, $51 = count, $5A = skip, CWP
        a.movrr0(0x38, WLO); b1(a, 0x78, WHI); a.ldm(0x58, 0x59, ireg=0, bank1=True)
        k1, k2, k3 = L("k1"), L("k2"), L("k3")
        a.bit_i(0x5B, 0x80); a.jmp(ex, cc="NZ", neg=True)                           # xb < 0 (off the left): nothing
        b1(a, 0x54, 0x5A); a.movrr0(0x1C, 0x58); b1(a, 0x57, 0x54); a.subrr(0x57, 0x1C); a.jmp(k1, cc="C", neg=True); b1(a, 0x54, 0x58)
        a.label(k1)
        a.movrr0(0x1C, 0x59); b1(a, 0x57, 0x5B); a.subrr(0x57, 0x1C); a.jmp(k2, cc="C"); b1(a, 0x5B, 0x59)
        a.label(k2)
        b1(a, 0x51, 0x5B); a.movrr0(0x1C, 0x54); a.subrr(0x51, 0x1C); a.jmp(ex, cc="C"); a.jmp(ex, cc="NZ", neg=True)
        a.movrr0(0x1C, 0x5A); b1(a, 0x5A, 0x54); a.subrr(0x5A, 0x1C)
        b1(a, 0x57, 0x54); a.movrr0(0x1C, 0x58); a.subrr(0x57, 0x1C); a.shl(0x57, 1); a.sb(0x57, 0xFE)
        b1(a, 0x5C, WLO); b1(a, 0x5D, WHI); a.movrr0(0x1C, 0x57); a.addrr(0x5C, 0x1C); a.jmp(k3, cc="C", neg=True); a.sb(0x5D, 0xFF)
        a.label(k3); ZN.stv8(a, 0x5C, CWP); ZN.stv8(a, 0x5D, CWP + 1)
    def step(y, r, d2, lb):
        a.addm(y, y - 0x40, 2); a.addm(r, r - 0x40, 2); a.tsbm(r, d2, 2); a.jmp(lb, cc="C")
        a.subm(r, d2, 2); a.sb(y, 0xFF); a.jmp(lb, cc="C"); a.sb(y + 1, 0xFF)
        a.label(lb)
    def sat(dst, y):
        k = L("st"); a.an(y + 1, 0xFF); a.jmp(k, cc="NZ")
        b1(a, dst, y); a.jmp(k + "d")
        a.label(k); a.ld(dst, 0); a.bit_i(y + 1, 0x80); a.jmp(k + "d", cc="NZ", neg=True); a.ld(dst, 0xFF)
        a.label(k + "d")
    def win_i1():
        a.movrr(0x52, 0x39); b1(a, 0x53, 0x79)
        ZN.ldv8(a, 0x5C, CWP); ZN.ldv8(a, 0x5D, CWP + 1); set_ireg(a, 1, 0x5C, 0x5D)
    def ldp(i, x):
        y = YOF[x]; a.ldw(0, WA + 1 + 3 * i); a.ld_io(x, 0, 0); a.ld_io(y, 0, 1); a.ld_io(y + 1, 0, 2)
    def tog(v):
        k = L("tg"); b1(a, 0x57, v); a.sb(0x57, 0xFE); a.jmp(k, cc="C", neg=True)
        a.shr(0x57, 2); a.movrr0(0x07, 0x57); a.sb(0x57, 0x80); a.movrr0(0x06, 0x57)
        a.ld_ro(0x78, 0x07, ireg=2); a.ld_ro(0x5E, 0x06, ireg=2); a.movrr0(0x38, 0x54)
        a.ld_io(0x1C, 0, 0); a.xorrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
        a.label(k)

    a.label("COLS")
    a.ld(0x55, 0)
    a.ldw(0, WA + 1); a.ldm(0x5A, 0x5A, ireg=0, bank1=True); a.ldw(0, WA + 4); a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
    span_setup("CO_x")
    hd = L("hd"); a.an(0x50, 0xFF); a.jmp(hd, cc="NZ", neg=True)
    ZN.ldv8(a, 0x5C, CHLD); ZN.ldv8(a, 0x5D, CHLD + 1); set_ireg(a, 0, 0x5C, 0x5D)
    a.movrr0(0x1C, 0x54); a.st_io(0x1C, 0, 0); a.movrr0(0x1C, 0x5B); a.st_io(0x1C, 0, 1)
    a.label(hd)
    ldp(3, PX_); ldp(2, QX_); a.cal("DDAS")
    a.ldw(0, BSV)
    for k in range(4): a.movrr0(0x1C, 0x48 + k); a.st_io(0x1C, 0, k)
    mov16(a, 0x0C, 0x08); mov16(a, 0x0E, 0x0A)
    ldp(0, PX_); ldp(1, QX_); a.cal("DDAS")
    a.ldw(0, BSV)
    for k in range(4): a.ld_io(0x1C, 0, k); a.movrr(0x4C + k, 0x1C)
    mov16(a, 0x16, 0x12)
    a.label("CO_k"); a.an(0x5A, 0xFF); a.jmp("CO_g", cc="NZ", neg=True)
    step(0x48, 0x4A, 0x12, L("s1")); step(0x4C, 0x4E, 0x16, L("s2")); a.sb(0x5A, 1); a.jmp("CO_k")
    a.label("CO_g")
    win_i1()
    o1 = L("o1"); a.an(0x50, 0xFF); a.jmp(o1, cc="NZ", neg=True)
    ZN.ldv8(a, 0x5C, CHLD); ZN.ldv8(a, 0x5D, CHLD + 1); a.sb(0x5C, 0xFF); a.jmp(o1 + "c", cc="C"); a.sb(0x5D, 0xFF)
    a.label(o1 + "c"); set_ireg(a, 0, 0x5C, 0x5D); a.jmp("CO_l")
    a.label(o1); a.jmp("CF_s")
    a.label("CO_l")
    a.ldm(0x5C, 0x5D, ireg=1, bank1=True)
    sat(0x58, 0x48); sat(0x59, 0x4C)
    m1, m2 = L("m1"), L("m2")
    a.movrr0(0x1C, 0x5C); b1(a, 0x57, 0x58); a.subrr(0x57, 0x1C); a.jmp(m1, cc="C", neg=True); b1(a, 0x58, 0x5C)
    a.label(m1)
    a.movrr0(0x1C, 0x5D); b1(a, 0x57, 0x59); a.subrr(0x57, 0x1C); a.jmp(m2, cc="C"); b1(a, 0x59, 0x5D)
    a.label(m2)
    a.an(0x50, 0xFF); a.jmp("CO_o", cc="NZ")
    a.movrr0(0x1C, 0x59); b1(a, 0x57, 0x58); a.subrr(0x57, 0x1C)
    a.jmp("CO_n", cc="C", neg=True)
    tog(0x58); tog(0x59); a.jmp("CO_n")
    a.label("CO_o")
    a.movrr0(0x1C, 0x59); b1(a, 0x57, 0x58); a.subrr(0x57, 0x1C)
    e = L("ce"); a.jmp(e, cc="C", neg=True); a.ld(0x55, 1); a.jmp(e + "s")
    a.label(e); a.ld(0x58, 0xFF); a.ld(0x59, 0)
    a.label(e + "s"); a.stm(0x58, 0x59, ireg=0, bank1=True)
    a.label("CO_n")
    step(0x48, 0x4A, 0x12, L("s3")); step(0x4C, 0x4E, 0x16, L("s4"))
    a.sb(0x54, 0xFF); a.sb(0x51, 1); a.jmp("CO_l", cc="NZ")
    a.movrr0(0x39, 0x52); b1(a, 0x79, 0x53)
    a.label("CO_x"); a.rtn()

    # the face loop: per column, top lo = max(y_top, wt), bottom hi = min(y_bot, wb) (bank 0 $06, $07),
    # toggles at both if lo < hi, through the byte-y tables TPG (page) and TBT (bit)
    a.label("CF_s"); a.ldw(2, TPG)
    a.label("CF_l")
    a.ldm(0x5C, 0x5D, ireg=1, bank1=True); a.movrr0(0x38, 0x54)
    a.an(0x49, 0xFF); a.jmp("CF_r1", cc="NZ")
    a.movrr0(0x06, 0x48); a.subrr(0x5C, 0x06); a.jmp("CF_d1", cc="C")                # wt < y: lo = y
    a.addrr(0x5C, 0x06); a.movrr0(0x06, 0x5C)                                       # lo = wt
    a.label("CF_d1")
    a.an(0x4D, 0xFF); a.jmp("CF_r2", cc="NZ")
    a.movrr0(0x07, 0x4C); a.subrr(0x5D, 0x07); a.jmp("CF_d2", cc="C", neg=True)       # y <= wb: hi = y
    a.addrr(0x5D, 0x07); a.movrr0(0x07, 0x5D)                                       # hi = wb
    a.label("CF_d2")
    a.movrr(0x57, 0x06); a.subrr(0x57, 0x07); a.jmp("CF_n", cc="C", neg=True)
    a.ld_ro(0x78, 0x06, ireg=2); a.ld(0x7A, TBT >> 8); a.ld_ro(0x5E, 0x06, ireg=2)
    a.ld_io(0x1C, 0, 0); a.xorrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
    a.ld_ro(0x5E, 0x07, ireg=2); a.ld(0x7A, TPG >> 8); a.ld_ro(0x78, 0x07, ireg=2)
    a.ld_io(0x1C, 0, 0); a.xorrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
    a.label("CF_n")
    step(0x48, 0x4A, 0x12, L("s6")); step(0x4C, 0x4E, 0x16, L("s7"))
    a.sb(0x54, 0xFF); a.sb(0x51, 1); a.jmp("CF_l", cc="NZ")
    a.movrr0(0x39, 0x52); b1(a, 0x79, 0x53); a.rtn()
    a.label("CF_r1")                                                                # top off the screen
    k = L("r1"); a.bit_i(0x49, 0x80); a.jmp(k, cc="NZ"); a.movrr0(0x06, 0x5C); a.jmp("CF_d1")
    a.label(k); a.ld0(0x06, 0xFF); a.jmp("CF_d1")
    a.label("CF_r2")                                                                # bottom off the screen
    k = L("r2"); a.bit_i(0x4D, 0x80); a.jmp(k, cc="NZ"); a.ld0(0x07, 0); a.jmp("CF_d2")
    a.label(k); a.movrr0(0x07, 0x5D); a.jmp("CF_d2")

    a.label("CRS")
    a.movrr(0x5A, PX_); a.movrr(0x5B, QX_)
    span_setup("CS_x")
    a.cal("DDAS")
    a.label("CS_k"); a.an(0x5A, 0xFF); a.jmp("CS_g", cc="NZ", neg=True)
    step(0x48, 0x4A, 0x12, L("s5")); a.sb(0x5A, 1); a.jmp("CS_k")
    a.label("CS_g")
    win_i1(); a.ldw(2, ZN.ROWPG)
    a.label("CS_l")
    a.ldm(0x5C, 0x5D, ireg=1, bank1=True)
    no = L("cn")
    a.an(0x49, 0xFF); a.jmp(no, cc="NZ")
    b1(a, 0x57, 0x48); a.movrr0(0x1C, 0x5C); a.subrr(0x57, 0x1C); a.jmp(no, cc="C")
    b1(a, 0x57, 0x5D); a.movrr0(0x1C, 0x48); a.subrr(0x57, 0x1C); a.jmp(no, cc="C")
    b1(a, 0x57, 0x48); a.shr(0x57, 2)                                               # toggles at rows r, r + 1
    for _ in range(2):
        a.movrr0(0x07, 0x57); a.sb(0x57, 0x80); a.movrr0(0x06, 0x57)
        a.ld_ro(0x78, 0x07, ireg=2); a.ld_ro(0x5E, 0x06, ireg=2); a.movrr0(0x38, 0x54)
        a.ld_io(0x1C, 0, 0); a.xorrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
        a.movrr(0x57, 0x07); a.sb(0x57, 0xFF)
    a.label(no)
    step(0x48, 0x4A, 0x12, L("s6"))
    a.sb(0x54, 0xFF); a.sb(0x51, 1); a.jmp("CS_l", cc="NZ")
    a.movrr0(0x39, 0x52); b1(a, 0x79, 0x53)
    a.label("CS_x"); a.rtn()


def emit_edge(a):
    """EDGE: P, Q (bytes x, y) -> per column c in [P.x, Q.x) the y at its centre: bank-1 $6D = 0: toggle at
    row clamp((y + 2) >> 2, 0, 64); 1: a dot at row y >> 2 if on screen. One FDIV: 2 dy = sq 2 dx + sr."""
    a.label("EDGE")
    canon_pq(a)
    a.movrr(0x57, QX_); a.subrr(0x57, PX_); a.jmp("ED_go", cc="NZ"); a.rtn()
    a.label("ED_go")
    b1(a, 0x4D, 0x57)                                                              # columns
    a.movrr0(0x18, 0x57); a.ld0(0x19, 0); add16(a, 0x18, 0x18)                       # 2 dx
    mov16(a, 0x14, QY_); sub16(a, 0x14, PY_); add16(a, 0x14, 0x14)                   # 2 dy (24-bit)
    a.ld0(0x16, 0); p = L("ep"); jneg16(a, 0x14, p + "n"); a.jmp(p)
    a.label(p + "n"); a.ld0(0x16, 0xFF)
    a.label(p); b1(a, 0x5D, 0x4D); a.cal("DIV"); b1(a, 0x4D, 0x5D)                  # sq $10:$11, sr $12:$13
    mov16(a, 0x08, 0x10); mov16(a, 0x0A, 0x12)                                      # (the steps)
    # q = sq >> 1 (+ 1 if sq odd), r = sr >> 1 (+ dx if sq even); Y = PY + q
    a.movrr(0x48, 0x10); a.movrr(0x49, 0x11); a.bit_i(0x49, 0x80); sg = L("es"); a.jmp(sg, cc="NZ"); a.stc(); a.jmp(sg + "c")
    a.label(sg); a.clc()
    a.label(sg + "c"); a.rodm(0x49, 0x48)
    a.movrr(0x4A, 0x12); a.movrr(0x4B, 0x13); a.clc(); a.rodm(0x4B, 0x4A)
    od, dn = L("eo"), L("en")
    a.movrr(0x57, 0x10); a.an(0x57, 1); a.jmp(od, cc="NZ")
    b1(a, 0x57, 0x4D); a.movrr0(0x1C, 0x57); a.ld0(0x1D, 0)
    a.movrr0(0x0C, 0x4D)
    b1(a, 0x57, 0x4D); a.movrr0(0x02, 0x57); a.ld0(0x03, 0); a.addm(0x4A, 0x02, 2); a.jmp(dn)   # even: r += dx
    a.label(od); a.sb(0x48, 0xFF); a.jmp(dn, cc="C"); a.sb(0x49, 0xFF)                    # odd: q += 1
    a.label(dn)
    mov16(a, 0x12, 0x18)                                                            # 2 dx -> $12:$13
    mov16(a, 0x0C, PY_)
    mov16(a, 0x00, PY_); a.addm(0x48, 0x00, 2)                                       # Y
    a.ldw(2, ZN.ROWPG)
    a.an(0x6D, 0xFF); a.jmp("ED_dot", cc="NZ")
    # toggles: Y + 2, row clamp((Y + 2) >> 2, 0, 64) (64: no toggle)
    a.sb(0x48, 0xFE); a.jmp("ED_t0", cc="C"); a.sb(0x49, 0xFF)
    a.label("ED_t0")
    a.movrr(0x4C, PX_)
    a.label("ED_t")
    a.movrr0(0x38, 0x4C)
    a.an(0x49, 0xFF); a.jmp("ED_th", cc="NZ")
    b1(a, 0x57, 0x48); a.shr(0x57, 2); a.movrr0(0x07, 0x57); a.sb(0x57, 0x80); a.movrr0(0x06, 0x57)
    a.label("ED_tt")
    a.ld_ro(0x78, 0x07, ireg=2); a.ld_ro(0x5E, 0x06, ireg=2)
    a.ld_io(0x1C, 0, 0); a.xorrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
    a.label("ED_tn")
    a.addm(0x48, 0x08, 2); a.addm(0x4A, 0x0A, 2); a.tsbm(0x4A, 0x12, 2); a.jmp("ED_tc", cc="C")
    a.subm(0x4A, 0x12, 2); a.sb(0x48, 0xFF); a.jmp("ED_tc", cc="C"); a.sb(0x49, 0xFF)
    a.label("ED_tc")
    a.sb(0x4C, 0xFF); a.sb(0x4D, 1); a.jmp("ED_t", cc="NZ"); a.rtn()
    a.label("ED_th")
    a.bit_i(0x49, 0x80); a.jmp("ED_tn", cc="NZ")                                   # >= 256: row 64
    a.ld0(0x07, 0); a.ld0(0x06, 0x80); a.jmp("ED_tt")
    # dots: row Y >> 2 when 0 <= Y < 256, column + 128
    a.label("ED_dot")
    a.movrr(0x4C, PX_); a.sb(0x4C, 0x80)
    a.label("ED_d")
    a.an(0x49, 0xFF); a.jmp("ED_dn", cc="NZ")
    a.movrr0(0x38, 0x4C)
    b1(a, 0x57, 0x48); a.shr(0x57, 2); a.movrr0(0x07, 0x57); a.sb(0x57, 0x80); a.movrr0(0x06, 0x57)
    a.ld_ro(0x78, 0x07, ireg=2); a.ld_ro(0x5E, 0x06, ireg=2)
    a.ld_io(0x1C, 0, 0); a.orrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
    a.label("ED_dn")
    a.addm(0x48, 0x08, 2); a.addm(0x4A, 0x0A, 2); a.tsbm(0x4A, 0x12, 2); a.jmp("ED_dc", cc="C")
    a.subm(0x4A, 0x12, 2); a.sb(0x48, 0xFF); a.jmp("ED_dc", cc="C"); a.sb(0x49, 0xFF)
    a.label("ED_dc")
    a.sb(0x4C, 0xFF); a.sb(0x4D, 1); a.jmp("ED_d", cc="NZ"); a.rtn()
    # ROWC: bank-0 $07 = clamp(($14:$15 + 2) >> 2, 0, 64)
    a.label("ROWC")
    ZN.addi16(a, 0x14, 2); r0, r1 = L("r0"), L("r1")
    jneg16(a, 0x14, r0); test8(a, 0x15); a.jmp(r1, cc="NZ")
    a.movrr(0x57, 0x14); a.shr(0x57, 2); a.movrr0(0x07, 0x57); a.rtn()
    a.label(r0); a.ld0(0x07, 0); a.rtn()
    a.label(r1); a.ld0(0x07, 64); a.rtn()
    # DOT: the dot layer's bit at row bank-0 $07 (0..63), column XR (bytes 128.. of the row band's page)
    a.label("DOT")
    a.ldw(0, ZN.ROWBIT); a.ld_ro(0x5E, 0x07); a.ldw(0, ZN.ROWPG); a.ld_ro(0x78, 0x07)
    a.movrr(0x57, XR); a.sb(0x57, 0x80); a.movrr0(0x38, 0x57)
    a.ld_io(0x1C, 0, 0); a.orrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0); a.rtn()
    # TOGR: toggle the bit at row bank-0 $07 (0..64), column XR
    a.label("TOGR")
    a.ldw(0, ZN.ROWBIT); a.ld_ro(0x5E, 0x07); a.ldw(0, ZN.ROWPG); a.ld_ro(0x78, 0x07)
    a.movrr(0x57, XR); a.movrr0(0x38, 0x57)
    a.ld_io(0x1C, 0, 0); a.xorrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0); a.rtn()
    # TOGS: every edge of WA
    a.label("TOGS")
    a.ldw(0, WA); a.ldm(0x6B, 0x6B, ireg=0, bank1=True); a.ld(0x6C, 0); a.ld(0x6D, 0)
    a.label("TS_l")
    b1(a, 0x57, 0x6C); a.movrr0(0x1C, 0x6B); a.subrr(0x57, 0x1C); a.jmp("TS_go", cc="NZ"); a.rtn()
    a.label("TS_go")
    pt_lo(a, 0x69, 0x6C, WA & 0xFF); ld_pt(a, 0x69, WA >> 8, PX_)
    b1(a, 0x6A, 0x6C); a.sb(0x6A, 0xFF); b1(a, 0x57, 0x6A); a.movrr0(0x1C, 0x6B); a.subrr(0x57, 0x1C)
    w = L("tw"); a.jmp(w, cc="NZ"); a.ld(0x6A, 0)
    a.label(w); pt_lo(a, 0x69, 0x6A, WA & 0xFF); ld_pt(a, 0x69, WA >> 8, QX_)
    ZN.stv8(a, 0x6B, ENDC); ZN.stv8(a, 0x6C, ENDC + 1)
    a.cal("EDGE")
    ZN.ldv8(a, 0x6B, ENDC); ZN.ldv8(a, 0x6C, ENDC + 1); a.ld(0x6D, 0)
    a.sb(0x6C, 0xFF); a.jmp("TS_l")


def emit_wedge(a):
    """WEDGE: A, B = window points WI, WI + 1 (mod WN) of WLO:WHI; VERT, SENSE."""
    a.label("WEDGE")
    def win_pt(j, x):
        pt_lo(a, 0x69, j, 0); b1(a, 0x57, 0x69); a.movrr0(0x1C, WLO); a.addrr(0x57, 0x1C); b1(a, 0x69, 0x57)
        ld_pt(a, 0x69, "63", x)
    win_pt(WI, AX)
    b1(a, 0x6A, WI); a.sb(0x6A, 0xFF); b1(a, 0x57, 0x6A); a.movrr0(0x1C, WN); a.subrr(0x57, 0x1C)
    w0 = L("w0"); a.jmp(w0, cc="NZ"); a.ld(0x6A, 0)
    a.label(w0); win_pt(0x6A, BX)
    a.ld(VERT, 0); a.ld(SENSE, 0); nv = L("nv")
    a.movrr(0x57, AX); a.subrr(0x57, BX); a.jmp(nv, cc="NZ"); a.ld(VERT, 1)
    jlt16(a, AY, BY, nv + "s"); a.jmp(nv)
    a.label(nv + "s"); a.ld(SENSE, 1)
    a.label(nv); a.rtn()


def emit_cseg(a):
    """CSEG: the crease P, Q (bytes) clipped to the window WLO:WHI, then its dots."""
    a.label("CSEG")
    if DBG.get("log"): a.cal("LOGPQ")
    a.movrr0(0x38, WLO); b1(a, 0x78, WHI); a.ldm(WN, WN, ireg=0, bank1=True); a.ld(WI, 0)
    a.label("CS_e")
    b1(a, 0x57, WI); a.movrr0(0x1C, WN); a.subrr(0x57, 0x1C); a.jmp("CS_go", cc="NZ")
    if DBG.get("log"): a.cal("LOGPQ")
    a.ld(0x6D, 1); a.jmp("EDGE")
    a.label("CS_go")
    if DBG.get("log"): a.cal("LOGPQ")
    a.cal("WEDGE")
    def cls(sv, cl):                                                              # side of P -> sv (RAM or bank 1), its class -> cl
        a.cal("SIDEV")
        if isinstance(sv, int) and sv < 0x80:
            for k in range(4): a.movrr(sv + k, 0x14 + k)
        else: ZN.stv(a, 0x14, SVP, 4)
        a.ld(cl, 0x80); cz = L("cz"); test8(a, 0x17, 0x80); a.jmp(cz, cc="NZ")
        a.ld(cl, 0); a.movrr(0x57, 0x14)
        for k in (1, 2, 3): a.orrr(0x57, 0x14 + k)
        a.jmp(cz, cc="NZ", neg=True); a.ld(cl, 1)
        a.label(cz)
    cls(None, 0x64); swap3(a, PX_, QX_); cls(0x6C, 0x65); swap3(a, PX_, QX_)
    nx = L("nx")
    # both out: none
    o1 = L("o1"); a.bit_i(0x64, 0x80); a.jmp(o1, cc="NZ"); a.bit_i(0x65, 0x80); a.jmp(o1, cc="NZ"); a.rtn()
    a.label(o1)
    # neither out: next edge
    o2 = L("o2"); a.bit_i(0x64, 0x80); a.jmp(o2, cc="NZ", neg=True); a.bit_i(0x65, 0x80); a.jmp(nx, cc="NZ")
    a.label(o2)
    # one out: the other 0 -> both the other
    z = L("z"); a.an(0x64, 0xFF); a.jmp(z, cc="NZ", neg=True); a.an(0x65, 0xFF); a.jmp(z, cc="NZ", neg=True)
    a.ld(0x6E, 0); po = L("po"); a.bit_i(0x64, 0x80); a.jmp(po, cc="NZ"); a.ld(0x6E, 1)     # $6E = 1: P is out
    a.label(po)
    a.ldw(0, SEGS)
    for k, r in enumerate((PX_, PY_, PY_ + 1, QX_, QY_, QY_ + 1)): a.st_io(r, 0, k)
    ZN.stv8(a, 0x6E, SEGS + 6)
    vl = L("vl"); a.an(VERT, 0xFF); a.jmp(vl, cc="NZ", neg=True); a.cal("ATX"); a.jmp(vl + "d")
    a.label(vl); ZN.ldv(a, 0x0C, SVP, 4)
    for k in range(4): a.movrr(0x68 + k, 0x0C + k)
    a.cal("ATL")
    a.label(vl + "d")
    a.ldw(0, SEGS)
    for k, r in enumerate((PX_, PY_, PY_ + 1, QX_, QY_, QY_ + 1)): a.ld_io(r, 0, k)
    ZN.ldv8(a, 0x6E, SEGS + 6)
    qo = L("qo"); a.an(0x6E, 0xFF); a.jmp(qo, cc="NZ", neg=True)
    mov8_0(a, PX_, OX); mov16(a, PY_, OY); a.jmp(nx)
    a.label(qo); mov8_0(a, QX_, OX); mov16(a, QY_, OY); a.jmp(nx)
    a.label(z)                                                                    # P out (Q = 0): P = Q; else Q = P
    zq = L("zq"); a.bit_i(0x64, 0x80); a.jmp(zq, cc="NZ")
    mov8_0(a, PX_, QX_); mov16(a, PY_, QY_); a.jmp(nx)
    a.label(zq); mov8_0(a, QX_, PX_); mov16(a, QY_, PY_)
    a.label(nx); a.sb(WI, 0xFF); a.jmp("CS_e")


def emit_corner(a):
    """CORN: the corner line at end KEND of the current side (a true end whose column is on screen)."""
    a.label("CORN")
    ZN.ldv8(a, 0x6E, KEND)
    slot_i0(a); t1 = L("t1"); a.an(0x6E, 0xFF); a.jmp(t1, cc="NZ")
    a.ld_io(0x0E, 0, 2); a.ld_io(0x0C, 0, 4); a.ld_io(0x0D, 0, 5); a.jmp(t1 + "d")
    a.label(t1); a.ld_io(0x0E, 0, 3); a.ld_io(0x0C, 0, 6); a.ld_io(0x0D, 0, 7)
    a.label(t1 + "d")
    g = L("cg"); test8(a, 0x0E); a.jmp(g, cc="NZ"); a.rtn()
    a.label(g); g2 = L("cg"); jneg16(a, 0x0C, g2 + "r"); a.jmp(g2)
    a.label(g2 + "r"); a.rtn()
    a.label(g2)
    a.movrr(0x40, 0x0C); a.movrr(0x41, 0x0D)
    for _ in range(4): a.clc(); a.rodm(0x41, 0x40)
    g3 = L("cg"); b1(a, 0x57, 0x41); a.an(0x57, 0xFF); a.jmp(g3, cc="NZ", neg=True); a.rtn()
    a.label(g3); b1(a, 0x57, 0x40); a.sb(0x57, 96); g4 = L("cg"); a.jmp(g4, cc="C"); a.rtn()
    a.label(g4); ZN.stv8(a, 0x40, COLV)
    # the window's (top, bottom) at the column (none outside its span)
    win_of(a)
    a.movrr0(0x38, WLO); b1(a, 0x78, WHI); a.ldm(0x58, 0x59, ireg=0, bank1=True)
    a.movrr0(0x1C, 0x58); b1(a, 0x57, 0x40); a.subrr(0x57, 0x1C); a.jmp("CR_r", cc="C")
    a.movrr0(0x1C, 0x59); b1(a, 0x57, 0x40); a.subrr(0x57, 0x1C); a.jmp("CR_r", cc="C", neg=True)
    b1(a, 0x57, 0x40); a.movrr0(0x1C, 0x58); a.subrr(0x57, 0x1C); a.shl(0x57, 1); a.sb(0x57, 0xFE)
    b1(a, 0x5C, WLO); b1(a, 0x5D, WHI); a.movrr0(0x1C, 0x57); a.addrr(0x5C, 0x1C); k = L("ck"); a.jmp(k, cc="C", neg=True); a.sb(0x5D, 0xFF)
    a.label(k); set_ireg(a, 0, 0x5C, 0x5D)
    a.ld_io(0x10, 0, 0); a.ld_io(0x12, 0, 1); a.ld0(0x11, 0); a.ld0(0x13, 0); ZN.stv(a, 0x10, RG); ZN.stv(a, 0x12, RG + 2)
    h = L("rh"); a.jmp(h)
    a.label("CR_r"); a.rtn()
    a.label(h)
    # its spans (the owner's, merged; none for the others): CT tables [end k ^ swapped][GID]
    slot_i0(a); a.ld_io(0x26, 0, 12); a.movrr(0x66, 0x26)
    ZN.ldv8(a, 0x57, KEND); a.movrr0(0x1C, 0x66); a.xorrr(0x57, 0x1C)
    a.movrr0(0x07, GID); e1 = L("e1"); a.jmp(e1, cc="NZ")
    a.ldw(0, CT); a.ld_ro(0x60, 0x07); a.ldw(0, CT + NG); a.ld_ro(0x61, 0x07); a.jmp(e1 + "d")
    a.label(e1); a.ldw(0, CT + 2 * NG); a.ld_ro(0x60, 0x07); a.ldw(0, CT + 3 * NG); a.ld_ro(0x61, 0x07)
    a.label(e1 + "d"); st_ptr(a, 0x60, CURP)
    rd(a, 0x67); ZN.stv8(a, 0x67, FCNT)
    sp = L("sp"); a.label(sp)
    ZN.ldv8(a, 0x67, FCNT); a.an(0x67, 0xFF); a.jmp(sp + "d", cc="NZ", neg=True); a.sb(0x67, 1); ZN.stv8(a, 0x67, FCNT)
    rd(a, 0x64); rd(a, 0x65)                                                          # top, bottom height ids
    for r, at in ((0x64, SEGS), (0x65, SEGS + 2)):
        ZN.ldv8(a, 0x6E, KEND); b1(a, 0x57, r); a.shl(0x57, 2); b1(a, 0x5D, 0x57); a.cal("VYH"); ZN.stv(a, 0x0C, at)
    ZN.ldv(a, 0x10, RG, 4); ZN.ldv(a, 0x18, SEGS, 4)                                  # rg min $10, max $12; ya $18, yb $1A
    m1, m2 = L("m1"), L("m2")
    jlt16(a, 0x18, 0x10, m1); mov16(a, 0x10, 0x18)
    a.label(m1); jlt16(a, 0x1A, 0x12, m2 + "y"); a.jmp(m2)
    a.label(m2 + "y"); mov16(a, 0x12, 0x1A)
    a.label(m2)
    mov16(a, 0x14, 0x12); a.cal("ROWC"); a.movrr(0x65, 0x07)
    mov16(a, 0x14, 0x10); a.cal("ROWC"); a.movrr(0x64, 0x07)
    b1(a, 0x57, 0x64); a.movrr0(0x1C, 0x65); a.subrr(0x57, 0x1C); a.jmp(sp, cc="C", neg=True)
    ZN.ldv(a, XR, COLV, 1)
    a.movrr0(0x07, 0x64); a.cal("TOGR"); a.movrr0(0x07, 0x65); a.cal("TOGR"); a.jmp(sp)
    a.label(sp + "d"); a.rtn()


def win_of(a):                                   # WLO:WHI = WPT[NDEP]
    b1(a, 0x57, NDEP); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.sb(0x57, (-(WPT & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, WPT >> 8); a.ldm(WLO, WHI, ireg=0, bank1=True)


def emit_side(a):
    """SIDE: the current side's faces, creases and corner lines in the current window."""
    a.label("SIDE")
    slot_i0(a); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14)
    a.movrr(0x60, 0x26); a.movrr(0x61, 0x27); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 8)
    a.movrr(0x57, 0x26); a.addrr(0x57, 0x28); a.sb(0x57, 0xF5)                     # + 11 + nh: the faces' count
    b1(a, 0x60, 0x57); st_ptr(a, 0x60, CURP)
    # X1 > X0 -> KEND = 1 (faces and creases drawn)
    slot_i0(a); a.ld_io(0x0C, 0, 4); a.ld_io(0x0D, 0, 5); a.ld_io(0x0E, 0, 6); a.ld_io(0x0F, 0, 7)
    a.ld(0x57, 0); w = L("wd"); jlt16(a, 0x0C, 0x0E, w + "y"); a.jmp(w)
    a.label(w + "y"); a.ld(0x57, 1)
    a.label(w); ZN.stv8(a, 0x57, DRAWN)
    rd(a, 0x67); ZN.stv8(a, 0x67, FCNT)
    fl = L("fa"); a.label(fl)
    ZN.ldv8(a, 0x67, FCNT); a.an(0x67, 0xFF); a.jmp(fl + "d", cc="NZ", neg=True); a.sb(0x67, 1); ZN.stv8(a, 0x67, FCNT)
    rd(a, 0x6C); rd(a, 0x6D)
    if F.D.RAMPS: rd(a, 0x64); rd(a, 0x65)                                          # a ramp's: end 1's slots
    else: b1(a, 0x64, 0x6C); b1(a, 0x65, 0x6D)
    ZN.ldv8(a, 0x57, DRAWN); a.an(0x57, 0xFF); a.jmp(fl, cc="NZ", neg=True)
    a.ld(0x6B, 0); a.cal("QUAD")
    if DBG.get("log"): a.cal("LOGWA")
    win_of(a); a.ld(0x50, 0); a.cal("COLS")
    a.jmp(fl)
    a.label(fl + "d")
    # creases
    rd(a, 0x67); ZN.stv8(a, 0x67, FCNT)
    cl = L("cr"); a.label(cl)
    ZN.ldv8(a, 0x67, FCNT); a.an(0x67, 0xFF); a.jmp(cl + "d", cc="NZ", neg=True); a.sb(0x67, 1); ZN.stv8(a, 0x67, FCNT)
    rd(a, 0x66); rd(a, 0x65)                                                         # slot, condition
    ZN.ldv8(a, 0x57, DRAWN); a.an(0x57, 0xFF); a.jmp(cl, cc="NZ", neg=True)
    ok = L("ok")
    a.an(0x65, 0xFF); a.jmp(ok, cc="NZ", neg=True)
    slot_i0(a); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14); a.movrr(0x60, 0x26); a.movrr(0x61, 0x27)
    a.movrr0(0x1C, 0x66); a.addrr(0x60, 0x1C); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 9)
    a.movrr(0x57, 0x28); a.shl(0x57, 2); a.sb(0x57, (-(ZN.LDH & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
    a.ld(0x78, ZN.LDH >> 8); a.ld_io(0x2A, 0, 2); a.ld_io(0x2B, 0, 3)               # eye below h, eye at h
    c2 = L("c2"); a.bit_i(0x65, 1); a.jmp(c2, cc="NZ")
    test8(a, 0x2A); a.jmp(ok, cc="NZ"); test8(a, 0x2B); a.jmp(ok, cc="NZ"); a.jmp(cl)  # h >= eye
    a.label(c2); test8(a, 0x2A); a.jmp(ok, cc="NZ", neg=True); a.jmp(cl)               # h <= eye
    a.label(ok)
    for i, k in ((0, 0), (1, 1)):
        a.ld(0x6E, k); b1(a, 0x6F, 0x66); a.cal("VY")
        slot_i0(a); a.ld_io(0x0E, 0, 4 + 2 * k); a.ld_io(0x0F, 0, 5 + 2 * k)
        a.ldw(0, Q16 + 4 * i); a.st_io(0x0E, 0, 0); a.st_io(0x0F, 0, 1); a.st_io(0x0C, 0, 2); a.st_io(0x0D, 0, 3)
    def at(i, j, x):
        a.ld(0x69, (Q16 + 4 * i) & 0xFF); a.ld(0x6A, (Q16 + 4 * j) & 0xFF); ld16(a, 0x28, x); a.cal("AT16")
    c0, c1 = L("c0"), L("c1")
    a.ldw(0, Q16); a.ld_io(0x0C, 0, 0); a.ld_io(0x0D, 0, 1); jneg16(a, 0x0C, c0 + "y"); a.jmp(c0)
    a.label(c0 + "y"); at(0, 1, 0)
    a.label(c0)
    a.ldw(0, Q16 + 4); a.ld_io(0x0C, 0, 0); a.ld_io(0x0D, 0, 1); ld16(a, 0x0E, F.XW); jlt16(a, 0x0E, 0x0C, c1 + "y"); a.jmp(c1)
    a.label(c1 + "y"); at(1, 0, F.XW)
    a.label(c1)
    bytept(a, 0, SEGS + 8); bytept(a, 1, SEGS + 11)
    a.ldw(0, SEGS + 8)
    for k, r in enumerate((PX_, PY_, PY_ + 1, QX_, QY_, QY_ + 1)): a.ld_io(r, 0, k)
    win_of(a); a.cal("CRS")
    a.jmp(cl)
    a.label(cl + "d")
    for k in (0, 1):
        a.ld(0x57, k); ZN.stv8(a, 0x57, KEND); a.cal("CORN")
    a.rtn()


DBG = {}
LOGP, LOGB = 0x59B0, 0x5B40                       # (debug) the log's next address; the log (16-byte entries)


def emit_log(a):
    a.label("LOGWA")                              # (debug) the first 15 bytes of WA, then the window's address
    ld_ptr(a, 0x6E, LOGP); b1(a, 0x57, 0x6F); a.sb(0x57, 0x5F); a.jmp("LG_r", cc="C", neg=True)
    a.ldw(0, WA); a.ldm(0x48, 0x4F, ireg=0, bank1=True); set_ireg(a, 2, 0x6E, 0x6F); a.stm(0x48, 0x4F, ireg=2)
    a.ldm(0x48, 0x4E, ireg=0, bank1=True); b1(a, 0x4F, NDEP); a.stm(0x48, 0x4F, ireg=2)
    a.movrr(0x6E, 0x3A); b1(a, 0x6F, 0x7A); st_ptr(a, 0x6E, LOGP)
    a.label("LG_r"); a.rtn()
    a.label("LOGPQ")                              # (debug) $EE, then P, Q
    ld_ptr(a, 0x6E, LOGP); b1(a, 0x57, 0x6F); a.sb(0x57, 0x5F); a.jmp("LG_r", cc="C", neg=True)
    set_ireg(a, 2, 0x6E, 0x6F); a.ld(0x48, 0xEE)
    for k, r in enumerate((PX_, PY_, PY_ + 1, QX_, QY_, QY_ + 1)): a.movrr(0x49 + k, r)
    a.ld(0x4F, 0); a.stm(0x48, 0x4F, ireg=2)
    for k in range(8): a.ld(0x48 + k, 0)
    a.stm(0x48, 0x4F, ireg=2)
    a.movrr(0x6E, 0x3A); b1(a, 0x6F, 0x7A); st_ptr(a, 0x6E, LOGP); a.rtn()


def emit_frame(a):
    """The camera zone's tree: windows (WPT), then each node's sides."""
    if DBG.get("log"): a.ld(0x6E, (LOGB - 1) & 0xFF); a.ld(0x6F, (LOGB - 1) >> 8); st_ptr(a, 0x6E, LOGP)
    emit_zone(a)
    a.label("FR_nd")
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); st_ptr(a, 0x60, NODE)
    a.ldm(NDEP, NCNT, ireg=1, bank1=True)
    b1(a, 0x57, NDEP); a.xr(0x57, 0xFF); a.jmp("FR_done", cc="NZ", neg=True)
    root, keep = L("rt"), L("kp")
    a.an(NDEP, 0xFF); a.jmp(root, cc="NZ", neg=True)
    # the parent's window: WLO:WHI = WPT[d - 1]
    b1(a, 0x57, NDEP); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.sb(0x57, (-((WPT - 2) & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, WPT >> 8); a.ldm(WLO, WHI, ireg=0, bank1=True)
    # the opening: the camera in it passes the window through
    b1(a, GID, NGOP)
    b1(a, 0x57, GID); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.sb(0x57, (-(SIDEPT & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, SIDEPT >> 8); a.ldm(0x48, 0x49, ireg=0, bank1=True)
    set_ireg(a, 0, 0x48, 0x49); a.ldm(0x40, 0x47, ireg=0, bank1=True)          # ax, pos, corners, a0, a1
    pz_, dn_ = L("pz"), L("pd")
    a.movrr0(0x15, 0x41); a.ld0(0x14, 0)                                         # pos << 8 (before mov16: it uses $40, $41)
    a.an(0x40, 0xFF); a.jmp(pz_, cc="NZ")
    mov16(a, 0x10, PX); mov16(a, 0x12, PZ); a.jmp(dn_)
    a.label(pz_); mov16(a, 0x10, PZ); mov16(a, 0x12, PX)
    a.label(dn_)
    add16(a, 0x10, 0x10); add16(a, 0x14, 0x14)
    sub16(a, 0x10, 0x14)
    notin = L("ni")
    test8(a, 0x11, 0x80); ng = L("ng"); a.jmp(ng, cc="NZ", neg=True); neg16(a, 0x10)
    a.label(ng); a.movrr(0x57, 0x11); a.an(0x57, 0xFF); a.jmp(notin, cc="NZ")
    a.movrr(0x57, 0x10); a.sb(0x57, M.NEAR); a.jmp(notin, cc="C", neg=True)
    b1(a, 0x57, 0x46); a.movrr0(0x1C, 0x57); a.movrr(0x57, 0x13); a.subrr(0x57, 0x1C); a.jmp(notin, cc="C")
    b1(a, 0x57, 0x47); a.movrr0(0x1C, 0x57); a.movrr(0x58, 0x13); a.subrr(0x58, 0x1C)
    inn = L("in"); a.jmp(inn, cc="C")
    a.jmp(notin, cc="NZ"); test8(a, 0x12); a.jmp(notin, cc="NZ")
    a.label(inn); a.jmp(keep)
    a.label(notin)
    a.cal("SPROJ")
    b1(a, 0x57, 0x5F); a.xr(0x57, 0xFF); a.jmp("FR_skip", cc="NZ", neg=True)
    a.movrr0(0x26, 0x5E); a.movrr0(0x27, 0x5F); ZN.stv(a, 0x26, CURS)
    slot_i0(a); a.ld_io(0x0C, 0, 4); a.ld_io(0x0D, 0, 5); a.ld_io(0x0E, 0, 6); a.ld_io(0x0F, 0, 7)
    w = L("ow"); jlt16(a, 0x0C, 0x0E, w); a.jmp("FR_skip")
    a.label(w)
    # the opening's slots: record + 9 + nh
    slot_i0(a); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14)
    a.movrr(0x60, 0x26); a.movrr(0x61, 0x27); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 8)
    a.movrr(0x57, 0x26); a.addrr(0x57, 0x28); a.movrr0(0x38, 0x57)
    a.ld_io(0x29, 0, 9); a.ld_io(0x2A, 0, 10); a.movrr(0x6C, 0x29); a.movrr(0x6D, 0x2A)
    ZN.stv(a, 0x29, SEGS, 2)
    # the child window: after the parent's record (the pool's start when the parent is the screen's)
    cp = L("cp")
    a.ld(0x5C, WINB & 0xFF); a.ld(0x5D, WINB >> 8); a.bit_i(WHI, 0x80); a.jmp(cp, cc="NZ", neg=True)
    a.movrr0(0x38, WLO); b1(a, 0x78, WHI); a.ldm(0x58, 0x59, ireg=0, bank1=True)
    b1(a, 0x57, 0x59); a.movrr0(0x1C, 0x58); a.subrr(0x57, 0x1C); a.shl(0x57, 1); a.sb(0x57, 0xFE)
    b1(a, 0x5C, WLO); b1(a, 0x5D, WHI); a.movrr0(0x1C, 0x57); a.addrr(0x5C, 0x1C); a.jmp(cp, cc="C", neg=True); a.sb(0x5D, 0xFF)
    a.label(cp); ZN.stv8(a, 0x5C, CHLD); ZN.stv8(a, 0x5D, CHLD + 1)
    b1(a, 0x64, 0x6C); b1(a, 0x65, 0x6D); a.ld(0x6B, 1); a.cal("QUAD")
    b1(a, 0x57, NDEP); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.sb(0x57, (-((WPT - 2) & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, WPT >> 8); a.ldm(WLO, WHI, ireg=0, bank1=True)
    a.ld(0x50, 1); a.cal("COLS")
    a.an(0x55, 0xFF); a.jmp("FR_skip", cc="NZ", neg=True)
    ZN.ldv8(a, WLO, CHLD); ZN.ldv8(a, WHI, CHLD + 1)
    a.jmp(keep + "w")
    a.label(root); a.ld(WLO, SCRW & 0xFF); a.ld(WHI, SCRW >> 8)
    a.label(keep)
    a.label(keep + "w")
    b1(a, 0x57, NDEP); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.sb(0x57, (-((WPT - 1) & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, WPT >> 8); a.stm(WLO, WHI, ireg=0, bank1=True)
    a.label("FR_sd")
    a.an(NCNT, 0xFF); a.jmp("FR_nd", cc="NZ", neg=True)
    a.ldm(GID, GID, ireg=1, bank1=True); a.sb(NCNT, 1)
    a.cal("SPROJ")
    b1(a, 0x57, 0x5F); a.xr(0x57, 0xFF); a.jmp("FR_sd", cc="NZ", neg=True)
    a.movrr0(0x26, 0x5E); a.movrr0(0x27, 0x5F); ZN.stv(a, 0x26, CURS)
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); st_ptr(a, 0x60, NODE + 2)
    a.cal("SIDE")
    ld_ptr(a, 0x60, NODE + 2); set_ireg(a, 1, 0x60, 0x61)
    a.jmp("FR_sd")
    a.label("FR_skip")
    ld_ptr(a, 0x60, NODE); b1(a, 0x57, 0x60); a.movrr0(0x1C, NSKIP); a.addrr(0x57, 0x1C); a.movrr0(0x39, 0x57)
    nc = L("sk"); a.jmp(nc, cc="C", neg=True); a.sb(0x61, 0xFF)
    a.label(nc); b1(a, 0x79, 0x61); a.jmp("FR_nd")
    a.label("FR_done")


def emit_finish(a):
    """The fill (zonepolynative.py's), the LCD."""
    a.ldw(1, ZN.PFX0); a.ldw(2, ZN.PFX1); a.ld(0x5F, 0)
    a.label("FP")
    a.movrr0(0x38, 0x5F)
    for c in (0, 1):
        for b in range(c, 8):
            a.label(f"FP{b}{c}")
            a.ld(0x78, ZN.BM + b); a.ld_io(0x07, 0, 0); a.ld_ro(0x56, 0x07, ireg=1 + c)
            a.movrr0(0x07, 0x56); a.st_io(0x07, 0, 0)
            if b < 7:
                a.bit_i(0x56, 0x10); a.jmp(f"FP{b + 1}1", cc="NZ")
                if c == 1: a.jmp(f"FP{b + 1}0")
            elif c == 0:
                a.jmp("FPn")
    a.label("FPn")
    a.sb(0x5F, 0xFF); a.movrr0(0x1D, 0x5F); a.movrr(0x57, 0x1D); a.xr(0x57, 96); a.jmp("FP", cc="NZ")
    import drawkernel as DK
    for b in range(8):
        if b % 4 == 0: DK.gfx_cmd(a, b // 4)
        a.ldw(1, (ZN.BM + b) << 8); a.ld(0x47, 4)
        g = L("lc"); a.label(g)
        for _ in range(3): a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.stlem(0x48, 0x4F, ZN.DAT)
        a.sb(0x47, 1); a.jmp(g, cc="NZ")


def frame_start(a):
    emit_frame_start(a)
    a.ldm_fill(0x48, 0x4F, 0); a.ldw(2, VFLG - 1)
    for _ in range(16): a.stm(0x48, 0x4F, ireg=2)
    a.ldm_fill(0x48, 0x4F, 0)
    for b in range(8):
        for o in (0,):
            a.ldw(2, ((ZN.BM + b) << 8) + o - 1)
            for _ in range(12): a.stm(0x48, 0x4F, ireg=2)


WPP = 0x5A90                                     # RAM: the walk's next pose's address (the poses: ROM after the corner tables)


def build_frame(poses, name="rom-zonescreen", walk=False):
    """One frame per pose at POSE (the tests: stops at B); walk: every pose at WPOSE in turn, round and round."""
    WPOSE = corner_tables()[0][0] + len(corner_tables()[0][1])
    data = build_data() + corner_tables() + tog_tables() + vid_tables() + [(SCRW, bytes([0, 96] + [0, 255] * 96)), (QSQ, qsq_bytes())]
    a = Asm(CODE); a.pst("IE", 0); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, ZN.CMD)
    if walk: a.ld(0x60, WPOSE & 0xFF); a.ld(0x61, WPOSE >> 8); st_ptr(a, 0x60, WPP)
    a.label("A")
    if walk: ld_ptr(a, 0x60, WPP); set_ireg(a, 1, 0x60, 0x61)
    else: a.ldw(1, POSE)
    a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    ZN.emit_setup(a); frame_start(a); emit_frame(a); emit_finish(a)
    if walk:
        a.label("WK")                                                            # the next pose (wraps)
        ld_ptr(a, 0x60, WPP); a.sb(0x60, 0xF8); k = L("wk"); a.jmp(k, cc="C"); a.sb(0x61, 0xFF)
        a.label(k)
        end = WPOSE + 8 * len(poses); w = L("ww")
        b1(a, 0x57, 0x60); a.xr(0x57, end & 0xFF); a.jmp(w, cc="NZ"); b1(a, 0x57, 0x61); a.xr(0x57, end >> 8); a.jmp(w, cc="NZ")
        a.ld(0x60, WPOSE & 0xFF); a.ld(0x61, WPOSE >> 8)
        a.label(w); st_ptr(a, 0x60, WPP); a.jmp("A")
    a.label("B"); a.jmp("B")
    emit_side(a); emit_quad(a); emit_arith(a); emit_cols(a); emit_edge(a)
    if DBG.get("log"): emit_log(a)
    b = Asm(B.CODE2); emit_proj_s(b); emit_subs(b)
    c = Asm(CODE3); ZN.emit_m3_subs(c); emit_vy(c)
    d = Asm(CODE4); emit_corner(d)
    for x in (a, b, c, d):
        for y in (a, b, c, d): x.labels.update(y.labels)
    code, code2, code3, code4 = a.assemble(), b.assemble(), c.assemble(), d.assemble()
    assert CODE4 + len(code4) <= SCRW, hex(CODE4 + len(code4))
    assert CODE + len(code) <= CT, hex(CODE + len(code))
    assert B.CODE2 + len(code2) <= 0xB120, hex(B.CODE2 + len(code2))
    assert CODE3 + len(code3) <= 0xBA00, hex(CODE3 + len(code3))
    assert corner_tables()[0][0] + len(corner_tables()[0][1]) <= WPOSE
    if walk: assert WPOSE + 8 * len(poses) <= 0x4000; pz = [(WPOSE, ZN.pose_bytes(poses))]
    else: assert POSE + 8 * len(poses) <= CODE4; pz = [(POSE, ZN.pose_bytes(poses))]
    dst = ZN.make_rom([(CODE, code), (B.CODE2, code2), (CODE3, code3), (CODE4, code4)] + pz + ZN.rom_tables(a.labels) + data, name)
    return dst, a.labels, len(code) + len(code2) + len(code3) + len(code4)


def test_frames(ts):
    import numpy as np
    from PIL import Image
    import zonescreenbyte as SB, zonescreenxor as SC
    ok = True
    for t in ts:
        pose = M.pose(t)
        dst, labels, n = build_frame([pose])
        shot = "/tmp/claude-0/zs.pgm"
        cyc, _ = N.run(dst, labels, shot=shot, script="wait 2500\npress AC\nwait 30000\n")
        img = np.array(Image.open(shot).convert("L"))
        if img.shape != (64, 96): img = np.array(Image.fromarray(img).resize((96, 64), Image.NEAREST))
        got = img < 128
        want = SC.render(*pose)
        d = int((got != want).sum()); ok &= d == 0
        print(f"pose {t}: {cyc} cycles, {d} pixels differ")
        Image.fromarray(np.hstack([np.where(got, 30, 215), np.full((64, 2), 255), np.where(want, 30, 215)]).astype(np.uint8)).resize((194 * 4, 256), Image.NEAREST).save(f"/tmp/claude-0/zs_{t:.2f}.png")
    print("frames exact:", ok, "; code", n, "bytes")


def build_walk(n=80, name="rom-zonewalk"):
    """The whole walk, n poses round the loop, as a ROM for the emulator."""
    return build_frame([M.pose(i / n) for i in range(n)], name, walk=True)


if __name__ == "__main__" and sys.argv[1:2] == ["walk"]:
    dst, labels, n = build_walk()
    print(dst, "code", n, "bytes")
if __name__ == "__main__" and sys.argv[1:2] == ["frame"]:
    test_frames([float(x) for x in sys.argv[2:]] or [0.0, 0.3, 0.37, 0.5, 0.52, 0.85])
