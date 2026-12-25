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
import zonepolynative as B
from zonepolynative import b1, ld_ptr, st_ptr, set_ireg, CODE, CODE2
import zonescreenflat as F

QSQ = 0x8800                                     # ROM: n n / 4 for n < 512: low bytes (2 pages), then high bytes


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


if __name__ == "__main__" and sys.argv[1:2] == ["arith"]:
    test_arith(40, 1); test_arith(40, 2)
