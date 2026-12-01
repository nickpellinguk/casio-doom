#!/usr/bin/env python3
"""The 95-column cast loop, native, verified against colray_fp2.

Per frame (setup, baked as immediates for this test):
  $20=|dirS| $21=|dirC| $2A=sgnS $2B=sgnC $2C=dirS $2D=dirC   (bank0)
  walls: $22/$23 = R/shift for x-wall at 0, $24/$25 x-wall at ROOM,
         $26/$27 z-wall at 0, $28/$29 z-wall at ROOM   (shift = 7-e)
Per column, from an 8-byte table record (read with LDM via IY into $18..$1F):
  k-entry, |SINC|-entry, SINC sign, C_i-entry  (entries into the shared-tail
  multiply library; k = 64 - COSC[i])
  rdx = dirS + ((dirC*SINC - dirS*k) >> 6)
  rdz = dirC + ((-dirC*k - dirS*SINC) >> 6)
then both axis heights, h = max, side; (h, side) stored to RAM via IZ.
Indirect calls: CAL a 4-byte stub that IJMPs to the entry; the routine's RTN
returns to the loop.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm
from hcol import emit_abs0
from rdx import emit_asr
import mullib, qsquare, colray_fp as F, colray_fp2 as M2

ROOT = qsquare.ROOT
HOOK = 0x7138
COLTAB = 0x1400          # 95 x 8 bytes (data region)
KERNEL = 0x1800          # code-reachable external ROM
MUL = 0x2B00
LIB = 0x2C00
OUT = 0x4100             # RAM: h, side per column
_n = [0]
def L(s): _n[0] += 1; return f"{s}{_n[0]}"


def mv00(a, dst, src):           # bank0 <- bank0 (via bank1 scratch $57)
    a.movrr(0x57, src); a.movrr0(dst, 0x57)


def prologue(a):                 # library convention: acc = a, carry clear
    a.movrr(0x40, 0x00); a.ld(0x41, 0); a.clc()


def call_const(a, areg, stub):   # $40,$41 = mr[areg] * (constant chosen by stub)
    mv00(a, 0x00, areg); a.ld0(0x01, 0); prologue(a); a.cal(stub)


def emit_term(a, T, U, sub_when_zero):
    """T(bank1 pair) +/-= $40,$41 according to flag $69 bit0."""
    a.movrr0(U, 0x40); a.movrr0(U + 1, 0x41)
    other, done = L("t"), L("td")
    a.an(0x69, 0x01); a.jmp(other, cc="NZ")
    (a.subm if sub_when_zero else a.addm)(T, U, 2); a.jmp(done)
    a.label(other)
    (a.addm if sub_when_zero else a.subm)(T, U, 2)
    a.label(done)


def emit_lsr_var(a, cnt_reg):    # logical >> mr[cnt_reg](bank0) of $40,$41
    lp, done = L("lsr"), L("lsrd")
    a.movrr(0x68, cnt_reg); a.an(0x68, 0xFF); a.jmp(done, cc="NZ", neg=True)
    a.ld(0x5F, 0)
    a.label(lp)
    a.pstfl(0x5F); a.rod(0x41); a.rod(0x40)
    a.sb(0x68, 1); a.jmp(lp, cc="NZ")
    a.label(done)


def emit_height(a, src, wneg, wpos, stubC):
    """$40 = clamp63 height for the ray component at bank0 src."""
    neg, go = L("hn"), L("hg")
    a.movrr(0x57, src); a.an(0x57, 0x80); a.jmp(neg, cc="NZ")
    mv00(a, 0x34, wpos[0]); mv00(a, 0x35, wpos[1]); a.jmp(go)
    a.label(neg)
    mv00(a, 0x34, wneg[0]); mv00(a, 0x35, wneg[1])
    a.label(go)
    mv00(a, 0x00, src); emit_abs0(a, 0x00)
    mv00(a, 0x01, 0x34); a.cal(MUL)                      # |r| * R
    a.movrr0(0x00, 0x41); a.ld0(0x01, 0); prologue(a)
    a.cal(stubC)                                         # * C_i
    emit_lsr_var(a, 0x35)                                # >> (7-e)
    c, k = L("cl"), L("ck")
    a.an(0x41, 0xFF); a.jmp(c, cc="NZ")
    a.movrr0(0x08, 0x40); a.an0(0x08, 0xC0); a.jmp(k, cc="NZ", neg=True)
    a.label(c); a.ld(0x40, 63)
    a.label(k)


def build(cx, cz, yaw):
    dS, dC = F.sinL(yaw), F.cosL(yaw)
    walls = [M2.recip_norm(cx), M2.recip_norm(M2.ROOMU - cx),
             M2.recip_norm(cz), M2.recip_norm(M2.ROOMU - cz)]

    # multiply library (+ a zero routine) and the per-column table
    ks = [64 - c for c in F.COSC]
    consts = sorted(set(ks + [abs(s) for s in F.SINC] + M2.CI) - {0})
    lib, entry = mullib.build(consts, LIB + 8)
    z = Asm(LIB); z.ld(0x40, 0); z.ld(0x41, 0); z.rtn(); zero = z.assemble()
    def ent(c): return LIB if c == 0 else entry[c]
    tab = bytearray()
    for i in range(F.SW):
        e1, e2, e3 = ent(ks[i]), ent(abs(F.SINC[i])), ent(M2.CI[i])
        tab += bytes([e1 & 0xFF, e1 >> 8, e2 & 0xFF, e2 >> 8,
                      1 if F.SINC[i] < 0 else 0, e3 & 0xFF, e3 >> 8, 0])

    a = Asm(KERNEL)
    a.pst("IE", 0)
    for reg, v in ((0x20, abs(dS)), (0x21, abs(dC)), (0x2A, int(dS < 0)), (0x2B, int(dC < 0)),
                   (0x2C, dS & 0xFF), (0x2D, dC & 0xFF)):
        a.ld0(reg, v)
    for w, (R, e) in enumerate(walls):
        a.ld0(0x22 + 2*w, R); a.ld0(0x23 + 2*w, 7 - e)
    a.ldw(1, COLTAB); a.ldw(2, OUT - 1); a.ld(0x6F, F.SW)
    a.label("A")
    a.label("loop")
    a.ldm(0x18, 0x1F, ireg=1, bank1=False)               # column record
    a.movrr(0x71, 0x19); a.movrr(0x73, 0x1B); a.movrr(0x75, 0x1E)
    for r in (0x60, 0x61, 0x62, 0x63): a.ld(r, 0)
    # T_x = dirC*SINC - dirS*k
    call_const(a, 0x20, "stubK"); a.movrr(0x69, 0x2A)
    emit_term(a, 0x60, 0x10, sub_when_zero=True)          # - dirS*k
    call_const(a, 0x21, "stubS"); a.movrr(0x69, 0x1C); a.xorrr(0x69, 0x2B)
    emit_term(a, 0x60, 0x10, sub_when_zero=False)         # + dirC*SINC
    # T_z = -dirC*k - dirS*SINC
    call_const(a, 0x21, "stubK"); a.movrr(0x69, 0x2B)
    emit_term(a, 0x62, 0x12, sub_when_zero=True)          # - dirC*k
    call_const(a, 0x20, "stubS"); a.movrr(0x69, 0x1C); a.xorrr(0x69, 0x2A)
    emit_term(a, 0x62, 0x12, sub_when_zero=True)          # - dirS*SINC
    emit_asr(a, 0x60, 0x61, 6); a.addrr(0x60, 0x2C); a.movrr0(0x30, 0x60)   # rdx
    emit_asr(a, 0x62, 0x63, 6); a.addrr(0x62, 0x2D); a.movrr0(0x31, 0x62)   # rdz
    emit_height(a, 0x30, (0x22, 0x23), (0x24, 0x25), "stubC"); a.movrr0(0x32, 0x40)
    emit_height(a, 0x31, (0x26, 0x27), (0x28, 0x29), "stubC"); a.movrr0(0x33, 0x40)
    zw, st = L("zw"), L("st")
    a.movrr(0x58, 0x32); a.subrr(0x58, 0x33); a.jmp(zw, cc="C")
    a.movrr(0x59, 0x32); a.ld(0x5A, 0); a.jmp(st)
    a.label(zw); a.movrr(0x59, 0x33); a.ld(0x5A, 1)
    a.label(st)
    a.st_inc(0x59, 2); a.st_inc(0x5A, 2)
    a.sb(0x6F, 1); a.jmp("loop", cc="NZ")
    a.label("B"); a.jmp("B")
    a.label("stubK"); a.ijmp(0x18, 0x71)
    a.label("stubS"); a.ijmp(0x1A, 0x73)
    a.label("stubC"); a.ijmp(0x1D, 0x75)
    code = a.assemble()
    m = Asm(MUL); qsquare.qsq_routine(m, A="ms", B="me"); m.rtn(); mul = m.assemble()
    assert KERNEL + len(code) <= MUL and MUL + len(mul) <= LIB and LIB + 8 + len(lib) <= 0x3000
    dst = os.path.join(ROOT, "out", "rom-kernel"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for addr, blob in ((KERNEL, code), (MUL, mul), (LIB, zero), (LIB + 8, lib), (COLTAB, tab)):
        rom1[addr:addr+len(blob)] = blob
    for n in range(512):
        f = n*n//4; rom1[qsquare.QSQ_LO+n] = f & 0xFF; rom1[qsquare.QSQ_HI+n] = f >> 8
    rom1[HOOK:HOOK+3] = bytes([0x70, KERNEL >> 8, KERNEL & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), len(lib) + 8


def run(cx, cz, yaw):
    labels, dst, csize, lsize = build(cx, cz, yaw)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{2*F.SW:X}")
    open("/tmp/claude-0/kern.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 1500\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/kern.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc, ram = None, []
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        if line.startswith("RAM"): ram = [int(t, 16) for t in line.split()[1:]]
    cols = [(ram[2*i], ('x', 'z')[ram[2*i+1] & 1]) for i in range(F.SW)] if ram else []
    return cyc, cols, csize, lsize


if __name__ == "__main__":
    allok = True
    for (rx, rz, ryaw) in [(6, 2.5, 15), (1.5, 1.5, 45), (8, 9, 200), (6, 6, 300)]:
        cx, cz, yaw = round(rx*M2.ROOMU/12), round(rz*M2.ROOMU/12), round(ryaw*256/360) % 256
        cyc, cols, csize, lsize = run(cx, cz, yaw)
        ref = M2.frame(cx, cz, yaw)
        bad = [i for i in range(F.SW) if cols[i] != ref[i]]
        allok &= not bad
        print(f"cam=({rx},{rz},{ryaw:3d}): {F.SW-len(bad)}/95 columns match  "
              f"h range {min(c[0] for c in cols)}..{max(c[0] for c in cols)}   "
              f"{cyc} cyc/frame = {910000/cyc:.2f} fps")
        for i in bad[:4]: print(f"    col {i}: native {cols[i]}  model {ref[i]}")
    print(f"\nkernel {csize} bytes + multiply library {lsize} bytes; all frames correct: {allok}")
