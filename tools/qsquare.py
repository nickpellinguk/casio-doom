#!/usr/bin/env python3
"""Full quarter-square 8x8->16 multiply on the NM-320, with tables.

a*b = f(a+b) - f(|a-b|),  f(n) = floor(n^2 / 4).

Two byte-tables (low/high halves of f) are page-aligned so a 9-bit index needs
only I0_lo = index_lo and I0_hi = page + index_hi. Built, run on the emulator
for several products (verified exact), and timed.

Register map: inputs a@bank0 $00, b@bank0 $01; result@bank1 {$40 lo,$41 hi};
scratch s_lo@$44(b1), s_hi@$02(b0), d@$45(b1); f(d)@bank0 {$00,$01}.
I0 = IX: lo=mr[$38](bank0), hi=mr[$78](bank1).
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
CODE = 0x38F7
HOOK = 0x7138
QSQ_LO = 0x1000          # page $10, 512 bytes
QSQ_HI = 0x1200          # page $12, 512 bytes


def qsq_routine(a, A="A", B="B"):
    # s = a + b  (s_lo@$44 bank1, s_hi@$02 bank0)
    a.label(A)
    a.movrr(0x44, 0x00)          # $44 = a
    a.addrr(0x44, 0x01)          # $44 = a+b, carry = overflow
    a.ld0(0x02, 0x00)            # s_hi = 0 (preserves flag)
    a.jmp("s_nc", cc="C", neg=True)
    a.ld0(0x02, 0x01)            # s_hi = 1
    a.label("s_nc")
    # f(s) low/high
    a.movrr0(0x38, 0x44); a.ld(0x78, QSQ_LO >> 8); a.addrr(0x78, 0x02)
    a.ldm(0x40, 0x40, ireg=0, bank1=True)        # $40 = QSQ_LO[s]
    a.movrr0(0x38, 0x44); a.ld(0x78, QSQ_HI >> 8); a.addrr(0x78, 0x02)
    a.ldm(0x41, 0x41, ireg=0, bank1=True)        # $41 = QSQ_HI[s]
    # d = |a - b|  (@$45 bank1)
    a.movrr(0x45, 0x00); a.subrr(0x45, 0x01)     # $45 = a-b
    a.jmp("d_pos", cc="C", neg=True)             # no borrow -> a>=b
    a.movrr(0x45, 0x01); a.subrr(0x45, 0x00)     # else $45 = b-a
    a.label("d_pos")
    # f(d) into bank0 {$00,$01} (d<=255, single page, no hi carry)
    a.movrr0(0x38, 0x45); a.ld(0x78, QSQ_LO >> 8)
    a.ldm(0x00, 0x00, ireg=0, bank1=False)       # bank0 $00 = QSQ_LO[d]
    a.movrr0(0x38, 0x45); a.ld(0x78, QSQ_HI >> 8)
    a.ldm(0x01, 0x01, ireg=0, bank1=False)       # bank0 $01 = QSQ_HI[d]
    # result = f(s) - f(d)
    a.subm(0x40, 0x00, 2)                         # {$40,$41} -= {$00,$01}
    a.label(B)


def build_rom(av, bv):
    a = Asm(CODE)
    a.pst("IE", 0x00)
    a.ld0(0x00, av); a.ld0(0x01, bv)             # inputs
    qsq_routine(a)
    a.jmp("B")                                    # hang at B
    stub = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-qsq")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(stub)] = stub
    rom1[HOOK:HOOK+3] = bytes([0x70, (CODE >> 8) & 0xFF, CODE & 0xFF])
    for n in range(512):
        f = (n*n)//4
        rom1[QSQ_LO+n] = f & 0xFF
        rom1[QSQ_HI+n] = (f >> 8) & 0xFF
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst


def run(av, bv):
    labels, dst = build_rom(av, bv)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_REGS="40,41")
    open("/tmp/claude-0/qsq.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 1200\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/qsq.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc = None; rd = {}
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        elif line.startswith("REGS "):
            for t in line.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, (rd.get(0x40, 0) | (rd.get(0x41, 0) << 8))


if __name__ == "__main__":
    tests = [(7, 5), (12, 12), (255, 255), (100, 3), (37, 41), (200, 150), (0, 99), (1, 255)]
    allok = True
    lastcyc = 0
    for av, bv in tests:
        cyc, got = run(av, bv)
        ok = (got == av*bv); allok &= ok
        lastcyc = cyc
        print(f"{av:3d} * {bv:3d} = {av*bv:5d}   got {got:5d}   {'OK' if ok else 'FAIL'}   ({cyc} cyc)")
    print(f"\nall correct: {allok}    measured ~{lastcyc} cyc/multiply")
