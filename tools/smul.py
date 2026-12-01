#!/usr/bin/env python3
"""Signed 8x8 -> 16 multiply on the NM-320, wrapping the unsigned quarter-square.

The raycaster's dir/plane values are signed, so we need signed multiply. This
takes two's-complement bytes a@$00, b@$01, makes them positive (tracking a sign
parity), CALs the unsigned quarter-square MUL, then negates the 16-bit result
{$40,$41} if exactly one input was negative.

Negating a bank-0 byte: $55 = 0 - a via subm, then move back (INV only reaches
bank 1). Negating the 16-bit result: INV both halves + add 1 (bank-1 regs).
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm
import qsquare

ROOT = qsquare.ROOT
CODE = 0x38F7
MUL = 0x3B00
SMUL = 0x3C00
HOOK = 0x7138


def _abs(a, reg, tag):
    """Make bank-0 byte at <reg> positive; bump sign parity $54 if it was negative."""
    a.movrr(0x55, reg); a.an(0x55, 0x80)              # $55 = reg & sign bit
    a.jmp(f"{tag}p", cc="NZ", neg=True)               # positive -> skip
    a.ad(0x04, 0x01)                                  # sign parity ++
    a.ld(0x56, 0x00); a.subrr(0x56, reg); a.movrr0(reg, 0x56)     # reg = 0 - reg
    a.label(f"{tag}p")


def smul_routine(a):
    a.label("sm")
    a.ld0(0x04, 0x00)                                 # sign parity = 0
    _abs(a, 0x00, "sa")
    _abs(a, 0x01, "sb")
    a.cal(MUL)                                        # {$40,$41} = |a|*|b|
    a.movrr(0x55, 0x04); a.an(0x55, 0x01)             # test parity bit0
    a.jmp("smdone", cc="NZ", neg=True)                # even -> result stays
    a.inv(0x40); a.inv(0x41)                          # negate 16-bit: ~x
    a.ld0(0x00, 0x01); a.ld0(0x01, 0x00); a.addm(0x40, 0x00, 2)   # +1 (aligned low bits)
    a.label("smdone")
    a.rtn()


def build_rom(av, bv):
    a = Asm(CODE)
    a.pst("IE", 0x00)
    a.ld0(0x00, av & 0xFF); a.ld0(0x01, bv & 0xFF)
    a.label("A"); a.cal(SMUL); a.label("B"); a.jmp("B")
    main = a.assemble()
    s = Asm(MUL); qsquare.qsq_routine(s, A="ms", B="me"); s.rtn(); mul = s.assemble()
    sm = Asm(SMUL); smul_routine(sm); smul = sm.assemble()

    dst = os.path.join(ROOT, "out", "rom-smul"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(main)] = main
    rom1[MUL:MUL+len(mul)] = mul
    rom1[SMUL:SMUL+len(smul)] = smul
    rom1[HOOK:HOOK+3] = bytes([0x70, (CODE >> 8) & 0xFF, CODE & 0xFF])
    for n in range(512):
        f = (n*n)//4
        rom1[qsquare.QSQ_LO+n] = f & 0xFF; rom1[qsquare.QSQ_HI+n] = (f >> 8) & 0xFF
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst


def run(av, bv):
    labels, dst = build_rom(av, bv)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_REGS="40,41")
    open("/tmp/claude-0/smul.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 1200\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/smul.txt"],
                         capture_output=True, text=True, env=env).stderr
    rd = {}
    for line in out.splitlines():
        if line.startswith("REGS "):
            for t in line.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    raw = rd.get(0x40, 0) | (rd.get(0x41, 0) << 8)
    return raw - 0x10000 if raw >= 0x8000 else raw     # interpret as signed 16-bit


if __name__ == "__main__":
    tests = [(7, 5), (-5, 7), (-8, -9), (50, -3), (64, -64), (-127, 100), (0, -42)]
    ok = True
    for av, bv in tests:
        got = run(av, bv); exp = av*bv; good = got == exp; ok &= good
        print(f"{av:4d} * {bv:4d} = {exp:6d}   got {got:6d}   {'OK' if good else 'FAIL'}")
    print(f"\nall signed products correct: {ok}")
