#!/usr/bin/env python3
"""Shift-add multiply-by-constant (the Game Boy specialised-routine approach).

For a constant C known at assembly time, emit the optimal straight-line
shift-add chain for  acc(16) = a(8) * C  -- no table loads, no loop, no
per-bit branch. Horner form: acc = a; then for each lower bit of C,
acc = acc*2 (+ a if the bit is set). Products here stay < 2^15, so carry
stays clear after one initial clc and the doublings need no re-clear.

Inputs:  a at bank0 $00, with $01 = 0 (so {a,0} is an aligned add source).
Output:  acc at bank1 {$40 lo, $41 hi}.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
CODE = 0x38F7
HOOK = 0x7138


def emit_mulc(a, C, areg=0x00, acc=0x40):
    """Emit acc{acc,acc+1}(bank1) = mr[areg](bank0) * C.

    areg and acc must share their low 3 bits (the internal ADM requires it).
    C in 0..255; products stay < 2^15 so carry stays clear after one clc.
    """
    assert (areg & 7) == (acc & 7)
    if C == 0:
        a.ld(acc, 0); a.ld(acc + 1, 0); return
    bits = [i for i in range(8) if C & (1 << i)]
    top = bits[-1]
    a.movrr(acc, areg); a.ld(acc + 1, 0x00)      # acc = a (16-bit)
    a.clc()                                       # carry = 0 (stays 0: product < 2^15)
    for pos in range(top - 1, -1, -1):
        a.rou(acc); a.rou(acc + 1)                # acc <<= 1
        if C & (1 << pos):
            a.addm(acc, areg, 2)                  # acc += a


_sc = [0]
def emit_smulc(a, C, areg=0x00, acc=0x40):
    """Signed: acc{acc,acc+1} = (signed mr[areg]) * C, C a signed const.

    abs the variable (sign -> $04), shift-add by |C|, negate if sign(a) XOR (C<0).
    areg/acc share low 3 bits. Uses $04 (sign), $55/$56 (scratch).
    """
    _sc[0] += 1; t = f"sc{_sc[0]}"
    a.ld0(0x04, 0x00)                                 # a-sign flag = 0
    a.movrr(0x55, areg); a.an(0x55, 0x80)            # test a sign bit
    a.jmp(f"{t}p", cc="NZ", neg=True)                # positive -> skip
    a.ld0(0x04, 0x01)                                # a was negative
    a.ld(0x56, 0x00); a.subrr(0x56, areg); a.movrr0(areg, 0x56)   # a = -a
    a.label(f"{t}p")
    a.ld0(areg + 1, 0x00)                            # high byte of {|a|,0}
    emit_mulc(a, abs(C), areg, acc)                  # acc = |a| * |C|
    a.movrr(0x55, 0x04); a.an(0x55, 0x01)            # test a-sign flag
    if C < 0:
        a.jmp(f"{t}d", cc="NZ")                      # a negative -> result positive, skip
    else:
        a.jmp(f"{t}d", cc="NZ", neg=True)            # a positive -> skip negate
    a.inv(acc); a.inv(acc + 1)                       # negate acc
    a.ld0(areg, 0x01); a.ld0(areg + 1, 0x00); a.addm(acc, areg, 2)
    a.label(f"{t}d")


def run(av, C, signed=False):
    a = Asm(CODE)
    a.pst("IE", 0x00)
    a.ld0(0x00, av & 0xFF); a.ld0(0x01, 0x00)
    a.label("A")
    (emit_smulc if signed else emit_mulc)(a, C)
    a.label("B"); a.jmp("B")
    stub = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-mulc"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(stub)] = stub
    rom1[HOOK:HOOK+3] = bytes([0x70, (CODE >> 8) & 0xFF, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_REGS="40,41")
    open("/tmp/claude-0/mc.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 1000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/mc.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc, rd = None, {}
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        elif line.startswith("REGS "):
            for t in line.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, (rd.get(0x40, 0) | (rd.get(0x41, 0) << 8))


def tosigned(v):
    return v - 0x10000 if v >= 0x8000 else v


if __name__ == "__main__":
    print("unsigned multiply-by-constant:")
    ok = True
    for av, C in [(7, 21), (100, 64), (127, 255), (90, 13)]:
        cyc, got = run(av, C); exp = av*C; good = got == exp; ok &= good
        print(f"  {av:4d} * {C:4d} = {exp:6d}   got {got:6d}   {'OK' if good else 'FAIL'}   ({cyc} cyc)")
    print("\nsigned multiply-by-constant:")
    for av, C in [(7, 21), (-7, 21), (7, -21), (-7, -21), (50, -3), (-100, 64), (-42, 35)]:
        cyc, got = run(av, C, signed=True); got = tosigned(got); exp = av*C
        good = got == exp; ok &= good
        print(f"  {av:4d} * {C:4d} = {exp:6d}   got {got:6d}   {'OK' if good else 'FAIL'}   ({cyc} cyc)")
    print(f"\nall correct: {ok}")
