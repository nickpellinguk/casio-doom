#!/usr/bin/env python3
"""Shared-tail multiply-by-constant library (the Game Boy code-sharing trick).

Horner form: after acc = a, each bit of C below its top bit is one step
"acc*=2 (+a)". The step chain for C is fixed by C's lower bits, so constants
with a common low-bit suffix share their exit code: every distinct suffix is
emitted once and is either fallen into or reached by a single JMP.
The common prologue (acc = a, clc) lives in the caller, so a constant's entry
point is just the start of its own step chain. C=1 -> entry is a bare RTN.

Convention: a at bank0 $00 with $01 = 0; acc {$40,$41}; returns with RTN.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)


def tail(C):                         # bits below the top bit, MSB first
    return bin(C)[3:]


def build(consts, base):
    """Emit the library at base. Returns (bytes, {C: entry_address})."""
    a = Asm(base)
    done = set()
    def emit(s):
        while True:
            if s in done:
                a.jmp("T" + s); return
            a.label("T" + s); done.add(s)
            if s == "":
                a.rtn(); return
            a.rou(0x40); a.rou(0x41)
            if s[0] == "1":
                a.addm(0x40, 0x00, 2)
            s = s[1:]                          # fall through to the shorter tail
    for C in sorted(set(c for c in consts if c >= 1), key=lambda c: -len(tail(c))):
        emit(tail(C))
    code = a.assemble()
    return code, {C: a.labels["T" + tail(C)] for C in consts if C >= 1}


def unshared_size(consts):
    n = 0
    for C in set(c for c in consts if c >= 1):
        s = tail(C)
        n += 4*len(s) + 3*s.count("1") + 1            # steps + RTN
    return n


def prologue(a):                     # done once by the caller before the CAL
    a.movrr(0x40, 0x00); a.ld(0x41, 0); a.clc()


CODE, LIB, HOOK = 0x38F7, 0x1800, 0x7138


def run(lib, entries, av, C):
    a = Asm(CODE); a.pst("IE", 0)
    a.ld0(0x00, av); a.ld0(0x01, 0)
    a.label("A"); prologue(a); a.cal(entries[C]); a.label("B"); a.jmp("B")
    main = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-mullib"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(main)] = main; rom1[LIB:LIB+len(lib)] = lib
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_REGS="40,41")
    open("/tmp/claude-0/ml.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 800\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/ml.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc, rd = None, {}
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        if line.startswith("REGS "):
            for t in line.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, rd.get(0x40, 0) | (rd.get(0x41, 0) << 8)


if __name__ == "__main__":
    import colray_fp as F, colray_fp2 as M2
    consts = sorted(set([abs(c) for c in F.COSC] + [abs(s) for s in F.SINC] + M2.CI))
    lib, entries = build(consts, LIB)
    print(f"{len([c for c in consts if c])} distinct non-zero constants")
    print(f"library: {len(lib)} bytes shared  vs  {unshared_size(consts)} bytes unshared"
          f"  (vs ~{95*4*40} bytes inlined per column)")
    ok = True; cycs = []
    for C in [c for c in consts if c]:
        for av in (1, 73, 127):
            cyc, got = run(lib, entries, av, C); cycs.append(cyc)
            if got != av*C:
                ok = False; print(f"FAIL C={C} a={av}: got {got} want {av*C}")
    print(f"every constant x 3 operands correct: {ok}   cycles incl CAL/RTN+prologue: {min(cycs)}..{max(cycs)}")
