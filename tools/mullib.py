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


STEP_CYC, ADD_CYC = 20, 22            # measured-ish: double (2x ROU), ADM/SBM

def naf(C):                           # non-adjacent form, MSB first, digits 1/0/-1
    d = []
    while C:
        if C & 1:
            z = 2 - (C & 3); d.append(z); C -= z
        else:
            d.append(0)
        C >>= 1
    return d[::-1]

def cost(t):
    return STEP_CYC*len(t) + ADD_CYC*sum(ch != "0" for ch in t)

def tail(C, mode="best"):             # digits below the leading 1, as a string of 0/1/-
    b = bin(C)[3:]
    if mode == "binary": return b
    n = "".join({1: "1", 0: "0", -1: "-"}[x] for x in naf(C)[1:])
    return n if cost(n) < cost(b) else b


def build(consts, base, mode="best"):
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
            elif s[0] == "-":
                a.subm(0x40, 0x00, 2)
            s = s[1:]                          # fall through to the shorter tail
    for C in sorted(set(c for c in consts if c >= 1), key=lambda c: -len(tail(c, mode))):
        emit(tail(C, mode))
    code = a.assemble()
    return code, {C: a.labels["T" + tail(C, mode)] for C in consts if C >= 1}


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
    lib_b, _ = build(consts, LIB, "binary")
    lib, entries = build(consts, LIB)
    nz = [c for c in consts if c]
    cb = sum(cost(tail(c, "binary")) for c in nz) / len(nz)
    cs = sum(cost(tail(c)) for c in nz) / len(nz)
    used = sum(tail(c) != tail(c, "binary") for c in nz)
    print(f"{len(nz)} distinct non-zero constants; signed-digit chosen for {used}")
    print(f"step-chain cost (est.): binary {cb:.0f} cyc avg  ->  best {cs:.0f} cyc avg")
    print(f"library: binary-only {len(lib_b)} bytes  ->  with subtracts {len(lib)} bytes")
    ok = True; cycs = []
    for C in [c for c in consts if c]:
        for av in (1, 73, 127):
            cyc, got = run(lib, entries, av, C); cycs.append(cyc)
            if got != av*C:
                ok = False; print(f"FAIL C={C} a={av}: got {got} want {av*C}")
    print(f"every constant x 3 operands correct: {ok}   cycles incl CAL/RTN+prologue: {min(cycs)}..{max(cycs)}")
