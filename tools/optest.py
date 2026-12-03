#!/usr/bin/env python3
"""Check the assembler's block XOR / NAND and register-run shift / rotate instructions on the emulator:
run each on known register patterns, store the run to RAM, and compare with the intended result.
(Cycle costs: tools/ibench.py, which times 10 copies in a loop.)"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD
import logkernel as Kn, extrom as X

CODE, OUT = 0x1800, 0x5000
P1 = [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF1]       # bank-1 run $48-$4F
P0 = [0xF0, 0x0F, 0xFF, 0x00, 0x55, 0xAA, 0x3C, 0xC3]       # bank-0 run $08-$0F
le = lambda b: sum(v << (8*i) for i, v in enumerate(b))
unle = lambda v: [(v >> (8*i)) & 0xFF for i in range(8)]
M64 = (1 << 64) - 1

CASES = [   # (name, emit(a), which run is stored, expected)
    ("xrm",  lambda a: a.xrm(0x48, 0x08), 1, [p ^ q for p, q in zip(P1, P0)]),
    ("nam",  lambda a: a.nam(0x48, 0x08), 1, [~(p & q) & 0xFF for p, q in zip(P1, P0)]),
    ("xrm0", lambda a: a.xrm0(0x08, 0x48), 0, [p ^ q for p, q in zip(P1, P0)]),
    ("nam0", lambda a: a.nam0(0x08, 0x48), 0, [~(p & q) & 0xFF for p, q in zip(P1, P0)]),
    ("byum", lambda a: a.byum(0x48, 0x4F), 1, [0] + P1[:7]),
    ("bydm", lambda a: a.bydm(0x4F, 0x48), 1, P1[1:] + [0]),
    ("dium", lambda a: a.dium(0x48, 0x4F), 1, unle((le(P1) << 4) & M64)),
    ("didm", lambda a: a.didm(0x4F, 0x48), 1, unle(le(P1) >> 4)),
    ("roum", lambda a: (a.clc(), a.roum(0x48, 0x4F)), 1, unle((le(P1) << 1) & M64)),
    ("rodm", lambda a: (a.clc(), a.rodm(0x4F, 0x48)), 1, unle(le(P1) >> 1)),
    ("byum b0", lambda a: a.byum(0x08, 0x0F), 0, [0] + P0[:7]),
    ("bydm b0", lambda a: a.bydm(0x0F, 0x08), 0, P0[1:] + [0]),
    ("byum 3",  lambda a: a.byum(0x4A, 0x4C), 1, P1[:2] + [0, P1[2], P1[3]] + P1[5:]),
]


def run(emit, which):
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    for k in range(8): a.ld(0x48 + k, P1[k]); a.ld0(0x08 + k, P0[k])
    a.label("A"); emit(a); a.label("B")
    if which == 1: a.ldw(2, OUT - 1); a.stm(0x48, 0x4F, ireg=2)
    else:
        for k in range(8): a.movrr(0x50 + k, 0x08 + k)
        a.ldw(2, OUT - 1); a.stm(0x50, 0x57, ireg=2)
    a.label("halt"); a.jmp("halt")
    code = a.assemble()
    dst = os.path.join(Kn.ROOT, "out", "rom-optest"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(Kn.ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(Kn.ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1); X.place(rom1, [(CODE, code)])
    rom1[Kn.HOOK:Kn.HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    sc = os.path.join(Kn.ROOT, "out", "optest.txt"); open(sc, "w").write("wait 2500\npress AC\nwait 300\n")
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_RAM=f"{OUT:04X},8")
    err = subprocess.run([os.path.join(Kn.ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH ")), None)
    ram = [int(t, 16) for l in err.splitlines() if l.startswith("RAM") for t in l.split()[1:]]
    return cyc, ram


if __name__ == "__main__":
    ok = True
    for name, emit, which, want in CASES:
        cyc, got = run(emit, which)
        ok &= got == want
        print(f"{name:8s} {'ok ' if got == want else 'BAD'}  {' '.join(f'{v:02X}' for v in got)}")
    print("all ok:", ok)
