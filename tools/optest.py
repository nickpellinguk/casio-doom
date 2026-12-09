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

S = P1                                   # RAM pattern for the memory cases (which = None dumps OUT..OUT+7)
neg = lambda b, n: unle((-le(b[:n])) & ((1 << 8*n) - 1))[:n] + b[n:]
def xcls(x, y): return ((x << 4) | (y & 15)) & 255, (y >> 4) | (x & 0xF0)
def xchs(x, y): return (x >> 4) | (y & 0xF0), ((y << 4) | (x & 15)) & 255
def swpn(x): return ((x << 4) | (x >> 4)) & 255
def flagjmp(a, cc, first):              # r[first] = 1 if the condition holds else 0
    a.jmp("t", cc); a.ld(first, 0); a.jmp("e"); a.label("t"); a.ld(first, 1); a.label("e")
Z8 = [0] * 8
CASES += [
    ("adw",    lambda a: (a.ldw(2, OUT), a.adw(2, 3), a.st_inc(0x48, 2)), None, [0, 0, 0, 0, 0x12, 0, 0, 0]),
    ("sbw",    lambda a: (a.ldw(2, OUT + 6), a.sbw(2, 3), a.st_inc(0x48, 2)), None, [0, 0, 0, 0, 0x12, 0, 0, 0]),
    ("st imm", lambda a: (a.ldw(2, OUT), a.st_imm(2, 0xA5), a.ldw(2, OUT + 3), a.st_imm(2, 0x5A, "w"),
                          a.ldw(2, OUT + 6), a.st_imm(2, 0x77, "dec")), None, [0, 0xA5, 0, 0x5A, 0, 0x77, 0, 0]),
    ("st io+", lambda a: (a.ldw(2, OUT), a.st_io(0x08, 2, 5)), None, [0, 0, 0, 0, 0, 0xF0, 0, 0]),
    ("st io-", lambda a: (a.ldw(2, OUT + 7), a.st_io(0x08, 2, 2, minus=True)), None, [0, 0, 0, 0, 0, 0xF0, 0, 0]),
    ("stm io+", lambda a: (a.ldw(2, OUT), a.stm_io(0x08, 0x0B, 2, 2)), None, [0, 0] + P0[:4] + [0, 0]),
    ("stm io-", lambda a: (a.ldw(2, OUT + 7), a.stm_io(0x0B, 0x08, 2, 2, minus=True)), None, [0, 0] + P0[:4] + [0, 0]),
    # The decrementing block moves walk the registers downwards too (wrapping in their group of 8),
    # so register j still lands at base + j: they cannot mirror a block.
    ("stmd b0", lambda a: (a.ldw(2, OUT + 8), a.stmd(0x08, 0x0B, 2, bank1=False)), None, [0, 0, P0[3], P0[4], P0[5], P0[6], P0[7], P0[0]]),
    ("stmd b1", lambda a: (a.ldw(2, OUT + 8), a.stmd(0x48, 0x4B, 2)), None, [0, 0, P1[3], P1[4], P1[5], P1[6], P1[7], P1[0]]),
    ("ldmd b0", lambda a: (a.ldw(0, OUT + 7), a.ldmd(0x08, 0x0B, 0, bank1=False)), 0, [S[7], P0[1], P0[2], S[2], S[3], S[4], S[5], S[6]]),
    ("ld io+", lambda a: (a.ldw(0, OUT), a.ld_io(0x08, 0, 3)), 0, [S[3]] + P0[1:]),
    ("ld io-", lambda a: (a.ldw(0, OUT + 7), a.ld_io(0x08, 0, 2, minus=True)), 0, [S[5]] + P0[1:]),
    ("ldm io+", lambda a: (a.ldw(0, OUT), a.ldm_io(0x08, 0x0B, 0, 2)), 0, S[2:6] + P0[4:]),
    ("adm i",  lambda a: a.adm_i(0x48, 0x4B, 0x3F), 1, unle((le(P1[:4]) + 0x3F) & 0xFFFFFFFF)[:4] + P1[4:]),
    ("sbm i",  lambda a: a.sbm_i(0x48, 0x4B, 0x20), 1, unle((le(P1[:4]) - 0x20) & 0xFFFFFFFF)[:4] + P1[4:]),
    ("sbm i b0", lambda a: a.sbm_i(0x08, 0x09, 0x20), 0, unle((le(P0[:2]) - 0x20) & 0xFFFF)[:2] + P0[2:]),
    ("ldm fill", lambda a: a.ldm_fill(0x48, 0x4F, 0x2A), 1, [0x2A] * 8),
    ("ldm fill0", lambda a: a.ldm_fill(0x09, 0x0E, 0x15), 0, [P0[0]] + [0x15] * 6 + [P0[7]]),
    ("tsbm i C", lambda a: (a.tsbm_i(0x48, 0x48, 0x13), flagjmp(a, "C", 0x48)), 1, [1] + P1[1:]),
    ("tsbm i nc", lambda a: (a.tsbm_i(0x48, 0x48, 0x12), flagjmp(a, "C", 0x48)), 1, [0] + P1[1:]),
    ("swp2 d", lambda a: a.swp2(0x48, 0x08), 1, [0x21] + P1[1:]),
    ("swp2 s", lambda a: a.swp2(0x48, 0x08), 0, [0x0F] + P0[1:]),
    ("xcls d", lambda a: a.xcls(0x48, 0x08), 1, [xcls(P1[0], P0[0])[0]] + P1[1:]),
    ("xcls s", lambda a: a.xcls(0x48, 0x08), 0, [xcls(P1[0], P0[0])[1]] + P0[1:]),
    ("xchs d", lambda a: a.xchs(0x48, 0x08), 1, [xchs(P1[0], P0[0])[0]] + P1[1:]),
    ("xc s",   lambda a: a.xc(0x48, 0x08), 0, [P1[0]] + P0[1:]),
    ("xcm d",  lambda a: a.xcm(0x48, 0x08, 8), 1, P0),
    ("xclsm d", lambda a: a.xclsm(0x48, 0x08, 8), 1, [xcls(p, q)[0] for p, q in zip(P1, P0)]),
    ("xchsm s", lambda a: a.xchsm(0x48, 0x08, 8), 0, [xchs(p, q)[1] for p, q in zip(P1, P0)]),
    ("swpm d", lambda a: a.swpm(0x48, 0x08, 8), 1, [swpn(p) for p in P1]),
    ("bup",    lambda a: (a.ldw(0, OUT - 1), a.ldw(1, OUT + 3), a.ldw(2, OUT + 3), a.bup()), "S", S[:4] * 2),
    ("bdn",    lambda a: (a.ldw(0, OUT + 8), a.ldw(1, OUT + 4), a.ldw(2, OUT + 4), a.bdn()), "S", S[4:] * 2),
    ("sup",    lambda a: (a.ld(0x48, 0x78), a.ldw(0, OUT - 1), a.ldw(1, OUT + 7), a.sup(0x48, 0), a.movrr(0x48, 0x38)),
               1, [(OUT + 3) & 255] + P1[1:]),
    ("sdn",    lambda a: (a.ld0(0x08, 0x34), a.ldw(0, OUT + 8), a.ldw(1, OUT), a.sdn(0x08, 0), a.movrr(0x48, 0x38)),
               1, [(OUT + 1) & 255] + P1[1:]),
    ("cmp",    lambda a: a.cmp(0x48), 1, [0xEE] + P1[1:]),
    ("cmp b0", lambda a: a.cmp(0x08), 0, [0x10] + P0[1:]),
    ("cmpm",   lambda a: a.cmpm(0x48, 0x4F), 1, neg(P1, 8)),
    ("invm",   lambda a: a.invm(0x48, 0x4F), 1, [~p & 255 for p in P1]),
    ("swp",    lambda a: a.swp(0x48), 1, [0x21] + P1[1:]),
    ("bit NZ", lambda a: (a.bit_i(0x48, 0x0D), flagjmp(a, "NZ", 0x48)), 1, [1] + P1[1:]),
    ("bit Z",  lambda a: (a.bit_i(0x48, 0x12), flagjmp(a, "NZ", 0x48)), 1, [0] + P1[1:]),
]


def run(emit, which):
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    for k in range(8): a.ld(0x48 + k, P1[k]); a.ld0(0x08 + k, P0[k])
    for k in range(8): a.ld(0x50 + k, 0 if which is None else S[k])   # RAM OUT..OUT+7 <- S (zeros for stores)
    if True:
        a.ldw(2, OUT - 1); a.stm(0x50, 0x57, ireg=2)
    a.label("A"); emit(a); a.label("B")
    if which in (None, "S"): pass
    elif which == 1: a.ldw(2, OUT - 1); a.stm(0x48, 0x4F, ireg=2)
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
        print(f"{name:10s} {'ok ' if got == want else 'BAD'}  {' '.join(f'{v:02X}' for v in got)}")
    print("all ok:", ok)
