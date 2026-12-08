#!/usr/bin/env python3
"""SIMD dot products on the NM-320, with the nibble routines chained through the return stack.

    acc = m0*X0 + m1*X1 + m2*X2        four 16-bit lanes, m_j signed bytes

Each X_j is an expanded vector: its seven forms X, 2X, 4X .. 64X (56 bytes, built once:
for a ship's vertices they are model constants and sit in ROM). Bank 0 holds one vector's
forms at a time, so the chain loads them term by term:

    LOAD, H(m0), L(m0),  LOAD, H(m1), L(m1),  LOAD, H(m2), L(m2),  EXIT

LOAD pulls the next seven runs through a post-incrementing pointer (I1). H adds 16H*X
straight from 16X, 32X and 64X, and L adds L*X from X .. 16X, each with the fewest terms,
each ending in RTN, which pops the next routine. Nothing in the chain clears or shifts the
accumulator: it is cleared once per dot product.

The chain sits in a RAM buffer. Its constant bytes (the routine pages, LOAD and EXIT) are
written once; per dot product only the six routine low bytes change, straight from the
m_j's nibbles (16-byte stride: H at page + (m & $F0), L at page + 16 * (m & $0F)). The
entry saves SP, points SP at the buffer and RTNs into the chain; EXIT puts SP back and
returns to the caller.

The lanes are one 64-bit integer (see nibble.py), so the result is exact whenever each
lane's dot product fits in 16 bits.

    python3 examples/space/dot.py
"""
import os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
from asm import Asm
import extrom as XR
from nibble import shortest, lanes_of, pack, ACC, XS

HOOK, CODE = 0x7138, 0x1800
MISC, PH, PL = 0x8000, 0x8100, 0x8200      # entry/LOAD/EXIT; high routines; low routines
TESTS, OUT = 0x8400, 0x4100
CHAIN = 0x4700                              # 20 bytes: ten return addresses
M = (0x40, 0x41, 0x42)                      # bank1: the multipliers
SAVL, SAVH, T0 = 0x5A, 0x3C, 0x3D           # SP saved (lo in bank1, hi in bank0); scratch
SP_LO, SP_HI = 0x3F, 0x7F


def pages():
    """The two routine pages: 16 routines each at a 16-byte stride, terms + RTN."""
    out = []
    for org, high in ((PH, True), (PL, False)):
        a = Asm(org)
        for n in range(16):
            while a._here() < org + 16 * n: a.raw(0xFF)
            v = (n if n < 8 else n - 16) if high else n
            for s, k in (shortest(16 * v, (4, 5, 6)) if high else shortest(v)):
                (a.addm if s > 0 else a.subm)(ACC, XS[k], 8)
            a.rtn()
            assert a._here() <= org + 16 * (n + 1)
        out.append((org, a.assemble()))
    return out


def misc():
    """dotgo (CAL it with I1 at the expanded vectors, chain low bytes written), LOAD, EXIT."""
    a = Asm(MISC)
    a.label("dotgo")
    a.ldm_fill(ACC, ACC + 7, 0)
    a.movrr(SAVL, SP_LO); a.movrr0(SAVH, SP_HI)              # save SP
    a.ldw(7, CHAIN); a.rtn()                                 # into the chain
    a.label("load")
    for r in XS: a.ldm(r, r + 7, ireg=1, bank1=False)
    a.rtn()
    a.label("exit")
    a.movrr0(SP_LO, SAVL); a.movrr(SP_HI, SAVH)              # SP back: RTN pops the caller's return
    a.rtn()
    a.assemble()
    return a


def emit_chain_init(a, lab, terms=3):
    """Once: the chain's constant bytes."""
    a.ldw(0, CHAIN - 1)
    for j in range(terms):
        for v in (lab["load"] >> 8, lab["load"] & 0xFF, PH >> 8, 0, PL >> 8, 0):
            a.st_imm(0, v)
    a.st_imm(0, lab["exit"] >> 8); a.st_imm(0, lab["exit"] & 0xFF)


def emit_dot(a, lab, terms=3):
    """acc = sum of M[j] * X_j; I1 points at X_0's seven forms, then X_1's, X_2's."""
    a.ldw(0, CHAIN)
    for j in range(terms):
        a.movrr0(T0, M[j]); a.an0(T0, 0xF0); a.st_io(T0, 0, 6 * j + 3)           # H's low byte
        a.movrr0(T0, M[j]); a.swp(T0); a.an0(T0, 0xF0); a.st_io(T0, 0, 6 * j + 5)  # L's low byte
    a.cal(lab["dotgo"])


# --- test harness -----------------------------------------------------------------------

def expanded(xs):
    n = pack(xs)
    return b"".join(((n << k) % 2 ** 64).to_bytes(8, "little") for k in range(7))


def harness(cases, call=True):
    lab = misc().labels
    a = Asm(CODE)
    a.pst("IE", 0)
    emit_chain_init(a, lab)
    a.ldw(2, OUT - 1)
    a.label("A")
    for n, (ms, xs) in enumerate(cases):
        a.ldw(1, TESTS + n * (3 + 3 * 56))
        a.ldm(M[0], M[2], ireg=1)
        if call: emit_dot(a, lab)
        a.stm(ACC, ACC + 3); a.stm(ACC + 4, ACC + 7)
    a.label("B"); a.jmp("B")
    data = b"".join(bytes(m & 0xFF for m in ms) + b"".join(expanded(x) for x in xs) for ms, xs in cases)
    return a, data


def run(cases, call=True):
    a, data = harness(cases, call)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-dot"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(MISC, misc().assemble())] + pages() + [(TESTS, data), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{8 * len(cases):X}")
    sc = os.path.join(ROOT, "out", "dot.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    ram = bytes(int(x, 16) for x in next(l for l in out.splitlines() if l.startswith("RAM ")).split()[1:])
    return cyc, [int.from_bytes(ram[i:i + 8], "little") for i in range(0, len(ram), 8)]


if __name__ == "__main__":
    rnd = random.Random(8)
    lane = lambda: [rnd.randint(-85, 85) for _ in range(4)]        # |3 * 128 * 85| < 32768
    cases = [([-128, -128, -128], [[85, -85, 85, 1]] * 3), ([127, -128, 1], [lane() for _ in range(3)])]
    cases += [([rnd.randint(-128, 127) for _ in range(3)], [lane() for _ in range(3)]) for _ in range(28)]
    c1, got = run(cases)
    c0, _ = run(cases, call=False)
    want = [[sum(ms[j] * xs[j][i] for j in range(3)) for i in range(4)] for ms, xs in cases]
    bad = [(c, lanes_of(g), w) for c, g, w in zip(cases, got, want) if lanes_of(g) != w]
    per = (c1 - c0) / len(cases)
    print(f"{len(cases)} dot products (3 terms x 4 lanes), {len(bad)} wrong  {bad[:1]}")
    print(f"{per:.0f} cycles per dot product = {per / 3:.0f} per 4-lane multiply-add = {per / 12:.0f} per lane "
          f"(including loading the 3 x 7 forms)")
    sizes = [len(c) for _, c in pages()]
    print(f"routine pages {sizes} bytes; entry/LOAD/EXIT {len(misc().assemble())} bytes; chain buffer 20 bytes of RAM")
    print("all exact:", not bad)
