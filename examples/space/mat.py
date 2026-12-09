#!/usr/bin/env python3
"""A 3x3 matrix times four vectors on the NM-320: SIMD multiply-adds chained through the return stack.

    acc_i = m_i0*X0 + m_i1*X1 + m_i2*X2     for rows i = 0..2, four 16-bit lanes, m_ij signed bytes

This extends dot.py. A dot product loads each X_j's seven forms for just one multiply-add, and
loading was over half its time. Here the chain runs column by column, so each X_j's forms
load once and feed all three rows:

    LOAD, H0(m00), L0(m00), H1(m10), L1(m10), H2(m20), L2(m20),   (column 0)
    LOAD, ... column 1 ...,  LOAD, ... column 2 ...,  EXIT

Each row has its own accumulator in bank 1 ($48, $50, $60) and its own pair of routine pages
(high and low nibble, 16-byte stride), whose routines add into that accumulator and RTN.
The chain is 22 return addresses (44 bytes of RAM); per matrix product only its 18 routine
low bytes are written. Forms are loaded 3 times per matrix product instead of 9.

    python3 examples/space/mat.py
"""
import os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
from asm import Asm
import extrom as XR
from nibble import shortest, lanes_of, XS
from dot import expanded, HOOK, CODE, SP_LO, SP_HI

MISC = 0x8000
PAGES = [(0x8100 + 0x200 * i, 0x8200 + 0x200 * i) for i in range(3)]   # (high, low) page per row
TESTS, OUT = 0x8800, 0x4100
CHAIN = 0x4700                                     # 44 bytes
ACCS = (0x48, 0x50, 0x60)                          # bank1
M = (0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x58)   # bank1: m_ij at M[3i+j]
SAVL, SAVH, T0 = 0x5A, 0x3C, 0x3D


def pages():
    out = []
    for acc, (ph, pl) in zip(ACCS, PAGES):
        for org, high in ((ph, True), (pl, False)):
            a = Asm(org)
            for n in range(16):
                while a._here() < org + 16 * n: a.raw(0xFF)
                v = (n if n < 8 else n - 16) if high else n
                for s, k in (shortest(16 * v, (4, 5, 6)) if high else shortest(v)):
                    (a.addm if s > 0 else a.subm)(acc, XS[k], 8)
                a.rtn()
                assert a._here() <= org + 16 * (n + 1)
            out.append((org, a.assemble()))
    return out


def misc():
    a = Asm(MISC)
    a.label("matgo")
    for acc in ACCS: a.ldm_fill(acc, acc + 7, 0)
    a.movrr(SAVL, SP_LO); a.movrr0(SAVH, SP_HI)
    a.ldw(7, CHAIN); a.rtn()
    a.label("load")
    for r in XS: a.ldm(r, r + 7, ireg=1, bank1=False)
    a.rtn()
    a.label("exit")
    a.movrr0(SP_LO, SAVL); a.movrr(SP_HI, SAVH)
    a.rtn()
    a.assemble()
    return a


def emit_chain_init(a, lab):
    a.ldw(0, CHAIN - 1)
    for j in range(3):
        a.st_imm(0, lab["load"] >> 8); a.st_imm(0, lab["load"] & 0xFF)
        for ph, pl in PAGES:
            for v in (ph >> 8, 0, pl >> 8, 0): a.st_imm(0, v)
    a.st_imm(0, lab["exit"] >> 8); a.st_imm(0, lab["exit"] & 0xFF)


def emit_mat(a, lab):
    """acc_i = sum_j M[3i+j] * X_j; I1 points at X_0's seven forms, then X_1's, X_2's."""
    a.ldw(0, CHAIN)
    for j in range(3):
        for i in range(3):
            o = 14 * j + 2 + 4 * i
            a.movrr0(T0, M[3 * i + j]); a.an0(T0, 0xF0); a.st_io(T0, 0, o + 1)
            a.movrr0(T0, M[3 * i + j]); a.swp(T0); a.an0(T0, 0xF0); a.st_io(T0, 0, o + 3)
    a.cal(lab["matgo"])


CASE = 9 + 3 * 56


def harness(cases, call=True):
    lab = misc().labels
    a = Asm(CODE)
    a.pst("IE", 0)
    emit_chain_init(a, lab)
    a.ldw(2, OUT - 1)
    a.label("A")
    for n, (ms, xs) in enumerate(cases):
        a.ldw(1, TESTS + n * CASE)
        a.ldm(M[0], M[7], ireg=1); a.ldm(M[8], M[8], ireg=1)
        if call: emit_mat(a, lab)
        for acc in ACCS: a.stm(acc, acc + 3); a.stm(acc + 4, acc + 7)
    a.label("B"); a.jmp("B")
    data = b"".join(bytes(m & 0xFF for m in ms) + b"".join(expanded(x) for x in xs) for ms, xs in cases)
    return a, data


def run(cases, call=True):
    a, data = harness(cases, call)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-mat"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(MISC, misc().assemble())] + pages() + [(TESTS, data), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{24 * len(cases):X}")
    sc = os.path.join(ROOT, "out", "mat.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    ram = bytes(int(x, 16) for x in next(l for l in out.splitlines() if l.startswith("RAM ")).split()[1:])
    return cyc, [int.from_bytes(ram[i:i + 8], "little") for i in range(0, len(ram), 8)]


if __name__ == "__main__":
    rnd = random.Random(9)
    lane = lambda: [rnd.randint(-85, 85) for _ in range(4)]
    cases = [([-128] * 9, [[85, -85, 85, 1]] * 3)]
    cases += [([rnd.randint(-128, 127) for _ in range(9)], [lane() for _ in range(3)]) for _ in range(23)]
    c1, got = run(cases)
    c0, _ = run(cases, call=False)
    bad = 0
    for n, (ms, xs) in enumerate(cases):
        for i in range(3):
            want = [sum(ms[3 * i + j] * xs[j][k] for j in range(3)) for k in range(4)]
            if lanes_of(got[3 * n + i]) != want: bad += 1
    per = (c1 - c0) / len(cases)
    print(f"{len(cases)} matrix x 4-vector products, {bad} wrong rows")
    print(f"{per:.0f} cycles per product = {per / 3:.0f} per row (dot product) = {per / 9:.0f} per 4-lane "
          f"multiply-add = {per / 36:.0f} per lane multiply")
    print(f"routine pages {[len(c) for _, c in pages()]} bytes; misc {len(misc().assemble())} bytes; chain 44 bytes RAM")
