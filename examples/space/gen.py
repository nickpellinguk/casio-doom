#!/usr/bin/env python3
"""SIMD row x 4-vertex multiply, with the pass written into RAM once per row.

simd.py tests each bit of the row at run time: a BIT and a jump per term per bit, in
every pass. Here a generator does those tests once per row per frame and writes the
pass out as straight-line NM-320 code in RAM: the clear, a ROUM per bit, an ADM for
each set bit, the four constant subtractions and a RTN. Each batch of four vertices
is then one CAL into RAM.

Each batch holds its lanes in both forms, x' = x + 128 and its complement 255 - x',
so the generator picks the right source run for the sign of each term, and nothing
needs flipping. (Ship data in ROM can carry both forms for free.)

    python3 examples/space/gen.py
"""
import os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from asm import Asm
import extrom as XR

HOOK, CODE = 0x7138, 0x1800
TESTS, OUT = 0x8000, 0x4100
BUF = 0x4600                   # the generated pass (up to 100 bytes)

ABS, SGN = 0x40, 0x43          # bank1: the row (in), then |m_j|; sign flags
ACC = 0x48                     # bank1 $48-$4F: four 16-bit lanes
POS = (0x10, 0x18, 0x20)       # bank0 runs: x', y', z' of four vertices
NEG = (0x28, 0x30, 0x08)       # bank0 runs: their complements
CC = 0x00                      # bank0 $00-$07: the row's constant, once per lane
CACC, TMP, TMP0 = 0x54, 0x5C, 0x04
SEL = 0x50                     # bank1 $50-$52: the source byte of each term's ADM


def enc(f, *args):
    t = Asm(0); getattr(t, f)(*args); return bytes(t.buf)


def emit_row_setup(a, tag):
    """Once per row per frame: |m_j|, signs, and the constant C in the four copies."""
    a.ld(CACC, 0); a.ld(CACC + 1, 0)
    for j in range(3):
        a.ld(SGN + j, 0); a.ld(SEL + j, enc("addm", ACC, POS[j], 8)[1])
        a.bit_i(ABS + j, 0x80)
        a.jmp(f"{tag}p{j}", cc="NZ")                 # sign bit clear: positive
        a.cmp(ABS + j); a.ld(SGN + j, 0x80)          # |m| = -m
        a.ld(SEL + j, enc("addm", ACC, NEG[j], 8)[1])
        a.label(f"{tag}p{j}")
        a.movrr0(TMP0, ABS + j); a.ld0(TMP0 + 1, 0)  # term = 128|m| (- |m| if negative)
        a.movrr(TMP + 1, TMP0); a.ld(TMP, 0)
        a.clc(); a.rodm(TMP + 1, TMP)
        a.bit_i(SGN + j, 0x80)
        a.jmp(f"{tag}q{j}", cc="NZ")
        a.subm(TMP, TMP0, 2)
        a.label(f"{tag}q{j}")
        a.movrr0(TMP0, TMP); a.movrr0(TMP0 + 1, TMP + 1)
        a.addm(CACC, TMP0, 2)
    for i in range(4):
        a.movrr0(CC + 2 * i, CACC); a.movrr0(CC + 2 * i + 1, CACC + 1)


def emit_generate(a, tag, buf):
    """Write the straight-line pass for this row to RAM at buf. Shifts |m_j| out."""
    for j in range(3):
        assert all(enc("addm", ACC, L, 8)[0::2] == bytes([0x12, 0xE1]) for L in (POS[j], NEG[j]))
    a.ldw(0, buf - 1)
    put = lambda bs: [a.st_imm(0, b) for b in bs]
    put(enc("ldm_fill", ACC, ACC + 7, 0) + enc("clc"))   # ROUM must shift in 0, whatever the caller left in C
    for j in range(3): a.biu(ABS + j)               # bit 7 (always 0) out
    for b in range(6, -1, -1):
        if b < 6: put(enc("roum", ACC, ACC + 7))
        for j in range(3):
            a.biu(ABS + j)                           # C = bit b of |m_j|
            a.jmp(f"{tag}{b}{j}", cc="C", neg=True)  # clear: nothing
            a.st_imm(0, 0x12); a.st_inc(SEL + j, 0); a.st_imm(0, 0xE1)   # ADM ACC, lanes of term j
            a.label(f"{tag}{b}{j}")
    for i in range(4): put(enc("subm", ACC + 2 * i, CC + 2 * i, 2))
    put(enc("rtn"))


# --- test harness -----------------------------------------------------------------------

def s16(v): return v - 65536 if v > 32767 else v


def harness(cases, stage):
    """stage 0: load + setup; 1: + generate; 2: + the pass."""
    a = Asm(CODE)
    a.pst("IE", 0)
    a.ldw(1, TESTS); a.ldw(2, OUT - 1)
    a.ld(0x5B, len(cases))
    a.label("A")
    a.label("loop")
    a.ldm(ABS, ABS + 2, ireg=1)
    for L in POS + NEG: a.ldm(L, L + 7, ireg=1, bank1=False)
    emit_row_setup(a, "s")
    if stage >= 1: emit_generate(a, "g", BUF)
    if stage >= 2: a.cal(BUF)
    a.stm(ACC, ACC + 3); a.stm(ACC + 4, ACC + 7)
    a.sb(0x5B, 1)
    a.jmp("loop", cc="NZ")
    a.label("B"); a.jmp("B")
    data = bytearray()
    for m, verts in cases:
        data += bytes(v & 0xFF for v in m)
        for inv in (0, 0xFF):
            for j in range(3):
                for v in verts: data += bytes([((v[j] + 128) & 0xFF) ^ inv, 0])
    return a, bytes(data)


def run(cases, stage):
    a, data = harness(cases, stage)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-gen"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(TESTS, data), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{8 * len(cases):X}")
    sc = os.path.join(ROOT, "out", "gen.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    ram = bytes(int(x, 16) for x in next(l for l in out.splitlines() if l.startswith("RAM ")).split()[1:])
    return cyc, [[s16(ram[i + 2 * k] | ram[i + 2 * k + 1] << 8) for k in range(4)] for i in range(0, len(ram), 8)]


def per_case(cases, stage):
    c1, got = run(cases, stage)
    c0, _ = run(cases[:1], stage)
    return got, (c1 - c0) / (len(cases) - 1)


if __name__ == "__main__":
    rnd = random.Random(3)
    vert = lambda: [rnd.randint(-127, 127) for _ in range(3)]
    row = lambda: [rnd.randint(-64, 64) for _ in range(3)]
    cases = [([64, 64, 64], [[127] * 3] * 4), ([-64, -64, -64], [[-127] * 3, [127] * 3, [0] * 3, [-1, 1, -1]]),
             ([0, 0, 0], [vert() for _ in range(4)]), ([63, -63, 1], [vert() for _ in range(4)])]
    cases += [(row(), [vert() for _ in range(4)]) for _ in range(60)]
    got, c2 = per_case(cases, 2)
    _, c1 = per_case(cases, 1)
    _, c0 = per_case(cases, 0)
    want = [[sum(m[j] * v[j] for j in range(3)) for v in verts] for m, verts in cases]
    bad = [(c, g, w) for c, g, w in zip(cases, got, want) if g != w]
    print(f"{len(cases)} cases, {len(bad)} wrong  {bad[:2]}")
    print(f"pass (CAL into RAM): {c2 - c1:.0f} cycles = {(c2 - c1) / 12:.0f} per multiply")
    print(f"generating the pass, once per row: {c1 - c0:.0f} cycles")
    print(f"loading a test case + row setup: {c0:.0f} cycles")
    print("all exact:", not bad)
