#!/usr/bin/env python3
"""SIMD multiplies on the NM-320: one matrix row times four vertices at once.

The NM-320's array instructions work on a run of up to 8 registers in one go, a byte at a
time (6 + 4n cycles). Holding four 16-bit lanes in one run, a single ROUM shifts all four
left and a single ADM adds four values to them. Multiplies by a shared multiplier then go
Horner-style, top bit first:

    acc = 2*acc + (lanes, if this bit of m is set)

A whole row of the rotation matrix is done in one pass, sharing the shifts:

    acc = 2*acc + sum over j of (lane_j, if bit b of |m_j| is set)      b = 6 .. 0

so one pass gives  x*m0 + y*m1 + z*m2  for four vertices.

No lane may borrow or carry into its neighbour, so every lane stays non-negative:
  - coordinates are stored as x' = x + 128 (0..255), the high byte of each lane 0;
  - a negative m_j flips lane j to ~x' = 255 - x' (one XRM over the run, undone after),
    since m*x = |m| * ~x' - 127|m|  when m < 0, and m*x = m * x' - 128 m when m >= 0;
  - the leftover constant C = sum of (128 m_j or 127 |m_j|) depends only on the row, so it
    is worked out once per row per frame and subtracted at the end, a lane at a time.
With |m_j| <= 64 (unit vectors scaled to 64) and x' <= 255 every lane stays below 49 000,
and below 32 768 before each shift, so ROUM never moves a bit across a lane boundary.

    python3 examples/space/simd.py
"""
import os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
from asm import Asm
import extrom as XR

HOOK, CODE = 0x7138, 0x1800
TESTS, OUT = 0x8000, 0x4100

M = 0x08              # bank0 $08-$0A: the row, signed (-64..64)
ABS, SGN = 0x40, 0x43  # bank1: |m_j|, and 0 / $80 for each sign
ACC = 0x48            # bank1 $48-$4F: four 16-bit lanes
LANES = (0x10, 0x18, 0x20)   # bank0 runs: x', y', z' of four vertices
CC = 0x00             # bank0 $00-$07: C four times, one per lane
MASK = 0x60           # bank1 $60-$67: FF 00 FF 00 FF 00 FF 00
CACC, TMP, TMP0 = 0x54, 0x5C, 0x0C


def emit_init(a):
    """Once: the flip mask."""
    for i in range(8): a.ld(MASK + i, 0xFF if i % 2 == 0 else 0)


def emit_row_setup(a, tag, terms=3):
    """Once per row per frame: |m_j|, signs, and C into the four bank-0 copies."""
    a.ld(CACC, 0); a.ld(CACC + 1, 0)
    for j in range(terms):
        a.movrr(ABS + j, M + j); a.movrr(SGN + j, M + j)
        a.an(SGN + j, 0x80)
        a.jmp(f"{tag}p{j}", cc="NZ", neg=True)        # positive: skip
        a.cmp(ABS + j)                               # |m| = -m
        a.label(f"{tag}p{j}")
        # term = 128|m| (- |m| if negative): TMP pair = |m| * 256 >> 1
        a.movrr0(TMP0, ABS + j); a.ld0(TMP0 + 1, 0)
        a.movrr(TMP + 1, TMP0); a.ld(TMP, 0)
        a.clc(); a.rodm(TMP + 1, TMP)
        a.bit_i(SGN + j, 0x80)
        a.jmp(f"{tag}q{j}", cc="NZ")                 # positive: no -|m|
        a.subm(TMP, TMP0, 2)
        a.label(f"{tag}q{j}")
        a.movrr0(TMP0, TMP); a.movrr0(TMP0 + 1, TMP + 1)
        a.addm(CACC, TMP0, 2)
    for i in range(4):
        a.movrr0(CC + 2 * i, CACC); a.movrr0(CC + 2 * i + 1, CACC + 1)


def emit_flip(a, tag, terms=3):
    for j in range(terms):
        a.bit_i(SGN + j, 0x80)
        a.jmp(f"{tag}{j}", cc="NZ")                  # positive: leave the lanes
        a.xrm0(LANES[j], MASK, 8)
        a.label(f"{tag}{j}")


def emit_row4(a, tag, terms=3):
    """bank1 $48-$4F = the row . each of the four vertices in LANES (16-bit signed lanes)."""
    emit_flip(a, tag + "f", terms)
    a.ldm_fill(ACC, ACC + 7, 0)
    for b in range(6, -1, -1):
        if b < 6:
            a.roum(ACC, ACC + 7)                     # all four lanes x2 (carry in is 0)
        for j in range(terms):
            a.bit_i(ABS + j, 1 << b)
            a.jmp(f"{tag}b{b}{j}", cc="NZ")          # bit clear: skip
            a.addm(ACC, LANES[j], 8)                 # all four lanes += term j
            a.label(f"{tag}b{b}{j}")
    for i in range(4):
        a.subm(ACC + 2 * i, CC + 2 * i, 2)
    emit_flip(a, tag + "u", terms)                   # put the lanes back for the next row


# --- test harness ---------------------------------------------------------------------

def s16(v): return v - 65536 if v > 32767 else v


def harness(cases, terms, setup_only=False):
    a = Asm(CODE)
    a.pst("IE", 0)
    emit_init(a)
    a.ldw(1, TESTS); a.ldw(2, OUT - 1)
    a.ld(0x5B, len(cases))
    a.label("A")
    a.label("loop")
    a.ldm(M, M + 2, ireg=1, bank1=False)
    for L in LANES: a.ldm(L, L + 7, ireg=1, bank1=False)
    emit_row_setup(a, "s", terms)
    if not setup_only: emit_row4(a, "r", terms)
    a.stm(ACC, ACC + 3); a.stm(ACC + 4, ACC + 7)
    a.sb(0x5B, 1)
    a.jmp("loop", cc="NZ")
    a.label("B"); a.jmp("B")
    data = bytearray()
    for m, verts in cases:
        data += bytes(v & 0xFF for v in m)
        for j in range(3):
            for v in verts: data += bytes([(v[j] + 128) & 0xFF, 0])
    return a, bytes(data)


def run(cases, terms, setup_only=False):
    a, data = harness(cases, terms, setup_only)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-simd"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, [(TESTS, data), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{8 * len(cases):X}")
    sc = os.path.join(ROOT, "out", "simd.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    ram = bytes(int(x, 16) for x in next(l for l in out.splitlines() if l.startswith("RAM ")).split()[1:])
    return cyc, [[s16(ram[i + 2 * k] | ram[i + 2 * k + 1] << 8) for k in range(4)] for i in range(0, len(ram), 8)]


def per_case(cases, terms, setup_only=False):
    c1, got = run(cases, terms, setup_only)
    c0, _ = run(cases[:1], terms, setup_only)
    return got, (c1 - c0) / (len(cases) - 1)


if __name__ == "__main__":
    rnd = random.Random(2)
    vert = lambda: [rnd.randint(-127, 127) for _ in range(3)]
    ok = True
    for terms, name in ((1, "mul4: m x 4 values"), (3, "row4: row . 4 vertices")):
        row = lambda: [rnd.randint(-64, 64) if j < terms else 0 for j in range(3)]
        cases = [([64, 64, 64][:terms] + [0] * (3 - terms), [[127] * 3] * 4),
                 ([-64, -64, -64][:terms] + [0] * (3 - terms), [[-127] * 3, [127] * 3, [0] * 3, [-1, 1, -1]]),
                 ([0, 0, 0], [vert() for _ in range(4)])]
        cases += [(row(), [vert() for _ in range(4)]) for _ in range(60)]
        got, cyc = per_case(cases, terms)
        _, cyc0 = per_case(cases, terms, setup_only=True)
        want = [[sum(m[j] * v[j] for j in range(3)) for v in verts] for m, verts in cases]
        bad = [(c, g, w) for c, g, w in zip(cases, got, want) if g != w]
        ok &= not bad
        n = 4 * terms
        print(f"{name}: {len(cases)} cases, {len(bad)} wrong; {cyc - cyc0:.0f} cycles per pass "
              f"= {(cyc - cyc0) / n:.0f} per multiply ({n} multiplies); row setup {cyc0:.0f} "
              f"(incl. loading the test case)  {bad[:2]}")
    print("all exact:", ok)
