#!/usr/bin/env python3
"""Milestone 1: the maths kernel of the space engine, on the NM-320.

Signed 8x8 -> 16 multiply by quarter squares, with the inputs biased by 128 so no
signs need fixing up:

    a*b = T[a'+b'] - T[a'-b'+256]      a' = a+128, b' = b+128,  T[i] = floor((i-256)^2 / 4)

a'+b' = a+b+256 comes out of an 8-bit add with the carry as bit 8, and a'-b'+256 comes
out of an 8-bit subtract with "no borrow" as bit 8. The two terms of the identity
always share parity, so the floors cancel and the result is exact. T is 512 entries,
stored as a low-byte table and a high-byte table two pages above it (1 KB of ROM).

dot3: the 16-bit dot product of two signed 3-vectors, as three multiplies.
Components up to +/-104 keep it in 16 bits (3 * 104^2 < 32768).

recip: for z in 128..32767, shift z right k times until it fits a byte (it then lies in
128..255) and look up R[z>>k] = floor(32767 / (z>>k)). 1/z ~= R * 2^-(15+k). Used for
the perspective divide: a screen offset is x*F/z = (x*R) >> (15+k-log2 F).

Each routine is checked against Python on random inputs, run on the emulator in a loop
that reads test cases from ROM and writes the answers to RAM, and timed.
    python3 examples/space/kernel.py
"""
import os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from asm import Asm
import extrom as XR

HOOK, CODE = 0x7138, 0x1800
TLO = 0x8000                 # T low bytes ($8000-$81FF), high bytes at TLO + $200
RT = 0x8400                  # R[128..255] at RT .. RT+127
TESTS = 0x8500               # test inputs
OUT = 0x4100                 # answers in RAM


def tables():
    t = [((i - 256) ** 2 // 4) & 0xFFFF for i in range(512)]
    r = [32767 // n for n in range(128, 256)]
    return bytes(v & 0xFF for v in t) + bytes(v >> 8 for v in t), bytes(r)


# --- routines (inline macros; I0 is the only index register they touch) ----------------

def look(a, lo, hi, tag, page1_if_carry):
    """bank1 lo, hi = T[index], index = bank0 $06 + 256 * (page bit from the carry flag)."""
    a.jmp(tag + "1", cc="C")
    for p in (1 - page1_if_carry, page1_if_carry):
        a.ldw(0, TLO + 0x100 * p); a.ld_ro(lo, 0x06)
        a.ldw(0, TLO + 0x200 + 0x100 * p); a.ld_ro(hi, 0x06)
        if p == 1 - page1_if_carry:
            a.jmp(tag + "2"); a.label(tag + "1")
    a.label(tag + "2")


def emit_mul(a, ra, rb, dst, tag, biased=False):
    """bank1 {dst, dst+1} = bank0 ra * bank0 rb (signed bytes). Uses bank1 $5C-$5F,
    bank0 $06, $07, $1E, $1F (rb must not be $06/$07). With biased=True, ra and rb already
    hold a+128 and b+128 (how ship data and matrices are stored), which saves the flips."""
    if biased:
        a.movrr(0x5C, ra); a.movrr(0x5E, ra); rb2 = rb
    else:
        a.movrr(0x5C, ra); a.xr(0x5C, 0x80)      # $5C = a'
        a.movrr(0x5D, rb); a.xr(0x5D, 0x80)      # $5D = b'
        a.movrr0(0x07, 0x5D); rb2 = 0x07         # bank0 $07 = b'
        a.movrr(0x5E, ra); a.xr(0x5E, 0x80)      # $5E = a' (copy for the difference)
    a.addrr(0x5C, rb2)                           # $5C = a'+b', C = bit 8
    a.movrr0(0x06, 0x5C)                         # (moves leave the flags alone)
    look(a, dst, dst + 1, tag + "s", page1_if_carry=True)        # T[s]
    a.subrr(0x5E, rb2)                           # $5E = a'-b', C = borrow
    a.movrr0(0x06, 0x5E)
    look(a, 0x5E, 0x5F, tag + "d", page1_if_carry=False)         # T[d]
    a.movrr0(0x1E, 0x5E); a.movrr0(0x1F, 0x5F)
    a.subm(dst, 0x1E, 2) if (dst & 7) == (0x1E & 7) else _sub_via(a, dst)


def _sub_via(a, dst):
    # subm needs the low 3 bits of dst and src to match: T[d] in bank0 $1E/$1F suits $46, $4E, $56
    raise ValueError(f"dst ${dst:02X} must have low bits 110")


def emit_dot3(a, u, v, tag, biased=False):
    """bank1 {$46,$47} = bank0 u[0..2] . bank0 v[0..2]. Uses bank1 $4E/$4F, $5C-$5F."""
    emit_mul(a, u, v, 0x46, tag + "a", biased)
    emit_mul(a, u + 1, v + 1, 0x4E, tag + "b", biased)
    a.movrr0(0x1E, 0x4E); a.movrr0(0x1F, 0x4F); a.addm(0x46, 0x1E, 2)
    emit_mul(a, u + 2, v + 2, 0x4E, tag + "c", biased)
    a.movrr0(0x1E, 0x4E); a.movrr0(0x1F, 0x4F); a.addm(0x46, 0x1E, 2)


def emit_recip(a, zl, zh, tag):
    """bank1 zl, zh: z in 128..32767 (destroyed). Returns bank1 $4C = R, $4D = k."""
    a.ld(0x4D, 0)
    a.label(tag + "n")
    a.movrr0(0x06, zh); a.movrr(0x5C, 0x06)      # test hi byte
    a.an(0x5C, 0xFF)
    a.jmp(tag + "z", cc="NZ", neg=True)          # hi == 0: normalised
    a.clc(); a.rod(zh); a.rod(zl)                # z >>= 1
    a.sb(0x4D, 0xFF)                             # k += 1
    a.jmp(tag + "n")
    a.label(tag + "z")
    a.movrr0(0x06, zl)
    a.ldw(0, RT - 128); a.ld_ro(0x4C, 0x06)


# --- test harness -----------------------------------------------------------------------

def s8(v): return v - 256 if v > 127 else v
def s16(v): return v - 65536 if v > 32767 else v


def harness(kind, cases):
    """Returns the code, the test data, and the bytes per answer."""
    a = Asm(CODE)
    a.pst("IE", 0)
    a.ldw(1, TESTS); a.ldw(2, OUT - 1)
    a.ld(0x5B, len(cases))                       # case counter (bank1 $5B)
    a.label("A")
    a.label("loop")
    bias = 0x80 if kind.startswith("b") else 0
    if kind.endswith("mul"):
        a.ldm(0x00, 0x01, ireg=1, bank1=False)
        emit_mul(a, 0x00, 0x01, 0x46, "m", bool(bias))
        a.stm(0x46, 0x47); data = bytes((b & 0xFF) ^ bias for c in cases for b in c); n = 2
    elif kind.endswith("dot3"):
        a.ldm(0x20, 0x25, ireg=1, bank1=False)
        emit_dot3(a, 0x20, 0x23, "d", bool(bias))
        a.stm(0x46, 0x47); data = bytes((b & 0xFF) ^ bias for c in cases for b in c[0] + c[1]); n = 2
    else:
        a.ldm(0x48, 0x49, ireg=1)
        emit_recip(a, 0x48, 0x49, "r")
        a.stm(0x4C, 0x4D); data = bytes(b for z in cases for b in (z & 0xFF, z >> 8)); n = 2
    a.sb(0x5B, 1)
    a.jmp("loop", cc="NZ")
    a.label("B"); a.jmp("B")
    return a, data, n


def run(kind, cases):
    a, data, n = harness(kind, cases)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-space"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    t, r = tables()
    XR.place(rom1, [(TLO, t), (RT, r), (TESTS, data), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{n * len(cases):X}")
    sc = os.path.join(ROOT, "out", "space.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    ram = bytes(int(x, 16) for x in next(l for l in out.splitlines() if l.startswith("RAM ")).split()[1:])
    return cyc, [ram[i:i + n] for i in range(0, len(ram), n)]


def per_case(kind, cases):
    c1, got = run(kind, cases)
    c0, _ = run(kind, cases[:1])
    return got, (c1 - c0) / (len(cases) - 1)


if __name__ == "__main__":
    rnd = random.Random(1)
    ok = True

    cases = [(a, b) for a in (-128, -127, -1, 0, 1, 127) for b in (-128, -1, 0, 1, 127)]
    cases += [(rnd.randint(-128, 127), rnd.randint(-128, 127)) for _ in range(90)]
    for kind in ("mul", "bmul"):
        got, cyc = per_case(kind, cases)
        bad = [(c, s16(g[0] | g[1] << 8)) for c, g in zip(cases, got) if s16(g[0] | g[1] << 8) != c[0] * c[1]]
        ok &= not bad
        print(f"{kind:5s} {len(cases)} cases, {len(bad)} wrong, {cyc:.0f} cycles each (incl. loop)  {bad[:3]}")

    vec = lambda: [rnd.randint(-104, 104) for _ in range(3)]
    cases = [([104, 104, 104], [104, 104, 104]), ([-104] * 3, [104] * 3)] + [(vec(), vec()) for _ in range(60)]
    want = [sum(x * y for x, y in zip(u, v)) for u, v in cases]
    for kind in ("dot3", "bdot3"):
        got, cyc = per_case(kind, cases)
        bad = [(c, s16(g[0] | g[1] << 8)) for c, g, w in zip(cases, got, want) if s16(g[0] | g[1] << 8) != w]
        ok &= not bad
        print(f"{kind:5s} {len(cases)} cases, {len(bad)} wrong, {cyc:.0f} cycles each (incl. loop)  {bad[:3]}")

    cases = [128, 255, 256, 257, 1000, 32767] + [rnd.randint(128, 32767) for _ in range(60)]
    got, cyc = per_case("recip", cases)
    bad, err = [], 0.0
    for z, g in zip(cases, got):
        k = max(0, z.bit_length() - 8)
        if (g[0], g[1]) != (32767 // (z >> k), k): bad.append((z, g[0], g[1]))
        err = max(err, abs(g[0] * 2.0 ** -(15 + g[1]) * z - 1))
    ok &= not bad
    print(f"recip {len(cases)} cases, {len(bad)} wrong, {cyc:.0f} cycles each (incl. loop), "
          f"max relative error of 1/z {err:.2%}  {bad[:3]}")
    print("all exact:", ok)
