#!/usr/bin/env python3
"""Vertex transforms unrolled into ROM: the model's coordinates are baked into the code.

A ship's vertex coordinates never change, only its rotation matrix does. So the SIMD is
turned around: the four lanes of a run hold a matrix column (m0j, m1j, m2j and a spare),
and each vertex is a straight-line routine in ROM computing

    acc = x * col0 + y * col1 + z * col2          (three output coordinates at once)

with x, y and z's bits fixed in the code: Horner, top bit first, one ROUM per bit and
one ADM per set bit. Nothing is tested at run time and nothing is generated per frame.

Lanes must never go negative, so the columns are kept biased, in both forms:
    L_j  = m_ij + 64      (0..128)     used where the coordinate is positive
    L'_j = 64 - m_ij      (0..128)     used where it is negative
since x * L = x*m + 64x and |x| * L' = x*m + 64|x|. Either way the leftover is
K = 64 * (|x| + |y| + |z|), a constant of the vertex, also baked in. Lane values stay
below 3 * 127 * 128 = 48768, and below 32768 before each shift.

The engine keeps each ship's matrix in RAM in this form (six runs of 8 bytes), updated
when the ship turns; per frame a ship's columns are loaded with six LDMs.

    python3 examples/space/unroll.py
"""
import os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from asm import Asm
import extrom as XR

HOOK, CODE = 0x7138, 0x1800
VCODE = 0x9000                 # the vertex routines
TESTS, OUT = 0x8000, 0x4100

ACC = 0x48                     # bank1 $48-$4F: the result lanes x, y, z, spare
COL = (0x10, 0x18, 0x20)       # bank0 runs: m_0j+64, m_1j+64, m_2j+64, 0
NCOL = (0x28, 0x30, 0x08)      # bank0 runs: 64-m_0j, 64-m_1j, 64-m_2j, 0


BIAS = 4096                    # every result comes out as true value + BIAS; per model:
                               # a multiple of 64, at least 64 * the largest |x|+|y|+|z|


def emit_vertex(a, v, tag, kaddr):
    """Straight-line routine for vertex v = (x, y, z). kaddr: 8 bytes, the starting lanes.

    The lanes start at (BIAS - K) / 2^S, S being the number of shifts that follow, so
    the result is x*m + BIAS in every lane. K and BIAS are multiples of 64 and S <= 6,
    so the division is exact; BIAS >= K keeps the start non-negative."""
    mags = [abs(c) for c in v]
    a.ldw(0, kaddr); a.ldm(ACC, ACC + 7, ireg=0)
    for b in range(6, -1, -1):
        if b < max(mags + [1]).bit_length() - 1: a.roum(ACC, ACC + 7)
        for j in range(3):
            if mags[j] >> b & 1:
                a.addm(ACC, COL[j] if v[j] >= 0 else NCOL[j], 8)
    a.rtn()


def kbytes(v):
    mags = [abs(c) for c in v]
    k = 64 * sum(mags); s = max(mags + [1]).bit_length() - 1
    assert k <= BIAS and (BIAS - k) % (1 << s) == 0
    st = (BIAS - k) >> s
    return bytes([st & 0xFF, st >> 8] * 3 + [0, 0])


def cost_ops(v):
    """(ROUMs, ADMs) the routine for v uses."""
    m = [abs(c) for c in v]
    if not any(m): return 0, 0
    top = max(x.bit_length() for x in m)
    return top - 1, sum(bin(x).count("1") for x in m)


# --- test harness -----------------------------------------------------------------------

def s16(v): return v - 65536 if v > 32767 else v


def columns(m):
    """The six runs for matrix m (rows of 3)."""
    out = bytearray()
    for neg in (False, True):
        for j in range(3):
            for i in range(3): out += bytes([(64 - m[i][j]) if neg else (m[i][j] + 64), 0])
            out += bytes([0, 0])
    return bytes(out)


def harness(cases, call=True):
    v = Asm(VCODE); kdata = bytearray(); KD = 0x8C00
    for n, (m, vert) in enumerate(cases):
        v.label(f"v{n}"); emit_vertex(v, vert, f"v{n}", KD + len(kdata)); kdata += kbytes(vert)
    vcode = v.assemble()
    a = Asm(CODE)
    a.pst("IE", 0)
    a.ldw(1, TESTS); a.ldw(2, OUT - 1)
    a.label("A")
    for n in range(len(cases)):
        for L in COL + NCOL: a.ldm(L, L + 7, ireg=1, bank1=False)
        if call: a.cal(v.labels[f"v{n}"])
        a.stm(ACC, ACC + 3); a.stm(ACC + 4, ACC + 7)
    a.label("B"); a.jmp("B")
    data = b"".join(columns(m) for m, _ in cases)
    return a, data, vcode, (KD, bytes(kdata))


def run(cases, call=True):
    a, data, vcode, (kd, kdata) = harness(cases, call)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-unroll"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    assert TESTS + len(data) <= kd and kd + len(kdata) <= VCODE
    XR.place(rom1, [(TESTS, data), (kd, kdata), (VCODE, vcode), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{8 * len(cases):X}")
    sc = os.path.join(ROOT, "out", "unroll.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    ram = bytes(int(x, 16) for x in next(l for l in out.splitlines() if l.startswith("RAM ")).split()[1:])
    return cyc, [[(ram[i + 2 * k] | ram[i + 2 * k + 1] << 8) for k in range(3)] for i in range(0, len(ram), 8)]


def trial(name, cases):
    c1, got = run(cases)
    c0, _ = run(cases, call=False)
    want = [[sum(m[i][j] * v[j] for j in range(3)) + BIAS for i in range(3)] for m, v in cases]
    bad = [(c, g, w) for c, g, w in zip(cases, got, want) if g != w]
    per = (c1 - c0) / len(cases)
    ops = [cost_ops(v) for _, v in cases]
    r = sum(o[0] for o in ops) / len(ops); d = sum(o[1] for o in ops) / len(ops)
    print(f"{name}: {len(cases)} vertices, {len(bad)} wrong; {per:.0f} cycles per vertex "
          f"= {per / 9:.0f} per multiply  (avg {r:.1f} ROUM, {d:.1f} ADM)  {bad[:2]}")
    return not bad, per


if __name__ == "__main__":
    rnd = random.Random(4)
    mat = lambda: [[rnd.randint(-64, 64) for _ in range(3)] for _ in range(3)]
    ok, res = True, []
    vert = lambda: [rnd.randint(-127, 127) for _ in range(3)]
    trials = [
        ("random coordinates -127..127", 64 * 381,
         [(mat(), [127, -127, 127]), (mat(), [0, 0, 0]), (mat(), [-1, 1, 0])] + [(mat(), vert()) for _ in range(40)]),
        ("designed: 0, 8, 16 .. 96", 64 * 288,
         [(mat(), [rnd.choice([0, 8, 16, 24, 32, 40, 48, 64, 80, 96]) * rnd.choice((1, -1)) for _ in range(3)]) for _ in range(40)]),
        ("the same at 1/8 scale: 0, 1, 2 .. 12", 64 * 36,
         [(mat(), [rnd.choice([0, 1, 2, 3, 4, 5, 6, 8, 10, 12]) * rnd.choice((1, -1)) for _ in range(3)]) for _ in range(40)]
         + [(mat(), [12, -12, 12]), (mat(), [0, 0, 0])]),
    ]
    for name, bias, cases in trials:
        BIAS = bias
        ok &= trial(name, cases)[0]
    print("all exact:", ok)
