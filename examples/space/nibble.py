#!/usr/bin/env python3
"""General-purpose SIMD multiply on the NM-320: four 16-bit lanes times any 8-bit m,
dispatched by nibble through jump tables.

Lanes as one big integer
    A run of 8 registers holds four 16-bit lanes, and the array instructions treat it as
    one 64-bit number N = x0 + x1*2^16 + x2*2^32 + x3*2^48 (mod 2^64). ADM, SBM, ROUM and
    DIUM on the run are exact arithmetic on N, so any sequence of them computes m*N
    exactly, and every lane is right as long as its own result fits in 16 bits. The
    lanes may be signed: a carry or borrow that crosses a lane boundary mid-way is undone
    by the arithmetic that follows. Only when the lanes are read out one by one does a
    negative lane need its borrow handed back (add 1 to the lane above): see unpack.

The multiply, acc = m * X
    X is kept in five forms in bank 0: X, 2X, 4X, 8X, 16X (built once per multiplicand
    and reused for every m it meets). m is split into nibbles. A jump table gives the
    routine for the high nibble H, which sets acc = H*X with the fewest adds and
    subtracts of those five forms, then shifts acc up a nibble (one DIUM). It ends by
    jumping, through the second table, to the routine for the low nibble L, which adds
    L*X the same way and returns. Every routine is the shortest such sequence, found by
    search. Two high tables: m signed (H = -8..7) or unsigned (H = 0..15).

    python3 examples/space/nibble.py
"""
import itertools, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from asm import Asm
import extrom as XR

HOOK, CODE = 0x7138, 0x1800
TBL = 0x8000                   # one page: high (signed) lo-bytes, high (unsigned), low
PHS, PHU, PLO = 0x8100, 0x8200, 0x8300   # the routines, one page per group
TESTS, OUT, SCR = 0x8400, 0x4100, 0x4600

ACC = 0x48                     # bank1 $48-$4F
XS = (0x10, 0x18, 0x20, 0x28, 0x30)     # bank0 runs: X, 2X, 4X, 8X, 16X
LOH, LOL, MREG = 0x00, 0x01, 0x02       # bank0: the two jump targets' low bytes; m
PAGEH, PAGEL, T = 0x5D, 0x5E, 0x5C      # bank1: the routines' pages; scratch
I0LO, I0HI = 0x38, 0x78


def shortest(v):
    """Fewest signed terms from 1, 2, 4, 8, 16 summing to v: [(sign, k)] with 2^k."""
    for n in range(0, 5):
        for terms in itertools.product([(s, k) for s in (1, -1) for k in range(5)], repeat=n):
            if sum(s << k for s, k in terms) == v:
                return sorted(terms, key=lambda t: -t[0])
    raise ValueError(v)


def emit_terms(a, terms):
    for s, k in terms:
        (a.addm if s > 0 else a.subm)(ACC, XS[k], 8)


def routines():
    """(bytes, lo-byte table) for each of the three groups."""
    groups = []
    for org, values, high in ((PHS, [h if h < 8 else h - 16 for h in range(16)], True),
                              (PHU, list(range(16)), True),
                              (PLO, list(range(16)), False)):
        a = Asm(org); lo = []
        for n, v in enumerate(values):
            lo.append(a._here() & 0xFF)
            if high:
                a.ldm_fill(ACC, ACC + 7, 0)
                emit_terms(a, shortest(v))
                if v: a.dium(ACC, ACC + 7)            # x16
                a.ijmp(LOL, PAGEL)                    # on to the low nibble's routine
            else:
                emit_terms(a, shortest(v))
                a.rtn()
        code = a.assemble()
        assert len(code) <= 256 and (org & 0xFF) == 0, (hex(org), len(code))
        groups.append((code, lo))
    return groups


def emit_mul_init(a, signed=True):
    """Once (and again after anything else uses I0): the table page, the routine pages."""
    a.ld(I0HI, TBL >> 8)
    a.ld(PAGEH, (PHS if signed else PHU) >> 8); a.ld(PAGEL, PLO >> 8)


def emit_mul(a, signed=True, m=None):
    """acc = m * X, m in a bank-1 register (T by default). The caller has X's five forms
    in XS and has run emit_mul_init."""
    m = T if m is None else m
    a.movrr0(I0LO, m); a.an0(I0LO, 0x0F)                     # I0 = TBL + L
    a.ld_io(LOL, 0, 32)
    a.movrr0(I0LO, m); a.did(I0LO)                           # I0 = TBL + H
    a.ld_io(LOH, 0, 0 if signed else 16)
    a.cal("go")


def emit_go(a):
    a.label("go"); a.ijmp(LOH, PAGEH)


def emit_forms(a):
    """X (in XS[0]) -> 2X, 4X, 8X, 16X. Via a RAM copy: one STM, four LDMs, shifts."""
    a.ldw(0, SCR - 1); a.stm(XS[0], XS[0] + 3, ireg=0, bank1=False); a.stm(XS[0] + 4, XS[0] + 7, ireg=0, bank1=False)
    for k in range(1, 5):
        a.ldw(0, SCR); a.ldm(XS[k], XS[k] + 7, ireg=0, bank1=False)
    for k in (1, 2, 3):
        for _ in range(k):
            a.clc(); a.roum(XS[k], XS[k] + 7)
    a.dium(XS[4], XS[4] + 7)


def emit_unpack(a):
    """Subroutine: hand each negative lane's borrow back to the lane above, so the lanes
    read separately."""
    a.label("unpack")
    for i in range(3):
        a.bit_i(ACC + 2 * i + 1, 0x80)
        a.jmp(f"u{i}", cc="NZ")                      # lane i not negative
        a.adm_i(ACC + 2 * i + 2, ACC + 2 * i + 3, 1) # lane i+1 += 1
        a.label(f"u{i}")
    a.rtn()


# --- test harness -----------------------------------------------------------------------

def pack(xs):
    return sum(x << (16 * i) for i, x in enumerate(xs)) % 2 ** 64


def lanes_of(n):
    """Read a packed run back as four signed lanes (exact inverse of pack)."""
    out = []
    for i in range(4):
        v = n & 0xFFFF; v = v - 65536 if v > 32767 else v
        out.append(v); n = (n - v) >> 16
    return out


def harness(cases, stage, signed):
    """stage 0: load + forms; 1: + multiplies; 2: + unpack."""
    a = Asm(CODE)
    a.pst("IE", 0)
    a.ldw(1, TESTS); a.ldw(2, OUT - 1)
    a.label("A")
    for xs, ms in cases:
        a.ldm(XS[0], XS[0] + 7, ireg=1, bank1=False)
        emit_forms(a)
        emit_mul_init(a, signed)
        for _ in ms:
            a.ldm(T, T, ireg=1)
            if stage >= 1: emit_mul(a, signed)
            if stage >= 2: a.cal("unpack")
            a.stm(ACC, ACC + 3); a.stm(ACC + 4, ACC + 7)
    a.label("B"); a.jmp("B")
    emit_go(a); emit_unpack(a)
    data = bytearray()
    for xs, ms in cases:
        data += pack(xs).to_bytes(8, "little")
        data += bytes(m & 0xFF for m in ms)
    return a, bytes(data)


def run(cases, stage, signed=True):
    a, data = harness(cases, stage, signed)
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-nibble"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    (hs, los), (hu, lou), (lo, lol) = routines()
    XR.place(rom1, [(TBL, bytes(los + lou + lol)), (PHS, hs), (PHU, hu), (PLO, lo),
                    (TESTS, data), (CODE, code)])
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    nout = 8 * sum(len(ms) for _, ms in cases)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{nout:X}")
    sc = os.path.join(ROOT, "out", "nibble.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 3000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc],
                         capture_output=True, text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH "))
    ram = bytes(int(x, 16) for x in next(l for l in out.splitlines() if l.startswith("RAM ")).split()[1:])
    return cyc, [int.from_bytes(ram[i:i + 8], "little") for i in range(0, len(ram), 8)]


if __name__ == "__main__":
    rnd = random.Random(7)
    groups = routines()
    for name, (code, lo) in zip(("high, signed", "high, unsigned", "low"), groups):
        print(f"{name:15s} routines: {len(code)} bytes in one page")
    ok = True
    for signed in (True, False):
        mr = (-128, 127) if signed else (0, 255)
        lim = 255 if signed else 128                 # |x * m| must fit a signed 16-bit lane
        cases = [([lim, -lim, 1, 0], [mr[0], mr[1], 0, 1, -1 if signed else 255]),
                 ([-1, -1, -1, -1], [mr[0], mr[1], 7, 16])]
        cases += [([rnd.randint(-lim, lim) for _ in range(4)], [rnd.randint(*mr) for _ in range(3)]) for _ in range(30)]
        nm = sum(len(ms) for _, ms in cases)
        c2, got = run(cases, 2, signed)
        c1, packed = run(cases, 1, signed)
        c0, _ = run(cases, 0, signed)
        want = [[x * m for x in xs] for xs, ms in cases for m in ms]
        bad_packed = sum(lanes_of(g) != w for g, w in zip(packed, want))
        bad = sum([((g >> 16 * i) & 0xFFFF) - (65536 if (g >> 16 * i) & 0x8000 else 0) for i in range(4)] != w
                  for g, w in zip(got, want))
        ok &= not bad_packed and not bad
        kind = "signed m" if signed else "unsigned m"
        print(f"{kind}: {nm} multiplies of 4 lanes; wrong: {bad_packed} packed, {bad} after unpack")
        print(f"   multiply {(c1 - c0) / nm:.0f} cycles = {(c1 - c0) / nm / 4:.0f} per lane;"
              f"  unpack {(c2 - c1) / nm:.0f};  forms of X + loading {c0 / len(cases):.0f} per multiplicand")
    print("all exact:", ok)
