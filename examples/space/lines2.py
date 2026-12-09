#!/usr/bin/env python3
"""The clipping line drawer's cells on the NM-320 (the walk of clipline.py).

The frame buffer: band b at page FB/256 + b, column c at offset c + 8, as in lines.py, but
row k of a band is now bit $80 >> k, top first. The LCD wants rows 3, 2, 1, 0, 7, 6, 5, 4
(low nibble first), so the copy to the LCD swaps nibbles (one SWPM per 8 bytes, about 3.5K
cycles a frame). In return a row step is one shift, and the band edge is its carry.

Every line is walked from its first visible pixel in direction (su, sv): su along the major
axis, sv along the minor. There are eight cell sets, (x- or y-major) x (su) x (sv), each one
pixel wide in its own direction, so the cells no longer carry a (column, row) grid.

x-major: the row is a mask register M, so a cell is per column j of the 8-byte block
(bank 0 $00-$07) only:

    G_j:  OR   R_j, M           the pixel
          SB   ERR, AMIN        (or ADD ERR, -AMIN for sv = down: see below)
          JMP  C -> H_{j+su}    a minor step next
          (falls through to G_{j+su})
    H_j:  ROD M / BIU M         the step: down a right shift, up a left shift
          CAL  C, band          the mask fell off the byte: next band
          OR   R_j, M
          ADD  ERR, DIFF        DIFF = AMAJ - AMIN; a carry means no step
          JMP  C -> G_{j+su}
          (falls through to H_{j+su})

ROD rotates through carry (there is no plain right shift), so going down H must be entered
with C = 0: the down G uses ADD ERR, -AMIN, whose carry is the inverse of SB's borrow, so
G reaches H on NC. BIU shifts in a 0 whatever C is. A horizontal line (AMIN = 0) takes
the up cells, which never step.

The chain for su = +1 is G_0 .. G_7 and then the block stub; for su = -1 it is G_7 .. G_0.
Blocks are aligned to the line's last pixel, so the block stub's count is the only end test.
The band stub ends the line's drawing when the band leaves the screen: M = 0 (the cells
then draw nothing), and the line stops at its current block's end.

y-major: the column is the register the AS port points at (bank 1 $40-$47, AS = 2 j), and
the 8 bank-0 registers $00-$07 hold BIT[0..7], so a cell is per row k only:

    G_k:  OR   @AS, B_k
          SB   ERR, AMIN
          JMP  C -> H_{k+su}
    H_k:  SB   ASV, -2 sv       the column step
          PST  AS, ASV
    H_k': OR   @AS, B_k
          ADD  ERR, DIFF
          JMP  C -> G_{k+su}

At each band edge the stub re-centres the block on the line's column (j = 0 going right,
j = 7 going left), so within a band the column never leaves the block. The stub also ends
the line when the column has gone off screen; pixels drawn in the meantime land in the
8 guard columns each side. The band count ends the line, the rows past its end masked off.
"""
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from asm import Asm, _byte1_reg1, _byte2_reg2, _byte1_for_reg
import clipline as CL

FB = 0x4000
W = 96
BIT = [0x80 >> k for k in range(8)]           # row k of a band, top first (the LCD copy swaps nibbles)

# bank 0
AMIN, DIFF, NAMIN, T0 = 0x11, 0x12, 0x13, 0x16
# bank 1
ERR, CNT, BC, M, T1 = 0x68, 0x69, 0x6B, 0x6C, 0x6D
ASV = 0x14                                       # bank 0, y-major: 2 j, the AS port's value
LIMLO = 0x6A                                     # bank 1, y-major: the end band's LIM entry (low byte)
BLK = 0x40                                       # y-major block, bank 1 $40-$47


def or0rr(a, dst, src):                          # dst(bank 0) |= src(bank 1)  (Yreg OR)
    a.raw(0x0E, _byte1_reg1(dst, False), _byte2_reg2(src))


def or_as(a, src):                               # @AS(bank 1 $40 + AS/2) |= src(bank 0)
    a.raw(0x06, _byte1_reg1(src, False), 0x10)


def pst_as(a, reg):                              # AS <- reg
    op = 0xC6 if reg >= 0x40 else 0xCE
    a.raw(op, _byte1_for_reg(op, reg) & 0x7F)


def xname(su, sv): return "x" + ("r" if su > 0 else "l") + ("d" if sv > 0 else "u")
def yname(su, sv): return "y" + ("d" if su > 0 else "u") + ("r" if sv > 0 else "l")


def emit_x(a, su, sv):
    n = xname(su, sv)
    js = list(range(8)) if su > 0 else list(range(7, -1, -1))
    first = js[0]
    nxt = lambda j: f"{n}G{j + su}" if 0 <= j + su < 8 else f"{n}Gs"
    nxh = lambda j: f"{n}H{j + su}" if 0 <= j + su < 8 else f"{n}Hs"
    for j in js:
        a.label(f"{n}G{j}")
        or0rr(a, j, M)
        if sv > 0: a.addrr(ERR, NAMIN); a.jmp(nxh(j), cc="C", neg=True)
        else: a.subrr(ERR, AMIN); a.jmp(nxh(j), cc="C")
    a.label(f"{n}Gs"); x_block(a, su, f"{n}G{first}", False)
    for j in js:
        a.label(f"{n}H{j}")
        if sv > 0: a.rod(M)
        else: a.biu(M)
        a.cal("band_d" if sv > 0 else "band_u", cc="C")
        or0rr(a, j, M)
        a.addrr(ERR, DIFF); a.jmp(nxt(j), cc="C")
    a.label(f"{n}Hs"); x_block(a, su, f"{n}H{first}", sv > 0)


def x_block(a, su, back, clear):
    a.stmd(7, 0, ireg=0, bank1=False)                # I0 back to the block's base
    a.sb(CNT, 1); a.jmp("lret", cc="NZ", neg=True)
    if su > 0: a.adw(0, 8)
    else: a.sbw(0, 8)
    a.ldm(0, 7, ireg=0, bank1=False)
    if clear: a.clc()
    a.jmp(back)


def emit_y(a, su, sv):
    n = yname(su, sv)
    ks = list(range(8)) if su > 0 else list(range(7, -1, -1))
    first = ks[0]
    nxt = lambda k: f"{n}G{k + su}" if 0 <= k + su < 8 else f"{n}Gs"
    nxh = lambda k: f"{n}H{k + su}" if 0 <= k + su < 8 else f"{n}Hs"
    for k in ks:
        a.label(f"{n}G{k}")
        or_as(a, k); a.subrr(ERR, AMIN); a.jmp(nxh(k), cc="C")
    a.label(f"{n}Gs"); y_band(a, su, sv, f"{n}G{first}", False)
    for k in ks:
        a.label(f"{n}H{k}")
        a.ad(ASV, 2 * sv); pst_as(a, ASV)
        a.label(f"{n}H{k}b")
        or_as(a, k); a.addrr(ERR, DIFF); a.jmp(nxt(k), cc="C")
    a.label(f"{n}Hs"); y_band(a, su, sv, f"{n}H{first}b", True)


def y_band(a, su, sv, back, step):
    """At the band edge: end, or re-centre the block on the column and move a band.
    I1 points at the page of HALF (HALF[2 j] = j - 16) and LIM."""
    a.sb(CNT, 1); a.jmp("yfin", cc="NZ", neg=True)
    if step: a.ad(ASV, 2 * sv)                                    # the column after this step
    a.ld_ro(T1, ASV, ireg=1); a.addrr(T1, 0x38)                   # I0 lo + j - 16: the column
    a.sb(T1, W); a.jmp("yoff", cc="C", neg=True)                 # off either side ends the line
    a.sb(T1, -(W + 8) if sv > 0 else -(W + 1))                    # new I0 lo: base + 8
    a.stmd(BLK + 7, BLK, ireg=0, bank1=True)
    a.movrr0(0x38, T1); a.sb(0x78, -su & 0xFF)
    a.ldm(BLK, BLK + 7, ireg=0, bank1=True)
    a.ld0(ASV, 0 if sv > 0 else 14); pst_as(a, ASV)
    a.jmp(back)


def emit_common(a):
    a.label("lret"); a.rtn()
    for nm, p, m in (("band_d", 0xFF, 0x80), ("band_u", 0x01, 0x01)):
        a.label(nm)
        a.sb(BC, 1); a.jmp("xoff", cc="C")
        a.ld(M, m)
        a.stmd(7, 0, ireg=0, bank1=False); a.sb(0x78, p)
        a.ldm(0, 7, ireg=0, bank1=False)
        a.rtn()
    a.label("xoff"); a.ld(M, 0); a.ld(CNT, 1); a.ld(BC, 0); a.rtn()
    a.label("yoff"); a.stmd(BLK + 7, BLK, ireg=0, bank1=True); a.rtn()
    a.label("yfin")                                # walked & LIM | orig
    a.movrr0(0x39, LIMLO); a.ldm(0, 7, ireg=1, bank1=False)
    a.andm(BLK, 0, 8)
    a.sbw(0, 8); a.ldm(0, 7, ireg=0, bank1=False)
    a.orm(BLK, 0, 8)
    a.stmd(BLK + 7, BLK, ireg=0, bank1=True)
    a.rtn()


def build_engine(org):
    a = Asm(org)
    for su in (1, -1):
        for sv in (1, -1):
            emit_x(a, su, sv)
    for su in (1, -1):
        for sv in (1, -1):
            emit_y(a, su, sv)
    emit_common(a)
    return a


LIM_OFF = 0x20


def tables():
    """One page: HALF[2 j] = j - 16 (j = -1 .. 8, by AS value), BIT[0..7] at $18, and LIM at
    $20: per row r, 8 copies of the rows <= r (down) then >= r (up)."""
    page = bytearray(256)
    for j in range(-1, 9): page[(2 * j) & 0xFF] = (j - 16) & 0xFF
    page[0x18:0x20] = bytes(BIT)
    page[LIM_OFF:LIM_OFF + 64] = bytes(sum(BIT[:r + 1]) for r in range(8) for _ in range(8))
    page[LIM_OFF + 64:LIM_OFF + 128] = bytes(sum(BIT[r:]) for r in range(8) for _ in range(8))
    return bytes(page)


# ---------------------------------------------------------------- the test harness

HOOK, CODE, ENGINE, TABS = 0x7138, 0x8800, 0xA100, 0xB000


def emit_line(a, p, eng):
    """Load the registers for plan p (from clipline.plan) and call into the cells."""
    u, v, su, sv, amaj, amin, err, count, case, ymajor = p
    assert amaj < 256
    if amin == 0: sv = -1 if not ymajor else sv
    a.ld0(AMIN, amin); a.ld0(DIFF, (amaj - amin) & 0xFF); a.ld0(NAMIN, -amin & 0xFF)
    a.ld(ERR, err)
    if not ymajor:
        e = u + su * (count - 1)
        m = (count + 7) // 8
        base = e - 8 * m + 1 if su > 0 else e + 8 * (m - 1)
        j0 = u - base
        addr = FB + 256 * (v >> 3) + base + 8
        a.ldw(0, addr); a.ldm(0, 7, ireg=0, bank1=False)
        a.ld(M, BIT[v & 7]); a.ld(CNT, m)
        a.ld(BC, 7 - (v >> 3) if sv > 0 else v >> 3)
        if sv > 0: a.clc()
        a.cal(eng[f"{xname(su, sv)}G{j0}"])
    else:
        e = u + su * (count - 1)
        base = v if sv > 0 else v - 7
        addr = FB + 256 * (u >> 3) + base + 8
        a.ldw(0, addr); a.ldm(BLK, BLK + 7, ireg=0, bank1=True)
        a.ldw(1, TABS + 0x18); a.ldm(0, 7, ireg=1, bank1=False); a.ldw(1, TABS)
        a.ld(LIMLO, LIM_OFF + 64 * (su < 0) + 8 * (e & 7))
        a.ld(CNT, abs((e >> 3) - (u >> 3)) + 1)
        a.ld0(ASV, 0 if sv > 0 else 14); pst_as(a, ASV)
        a.cal(eng[f"{yname(su, sv)}G{u & 7}"])


def build(lines, name="rom-lines2"):
    sys.path.insert(0, HERE)
    import extrom as XR
    eng = build_engine(ENGINE); ecode = eng.assemble()
    page = tables()
    a = Asm(CODE)
    a.pst("IE", 0)
    a.ldw(2, FB - 1); a.ld(0x41, 8); a.ld(0x40, 0)
    a.label("clr")
    for _ in range(4):
        a.ld(0x42, 64)
        a.label(f"c{_}"); a.st_inc(0x40, 2); a.sb(0x42, 1); a.jmp(f"c{_}", cc="NZ")
    a.sb(0x41, 1); a.jmp("clr", cc="NZ")
    a.label("A")
    for p in lines: emit_line(a, p, eng.labels)
    a.label("B"); a.jmp("B")
    code = a.assemble()
    assert CODE + len(code) < 0x9FD0, hex(len(code))
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    r = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(r); XR.place(r, [(CODE, code), (ENGINE, ecode), (TABS, page)])
    r[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(r)
    return dst, a.labels, len(ecode)


def run(dst, labels):
    sc = os.path.join(ROOT, "out", "lines2.txt")
    open(sc, "w").write("wait 2500\npress AC\nwait 1500\n")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_RAM="4000,800")
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True,
                         text=True, env=env).stderr
    cyc = next(int(l.split()[1]) for l in err.splitlines() if l.startswith("BENCH "))
    ram = bytes.fromhex(next(l[4:] for l in err.splitlines() if l.startswith("RAM ")).replace(" ", ""))
    return cyc, ram


def pixels(ram):
    out, stray = set(), 0
    for b in range(8):
        for o in range(256):
            byte = ram[256 * b + o]
            if not byte: continue
            if not 8 <= o < 104:
                if not o < 112: stray += 1
                continue
            for k in range(8):
                if byte & BIT[k]: out.add((o - 8, 8 * b + k))
    return out, stray


def lines_for(seed, n, span=120):
    rnd = random.Random(seed)
    out = []
    while len(out) < n:
        def pt():
            if rnd.random() < 0.5: return rnd.randrange(CL.W), rnd.randrange(CL.H)
            return rnd.randrange(-span, CL.W + span), rnd.randrange(-span, CL.H + span)
        l = (*pt(), *pt())
        p = CL.plan(*l)
        if p is None or p[4] > 255: continue
        out.append((l, p))
    return out


def test(batches=40, n=12):
    bad, cyc_all, pix_all = 0, 0, 0
    for s in range(batches):
        ls = lines_for(s, n)
        want = set()
        for l, p in ls: want |= CL.walk(p)[0]
        dst, labels, esize = build([p for _, p in ls])
        cyc, ram = run(dst, labels)
        got, stray = pixels(ram)
        npix = sum(p[7] for _, p in ls)
        cyc_all += cyc; pix_all += npix
        if got != want or stray:
            bad += 1
            print(f"batch {s}: {len(want ^ got)} pixels differ, {stray} stray bytes")
            if bad == 1:
                for l, p in ls:
                    w = CL.walk(p)[0]
                    if not w <= got: print("  missing from", l, p)
                extra = got - want
                if extra: print("  extra e.g.", sorted(extra)[:8])
    print(f"engine {esize} bytes; {batches} batches, {bad} bad; {cyc_all / pix_all:.1f} cycles per pixel "
          f"(incl. harness loads), {pix_all} pixels")
    return bad


if __name__ == "__main__":
    sys.exit(1 if test() else 0)
