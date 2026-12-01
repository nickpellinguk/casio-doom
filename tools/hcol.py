#!/usr/bin/env python3
"""Native per-axis wall height, verified against colray_fp2.

h = min(63, (C_i * ((|r|*R) >> 8)) >> (7-e))
  |r|*R   : unsigned quarter-square (CAL MUL)        -- R is per-frame
  >>8     : free (take the high byte)
  *C_i    : shift-add multiply-by-constant           -- C_i per-column const
  >>(7-e) : logical shift (e per-frame); then clamp to 63
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm
from mulc import emit_mulc
import qsquare, colray_fp2 as M2

ROOT = qsquare.ROOT
CODE, MUL, HOOK = 0x38F7, 0x3B00, 0x7138


def emit_abs0(a, reg):                       # bank-0 byte -> |byte|
    a.movrr(0x55, reg); a.an(0x55, 0x80)
    t = f"ab{len(a.buf)}"
    a.jmp(t, cc="NZ", neg=True)
    a.ld(0x56, 0); a.subrr(0x56, reg); a.movrr0(reg, 0x56)
    a.label(t)


def emit_lsr(a, lo, hi, n):                  # logical >>n of positive 16-bit
    if n == 0: return
    a.ld(0x5F, 0)
    for _ in range(n):
        a.pstfl(0x5F); a.rod(hi); a.rod(lo)


def emit_height(a, r, R, e, ci):
    a.ld0(0x00, r & 0xFF); emit_abs0(a, 0x00)          # $00 = |r|
    a.ld0(0x01, R)                                      # $01 = R  (per-frame)
    a.cal(MUL)                                          # $40,$41 = |r|*R
    a.movrr0(0x00, 0x41); a.ld0(0x01, 0)                # $00 = P>>8, $01 = 0
    emit_mulc(a, ci, areg=0x00, acc=0x40)               # M = C_i * (P>>8)
    emit_lsr(a, 0x40, 0x41, 7 - e)                      # h = M >> (7-e)
    t = f"hc{len(a.buf)}"
    a.an(0x41, 0xFF); a.jmp(t + "c", cc="NZ")           # high byte set -> clamp
    a.movrr0(0x08, 0x40); a.an0(0x08, 0xC0)            # >= 64 -> clamp
    a.jmp(t + "k", cc="NZ", neg=True)
    a.label(t + "c"); a.ld(0x40, 63)
    a.label(t + "k")


def run(r, dist, i):
    R, e = M2.recip_norm(dist)
    a = Asm(CODE); a.pst("IE", 0); a.label("A")
    emit_height(a, r, R, e, M2.CI[i])
    a.label("B"); a.jmp("B")
    main = a.assemble()
    s = Asm(MUL); qsquare.qsq_routine(s, A="ms", B="me"); s.rtn(); mul = s.assemble()
    dst = os.path.join(ROOT, "out", "rom-hcol"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(main)] = main; rom1[MUL:MUL+len(mul)] = mul
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    for n in range(512):
        f = n*n//4; rom1[qsquare.QSQ_LO+n] = f & 0xFF; rom1[qsquare.QSQ_HI+n] = f >> 8
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_REGS="40")
    open("/tmp/claude-0/hc.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 1000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/hc.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc = h = None
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        if line.startswith("REGS "): h = int(line.split()[1].split("=")[1], 16)
    return cyc, h


def model(r, dist, i):
    R, e = M2.recip_norm(dist)
    return min(63, (M2.CI[i] * ((abs(r) * R) >> 8)) >> (7 - e))


if __name__ == "__main__":
    ok = True; cycs = []
    for r in (64, -50, 30, -7, 0, 73):
        for dist in (1, 9, 60, 128, 200, 255):
            for i in (0, 47, 94):
                cyc, got = run(r, dist, i); exp = model(r, dist, i)
                good = got == exp; ok &= good; cycs.append(cyc)
                if not good: print(f"FAIL r={r} dist={dist} col={i}: native {got} model {exp}")
    print(f"108 cases (r x dist x column): all correct = {ok}")
    print(f"cycles per axis-height: {min(cycs)}..{max(cycs)}")
