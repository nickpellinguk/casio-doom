#!/usr/bin/env python3
"""Native per-column ray-direction rdx, verified against colray_fp.

rdx = (dirS*COSC[i] + dirC*SINC[i]) >> 6     (the rotation form, Q=64)

dirS, dirC are per-frame (from the yaw LUT); COSC[i], SINC[i] are per-column
assembly-time constants -- so both products use the specialised signed
multiply-by-constant (emit_smulc). p1 lands in $40,$41 and p2 in $42,$43; p2 is
staged through bank 0 to add it to p1, then an arithmetic >>6.
For the test, dirS/dirC are baked as immediates (fixed yaw).
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm
from mulc import emit_smulc
import colray_fp as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
CODE = 0x38F7
HOOK = 0x7138


def emit_asr(a, lo, hi, n):               # arithmetic >>n of 16-bit {lo,hi}
    a.movrr0(0x08, hi); a.an0(0x08, 0x80); a.movrr(0x5E, 0x08)   # $5E = sign pattern
    for _ in range(n):
        a.pstfl(0x5E); a.rod(hi); a.rod(lo)


def emit_rdx(a, dirS, dirC, cosc, sinc):
    a.ld0(0x00, dirS & 0xFF)
    emit_smulc(a, cosc, areg=0x00, acc=0x40)         # p1 = dirS*COSC -> $40,$41
    a.ld0(0x02, dirC & 0xFF)
    emit_smulc(a, sinc, areg=0x02, acc=0x42)         # p2 = dirC*SINC -> $42,$43
    a.movrr0(0x00, 0x42); a.movrr0(0x01, 0x43)       # {$00,$01} = p2
    a.addm(0x40, 0x00, 2)                            # $40,$41 = p1+p2
    emit_asr(a, 0x40, 0x41, 6)                        # >>6  -> rdx


def emit_rdz(a, dirS, dirC, cosc, sinc):
    a.ld0(0x00, dirC & 0xFF)
    emit_smulc(a, cosc, areg=0x00, acc=0x40)         # p1 = dirC*COSC -> $40,$41
    a.ld0(0x02, dirS & 0xFF)
    emit_smulc(a, sinc, areg=0x02, acc=0x42)         # p2 = dirS*SINC -> $42,$43
    a.movrr0(0x00, 0x42); a.movrr0(0x01, 0x43)       # {$00,$01} = p2
    a.subm(0x40, 0x00, 2)                            # $40,$41 = p1-p2
    emit_asr(a, 0x40, 0x41, 6)                        # >>6  -> rdz


def run(dirS, dirC, cosc, sinc, which="x"):
    a = Asm(CODE); a.pst("IE", 0x00); a.label("A")
    (emit_rdx if which == "x" else emit_rdz)(a, dirS, dirC, cosc, sinc)
    a.label("B"); a.jmp("B")
    stub = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-rdx"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(stub)] = stub
    rom1[HOOK:HOOK+3] = bytes([0x70, (CODE >> 8) & 0xFF, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_REGS="40,41")
    open("/tmp/claude-0/rdx.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 1000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/rdx.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc, rd = None, {}
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        elif line.startswith("REGS "):
            for t in line.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    v = rd.get(0x40, 0) | (rd.get(0x41, 0) << 8)
    return cyc, (v - 0x10000 if v >= 0x8000 else v)


if __name__ == "__main__":
    ok = True
    for yaw in (0, 10, 40, 100, 200):
        dirS, dirC = F.sinL(yaw), F.cosL(yaw)
        for i in (0, 24, 47, 70, 94):
            cosc, sinc = F.COSC[i], F.SINC[i]
            ex = (F.smul(dirS, cosc) + F.smul(dirC, sinc)) >> 6       # rdx model
            ez = (F.smul(dirC, cosc) - F.smul(dirS, sinc)) >> 6       # rdz model
            _, gx = run(dirS, dirC, cosc, sinc, "x")
            _, gz = run(dirS, dirC, cosc, sinc, "z")
            good = gx == ex and gz == ez; ok &= good
            if not good or (yaw, i) in ((40, 47), (200, 0)):
                print(f"yaw={yaw:3d} col={i:2d}: rdx {gx:4d}/{ex:4d}  rdz {gz:4d}/{ez:4d}  {'OK' if good else 'FAIL'}")
    print(f"\nall rdx & rdz correct across 25 (yaw,col) pairs: {ok}")
