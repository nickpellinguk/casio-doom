#!/usr/bin/env python3
"""One complete native column of the cast, verified against colray_fp2.

  rdx, rdz      : rotation form, specialised signed constant-multiplies (rdx.py)
  wall select   : sign of rdx/rdz picks that axis's per-frame reciprocal (R, e)
  h_x, h_z      : per-axis height (hcol.py)
  h, side       : h = max(h_x, h_z) (ties -> x, as the model), side 0=x 1=z
Outputs: h in bank1 $59, side in bank1 $5A.
For the test the per-frame values (dir, R, e) are baked as immediates.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm
from rdx import emit_rdx, emit_rdz
from hcol import emit_abs0, emit_lsr
from mulc import emit_mulc
import qsquare, colray_fp as F, colray_fp2 as M2

ROOT = qsquare.ROOT
CODE, MUL, HOOK = 0x38F7, 0x3F00, 0x7138
_n = [0]
def L(s): _n[0] += 1; return f"{s}{_n[0]}"


def emit_height_from(a, src, R, e, ci):
    """$40 = clamp63((C_i*((|r|*R)>>8)) >> (7-e)),  r = bank0 byte at src."""
    a.movrr(0x57, src); a.movrr0(0x00, 0x57)            # $00 = r  (bank0 copy via bank1)
    emit_abs0(a, 0x00)
    a.ld0(0x01, R); a.cal(MUL)                           # $40,$41 = |r|*R
    a.movrr0(0x00, 0x41); a.ld0(0x01, 0)
    emit_mulc(a, ci, areg=0x00, acc=0x40)
    emit_lsr(a, 0x40, 0x41, 7 - e)
    c, k = L("clamp"), L("ok")
    a.an(0x41, 0xFF); a.jmp(c, cc="NZ")
    a.movrr0(0x08, 0x40); a.an0(0x08, 0xC0); a.jmp(k, cc="NZ", neg=True)
    a.label(c); a.ld(0x40, 63)
    a.label(k)


def emit_axis(a, src, walls, ci):
    """Height for one axis: branch on the sign of the ray component at src."""
    neg, done = L("neg"), L("done")
    a.movrr(0x57, src); a.an(0x57, 0x80); a.jmp(neg, cc="NZ")
    emit_height_from(a, src, *walls[True], ci)           # r >= 0 -> far wall
    a.jmp(done)
    a.label(neg)
    emit_height_from(a, src, *walls[False], ci)          # r < 0  -> wall at 0
    a.label(done)


def emit_column(a, dirS, dirC, i, wx, wz):
    emit_rdx(a, dirS, dirC, F.COSC[i], F.SINC[i]); a.movrr0(0x10, 0x40)   # $10 = rdx
    emit_rdz(a, dirS, dirC, F.COSC[i], F.SINC[i]); a.movrr0(0x11, 0x40)   # $11 = rdz
    emit_axis(a, 0x10, wx, M2.CI[i]); a.movrr0(0x12, 0x40)                # $12 = h_x
    emit_axis(a, 0x11, wz, M2.CI[i]); a.movrr0(0x13, 0x40)                # $13 = h_z
    zw, out = L("zwins"), L("out")
    a.movrr(0x58, 0x12); a.subrr(0x58, 0x13)             # h_x - h_z, borrow iff h_z > h_x
    a.jmp(zw, cc="C")
    a.movrr(0x59, 0x12); a.ld(0x5A, 0); a.jmp(out)
    a.label(zw); a.movrr(0x59, 0x13); a.ld(0x5A, 1)
    a.label(out)


def run(cx, cz, yaw, i):
    wx = {False: M2.recip_norm(cx), True: M2.recip_norm(M2.ROOMU - cx)}
    wz = {False: M2.recip_norm(cz), True: M2.recip_norm(M2.ROOMU - cz)}
    a = Asm(CODE); a.pst("IE", 0); a.label("A")
    emit_column(a, F.sinL(yaw), F.cosL(yaw), i, wx, wz)
    a.label("B"); a.jmp("B")
    main = a.assemble()
    s = Asm(MUL); qsquare.qsq_routine(s, A="ms", B="me"); s.rtn(); mul = s.assemble()
    assert CODE + len(main) <= MUL and MUL + len(mul) <= 0x4000, (len(main), len(mul))
    dst = os.path.join(ROOT, "out", "rom-column"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    rom1[CODE:CODE+len(main)] = main; rom1[MUL:MUL+len(mul)] = mul
    rom1[HOOK:HOOK+3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    for n in range(512):
        f = n*n//4; rom1[qsquare.QSQ_LO+n] = f & 0xFF; rom1[qsquare.QSQ_HI+n] = f >> 8
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_REGS="59,5A")
    open("/tmp/claude-0/col.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 1000\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/col.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc, rd = None, {}
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        if line.startswith("REGS "):
            for t in line.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, rd.get(0x59), ('x', 'z')[rd.get(0x5A, 0)], len(main)


if __name__ == "__main__":
    ok = True; cycs = []
    for (rx, rz, ryaw) in [(6, 2.5, 15), (3, 9, -40), (10, 4, 120), (1.5, 1.5, 45)]:
        cx, cz, yaw = round(rx*M2.ROOMU/12), round(rz*M2.ROOMU/12), round(ryaw*256/360) % 256
        ref = M2.frame(cx, cz, yaw)
        for i in (0, 20, 47, 75, 94):
            cyc, h, side, size = run(cx, cz, yaw, i)
            good = (h, side) == ref[i]; ok &= good; cycs.append(cyc)
            print(f"cam=({rx},{rz},{ryaw:4d}) col={i:2d}: native h={h:2d} {side}  model h={ref[i][0]:2d} {ref[i][1]}  {'OK' if good else 'FAIL'}")
    print(f"\nall columns correct: {ok}   cycles per column: {min(cycs)}..{max(cycs)}   code {size} bytes")
