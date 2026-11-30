#!/usr/bin/env python3
"""Native angle-per-column log/exp cast loop, verified against logcast.py (K=32).

ROM data (rom1, data region):
  ANG  $0000: 8-byte record per angle j (0..511, then 94 repeats for no wrap):
              [LS(sin j), 0, LS(cos j), 0, fx, fz, 0, 0]   fx/fz = 1 -> near wall 0
  LCT  $1300: 4 bytes per column: LC'' (16-bit) twice; LC'' = LC - SMIN + EXP base
  EXP  $1500: height for each S (page aligned), so S'' is directly an address.
Per frame (baked here): LD of the 4 wall distances (16-bit) in bank0
  $08/$09 x-wall 0   $10/$11 x-wall ROOM   $0A/$0B z-wall 0   $12/$13 z-wall ROOM
Per column:
  $40,$41 = LC'' ; $42,$43 = LC''          (LDM via I0)
  $00..$07 = angle record                   (LDM via IY)
  Sx = LC'' - LSs - LDx    Sz = LC'' - LSc - LDz   (SBM, 16-bit)
  pick larger (ties x), EXP lookup via I0, store h, side via IZ.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm
import qsquare, logcast as LC

ROOT = qsquare.ROOT
HOOK = 0x7138
ANG, LCT, EXPB = 0x0000, 0x1300, 0x1500
KERNEL = 0x1800
OUT = 0x4100
K = 32
SW, MID, NA = LC.SW, LC.MID, LC.NA
_n = [0]
def L(s): _n[0] += 1; return f"{s}{_n[0]}"


def tables():
    LS, LD, LCv, EXP = LC.tables(K)
    smin = min(EXP)                                    # lowest reachable S
    assert max(EXP) - smin < 0x300 and max(EXP) == max(LCv)
    ang = bytearray()
    for jj in range(NA + SW - 1):
        j = jj % NA
        fx = 0 if j < NA//2 else 1
        fz = 0 if (j + NA//4) % NA < NA//2 else 1
        ang += bytes([LC.lsin(LS, j), 0, LC.lsin(LS, j + NA//4), 0, fx, fz, 0, 0])
    lct = bytearray()
    for i in range(SW):
        v = LCv[i] - smin + EXPB
        lct += bytes([v & 0xFF, v >> 8]) * 2
    exp = bytes(EXP[s] for s in range(smin, max(EXP) + 1))
    return LD, ang, lct, exp


def emit_cast(a, packed=False):
    """The per-column loop (pointers/LD regs set up by the caller)."""
    lp = L("loop")
    a.label(lp)
    a.ldm(0x40, 0x43, ireg=0, bank1=True)          # LC'' twice
    a.movrr(0x5C, 0x38); a.movrr0(0x1C, 0x78)      # save LC pointer
    a.ldm(0x00, 0x07, ireg=1, bank1=False)         # angle record
    a.subm(0x40, 0x00, 2); a.subm(0x42, 0x02, 2)   # - LS
    xn, xd = L("xn"), L("xd")
    a.an0(0x04, 1); a.jmp(xn, cc="NZ")
    a.subm(0x40, 0x10, 2); a.jmp(xd)
    a.label(xn); a.subm(0x40, 0x08, 2)
    a.label(xd)
    zn, zd = L("zn"), L("zd")
    a.an0(0x05, 1); a.jmp(zn, cc="NZ")
    a.subm(0x42, 0x12, 2); a.jmp(zd)
    a.label(zn); a.subm(0x42, 0x0A, 2)
    a.label(zd)
    # compare: D = Sx - Sz ; borrow -> z wins
    zw, st = L("zw"), L("st")
    a.movrr0(0x18, 0x42); a.movrr0(0x19, 0x43)
    a.subm(0x40, 0x18, 2); a.jmp(zw, cc="C")
    a.addm(0x40, 0x18, 2)                          # restore Sx
    a.movrr0(0x38, 0x40); a.movrr0(0x1E, 0x41); a.movrr(0x78, 0x1E)
    a.ld(0x5A, 0); a.jmp(st)
    a.label(zw)
    a.movrr0(0x38, 0x42); a.movrr(0x78, 0x19)
    a.ld(0x5A, 1)
    a.label(st)
    a.ldm(0x59, 0x59, ireg=0, bank1=True)          # h = EXP[S]
    if packed:
        nz = L("pk"); a.an(0x5A, 1); a.jmp(nz, cc="NZ", neg=True); a.xr(0x59, 0x40); a.label(nz)
        a.st_inc(0x59, 2)
    else:
        a.st_inc(0x59, 2); a.st_inc(0x5A, 2)
    a.movrr0(0x38, 0x5C); a.movrr(0x78, 0x1C)      # restore LC pointer
    a.sb(0x6F, 1); a.jmp(lp, cc="NZ")


def build(cx, cz, yaw):
    LD, ang, lct, exp = tables()
    a = Asm(KERNEL)
    a.pst("IE", 0)
    for reg, d in ((0x08, cx), (0x10, LC.ROOMU - cx), (0x0A, cz), (0x12, LC.ROOMU - cz)):
        v = LD[max(1, d)]; a.ld0(reg, v & 0xFF); a.ld0(reg + 1, v >> 8)
    a.ldw(0, LCT); a.ldw(1, ANG + 8*((yaw - MID) % NA)); a.ldw(2, OUT - 1)
    a.ld(0x6F, SW)
    a.label("A")
    emit_cast(a)
    a.label("B"); a.jmp("B")
    code = a.assemble()
    dst = os.path.join(ROOT, "out", "rom-logk"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    assert ANG + len(ang) <= LCT and LCT + len(lct) <= EXPB and EXPB + len(exp) <= 0x1800
    for addr, blob in ((KERNEL, code), (ANG, ang), (LCT, lct), (EXPB, exp)):
        rom1[addr:addr+len(blob)] = blob
    rom1[HOOK:HOOK+3] = bytes([0x70, KERNEL >> 8, KERNEL & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), len(ang) + len(lct) + len(exp)


def run(cx, cz, yaw):
    labels, dst, csize, dsize = build(cx, cz, yaw)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_RAM=f"{OUT:04X},{2*SW:X}")
    open("/tmp/claude-0/logk.txt", "w").write("wait 2500\npress AC\nwait 500\nwait 800\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/logk.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc, ram = None, []
    for line in out.splitlines():
        if line.startswith("BENCH "): cyc = int(line.split()[1])
        if line.startswith("RAM"): ram = [int(t, 16) for t in line.split()[1:]]
    cols = [(ram[2*i], ('x', 'z')[ram[2*i+1] & 1]) for i in range(SW)] if ram else []
    return cyc, cols, csize, dsize


if __name__ == "__main__":
    import random; random.seed(7)
    T = LC.tables(K); allok = True; cycs = []
    poses = [(6, 2.5, 15), (1.5, 1.5, 45), (8, 9, 200), (6, 6, 300), (0.3, 6, 250), (11.7, 11.7, 90)]
    poses += [(random.uniform(.3, 11.7), random.uniform(.3, 11.7), random.uniform(0, 360)) for _ in range(6)]
    for rx, rz, ryaw in poses:
        cx, cz, yaw = round(rx*LC.ROOMU/12), round(rz*LC.ROOMU/12), round(ryaw*NA/360) % NA
        cyc, cols, csize, dsize = run(cx, cz, yaw)
        ref = LC.frame(cx, cz, yaw, T)
        bad = [i for i in range(SW) if not cols or cols[i] != ref[i]]
        allok &= not bad; cycs.append(cyc)
        print(f"cam=({rx:5.2f},{rz:5.2f},{ryaw:5.1f}): {SW-len(bad)}/95 match   {cyc} cyc = {cyc/SW:.0f}/col")
        for i in bad[:3]: print(f"    col {i}: native {cols[i] if cols else None}  model {ref[i]}")
    print(f"\nkernel {csize} bytes, tables {dsize} bytes; all correct: {allok}; "
          f"cast {min(cycs)}..{max(cycs)} cyc/frame = {910000/max(cycs):.1f} fps")
