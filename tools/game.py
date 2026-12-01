#!/usr/bin/env python3
"""Walkable room: keys -> camera -> native per-frame setup -> cast -> draw, looped.

State (registers):
  P   bank1 $64,$65 = 8*((yaw-47) mod 512): the angle-record pointer itself,
                      so turning is a 16-bit add of +-8*TURN masked to 12 bits
  cx  bank0 $14, cz bank0 $15  (room units 0..256, kept in [LO, HI])
Move vector for yaw lives in the spare bytes 6,7 of the record at P
(record j carries the move for angle j+47), so no extra table.
Wall logs per frame: LD[d] from split lo/hi pages (LDLO/LDHI) for
d = cx, 256-cx, cz, 256-cz.
Keys (KO3): left $08, right $10, up $20 (forward), down $40 (back).
"""
import math, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD
import logkernel as K, logcast as LC, drawkernel as D

LDLO, LDHI = 0x2800, 0x2900
TURN, SPEED, LO, HI = 6, 4, 8, 248
CX0, CZ0, YAW0 = 128, 64, 0
SW, MID, NA = K.SW, K.MID, K.NA


def move(j):
    return round(SPEED*math.sin(j*LC.STEP)), round(SPEED*math.cos(j*LC.STEP))


def tables():
    LD, ang, lct, exp = K.tables()
    ang = bytearray(ang)
    for r in range(len(ang)//8):
        dx, dz = move((r + MID) % NA)
        ang[8*r + 6], ang[8*r + 7] = dx & 0xFF, dz & 0xFF
    ldlo = bytes(LD[max(1, d)] & 0xFF for d in range(256))
    ldhi = bytes(LD[max(1, d)] >> 8 for d in range(256))
    return ang, lct, exp, ldlo, ldhi


def step(st, keys):                     # Python model of the per-frame update
    cx, cz, yaw = st
    if "LEFT" in keys: yaw = (yaw - TURN) % NA
    if "RIGHT" in keys: yaw = (yaw + TURN) % NA
    dx, dz = move(yaw)
    for k, sgn in (("UP", 1), ("DOWN", -1)):
        if k in keys:
            nx, nz = (cx + sgn*dx) & 0xFF, (cz + sgn*dz) & 0xFF
            if LO <= nx <= HI: cx = nx
            if LO <= nz <= HI: cz = nz
    return cx, cz, yaw


def emit_axis(a, reg, sgn):             # bank0 reg += sgn*mv (mv in bank0 $06/$07 chosen by caller)
    pass


def emit_moveaxis(a, pos, mv, sgn):
    rej = K.L("rj")
    a.movrr(0x58, pos)
    (a.addrr if sgn > 0 else a.subrr)(0x58, mv)
    a.movrr0(0x16, 0x58)                       # candidate
    a.sb(0x58, LO); a.jmp(rej, cc="C")
    a.sb(0x58, HI - LO + 1); a.jmp(rej, cc="C", neg=True)
    a.movrr(0x57, 0x16); a.movrr0(pos, 0x57)   # accept
    a.label(rej)


def emit_ld(a, dreg):                   # bank0 dreg,dreg+1 = LD[$57]  ($57 bank1 = d)
    a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(dreg, dreg, ireg=0, bank1=False)
    a.movrr0(0x38, 0x57); a.ld(0x78, LDHI >> 8); a.ldm(dreg + 1, dreg + 1, ireg=0, bank1=False)


def build():
    ang, lct, exp, ldlo, ldhi = tables()
    a = Asm(K.KERNEL)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld(0x59, 0); a.ldw(2, K.OUT + SW - 1); a.st_inc(0x59, 2)
    p0 = 8*((YAW0 - MID) % NA)
    a.ld(0x64, p0 & 0xFF); a.ld(0x65, p0 >> 8)
    a.ld0(0x14, CX0); a.ld0(0x15, CZ0)
    a.ld0(0x0C, 8*TURN); a.ld0(0x0D, 0)
    a.label("frame")
    a.label("A")
    # --- input ---
    a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x17, 0x45)   # keys -> bank0 $17
    nl, nr = K.L("nl"), K.L("nr")
    a.movrr(0x45, 0x17); a.an(0x45, 0x08); a.jmp(nl, cc="NZ", neg=True)
    a.subm(0x64, 0x0C, 2); a.an(0x65, 0x0F)
    a.label(nl)
    a.movrr(0x45, 0x17); a.an(0x45, 0x10); a.jmp(nr, cc="NZ", neg=True)
    a.addm(0x64, 0x0C, 2); a.an(0x65, 0x0F)
    a.label(nr)
    # record at P -> $00..$07 (bytes 6,7 = move)
    a.movrr0(0x38, 0x64); a.movrr0(0x1D, 0x65); a.movrr(0x78, 0x1D)
    a.ldm(0x00, 0x07, ireg=0, bank1=False)
    for bit, sgn in ((0x20, 1), (0x40, -1)):
        nm = K.L("nm")
        a.movrr(0x45, 0x17); a.an(0x45, bit); a.jmp(nm, cc="NZ", neg=True)
        emit_moveaxis(a, 0x14, 0x06, sgn); emit_moveaxis(a, 0x15, 0x07, sgn)
        a.label(nm)
    # --- per-frame setup: wall logs + pointers ---
    a.movrr(0x57, 0x14); emit_ld(a, 0x08)
    a.ld(0x57, 0); a.subrr(0x57, 0x14); emit_ld(a, 0x10)
    a.movrr(0x57, 0x15); emit_ld(a, 0x0A)
    a.ld(0x57, 0); a.subrr(0x57, 0x15); emit_ld(a, 0x12)
    a.ldw(0, K.LCT)
    a.movrr0(0x39, 0x64); a.movrr0(0x1D, 0x65); a.movrr(0x79, 0x1D)   # IY = P
    a.ldw(2, K.OUT - 1); a.ld(0x6F, SW)
    a.label("C")
    K.emit_cast(a, packed=True)
    D.emit_draw(a)
    a.label("B")
    a.jmp("frame")
    code = a.assemble()
    assert K.KERNEL + len(code) <= D.COLT
    dst = os.path.join(K.ROOT, "out", "rom-game"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(K.ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(K.ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for addr, blob in ((K.KERNEL, code), (K.ANG, ang), (K.LCT, lct), (K.EXPB, exp),
                       (D.COLT, D.coltable()), (LDLO, ldlo), (LDHI, ldhi)):
        rom1[addr:addr+len(blob)] = blob
    rom1[K.HOOK:K.HOOK+3] = bytes([0x70, K.KERNEL >> 8, K.KERNEL & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code)


def run(script, shot):
    labels, dst, csize = build()
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_REGS="14,15,64,65")
    open("/tmp/claude-0/game.txt", "w").write("wait 2500\npress AC\nwait 300\n" + script +
                                               f"\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(K.ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/game.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    rd = {}
    for l in out.splitlines():
        if l.startswith("REGS "):
            for t in l.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, rd, csize, out


if __name__ == "__main__":
    T = LC.tables(K.K)
    seqs = [("idle", ""),
            ("turn right", "hold 1500\npress RIGHT\nwait 200"),
            ("walk forward", "hold 1500\npress UP\nwait 200"),
            ("turn left + walk", "hold 1000\npress LEFT\nwait 100\nhold 2500\npress UP\nwait 200"),
            ("back into wall", "hold 6000\npress DOWN\nwait 200")]
    for name, sc in seqs:
        shot = f"/tmp/claude-0/game_{name.replace(' ', '_').replace('+', '')}.pgm"
        cyc, rd, csize, out = run(sc, shot)
        cx, cz = rd.get(0x14), rd.get(0x15)
        P = rd.get(0x64, 0) | (rd.get(0x65, 0) << 8)
        yaw = (P//8 + MID) % NA
        got = D.read_pgm(shot); want = D.ref_image(LC.frame(cx, cz, yaw, T))
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(95))
        print(f"{name:18s}: cam cx={cx} cz={cz} yaw={yaw:3d} ({yaw*360/NA:5.1f} deg)  "
              f"screen vs model at that pose: {diff} px diff   frame {cyc} cyc = {910000/cyc:.1f} fps")
    print(f"code {csize} bytes")
