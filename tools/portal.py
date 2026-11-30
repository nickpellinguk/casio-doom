#!/usr/bin/env python3
"""Native portals: the walkable room plus two linked elliptical portals.

Mirrors portalmodel.py exactly. Memory (rom1):
  $0000 ANG: 4 bytes per angle [LS sin, LS cos, fx, fz], 512 angles, the cast
        wraps the pointer itself (no copies); walking steps come from EXPL
  $1300 LCT   $13C0 BANDS   $1400 EXP zero prefix   $1500 EXP   (data region)
  $1800 main code (band-loop drawer)   $2000 COLT (+$80 WIN, +$C0 NOUT per band)
  $2800 LD (high byte is always 0 for the distances used)   $2A00 portal A
  $2C00 G   $2D00 LE lo / $2D80 LE hi   $2E00..$2FFF EXPL ($2F00 + L)
  $3900 portal B (shares A's tail) + one shared compositor
RAM: $4100 hs per column (bit7 = portal), $4200 window height, $4300 far hs.
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD, DAT
import logkernel as Kn, logcast as LC, drawkernel as D, game as Gm, portalmodel as PM

KERNEL, COLT, LDLO, LDHI = 0x1800, 0x2000, 0x2800, 0x2900
LCT, GT, LET, EXPL0 = 0x1300, 0x2C00, 0x2D00, 0x2F00
SUBA = 0x2A00
EXPB, ANG = Kn.EXPB, Kn.ANG
BANDS = 0x13C0
ATAN = 0x0800          # angle steps from log tan: address $0900 + L
OUT2, OUT3, OUTM = 0x4280, 0x4380, 0x4480
SUB = 0x3900
OUT = 0x4100
SW, MID, NA = 95, 47, 512
L = Kn.L


def tables():
    T = PM.tables()
    _, _, exp, ldlo, _ = Gm.tables()
    ang = bytearray()
    for j in range(NA):                                   # 4 bytes/angle, no wrap copies
        lsS, lsC, fx, fz = PM.rec(T, j)
        ang += bytes([lsS, lsC, fx, fz])
    assert all(v < 256 for v in T["LD"][1:249])           # LD high byte is 0 for d <= 248
    smin = T["smin"]
    lct = bytearray()
    for i in range(SW):
        v = T["LC"][i] - smin + EXPB
        lct += bytes([v & 0xFF, v >> 8])
    colt = bytearray(D.coltable())
    for b in range(8):
        for hw in range(64):
            wt, wb = 32 - (hw + 1)//2, 32 + hw//2
            win = nout = 0
            for w in range(8):
                y = b*8 + w; bit = (0x8 >> (w % 4)) << (4*(w // 4))
                if wt + 1 <= y < wb - 1: win |= bit
                if not (wt <= y < wb): nout |= bit
            colt[b*256 + 0x80 + hw] = win; colt[b*256 + 0xC0 + hw] = nout
    G = bytes(T["G"])
    le = bytearray(256)
    for u, v in enumerate(T["LE"]):
        le[u] = v & 0xFF; le[0x80 + u] = (v >> 8) & 0xFF
    expl = bytes(T["EXPL"][l] for l in range(-256, 256))
    import math
    atan = bytes(min(128, round(math.atan(2**(l/PM.K))/LC.STEP)) for l in range(-256, 256))
    bands = bytearray(64)
    for hw in range(64):
        wt, wb = 32 - (hw + 1)//2, 32 + hw//2
        for b in range(8):
            if any(wt <= y < wb for y in range(8*b, 8*b + 8)): bands[hw] |= 1 << b
    return T, dict(ang=ang, exp=exp, ldlo=ldlo, lct=lct, colt=colt, G=G, le=le, expl=expl, bands=bands, atan=atan)


# ---------------- portal handler (CAL'd from the cast loop) ----------------
def mv00(a, dst, src): a.movrr(0x57, src); a.movrr0(dst, 0x57)


def emit_portal(a, which, LD256, tail=None):
    """which 'A' (hit z=256 wall, S1 in $42,$43) or 'B' (hit x=0 wall, S1 in $40,$41)."""
    miss = L("pm")
    S1 = 0x42 if which == 'A' else 0x40
    a.label("port" + which)
    mv00(a, 0x1A, 0x00); a.ld0(0x1B, 0)                    # $1A,$1B = lsS,0
    # L = LD_wall + LS_a - LS_b  -> bank1 $52,$53
    if which == 'A':
        a.movrr(0x52, 0x12); a.movrr(0x53, 0x13); a.addm(0x52, 0x02, 2); a.subm(0x52, 0x1A, 2)
    else:
        a.movrr(0x52, 0x08); a.movrr(0x53, 0x09); a.addm(0x52, 0x1A, 2); a.subm(0x52, 0x02, 2)
    # off = L >= 256 ? 255 : EXPL[L]   -> bank1 $56
    big, got = L("big"), L("got")
    a.movrr0(0x1E, 0x53)
    a.movrr(0x56, 0x1E); a.an(0x56, 0x80); a.jmp("tbl" + which, cc="NZ")
    a.movrr(0x56, 0x1E); a.an(0x56, 0xFF); a.jmp(big, cc="NZ")
    a.label("tbl" + which)
    a.movrr0(0x38, 0x52); a.ld(0x78, EXPL0 >> 8); a.addrr(0x78, 0x1E)
    a.ldm(0x56, 0x56, ireg=0, bank1=True); a.jmp(got)
    a.label(big); a.ld(0x56, 255)
    a.label(got)
    # hpos = c +- off (8-bit, out of range = miss); u = hpos - PLO in [0, 2RA)
    c, f = (0x14, 0x04) if which == 'A' else (0x15, 0x05)
    neg, hp = L("hn"), L("hp")
    a.movrr0(0x1D, 0x56); a.movrr(0x55, c)
    a.movrr(0x57, f); a.an(0x57, 1); a.jmp(neg, cc="NZ")
    a.addrr(0x55, 0x1D); a.jmp(miss, cc="C"); a.jmp(hp)
    a.label(neg)
    a.subrr(0x55, 0x1D); a.jmp(miss, cc="C")
    a.label(hp)
    a.movrr0(0x1F, 0x55)                                     # hpos
    a.sb(0x55, PM.PLO); a.jmp(miss, cc="C")
    a.movrr0(0x1D, 0x55)                                     # u
    a.sb(0x55, 2*PM.RA); a.jmp(miss, cc="C", neg=True)
    # window height hw = EXP[S1 + LE[u]]  -> $5B
    le = 0x22 if which == 'A' else 0x20
    a.movrr(0x57, 0x1D); a.movrr0(0x38, 0x57); a.ld(0x78, LET >> 8)
    a.ldm(le, le, ireg=0, bank1=False)
    a.movrr(0x57, 0x1D); a.xr(0x57, 0x80); a.movrr0(0x38, 0x57)
    a.ldm(le + 1, le + 1, ireg=0, bank1=False)
    a.addm(S1, le, 2)
    a.movrr0(0x38, S1); a.movrr0(0x1E, S1 + 1); a.movrr(0x78, 0x1E)
    a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
    # record for the exit angle: IY - 8 +- 1024, wrapped into the table
    const = (0x0200 - 4) if which == 'A' else (0x10000 - 0x0200 - 4)
    a.movrr(0x4C, 0x39); a.movrr0(0x1E, 0x79); a.movrr(0x4D, 0x1E)
    a.ld0(0x24, const & 0xFF); a.ld0(0x25, const >> 8); a.addm(0x4C, 0x24, 2)
    a.an(0x4D, 0x07)                                         # wrap mod 2 KB
    a.movrr0(0x38, 0x4C); a.movrr0(0x1E, 0x4D); a.movrr(0x78, 0x1E)
    a.ld0(0x21, 0); a.ld0(0x23, 0)
    a.ldm(0x20, 0x20, ireg=0, bank1=False); a.ldm(0x22, 0x22, ireg=0, bank1=False)
    a.ldm(0x24, 0x25, ireg=0, bank1=False)                  # lsS2,0,lsC2,0,fx2,fz2
    # L1 = log of the distance to the portal -> bank0 $30,$31
    if which == 'A':
        a.movrr(0x4A, 0x12); a.movrr(0x4B, 0x13); a.addm(0x4A, 0x02, 2)
    else:
        a.movrr(0x4A, 0x08); a.movrr(0x4B, 0x09); a.addm(0x4A, 0x1A, 2)
    a.movrr0(0x30, 0x4A); a.movrr0(0x31, 0x4B)
    # legs: legx in $48,$49 ; legz in $4A,$4B
    def ld_var(dst, fsel):                                  # dst pair = LD[hpos or 256-hpos]
        n2, d2 = L("vn"), L("vd")
        a.movrr(0x57, fsel); a.an(0x57, 1); a.jmp(n2, cc="NZ")
        a.movrr(0x57, 0x1F); a.jmp(d2)
        a.label(n2); a.ld(0x57, 0); a.subrr(0x57, 0x1F)
        a.label(d2)
        a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(dst, dst, ireg=0, bank1=True)
        a.ld(dst + 1, 0)
    if which == 'A':
        a.ld(0x48, LD256 & 0xFF); a.ld(0x49, LD256 >> 8)
        ld_var(0x4A, 0x25)
    else:
        a.ld(0x4A, LD256 & 0xFF); a.ld(0x4B, LD256 >> 8)
        ld_var(0x48, 0x24)
    a.addm(0x48, 0x20, 2); a.addm(0x4A, 0x22, 2)
    if tail is not None:                                     # B shares A's tail
        a.jmp(tail); a.label(miss); a.rtn(); return
    a.label("tail")
    # L2 = min (ties x) -> bank0 $2A,$2B ; side2 bits -> bank0 $2E
    zs, sd = L("zs"), L("sd")
    a.movrr0(0x2A, 0x48); a.movrr0(0x2B, 0x49)
    a.subm(0x4A, 0x2A, 2); a.jmp(zs, cc="C")
    a.ld0(0x2E, 0x00); a.jmp(sd)
    a.label(zs)
    a.addm(0x4A, 0x2A, 2); a.movrr0(0x2A, 0x4A); a.movrr0(0x2B, 0x4B); a.ld0(0x2E, 0x40)
    a.label(sd)
    # d = L1 - L2
    a.movrr(0x4A, 0x30); a.movrr(0x4B, 0x31)
    ng, cm = L("ng"), L("cm")
    a.subm(0x4A, 0x2A, 2); a.jmp(ng, cc="C")
    a.movrr0(0x34, 0x4A); a.movrr0(0x35, 0x4B)              # d >= 0: max = L1
    a.addm(0x4A, 0x2A, 2); a.movrr0(0x2A, 0x4A); a.movrr0(0x2B, 0x4B)
    a.movrr(0x4A, 0x34); a.movrr(0x4B, 0x35); a.jmp(cm)
    a.label(ng)                                              # d < 0: |d| = -d, max = L2
    a.inv(0x4A); a.inv(0x4B); a.ld0(0x32, 1); a.ld0(0x33, 0); a.addm(0x4A, 0x32, 2)
    a.label(cm)
    # G[|d|] (0 if |d| >= 256);  Lt = max + G  -> $4A,$4B
    g0, gd = L("g0"), L("gd")
    a.an(0x4B, 0xFF); a.jmp(g0, cc="NZ")
    a.movrr0(0x38, 0x4A); a.ld(0x78, GT >> 8); a.ldm(0x4A, 0x4A, ireg=0, bank1=True); a.jmp(gd)
    a.label(g0); a.ld(0x4A, 0)
    a.label(gd)
    a.ld(0x4B, 0); a.addm(0x4A, 0x2A, 2)
    # S2 = LC'' - Lt ; h2 = EXP[S2] | side2
    a.movrr(0x4E, 0x36); a.movrr(0x4F, 0x37)
    a.movrr0(0x26, 0x4A); a.movrr0(0x27, 0x4B); a.subm(0x4E, 0x26, 2)
    a.movrr0(0x38, 0x4E); a.movrr0(0x1E, 0x4F); a.movrr(0x78, 0x1E)
    a.ldm(0x4C, 0x4C, ireg=0, bank1=True); a.xorrr(0x4C, 0x2E)
    # store hw, far hs, band mask at $4280/$4380/$4480 + x  (I0 pre-increment)
    a.movrr(0x57, 0x2F); a.sb(0x57, 0x81)
    a.movrr0(0x38, 0x57); a.ld(0x78, OUT2 >> 8); a.st_inc(0x5B, 0)
    a.movrr0(0x38, 0x57); a.ld(0x78, OUT3 >> 8); a.st_inc(0x4C, 0)
    a.xr(0x5B, BANDS & 0xFF); a.movrr0(0x38, 0x5B); a.ld(0x78, BANDS >> 8); a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
    a.movrr0(0x38, 0x57); a.ld(0x78, OUTM >> 8); a.st_inc(0x5B, 0)
    a.ld(0x5E, 1)                                            # group has a portal
    a.xr(0x59, 0x80)                                         # flag the column
    a.label(miss)
    a.rtn()


# ---------------- cast loop with portal hooks ----------------
def emit_cast(a, sub):
    lp = L("loop"); a.label(lp)
    a.ldm(0x40, 0x41, ireg=0, bank1=True)
    a.movrr0(0x36, 0x40); a.movrr0(0x37, 0x41)              # LC'' (also kept for the far leg)
    a.movrr(0x42, 0x36); a.movrr(0x43, 0x37)
    a.movrr(0x5C, 0x38); a.movrr0(0x1C, 0x78)
    a.ldm(0x00, 0x00, ireg=1, bank1=False); a.ldm(0x02, 0x02, ireg=1, bank1=False)
    a.ldm(0x04, 0x05, ireg=1, bank1=False)
    nwr = L("nwr")
    a.movrr0(0x1E, 0x79); a.movrr(0x57, 0x1E); a.an(0x57, 0x08); a.jmp(nwr, cc="NZ", neg=True)
    a.ld(0x79, 0)                                            # wrapped past angle 511
    a.label(nwr)
    a.subm(0x40, 0x00, 2); a.subm(0x42, 0x02, 2)
    xn, xd = L("xn"), L("xd")
    a.an0(0x04, 1); a.jmp(xn, cc="NZ"); a.subm(0x40, 0x10, 2); a.jmp(xd)
    a.label(xn); a.subm(0x40, 0x08, 2)
    a.label(xd)
    zn, zd = L("zn"), L("zd")
    a.an0(0x05, 1); a.jmp(zn, cc="NZ"); a.subm(0x42, 0x12, 2); a.jmp(zd)
    a.label(zn); a.subm(0x42, 0x0A, 2)
    a.label(zd)
    zw, st = L("zw"), L("st")
    a.movrr0(0x18, 0x42); a.movrr0(0x19, 0x43)
    a.subm(0x40, 0x18, 2); a.jmp(zw, cc="C")
    a.addm(0x40, 0x18, 2)
    a.movrr0(0x38, 0x40); a.movrr0(0x1E, 0x41); a.movrr(0x78, 0x1E)
    a.ldm(0x59, 0x59, ireg=0, bank1=True)
    nb = L("nb")
    a.movrr(0x57, 0x2F); a.subrr(0x57, 0x28); a.subrr(0x57, 0x29); a.jmp(nb, cc="C", neg=True)
    a.movrr(0x57, 0x04); a.an(0x57, 1); a.jmp(nb, cc="NZ", neg=True); a.cal(sub["portB"])
    a.label(nb); a.jmp(st)
    a.label(zw)
    a.movrr0(0x38, 0x42); a.movrr(0x78, 0x19)
    a.ldm(0x59, 0x59, ireg=0, bank1=True)
    na = L("na")
    a.movrr(0x57, 0x2F); a.subrr(0x57, 0x0E); a.subrr(0x57, 0x0F); a.jmp(na, cc="C", neg=True)
    a.movrr(0x57, 0x05); a.an(0x57, 1); a.jmp(na, cc="NZ"); a.cal(sub["portA"])
    a.label(na)
    a.xr(0x59, 0x40)
    a.label(st)
    a.st_inc(0x59, 2)
    nf = L("nf")
    a.sb(0x6E, 1); a.jmp(nf, cc="NZ"); a.st_inc(0x5E, 2); a.ld(0x5E, 0); a.ld(0x6E, 8)
    a.label(nf)
    a.ad(0x2F, 1)
    a.movrr0(0x38, 0x5C); a.movrr(0x78, 0x1C)
    a.sb(0x6F, 1); a.jmp(lp, cc="NZ")
    a.ld(0x59, 0); a.st_inc(0x59, 2); a.st_inc(0x5E, 2)     # pad column 95 + last flag


# ---------------- drawer with portal compositing ----------------
def emit_draw(a, sub):
    """One band loop (8 bands). Groups of 8 columns: LDM 8 hs + group flag.
    Plain groups take 2 instructions per byte; portal groups test each byte."""
    a.ld0(0x1F, COLT >> 8); a.ld(0x5C, 1)                    # page, band bit (bank1)
    D.gfx_cmd(a, 0)
    bl, nb4 = L("bl"), L("nb4")
    a.label(bl)
    a.movrr(0x57, 0x1F); a.an(0x57, 0x07); a.xr(0x57, 0x04); a.jmp(nb4, cc="NZ")
    D.gfx_cmd(a, 1)                                           # band 4: switch LCD bank
    a.label(nb4)
    a.ldw(1, OUT); a.movrr(0x78, 0x1F); a.movrr0(0x2D, 0x5C)
    a.ld0(0x16, 0x80); a.ld(0x47, 12)
    lp, slow, send = L("dr"), L("ds"), L("dx")
    a.label(lp)
    a.ldm(0x50, 0x57, ireg=1, bank1=True); a.ldm(0x58, 0x58, ireg=1, bank1=True)
    a.an(0x58, 0xFF); a.jmp(slow, cc="NZ")
    for k in range(8):
        a.movrr0(0x38, 0x50 + k); a.ldm(0x48 + k, 0x48 + k, ireg=0, bank1=True)
    a.jmp(send)
    a.label(slow)
    for k in range(8):
        a.movrr0(0x38, 0x50 + k); a.ldm(0x48 + k, 0x48 + k, ireg=0, bank1=True)
        sk = L("sk")
        a.an(0x50 + k, 0x80); a.jmp(sk, cc="NZ", neg=True)
        a.ld0(0x2C, k); a.cal(sub["pd"]); a.movrr(0x48 + k, 0x1A)
        a.label(sk)
    a.label(send)
    a.stlem(0x48, 0x4F, DAT)
    a.ad(0x16, 8)
    a.sb(0x47, 1); a.jmp(lp, cc="NZ")
    a.ad(0x1F, 1); a.clc(); a.rou(0x5C); a.jmp(bl, cc="C", neg=True)


def emit_pdraw(a):
    """Shared compositor: result -> bank0 $1A. hs+1 in $38, slot k in bank0 $2C.
    (near & NOUT) | (far & WIN) | rim; bands the window misses keep near."""
    r = 0x5A
    a.label("pd")
    a.movrr(0x40, 0x38); a.sb(0x40, 1); a.an(0x40, 0x7F)          # near hs
    a.movrr(0x41, 0x16); a.addrr(0x41, 0x2C)                        # $80 + x
    a.movrr0(0x38, 0x41); a.ld(0x78, OUTM >> 8); a.ldm(0x42, 0x42, ireg=0, bank1=True)
    a.andrr(0x42, 0x2D); a.jmp("po", cc="NZ", neg=True)
    a.movrr0(0x38, 0x41); a.ld(0x78, OUT2 >> 8); a.ldm(0x43, 0x43, ireg=0, bank1=True)   # hw
    a.movrr0(0x38, 0x41); a.ld(0x78, OUT3 >> 8); a.ldm(0x44, 0x44, ireg=0, bank1=True)   # far hs
    a.movrr(0x78, 0x1F)
    a.movrr0(0x38, 0x40); a.ldm(r, r, ireg=0, bank1=True)              # near
    a.movrr0(0x38, 0x44); a.ldm(0x46, 0x46, ireg=0, bank1=True)        # far
    a.xr(0x43, 0x80); a.movrr0(0x38, 0x43); a.ldm(0x45, 0x45, ireg=0, bank1=True)   # WIN
    a.xr(0x43, 0x40); a.movrr0(0x38, 0x43); a.ldm(0x44, 0x44, ireg=0, bank1=True)   # NOUT
    a.movrr0(0x1A, 0x44); a.movrr0(0x1B, 0x45)
    a.andrr(r, 0x1A); a.andrr(0x46, 0x1B)
    a.orrr(0x44, 0x1B); a.inv(0x44)
    a.movrr0(0x1A, 0x46); a.orrr(r, 0x1A)
    a.movrr0(0x1A, 0x44); a.orrr(r, 0x1A)
    a.movrr0(0x1A, r); a.movrr(0x78, 0x1F)
    a.rtn()
    a.label("po")
    a.movrr(0x78, 0x1F); a.movrr0(0x38, 0x40); a.ldm(r, r, ireg=0, bank1=True)
    a.movrr0(0x1A, r)
    a.rtn()


MARGIN = 2


def emit_windows(a):
    """Per frame: screen-column window [s, s+w) (8-bit, conservative) per portal.
    Edge angle = +-atan(|edge - c| / wall distance) from the log tables."""
    # j0 = P >> 2 (low byte) -> bank0 $2B
    a.movrr0(0x26, 0x64); a.movrr0(0x27, 0x65); a.movrr(0x4E, 0x26); a.movrr(0x4F, 0x27)
    for _ in range(2):
        a.clc(); a.rod(0x4F); a.rod(0x4E)
    a.movrr0(0x2B, 0x4E)
    def edge(e, c, ldref, pair, base, out):
        ng, mg = L("eg"), L("em")
        a.ld0(0x2E, 0)
        a.ld(0x55, e); a.subrr(0x55, c); a.jmp(mg, cc="C", neg=True)
        a.movrr(0x55, c); a.sb(0x55, e); a.ld0(0x2E, 1)       # edge before camera: negative
        a.label(mg)
        a.movrr0(0x38, 0x55); a.ld(0x78, LDLO >> 8); a.ldm(pair, pair, ireg=0, bank1=True)
        a.ld(pair + 1, 0); a.subm(pair, ldref, 2)             # L = LD|d| - LD(wall)
        a.movrr0(0x38, pair); a.movrr0(0x1E, pair + 1); a.ld(0x78, (ATAN >> 8) + 1); a.addrr(0x78, 0x1E)
        a.ldm(0x56, 0x56, ireg=0, bank1=True)
        a.movrr(0x57, 0x2E); a.an(0x57, 1); a.jmp(ng, cc="NZ", neg=True)
        a.movrr0(0x1E, 0x56); a.ld(0x56, 0); a.subrr(0x56, 0x1E)
        a.label(ng)
        if base: a.xr(0x56, base)
        a.movrr0(out, 0x56)
    for lo_e, hi_e, c, ldref, pair, base, s_, w_ in ((PM.PLO, PM.PLO + 2*PM.RA, 0x14, 0x12, 0x4A, 0, 0x0E, 0x0F),
                                                      (PM.PLO, PM.PLO + 2*PM.RA, 0x15, 0x08, 0x48, 0x80, 0x28, 0x29)):
        edge(lo_e, c, ldref, pair, base, 0x2A); edge(hi_e, c, ldref, pair, base, 0x2C)
        a.movrr(0x57, 0x2A); a.subrr(0x57, 0x2B); a.sb(0x57, MARGIN); a.movrr0(s_, 0x57)
        a.movrr(0x57, 0x2C); a.subrr(0x57, 0x2A); a.sb(0x57, (256 - 2*MARGIN) & 0xFF); a.movrr0(w_, 0x57)


def build(cx0=Gm.CX0, cz0=Gm.CZ0, yaw0=Gm.YAW0):
    T, tb = tables()
    sa = Asm(SUBA); emit_portal(sa, 'A', T["LD"][256]); suba_code = sa.assemble()
    s = Asm(SUB); emit_portal(s, 'B', T["LD"][256], tail=sa.labels["tail"])
    emit_pdraw(s)
    sub_code = s.assemble(); sub = dict(s.labels, **sa.labels)
    assert SUBA + len(suba_code) <= 0x2C00
    a = Asm(KERNEL)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    p0 = 4*((yaw0 - MID) % NA)
    a.ld(0x64, p0 & 0xFF); a.ld(0x65, p0 >> 8)
    a.ld0(0x14, cx0); a.ld0(0x15, cz0)
    a.ld0(0x0C, 4*Gm.TURN); a.ld0(0x0D, 0)
    a.label("frame"); a.label("A")
    a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x17, 0x45)
    nl, nr = L("nl"), L("nr")
    a.movrr(0x45, 0x17); a.an(0x45, 0x08); a.jmp(nl, cc="NZ", neg=True)
    a.subm(0x64, 0x0C, 2); a.an(0x65, 0x07)
    a.label(nl)
    a.movrr(0x45, 0x17); a.an(0x45, 0x10); a.jmp(nr, cc="NZ", neg=True)
    a.addm(0x64, 0x0C, 2); a.an(0x65, 0x07)
    a.label(nr)
    # record for the facing angle (P + 4*47), move = +-EXPL[64 - LS]
    a.movrr0(0x24, 0x64); a.movrr0(0x25, 0x65); a.ld(0x4C, 4*MID); a.ld(0x4D, 0)
    a.addm(0x4C, 0x24, 2); a.an(0x4D, 0x07)
    a.movrr0(0x38, 0x4C); a.movrr0(0x1E, 0x4D); a.movrr(0x78, 0x1E)
    a.ldm(0x00, 0x03, ireg=0, bank1=False)                   # lsS, lsC, fx, fz
    for ls, fl, out in ((0x00, 0x02, 0x06), (0x01, 0x03, 0x07)):
        hp, ps = L("mh"), L("mp")
        a.ld(0x57, 0x40); a.subrr(0x57, ls); a.ld(0x78, EXPL0 >> 8)
        a.jmp(hp, cc="C", neg=True); a.ld(0x78, (EXPL0 >> 8) - 1)
        a.label(hp)
        a.movrr0(0x38, 0x57); a.ldm(0x56, 0x56, ireg=0, bank1=True)
        a.movrr(0x55, fl); a.an(0x55, 1); a.jmp(ps, cc="NZ", neg=True)
        a.ld(0x55, 0); a.movrr0(0x1E, 0x56); a.subrr(0x55, 0x1E); a.movrr0(0x1E, 0x55); a.movrr(0x56, 0x1E)
        a.label(ps)
        a.movrr0(out, 0x56)
    for bit, sgn in ((0x20, 1), (0x40, -1)):
        nm = L("nm")
        a.movrr(0x45, 0x17); a.an(0x45, bit); a.jmp(nm, cc="NZ", neg=True)
        Gm.emit_moveaxis(a, 0x14, 0x06, sgn); Gm.emit_moveaxis(a, 0x15, 0x07, sgn)
        a.label(nm)
    def emit_ld(dreg):
        a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(dreg, dreg, ireg=0, bank1=False)
        a.ld0(dreg + 1, 0)
    a.movrr(0x57, 0x14); emit_ld(0x08)
    a.ld(0x57, 0); a.subrr(0x57, 0x14); emit_ld(0x10)
    a.movrr(0x57, 0x15); emit_ld(0x0A)
    a.ld(0x57, 0); a.subrr(0x57, 0x15); emit_ld(0x12)
    a.ld0(0x01, 0); a.ld0(0x03, 0)
    emit_windows(a)
    a.ldw(0, LCT)
    a.movrr0(0x39, 0x64); a.movrr0(0x1D, 0x65); a.movrr(0x79, 0x1D)
    a.ldw(2, OUT - 1); a.ld(0x6F, SW); a.ld(0x6E, 8); a.ld(0x5E, 0); a.ld0(0x2F, 0)
    a.label("C")
    emit_cast(a, sub)
    a.label("Dr")
    emit_draw(a, sub)
    a.label("B")
    a.jmp("frame")
    code = a.assemble()
    assert KERNEL + len(code) <= COLT, len(code)
    assert SUB + len(sub_code) <= 0x4000, len(sub_code)
    dst = os.path.join(Kn.ROOT, "out", "rom-portal"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(Kn.ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(Kn.ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    blobs = ((KERNEL, code), (SUB, sub_code), (SUBA, suba_code), (ANG, tb["ang"]), (EXPB - 0x100, bytes(0x100)),
             (EXPB, tb["exp"]), (COLT, tb["colt"]), (LDLO, tb["ldlo"]),
             (LCT, tb["lct"]), (GT, tb["G"]), (LET, tb["le"]), (EXPL0 - 0x100, tb["expl"]), (BANDS, tb["bands"]), (ATAN, tb["atan"]))
    used = []
    for addr, blob in blobs:
        for u0, u1 in used: assert addr + len(blob) <= u0 or addr >= u1, hex(addr)
        used.append((addr, addr + len(blob)))
        rom1[addr:addr+len(blob)] = blob
    rom1[Kn.HOOK:Kn.HOOK+3] = bytes([0x70, KERNEL >> 8, KERNEL & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), len(sub_code) + len(suba_code), T


def run(script, shot, pose=None):
    pose = pose or (Gm.CX0, Gm.CZ0, Gm.YAW0)
    labels, dst, cs, ss, T = build(*pose)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_REGS="14,15,64,65", BENCH_RAM=f"{OUT:04X},3E0")
    open("/tmp/claude-0/portal.txt", "w").write("wait 2500\npress AC\nwait 300\n" + script +
                                                f"\nwait 400\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(Kn.ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/portal.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    rd, ram = {}, []
    for l in out.splitlines():
        if l.startswith("REGS "):
            for t in l.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
        if l.startswith("RAM"): ram = [int(t, 16) for t in l.split()[1:]]
    return cyc, rd, ram, cs, ss, T


if __name__ == "__main__":
    poses = [(128, 64, 0), (200, 60, 470), (100, 150, 30), (60, 200, 420), (128, 128, 448), (200, 200, 400),
             (40, 128, 384), (128, 200, 10)]
    allok = True; shots = []
    for n, pose in enumerate(poses):
        shot = f"/tmp/claude-0/portal{n}.pgm"
        cyc, rd, ram, cs, ss, T = run("", shot, pose)
        cx, cz = rd[0x14], rd[0x15]; P = rd[0x64] | (rd[0x65] << 8); yaw = (P//4 + MID) % NA
        cols = PM.frame(cx, cz, yaw, T)
        bad = 0
        for x, (h1, s1, por) in enumerate(cols):
            hs = ram[9*(x//8) + x % 8]; want = h1 | (0x40 if s1 == 'z' else 0) | (0x80 if por else 0)
            if hs != want: bad += 1; continue
            if por:
                hw, h2, s2 = por
                if ram[0x180 + x] != hw or ram[0x280 + x] != (h2 | (0x40 if s2 == 'z' else 0)): bad += 1
        got = D.read_pgm(shot); want = PM.image(cols)
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(95))
        allok &= bad == 0 and diff == 0; shots.append(shot)
        npor = sum(c[2] is not None for c in cols)
        print(f"pose {pose}: {npor:2d} portal cols, column data mismatches {bad}, pixel diffs {diff}, "
              f"frame {cyc} cyc = {910000/cyc:.1f} fps")
    from PIL import Image
    sheet = Image.new("L", (96*3*4 + 24, 64*3*2 + 8), 255)
    for n, sh in enumerate(shots):
        sheet.paste(Image.open(sh).convert("L").resize((288, 192)), ((n % 4)*296, (n // 4)*200))
    sheet.save(os.path.join(Kn.ROOT, "docs", "portal_frames.png"))
    print(f"main {cs} bytes + portal routines {ss} bytes; all exact: {allok}")
