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
import extrom as X, logkernel as Kn, logcast as LC, drawkernel as D, game as Gm, portalmodel as PM

KERNEL, COLT, LDLO, LDHI = 0x1800, 0x2000, 0x2800, 0x2900
LCT, GT, LET, EXPL0 = 0x1300, 0x2C00, 0x2D00, 0x2F00
SUBA = 0x2A00
EXPB, ANG = Kn.EXPB, Kn.ANG
BANDS = 0x13C0
ATAN = 0x0800
SPRB = 0x0A00          # avatar sprites: 16 bytes per column [ink, ~mask] x 8 bands
SZT = 0x3400           # per height h: sprite ptr lo (+0), hi (+$40), width (+$80)          # angle steps from log tan: address $0900 + L
OUT2, OUT3, OUTM = 0x4280, 0x4380, 0x4480
AVL, AVH, PFLAG = 0x4580, 0x4680, 0x4780   # PFLAG: nonzero when any column shows a portal  # per column ($80 + x): avatar sprite column pointer, hi 0 = none
HIGH = 0x8000             # pd + avcols (external ROM)
WNT = 0x8800              # per band: WIN at +$80 + hw, NOUT at +$C0 + hw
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
    colt = bytearray(D.coltable()); wnt = bytearray(8*256)
    for b in range(8):
        colt[b*256 + 0x80: b*256 + 0x100] = colt[b*256: b*256 + 0x80]   # (hs | portal bit) reads near
    for b in range(8):
        for hw in range(64):
            wt, wb = 32 - (hw + 1)//2, 32 + hw//2
            win = nout = 0
            for w in range(8):
                y = b*8 + w; bit = (0x8 >> (w % 4)) << (4*(w // 4))
                if wt + 1 <= y < wb - 1: win |= bit
                if not (wt <= y < wb): nout |= bit
            wnt[b*256 + 0x80 + hw] = win; wnt[b*256 + 0xC0 + hw] = nout
    G = bytes(T["G"])
    le = bytearray(256)
    for u, v in enumerate(T["LE"]):
        le[u] = v & 0xFF; le[0x80 + u] = (v >> 8) & 0xFF
    expl = bytes(T["EXPL"][l] for l in range(-256, 256))
    import math
    atan = bytes(min(128, round(math.atan(2**(l/PM.K))/LC.STEP)) for l in range(-256, 256))
    PM._init()
    regions = [[0x0A00, 0x1300], [0x1708, 0x1800], [0x2900, 0x2A00], [0x3000, 0x3400], [0x3F40, 0x4000]]
    sprblobs = []; ptrs = [0]*len(PM.SPR)
    for si in sorted(range(len(PM.SPR)), key=lambda i: -len(PM.SPR[i])):
        spr = bytearray()
        for colink, colmask in PM.SPR[si]:
            for b in range(8):
                ink = m = 0
                for w in range(8):
                    y = 8*b + w; bit = (0x8 >> (w % 4)) << (4*(w // 4))
                    if colmask.get(y): m |= bit
                    if colink.get(y): ink |= bit
                spr += bytes([ink, ~m & 0xFF])
        reg = next(r for r in regions if r[1] - r[0] >= len(spr))   # first fit
        ptrs[si] = reg[0]; sprblobs.append((reg[0], bytes(spr))); reg[0] += len(spr)
    szt = bytearray(0xC0)
    for h in range(64):
        i = PM.size_of(h)
        szt[h], szt[0x40 + h], szt[0x80 + h] = ptrs[i] & 0xFF, ptrs[i] >> 8, PM.WIDTHS[i]
    bands = bytearray(64)
    for hw in range(64):
        wt, wb = 32 - (hw + 1)//2, 32 + hw//2
        for b in range(8):
            if any(wt <= y < wb for y in range(8*b, 8*b + 8)): bands[hw] |= 1 << b
    return T, dict(wnt=bytes(wnt), ang=ang, exp=exp, ldlo=ldlo, lct=lct, colt=colt, G=G, le=le, expl=expl, bands=bands, atan=atan, sprblobs=sprblobs, szt=szt)


# ---------------- portal handler (CAL'd from the cast loop) ----------------
def mv00(a, dst, src): a.movrr(0x57, src); a.movrr0(dst, 0x57)


tailsub = {}
def emit_portal(a, which, LD256, tail=None):
    """which 'A' (hit z=256 wall, S1 in $42,$43) or 'B' (hit x=0 wall, S1 in $40,$41)."""
    miss = L("pm")
    S1 = 0x42 if which == 'A' else 0x40
    a.label("port" + which)
    a.ld0(0x2C, 0x80 if which == 'B' else 0x00)              # far-hs bit7 = seen via B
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
    a.cal(tailsub["farpar"])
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
    a.ldm(0x4C, 0x4C, ireg=0, bank1=True); a.xorrr(0x4C, 0x2E); a.xorrr(0x4C, 0x2C)
    # store hw, far hs, band mask at $4280/$4380/$4480 + x  (I0 pre-increment)
    a.movrr(0x57, 0x2F); a.sb(0x57, 0x81)
    a.movrr0(0x38, 0x57); a.ld(0x78, OUT2 >> 8); a.st_inc(0x5B, 0)
    a.movrr0(0x38, 0x57); a.ld(0x78, OUT3 >> 8); a.st_inc(0x4C, 0)
    a.xr(0x5B, BANDS & 0xFF); a.movrr0(0x38, 0x5B); a.ld(0x78, BANDS >> 8); a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
    a.movrr0(0x38, 0x57); a.ld(0x78, OUTM >> 8); a.st_inc(0x5B, 0)
    a.movrr0(0x1D, 0x5B); a.orrr(0x5E, 0x1D)                 # group flag: bands any portal window covers
    a.ld(0x4E, 0); a.movrr0(0x38, 0x57); a.ld(0x78, AVH >> 8); a.st_inc(0x4E, 0)   # no avatar (avcols)
    a.ldw(0, PFLAG - 1); a.st_inc(0x5B, 0)                   # (the band mask: nonzero)
    a.xr(0x59, 0x80)                                         # flag the column
    a.label(miss)
    a.rtn()


# ---------------- cast loop with portal hooks ----------------
def emit_panelbit(a, sub, c, f):
    """$59 ^= $40 when panel (c +- off) is odd; off from L in bank0 $34,$35."""
    ng, dn, np = L("bn"), L("bd"), L("bp")
    a.cal(sub["offL"])
    a.movrr0(0x1D, 0x56); a.movrr(0x55, c)
    a.movrr(0x57, f); a.an(0x57, 1); a.jmp(ng, cc="NZ")
    a.addrr(0x55, 0x1D); a.jmp(dn)
    a.label(ng); a.subrr(0x55, 0x1D)
    a.label(dn)
    a.sb(0x55, 0xFA); a.an(0x55, 0x3F); a.sb(0x55, 12)        # seam: (u+6) & 63 < 12
    a.jmp(np, cc="C", neg=True); a.xr(0x59, 0x40)
    a.label(np)


def emit_offL(a):
    """$56 = L >= 256 ? 255 : EXPL[L]   for L (signed 16-bit) in bank0 $34,$35."""
    a.label("offL")
    a.movrr(0x56, 0x35); a.an(0x56, 0x80); a.jmp("oft", cc="NZ")
    a.movrr(0x56, 0x35); a.an(0x56, 0xFF); a.jmp("ofb", cc="NZ")
    a.label("oft")
    a.movrr(0x57, 0x34); a.movrr0(0x38, 0x57); a.ld(0x78, EXPL0 >> 8); a.addrr(0x78, 0x35)
    a.ldm(0x56, 0x56, ireg=0, bank1=True); a.rtn()
    a.label("ofb"); a.ld(0x56, 255); a.rtn()


def emit_farpar(a):
    """Exit-leg panel: $2E = $40 if the far hit's panel is odd (geometric side in $2E)."""
    a.label("farpar")
    xs, go = L("fx"), L("fg")
    a.movrr(0x57, 0x2E); a.an(0x57, 0x40); a.jmp(xs, cc="NZ", neg=True)
    a.movrr(0x50, 0x2A); a.movrr(0x51, 0x2B); a.subm(0x50, 0x20, 2)          # z hit: L2 - lsS2
    a.movrr0(0x34, 0x50); a.movrr0(0x35, 0x51); a.jmp(go)
    a.label(xs)
    a.movrr(0x52, 0x2A); a.movrr(0x53, 0x2B); a.subm(0x52, 0x22, 2)          # x hit: L2 - lsC2
    a.movrr0(0x34, 0x52); a.movrr0(0x35, 0x53)
    a.label(go)
    a.cal("offL")
    a.movrr0(0x1D, 0x56); a.ld(0x55, 0); a.subrr(0x55, 0x1F)                 # o = 256 - hpos
    isb, az, bz, done, s1, s2, r = (L(t) for t in ("fb", "fa", "fz", "fd", "f1", "f2", "fr"))
    a.movrr(0x57, 0x2C); a.an(0x57, 0x80); a.jmp(isb, cc="NZ")
    a.movrr(0x57, 0x2E); a.an(0x57, 0x40); a.jmp(az, cc="NZ")
    a.movrr(0x57, 0x25); a.an(0x57, 1); a.jmp(s1, cc="NZ")                   # A, x hit: o +- off
    a.addrr(0x55, 0x1D); a.jmp(done)
    a.label(s1); a.subrr(0x55, 0x1D); a.jmp(done)
    a.label(az); a.movrr(0x55, 0x1D); a.jmp(done)                           # A, z hit: off
    a.label(isb)
    a.movrr(0x57, 0x2E); a.an(0x57, 0x40); a.jmp(bz, cc="NZ")
    a.ld(0x55, 0); a.subrr(0x55, 0x1D); a.jmp(done)                         # B, x hit: -off
    a.label(bz)
    a.movrr(0x57, 0x24); a.an(0x57, 1); a.jmp(s2, cc="NZ")                   # B, z hit: o +- off
    a.addrr(0x55, 0x1D); a.jmp(done)
    a.label(s2); a.subrr(0x55, 0x1D)
    a.label(done)
    a.ld0(0x2E, 0); a.sb(0x55, 0xFA); a.an(0x55, 0x3F); a.sb(0x55, 12)
    a.jmp(r, cc="C", neg=True); a.ld0(0x2E, 0x40)
    a.label(r); a.rtn()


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
    a.label("castx")
    a.movrr(0x57, 0x2F); a.subrr(0x57, 0x28); a.subrr(0x57, 0x29); a.jmp(nb, cc="C", neg=True)
    a.movrr(0x57, 0x04); a.an(0x57, 1); a.jmp(nb, cc="NZ", neg=True); a.cal(sub["portB"])
    a.label(nb)
    # panel (x wall): u = cz +- EXPL[LDx + lsS - lsC]
    sx_, dx_ = L("px"), L("pd")
    mv00(a, 0x18, 0x02); a.ld0(0x19, 0)
    a.movrr(0x57, 0x04); a.an(0x57, 1); a.jmp(sx_, cc="NZ")
    a.movrr(0x50, 0x10); a.movrr(0x51, 0x11); a.jmp(dx_)
    a.label(sx_); a.movrr(0x50, 0x08); a.movrr(0x51, 0x09)
    a.label(dx_)
    a.addm(0x50, 0x00, 2); a.subm(0x50, 0x18, 2)
    a.movrr0(0x34, 0x50); a.movrr0(0x35, 0x51)
    emit_panelbit(a, sub, 0x15, 0x05)
    a.jmp(st)
    a.label(zw)
    a.movrr0(0x38, 0x42); a.movrr(0x78, 0x19)
    a.ldm(0x59, 0x59, ireg=0, bank1=True)
    na = L("na")
    a.movrr(0x57, 0x2F); a.subrr(0x57, 0x0E); a.subrr(0x57, 0x0F); a.jmp(na, cc="C", neg=True)
    a.movrr(0x57, 0x05); a.an(0x57, 1); a.jmp(na, cc="NZ"); a.cal(sub["portA"])
    a.label(na)
    # panel (z wall): u = cx +- EXPL[LDz + lsC - lsS]
    sz_, dz_ = L("pz"), L("pe")
    mv00(a, 0x1A, 0x00); a.ld0(0x1B, 0)
    a.movrr(0x57, 0x05); a.an(0x57, 1); a.jmp(sz_, cc="NZ")
    a.movrr(0x52, 0x12); a.movrr(0x53, 0x13); a.jmp(dz_)
    a.label(sz_); a.movrr(0x52, 0x0A); a.movrr(0x53, 0x0B)
    a.label(dz_)
    a.addm(0x52, 0x02, 2); a.subm(0x52, 0x1A, 2)
    a.movrr0(0x34, 0x52); a.movrr0(0x35, 0x53)
    emit_panelbit(a, sub, 0x14, 0x04)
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
    a.movrr(0x57, 0x1F); a.sb(0x57, COLT >> 8); a.movrr0(0x32, 0x57); a.addrr(0x57, 0x32)
    a.movrr0(0x32, 0x57); a.ld0(0x33, 0)                     # 2*band (sprite byte offset)
    a.movrr(0x57, 0x1F); a.sb(0x57, -((WNT - COLT) >> 8) & 0xFF); a.movrr0(0x2E, 0x57)
    a.ld0(0x16, 0x80); a.ld(0x47, 12); a.ld0(0x38, 0)         # I0 = this band's column table page
    lp, slow, send = L("dr"), L("ds"), L("dx")
    a.label(lp)
    a.ldm(0x08, 0x0F, ireg=1, bank1=False); a.ldm(0x58, 0x58, ireg=1, bank1=True)   # hs x 8 (bank 0), flag
    a.andrr(0x58, 0x2D); a.jmp(slow, cc="NZ")
    for k in range(8):
        a.ld_ro(0x48 + k, 0x08 + k)                           # one indexed load per byte
    a.jmp(send)
    a.label(slow)
    for k in range(8):
        a.ld_ro(0x48 + k, 0x08 + k)
        sk = L("sk")
        nw = L("nw")
        a.movrr(0x40, 0x08 + k); a.an(0x40, 0x80); a.jmp(sk, cc="NZ", neg=True)
        a.movrr(0x40, 0x08 + k)                               # hs (portal bit set)
        a.movrr(0x41, 0x16); a.movrr0(0x38, 0x41); a.ad(0x38, k); a.ld(0x78, OUTM >> 8)
        a.ldm(0x41, 0x41, ireg=0, bank1=True); a.andrr(0x41, 0x2D); a.jmp(nw, cc="NZ", neg=True)
        a.ld0(0x2C, k); a.cal(sub["pd"]); a.movrr(0x48 + k, 0x1A); a.jmp(sk)
        a.label(nw); a.movrr(0x78, 0x1F); a.ld0(0x38, 0)
        a.label(sk)
    a.label(send)
    a.stlem(0x48, 0x4F, DAT)
    a.ad(0x16, 8)
    a.sb(0x47, 1); a.jmp(lp, cc="NZ")
    a.ad(0x1F, 1); a.clc(); a.rou(0x5C); a.jmp(bl, cc="C", neg=True)


def emit_pdraw(a):
    """Shared compositor for a band the column's portal window covers: result -> bank0 $1A.
    hs in bank1 $40, slot k in bank0 $2C, band page in $1F, 2*band in $32.
    (near & NOUT) | (far & WIN) | rim; the avatar's column pointer comes from AVL/AVH (avcols)."""
    r = 0x59
    a.label("pd")
    a.an(0x40, 0x7F)                                                # near hs
    a.movrr(0x41, 0x16); a.addrr(0x41, 0x2C)                        # $80 + x
    a.movrr0(0x38, 0x41); a.ld(0x78, OUT2 >> 8); a.ldm(0x43, 0x43, ireg=0, bank1=True)   # hw
    a.movrr0(0x38, 0x41); a.ld(0x78, OUT3 >> 8); a.ldm(0x44, 0x44, ireg=0, bank1=True)   # far hs
    a.an(0x44, 0x7F)
    a.movrr(0x78, 0x1F)
    a.movrr0(0x38, 0x40); a.ldm(r, r, ireg=0, bank1=True)              # near
    a.movrr0(0x38, 0x44); a.ldm(0x46, 0x46, ireg=0, bank1=True)        # far
    a.movrr0(0x38, 0x41); a.ld(0x78, AVH >> 8); a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
    a.an(0x5B, 0xFF); a.jmp("avn", cc="NZ", neg=True)
    # avatar: far = (far & ~mask) | ink
    a.movrr0(0x38, 0x41); a.ld(0x78, AVL >> 8); a.ldm(0x5A, 0x5A, ireg=0, bank1=True)
    a.addm(0x5A, 0x32, 2)
    a.movrr0(0x38, 0x5A); a.movrr0(0x1E, 0x5B); a.movrr(0x78, 0x1E)
    a.ldm(0x5D, 0x5E, ireg=0, bank1=True)
    a.movrr0(0x1E, 0x5E); a.andrr(0x46, 0x1E); a.movrr0(0x1E, 0x5D); a.orrr(0x46, 0x1E)
    a.label("avn")
    a.movrr(0x78, 0x2E)                                      # WNT page for this band
    a.xr(0x43, 0x80); a.movrr0(0x38, 0x43); a.ldm(0x45, 0x45, ireg=0, bank1=True)   # WIN
    a.xr(0x43, 0x40); a.movrr0(0x38, 0x43); a.ldm(0x44, 0x44, ireg=0, bank1=True)   # NOUT
    a.movrr0(0x1A, 0x44); a.movrr0(0x1B, 0x45)
    a.andrr(r, 0x1A); a.andrr(0x46, 0x1B)
    a.orrr(0x44, 0x1B); a.inv(0x44)
    a.movrr0(0x1A, 0x46); a.orrr(r, 0x1A)
    a.movrr0(0x1A, 0x44); a.orrr(r, 0x1A)
    a.movrr0(0x1A, r); a.movrr(0x78, 0x1F); a.ld0(0x38, 0)
    a.rtn()


def emit_avcols(a):
    """Once per frame, after avatar: for each column t of each visible avatar sprite, x = sx + t,
    if x < 95 and column x's far view comes through the matching portal, AV[x] = ptr + 16t.
    (Portal columns' AVH was zeroed by the cast; other columns' entries are never read.)"""
    a.label("avcols")
    a.ldw(0, PFLAG); a.ldm(0x40, 0x40, ireg=0, bank1=True); a.an(0x40, 0xFF); a.jmp("acx", cc="NZ", neg=True)
    a.ld0(0x32, 16); a.ld0(0x33, 0)
    for sx, w, plo, phi, via in ((0x20, 0x21, 0x22, 0x23, 0), (0x24, 0x25, 0x2A, 0x2B, 0x80)):
        lp, skip, done = L("ac"), L("as"), L("ae")
        a.movrr(0x40, w); a.an(0x40, 0xFF); a.jmp(done, cc="NZ", neg=True)
        a.movrr(0x41, sx); a.movrr(0x4A, plo); a.movrr(0x4B, phi)
        a.label(lp)
        a.movrr0(0x1D, 0x41); a.movrr(0x44, 0x1D); a.sb(0x44, SW); a.jmp(skip, cc="C", neg=True)
        a.movrr0(0x38, 0x41); a.ad(0x38, 0x80); a.ld(0x78, OUT3 >> 8)
        a.ldm(0x44, 0x44, ireg=0, bank1=True); a.an(0x44, 0x80)
        a.jmp(skip, cc="NZ", neg=bool(via))
        a.movrr0(0x38, 0x41); a.ad(0x38, 0x7F); a.ld(0x78, AVL >> 8); a.st_inc(0x4A, 0)
        a.movrr0(0x38, 0x41); a.ad(0x38, 0x7F); a.ld(0x78, AVH >> 8); a.st_inc(0x4B, 0)
        a.label(skip)
        a.sb(0x41, 0xFF)                                         # x += 1
        a.addm(0x4A, 0x32, 2)
        a.sb(0x40, 1); a.jmp(lp, cc="NZ")
        a.label(done)
    a.label("acx")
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


def emit_avatar(a):
    """Per frame: where you appear through each portal, and which sprite size.
    p = 256-cx-cz, q = 256+cx-cz; seen via A: (p, q); via B: (-q, p)."""
    T = PM.tables()
    C0 = T["LC"][MID] - T["smin"] + EXPB + PM.KAV
    # j0 (9-bit) -> bank0 $2A,$2B
    a.movrr0(0x26, 0x64); a.movrr0(0x27, 0x65); a.movrr(0x4E, 0x26); a.movrr(0x4F, 0x27)
    for _ in range(2): a.clc(); a.rod(0x4F); a.rod(0x4E)
    a.movrr0(0x2A, 0x4E); a.movrr0(0x2B, 0x4F)
    # p -> $4C,$4D ; q -> $54,$55
    a.ld0(0x2D, 0)
    a.ld(0x4C, 0); a.ld(0x4D, 1); mv00(a, 0x2C, 0x14); a.subm(0x4C, 0x2C, 2); mv00(a, 0x2C, 0x15); a.subm(0x4C, 0x2C, 2)
    a.ld(0x54, 0); a.ld(0x55, 1); mv00(a, 0x2C, 0x14); a.addm(0x54, 0x2C, 2); mv00(a, 0x2C, 0x15); a.subm(0x54, 0x2C, 2)
    pp = L("pp")
    a.ld0(0x2E, 0); a.movrr0(0x1E, 0x4D); a.movrr(0x57, 0x1E); a.an(0x57, 0x80); a.jmp(pp, cc="NZ", neg=True)
    a.ld0(0x2E, 1); a.inv(0x4C); a.inv(0x4D); a.ld0(0x2C, 1); a.addm(0x4C, 0x2C, 2)
    a.label(pp)
    def ld9(lo, hi, out):
        big, idx, c1, d1 = L("lb"), L("li"), L("lc"), L("ld")
        a.movrr0(0x1E, hi); a.movrr(0x57, 0x1E); a.an(0x57, 0xFF); a.jmp(big, cc="NZ")
        a.movrr0(0x1E, lo); a.movrr(0x57, 0x1E); a.an(0x57, 0x80); a.jmp(big, cc="NZ")
        a.ld(0x56, 0); a.jmp(idx)
        a.label(big); a.clc(); a.rod(hi); a.rod(lo); a.ld(0x56, 32)
        a.label(idx)
        a.movrr0(0x38, lo); a.ld(0x78, LDLO >> 8); a.ldm(0x57, 0x57, ireg=0, bank1=True)
        a.movrr0(0x1E, 0x56); a.addrr(0x57, 0x1E); a.movrr0(out, 0x57)
        a.jmp(c1, cc="C"); a.ld0(out + 1, 0); a.jmp(d1)
        a.label(c1); a.ld0(out + 1, 1)
        a.label(d1)
    a.label("avd0"); ld9(0x4C, 0x4D, 0x30); a.label("avd1"); ld9(0x54, 0x55, 0x28); a.label("avd2")
    def atan48():                                             # $56 = ATAN[clamp($48,$49)]
        ng, ok, done = L("an"), L("ao"), L("ad")
        a.movrr0(0x1E, 0x49); a.movrr(0x57, 0x1E); a.an(0x57, 0x80); a.jmp(ng, cc="NZ")
        a.movrr(0x57, 0x1E); a.an(0x57, 0xFF); a.jmp(ok, cc="NZ", neg=True)
        a.ld(0x48, 0xFF); a.ld(0x49, 0); a.jmp(ok)
        a.label(ng)
        a.movrr(0x57, 0x1E); a.xr(0x57, 0xFF); a.an(0x57, 0xFF); a.jmp(ok, cc="NZ", neg=True)
        a.ld(0x48, 0); a.ld(0x49, 0xFF)
        a.label(ok)
        a.movrr0(0x38, 0x48); a.movrr0(0x1E, 0x49); a.ld(0x78, (ATAN >> 8) + 1); a.addrr(0x78, 0x1E)
        a.ldm(0x56, 0x56, ireg=0, bank1=True)
    # size: lt = max(Lp,Lq) + G[min(2|D|,255)]/2 ; h = EXP[C0 - lt]
    a.movrr(0x48, 0x30); a.movrr(0x49, 0x31); a.subm(0x48, 0x28, 2)          # D = Lp - Lq
    dn, dm, g2, gd = L("dn"), L("dm"), L("g2"), L("gd")
    a.movrr0(0x1E, 0x49); a.movrr(0x57, 0x1E); a.an(0x57, 0x80); a.jmp(dn, cc="NZ")
    mv00(a, 0x32, 0x30); mv00(a, 0x33, 0x31); a.jmp(dm)                       # max = Lp
    a.label(dn)
    a.inv(0x48); a.inv(0x49); a.ld0(0x18, 1); a.ld0(0x19, 0); a.addm(0x48, 0x18, 2)   # |D|
    mv00(a, 0x32, 0x28); mv00(a, 0x33, 0x29)                                   # max = Lq
    a.label(dm)
    a.movrr0(0x1E, 0x49); a.movrr(0x57, 0x1E); a.an(0x57, 0xFF); a.jmp(g2, cc="NZ")
    a.movrr0(0x1E, 0x48); a.movrr(0x57, 0x1E); a.an(0x57, 0x80); a.jmp(g2, cc="NZ")
    a.movrr(0x57, 0x1E); a.addrr(0x57, 0x1E); a.jmp(gd)                       # 2|D|
    a.label(g2); a.ld(0x57, 0xFF)
    a.label(gd)
    a.movrr0(0x38, 0x57); a.ld(0x78, GT >> 8); a.ldm(0x57, 0x57, ireg=0, bank1=True)
    a.clc(); a.rod(0x57)
    a.movrr0(0x1E, 0x57); a.movrr(0x4A, 0x1E); a.ld(0x4B, 0); a.addm(0x4A, 0x32, 2)   # lt
    a.movrr0(0x32, 0x4A); a.movrr0(0x33, 0x4B)
    a.ld(0x4A, C0 & 0xFF); a.ld(0x4B, C0 >> 8); a.subm(0x4A, 0x32, 2)
    a.movrr0(0x38, 0x4A); a.movrr0(0x1E, 0x4B); a.movrr(0x78, 0x1E); a.ldm(0x56, 0x56, ireg=0, bank1=True)
    a.movrr0(0x1E, 0x56)                                                       # h
    a.movrr(0x57, 0x1E); a.movrr0(0x38, 0x57); a.ld(0x78, SZT >> 8); a.ldm(0x4C, 0x4C, ireg=0, bank1=True)
    a.xr(0x57, 0x40); a.movrr0(0x38, 0x57); a.ldm(0x4D, 0x4D, ireg=0, bank1=True)
    a.xr(0x57, 0xC0); a.movrr0(0x38, 0x57); a.ldm(0x5D, 0x5D, ireg=0, bank1=True)
    a.movrr0(0x22, 0x4C); a.movrr0(0x23, 0x4D); a.movrr0(0x21, 0x5D)            # ptr, w (A)
    a.movrr0(0x26, 0x4C); a.movrr0(0x27, 0x4D); a.movrr0(0x25, 0x5D)            # ptr, w (B)
    # angles: A: +-atan(|p|/q) ; B: p>=0: -atan(q/|p|), p<0: 256 + atan(q/|p|)
    for tag in ("A", "B"):
        neg, th = L("tn"), L("tt")
        if tag == "A":
            a.movrr(0x48, 0x30); a.movrr(0x49, 0x31); a.subm(0x48, 0x28, 2)
        else:
            a.movrr(0x48, 0x28); a.movrr(0x49, 0x29); a.subm(0x48, 0x30, 2)
        atan48()
        a.movrr0(0x32, 0x56); a.ld0(0x33, 0)
        a.movrr(0x57, 0x2E); a.an(0x57, 1)
        if tag == "A":
            a.jmp(neg, cc="NZ"); a.ld(0x4A, 0); a.ld(0x4B, 0); a.addm(0x4A, 0x32, 2); a.jmp(th)
            a.label(neg); a.ld(0x4A, 0); a.ld(0x4B, 2); a.subm(0x4A, 0x32, 2)
        else:
            a.jmp(neg, cc="NZ"); a.ld(0x4A, 0); a.ld(0x4B, 2); a.subm(0x4A, 0x32, 2); a.jmp(th)
            a.label(neg); a.ld(0x4A, 0); a.ld(0x4B, 1); a.addm(0x4A, 0x32, 2)
        a.label(th)
        a.subm(0x4A, 0x2A, 2); a.an(0x4B, 1)                  # c9 = theta - j0 (mod 512)
        # visible: (hi=0, lo<=160) or (hi=1, lo>=192); sx = lo - w/2
        wreg, sxreg = (0x21, 0x20) if tag == "A" else (0x25, 0x24)
        inv_, vis, hi1 = L("iv"), L("vs"), L("h1")
        a.an(0x4B, 1); a.jmp(hi1, cc="NZ")
        a.movrr0(0x1E, 0x4A); a.movrr(0x57, 0x1E); a.sb(0x57, 161); a.jmp(inv_, cc="C", neg=True); a.jmp(vis)
        a.label(hi1)
        a.movrr0(0x1E, 0x4A); a.movrr(0x57, 0x1E); a.sb(0x57, 192); a.jmp(inv_, cc="C"); a.jmp(vis)
        a.label(inv_); a.ld0(wreg, 0)
        a.label(vis)
        a.movrr(0x57, wreg); a.clc(); a.rod(0x57); a.movrr0(0x1E, 0x57)       # w/2
        a.movrr0(0x2C, 0x4A); a.movrr(0x57, 0x2C); a.subrr(0x57, 0x1E)
        a.movrr0(sxreg, 0x57)
    a.movrr(0x57, 0x26); a.movrr0(0x2A, 0x57); a.movrr(0x57, 0x27); a.movrr0(0x2B, 0x57)   # ptr B


TP_LO, TP_HI = PM.PLO + 8, PM.PLO + 2*PM.RA - 8      # you fit through between these


def emit_teleport(a, sgn):
    """Step into portal A (z wall) -> out of B, turned +90 deg; into B (x=0) -> out of A, -90."""
    nA, nB = L("tA"), L("tB")
    op = a.addrr if sgn > 0 else a.subrr
    # A: next cz past the wall, cx inside the opening
    a.movrr(0x58, 0x15); op(0x58, 0x07); a.sb(0x58, Gm.HI + 1); a.jmp(nA, cc="C")
    a.movrr(0x57, 0x14); a.sb(0x57, TP_LO); a.jmp(nA, cc="C")
    a.sb(0x57, TP_HI - TP_LO + 1); a.jmp(nA, cc="C", neg=True)
    a.ld(0x57, 0); a.subrr(0x57, 0x14); a.movrr0(0x15, 0x57)      # cz = 256 - cx
    a.ld0(0x14, Gm.LO + 2)                                         # just inside B
    a.ld0(0x24, 0); a.ld0(0x25, 2); a.addm(0x64, 0x24, 2); a.an(0x65, 0x07)   # yaw += 128
    a.jmp("moved")
    a.label(nA)
    # B: next cx past the wall, cz inside the opening
    a.movrr(0x58, 0x14); op(0x58, 0x06); a.sb(0x58, Gm.LO); a.jmp(nB, cc="C", neg=True)
    a.movrr(0x57, 0x15); a.sb(0x57, TP_LO); a.jmp(nB, cc="C")
    a.sb(0x57, TP_HI - TP_LO + 1); a.jmp(nB, cc="C", neg=True)
    a.ld(0x57, 0); a.subrr(0x57, 0x15); a.movrr0(0x14, 0x57)      # cx = 256 - cz
    a.ld0(0x15, Gm.HI - 2)                                         # just inside A
    a.ld0(0x24, 0); a.ld0(0x25, 2); a.subm(0x64, 0x24, 2); a.an(0x65, 0x07)   # yaw -= 128
    a.jmp("moved")
    a.label(nB)


def build(cx0=Gm.CX0, cz0=Gm.CZ0, yaw0=Gm.YAW0):
    T, tb = tables()
    s0 = Asm(SUB); emit_portal(s0, 'B', T["LD"][256], tail=0x2A00)
    s0.label("avatar"); emit_avatar(s0); s0.rtn(); emit_offL(s0); emit_farpar(s0); s0.assemble()
    tailsub.update(s0.labels)                               # (B/pd/avatar sizes are fixed)
    sa = Asm(SUBA); emit_portal(sa, 'A', T["LD"][256]); suba_code = sa.assemble()
    s = Asm(SUB); emit_portal(s, 'B', T["LD"][256], tail=sa.labels["tail"])
    s.label("avatar"); emit_avatar(s); s.rtn(); emit_offL(s); emit_farpar(s)
    sub_code = s.assemble()
    h = Asm(HIGH); emit_pdraw(h); emit_avcols(h); high_code = h.assemble()
    sub = dict(s.labels, **sa.labels, **h.labels)
    assert s.labels["farpar"] == tailsub["farpar"] and SUB + len(sub_code) <= 0x3F40, hex(SUB + len(sub_code))
    global LAST_SUB; LAST_SUB = dict(sub, end=SUB + len(sub_code) - 1, hend=HIGH + len(high_code))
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
        emit_teleport(a, sgn)
        Gm.emit_moveaxis(a, 0x14, 0x06, sgn); Gm.emit_moveaxis(a, 0x15, 0x07, sgn)
        a.label(nm)
    a.label("moved")
    def emit_ld(dreg):
        a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(dreg, dreg, ireg=0, bank1=False)
        a.ld0(dreg + 1, 0)
    a.movrr(0x57, 0x14); emit_ld(0x08)
    a.ld(0x57, 0); a.subrr(0x57, 0x14); emit_ld(0x10)
    a.movrr(0x57, 0x15); emit_ld(0x0A)
    a.ld(0x57, 0); a.subrr(0x57, 0x15); emit_ld(0x12)
    a.ld0(0x01, 0); a.ld0(0x03, 0)
    a.label("win"); emit_windows(a)
    a.ld(0x57, 0); a.ldw(0, PFLAG - 1); a.st_inc(0x57, 0)
    a.label("cinit"); a.ldw(0, LCT)
    a.movrr0(0x39, 0x64); a.movrr0(0x1D, 0x65); a.movrr(0x79, 0x1D)
    a.ldw(2, OUT - 1); a.ld(0x6F, SW); a.ld(0x6E, 8); a.ld(0x5E, 0); a.ld0(0x2F, 0)
    a.label("C")
    emit_cast(a, sub)
    a.label("cav"); a.cal(sub["avatar"]); a.cal(sub["avcols"])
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
    blobs = ((KERNEL, code), (SUB, sub_code), (SUBA, suba_code), (HIGH, high_code), (WNT, tb["wnt"]), (ANG, tb["ang"]), (EXPB - 0x100, bytes(0x100)),
             (EXPB, tb["exp"]), (COLT, tb["colt"]), (LDLO, tb["ldlo"]),
             (LCT, tb["lct"]), (GT, tb["G"]), (LET, tb["le"]), (EXPL0 - 0x100, tb["expl"]), (BANDS, tb["bands"]), (ATAN, tb["atan"]), (SZT, tb["szt"])) + tuple(tb["sprblobs"])
    X.wipe(rom1); X.place(rom1, blobs)
    global LAYOUT; LAYOUT = sorted((adr, adr + len(b)) for adr, b in blobs)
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
                hw, h2, s2 = por[:3]
                if ram[0x180 + x] != hw or ram[0x280 + x] != (h2 | (0x40 if s2 == 'z' else 0) | (0x80 if por[3] == 'B' else 0)): bad += 1
        got = D.read_pgm(shot); want = PM.image(cols, PM.avatar(cx, cz, yaw, T))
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
