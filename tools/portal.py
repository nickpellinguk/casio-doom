#!/usr/bin/env python3
"""Native portals: the walkable room plus two linked elliptical portals.

Mirrors portalmodel.py exactly (VIRTUAL: the far view is cast from the eye carried through the portal).
Each frame: keys and movement (kernel), then `cast` (external ROM): the near walls in at most two
quadrant segments (a 95-column view crosses at most one), each a loop specialised for its two walls,
recording portal columns in a list; then the far pass casts just those columns from the second camera.
Then the avatar, and the band-by-band drawer with its portal compositor.

ROM (rom1, firmware blanked as in extrom.py):
  $0000 ANG [lsS, lsC, fx, fz] x 512   $0800 ATAN   $0A00.. avatar sprites   $1300 LCT   $13C0 BANDS
  $1400 EXP zero prefix  $1500 EXP   $1800 kernel   $2000 COLT (near bytes, copied into the upper half)
  $2800 LD   $2C00 G   $2D00 LE lo / $2D80 LE hi   $2E00..$2FFF EXPL ($2F00 + L)   $3400 SZT
  $8000 cast, compositor, avatar   $9000 WNT (WIN/NOUT per band)   $9900 + L: EXPL clamped (L -256..511)
  $9C00 + L: EXPL mod 256   $A100/$A200 LDX lo/hi for distance 256 + k   $A300 ANG2 [lsS, 0, lsC, 0] x 512
RAM: $4100 hs per group of 8 + flag   $4280 window height   $4380 far hs   $4480 band mask
     $4580/$4680 avatar column pointer   $4780 PFLAG   $4800 far list [x | B, 256 - hpos]
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD, DAT
import extrom as X, logkernel as Kn, logcast as LC, drawkernel as D, game as Gm, portalmodel as PM

KERNEL, COLT, LDLO, LDHI = 0x1800, 0x2000, 0x2800, 0x2900
LCT, GT, LET, EXPL0 = 0x1300, 0x2C00, 0x2D00, 0x2F00
EXPB, ANG = Kn.EXPB, Kn.ANG
BANDS = 0x13C0
ATAN = 0x0800
SPRB = 0x0A00          # avatar sprites: 16 bytes per column [ink, ~mask] x 8 bands
SZT = 0x3400           # per height h: sprite ptr lo (+0), hi (+$40), width (+$80)          # angle steps from log tan: address $0900 + L
OUT2, OUT3, OUTM = 0x4280, 0x4380, 0x4480
AVL, AVH, PFLAG = 0x4580, 0x4680, 0x4780   # PFLAG: nonzero when any column shows a portal  # per column ($80 + x): avatar sprite column pointer, hi 0 = none
HIGH = 0x8000             # cast, pd, avcols, avatar (external ROM)
WNT = 0x9000              # per band: WIN at +$80 + hw, NOUT at +$C0 + hw
EXPLC, EXPLW = 0x9900, 0x9C00   # + L (L = -256..511): EXPL clamped at 255 / modulo 256
LDXL, LDXH = 0xA100, 0xA200     # LDX[256 + k]
ANG2 = 0xA300             # [lsS, 0, lsC, 0] per angle
LIST = 0x4800             # far list (RAM)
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
    explc = bytes(255 if l >= 256 else T["EXPL"][l] for l in range(-256, 512))
    explw = bytes(round(2**(l/PM.K)) & 0xFF for l in range(-256, 512))
    ldxl = bytes(T["LDX"][256 + k] & 0xFF for k in range(256)); ldxh = bytes(T["LDX"][256 + k] >> 8 for k in range(256))
    ang2 = bytearray()
    for j in range(NA): ang2 += bytes([ang[4*j], 0, ang[4*j + 1], 0])
    return T, dict(explc=explc, explw=explw, ldxl=ldxl, ldxh=ldxh, ang2=bytes(ang2), wnt=bytes(wnt), ang=ang, exp=exp, ldlo=ldlo, lct=lct, colt=colt, G=G, le=le, expl=expl, bands=bands, atan=atan, sprblobs=sprblobs, szt=szt)


def mv00(a, dst, src): a.movrr(0x57, src); a.movrr0(dst, 0x57)


# ---------------- the cast: near walls by quadrant, then the far view from the second camera ----------------
# Registers during the near pass:
#   bank0 $00/$01 (LD x wall, 0)  $02/$03 (LD z wall, 0)   $04-$07 record (lsS, 0, lsC, 0)
#         $0E/$0F M = min(X, Z)    $10-$13 LD(cx), LD(256-cx), LD(cz), LD(256-cz)   $14 cx  $15 cz
#         $2F column x             (kept: $0C/$0D turn step, $14/$15)
#   bank1 $44/$45 X = lsS + LDx    $46/$47 Z = lsC + LDz   $4E/$4F LCT[x], then the EXP pointer S
#         $56 hs   $5A off   $5B u   $5E group flag   $6B far-list offset   $6C segment count
#         $6D 2x   $6E group count   $6F columns left   $70 quadrant
#   I0 lookups, I1 ANG2 records (post-increment 4), I2 OUT (pre-increment)
def emit_lookup16(a, dst, pair, base=None):
    """dst(bank1) = byte at the 16-bit address in bank-1 pair (+ base page if given). Uses I0, $1E."""
    a.movrr0(0x38, pair); a.movrr0(0x1E, pair + 1)
    if base is None: a.movrr(0x78, 0x1E)
    else: a.ld(0x78, base >> 8); a.addrr(0x78, 0x1E)
    a.ldm(dst, dst, ireg=0, bank1=True)


def emit_seam(a, h):
    """hs |= $40 when u (bank1 $5B) lies on a panel seam: (u + 6) & 63 < 12. Destroys $5B."""
    ns = L("ns")
    a.sb(0x5B, 0xFA); a.an(0x5B, 0x3F); a.sb(0x5B, 12); a.jmp(ns, cc="C", neg=True); a.xr(h, 0x40)
    a.label(ns)


def emit_choose(a):
    """X = $44/$45, Z = $46/$47 -> M (bank0 $0E/$0F) = min; S = LCT - M in $4E/$4F; h -> $56.
    Leaves carry-path labels to the caller: returns the label of the z-side entry."""
    zs = L("zs")
    a.movrr0(0x0E, 0x44); a.movrr0(0x0F, 0x45); a.subm(0x46, 0x0E, 2); a.jmp(zs, cc="C")
    return zs


def emit_near_variant(a, q, xdone):
    fx, fz = q >= 2, q in (1, 2)
    eligA, eligB = not fz, fx                      # portal A: z side, fz = 0; portal B: x side, fx = 1
    lp, st = L("nl"), L("nst")
    a.label(f"q{q}")
    mv00(a, 0x00, 0x10 if fx else 0x11); a.ld0(0x01, 0)
    mv00(a, 0x02, 0x12 if fz else 0x13); a.ld0(0x03, 0)
    a.label(lp)
    a.ldm(0x04, 0x07, ireg=1, bank1=False)                                   # lsS, 0, lsC, 0
    a.movrr0(0x38, 0x6D); a.ld(0x78, LCT >> 8); a.ldm(0x4E, 0x4F, ireg=0, bank1=True); a.sb(0x6D, 0xFE)
    a.movrr(0x44, 0x00); a.ld(0x45, 0); a.addm(0x44, 0x04, 2)                # X
    a.movrr(0x46, 0x02); a.ld(0x47, 0); a.addm(0x46, 0x06, 2)                # Z
    zs = emit_choose(a)
    for side in ("x", "z"):
        if side == "z":
            a.label(zs); a.addm(0x46, 0x0E, 2); a.movrr0(0x0E, 0x46); a.movrr0(0x0F, 0x47)
        a.subm(0x4E, 0x0E, 2); emit_lookup16(a, 0x56, 0x4E)                  # h
        if side == "x":                                                       # L = M - lsC
            a.movrr(0x46, 0x0E); a.movrr(0x47, 0x0F); a.subm(0x46, 0x06, 2); lp_ = 0x46
            c, minus, elig, which = 0x15, fz, eligB, "B"
        else:                                                                 # L = M - lsS
            a.movrr(0x44, 0x0E); a.movrr(0x45, 0x0F); a.subm(0x44, 0x04, 2); lp_ = 0x44
            c, minus, elig, which = 0x14, fx, eligA, "A"
        emit_lookup16(a, 0x5A, lp_, base=EXPLC)                                # off (clamped at 255)
        a.movrr0(0x1E, 0x5A); a.movrr(0x5B, c); (a.subrr if minus else a.addrr)(0x5B, 0x1E)   # u
        if elig:
            np_ = L("np")
            a.jmp(np_, cc="C")                                                # hpos off the wall
            a.movrr0(0x1D, 0x5B); a.movrr(0x57, 0x1D); a.sb(0x57, PM.PLO); a.jmp(np_, cc="C")
            a.sb(0x57, 2*PM.RA); a.jmp(np_, cc="C", neg=True)
            a.sb(0x57, (-2*PM.RA) & 0xFF)                                     # u - PLO
            emit_portal_col(a, which)
            a.label(np_)
        emit_seam(a, 0x56)
        if side == "x": a.jmp(st)
    a.label(st)
    a.st_inc(0x56, 2)
    nf = L("nf")
    a.sb(0x6E, 1); a.jmp(nf, cc="NZ"); a.st_inc(0x5E, 2); a.ld(0x5E, 0); a.ld(0x6E, 8)
    a.label(nf)
    a.ad(0x2F, 1)
    a.sb(0x6C, 1); a.jmp(lp, cc="NZ")
    a.jmp(xdone)


def emit_portal_col(a, which):
    """Near pass, column x hits portal `which` at u - PLO ($57), S1 pointer in $4E/$4F, hpos in $5B:
    window height and band mask, flags, no avatar yet, and a far-list entry [x | B, 256 - hpos]."""
    a.movrr0(0x38, 0x57); a.ld(0x78, LET >> 8); a.ldm(0x0E, 0x0E, ireg=0, bank1=False)
    a.xr(0x57, 0x80); a.movrr0(0x38, 0x57); a.ldm(0x0F, 0x0F, ireg=0, bank1=False)
    a.addm(0x4E, 0x0E, 2); emit_lookup16(a, 0x58, 0x4E)                      # hw = EXP[S1 + LE[u]]
    a.movrr(0x59, 0x2F); a.sb(0x59, 0x81)                                     # x + $7F (stores pre-increment)
    a.movrr0(0x38, 0x59); a.ld(0x78, OUT2 >> 8); a.st_inc(0x58, 0)
    a.xr(0x58, BANDS & 0xFF); a.movrr0(0x38, 0x58); a.ld(0x78, BANDS >> 8); a.ldm(0x5A, 0x5A, ireg=0, bank1=True)
    a.movrr0(0x38, 0x59); a.ld(0x78, OUTM >> 8); a.st_inc(0x5A, 0)
    a.movrr0(0x1D, 0x5A); a.orrr(0x5E, 0x1D)                                 # group flag: bands a window covers
    a.ld(0x5A, 0); a.movrr0(0x38, 0x59); a.ld(0x78, AVH >> 8); a.st_inc(0x5A, 0)
    a.ld(0x5A, 1); a.ldw(0, PFLAG - 1); a.st_inc(0x5A, 0)
    a.movrr0(0x1D, 0x5B); a.ld(0x5C, 0); a.subrr(0x5C, 0x1D)                  # o = 256 - hpos
    a.movrr(0x5D, 0x2F)
    if which == "B": a.xr(0x5D, 0x80)
    a.movrr0(0x38, 0x6B); a.ld(0x78, LIST >> 8); a.st_inc(0x5D, 0); a.st_inc(0x5C, 0); a.sb(0x6B, 0xFE)
    a.xr(0x56, 0x80)                                                          # flag the column


def emit_far(a):
    """For each far-list entry: cast column x from the eye carried through the portal, at angle a +- 128,
    with seam offsets measured from the exit point. OUT3[x] = h2 | $40 seam | $80 via B.
    bank0: $04-$07 (lsS, 0, lsC, 0)  $20/$21 LDX(512 - cz)  $22/$23 LDX(cx + 256)  $08/$09, $18/$19 P -+ 512
           $28 fx2  $29 fz2  $2A x | B  $2C o  $2F x"""
    done, lp = L("fd"), L("fl")
    a.movrr0(0x1D, 0x6B); a.movrr(0x6C, 0x1D); a.an(0x6C, 0xFF); a.jmp(done, cc="NZ", neg=True)
    a.clc(); a.rod(0x6C)                                                      # entries
    for k, (neg, pair) in enumerate(((True, 0x20), (False, 0x22))):         # k = 256 - cz ; k = cx
        if neg: a.ld(0x57, 0); a.subrr(0x57, 0x15)
        else: a.movrr(0x57, 0x14)
        a.movrr0(0x38, 0x57); a.ld(0x78, LDXL >> 8); a.ldm(pair, pair, ireg=0, bank1=False)
        a.movrr0(0x38, 0x57); a.ld(0x78, LDXH >> 8); a.ldm(pair + 1, pair + 1, ireg=0, bank1=False)
    a.movrr0(0x18, 0x64); a.movrr0(0x19, 0x65); a.ad(0x19, 2)                # P + 512 (via A)
    a.movrr0(0x08, 0x64); a.movrr0(0x09, 0x65); a.ad(0x09, 0xFE)             # P - 512 (via B)
    a.ldw(2, LIST + 1)
    a.label(lp)
    a.ldm(0x5C, 0x5D, ireg=2, bank1=True)                                    # x | B, o
    a.movrr0(0x2A, 0x5C); a.movrr0(0x2C, 0x5D)
    a.movrr(0x57, 0x2A); a.an(0x57, 0x7F); a.movrr0(0x2F, 0x57)              # x
    a.movrr0(0x1D, 0x57); a.addrr(0x57, 0x1D)                                 # 2x
    a.movrr0(0x38, 0x57); a.ld(0x78, LCT >> 8); a.ldm(0x4E, 0x4F, ireg=0, bank1=True)
    a.movrr(0x48, 0x2F); a.ld(0x49, 0)
    for _ in range(2): a.clc(); a.rou(0x48); a.rou(0x49)                     # 4x
    isB, rec = L("fb"), L("fr")
    a.movrr(0x57, 0x2A); a.an(0x57, 0x80); a.jmp(isB, cc="NZ")
    a.addm(0x48, 0x18, 2); a.jmp(rec)
    a.label(isB); a.addm(0x48, 0x08, 2)
    a.label(rec)
    a.an(0x49, 0x07)                                                          # ANG record: lsS, lsC, fx, fz
    a.movrr0(0x38, 0x48); a.movrr0(0x1E, 0x49); a.movrr(0x78, 0x1E); a.ldm(0x04, 0x07, ireg=0, bank1=False)
    mv00(a, 0x28, 0x06); mv00(a, 0x29, 0x07)
    a.movrr(0x57, 0x05); a.movrr0(0x06, 0x57); a.ld0(0x05, 0); a.ld0(0x07, 0)    # (lsS, 0), (lsC, 0)
    gB = L("gb")
    a.movrr(0x57, 0x2A); a.an(0x57, 0x80); a.jmp(gB, cc="NZ")
    for which in ("A", "B"):
        if which == "B": a.label(gB)
        f = 0x29 if which == "A" else 0x28                                    # the direction flag that varies
        f1 = L("f1")
        if which == "A":                                                      # x wall x = 256 at 512 - cz
            a.movrr(0x44, 0x20); a.movrr(0x45, 0x21)
            a.movrr(0x46, 0x10); a.ld(0x47, 0)                                # z = 256 at cx ; fz2: z = 0 at 256 - cx
            a.movrr(0x57, f); a.an(0x57, 1); a.jmp(f1, cc="NZ", neg=True); a.movrr(0x46, 0x11)
        else:                                                                 # z wall z = 0 at cx + 256
            a.movrr(0x46, 0x22); a.movrr(0x47, 0x23)
            a.movrr(0x44, 0x12); a.ld(0x45, 0)                                # x = 256 at cz ; fx2: x = 0 at 256 - cz
            a.movrr(0x57, f); a.an(0x57, 1); a.jmp(f1, cc="NZ", neg=True); a.movrr(0x44, 0x13)
        a.label(f1)
        a.addm(0x44, 0x04, 2); a.addm(0x46, 0x06, 2)
        zs = emit_choose(a); st = L("fst")
        for side in ("x", "z"):
            if side == "z":
                a.label(zs); a.addm(0x46, 0x0E, 2); a.movrr0(0x0E, 0x46); a.movrr0(0x0F, 0x47)
            a.subm(0x4E, 0x0E, 2); emit_lookup16(a, 0x56, 0x4E)              # h2
            if (which, side) == ("A", "x"):                                   # L = 256 + lsS - lsC ; u = o -+ off
                a.movrr(0x46, 0x04); a.ld(0x47, 1); a.subm(0x46, 0x06, 2); lpair, var = 0x46, True
            elif (which, side) == ("A", "z"):                                 # L = LD(fz2 ? o : 256 - o) + lsC - lsS ; u = off
                emit_ldo(a, f, 0x24)
                a.movrr(0x44, 0x06); a.ld(0x45, 0); a.addm(0x44, 0x24, 2); a.subm(0x44, 0x04, 2); lpair, var = 0x44, False
            elif (which, side) == ("B", "x"):                                 # L = LD(fx2 ? o : 256 - o) + lsS - lsC ; u = -off
                emit_ldo(a, f, 0x0E)
                a.movrr(0x46, 0x04); a.ld(0x47, 0); a.addm(0x46, 0x0E, 2); a.subm(0x46, 0x06, 2); lpair, var = 0x46, False
            else:                                                             # L = 256 + lsC - lsS ; u = o -+ off
                a.movrr(0x44, 0x06); a.ld(0x45, 1); a.subm(0x44, 0x04, 2); lpair, var = 0x44, True
            emit_lookup16(a, 0x5D, lpair, base=EXPLW)                          # off (mod 256)
            a.movrr0(0x1E, 0x5D)
            if not var:
                if which == "A": a.movrr(0x5B, 0x1E)
                else: a.ld(0x5B, 0); a.subrr(0x5B, 0x1E)
            else:
                mi, md = L("um"), L("ud")
                a.movrr(0x57, f); a.an(0x57, 1); a.jmp(mi, cc="NZ")
                a.movrr(0x5B, 0x2C); a.addrr(0x5B, 0x1E); a.jmp(md)
                a.label(mi); a.movrr(0x5B, 0x2C); a.subrr(0x5B, 0x1E)
                a.label(md)
            if side == "x": a.jmp(st)
        a.label(st)
        emit_seam(a, 0x56)
        if which == "B": a.xr(0x56, 0x80)
        a.movrr(0x59, 0x2F); a.sb(0x59, 0x81); a.movrr0(0x38, 0x59); a.ld(0x78, OUT3 >> 8); a.st_inc(0x56, 0)
        a.sb(0x6C, 1); a.jmp(lp, cc="NZ"); a.jmp(done)
    a.label(done)


def emit_ldo(a, f, dst):
    """bank0 pair dst = (LD(flag f & 1 ? o : 256 - o), 0); o in bank0 $2C."""
    n, d = L("lo"), L("ld")
    a.movrr(0x57, f); a.an(0x57, 1); a.jmp(n, cc="NZ")
    a.ld(0x57, 0); a.subrr(0x57, 0x2C); a.jmp(d)
    a.label(n); a.movrr(0x57, 0x2C)
    a.label(d)
    a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(dst, dst, ireg=0, bank1=False); a.ld0(dst + 1, 0)


def emit_cast(a):
    """Whole cast for a frame: per-frame LDs, the near pass in at most two quadrant segments, the far pass."""
    a.label("cast")
    for k, (src, neg) in enumerate(((0x14, False), (0x14, True), (0x15, False), (0x15, True))):
        if neg: a.ld(0x57, 0); a.subrr(0x57, src)
        else: a.movrr(0x57, src)
        a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(0x10 + k, 0x10 + k, ireg=0, bank1=False)
    a.ldw(2, OUT - 1); a.ld(0x6F, SW); a.ld(0x6E, 8); a.ld(0x5E, 0); a.ld0(0x2F, 0); a.ld(0x6D, 0); a.ld(0x6B, 0)
    a.ld(0x57, 0); a.ldw(0, PFLAG - 1); a.st_inc(0x57, 0)
    # I1 = ANG2 + P ; quadrant = P >> 9 ; a0 & 127 = (P >> 2) & 127
    a.movrr0(0x39, 0x64); a.movrr0(0x1E, 0x65); a.ld(0x79, ANG2 >> 8); a.addrr(0x79, 0x1E)
    a.movrr0(0x1E, 0x65); a.movrr(0x70, 0x1E); a.clc(); a.rod(0x70); a.an(0x70, 3)
    a.movrr0(0x1E, 0x64); a.movrr(0x48, 0x1E); a.movrr0(0x1E, 0x65); a.movrr(0x49, 0x1E)
    for _ in range(2): a.clc(); a.rod(0x49); a.rod(0x48)
    a.an(0x48, 0x7F); a.movrr0(0x1E, 0x48); a.ld(0x6C, 128); a.subrr(0x6C, 0x1E)   # columns left in this quadrant
    seg, xdone, keep, fin, nw = L("sg"), L("xd"), L("kp"), L("fn"), L("nw")
    a.label(seg)                                                              # $6C = min($6C, $6F); $6F -= $6C
    a.movrr0(0x1E, 0x6F); a.movrr0(0x1D, 0x6C); a.movrr(0x57, 0x1E); a.subrr(0x57, 0x1D); a.jmp(keep, cc="C", neg=True)
    a.movrr(0x6C, 0x1E)
    a.label(keep)
    a.movrr0(0x1D, 0x6C); a.subrr(0x6F, 0x1D)
    for q in range(4):
        a.movrr0(0x1E, 0x70); a.movrr(0x57, 0x1E); a.xr(0x57, q); a.jmp(f"q{q}", cc="NZ", neg=True)
    a.label(xdone)                                                            # a segment is finished
    a.movrr0(0x1E, 0x6F); a.movrr(0x57, 0x1E); a.an(0x57, 0xFF); a.jmp(fin, cc="NZ", neg=True)
    a.sb(0x70, 0xFF); a.an(0x70, 3); a.jmp(nw, cc="NZ")
    a.ld0(0x39, ANG2 & 0xFF); a.ld(0x79, ANG2 >> 8)                          # angle 512 -> 0
    a.label(nw); a.ld(0x6C, 128); a.jmp(seg)
    for q in range(4): emit_near_variant(a, q, xdone)
    a.label(fin)
    a.ld(0x59, 0); a.st_inc(0x59, 2); a.st_inc(0x5E, 2)                     # pad column 95 + last group flag
    emit_far(a)
    a.rtn()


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
    h = Asm(HIGH); emit_cast(h); emit_pdraw(h); emit_avcols(h)
    h.label("avatar"); emit_avatar(h); h.rtn(); h.label("hend")
    high_code = h.assemble(); sub = dict(h.labels)
    assert HIGH + len(high_code) <= WNT, hex(HIGH + len(high_code))
    global LAST_SUB; LAST_SUB = dict(sub)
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
    a.label("C"); a.cal(sub["cast"])
    a.label("cav"); a.cal(sub["avatar"]); a.cal(sub["avcols"])
    a.label("Dr")
    emit_draw(a, sub)
    a.label("B")
    a.jmp("frame")
    code = a.assemble()
    assert KERNEL + len(code) <= COLT, len(code)
    dst = os.path.join(Kn.ROOT, "out", "rom-portal"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(Kn.ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(Kn.ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    blobs = ((KERNEL, code), (HIGH, high_code), (EXPLC - 0x100, tb["explc"]), (EXPLW - 0x100, tb["explw"]), (LDXL, tb["ldxl"]), (LDXH, tb["ldxh"]), (ANG2, tb["ang2"]), (WNT, tb["wnt"]), (ANG, tb["ang"]), (EXPB - 0x100, bytes(0x100)),
             (EXPB, tb["exp"]), (COLT, tb["colt"]), (LDLO, tb["ldlo"]),
             (LCT, tb["lct"]), (GT, tb["G"]), (LET, tb["le"]), (EXPL0 - 0x100, tb["expl"]), (BANDS, tb["bands"]), (ATAN, tb["atan"]), (SZT, tb["szt"])) + tuple(tb["sprblobs"])
    X.wipe(rom1); X.place(rom1, blobs)
    global LAYOUT; LAYOUT = sorted((adr, adr + len(b)) for adr, b in blobs)
    rom1[Kn.HOOK:Kn.HOOK+3] = bytes([0x70, KERNEL >> 8, KERNEL & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), len(high_code), T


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
