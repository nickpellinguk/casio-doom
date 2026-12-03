#!/usr/bin/env python3
"""Native portals: the walkable room plus two linked elliptical portals.

Mirrors portalmodel.py exactly (VIRTUAL: the far view is cast from the eye carried through the portal).
Each frame: keys and movement (kernel), then `cast` (external ROM): the near walls in at most two
quadrant segments (a 95-column view crosses at most one), each split at its corner into single-wall runs.
At a portal column the near pass also casts the far column (from the eye carried through the portal)
and composites the column's 8 band bytes with 8-byte AND/OR ops into slot $80 + x of RAM column-table
pages, its hs becoming $80 | x. Then the avatar and its columns, and `comp` recomposites just the
portal columns the avatar covers.
The drawer is then uniform: one indexed load per byte from the band's page, for every column.

ROM (rom1, firmware blanked as in extrom.py):
  $0000 ANG [lsS, lsC, fx, fz] x 512   $0800 ATAN   $0A00.. avatar sprites [ink x 8, ~mask x 8] per column
  $1300 LCT   $1400 EXP zero prefix  $1500 EXP   $1800 kernel   $2000 COLT (near bytes, band-major)
  $2800 LD   $2C00 G   $2D00 LE lo / $2D80 LE hi   $2E00..$2FFF EXPL ($2F00 + L)   $3400 SZT
  $8000 cast, comp, colinit, avcols, avatar   $9900 + L: EXPL clamped (L -256..511)
  $9C00 + L: EXPL mod 256   $A100/$A200 LDX lo/hi for distance 256 + k   $A300 ANG2 [lsS, 0, lsC, 0] x 512
  $AC00 COLV (8 band bytes per hs)   $B140 HWV ([NOUT, WIN, RIM] x 8 per window height)
  $B740 pointers into COLV / HWV   $B900/$BB00 SPLE/SPLO corner tables
RAM: $4101 hs per column (95, then a pad)   $4280 window height   $4380 far hs
     $4580/$4680 avatar column pointer   $4780 PFLAG   $4480 near hs   $4800 AVLIST
     $4901 + 257b: column-table page for band b (copied near bytes $00-$7F, portal slots $80 + x)
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asm import Asm, CMD, DAT
import extrom as X, logkernel as Kn, logcast as LC, drawkernel as D, game as Gm, portalmodel as PM

KERNEL, COLT, LDLO, LDHI = 0x1800, 0x2000, 0x2800, 0x2900
LCT, GT, LET, EXPL0 = 0x1300, 0x2C00, 0x2D00, 0x2F00
EXPB, ANG = Kn.EXPB, Kn.ANG
ATAN = 0x0800
SPRB = 0x0A00          # avatar sprites: 16 bytes per column: ink x 8 bands, then ~mask x 8
SZT = 0x3400           # per height h: sprite ptr lo (+0), hi (+$40), width (+$80)          # angle steps from log tan: address $0900 + L
OUT2, OUT3, NEARHS = 0x4280, 0x4380, 0x4480   # per column ($80 + x)
AVL, AVH, PFLAG = 0x4580, 0x4680, 0x4780
NHW, NH3 = 0x4180, 0x4880   # per portal column ($80 + x): second window height (0 = none), its far hs
AVLIST = 0x4800             # portal columns the avatar covers: [x] (+1, pre-increment)
# PFLAG: nonzero when any column shows a portal  # per column ($80 + x): avatar sprite column pointer, hi 0 = none
HIGH = 0x8000             # cast, pd, avcols, avatar (external ROM)
WNT = 0x9000              # end of the code region
EXPLC, EXPLW = 0x9900, 0x9C00   # + L (L = -256..511): EXPL clamped at 255 / modulo 256
LDXL, LDXH = 0xA100, 0xA200     # LDX[256 + k]
ANG2 = 0xA300             # [lsS, 0, lsC, 0] per angle
PG = 0x4901               # RAM column-table pages: band b at PG + 257b (near hs 0..$7F, portal slot $80 + x)
COLV, HWV = 0xAC00, 0xB140          # column-major: 8 band bytes per hs; [NOUT, WIN, RIM] x 8 per hw
CPL, CPH, HPL, HPH = 0xB740, 0xB7C0, 0xB840, 0xB880   # pointers into COLV / HWV
KT1, KT2 = 0xBD00, 0xBD40      # numpad: KI on strobe $81 / $82 -> arrow bits
SPLE, SPLO = 0xB900, 0xBB00     # + 256 + LDx - LDz: the corner, as an angle within an even / odd quadrant
OUT = 0x4101             # lo >= 1: comp stores pre-increment from OUT + off - 1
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
            inks, masks = bytearray(), bytearray()
            for b in range(8):
                ink = m = 0
                for w in range(8):
                    y = 8*b + w; bit = (0x8 >> (w % 4)) << (4*(w // 4))
                    if colmask.get(y): m |= bit
                    if colink.get(y): ink |= bit
                inks.append(ink); masks.append(~m & 0xFF)
            spr += inks + masks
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
    colv = bytes(colt[b*256 + hs] for hs in range(128) for b in range(8))
    hwv = bytearray()
    for hw in range(64):
        n = [wnt[b*256 + 0xC0 + hw] for b in range(8)]; w = [wnt[b*256 + 0x80 + hw] for b in range(8)]
        hwv += bytes(n) + bytes(w) + bytes(~(p | q) & 0xFF for p, q in zip(n, w))
    ptrs2 = bytes([(COLV + 8*i) & 0xFF for i in range(128)] + [(COLV + 8*i) >> 8 for i in range(128)]
                  + [(HWV + 24*i) & 0xFF for i in range(64)] + [(HWV + 24*i) >> 8 for i in range(64)])
    g = lambda j: PM.rec(T, j)[1] - PM.rec(T, j)[0]                       # z side iff g < LDx - LDz
    sple = bytes(sum(g(i) < k - 256 for i in range(128)) for k in range(512))          # z-side prefix
    splo = bytes(128 - sum(g(128 + i) < k - 256 for i in range(128)) for k in range(512))   # x-side prefix
    LT, RT, FW, BK = 0x08, 0x10, 0x20, 0x40                                # 8 fwd, 2 back, 4/6 turn, diagonals both
    keys1 = {0x01: FW | LT, 0x02: FW, 0x04: FW | RT, 0x08: LT, 0x20: RT}   # strobe $81: 7 8 9 4 (5) 6
    keys2 = {0x01: BK | LT, 0x02: BK, 0x04: BK | RT}                       # strobe $82: 1 2 3
    kmap = lambda keys, n: bytes(__import__("functools").reduce(lambda v, b: v | keys[b], [b for b in keys if i & b], 0) for i in range(n))
    kt1, kt2 = kmap(keys1, 64), kmap(keys2, 8)
    return T, dict(kt1=kt1, kt2=kt2, sple=sple, splo=splo, colv=colv, hwv=bytes(hwv), ptrs2=ptrs2, explc=explc, explw=explw, ldxl=ldxl, ldxh=ldxh, ang2=bytes(ang2), wnt=bytes(wnt), ang=ang, exp=exp, ldlo=ldlo, lct=lct, colt=colt, G=G, le=le, expl=expl, bands=bands, atan=atan, sprblobs=sprblobs, szt=szt)


_PN = [0]
def prof(a, name):
    """A profiling marker (no code): portal_castprof.py attributes cycles to the last marker."""
    _PN[0] += 1; a.label(f"P_{name}_{_PN[0]}")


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


def side_info(q, side):
    """(u's base register, minus?, portal-eligible?, which portal) for wall `side` in quadrant q."""
    fx, fz = q >= 2, q in (1, 2)
    return (0x15, fz, fx, "B") if side == "x" else (0x14, fx, not fz, "A")


def emit_run(a, q, side, done):
    """A run of $6C columns on wall `side` (with the portal test only on the portal's wall)."""
    emit_near_side(a, q, side, side_info(q, side)[2]); a.jmp(done)


def emit_near_side(a, q, side, portal):
    """One single-wall loop of the near pass: $6C columns on wall `side`, then falls through."""
    fx, fz = q >= 2, q in (1, 2)
    lp = L("nl")
    a.label(lp)
    prof(a, "near: record, LCT, M")
    a.ldm(0x04, 0x07, ireg=1, bank1=False)                                   # lsS, 0, lsC, 0
    a.movrr0(0x38, 0x6D); a.ld(0x78, LCT >> 8); a.ldm(0x4E, 0x4F, ireg=0, bank1=True); a.sb(0x6D, 0xFE)
    if side == "x":                                                           # M = X = LDx + lsS
        a.movrr(0x44, 0x00); a.ld(0x45, 0); a.addm(0x44, 0x04, 2); a.movrr0(0x0E, 0x44); a.movrr0(0x0F, 0x45)
    else:                                                                     # M = Z = LDz + lsC
        a.movrr(0x46, 0x02); a.ld(0x47, 0); a.addm(0x46, 0x06, 2); a.movrr0(0x0E, 0x46); a.movrr0(0x0F, 0x47)
    prof(a, "near: h = EXP[LCT - M]")
    a.subm(0x4E, 0x0E, 2); emit_lookup16(a, 0x56, 0x4E)                      # h
    prof(a, "near: L, off, u")
    if side == "x":                                                           # L = M - lsC
        a.movrr(0x46, 0x0E); a.movrr(0x47, 0x0F); a.subm(0x46, 0x06, 2); lp_ = 0x46
        c, minus, elig, which = side_info(q, side)                            # portal B: x side, fx = 1
    else:                                                                     # L = M - lsS
        a.movrr(0x44, 0x0E); a.movrr(0x45, 0x0F); a.subm(0x44, 0x04, 2); lp_ = 0x44
        c, minus, elig, which = side_info(q, side)                            # portal A: z side, fz = 0
    emit_lookup16(a, 0x5A, lp_, base=EXPLC)                                    # off (clamped at 255)
    a.movrr0(0x1E, 0x5A); a.movrr(0x5B, c); (a.subrr if minus else a.addrr)(0x5B, 0x1E)   # u
    if elig and portal:
        prof(a, "near: portal range test")
        np_ = L("np")
        a.jmp(np_, cc="C")                                                    # hpos off the wall
        a.movrr0(0x1D, 0x5B); a.movrr(0x57, 0x1D); a.sb(0x57, PM.PLO); a.jmp(np_, cc="C")
        a.sb(0x57, 2*PM.RA); a.jmp(np_, cc="C", neg=True)
        a.sb(0x57, (-2*PM.RA) & 0xFF)                                         # u - PLO
        prof(a, "near: portal column bookkeeping")
        emit_portal_col(a, which)
        a.movrr0(0x2C, 0x5C)                                                  # o
        emit_seam(a, 0x56); a.movrr0(0x2D, 0x56)                              # near hs, kept
        emit_far_col(a, q, which)
        emit_comp_col(a)
        stl = L("ps")
        a.jmp(stl)
        a.label(np_)
    prof(a, "near: seam, store, loop")
    emit_seam(a, 0x56)
    if elig and portal: a.label(stl)
    a.st_inc(0x56, 2)
    a.ad(0x2F, 1)
    a.sb(0x6C, 1); a.jmp(lp, cc="NZ")


def emit_near_variant(a, q, xdone):
    """Quadrant q: the walls are fixed, and which one a column hits changes at most once (the
    corner), so SPLIT gives the run lengths and each run is a loop specialised for its wall."""
    fx, fz = q >= 2, q in (1, 2)
    a.label(f"q{q}")
    prof(a, "near: segment split")
    mv00(a, 0x00, 0x10 if fx else 0x11); a.ld0(0x01, 0)
    mv00(a, 0x02, 0x12 if fz else 0x13); a.ld0(0x03, 0)
    base = SPLE if q % 2 == 0 else SPLO
    a.movrr(0x4A, 0x00); a.ld(0x4B, (base >> 8) + 1); a.subm(0x4A, 0x02, 2)  # base + 256 + LDx - LDz
    a.movrr0(0x38, 0x4A); a.movrr0(0x1E, 0x4B); a.movrr(0x78, 0x1E); a.ldm(0x5F, 0x5F, ireg=0, bank1=True)
    zero, have = L("k0"), L("kh")
    a.movrr0(0x1D, 0x69); a.subrr(0x5F, 0x1D); a.jmp(zero, cc="C")          # k1 = T - r ...
    a.movrr0(0x1D, 0x6C); a.movrr0(0x1E, 0x5F); a.movrr(0x57, 0x1E); a.subrr(0x57, 0x1D)
    a.jmp(have, cc="C")
    a.movrr(0x5F, 0x1D); a.jmp(have)                                          # ... at most n
    a.label(zero); a.ld(0x5F, 0)
    a.label(have)
    a.movrr0(0x1D, 0x5F); a.movrr0(0x1E, 0x6C); a.movrr(0x6A, 0x1E); a.subrr(0x6A, 0x1D)   # second run
    a.movrr(0x6C, 0x1D)
    first, second = ("z", "x") if q % 2 == 0 else ("x", "z")
    s2, s3 = L("s2"), L("s3")
    a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp(s2, cc="NZ", neg=True)
    emit_run(a, q, first, s2)
    a.label(s2); prof(a, "near: segment split")
    a.movrr0(0x1D, 0x6A); a.movrr(0x6C, 0x1D); a.movrr(0x57, 0x1D); a.an(0x57, 0xFF); a.jmp(xdone, cc="NZ", neg=True)
    emit_run(a, q, second, xdone)


def emit_portal_col(a, which):
    """Near pass, column x hits portal `which` at u - PLO ($57), S1 pointer in $4E/$4F, hpos in $5B:
    window height and band mask, flags, no avatar yet, and a far-list entry [x | B, 256 - hpos]."""
    a.movrr0(0x38, 0x57); a.ld(0x78, LET >> 8); a.ldm(0x0E, 0x0E, ireg=0, bank1=False)
    a.xr(0x57, 0x80); a.movrr0(0x38, 0x57); a.ldm(0x0F, 0x0F, ireg=0, bank1=False)
    a.addm(0x4E, 0x0E, 2); emit_lookup16(a, 0x58, 0x4E)                      # hw = EXP[S1 + LE[u]]
    a.movrr(0x59, 0x2F); a.sb(0x59, 0x81)                                     # x + $7F (stores pre-increment)
    a.movrr0(0x38, 0x59); a.ld(0x78, OUT2 >> 8); a.st_inc(0x58, 0); a.movrr0(0x2E, 0x58)
    a.ld(0x5A, 1); a.ldw(0, PFLAG - 1); a.st_inc(0x5A, 0)
    a.movrr0(0x1D, 0x5B); a.ld(0x5C, 0); a.subrr(0x5C, 0x1D)                  # o = 256 - hpos
    a.xr(0x56, 0x80)                                                          # flag the column


def emit_far_col(a, q, which):
    """Inline in the near pass, for a column of quadrant q that hits portal `which`: cast it again from the
    eye carried through the portal. The far angle is a +- 128, whose record is this one's (lsC, lsS) and
    whose quadrant (so the one varying direction flag) is fixed by q. o (256 - hpos) in bank0 $2C.
    OUT3[x] = h2 | $40 seam | $80 via B.
    bank0 constants: $10-$13 LD(cx), LD(256-cx), LD(cz), LD(256-cz)  $20/$21 LDX(512 - cz)  $22/$23 LDX(cx + 256)"""
    q2 = (q + (1 if which == "A" else -1)) % 4
    f = q2 in (1, 2) if which == "A" else q2 >= 2                          # A varies fz2, B varies fx2
    prof(a, "far: record, LCT")
    a.movrr(0x59, 0x2F); a.sb(0x59, 0x81); a.movrr0(0x38, 0x59); a.ld(0x78, NHW >> 8); a.ld(0x57, 0); a.st_inc(0x57, 0)
    a.movrr(0x57, 0x04); a.movrr(0x58, 0x06); a.movrr0(0x04, 0x58); a.movrr0(0x06, 0x57)   # (lsS2, 0, lsC2, 0)
    a.movrr0(0x1E, 0x6D); a.movrr(0x57, 0x1E); a.sb(0x57, 2)                  # LCT[x] ($6D is 2x + 2)
    a.movrr0(0x38, 0x57); a.ld(0x78, LCT >> 8); a.ldm(0x4E, 0x4F, ireg=0, bank1=True)
    prof(a, "far: walls X and Z")
    if which == "A":                                                          # x wall x = 256 at 512 - cz
        a.movrr(0x44, 0x20); a.movrr(0x45, 0x21)
        a.movrr(0x46, 0x11 if f else 0x10); a.ld(0x47, 0)                    # z = 256 at cx ; fz2: z = 0 at 256 - cx
    else:                                                                     # z wall z = 0 at cx + 256
        a.movrr(0x46, 0x22); a.movrr(0x47, 0x23)
        a.movrr(0x44, 0x13 if f else 0x12); a.ld(0x45, 0)                    # x = 256 at cz ; fx2: x = 0 at 256 - cz
    a.addm(0x44, 0x04, 2); a.addm(0x46, 0x06, 2)
    prof(a, "far: min and side branch")
    zs = emit_choose(a); st = L("fst")
    for side in ("x", "z"):
        if side == "z":
            a.label(zs); prof(a, "far: min and side branch"); a.addm(0x46, 0x0E, 2); a.movrr0(0x0E, 0x46); a.movrr0(0x0F, 0x47)
        prof(a, "far: h2 = EXP[LCT - M]")
        a.subm(0x4E, 0x0E, 2); emit_lookup16(a, 0x56, 0x4E)                  # h2
        prof(a, "far: L, off, u (seam offset)")
        if (which, side) == ("A", "x"):                                       # L = 256 + lsS - lsC ; u = o -+ off
            a.movrr(0x46, 0x04); a.ld(0x47, 1); a.subm(0x46, 0x06, 2); lpair, var = 0x46, True
        elif (which, side) == ("A", "z"):                                     # L = LD(fz2 ? o : 256 - o) + lsC - lsS ; u = off
            emit_ldo(a, f, 0x24)
            a.movrr(0x44, 0x06); a.ld(0x45, 0); a.addm(0x44, 0x24, 2); a.subm(0x44, 0x04, 2); lpair, var = 0x44, False
        elif (which, side) == ("B", "x"):                                     # L = LD(fx2 ? o : 256 - o) + lsS - lsC ; u = -off
            emit_ldo(a, f, 0x0E)
            a.movrr(0x46, 0x04); a.ld(0x47, 0); a.addm(0x46, 0x0E, 2); a.subm(0x46, 0x06, 2); lpair, var = 0x46, False
        else:                                                                 # L = 256 + lsC - lsS ; u = o -+ off
            a.movrr(0x44, 0x06); a.ld(0x45, 1); a.subm(0x44, 0x04, 2); lpair, var = 0x44, True
        emit_lookup16(a, 0x5D, lpair, base=EXPLW)                              # off (mod 256)
        a.movrr0(0x1E, 0x5D)
        if not var:
            if which == "A": a.movrr(0x5B, 0x1E)
            else: a.ld(0x5B, 0); a.subrr(0x5B, 0x1E)
        else:
            a.movrr(0x5B, 0x2C); (a.subrr if f else a.addrr)(0x5B, 0x1E)
        if (which, side, f) in (("A", "z", False), ("B", "x", True)):         # the wall of the same portal
            prof(a, "far: second portal"); a.cal("nest" + which)
        if side == "x": a.jmp(st)
    a.label(st); prof(a, "far: seam, store")
    emit_seam(a, 0x56)
    if which == "B": a.xr(0x56, 0x80)
    a.movrr(0x59, 0x2F); a.sb(0x59, 0x81); a.movrr0(0x38, 0x59); a.ld(0x78, OUT3 >> 8); a.st_inc(0x56, 0)


def emit_nest(a, which):
    """Subroutine nestA / nestB: the far ray (u in $5B, S2 pointer in $4E/$4F) hit the wall of the portal it
    came through. If it hits the portal itself, NHW[x] = hw2 = EXP[S2 + LE[u - PLO]], and the third cast,
    from the eye carried through twice, (-cx, 512 - cz) for either chain, at angle a + 256 (record (lsS, lsC)),
    walls always x = 256 at LDX(cx + 256) and z = 0 at LDX(512 - cz); NH3[x] = h3 | $40 seam.
    Keeps $56, $5B, $2C, $2F, I1, I2."""
    a.label("nest" + which)
    out = L("no")
    a.movrr0(0x1D, 0x5B); a.movrr(0x57, 0x1D); a.sb(0x57, PM.PLO); a.jmp(out, cc="C")
    a.sb(0x57, 2*PM.RA); a.jmp(out, cc="C", neg=True)
    a.sb(0x57, (-2*PM.RA) & 0xFF)                                             # u - PLO
    a.movrr0(0x38, 0x57); a.ld(0x78, LET >> 8); a.ldm(0x0E, 0x0E, ireg=0, bank1=False)
    a.xr(0x57, 0x80); a.movrr0(0x38, 0x57); a.ldm(0x0F, 0x0F, ireg=0, bank1=False)
    a.addm(0x4E, 0x0E, 2); emit_lookup16(a, 0x58, 0x4E)                      # hw2
    a.movrr(0x59, 0x2F); a.sb(0x59, 0x81); a.movrr0(0x38, 0x59); a.ld(0x78, NHW >> 8); a.st_inc(0x58, 0)
    a.movrr0(0x37, 0x5B)                                                      # keep u
    a.ld(0x57, 0); a.movrr0(0x1D, 0x5B); a.subrr(0x57, 0x1D); a.movrr0(0x36, 0x57)   # o2 = 256 - u
    a.movrr0(0x1E, 0x6D); a.movrr(0x57, 0x1E); a.sb(0x57, 2)                  # LCT[x]
    a.movrr0(0x38, 0x57); a.ld(0x78, LCT >> 8); a.ldm(0x4E, 0x4F, ireg=0, bank1=True)
    a.movrr(0x57, 0x04); a.movrr(0x58, 0x06); a.movrr0(0x04, 0x58); a.movrr0(0x06, 0x57)   # (lsS, 0, lsC, 0)
    a.movrr(0x44, 0x22); a.movrr(0x45, 0x23); a.addm(0x44, 0x04, 2)          # X: x = 256
    a.movrr(0x46, 0x20); a.movrr(0x47, 0x21); a.addm(0x46, 0x06, 2)          # Z: z = 0
    zs = emit_choose(a); st = L("n3")
    for side in ("x", "z"):
        if side == "z":
            a.label(zs); a.addm(0x46, 0x0E, 2); a.movrr0(0x0E, 0x46); a.movrr0(0x0F, 0x47)
        a.subm(0x4E, 0x0E, 2); emit_lookup16(a, 0x58, 0x4E)                  # h3
        if (which, side) == ("A", "x"):                                       # L = 256 + lsS - lsC ; u = o2 - off
            a.movrr(0x46, 0x04); a.ld(0x47, 1); a.subm(0x46, 0x06, 2); lpair = 0x46
        elif (which, side) == ("A", "z"):                                     # L = LD(o2) + lsC - lsS ; u = off
            a.movrr(0x57, 0x36); a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(0x24, 0x24, ireg=0, bank1=False); a.ld0(0x25, 0)
            a.movrr(0x44, 0x06); a.ld(0x45, 0); a.addm(0x44, 0x24, 2); a.subm(0x44, 0x04, 2); lpair = 0x44
        elif (which, side) == ("B", "x"):                                     # L = LD(u) + lsS - lsC ; u = -off
            a.movrr(0x57, 0x37); a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(0x0E, 0x0E, ireg=0, bank1=False); a.ld0(0x0F, 0)
            a.movrr(0x46, 0x04); a.ld(0x47, 0); a.addm(0x46, 0x0E, 2); a.subm(0x46, 0x06, 2); lpair = 0x46
        else:                                                                 # L = 256 + lsC - lsS ; u = o2 + off
            a.movrr(0x44, 0x06); a.ld(0x45, 1); a.subm(0x44, 0x04, 2); lpair = 0x44
        emit_lookup16(a, 0x5D, lpair, base=EXPLW); a.movrr0(0x1E, 0x5D)
        if (which, side) == ("A", "x"): a.movrr(0x5B, 0x36); a.subrr(0x5B, 0x1E)
        elif (which, side) == ("A", "z"): a.movrr(0x5B, 0x1E)
        elif (which, side) == ("B", "x"): a.ld(0x5B, 0); a.subrr(0x5B, 0x1E)
        else: a.movrr(0x5B, 0x36); a.addrr(0x5B, 0x1E)
        if side == "x": a.jmp(st)
    a.label(st)
    emit_seam(a, 0x58)
    a.movrr(0x59, 0x2F); a.sb(0x59, 0x81); a.movrr0(0x38, 0x59); a.ld(0x78, NH3 >> 8); a.st_inc(0x58, 0)
    a.movrr(0x5B, 0x37)
    a.label(out)
    a.rtn()


def emit_nestcomp(a):
    """Subroutine nest: far bytes F (bank0 $08-$0F) of column x (bank0 $35) take in the portal seen through
    the portal, if any: F = F & NOUT2 | RIM2 | COLV[h3] & WIN2."""
    a.label("nest")
    out = L("nc")
    a.ldw(0, NHW); a.ld_ro(0x57, 0x35); a.an(0x57, 0xFF); a.jmp(out, cc="NZ", neg=True)
    a.movrr0(0x36, 0x57)
    a.ldw(0, NH3); a.ld_ro(0x57, 0x35); a.movrr0(0x37, 0x57)
    emit_colptr(a, 0x36, HPL, HPH)
    a.ldm(0x40, 0x47, ireg=0, bank1=True); a.andm0(0x08, 0x40)               # NOUT2
    a.ldm(0x18, 0x1F, ireg=0, bank1=False)                                    # WIN2
    a.ldm(0x40, 0x47, ireg=0, bank1=True); a.orm0(0x08, 0x40)                # RIM2
    emit_colptr(a, 0x37, CPL, CPH); a.ldm(0x40, 0x47, ireg=0, bank1=True)
    a.andm(0x40, 0x18); a.orm0(0x08, 0x40)
    a.label(out)
    a.rtn()


def emit_ldo(a, f, dst):
    """bank0 pair dst = (LD(f ? o : 256 - o), 0); o in bank0 $2C."""
    if f: a.movrr(0x57, 0x2C)
    else: a.ld(0x57, 0); a.subrr(0x57, 0x2C)
    a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(dst, dst, ireg=0, bank1=False); a.ld0(dst + 1, 0)


def emit_cast(a):
    """Whole cast for a frame: per-frame LDs, the near pass in at most two quadrant segments, the far pass."""
    a.label("cast")
    for k, (src, neg) in enumerate(((0x14, False), (0x14, True), (0x15, False), (0x15, True))):
        if neg: a.ld(0x57, 0); a.subrr(0x57, src)
        else: a.movrr(0x57, src)
        a.movrr0(0x38, 0x57); a.ld(0x78, LDLO >> 8); a.ldm(0x10 + k, 0x10 + k, ireg=0, bank1=False)
    for neg, pair in ((True, 0x20), (False, 0x22)):                          # far walls: LDX(512 - cz), LDX(cx + 256)
        if neg: a.ld(0x57, 0); a.subrr(0x57, 0x15)
        else: a.movrr(0x57, 0x14)
        a.movrr0(0x38, 0x57); a.ld(0x78, LDXL >> 8); a.ldm(pair, pair, ireg=0, bank1=False)
        a.movrr0(0x38, 0x57); a.ld(0x78, LDXH >> 8); a.ldm(pair + 1, pair + 1, ireg=0, bank1=False)
    a.ldw(2, OUT - 1); a.ld(0x6F, SW); a.ld0(0x2F, 0); a.ld(0x6D, 0)
    a.ld(0x57, 0); a.ldw(0, PFLAG - 1); a.st_inc(0x57, 0)
    # I1 = ANG2 + P ; quadrant = P >> 9 ; a0 & 127 = (P >> 2) & 127
    a.movrr0(0x39, 0x64); a.movrr0(0x1E, 0x65); a.ld(0x79, ANG2 >> 8); a.addrr(0x79, 0x1E)
    a.movrr0(0x1E, 0x65); a.movrr(0x70, 0x1E); a.clc(); a.rod(0x70); a.an(0x70, 3)
    a.movrr0(0x1E, 0x64); a.movrr(0x48, 0x1E); a.movrr0(0x1E, 0x65); a.movrr(0x49, 0x1E)
    for _ in range(2): a.clc(); a.rod(0x49); a.rod(0x48)
    a.an(0x48, 0x7F); a.movrr0(0x1E, 0x48); a.ld(0x6C, 128); a.subrr(0x6C, 0x1E)   # columns left in this quadrant
    prof(a, "setup and segment dispatch")
    seg, xdone, keep, fin, nw = L("sg"), L("xd"), L("kp"), L("fn"), L("nw")
    a.label(seg)                                                              # $6C = min($6C, $6F); $6F -= $6C
    a.ld(0x69, 128); a.movrr0(0x1D, 0x6C); a.subrr(0x69, 0x1D)              # r = first angle within the quadrant
    a.movrr0(0x1E, 0x6F); a.movrr0(0x1D, 0x6C); a.movrr(0x57, 0x1E); a.subrr(0x57, 0x1D); a.jmp(keep, cc="C", neg=True)
    a.movrr(0x6C, 0x1E)
    a.label(keep)
    a.movrr0(0x1D, 0x6C); a.subrr(0x6F, 0x1D)
    for q in range(4):
        a.movrr0(0x1E, 0x70); a.movrr(0x57, 0x1E); a.xr(0x57, q); a.jmp(f"q{q}", cc="NZ", neg=True)
    a.label(xdone); prof(a, "setup and segment dispatch")                                                           # a segment is finished
    a.movrr0(0x1E, 0x6F); a.movrr(0x57, 0x1E); a.an(0x57, 0xFF); a.jmp(fin, cc="NZ", neg=True)
    a.sb(0x70, 0xFF); a.an(0x70, 3); a.jmp(nw, cc="NZ")
    a.ld0(0x39, ANG2 & 0xFF); a.ld(0x79, ANG2 >> 8)                          # angle 512 -> 0
    a.label(nw); a.ld(0x6C, 128); a.jmp(seg)
    for q in range(4): emit_near_variant(a, q, xdone)
    a.label(fin); prof(a, "setup and segment dispatch")
    a.ld(0x59, 0); a.st_inc(0x59, 2)                                         # pad column 95
    a.rtn()


# ---------------- drawer with portal compositing ----------------
def emit_draw(a):
    """One band loop (8 bands), uniform: per group of 8 columns, LDM 8 hs, then one indexed load per byte
    from this band's RAM column-table page (portal columns read their composite at $80 + x)."""
    a.ld0(0x1F, PG >> 8); a.ld(0x5C, 1)                      # page hi, band bit (bank1)
    D.gfx_cmd(a, 0)
    bl, nb4 = L("bl"), L("nb4")
    a.label(bl)
    a.movrr(0x57, 0x1F); a.an(0x57, 0x07); a.xr(0x57, ((PG >> 8) + 4) & 7); a.jmp(nb4, cc="NZ")
    D.gfx_cmd(a, 1)                                           # band 4: switch LCD bank
    a.label(nb4)
    a.ldw(1, OUT); a.movrr(0x78, 0x1F)
    a.movrr(0x57, 0x1F); a.sb(0x57, (PG >> 8) - 1); a.movrr0(0x38, 0x57)   # lo = b + 1
    a.ld(0x47, 12)
    lp = L("dr")
    a.label(lp)
    a.ldm(0x08, 0x0F, ireg=1, bank1=False)                                   # hs x 8 (bank 0)
    for k in range(8):
        a.ld_ro(0x48 + k, 0x08 + k)
    a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp(lp, cc="NZ")
    a.ad(0x1F, 1); a.clc(); a.rou(0x5C); a.jmp(bl, cc="C", neg=True)


def emit_colinit(a):
    """Once: copy COLT's near bytes (hs 0..$7F) of each band into the RAM column-table pages."""
    a.label("colinit")
    a.ldw(1, COLT); a.ld(0x50, 0)
    bl, gl = L("ib"), L("ig")
    a.label(bl)
    a.movrr0(0x38, 0x50); a.movrr(0x78, 0x1F)                # pre-increment: lo b, hi $49 + b
    a.ld(0x51, 16)
    a.label(gl)
    a.ldm(0x48, 0x4F, ireg=1, bank1=True)
    for k in range(8): a.st_inc(0x48 + k, 0)
    a.sb(0x51, 1); a.jmp(gl, cc="NZ")
    a.ld0(0x39, 0); a.sb(0x79, 0xFF)                          # next COLT page
    a.sb(0x50, 0xFF); a.ad(0x1F, 1)
    a.movrr(0x57, 0x1F); a.xr(0x57, (PG >> 8) + 8); a.jmp(bl, cc="NZ")
    a.rtn()


HALT = False
def emit_colptr(a, idx, tl, th):
    """I0 = pointer table entry (lo at tl, hi at th) for bank0 index idx."""
    a.ldw(0, tl); a.ld_ro(0x57, idx); a.ldw(0, th); a.ld_ro(0x78, idx); a.movrr0(0x38, 0x57)


def emit_scatter(a, x0, r):
    """Store bank1 r..r+7 in slot $80 + x of the 8 column-table pages (stride 257); x in bank0 x0."""
    a.movrr(0x57, x0); a.sb(0x57, 0x80); a.movrr0(0x38, 0x57); a.ld(0x78, PG >> 8)   # pre-inc to PG + $80 + x
    a.st_inc(r, 0)
    for k in range(1, 8): a.sb(0x78, 0xFF); a.st_inc(r + k, 0)


def emit_comp_col(a):
    """Inline after the far column: composite portal column x (no avatar yet) with array ops,
    (near & NOUT) | (far & WIN) | RIM, into slot $80 + x; hs to store becomes $80 | x.
    Near hs in bank0 $2D, hw in $2E, far hs in $56. Keeps near hs in NEARHS for the avatar pass."""
    prof(a, "comp: inline composite")
    a.movrr(0x59, 0x2D); a.an(0x59, 0x7F); a.movrr0(0x2D, 0x59)               # near hs
    a.movrr(0x57, 0x2F); a.sb(0x57, 0x81); a.movrr0(0x38, 0x57); a.ld(0x78, NEARHS >> 8); a.st_inc(0x59, 0)
    a.an(0x56, 0x7F); a.movrr0(0x2B, 0x56)                                    # far hs
    emit_colptr(a, 0x2D, CPL, CPH); a.ldm(0x48, 0x4F, ireg=0, bank1=True)    # R = near
    emit_colptr(a, 0x2B, CPL, CPH); a.ldm(0x08, 0x0F, ireg=0, bank1=False)   # F = far (bank 0)
    mv00(a, 0x35, 0x2F); a.cal("nest")
    emit_colptr(a, 0x2E, HPL, HPH)
    a.ldm(0x18, 0x1F, ireg=0, bank1=False); a.ldm(0x40, 0x47, ireg=0, bank1=True)   # NOUT, WIN
    a.andm(0x48, 0x18); a.andm0(0x08, 0x40)
    a.ldm(0x18, 0x1F, ireg=0, bank1=False); a.orm(0x48, 0x18); a.orm(0x48, 0x08)    # RIM
    emit_scatter(a, 0x2F, 0x48)
    a.movrr(0x56, 0x2F); a.xr(0x56, 0x80)


def emit_comp(a):
    """After avcols: recomposite the portal columns the avatar covers (AVLIST), with
    (near & NOUT) | ((far & ~mask | ink) & WIN) | RIM."""
    a.label("comp")
    done, lp = L("cd"), L("cl")
    a.movrr(0x6C, 0x3A); a.sb(0x6C, AVLIST & 0xFF); a.jmp(done, cc="NZ", neg=True)   # entries
    a.ldw(2, AVLIST + 1)
    a.label(lp)
    a.ldm(0x5C, 0x5C, ireg=2, bank1=True); a.movrr0(0x30, 0x5C)                # x
    a.ldw(0, NEARHS); a.ld_ro(0x59, 0x30); a.movrr0(0x32, 0x59)
    a.ldw(0, OUT2); a.ld_ro(0x5A, 0x30); a.movrr0(0x33, 0x5A)                  # hw
    a.ldw(0, OUT3); a.ld_ro(0x5B, 0x30); a.an(0x5B, 0x7F); a.movrr0(0x34, 0x5B)   # far hs
    emit_colptr(a, 0x32, CPL, CPH); a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    emit_colptr(a, 0x34, CPL, CPH); a.ldm(0x08, 0x0F, ireg=0, bank1=False)
    mv00(a, 0x35, 0x30); a.cal("nest")
    a.ldw(0, AVH); a.ld_ro(0x5B, 0x30)
    a.ldw(0, AVL); a.ld_ro(0x57, 0x30); a.movrr0(0x38, 0x57); a.movrr0(0x1E, 0x5B); a.movrr(0x78, 0x1E)
    a.ldm(0x40, 0x47, ireg=0, bank1=True); a.ldm(0x50, 0x57, ireg=0, bank1=True)   # ink, ~mask
    a.andm0(0x08, 0x50); a.orm0(0x08, 0x40)
    emit_colptr(a, 0x33, HPL, HPH)
    a.ldm(0x18, 0x1F, ireg=0, bank1=False); a.ldm(0x40, 0x47, ireg=0, bank1=True)
    a.andm(0x48, 0x18); a.andm0(0x08, 0x40)
    a.ldm(0x18, 0x1F, ireg=0, bank1=False); a.orm(0x48, 0x18); a.orm(0x48, 0x08)
    emit_scatter(a, 0x30, 0x48)
    a.sb(0x6C, 1); a.jmp(lp, cc="NZ")
    a.label(done)
    a.rtn()


def emit_avcols(a):
    """Once per frame, after avatar: for each column t of each visible avatar sprite, x = sx + t,
    if x < 95 and column x's far view comes through the matching portal, AV[x] = ptr + 16t.
    (Portal columns' AVH was zeroed by the cast; other columns' entries are never read.)"""
    a.label("avcols")
    a.ldw(2, AVLIST)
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
        a.st_inc(0x41, 2)                                                    # to AVLIST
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
    h = Asm(HIGH); emit_cast(h); emit_nest(h, "A"); emit_nest(h, "B"); emit_nestcomp(h); emit_comp(h); emit_colinit(h); emit_avcols(h)
    h.label("avatar"); emit_avatar(h); h.rtn(); h.label("hend")
    high_code = h.assemble(); sub = dict(h.labels)
    assert HIGH + len(high_code) <= EXPLC - 0x100, hex(HIGH + len(high_code))
    global LAST_SUB; LAST_SUB = dict(sub)
    a = Asm(KERNEL)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    p0 = 4*((yaw0 - MID) % NA)
    a.ld(0x64, p0 & 0xFF); a.ld(0x65, p0 >> 8)
    a.ld0(0x14, cx0); a.ld0(0x15, cz0)
    a.ld0(0x1F, PG >> 8); a.cal(sub["colinit"])
    a.label("frame"); a.label("A")
    a.ld0(0x0C, 4*Gm.TURN); a.ld0(0x0D, 0)
    a.pst("KO", 0x44); a.gst_ki(0x45)                         # arrows: left $08, right $10, up $20, down $40
    for ko, mask, tab in ((0x81, 0x3F, KT1), (0x82, 0x07, KT2)):          # numpad keys, as arrow bits
        a.pst("KO", ko); a.gst_ki(0x46); a.an(0x46, mask)
        if tab & 0xFF: a.xr(0x46, tab & 0xFF)                                # table offset (disjoint bits)
        a.movrr0(0x38, 0x46); a.ld(0x78, tab >> 8); a.ldm(0x47, 0x47, ireg=0, bank1=True)
        a.movrr0(0x1E, 0x47); a.orrr(0x45, 0x1E)
    a.movrr0(0x17, 0x45)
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
    a.label("cav"); a.cal(sub["avatar"]); a.cal(sub["avcols"]); a.label("cmp"); a.cal(sub["comp"])
    a.label("Dr")
    emit_draw(a)
    a.label("B")
    if HALT: a.label("halt"); a.jmp("halt")                  # tests: freeze after one full frame
    a.jmp("frame")
    code = a.assemble()
    assert KERNEL + len(code) <= COLT, len(code)
    dst = os.path.join(Kn.ROOT, "out", "rom-portal"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(Kn.ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(Kn.ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    blobs = ((KERNEL, code), (HIGH, high_code), (EXPLC - 0x100, tb["explc"]), (EXPLW - 0x100, tb["explw"]), (LDXL, tb["ldxl"]), (LDXH, tb["ldxh"]), (ANG2, tb["ang2"]), (COLV, tb["colv"]), (HWV, tb["hwv"]), (CPL, tb["ptrs2"]), (KT1, tb["kt1"]), (KT2, tb["kt2"]), (SPLE, tb["sple"]), (SPLO, tb["splo"]), (ANG, tb["ang"]), (EXPB - 0x100, bytes(0x100)),
             (EXPB, tb["exp"]), (COLT, tb["colt"]), (LDLO, tb["ldlo"]),
             (LCT, tb["lct"]), (GT, tb["G"]), (LET, tb["le"]), (EXPL0 - 0x100, tb["expl"]), (ATAN, tb["atan"]), (SZT, tb["szt"])) + tuple(tb["sprblobs"])
    X.wipe(rom1); X.place(rom1, blobs)
    global LAYOUT; LAYOUT = sorted((adr, adr + len(b)) for adr, b in blobs)
    rom1[Kn.HOOK:Kn.HOOK+3] = bytes([0x70, KERNEL >> 8, KERNEL & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code), len(high_code), T


def run(script, shot, pose=None):
    global HALT; HALT = not script
    pose = pose or (Gm.CX0, Gm.CZ0, Gm.YAW0)
    labels, dst, cs, ss, T = build(*pose)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}",
               BENCH_REGS="14,15,64,65", BENCH_RAM=f"{OUT & 0xFF00:04X},800")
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
             (40, 128, 384), (128, 200, 10), (136, 232, 448), (16, 112, 448), (16, 88, 416), (136, 232, 416)]
    allok = True; shots = []
    for n, pose in enumerate(poses):
        shot = f"/tmp/claude-0/portal{n}.pgm"
        cyc, rd, ram, cs, ss, T = run("", shot, pose)
        cx, cz = rd[0x14], rd[0x15]; P = rd[0x64] | (rd[0x65] << 8); yaw = (P//4 + MID) % NA
        cols = PM.frame(cx, cz, yaw, T)
        bad = 0
        for x, (h1, s1, por) in enumerate(cols):
            hs = ram[1 + x]; want = 0x80 | x if por else h1 | (0x40 if s1 == 'z' else 0)
            if hs != want: bad += 1; continue
            if por:
                hw, h2, s2 = por[:3]
                if ram[0x180 + x] != hw or ram[0x280 + x] != (h2 | (0x40 if s2 == 'z' else 0) | (0x80 if por[3] == 'B' else 0)): bad += 1
                nest = por[4]
                if ram[0x80 + x] != (nest[0] if nest else 0): bad += 1
                elif nest and ram[0x780 + x] != nest[1] | (0x40 if nest[2] == 'z' else 0): bad += 1
        got = D.read_pgm(shot); want = PM.image(cols, PM.avatar(cx, cz, yaw, T))
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(95))
        allok &= bad == 0 and diff == 0; shots.append(shot)
        npor = sum(c[2] is not None for c in cols)
        print(f"pose {pose}: {npor:2d} portal cols, column data mismatches {bad}, pixel diffs {diff}, "
              f"frame {cyc} cyc = {910000/cyc:.1f} fps")
    from PIL import Image
    sheet = Image.new("L", (96*3*4 + 24, 64*3*3 + 16), 255)
    for n, sh in enumerate(shots):
        sheet.paste(Image.open(sh).convert("L").resize((288, 192)), ((n % 4)*296, (n // 4)*200))
    sheet.save(os.path.join(Kn.ROOT, "docs", "portal_frames.png"))
    print(f"main {cs} bytes + portal routines {ss} bytes; all exact: {allok}")
