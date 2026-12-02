#!/usr/bin/env python3
"""Native run-length floor (block at $3900), mirroring zfloor.py exactly.
Called after the walls are rendered into the bitmap, before the LCD copy."""
import math
import native as N                                   # (sets up the import paths)
from asm import Asm
from mac import *
import zfloor as FZ, zfix as M
from native import isneg, neg16

FLOOR = 0x3900
WBA = 0x5400                                         # RAM: wall bottom row per column
GWRAM = 0x5480                                       # RAM: this row's GW per family
# bank-0 registers (floor only)
PF, PR, YR, CD = 0x04, 0x06, 0x08, 0x09
U0, F0, SS, RY, S3 = 0x0A, 0x0C, 0x0D, 0x0E, 0x0F
BB, X4, X0R, W4, GG0 = 0x10, 0x12, 0x14, 0x16, 0x17
STP, GGV, XX = 0x18, 0x1A, 0x1F
LST, LCN, IDX, LPT = 0x20, 0x22, 0x23, 0x24
QQ, Q1, PG, NM = 0x26, 0x28, 0x2A, 0x2B
TA, TB = 0x2C, 0x2E
XS, XE, XC, RR = 0x30, 0x32, 0x34, 0x35
GWR = 0x36
KV = 0x75                                            # bank 1: view 0..11 (from the pose)


def tables():
    """Data blobs (name -> bytes) for the floor."""
    FZ.TAB = FZ.TAB or FZ.tables(); T = FZ.TAB; out = {}
    qlo = bytes((n * n // 4) & 0xFF for n in range(512)); qhi = bytes((n * n // 4) >> 8 for n in range(512))
    out["QLO"], out["QHI"] = qlo, qhi
    out["RECIP"] = bytes(FZ.RECIP4[w] for w in range(128))
    vc = bytearray()
    for k in range(12):
        cd, cs = FZ.view_consts(k)
        for v in cs: vc += bytes([v & 0xFF, (v >> 8) & 0xFF])
    out["VIEWC"] = bytes(vc)
    # per (cd, row): DR(2) U0(2) S S3 GW0(2) GW1(2) GW2(2) = 12 bytes
    rec = bytearray()
    for cd in (0, 1):
        for y in FZ.ROWS_:
            rt = T[cd]["rows"][y]
            rec += bytes([rt["DR"] & 0xFF, rt["DR"] >> 8, rt["U0"] & 0xFF, rt["U0"] >> 8, rt["S"], rt["S"] // 3])
            for r in range(3): g = T[cd]["GW"][r][y]; rec += bytes([g & 0xFF, g >> 8])
    out["ROWREC"] = bytes(rec)
    # per row (both): RY, page, ~mask, BN(2), BF(2) (BN/BF for direction 0)
    rr = bytearray()
    for y in FZ.ROWS_:
        rt = T[0]["rows"][y]
        rr += bytes([rt["RY"], N.BM + (y >> 3), ~M.lcd_bits(1 << (y & 7)) & 0xFF,
                     rt["BN"] & 0xFF, rt["BN"] >> 8, rt["BF"] & 0xFF, rt["BF"] >> 8, 0])
    out["ROWY"] = bytes(rr)
    # families: X0 (2) and the dash sign per (cd, r): 3 bytes
    fm = bytearray()
    for cd in (0, 1):
        for r in range(3):
            x0 = T[cd]["X0"][r] or 0; fm += bytes([x0 & 0xFF, (x0 >> 8) & 0xFF, 1 if T[cd]["GW"][r]["s"] > 0 else 0])
    out["FAMS"] = bytes(fm)
    # crossing lists: (u, r << 6 | g) per entry; pointers (lo, hi, count) per (cd, phase)
    lists, ptr = bytearray(), []
    for cd in (0, 1):
        for p in range(FZ.PH):
            ptr.append((len(lists), len(T[cd]["ph"][p])))
            for u, r, g in T[cd]["ph"][p]: lists += bytes([u, (r << 6) | g])
    out["XLIST"] = bytes(lists); out["_ptr"] = ptr
    # far grey (rows 32..38 of band 4): the white pixels per column phase, and rows from wb down
    out["GREYW"] = bytes(M.lcd_bits(sum(1 << r for r in range(7) if FZ.GREYROW[(32 + r) % 4][x] == 0)) for x in range(4))
    out["MFROM"] = bytes(M.MASKFROM)
    return out


def emit_floor(a, ad):
    W, H, HOR = 95, 63, 31
    a.label("FLOOR")
    # ---------------- along / across positions: (px C1 + py C2) >> 12
    a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D)
    for _ in range(3): a.clc(); a.rou(0x57)                              # 8k
    a.sb(0x57, (256 - (ad["VIEWC"] & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, ad["VIEWC"] >> 8)
    a.ldm(0x48, 0x4F, ireg=0, bank1=True)                               # CA CB CR CS
    for dst, cx, cy in ((PF, 0x48, 0x4A), (PR, 0x4C, 0x4E)):
        for r in range(4): a.ld(0x50 + r, 0)
        for p, c in ((N.PX, cx), (N.PY, cy)):
            mov16(a, TA, p); a.movrr0(TB, c); a.movrr0(TB + 1, c + 1)
            a.cal("FM16")
        a.movrr0(0x1D, 0x53); a.movrr(0x5C, 0x1D); a.an(0x5C, 0x80)
        for _ in range(4): a.pstfl(0x5C); a.rod(0x53); a.rod(0x52); a.rod(0x51)
        a.movrr0(dst, 0x51); a.movrr0(dst + 1, 0x52)
    a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D); a.an(0x57, 1); a.movrr0(CD, 0x57)
    # ---------------- wall bottoms, and the far grey (rows 32..38)
    a.ld0(XX, 0); a.ld(0x5E, W)
    a.label("wb_lp")
    N.load_at(a, N.COV >> 8, XX, 0x56); a.ld(0x69, H); a.an(0x56, 0xFF); a.jmp("wb_st", cc="NZ", neg=True)
    N.load_at(a, N.COLH >> 8, XX, 0x6A)                                # h
    a.movrr0(0x38, 0x6A); a.ld(0x78, N.HIDX >> 8); a.ldm(0x6B, 0x6B, ireg=0, bank1=True)   # k
    a.movrr0(0x1D, 0x6A); a.movrr(0x57, 0x1D); a.sb(0x57, M.GREY_BELOW); a.jmp("wb_g", cc="C")
    a.movrr0(0x1D, 0x6B); a.movrr(0x57, 0x1D); a.sb(0x57, 52); a.jmp("wb_a", cc="C")
    a.movrr0(0x1D, 0x6B); a.movrr(0x57, 0x1D); a.sb(0x57, 84); a.jmp("wb_b", cc="C")
    a.movrr0(0x1D, 0x6B); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D)
    a.sb(0x57, 208); a.jmp("wb_h")                                      # 4k - 208
    a.label("wb_b"); a.movrr0(0x1D, 0x6B); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.sb(0x57, 40); a.jmp("wb_h")
    a.label("wb_a"); a.movrr0(0x1D, 0x6B); a.movrr(0x57, 0x1D); a.sb(0x57, 0xF4); a.jmp("wb_h")   # k + 12
    a.label("wb_g"); a.movrr0(0x1D, 0x6A); a.movrr(0x57, 0x1D)
    a.label("wb_h")                                                     # wb = min(63, 32 + hr/2)
    a.clc(); a.rod(0x57); a.sb(0x57, 0xE0)
    a.movrr0(0x1D, 0x57); a.movrr(0x69, 0x1D); a.sb(0x57, H); a.jmp("wb_st", cc="C"); a.ld(0x69, H)
    a.label("wb_st")
    N.store_at(a, WBA >> 8, XX, 0x69)
    # grey: clear the white dots of rows max(wb, 32)..38 in band 4
    a.movrr0(0x1D, 0x69); a.movrr(0x57, 0x1D); a.sb(0x57, 39); a.jmp("wb_n", cc="C", neg=True)
    a.movrr0(0x1D, 0x69); a.movrr(0x57, 0x1D); a.sb(0x57, 32)
    a.sb(0x57, (256 - (ad["MFROM"] & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, ad["MFROM"] >> 8)
    a.ldm(0x6B, 0x6B, ireg=0, bank1=True)
    a.movrr(0x57, XX); a.an(0x57, 3); a.sb(0x57, (256 - (ad["GREYW"] & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
    a.ld(0x78, ad["GREYW"] >> 8); a.ldm(0x6C, 0x6C, ireg=0, bank1=True)
    a.movrr0(0x1D, 0x6C); a.andrr(0x6B, 0x1D); a.inv(0x6B)              # keep mask
    a.movrr(0x57, XX); a.sb(0x57, 0xFF); a.movrr0(0x39, 0x57); a.ld(0x79, N.BM + 4); a.ldm(0x6C, 0x6C, ireg=1, bank1=True)
    a.movrr0(0x1D, 0x6B); a.andrr(0x6C, 0x1D)
    a.movrr(0x57, XX); a.movrr0(0x3A, 0x57); a.ld(0x7A, N.BM + 4); a.st_inc(0x6C, 2)
    a.label("wb_n")
    a.movrr(0x57, XX); a.sb(0x57, 0xFF); a.movrr0(XX, 0x57)
    a.sb(0x5E, 1); a.jmp("wb_lp", cc="NZ")
    # ---------------- rows 39..62
    a.ld0(YR, FZ.Y0); a.ld(0x6E, len(FZ.ROWS_))
    a.label("rw_lp")
    # per-row record (both directions): RY, page, ~mask, BN, BF
    a.movrr(0x57, YR); a.sb(0x57, FZ.Y0)
    for _ in range(3): a.clc(); a.rou(0x57)                              # 8 (y - Y0)
    a.sb(0x57, (256 - (ad["ROWY"] & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, ad["ROWY"] >> 8)
    a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    for src, dst in ((0x48, RY), (0x49, PG), (0x4A, NM), (0x4B, QQ), (0x4C, QQ + 1), (0x4D, Q1), (0x4E, Q1 + 1)):
        a.movrr0(dst, src)
    # per (direction, row) record: DR U0 S S3 GW0 GW1 GW2, at ROWREC + 288 cd + 12 (y - Y0)
    a.movrr(0x58, YR); a.sb(0x58, FZ.Y0); a.ld(0x59, 0)
    for _ in range(2): a.clc(); a.rou(0x58); a.rou(0x59)               # 4r
    a.movrr0(TB, 0x58); a.movrr0(TB + 1, 0x59)
    a.clc(); a.rou(0x58); a.rou(0x59)                                   # 8r
    a.movrr0(TA, 0x58); a.movrr0(TA + 1, 0x59); add16(a, TA, TB)        # 12r
    nc = L("rc"); test8(a, CD); a.jmp(nc, cc="NZ", neg=True); add16i(a, TA, 288, k=TB)
    a.label(nc); add16i(a, TA, ad["ROWREC"], k=TB)
    a.movrr(0x57, TA); a.movrr0(0x38, 0x57); a.movrr(0x57, TA + 1); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.ldm(0x50, 0x53, ireg=0, bank1=True)
    # phase, across offset
    a.movrr0(0x1D, 0x48); a.movrr(0x57, PF); a.addrr(0x57, 0x1D)        # (PF + DR) & $FF
    for _ in range(3): a.clc(); a.rod(0x57)                             # >> 3: phase 0..31
    a.movrr0(0x1C, 0x57)                                                # phase (bank0 $1C... used at once)
    a.movrr0(U0, 0x4A); a.movrr0(U0 + 1, 0x4B); add16(a, U0, PR); mov8(a, F0, U0)
    a.movrr0(SS, 0x4C); a.movrr0(S3, 0x4D)
    a.ldw(2, GWRAM - 1)                                                # GW per family -> RAM
    for r in (0x4E, 0x4F, 0x50, 0x51, 0x52, 0x53): a.st_inc(r, 2)
    # crossing list for (cd, phase): PHPTR (page-aligned) + 3 (32 cd + phase) -> lo, hi, count
    a.movrr(0x57, CD)
    for _ in range(5): a.clc(); a.rou(0x57)                             # 32 cd
    a.addrr(0x57, 0x1C); a.movrr0(0x1D, 0x57); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D)
    a.movrr0(0x38, 0x57); a.ld(0x78, ad["PHPTR"] >> 8)
    a.ldm(0x48, 0x4A, ireg=0, bank1=True)
    a.movrr0(LST, 0x48); a.movrr0(LST + 1, 0x49); a.movrr0(LCN, 0x4A)
    test8(a, LCN); a.jmp("rw_along", cc="NZ", neg=True)
    # first entry with u >= f0
    a.ld0(IDX, 0); mov16(a, LPT, LST)
    a.label("fs_lp")
    a.movrr(0x57, IDX); a.subrr(0x57, LCN); a.jmp("fs_dn", cc="C", neg=True)     # idx == count: none
    a.movrr(0x57, LPT); a.movrr0(0x38, 0x57); a.movrr(0x57, LPT + 1); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ldm(0x69, 0x69, ireg=0, bank1=True)
    a.movrr0(0x1D, 0x69); a.movrr(0x57, 0x1D); a.subrr(0x57, F0); a.jmp("fs_dn", cc="C", neg=True)   # u >= f0
    a.ad(IDX, 1); add16i(a, LPT, 2, k=TB); a.jmp("fs_lp")
    a.label("fs_dn")
    ld16(a, BB, 0)
    # ---- crossings
    a.label("cr_lp")
    a.movrr(0x57, IDX); a.subrr(0x57, LCN); nw = L("nw"); a.jmp(nw, cc="C")      # idx < count
    a.ld0(IDX, 0); mov16(a, LPT, LST); a.ld0(TA + 1, 0); mov8(a, TA, SS); add16(a, BB, TA)
    a.label(nw)
    a.movrr(0x57, LPT); a.movrr0(0x38, 0x57); a.movrr(0x57, LPT + 1); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ldm(0x69, 0x6A, ireg=0, bank1=True)                              # u, r<<6 | g
    # x4 = B + (rel S >> 8) - (S if u < f0)
    a.ld(0x6B, 0)
    a.movrr0(0x1D, 0x69); a.movrr(0x57, 0x1D); a.subrr(0x57, F0); nb = L("nb"); a.jmp(nb, cc="C", neg=True)
    a.ld(0x6B, 1)
    a.label(nb)
    a.movrr0(0x00, 0x57); mov8(a, 0x01, SS); a.cal("FMQ")
    mov16(a, X4, BB); a.movrr(0x57, 0x03); a.movrr0(TA, 0x57); a.ld0(TA + 1, 0); add16(a, X4, TA)
    nw2 = L("nw"); a.an(0x6B, 0xFF); a.jmp(nw2, cc="NZ", neg=True); mov8(a, TA, SS); a.ld0(TA + 1, 0); sub16(a, X4, TA)
    a.label(nw2)
    # done when x4 > 4W - 2 (signed)
    mov16(a, TA, X4); add16i(a, TA, 0x10000 - (4 * W - 1), k=TB); isneg(a, TA); a.jmp("rw_along", cc="NZ", neg=True)
    # family r, dash phase g
    a.movrr0(0x1D, 0x6A); a.movrr(0x57, 0x1D); a.an(0x57, 63); a.movrr0(GG0, 0x57)
    a.movrr(0x57, 0x1D)
    for _ in range(6): a.clc(); a.rod(0x57)
    a.movrr0(RR, 0x57)
    # X0 and sign: FAMS + 3 (3 cd + r)
    a.movrr(0x57, CD); a.movrr0(0x1D, 0x57); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.addrr(0x57, RR)
    a.movrr0(0x1D, 0x57); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D)
    a.sb(0x57, (256 - (ad["FAMS"] & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, ad["FAMS"] >> 8)
    a.ldm(0x4B, 0x4D, ireg=0, bank1=True)
    a.movrr0(X0R, 0x4B); a.movrr0(X0R + 1, 0x4C)
    # |x4 - X0|, and whether x4 > X0 ($6C)
    mov16(a, TA, X4); sub16(a, TA, X0R); a.ld(0x6C, 0)
    dneg, dpos, dok = L("dn"), L("dp"), L("dk")
    isneg(a, TA); a.jmp(dneg, cc="NZ")
    test8(a, TA); a.jmp(dpos, cc="NZ"); test8(a, TA + 1); a.jmp(dpos, cc="NZ"); a.jmp(dok)
    a.label(dpos); a.ld(0x6C, 1); a.jmp(dok)
    a.label(dneg); neg16(a, TA)
    a.label(dok)
    cl = L("cl"); mov16(a, TB, TA); add16i(a, TB, 0x10000 - 1021, k=0x3C); isneg(a, TB); a.jmp(cl, cc="NZ")
    ld16(a, TA, 1020)
    a.label(cl)
    a.movrr(0x58, TA); a.movrr(0x59, TA + 1)
    for _ in range(2): a.clc(); a.rod(0x59); a.rod(0x58)              # dq = dx >> 2
    a.movrr0(0x00, 0x58); mov8(a, 0x01, RY); a.cal("FMQ")              # dq RY
    a.movrr(0x58, 0x02); a.movrr(0x59, 0x03)
    for _ in range(6): a.clc(); a.rod(0x59); a.rod(0x58)
    a.movrr0(W4, 0x58)                                                  # w4 = (dq RY) >> 6
    # xc = (x4 + 2) >> 2
    mov16(a, XC, X4); add16i(a, XC, 2, k=0x3C); shr2s(a, XC)
    a.movrr(0x57, W4); a.sb(0x57, 5); a.jmp("cr_run", cc="C", neg=True)
    a.movrr(0x57, GG0); a.sb(0x57, 21); a.jmp("cr_nx", cc="C", neg=True)
    mov16(a, XS, XC); a.cal("PLOT"); a.jmp("cr_nx")
    # ---- a run: dash step = GW_r / w (via 1024 / w4), clipped per pixel
    a.label("cr_run")
    a.movrr(0x57, W4); a.sb(0x57, (256 - (ad["RECIP"] & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
    a.ld(0x78, ad["RECIP"] >> 8); a.ldm(0x6D, 0x6D, ireg=0, bank1=True)
    a.movrr(0x57, RR); a.movrr0(0x1D, 0x57); a.addrr(0x57, 0x1D); a.movrr0(0x38, 0x57)   # GWRAM + 2r
    a.ad(0x38, GWRAM & 0xFF); a.ld(0x78, GWRAM >> 8); a.ldm(0x48, 0x49, ireg=0, bank1=True)   # GW lo, hi
    a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x6D); a.cal("FMQ")            # GWlo R
    a.movrr(0x4A, 0x03)                                                 # (>> 8)
    a.movrr0(0x00, 0x49); a.movrr0(0x01, 0x6D); a.cal("FMQ")            # GWhi R
    mov16(a, STP, 0x02); a.movrr0(TA, 0x4A); a.ld0(TA + 1, 0); add16(a, STP, TA)
    # negate when the sign bit equals (x4 > X0)
    a.movrr0(0x1D, 0x6C); a.movrr(0x57, 0x1D); a.movrr0(0x1C, 0x4D); a.xorrr(0x57, 0x1C)
    ng = L("sg"); a.an(0x57, 1); a.jmp(ng, cc="NZ"); neg16(a, STP)
    a.label(ng)
    # xs = (x4 - w4/2 + 2) >> 2 ; xe = (x4 + w4/2 + 2) >> 2
    a.movrr(0x57, W4); a.clc(); a.rod(0x57); a.movrr0(TB, 0x57); a.ld0(TB + 1, 0)
    mov16(a, XS, X4); sub16(a, XS, TB); add16i(a, XS, 2, k=0x3C); shr2s(a, XS)
    mov16(a, XE, X4); add16(a, XE, TB); add16i(a, XE, 2, k=0x3C); shr2s(a, XE)
    # gg = g * 64 - step (xc - xs)
    a.movrr(0x58, GG0); a.ld(0x59, 0)
    for _ in range(6): a.clc(); a.rou(0x58); a.rou(0x59)
    a.movrr0(GGV, 0x58); a.movrr0(GGV + 1, 0x59)
    a.movrr(0x57, XC); a.subrr(0x57, XS); a.movrr0(0x1D, 0x57); a.movrr(0x6D, 0x1D)
    a.label("gg_lp"); a.an(0x6D, 0xFF); a.jmp("gg_dn", cc="NZ", neg=True)
    sub16(a, GGV, STP); a.sb(0x6D, 1); a.jmp("gg_lp")
    a.label("gg_dn")
    a.label("px_lp")                                                    # xs .. xe
    mov16(a, TA, XE); sub16(a, TA, XS); isneg(a, TA); a.jmp("cr_nx", cc="NZ")
    a.movrr(0x58, GGV); a.movrr(0x59, GGV + 1)
    for _ in range(2): a.clc(); a.rou(0x58); a.rou(0x59)               # (gg >> 6) & 63 = (gg << 2) >> 8
    a.an(0x59, 63); a.sb(0x59, 21); skp = L("sk"); a.jmp(skp, cc="C", neg=True)
    a.cal("PLOT")
    a.label(skp)
    add16(a, GGV, STP); add16i(a, XS, 1, k=0x3C); a.jmp("px_lp")
    a.label("cr_nx")
    a.ad(IDX, 1); add16i(a, LPT, 2, k=0x3C); a.jmp("cr_lp")
    # ---------------- edges along the rows (direction 0)
    a.label("rw_along")
    test8(a, CD); a.jmp("rw_nx", cc="NZ")
    a.movrr(0x58, PF); a.movrr(0x59, PF + 1)
    for _ in range(2): a.clc(); a.rod(0x59); a.rod(0x58)               # P64 = PF >> 2
    a.movrr0(TA, 0x58); a.movrr0(TA + 1, 0x59)
    add16(a, QQ, TA); add16(a, Q1, TA)                                  # q0, q1
    add16i(a, QQ, 31, k=0x3C); a.movrr(0x57, QQ); a.an(0x57, 0xE0); a.movrr0(QQ, 0x57)   # first multiple of 32
    a.label("al_lp")
    cmp16(a, Q1, QQ); a.jmp("rw_nx", cc="C")                           # q > q1: done
    a.ld(0x57, 85); od = L("od"); test8(a, QQ, 0x20); a.jmp(od, cc="NZ", neg=True); a.ld(0x57, 213)
    a.label(od)
    a.subrr(0x57, F0); a.movrr0(0x00, 0x57); mov8(a, 0x01, SS); a.cal("FMQ")
    a.movrr(0x57, 0x03); a.movrr0(X4, 0x57); a.ld0(X4 + 1, 0); mov8(a, TA, SS); a.ld0(TA + 1, 0); sub16(a, X4, TA)
    a.label("al_x")
    mov16(a, TB, X4); add16i(a, TB, 0x10000 - (4 * W + 1), k=0x3C); isneg(a, TB); a.jmp("al_q", cc="NZ", neg=True)
    mov16(a, XS, X4); add16i(a, XS, 2, k=0x3C); shr2s(a, XS)
    mov16(a, XE, X4); mov8(a, TB, S3); a.ld0(TB + 1, 0); add16(a, XE, TB); add16i(a, XE, 2, k=0x3C); shr2s(a, XE)
    pn = L("pn"); isneg(a, XS); a.jmp(pn, cc="NZ", neg=True); ld16(a, XS, 0)
    a.label(pn)
    a.label("al_px")
    mov16(a, TB, XE); sub16(a, TB, XS); isneg(a, TB); a.jmp("al_nx", cc="NZ")
    a.cal("PLOT"); add16i(a, XS, 1, k=0x3C); a.jmp("al_px")
    a.label("al_nx")
    mov8(a, TA, SS); a.ld0(TA + 1, 0); add16(a, X4, TA); a.jmp("al_x")
    a.label("al_q")
    add16i(a, QQ, 32, k=0x3C); a.jmp("al_lp")
    a.label("rw_nx")
    a.ad(YR, 1); a.sb(0x6E, 1); a.jmp("rw_lp", cc="NZ")
    a.rtn()
    emit_subs(a, ad)


def shr2s(a, r):                                    # arithmetic >> 2 of a bank-0 pair
    a.movrr(0x58, r); a.movrr(0x59, r + 1); a.movrr(0x5C, r + 1); a.an(0x5C, 0x80)
    for _ in range(2): a.pstfl(0x5C); a.rod(0x59); a.rod(0x58)
    a.movrr0(r, 0x58); a.movrr0(r + 1, 0x59)


def emit_subs(a, ad):
    W = 95
    # PLOT: x = XS (signed); if 0 <= x < W and y >= wb[x]: byte (PG, x + 1) &= NM
    a.label("PLOT")
    isneg(a, XS); a.jmp("pl_r", cc="NZ"); test8(a, XS + 1); a.jmp("pl_r", cc="NZ")
    a.movrr(0x57, XS); a.sb(0x57, W); a.jmp("pl_r", cc="C", neg=True)
    a.movrr(0x57, XS); a.movrr0(0x38, 0x57); a.ld(0x78, WBA >> 8); a.ldm(0x56, 0x56, ireg=0, bank1=True)
    a.movrr0(0x1D, 0x56); a.movrr(0x57, YR); a.subrr(0x57, 0x1D); a.jmp("pl_r", cc="C")
    a.movrr(0x57, XS); a.movrr0(0x3A, 0x57); a.sb(0x57, 0xFF); a.movrr0(0x39, 0x57)
    a.movrr(0x79, PG); a.movrr(0x7A, PG); a.ldm(0x56, 0x56, ireg=1, bank1=True)
    a.andrr(0x56, NM); a.st_inc(0x56, 2)
    a.label("pl_r"); a.rtn()
    # FMQ: $02,$03 = $00 * $01 (quarter squares)
    a.label("FMQ")
    a.movrr(0x57, 0x00); a.addrr(0x57, 0x01)
    c1, c2 = L("q1"), L("q2"); a.jmp(c1, cc="C")
    a.ld(0x56, ad["QLO"] >> 8); a.jmp(c2)
    a.label(c1); a.ld(0x56, (ad["QLO"] >> 8) + 1)
    a.label(c2)
    a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x56); a.movrr(0x78, 0x1D); a.ldm(0x58, 0x58, ireg=0, bank1=True)
    a.movrr0(0x38, 0x57); a.sb(0x78, 0xFE); a.ldm(0x59, 0x59, ireg=0, bank1=True)        # QHI = QLO + $200
    a.movrr(0x57, 0x00); a.subrr(0x57, 0x01); ps = L("qp"); a.jmp(ps, cc="C", neg=True)
    a.inv(0x57); a.sb(0x57, 0xFF)
    a.label(ps)
    a.movrr0(0x38, 0x57); a.ld(0x78, ad["QLO"] >> 8); a.ldm(0x5A, 0x5A, ireg=0, bank1=True)
    a.movrr0(0x38, 0x57); a.ld(0x78, ad["QHI"] >> 8); a.ldm(0x5B, 0x5B, ireg=0, bank1=True)
    a.movrr0(0x3C, 0x5A); a.movrr0(0x3D, 0x5B); a.movrr0(0x02, 0x58); a.movrr0(0x03, 0x59)
    sub16(a, 0x02, 0x3C); a.rtn()
    # FM16: bank-1 $50..$53 += TA (unsigned) * TB (signed)
    a.label("FM16")
    a.ld(0x6D, 0); pz = L("fp"); isneg(a, TB); a.jmp(pz, cc="NZ", neg=True); a.ld(0x6D, 1); neg16(a, TB)
    a.label(pz)
    for r in range(4): a.ld(0x68 + r, 0)                               # (not $48..: the view constants)
    for pa, cb, off in ((TA, TB, 0), (TA, TB + 1, 1), (TA + 1, TB, 1), (TA + 1, TB + 1, 2)):
        mov8(a, 0x00, pa); mov8(a, 0x01, cb); a.cal("FMQ")
        for r in range(4): a.ld0(0x28 + r, 0)
        mov8(a, 0x28 + off, 0x02); mov8(a, 0x29 + off, 0x03)
        a.addm(0x68, 0x28, 4)
    for r in range(4): a.movrr0(0x28 + r, 0x68 + r)
    sb_ = L("fs"); a.an(0x6D, 0xFF); a.jmp(sb_, cc="NZ"); a.addm(0x50, 0x28, 4); a.rtn()
    a.label(sb_); a.subm(0x50, 0x28, 4); a.rtn()


# ---------------------------------------------------------------- floor-only test ROM
def test(views):
    import drawkernel as D, zfloor as FZ
    T = tables(); ptr = T.pop("_ptr")
    ad = dict(QLO=0x1200, QHI=0x1400, PHPTR=0x1600, ROWY=0x1100, VIEWC=0x16C0, RECIP=0x1720, FAMS=0x17A0,
              GREYW=0x17B4, MFROM=0x17B8, ROWREC=0x0300, XLIST=0x0600)
    phb = bytearray()
    for off, cnt in ptr:
        adr = ad["XLIST"] + off; phb += bytes([adr & 0xFF, adr >> 8, cnt])
    blobs = [(ad[k], v) for k, v in T.items()] + [(ad["PHPTR"], bytes(phb)), (N.HIDX, bytes(M.hidx(h) for h in range(256)))]
    allok = True
    for (px, py, k) in views:
        a = Asm(0x1800)
        a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); from asm import CMD; a.stlem(0x40, 0x40, CMD)
        # fake walls: every column covered, height 2 (wall bottom row 33); bitmap black
        a.ldw(2, N.COV - 1); a.ld(0x56, 1); a.ld(0x5E, 95)
        a.label("c1"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("c1", cc="NZ")
        a.ldw(2, N.COLH - 1); a.ld(0x56, 2); a.ld(0x5E, 95)
        a.label("c2"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("c2", cc="NZ")
        a.ldw(2, (N.BM << 8) - 1); a.ld(0x56, 0xFF); a.ld(0x5D, 8)
        a.label("c3"); a.ld(0x5E, 0)
        a.label("c4"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("c4", cc="NZ"); a.sb(0x5D, 1); a.jmp("c3", cc="NZ")
        ld16(a, N.PX, px); ld16(a, N.PY, py); a.ld(KV, k)
        a.label("A"); a.cal("FLOOR"); a.label("B0")
        N.emit_copy(a)
        a.label("B"); a.jmp("B")
        emit_floor(a, ad)
        code = a.assemble()
        dst = N.make_rom(blobs + [(0x1800, code)], "rom-zfloor")
        shot = "/tmp/claude-0/zf.pgm"
        lab = dict(a.labels); lab["B"] = lab["B0"]
        cyc, _ = N.run(dst, lab, shot=shot)
        got = D.read_pgm(shot)
        img = [[1] * 95 for _ in range(63)]
        cols = [(None, 2 << 8, 0)] * 95
        FZ.floor(img, cols, px, py, k)
        for y in range(63):                                      # (the fake wall rows 0..32 stay black)
            for x in range(95):
                if y < 33: img[y][x] = 1
        diff = sum(got[y][x] != img[y][x] for y in range(63) for x in range(95))
        allok &= diff == 0
        print(f"view ({px / 256:.1f}, {py / 256:.1f}, {30 * k} deg): floor {cyc} cycles, pixel diffs {diff}")
    print("floor code", len(code), "bytes; all exact:", allok)


if __name__ == "__main__":
    test([(512, 896, 0), (896, 410, 1), (2176, 640, 0), (1152, 1664, 9), (1280, 1920, 0), (3456, 896, 6)])
