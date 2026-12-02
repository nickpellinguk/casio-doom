#!/usr/bin/env python3
"""Native shrink-table floor (mirrors floorsh.floor_int exactly). Block at $3900."""
import native as N                                   # (sets up the import paths)
from asm import Asm, CMD
from mac import *
from native import isneg, neg16
import floorsh as S, zfloor as FZ, zfix as M

WBA = 0x5400
PATM = ~M.lcd_bits((1 << 3) | (1 << 7)) & 0xFF        # ceiling lines: rows 3, 7 of each band white
KV = 0x75
WMAX = 0x7B                                        # lowest wall bottom of the frame (bank 1)
PFL, PRL, YR, CD, IX, PER, F0, PH = 0x04, 0x05, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D
ST, X2, NN, XA, XB = 0x10, 0x12, 0x14, 0x16, 0x18
SLP, SLN, RI, RP, SHB = 0x20, 0x22, 0x23, 0x24, 0x26
PG, NM, TA, TB, XX = 0x2A, 0x2B, 0x2C, 0x2E, 0x1F


def tables():
    S.IT = S.IT or S.int_tables(); T = S.IT; out = {}
    vc = bytearray()
    for k in range(12):
        cd, cs = FZ.view_consts(k)
        for v in cs: vc += bytes([v & 0xFF, (v >> 8) & 0xFF])
    out["VIEWC"] = bytes(vc)
    rr, sh = bytearray(), bytearray()
    for cd in (0, 1):
        for y in range(S.Y0, S.H):
            rt = T[cd]["rows"][y]; rr += bytes([rt["DR"] & 0xFF, rt["U0"] & 0xFF, rt["PER"]])
            sh += bytes(rt["SH"][:32])
    out["ROWREC"], out["SHT"] = bytes(rr), bytes(sh)
    out["NMT"] = bytes(~M.lcd_bits(1 << r) & 0xFF for r in range(8))
    out["GREYW"] = bytes(M.lcd_bits(sum(1 << r for r in range(7) if FZ.GREYROW[(32 + r) % 4][x] == 0)) for x in range(4))
    # pre-shrunk runs per (cd, row, phase): [n, gap, len, ...] lists, deduplicated; index 32 ix + phase
    lists, ptr = {}, []
    for cd in (0, 1):
        for y in range(S.Y0, S.H):
            sh = T[cd]["rows"][y]["SH"]
            for ph in range(32):
                runs = T[cd]["sl"][ph]
                rs = [v for g, n in runs for v in (sh[g], sh[n])]
                l = bytes([len(runs), min(255, sum(rs))] + rs)            # [count, total width, gap, len, ...]
                if l not in lists: lists[l] = sum(len(k) for k in lists)
                ptr.append(lists[l])
    out["PRUNS"] = b"".join(lists); out["_ptr"] = ptr
    out["WBK"] = bytes(FZ.wall_bottom(None) if k == 255 else
                       min(63, max(32, (2 * 32 + (k - 232 if k >= 232 else M.hrep(k % 116))) // 2)) for k in range(256))
    return out


def emit_floor(a, ad):
    ad = dict(ad, MFROM=N.MFROMT)
    W, H = 95, 63
    a.label("FLOOR")
    # ---- low bytes of the along / across positions: ((px C1 + py C2) >> 12) & $FF
    a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D)
    for _ in range(3): a.clc(); a.rou(0x57)
    a.sb(0x57, (256 - (ad["VIEWC"] & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, ad["VIEWC"] >> 8)
    a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    for r in range(8): a.movrr0(0x10 + r, 0x48 + r)                     # (constants to bank 0: $10..$17)
    for dst, cx, cy in ((PFL, 0x10, 0x12), (PRL, 0x14, 0x16)):
        for r in range(4): a.ld(0x50 + r, 0)
        for p, c in ((N.PX, cx), (N.PY, cy)):
            mov16(a, TA, p); mov16(a, TB, c); a.cal("FM16")
        a.movrr0(0x1D, 0x51); a.movrr(0x58, 0x1D); a.movrr0(0x1D, 0x52); a.movrr(0x59, 0x1D)
        for _ in range(4): a.clc(); a.rod(0x59); a.rod(0x58)
        a.movrr0(dst, 0x58)
    a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D); a.an(0x57, 1); a.movrr0(CD, 0x57)
    # (the far floor grey and WMAX come from the column renderer)
    # ---- rows 39..62
    a.ld0(YR, S.Y0); a.ld(0x6E, S.H - S.Y0)
    b1 = ad["ROWREC"] + 9 * (S.H - S.Y0)                                # row records for cd = 0, then cd = 1
    a.ld0(RP, ad["ROWREC"] & 0xFF); a.ld(0x6F, ad["ROWREC"] >> 8)
    a.movrr(0x57, CD); a.an(0x57, 0xFF); a.jmp("ix0", cc="NZ", neg=True)
    a.ld0(RP, b1 & 0xFF); a.ld(0x6F, b1 >> 8)
    a.label("ix0")
    a.label("rw_lp")
    # row record: DR U0 PER PG NM SHBlo SHBhi PTlo PThi (stepped through in order)
    a.movrr(0x57, RP); a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x6F); a.movrr(0x78, 0x1D)
    a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.ldm(0x50, 0x50, ireg=0, bank1=True)
    a.movrr(0x57, 0x38); a.movrr0(RP, 0x57); a.movrr0(0x1D, 0x78); a.movrr(0x6F, 0x1D)
    a.movrr0(0x1D, 0x48); a.movrr(0x57, PFL); a.addrr(0x57, 0x1D)
    for _ in range(3): a.clc(); a.rod(0x57)
    a.movrr0(PH, 0x57)                                                  # phase 0..31
    a.movrr0(0x1D, 0x49); a.movrr(0x57, PRL); a.addrr(0x57, 0x1D)
    for _ in range(3): a.clc(); a.rod(0x57)
    a.movrr0(F0, 0x57)                                                  # f0 0..31
    a.movrr0(PER, 0x4A); a.movrr0(PG, 0x4B); a.movrr0(NM, 0x4C); a.movrr0(SHB, 0x4D); a.movrr0(SHB + 1, 0x4E)
    # this row's pre-shrunk runs: pointer at PT + 2 phase (PT a multiple of 64) -> [n, total, gap, len, ...]
    a.movrr(0x57, PH); a.addrr(0x57, PH); a.movrr0(0x1D, 0x4F); a.addrr(0x57, 0x1D)
    a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x50); a.movrr(0x78, 0x1D)
    a.ldm(0x48, 0x49, ireg=0, bank1=True)
    a.movrr0(0x38, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x78, 0x1D)
    a.ldm(0x4A, 0x4B, ireg=0, bank1=True); a.movrr0(SLN, 0x4A); a.movrr0(RI, 0x4B)   # count, total width
    a.movrr(0x57, 0x38); a.movrr0(SLP, 0x57); a.movrr0(0x1D, 0x78); a.movrr(0x57, 0x1D); a.movrr0(SLP + 1, 0x57)
    test8(a, SLN); a.jmp("rw_nx", cc="NZ", neg=True)
    # start = -2 shrink[f0] (half pixels, 16-bit: per period only)
    mov8(a, 0x00, F0); a.cal("SHR")
    a.movrr(0x58, 0x01); a.ld(0x59, 0); a.clc(); a.rou(0x58); a.rou(0x59)
    a.movrr0(TA, 0x58); a.movrr0(TA + 1, 0x59); ld16(a, ST, 0); sub16(a, ST, TA)
    a.label("pd_lp")                                                    # periods while start < 2W
    mov16(a, TA, ST); add16i(a, TA, 0x10000 - 2 * W, k=TB); isneg(a, TA); a.jmp("rw_nx", cc="NZ", neg=True)
    # x = (start >> 1) + 64: one byte for the whole period
    mov16(a, TA, ST); shr1s(a, TA); a.movrr(0x57, TA); a.sb(0x57, 0xC0); a.movrr0(X2, 0x57)
    a.movrr(0x5B, SLN)                                                  # run count
    # fast path: row below every wall and the whole period on screen (x >= 64, x + total <= 63 + W)
    a.movrr(0x57, X2); a.sb(0x57, 64); a.jmp("pd_slow", cc="C")
    a.movrr(0x57, X2); a.addrr(0x57, RI); a.jmp("pd_slow", cc="C"); a.sb(0x57, 64 + W); a.jmp("pd_slow", cc="C", neg=True)
    a.movrr(0x57, SLP); a.movrr0(0x38, 0x57); a.movrr(0x78, SLP + 1)
    a.movrr(0x57, X2); a.sb(0x57, 62); a.movrr0(0x39, 0x57)              # IY = x - 64 + 2 (one past)
    a.movrr(0x79, PG); a.movrr(0x7A, PG)
    a.movrr(0x57, YR); a.movrr0(0x1D, WMAX); a.subrr(0x57, 0x1D); a.jmp("fw_lp", cc="C")   # row crosses a wall
    a.label("fr_lp")
    a.ldm(0x00, 0x01, ireg=0, bank1=False)                              # gap, len
    a.movrr(0x57, 0x39); a.addrr(0x57, 0x00); a.sb(0x57, 1); a.movrr0(0x39, 0x57)   # IY = x + gap - 64 + 1
    a.sb(0x57, 1); a.movrr0(0x3A, 0x57)                                 # IZ = IY - 1 (pre-increment)
    a.movrr(0x5E, 0x01); a.sb(0x5E, 0xFF)                               # len + 1 pixels (as the slow path)
    a.label("fp_lp")
    a.ldm(0x5A, 0x5A, ireg=1, bank1=True); a.andrr(0x5A, NM); a.st_inc(0x5A, 2)
    a.sb(0x5E, 1); a.jmp("fp_lp", cc="NZ")
    a.sb(0x5B, 1); a.jmp("fr_lp", cc="NZ")
    mov8(a, TA, PER); a.ld0(TA + 1, 0); add16(a, ST, TA); a.jmp("pd_lp")
    a.label("fw_lp")                                                    # (on screen, with the wall test)
    a.ldm(0x00, 0x01, ireg=0, bank1=False)                              # gap, len
    a.movrr(0x6C, 0x38); a.movrr0(0x1D, 0x78); a.movrr(0x6D, 0x1D)       # (list pointer kept round the plot)
    a.movrr(0x57, 0x39); a.addrr(0x57, 0x00); a.sb(0x57, 1); a.movrr0(0x39, 0x57)
    a.movrr0(0x38, 0x57); a.ld(0x78, WBA >> 8)                          # IX = WBA + column + 1
    a.sb(0x57, 1); a.movrr0(0x3A, 0x57)
    a.movrr(0x5E, 0x01); a.sb(0x5E, 0xFF)
    a.label("fwp")
    a.ldm(0x56, 0x56, ireg=0, bank1=True); a.ldm(0x5A, 0x5A, ireg=1, bank1=True)    # wb, byte
    a.movrr0(0x1D, 0x56); a.movrr(0x57, YR); a.subrr(0x57, 0x1D); a.jmp("fws", cc="C")
    a.andrr(0x5A, NM)
    a.label("fws"); a.st_inc(0x5A, 2)
    a.sb(0x5E, 1); a.jmp("fwp", cc="NZ")
    a.movrr0(0x38, 0x6C); a.movrr0(0x1D, 0x6D); a.movrr(0x78, 0x1D)
    a.sb(0x5B, 1); a.jmp("fw_lp", cc="NZ")
    mov8(a, TA, PER); a.ld0(TA + 1, 0); add16(a, ST, TA); a.jmp("pd_lp")
    a.label("pd_slow")
    a.movrr(0x57, SLP); a.movrr0(0x39, 0x57); a.movrr(0x79, SLP + 1)
    a.label("rn_lp")
    a.ldm(0x5C, 0x5D, ireg=1, bank1=True)                               # shrunk gap, len (pixels)
    a.movrr(0x6C, 0x39); a.movrr0(0x1D, 0x79); a.movrr(0x6D, 0x1D)       # (IY kept round the plot)
    a.movrr0(0x1D, 0x5C); a.movrr(0x57, X2); a.addrr(0x57, 0x1D)        # x += gap
    a.movrr0(X2, 0x57); a.sb(0x57, 64 + W); a.jmp("rw_nx", cc="C", neg=True)        # x >= 64 + W: row done
    # xa = max(x, 64), xe = min(x + n, 64 + W - 1)
    a.movrr(0x57, X2); a.movrr0(0x1D, 0x5D); a.addrr(0x57, 0x1D); a.movrr0(XB, 0x57)   # x + n
    a.movrr(0x57, X2); a.sb(0x57, 64); xa = L("xa"); a.jmp(xa, cc="C", neg=True); a.ld(0x57, 0)
    a.label(xa); a.movrr0(XA, 0x57)                                     # xa - 64
    a.movrr(0x57, XB); a.sb(0x57, 64); a.jmp("rn_nx", cc="C")           # x + n < 64: off the left
    a.movrr0(XB, 0x57); a.sb(0x57, W); ok = L("ok"); a.jmp(ok, cc="C"); a.ld0(XB, W - 1)
    a.label(ok)
    # plot xa..xe (screen columns)
    a.movrr(0x57, XB); a.subrr(0x57, XA); a.jmp("rn_nx", cc="C")
    a.movrr0(0x1D, 0x57); a.movrr(0x5E, 0x1D); a.sb(0x5E, 0xFF)
    a.movrr(0x57, XA); a.movrr0(0x3A, 0x57); a.sb(0x57, 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, WBA >> 8)
    a.movrr0(0x39, 0x57)
    a.movrr(0x79, PG); a.movrr(0x7A, PG)
    a.movrr(0x57, YR); a.movrr0(0x1D, WMAX); a.subrr(0x57, 0x1D); a.jmp("pf_lp", cc="C", neg=True)   # row below every wall
    a.label("pl_lp")
    a.ldm(0x56, 0x56, ireg=0, bank1=True); a.ldm(0x5A, 0x5A, ireg=1, bank1=True)    # wb, byte
    a.movrr0(0x1D, 0x56); a.movrr(0x57, YR); a.subrr(0x57, 0x1D); sk = L("sk"); a.jmp(sk, cc="C")
    a.andrr(0x5A, NM)
    a.label(sk); a.st_inc(0x5A, 2)
    a.sb(0x5E, 1); a.jmp("pl_lp", cc="NZ"); a.jmp("rn_nx")
    a.label("pf_lp")                                                    # (no wall test)
    a.ldm(0x5A, 0x5A, ireg=1, bank1=True); a.andrr(0x5A, NM); a.st_inc(0x5A, 2)
    a.sb(0x5E, 1); a.jmp("pf_lp", cc="NZ")
    a.label("rn_nx")
    a.movrr0(0x1D, 0x5D); a.movrr(0x57, X2); a.addrr(0x57, 0x1D); a.movrr0(X2, 0x57)   # x += n
    a.movrr0(0x39, 0x6C); a.movrr0(0x1D, 0x6D); a.movrr(0x79, 0x1D)
    a.sb(0x5B, 1); a.jmp("rn_lp", cc="NZ")
    mov8(a, TA, PER); a.ld0(TA + 1, 0); add16(a, ST, TA); a.jmp("pd_lp")
    a.label("rw_nx")
    a.ad(YR, 1); a.ad(IX, 1); a.sb(0x6E, 1); a.jmp("rw_lp", cc="NZ")
    a.rtn()
    emit_band(a)
    # SHR: $01 = shrink[$00] of this row
    a.label("SHR")
    a.movrr(0x57, SHB); a.addrr(0x57, 0x00); a.movrr0(0x38, 0x57)
    a.movrr(0x57, SHB + 1); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ldm(0x01, 0x01, ireg=0, bank1=False); a.rtn()
    # FM16: bank-1 $50..$53 += TA (unsigned) * TB (signed), shift and add
    a.label("FM16")
    a.ld(0x6D, 0); pz = L("fp"); isneg(a, TB); a.jmp(pz, cc="NZ", neg=True); a.ld(0x6D, 1); neg16(a, TB)
    a.label(pz)
    for r in range(4): a.ld(0x68 + r, 0)
    mov16(a, 0x28, TA); a.ld0(0x2A, 0); a.ld0(0x2B, 0)
    a.movrr(0x5C, TB); a.movrr(0x5D, TB + 1); a.ld(0x5E, 16)
    a.label("fm_lp")
    a.clc(); a.rod(0x5D); a.rod(0x5C); nb = L("fb"); a.jmp(nb, cc="C", neg=True); a.addm(0x68, 0x28, 4)
    a.label(nb)
    for r in range(4): a.movrr(0x48 + r, 0x28 + r)
    a.addm(0x48, 0x28, 4)
    for r in range(4): a.movrr0(0x28 + r, 0x48 + r)
    a.sb(0x5E, 1); a.jmp("fm_lp", cc="NZ")
    for r in range(4): a.movrr0(0x28 + r, 0x68 + r)
    sb_ = L("fs"); a.an(0x6D, 0xFF); a.jmp(sb_, cc="NZ"); a.addm(0x50, 0x28, 4); a.rtn()
    a.label(sb_); a.subm(0x50, 0x28, 4); a.rtn()


def band_and(a, b):                                 # bitmap byte (band b, column XX) &= bank-1 $6B
    a.ld(0x70, N.BM + b); a.cal("BAND")


def emit_band(a):
    a.label("BAND")
    a.movrr(0x57, XX); a.sb(0x57, 0xFF); a.movrr0(0x39, 0x57); a.movrr0(0x1D, 0x70); a.movrr(0x79, 0x1D)
    a.ldm(0x6C, 0x6C, ireg=1, bank1=True)
    a.movrr0(0x1D, 0x6B); a.andrr(0x6C, 0x1D)
    a.movrr(0x57, XX); a.movrr0(0x3A, 0x57); a.movrr0(0x1D, 0x70); a.movrr(0x7A, 0x1D); a.st_inc(0x6C, 2)
    a.rtn()


def shr1s(a, r):                                    # arithmetic >> 1 of a bank-0 pair
    a.movrr(0x58, r); a.movrr(0x59, r + 1); a.movrr(0x5C, r + 1); a.an(0x5C, 0x80)
    a.pstfl(0x5C); a.rod(0x59); a.rod(0x58)
    a.movrr0(r, 0x58); a.movrr0(r + 1, 0x59)


def layout(floor_len):
    T = tables(); ptr = T.pop("_ptr")
    ad = dict(SHT=0x1100, VIEWC=0x1700, ROWREC=0x8200, WBK=N.WBK, NMT=0x8100, GREYW=0x8108,
              PTAB=0x9000, PRUNS=0xA100)
    assert N.FLOOR + floor_len <= 0x4000 and ad["ROWREC"] + 9 * 48 <= 0x8800
    assert len(ptr) == 1536 and ad["PRUNS"] + len(T["PRUNS"]) <= 0xB100
    sp = bytearray()
    for off in ptr:
        adr = ad["PRUNS"] + off; sp += bytes([adr & 0xFF, adr >> 8])
    rr = bytearray(); k = 0                                            # row records (cd, row): DR U0 PER PG NM SHB PT
    for cd in (0, 1):
        for y in range(S.Y0, S.H):
            dr, u0, per = T["ROWREC"][3 * k: 3 * k + 3]
            shb, pt = ad["SHT"] + 32 * k, ad["PTAB"] + 64 * k
            rr += bytes([dr, u0, per, N.BM + y // 8, T["NMT"][y % 8], shb & 0xFF, shb >> 8, pt & 0xFF, pt >> 8]); k += 1
    T["ROWREC"] = bytes(rr)
    blobs = [(ad[k], v) for k, v in T.items()] + [(ad["PTAB"], bytes(sp))]
    return ad, blobs


def floor_block():
    ad, _ = layout(1400)
    for _ in range(2):
        b = Asm(N.FLOOR); emit_floor(b, ad); code = b.assemble(); ad, blobs = layout(len(code))
    b = Asm(N.FLOOR); emit_floor(b, ad); code = b.assemble()
    return code, blobs


def test(views):
    import drawkernel as D
    code, blobs = floor_block()
    blobs = blobs + [(N.FLOOR, code), (N.HIDX, bytes(M.hidx(h) for h in range(256)))]
    allok = True
    for (px, py, k) in views:
        a = Asm(0x1800)
        a.pst("IE", 0); a.pst("IF", 0x01); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
        a.ldw(2, N.CV); a.ld(0x56, 1); a.ld(0x55, 2); a.ld(0x5E, 95)        # every column: kind 1, height 2
        a.label("c1"); a.st_inc(0x56, 2); a.st_inc(0x55, 2); a.sb(0x5E, 1); a.jmp("c1", cc="NZ")
        a.ldw(2, (N.BM << 8) - 1); a.ld(0x56, 0xFF); a.ld(0x5D, 8)
        a.label("c3"); a.ld(0x5E, 0)
        a.label("c4"); a.st_inc(0x56, 2); a.sb(0x5E, 1); a.jmp("c4", cc="NZ"); a.sb(0x5D, 1); a.jmp("c3", cc="NZ")
        ld16(a, N.PX, px); ld16(a, N.PY, py); a.ld(KV, k)
        a.label("A"); a.cal(N.FLOOR); a.label("B0")
        N.emit_copy(a)
        a.label("B"); a.jmp("B")
        dst = N.make_rom(blobs + [(0x1800, a.assemble())], "rom-zfloor2")
        lab = dict(a.labels); lab["B"] = lab["B0"]; shot = "/tmp/claude-0/zf2.pgm"
        cyc, _ = N.run(dst, lab, shot=shot)
        got = D.read_pgm(shot)
        img = [[1] * 95 for _ in range(63)]
        S.floor_int(img, [(None, 2 << 8, 0)] * 95, px, py, k)
        diff = sum(got[y][x] != img[y][x] for y in range(63) for x in range(95))
        allok &= diff == 0
        print(f"view ({px / 256:.1f}, {py / 256:.1f}, {30 * k} deg): floor {cyc} cycles, pixel diffs {diff}")
    print("floor code", len(code), "bytes; all exact:", allok)


if __name__ == "__main__":
    test([(512, 896, 0), (896, 410, 1), (2176, 640, 0), (1152, 1664, 9), (1280, 1920, 0), (3456, 896, 6)])
