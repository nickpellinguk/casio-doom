#!/usr/bin/env python3
"""Native shrink-table floor (mirrors floorsh.floor_int exactly). Block at $3900."""
import native as N                                   # (sets up the import paths)
from asm import Asm, CMD
from mac import *
from native import isneg, neg16
import floorsh as S, zfloor as FZ, zfix as M, floorpat as FP

WBA = 0x5400
PATM = ~M.lcd_bits((1 << 3) | (1 << 7)) & 0xFF        # ceiling lines: rows 3, 7 of each band white
KV = 0x75
WMAX = 0x7B                                        # lowest wall bottom of the frame (bank 1)
PFL, PRL, YR, CD, IX, PER, F0, PH = 0x04, 0x05, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D
ST, X2, NN, XA, XB = 0x10, 0x12, 0x14, 0x16, 0x18
SLP, SLN, RI, RP, SHB = 0x20, 0x22, 0x23, 0x24, 0x26
PG, NM, TA, TB, XX = 0x2A, 0x2B, 0x2C, 0x2E, 0x1F


RMB = 0x5A00                                       # row masks: row y at RMB + 16 (y - 32), 12 bytes (inverted)
OF1, OF2 = 0x10, 0x18                              # bank 0: fetch offsets (runs $10-$17, $18-$1C)
SMAPL = 0x6C                                       # bank 1 ($6C, $6D): address of this direction's slice map
REGIONS = [(0x8F90, 0x9C00), (0xA0A0, 0xAA40), (0x1100, 0x1700),
           (0xBD20, 0xC000), (0x8D70, 0x8E00), (0xB97C, 0xBA00), (0x8E90, 0x8F00),
           (0xA000, 0xA070), (0x8380, 0x8400), (0x8100, 0x8108), (0xB0FC, 0xB120)]
# free ROM (measured): incl. the old run tables and shrink table
ORDER = sorted(range(8), key=lambda r: -M.lcd_bits(1 << r))           # rows, highest LCD bit first


def biu(a, r):                                     # BIU: shift left, carry in 0 (unary, 2nd table half)
    from asm import reg1
    a.buf += bytes([0xE4, next(b for b in range(128, 256) if reg1(b) == (r & 0x3F))])


def shrink_mc():
    """Per (dir, row): M, c with (f0 M + c) >> 8 == shrink[f0] for every f0 0..31."""
    out = {}
    for cd in (0, 1):
        for y in range(S.Y0, S.H):
            sh = S.IT[cd]["rows"][y]["SH"]
            out[cd, y] = next((m, c) for m in range(1, 2048) for c in range(256) if all(((f * m + c) >> 8) == sh[f] for f in range(32)))
    return out


def rodm(a, first, last):                          # RODM bank-1 run first..last (descending), through carry
    a.buf += bytes([0xF7, first & 7, ((first >> 3) & 7) | ((last & 7) << 5)])


def natab(b):                                       # band b (4..7), wall bottom wb 32..63: rows y < wb, LCD bits
    return bytes(M.lcd_bits(sum(1 << r for r in range(8) if 8 * b + r < wb)) for wb in range(32, 64))


def tables():
    S.IT = S.IT or S.int_tables(); T = S.IT; out = {}
    vc = bytearray()
    for k in range(12):
        cd, cs = FZ.view_consts(k)
        for v in cs: vc += bytes([v & 0xFF, (v >> 8) & 0xFF])
    out["VIEWC"] = bytes(vc)
    out["GREYW"] = bytes(M.lcd_bits(sum(1 << r for r in range(7) if FZ.GREYROW[(32 + r) % 4][x] == 0)) for x in range(4))
    out["WBK"] = bytes(FZ.wall_bottom(None) if k == 255 else
                       min(63, max(32, (2 * 32 + (k - 232 if k >= 232 else M.hrep(k % 116))) // 2)) for k in range(256))
    return out


def emit_floor(a, ad):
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
            mov16(a, TA, p); mov16(a, TB, c); a.cal(FM16)
        a.movrr0(0x1D, 0x51); a.movrr(0x58, 0x1D); a.movrr0(0x1D, 0x52); a.movrr(0x59, 0x1D)
        for _ in range(4): a.clc(); a.rod(0x59); a.rod(0x58)
        a.movrr0(dst, 0x58)
    a.movrr0(0x1D, KV); a.movrr(0x57, 0x1D); a.an(0x57, 1); a.movrr0(CD, 0x57)
    # ---- this direction's slice map
    a.ld(SMAPL, ad["SMAP", 0] & 0xFF); a.ld(SMAPL + 1, ad["SMAP", 0] >> 8)
    a.movrr(0x57, CD); a.an(0x57, 0xFF); s0 = L("sm"); a.jmp(s0, cc="NZ", neg=True)
    a.ld(SMAPL, ad["SMAP", 1] & 0xFF); a.ld(SMAPL + 1, ad["SMAP", 1] >> 8)
    a.label(s0)
    # ---- rows 32..38 and 63 of the masks: unlit
    for r in range(8): a.ld(0x48 + r, 0xFF)
    a.ldw(2, RMB - 1); a.ld(0x6E, 7)
    a.label("ff_lp"); a.stm(0x48, 0x4F, ireg=2); a.stm(0x48, 0x4F, ireg=2); a.sb(0x6E, 1); a.jmp("ff_lp", cc="NZ")
    a.ldw(2, RMB + 16 * 31 - 1); a.stm(0x48, 0x4F, ireg=2); a.stm(0x48, 0x4B, ireg=2)
    # ---- rows 39..62: record DR U0 BASE(2) M(2) c -
    a.ld(0x6E, S.H - S.Y0); a.ldw(2, RMB + 16 * (S.Y0 - 32) - 1)
    b1 = ad["ROWREC"] + 8 * (S.H - S.Y0)
    a.ld0(RP, ad["ROWREC"] & 0xFF); a.ld(0x6F, ad["ROWREC"] >> 8)
    a.movrr(0x57, CD); a.an(0x57, 0xFF); a.jmp("ix0", cc="NZ", neg=True)
    a.ld0(RP, b1 & 0xFF); a.ld(0x6F, b1 >> 8)
    a.label("ix0")
    a.label("rw_lp")
    a.movrr(0x57, RP); a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x6F); a.movrr(0x78, 0x1D)
    a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    a.movrr(0x57, 0x38); a.movrr0(RP, 0x57); a.movrr0(0x1D, 0x78); a.movrr(0x6F, 0x1D)
    a.movrr0(0x1D, 0x48); a.movrr(0x57, PFL); a.addrr(0x57, 0x1D); a.an(0x57, 0xF8)    # phase
    a.clc(); a.rod(0x57); a.rod(0x57); a.rod(0x57); a.movrr0(PH, 0x57)
    # s = shrink[f0] = (f0 M + c) >> 8, f0 = top 5 bits of (pr + U0): 5 steps of shift and add
    a.movrr0(0x1D, 0x49); a.movrr(0x6A, PRL); a.addrr(0x6A, 0x1D)
    a.movrr0(0x00, 0x4C); a.movrr0(0x01, 0x4D); a.movrr0(0x10, 0x4E); a.ld0(0x11, 0)
    a.ld(0x68, 0); a.ld(0x69, 0)
    for i in range(5):
        if i: biu(a, 0x68); a.rou(0x69)                                 # acc *= 2 (carry chained)
        biu(a, 0x6A); nb = L("nb"); a.jmp(nb, cc="C", neg=True); a.addm(0x68, 0x00, 2)
        a.label(nb)
    a.addm(0x68, 0x10, 2)                                               # + c; s = $69
    a.movrr0(0x1D, 0x69); a.movrr(0x5D, 0x1D); a.an(0x5D, 7)            # k = s & 7
    a.an(0x69, 0xF8); a.clc(); a.rod(0x69); a.rod(0x69); a.rod(0x69)   # s >> 3
    a.movrr0(0x38, SMAPL); a.movrr0(0x1D, SMAPL + 1); a.movrr(0x78, 0x1D); a.ld_ro(0x5E, PH)   # slice id
    a.movrr0(0x38, 0x4A); a.movrr0(0x1D, 0x4B); a.movrr(0x78, 0x1D)
    a.movrr0(0x1E, 0x5E); a.ld_ro(0x6B, 0x1E)                           # pattern offset in the block
    a.movrr0(0x1D, 0x69); a.addrr(0x6B, 0x1D)
    a.movrr0(OF1, 0x6B); a.movrr0(OF2, 0x6B); a.ad(OF2, 8)
    a.ldm_ro(0x50, OF1, 8); a.ldm_ro(0x58, OF2, 5)
    a.an(0x5D, 0xFF); z = L("k0"); a.jmp(z, cc="NZ", neg=True)
    lp = L("sh"); a.label(lp)
    rodm(a, 0x5C, 0x58); rodm(a, 0x57, 0x50)                            # (carry chained: nothing between)
    a.sb(0x5D, 1); a.jmp(lp, cc="NZ")
    a.label(z)
    a.an(0x5B, 0x7F); a.xr(0x5B, 0x80)                                  # column 95: unlit
    a.stm(0x50, 0x57, ireg=2); a.stm(0x58, 0x5F, ireg=2)                # 16 bytes: IZ steps a row
    a.sb(0x6E, 1); a.jmp("rw_lp", cc="NZ")
    # ---- bands 4..7: 12 blocks of 8 x 8
    for r in range(8): a.ld0(0x10 + r, 16 * r)
    for b in range(4, 8):
        base = RMB + 128 * (b - 4); nat = ad["NAT", b] - 32                              # (indexed by wall bottom 32..63)
        a.ld0(0x38, base & 0xFF); a.ld(0x78, base >> 8); a.ld(0x5D, base >> 8)
        a.ld0(0x39, 1); a.ld(0x79, N.BM + b); a.ld0(0x3A, 0); a.ld(0x7A, N.BM + b)
        a.ld(0x5B, nat & 0xFF); a.ld(0x5C, nat >> 8)
        a.ld(0x5A, 0)
        a.movrr0(0x1D, WMAX); a.ld(0x57, 8 * b); a.subrr(0x57, 0x1D); nw = L("nw"); a.jmp(nw, cc="C", neg=True)
        a.ld(0x5A, 1)
        a.label(nw)
        a.ld(0x6E, 12)
        bl = L("bl"); a.label(bl); a.cal("BLOCK"); a.sb(0x6E, 1); a.jmp(bl, cc="NZ")
    a.rtn()
    a.label("BLOCK")
    for r in range(8): a.ld_ro(0x48 + r, 0x10 + r)
    a.ad(0x38, 1)
    for r in ORDER:
        for t in range(8): a.rod(0x48 + r); a.rou(0x50 + t)
    sk = L("nwl"); a.an(0x5A, 0xFF); a.jmp(sk, cc="NZ", neg=True)
    a.movrr(0x59, 0x38); a.movrr(0x58, 0x39); a.movrr0(0x38, 0x58); a.ld(0x78, N.WBA >> 8)
    a.ldm(0x00, 0x07, ireg=0, bank1=False)                              # wall bottoms
    a.movrr0(0x38, 0x5B); a.movrr0(0x1D, 0x5C); a.movrr(0x78, 0x1D)
    for x in range(8): a.ld_ro(0x48 + x, x)
    for x in range(8): a.movrr0(x, 0x48 + x)
    a.orm(0x50, 0x00, 8)
    a.movrr0(0x38, 0x59); a.movrr0(0x1D, 0x5D); a.movrr(0x78, 0x1D)
    a.label(sk)
    a.ldm(0x08, 0x0F, ireg=1, bank1=False); a.andm0(0x08, 0x50, 8); a.stm(0x08, 0x0F, ireg=2, bank1=False)
    a.rtn()





def shr1s(a, r):                                    # arithmetic >> 1 of a bank-0 pair
    a.movrr(0x58, r); a.movrr(0x59, r + 1); a.movrr(0x5C, r + 1); a.an(0x5C, 0x80)
    a.pstfl(0x5C); a.rod(0x59); a.rod(0x58)
    a.movrr0(r, 0x58); a.movrr0(r + 1, 0x59)


MC = None


def layout(floor_len):
    global MC
    T = tables(); blocks, ids = FP.row_blocks()
    MC = MC or shrink_mc()
    ad = dict(VIEWC=0x1700, ROWREC=0x8200, WBK=N.WBK, GREYW=0x8108)
    assert ad["ROWREC"] + 8 * 48 <= 0x8380
    assert N.FLOOR + floor_len <= N.STRIPS
    items = [(key, v) for key, v in blocks.items()] + [(("NAT", b), natab(b)) for b in range(4, 8)] + \
            [(("SMAP", cd), bytes(ids[cd][0])) for cd in (0, 1)]
    where = pack(items)
    blobs = [(where[key], v) for key, v in items]
    for k in where:
        if k[0] in ("NAT", "SMAP"): ad[k] = where[k]
    rr = bytearray(); k = 0
    for cd in (0, 1):
        for y in range(S.Y0, S.H):
            dr, u0 = S.IT[cd]["rows"][y]["DR"] & 0xFF, S.IT[cd]["rows"][y]["U0"] & 0xFF
            bs = where[cd, y]; mm, cc = MC[cd, y]
            rr += bytes([dr, u0, bs & 0xFF, bs >> 8, mm & 0xFF, mm >> 8, cc, 0]); k += 1
    T["ROWREC"] = bytes(rr)
    blobs += [(ad[k], v) for k, v in T.items()]
    return ad, blobs


def pack(items):
    """Place every item whole in a free region: best fit, largest first, with randomised retries."""
    import random
    rng = random.Random(1)
    order = sorted(items, key=lambda kv: -len(kv[1]))
    for attempt in range(2000):
        fr = [list(r) for r in REGIONS]; where = {}; ok = True
        for key, v in order:
            c = [f for f in fr if f[1] - f[0] >= len(v)]
            if not c: ok = False; break
            f = min(c, key=lambda f: (f[1] - f[0] - len(v)) + (rng.random() * 40 if attempt else 0))
            where[key] = f[0]; f[0] += len(v)
        if ok: return where
        rng.shuffle(order); order.sort(key=lambda kv: -len(kv[1]) + rng.randrange(60))
    raise AssertionError("floor tables do not fit")


FM16 = 0x3EA0                                      # (after the strip routine)


def emit_fm16(a):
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


def floor_block():
    ad, _ = layout(0)
    b = Asm(N.FLOOR); emit_floor(b, ad); code = b.assemble(); ad, blobs = layout(len(code))
    f = Asm(FM16); emit_fm16(f); fcode = f.assemble(); assert FM16 + len(fcode) <= 0x4000
    return code, blobs + [(FM16, fcode)]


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
