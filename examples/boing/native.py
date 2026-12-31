#!/usr/bin/env python3
"""The Boing ball, live on the NM-320: imodel.py's integer render in machine code.

Per frame (imodel.py has the arithmetic):
  ORIENT  A, E1, E2 from the path table (9 signed bytes a frame)
  UVEC    U[24] and SAT[12] (sin(15i) A) by the fixed-constant tables
  CIRCLE  each circle's 24 points into PB, then its segments: front tests, cuts to the limb, row toggles (TOG)
  LIMB    the limb arcs, walked once round from the ends' bits in FL
  FINISH  the XOR along the rows, straight to the LCD (freezonenative's)

    python3 native.py test     frame bitmaps against imodel (RAM dumps)
    python3 native.py rom      out/rom-boing (the endless loop)
    python3 native.py bench    cycles a frame
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
for p in (HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "frak"), os.path.join(ROOT, "doom")):
    sys.path.insert(0, p)
import native as N            # doom/native.py: make_rom, run  (this file is imported as __main__ or boingnative)
from asm import Asm, CMD, DAT
from mac import L
import drawkernel as DK
import imodel as I

CODE = 0x1800

# ---- RAM
BM = 0x48                     # bitmap pages $48..$4F: band b at (BM + b) << 8, byte = column
UB = 0x4000                   # U[24] (x, y, z)
SAT = 0x4048                  # sin(15 i) A for i < 12
PB = 0x4080                   # the circle's points P[0..23], then P[0] again
FL = 0x4100                   # 64 bytes: bit (a & 3) of FL[a >> 2] = an end at limb angle a (mod 2)
RAMBUF = 0x4200

# ---- ROM tables (page aligned)
T0P = 0x8000
KTP = {k: T0P + 0x100 * n for n, k in enumerate(I.KEYS)}       # 7 pages
ROWP = T0P + 0x700           # ROW0[y]
TOFP = T0P + 0x800           # T0[y]
S0LP, S0HP = T0P + 0x900, T0P + 0xA00     # 64 x + SOFF, lo / hi
LXP, LYP = T0P + 0xB00, T0P + 0xC00
MISC = T0P + 0xD00           # small tables, below
RMP = T0P + 0xE00            # [page, mask] for rows, 2 r
A4P = 0xAE00                 # A4P: a >> 2 (the FL index); A4P + $100: 1 << (a & 3)
SLP = T0P + 0x1000           # SLOPE lo, 1K: SLP + 32 adx + dy;  hi at SLP + 0x400
FTP = T0P + 0x1800           # FT: FTP + 32 pz + den
MTP = 0xA100                 # MT: MTP + 64 fr + (d & 63)   (17 x 64; past the kept firmware at $9FD0)
ASP = 0xA600                 # ASIN[k], k < 128
PATH = 0xA700                # 96 x 9
TPL = 0xAB00                 # the ring's toggles: 8 bands x 96
# MISC offsets
M_SAL, M_SAH = 0x00, 0x20    # SLP + 32 adx: lo, hi (adx < 32)
M_FTL, M_FTH = 0x40, 0x60    # FTP + 32 pz
M_MTL, M_MTH = 0x80, 0xA0    # MTP + 64 fr (fr <= 16)
M_A4, M_AB = None, None


def ring_bits():
    import model2 as M2
    ring = M2.ring_template()
    D = ring.copy(); D[:, 1:] ^= ring[:, :-1]                    # its toggles along the rows
    return D


def lcdmask(w): return (0x8 >> (w % 4)) << (4 * (w // 4))


def bands(Tb):
    """(64, 96) bool -> 8 x 96 LCD bytes."""
    out = bytearray()
    for b in range(8):
        for c in range(96):
            v = 0
            for w in range(8):
                if Tb[8 * b + w, c]: v |= lcdmask(w)
            out.append(v)
    return bytes(out)


def unbands(data):
    T = np.zeros((64, 96), bool)
    for b in range(8):
        for c in range(96):
            v = data[b * 96 + c]
            for w in range(8): T[8 * b + w, c] = bool(v & lcdmask(w))
    return T


def tables():
    t = []
    for k in I.KEYS: t.append((KTP[k], bytes(v & 255 for v in I.KT[k])))
    t.append((ROWP, bytes(I.ROW0[y] & 255 for y in range(256))))
    t.append((TOFP, bytes(I.T0[y] & 255 for y in range(256))))
    s0 = [(64 * I.sb(x) + I.SOFF) & 0xFFFF for x in range(256)]
    t.append((S0LP, bytes(v & 255 for v in s0))); t.append((S0HP, bytes(v >> 8 for v in s0)))
    t.append((LXP, bytes(v & 255 for v in I.LX))); t.append((LYP, bytes(v & 255 for v in I.LY)))
    m = bytearray(256)
    for d in range(32):
        m[M_SAL + d] = (SLP + 32 * d) & 255; m[M_SAH + d] = (SLP + 32 * d) >> 8
        m[M_FTL + d] = (FTP + 32 * d) & 255; m[M_FTH + d] = (FTP + 32 * d) >> 8
    for f in range(17):
        m[M_MTL + f] = (MTP + 64 * f) & 255; m[M_MTH + f] = (MTP + 64 * f) >> 8
    t.append((MISC, bytes(m)))
    rm = bytearray(256)
    for r in range(64): rm[2 * r] = BM + r // 8; rm[2 * r + 1] = lcdmask(r % 8)
    t.append((RMP, bytes(rm)))
    # A4P: low 6 bits a >> 2 (FL index), page A4P + 0x100: the bit for a & 3 (LSB first)
    t.append((A4P, bytes(a >> 2 for a in range(256))))
    t.append((A4P + 0x100, bytes(1 << (a & 3) for a in range(256))))
    sl = bytearray(2048)
    for adx in range(32):
        for dy in range(32):
            v = I.SLOPE[dy][adx]; sl[32 * adx + dy] = v & 255; sl[0x400 + 32 * adx + dy] = v >> 8
    t.append((SLP, bytes(sl)))
    t.append((FTP, bytes(I.FT[pz][den] for pz in range(32) for den in range(32))))
    t.append((MTP, bytes(I.MT[f][d] & 255 for f in range(17) for d in range(64))))
    t.append((ASP, bytes(I.ASIN)))
    t.append((PATH, bytes(v & 255 for f in range(I.NF) for v in I.orient_bytes(f))))
    t.append((TPL, bands(ring_bits())))
    return t


A4B = A4P + 0x100

# ---- registers
# bank 0: $00-$05 segment ends p, q (x, y, z); $06-$0E scratch for TOG/CUT; $10-$17 point loop;
#         $20-$28 A, E1, E2; $29-$2B U[3j] (meridians); $30 frame; $31 front count; $32 circle id;
#         $33 start angle, $34 first end ($FF = none) ... ; $1C, $1D bounces
# bank 1: $40-$4F scratch; $50-$57 point loop; $60-$67 TOG; $70 limb state; $71 segment counter
AX, FRM, NFR, START, FEND, HAVE = 0x20, 0x30, 0x31, 0x33, 0x34, 0x35   # HAVE: bit 0 start pending, bit 1 first end seen
STATE, SEGN = 0x70, 0x71


def b1(a, d, s): a.movrr0(0x1D, s); a.movrr(d, 0x1D)


def kmul_to(a, dst, src, n, neg=False):
    """bank-1 dst = (-1 if neg) * sin(15 n) * bank-0 src (n in 0..6). I0's low byte is 0."""
    if n == 0: a.ld(dst, 0); return
    if n == 6: a.movrr(dst, src)
    else: a.ld(0x78, KTP[n] >> 8); a.ld_ro(dst, src)
    if neg: a.cmp(dst)


def cmul_to(a, dst, src, i):   # cos(15 i) * src
    if i > 6: kmul_to(a, dst, src, i - 6, neg=True)
    else: kmul_to(a, dst, src, 6 - i)


def smul_to(a, dst, src, i):
    kmul_to(a, dst, src, 12 - i if i > 6 else i)


def emit_uvec(a):
    """UVEC: U[i] = cos(15i) E1 + sin(15i) E2 into UB (and -U[i] at i + 12); SAT[i] = sin(15i) A. Unrolled."""
    a.label("UVEC")
    a.ld0(0x38, 0); a.ldw(2, UB)
    E1, E2 = AX + 3, AX + 6
    for i in range(12):
        for c in range(3):
            cmul_to(a, 0x40, E1 + c, i); smul_to(a, 0x41, E2 + c, i)
            a.movrr0(0x1C, 0x41); a.addrr(0x40, 0x1C)
            a.movrr0(0x1C, 0x40); a.st_io(0x1C, 2, 3 * i + c)
            a.cmp(0x40); a.movrr0(0x1C, 0x40); a.st_io(0x1C, 2, 3 * (i + 12) + c)
    a.ldw(2, SAT)
    for i in range(12):
        for c in range(3):
            smul_to(a, 0x40, AX + c, i); a.movrr0(0x1C, 0x40); a.st_io(0x1C, 2, 3 * i + c)
    a.rtn()


def emit_parallel(a):
    """PARA: PB[i] = SA + c U[i], i < 24, then PB[24] = PB[0]. In: I0 = the c table's page (low byte 0), or
    $47 = 1 for c = 1; bank-0 $14..$16 = SA."""
    a.label("PARA")
    a.ldw(1, UB); a.ldw(2, PB - 1); a.ld(0x46, 24)
    lp, one, st = L("pa"), L("p1"), L("ps")
    a.label(lp)
    a.ldm(0x10, 0x12, ireg=1, bank1=False)
    a.an(0x47, 0xFF); a.jmp(one, cc="NZ")
    a.ld_ro(0x50, 0x10); a.ld_ro(0x51, 0x11); a.ld_ro(0x52, 0x12); a.jmp(st)
    a.label(one); a.movrr(0x50, 0x10); a.movrr(0x51, 0x11); a.movrr(0x52, 0x12)
    a.label(st)
    a.addrr(0x50, 0x14); a.addrr(0x51, 0x15); a.addrr(0x52, 0x16)
    a.stm(0x50, 0x52, ireg=2)
    a.sb(0x46, 1); a.jmp(lp, cc="NZ")
    a.label("CLOSE")                                         # PB[24] = PB[0]
    a.ldw(1, PB); a.ldm(0x50, 0x52, ireg=1); a.stm(0x50, 0x52, ireg=2)
    a.rtn()


def emit_meridian(a):
    """MERI: PB[i] = cos(15i) u - SAT[i], PB[i + 12] = -PB[i]; u = bank-0 $29..$2B."""
    a.label("MERI")
    a.ld0(0x38, 0); a.ldw(1, SAT); a.ldw(2, PB - 1)
    u = 0x29
    for i in range(12):
        a.ldm(0x14, 0x16, ireg=1, bank1=False)
        for c in range(3): cmul_to(a, 0x50 + c, u + c, i)
        for c in range(3): a.subrr(0x50 + c, 0x14 + c)
        a.stm(0x50, 0x52, ireg=2)                            # IZ -> PB + 3 i + 2
        for c in range(3):
            a.cmp(0x50 + c); a.movrr0(0x1C, 0x50 + c); a.st_io(0x1C, 2, 34 + c)
    a.ldw(2, PB + 71); a.jmp("CLOSE")


def neg_test(a, reg):
    """flags: NZ (neg=True jump) when bank-1 reg >= 0 ... helper: bit_i(r, $80): NZ means bit 7 clear."""
    a.bit_i(reg, 0x80)


def emit_tog(a):
    """TOG: row toggles for the segment (X0, Y0) = bank-0 $00, $01 to (X1, Y1) = $03, $04. Uses $06-$0B, bank-1
    $40-$47, $60-$67, I0, IY. imodel.toggles_segment."""
    a.label("TOG")
    sw, ok, ret = L("tsw"), L("tok"), L("tre")
    a.movrr(0x40, 0x04); a.subrr(0x40, 0x01)                 # dy = Y1 - Y0
    a.bit_i(0x40, 0x80); a.jmp(ok, cc="NZ")                   # dy >= 0
    a.cmp(0x40)                                              # swap the ends: X0 <-> X1, Y0 <-> Y1
    a.movrr(0x41, 0x00); a.movrr(0x42, 0x01); a.movrr(0x43, 0x03); a.movrr(0x44, 0x04)
    a.movrr0(0x00, 0x43); a.movrr0(0x01, 0x44); a.movrr0(0x03, 0x41); a.movrr0(0x04, 0x42)
    a.label(ok)
    a.ldw(0, ROWP); a.ld_ro(0x41, 0x01); a.ld_ro(0x42, 0x04)  # r0, r1
    a.movrr0(0x06, 0x41); a.subrr(0x42, 0x06)                  # n rows
    a.jmp(ret, cc="NZ", neg=True)
    # dx, |dx|
    a.movrr(0x43, 0x03); a.subrr(0x43, 0x00); a.ld(0x45, 0)
    pos = L("tdx")
    a.bit_i(0x43, 0x80); a.jmp(pos, cc="NZ"); a.cmp(0x43); a.ld(0x45, 1)
    a.label(pos)
    # slope: I0 = SLP + 32 |dx|, offset dy
    a.movrr0(0x07, 0x43); a.ldw(0, MISC)
    a.movrr0(0x08, 0x43); a.ad(0x08, M_SAH)
    a.ld_ro(0x46, 0x07); a.ld_ro(0x78, 0x08); a.movrr0(0x38, 0x46)     # (M_SAL = 0)
    a.movrr0(0x09, 0x40)
    a.ld_ro(0x60, 0x09); a.sb(0x78, 0x100 - 4); a.ld_ro(0x61, 0x09)    # slope lo, hi
    sp = L("tsp")
    a.an(0x45, 0xFF); a.jmp(sp, cc="NZ", neg=True); a.cmpm(0x60, 0x61)
    a.label(sp)
    # s = S0[X0] + slope * T0[Y0]
    a.ldw(0, S0LP); a.ld_ro(0x62, 0x00); a.ld(0x78, S0HP >> 8); a.ld_ro(0x63, 0x00)
    a.ld(0x78, TOFP >> 8); a.ld_ro(0x44, 0x01)
    a.movrr0(0x0A, 0x60); a.movrr0(0x0B, 0x61)               # slope in bank 0 $0A, $0B (aligned with $62, $63)
    t0, t0e = L("tt"), L("tte")
    a.label(t0); a.an(0x44, 0xFF); a.jmp(t0e, cc="NZ", neg=True)
    a.addm(0x62, 0x0A, 2); a.sb(0x44, 1); a.jmp(t0)
    a.label(t0e)
    for _ in range(2): a.biu(0x60); a.rou(0x61)              # step = 4 slope
    a.movrr0(0x0A, 0x60); a.movrr0(0x0B, 0x61)
    # rows: IY = bitmap byte, I0 = RMP + 2 r
    a.ldw(0, RMP); a.movrr0(0x06, 0x41); a.movrr(0x46, 0x06)
    a.biu(0x46); a.movrr0(0x09, 0x46)                         # 2 r0 (ldm_ro: offset aligned with $79)
    rl = L("trl")
    a.label(rl)
    a.ldm_ro(0x79, 0x09, 2)                                    # $79 = page, $7A = mask
    a.movrr0(0x39, 0x63)                                       # column = s >> 8
    a.ld_io(0x1C, 1, 0); a.xorrr(0x7A, 0x1C); a.movrr0(0x1C, 0x7A); a.st_io(0x1C, 1, 0)
    a.addm(0x62, 0x0A, 2); a.ad(0x09, 2)
    a.sb(0x42, 1); a.jmp(rl, cc="NZ")
    a.label(ret); a.rtn()


HSTART, HFEND = 0x35, 0x36


def emit_cut(a):
    """CUT: the limb angle where front f (bank-0 $08..$0A) -> back b ($0B..$0D) crosses Z = 0: bank-0 $0E
    (and bank-1 $48). imodel.cut."""
    a.label("CUT")
    a.movrr(0x41, 0x0A); a.subrr(0x41, 0x0D); a.movrr0(0x0F, 0x41)          # den
    def ptr(src_b1, base):                                                  # I0 = MISC[base + v], MISC[base + $20 + v]
        a.movrr0(0x06, src_b1); a.ad(0x06, base); a.ldw(0, MISC)
        a.ld_ro(0x46, 0x06); a.ad(0x06, 0x20); a.ld_ro(0x78, 0x06); a.movrr0(0x38, 0x46)
    a.movrr(0x40, 0x0A); ptr(0x40, M_FTL)
    a.ld_ro(0x47, 0x0F)                                                     # fr
    ptr(0x47, M_MTL)
    a.movrr(0x41, 0x0B); a.subrr(0x41, 0x08); a.an(0x41, 63); a.movrr0(0x06, 0x41)
    a.ld_ro(0x42, 0x06); a.addrr(0x42, 0x08)                                # mx
    a.movrr(0x43, 0x0C); a.subrr(0x43, 0x09); a.an(0x43, 63); a.movrr0(0x06, 0x43)
    a.ld_ro(0x44, 0x06); a.addrr(0x44, 0x09)                                # my (Y down)
    a.cmp(0x44)                                                             # y up
    a.ld(0x47, 0)                                                           # bit 0: x < 0, bit 1: y < 0
    xp, yp = L("cxp"), L("cyp")
    a.bit_i(0x42, 0x80); a.jmp(xp, cc="NZ"); a.cmp(0x42); a.ld(0x47, 1)
    a.label(xp)
    a.bit_i(0x44, 0x80); a.jmp(yp, cc="NZ"); a.cmp(0x44); a.sb(0x47, 0x100 - 2)
    a.label(yp)
    a.movrr0(0x06, 0x42); a.movrr0(0x07, 0x44)                              # |x|, |y|
    a.ldw(0, ASP)
    big, qd = L("cbg"), L("cqd")
    a.movrr(0x40, 0x06); a.subrr(0x40, 0x07); a.jmp(big, cc="C")            # |x| < |y|
    a.ld_ro(0x48, 0x07); a.jmp(qd)
    a.label(big); a.ld_ro(0x48, 0x06); a.cmp(0x48); a.sb(0x48, 0x100 - 64)
    a.label(qd)
    # x < 0 xor y < 0: negate; x < 0: + 128
    n1, n2 = L("cn1"), L("cn2")
    a.movrr0(0x1C, 0x47); a.movrr(0x40, 0x1C); a.an(0x40, 1)               # sx
    a.movrr(0x41, 0x1C); a.an(0x41, 2)                                       # sy (0 or 2)
    e1, e2 = L("ce1"), L("ce2")
    # neg iff exactly one: 0 -> no, 1 -> yes, 2 -> yes, 3 -> no
    a.sb(0x41, 0); a.movrr(0x42, 0x1C)
    a.sb(0x42, 1); a.jmp(n1, cc="NZ", neg=True)                              # 1
    a.movrr(0x42, 0x1C); a.sb(0x42, 2); a.jmp(n1, cc="NZ", neg=True)        # 2
    a.jmp(n2)
    a.label(n1); a.cmp(0x48)
    a.label(n2)
    a.an(0x40, 0xFF); a.jmp(e1, cc="NZ", neg=True); a.sb(0x48, 0x80)
    a.label(e1)
    a.movrr0(0x0E, 0x48)
    a.rtn()


def emit_flipa(a):
    """FLIPA: FL[a >> 2] ^= 1 << (a & 3), a = bank-0 $0E."""
    a.label("FLIPA")
    a.ldw(0, A4P); a.ld_ro(0x40, 0x0E); a.ld(0x78, A4B >> 8); a.ld_ro(0x41, 0x0E)
    a.movrr0(0x38, 0x40); a.ld(0x78, FL >> 8)
    a.ld_io(0x1C, 0, 0); a.xorrr(0x41, 0x1C); a.movrr0(0x1C, 0x41); a.st_io(0x1C, 0, 0)
    a.rtn()


def lxy(a, src, dx, dy):
    """bank-0 dx, dy = LX[src], LY[src] (src bank 0)."""
    a.ldw(0, LXP); a.ld_ro(0x40, src); a.ld(0x78, LYP >> 8); a.ld_ro(0x41, src)
    a.movrr0(dx, 0x40); a.movrr0(dy, 0x41)


def xstate_if_gt(a, x, y):
    """STATE ^= 1 when bank-0 x > bank-0 y (unsigned)."""
    sk = L("gt")
    a.movrr(0x40, y); a.subrr(0x40, x); a.jmp(sk, cc="C", neg=True)       # y - x borrows: x > y
    a.xr(STATE, 1)
    a.label(sk)


def emit_segs(a):
    """SEGS: the 24 segments of the circle in PB (imodel.render's inner loop)."""
    a.label("SEGS")
    a.ld0(NFR, 0); a.ld0(HSTART, 0); a.ld0(HFEND, 0); a.ldw(2, PB); a.ld(SEGN, 24)
    lp, nxt, pb, both = L("sl"), L("sn"), L("spb"), L("sbo")
    a.label(lp)
    a.ld(0x7A, PB >> 8); a.ldm(0x00, 0x05, ireg=2, bank1=False); a.sbw(2, 3)
    for z, fl in ((0x02, 0x4A), (0x05, 0x4B)):                              # front flags: z > 0
        nf = L("nf")
        a.ld(fl, 0); a.movrr(0x40, z); a.an(0x40, 0xFF); a.jmp(nf, cc="NZ", neg=True)
        a.bit_i(0x40, 0x80); a.jmp(nf, cc="NZ", neg=True); a.ld(fl, 1)
        a.label(nf)
    c = L("sc")
    a.an(0x4A, 0xFF); a.jmp(pb, cc="NZ", neg=True)
    a.ad(NFR, 1)
    a.an(0x4B, 0xFF); a.jmp(both, cc="NZ")
    # leaving: f = p, b = q
    for k in range(6): a.movrr(0x40 + k, k)
    for k in range(6): a.movrr0(0x08 + k, 0x40 + k)
    a.cal("CUT"); a.movrr(0x40, 0x0E); a.movrr0(START, 0x40); a.ld0(HSTART, 1)
    a.cal("FLIPA"); lxy(a, 0x0E, 0x03, 0x04)
    a.label(both); a.cal("TOG"); a.jmp(nxt)
    a.label(pb)
    a.an(0x4B, 0xFF); a.jmp(nxt, cc="NZ", neg=True)
    # returning: f = q, b = p
    for k in range(6): a.movrr(0x40 + k, k)
    for k in range(3): a.movrr0(0x08 + k, 0x43 + k)
    for k in range(3): a.movrr0(0x0B + k, 0x40 + k)
    a.cal("CUT"); a.cal("FLIPA"); lxy(a, 0x0E, 0x00, 0x01)
    ns, rj = L("sns"), L("srj")
    a.movrr(0x40, HSTART); a.an(0x40, 0xFF); a.jmp(ns, cc="NZ", neg=True)
    xstate_if_gt(a, START, 0x0E); a.ld0(HSTART, 0); a.jmp(rj)
    a.label(ns); a.movrr(0x40, 0x0E); a.movrr0(FEND, 0x40); a.ld0(HFEND, 1)
    a.label(rj); a.cal("TOG")
    a.label(nxt)
    a.sb(SEGN, 1); a.jmp(lp, cc="NZ")
    e = L("se")
    a.movrr(0x40, HSTART); a.an(0x40, 0xFF); a.jmp(e, cc="NZ", neg=True)
    a.movrr(0x40, HFEND); a.an(0x40, 0xFF); a.jmp(e, cc="NZ", neg=True)
    xstate_if_gt(a, START, FEND)
    a.label(e); a.rtn()


def emit_limb(a):
    """LIMB: walk the 64 buckets of FL (imodel.render's last loop). bank-0 $12 = 4 v, $13 = cur, $14 = to,
    $15 = v; bank-1 $50 = FL[v], $51 = count."""
    a.label("SEGA")                                     # TOG from limb angle $13 to $14
    lxy(a, 0x13, 0x00, 0x01); lxy(a, 0x14, 0x03, 0x04); a.jmp("TOG")
    a.label("LIMB")
    a.ld0(0x12, 0); a.ld0(0x15, 0); a.ld(0x51, 64)
    lp, slow, nx = L("ll"), L("lsl"), L("lnx")
    def to(j):                                          # $14 = 4 v + j
        a.movrr(0x40, 0x12); a.movrr0(0x14, 0x40)
        if j: a.ad(0x14, j)
    def if_state(skip): a.an(STATE, 1); a.jmp(skip, cc="NZ", neg=True)
    a.label(lp)
    a.movrr(0x40, 0x12); a.movrr0(0x13, 0x40)           # cur = 4 v
    a.ldw(0, FL); a.ld_ro(0x50, 0x15)
    a.an(0x50, 0xFF); a.jmp(slow, cc="NZ")
    if_state(nx); to(4); a.cal("SEGA"); a.jmp(nx)
    a.label(slow)
    for j in range(4):
        sk, ns = L("lj"), L("lns")
        a.bit_i(0x50, 1 << j); a.jmp(sk, cc="NZ")       # NZ: the bit is clear
        to(j); if_state(ns); a.cal("SEGA")
        a.label(ns); a.xr(STATE, 1); a.movrr(0x40, 0x14); a.movrr0(0x13, 0x40)
        a.label(sk)
    e = L("le")
    if_state(nx); to(4); a.cal("SEGA")
    a.label(nx)
    a.ad(0x12, 4); a.ad(0x15, 1); a.sb(0x51, 1); a.jmp(lp, cc="NZ")
    a.rtn()


def emit_finish(a):
    a.label("FINISH")
    for b in range(8):
        if b % 4 == 0: DK.gfx_cmd(a, b // 4)
        a.ldw(1, (BM + b) << 8); a.ld(0x47, 12); a.ld0(0x1D, 0x00)
        g = L("lc"); a.label(g)
        a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.xorrr(0x48, 0x1D)
        for k in range(1, 8): a.movrr0(0x1D, 0x47 + k); a.xorrr(0x48 + k, 0x1D)
        a.movrr0(0x1D, 0x4F); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x47, 1); a.jmp(g, cc="NZ")
    a.rtn()


PPL, PPH = 0x72, 0x2F           # the path pointer: lo bank 1, hi bank 0


def emit_frame(a):
    """FRAME: one picture into the bitmap (not shown): the frame's path entry at PPL:PPH."""
    a.label("FRAME")
    for b in range(8):                                  # the ring's toggles
        a.ldw(1, TPL + 96 * b); a.ldw(2, ((BM + b) << 8) - 1); a.ld(0x47, 12)
        g = L("tp"); a.label(g)
        a.ldm(0x48, 0x4F, ireg=1); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp(g, cc="NZ")
    a.ldw(2, FL - 1); a.ldm_fill(0x48, 0x4F, 0)
    for _ in range(8): a.stm(0x48, 0x4F, ireg=2)
    a.movrr0(0x39, PPL); a.movrr(0x79, PPH)
    a.ldm(AX, AX + 7, ireg=1, bank1=False); a.ldm(AX + 8, AX + 8, ireg=1, bank1=False)
    a.ld(STATE, 1)
    a.cal("UVEC")
    for k in range(7):
        sg, sk, ck = I.LATS[k]
        a.ld0(0x38, 0)
        for c in range(3):
            if sg == 0: a.ld(0x40 + c, 0)
            else:
                a.ld(0x78, KTP[sk] >> 8); a.ld_ro(0x40 + c, AX + c)
                if sg < 0: a.cmp(0x40 + c)
            a.movrr0(0x14 + c, 0x40 + c)
        if ck is None: a.ld(0x47, 1)
        else: a.ld(0x47, 0); a.ld(0x78, KTP[ck] >> 8)
        a.cal("PARA"); a.cal("SEGS")
        post(a, k)
    for j in range(4):
        a.ldw(1, UB + 9 * j); a.ldm(0x29, 0x2B, ireg=1, bank1=False)
        a.cal("MERI"); a.cal("SEGS")
        post(a, 7 + j)
    a.cal("LIMB")
    a.rtn()


def post(a, k):
    """After circle k's segments: the all-front and none-front terms."""
    na, dn = L("pna"), L("pdn")
    a.movrr(0x40, NFR); a.sb(0x40, 24); a.jmp(na, cc="NZ")
    if k < 7 and I.LATS[k][0] < 0: a.xr(STATE, 1)
    a.jmp(dn)
    a.label(na)
    a.movrr(0x40, NFR); a.an(0x40, 0xFF); a.jmp(dn, cc="NZ")
    if k < 7:
        sg, sk, _ = I.LATS[k]
        d = sg * I.lmul(sk, I.RQ) if sg else 0
        a.movrr(0x40, AX + 2); a.xr(0x40, 0x80); a.sb(0x40, (d + 129) & 255); a.jmp(dn, cc="C")
        a.xr(STATE, 1)
    else:
        j = k - 7
        a.ldw(0, UB); a.ld_io(0x1C, 0, 3 * (3 * j + 6) + 2); a.movrr(0x40, 0x1C)
        a.an(0x40, 0xFF); a.jmp(dn, cc="NZ", neg=True)
        a.bit_i(0x40, 0x80); a.jmp(dn, cc="NZ", neg=True); a.xr(STATE, 1)
    a.label(dn)


def emit_subs(a):
    emit_uvec(a); emit_parallel(a); emit_meridian(a); emit_tog(a); emit_cut(a); emit_flipa(a)
    emit_segs(a); emit_limb(a); emit_finish(a); emit_frame(a)


def set_path(a, f):
    p = PATH + 9 * f
    a.ld(PPL, p & 255); a.ld0(PPH, p >> 8)


def build_one(f, show=False):
    """A ROM drawing frame f once (A .. B), then halting."""
    a = Asm(CODE); a.pst("IE", 0)
    set_path(a, f)
    a.label("A"); a.cal("FRAME")
    if show: a.cal("FINISH")
    a.label("B"); a.jmp("B")
    emit_subs(a)
    return a


def build_loop():
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    a.label("top"); set_path(a, 0); a.ld0(FRM, 0)
    a.label("fr")
    a.cal("FRAME"); a.cal("FINISH")
    a.movrr0(0x39, PPL); a.movrr(0x79, PPH); a.adw(1, 9); a.movrr(PPL, 0x39); a.movrr0(PPH, 0x79)
    a.ad(FRM, 1); a.movrr(0x40, FRM); a.sb(0x40, I.NF); a.jmp("fr", cc="NZ")
    a.label("B")
    a.jmp("top")
    emit_subs(a)
    return a


def rom(a, name):
    b = a.assemble()
    return N.make_rom([(CODE, b)] + tables(), name), len(b)


def model_bitmap(f):
    T = np.zeros((64, 96), bool); I.render(f, T)
    return T ^ ring_bits()


def test(frames):
    bad = 0
    for f in frames:
        a = build_one(f)
        dst, n = rom(a, "rom-boingtest")
        cyc, ram = N.run(dst, a.labels, ram=(BM << 8, 0x800))
        if ram is None: print("no RAM dump (did it reach B?)", cyc); return 1
        got = unbands(bytes(sum((ram[256 * b:256 * b + 96] for b in range(8)), [])))
        want = model_bitmap(f)
        e = int((got != want).sum()); bad += e
        print(f"frame {f}: {cyc} cycles, {e} toggle bits differ (code {n} bytes)")
    return bad


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "test":
        fs = [int(x) for x in sys.argv[2:]] or [0, 13, 40, 77]
        test(fs)
    elif cmd == "rom":
        dst, n = rom(build_loop(), "rom-boing"); print(dst, n, "bytes of code")
