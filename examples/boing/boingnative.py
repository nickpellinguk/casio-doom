#!/usr/bin/env python3
"""The Boing ball, live on the NM-320: imodel.py's integer render in machine code.

Per frame (imodel.py has the arithmetic):
  ORIENT  A, E1, E2 from the path table (9 signed bytes a frame)
  UVEC    U[24] and SAT[12] (sin(15i) A) by the fixed-constant tables
  CIRCLE  each circle's 24 points into PB, then its segments: front tests, cuts to the limb, row toggles (TOG)
  LIMB    the limb arcs, walked once round from the ends' bits in FL
  FINISH  the XOR along the rows, straight to the LCD (freezonenative's)

    python3 boingnative.py test     frame bitmaps against imodel (RAM dumps)
    python3 boingnative.py rom      out/rom-boing (the endless loop)
    python3 boingnative.py bench    cycles a frame
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
for p in (HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "frak"), os.path.join(ROOT, "doom")):
    sys.path.insert(0, p)
import native as N            # doom/native.py: make_rom, run
from asm import Asm, CMD, DAT
from mac import L
import drawkernel as DK
import imodel as I

CODE = 0x1800
BOUNCE = I.RQ != 88                        # BOING_RQ set: the bouncing ball (bounce.py); else the centred one
I_PATH = I.bounce_path() if BOUNCE else [(0, 0)]
ROMNAME, GIF = ("rom-boing-bounce", "boing-bounce.gif") if BOUNCE else ("rom-boing", "boing-native.gif")

# ---- RAM
BM = 0x48                     # bitmap pages $48..$4F: band b at (BM + b) << 8, byte = column
UB = 0x4000                   # U[24] (x, y, z), then U[0] again (the equator's points)
SAT = 0x4050                  # sin(15 i) A for i < 12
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
SLP = T0P + 0x1000           # SLOPE (lo, hi) at SLP + 64 |dx| + 2 dy
FTP = T0P + 0x1800           # FT: FTP + 32 pz + den
MTP = 0xA100                 # MT: MTP + 64 fr + (d & 63)   (17 x 64; past the kept firmware at $9FD0)
ASP = 0xA600                 # ASIN[k], k < 128
PATH = 0xA700                # 96 x 9
POSP = 0xAB00                # the bounce path: 5 bytes a frame (pos_bytes)
# MISC offsets
M_SAL, M_SAH = 0x00, 0x20    # SLP + 32 adx: lo, hi (adx < 32)
M_FTL, M_FTH = 0x40, 0x60    # FTP + 32 pz
M_MTL, M_MTH = 0x80, 0xA0    # MTP + 64 fr (fr <= 16)
M_SLR = 0xC0                 # [hi, lo] of SLP + 64 |dx| at M_SLR + 2 |dx|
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
    t.append((ROWP, bytes(2 * I.ROW0[y] & 255 for y in range(256))))     # 2 ROW0: RMP's index
    t.append((TOFP, bytes(I.T0[y] & 255 for y in range(256))))
    s0 = [(64 * I.sb(x) + I.SOFF) & 0xFFFF for x in range(256)]
    t.append((S0LP, bytes(v & 255 for v in s0))); t.append((S0HP, bytes(v >> 8 for v in s0)))
    t.append((LXP, bytes(v & 255 for v in I.LX))); t.append((LYP, bytes(v & 255 for v in I.LY)))
    m = bytearray(256)
    for d in range(32):
        m[M_SAL + d] = (SLP + 64 * d) & 255; m[M_SAH + d] = (SLP + 64 * d) >> 8
        m[M_FTL + d] = (FTP + 32 * d) & 255; m[M_FTH + d] = (FTP + 32 * d) >> 8
    for f in range(17):
        m[M_MTL + f] = (MTP + 64 * f) & 255; m[M_MTH + f] = (MTP + 64 * f) >> 8
    for d in range(32):
        m[M_SLR + 2 * d] = (SLP + 64 * d) >> 8; m[M_SLR + 2 * d + 1] = (SLP + 64 * d) & 255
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
            v = I.SLOPE[dy][adx]; sl[64 * adx + 2 * dy] = v & 255; sl[64 * adx + 2 * dy + 1] = v >> 8
    t.append((SLP, bytes(sl)))
    t.append((FTP, bytes(I.FT[pz][den] for pz in range(32) for den in range(32))))
    t.append((MTP, bytes(I.MT[f][d] & 255 for f in range(17) for d in range(64))))
    t.append((ASP, bytes(I.ASIN)))
    t.append((PATH, bytes(v & 255 for f in range(I.NF) for v in I.orient_bytes(f))))
    pb = pos_bytes(); assert POSP + len(pb) <= A4P
    t.append((POSP, pb))
    ptr, lists, _ = _LIMB
    assert LLS + len(lists) <= 0x4000, hex(len(lists))
    t += [(LLP, bytes(ptr)), (LLS, lists)]
    return t


A4B = A4P + 0x100

# ---- registers
# bank 0: $00-$05 segment ends p, q (x, y, z); $06-$0E scratch for TOG/CUT; $10-$17 point loop;
#         $20-$28 A, E1, E2; $29-$2B U[3j] (meridians); $30 frame; $31 front count; $32 circle id;
#         $33 start angle, $34 first end ($FF = none) ... ; $1C, $1D bounces
# bank 1: $40-$4F scratch; $50-$57 point loop; $60-$67 TOG; $70 limb state; $71 segment counter
AX, FRM, NFR, START, FEND, HAVE = 0x20, 0x30, 0x31, 0x33, 0x34, 0x35   # HAVE: bit 0 start pending, bit 1 first end seen
STATE, SEGN = 0x70, 0x71
DXC, DY2 = 0x2C, 0x2D          # the frame's offsets: columns, 2 rows (bank 0)
C08, CB, CA = 0x73, 0x74, 0x75  # its first chunk's byte, chunks before, chunks after (bank 1)
PQL, PQH, PCNT = 0x76, 0x37, 0x32   # the position pointer (lo bank 1, hi bank 0), its frame count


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
    """UVEC: U[i] = cos(15i) E1 + sin(15i) E2 into UB (and -U[i] at i + 12, U[0] again at 24); SAT[i] = sin(15i) A.
    Unrolled."""
    a.label("UVEC")
    a.ld0(0x38, 0); a.ldw(2, UB)
    E1, E2 = AX + 3, AX + 6
    for i in range(12):
        for c in range(3):
            cmul_to(a, 0x40, E1 + c, i); smul_to(a, 0x41, E2 + c, i)
            a.movrr0(0x1C, 0x41); a.addrr(0x40, 0x1C)
            a.movrr0(0x1C, 0x40); a.st_io(0x1C, 2, 3 * i + c)
            if i == 0: a.st_io(0x1C, 2, 72 + c)
            a.cmp(0x40); a.movrr0(0x1C, 0x40); a.st_io(0x1C, 2, 3 * (i + 12) + c)
    a.ldw(2, SAT)
    for i in range(12):
        for c in range(3):
            smul_to(a, 0x40, AX + c, i); a.movrr0(0x1C, 0x40); a.st_io(0x1C, 2, 3 * i + c)
    a.rtn()


def emit_parallel(a):
    """PARA (24 points) / PARA12 (every other U): PB[i] = SA + c U[i], then PB[n] = PB[0]. In: I0 = the c table's
    page (low byte 0); bank-0 $14..$16 = SA."""
    for name, n in (("PARA", 24), ("PARA12", 12)):
        a.label(name)
        a.ldw(1, UB); a.ldw(2, PB - 1); a.ld(0x46, n)
        lp = L("pa")
        a.label(lp)
        a.ldm(0x10, 0x12, ireg=1, bank1=False)
        if n == 12: a.adw(1, 3)
        a.ld_ro(0x50, 0x10); a.ld_ro(0x51, 0x11); a.ld_ro(0x52, 0x12)
        a.addrr(0x50, 0x14); a.addrr(0x51, 0x15); a.addrr(0x52, 0x16)
        a.stm(0x50, 0x52, ireg=2)
        a.sb(0x46, 1); a.jmp(lp, cc="NZ")
        if n == 24: a.jmp("CLOSE")
    a.label("CLOSE")                                         # PB[n] = PB[0]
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
        for c in range(3): a.cmp(0x50 + c)
        for c in range(3): a.movrr0(0x10 + c, 0x50 + c)      # (one array move after nmopt)
        a.stm_io(0x10, 0x12, 2, 34)                          # -P[i] at PB + 3 (i + 12)
    a.ldw(2, PB + 71); a.jmp("CLOSE")


def neg_test(a, reg):
    """flags: NZ (neg=True jump) when bank-1 reg >= 0 ... helper: bit_i(r, $80): NZ means bit 7 clear."""
    a.bit_i(reg, 0x80)


def emit_tog(a):
    """TOG: row toggles for the segment (X, Y) = bank-0 ($00, $01) to ($03, $04), which it keeps. Uses $06-$0F,
    bank-1 $40-$47, $60-$63, I0, IY and IZ's high byte $7A. imodel.toggles_segment."""
    a.label("TOG")
    neg = L("tng")
    a.movrr(0x40, 0x04); a.subrr(0x40, 0x01)                 # dy = Y1 - Y0
    a.bit_i(0x40, 0x80); a.jmp(neg, cc="NZ", neg=True)        # dy < 0: the other way round
    tog_body(a, 0x00, 0x01, 0x03, 0x04)
    a.label(neg); a.cmp(0x40)
    tog_body(a, 0x03, 0x04, 0x00, 0x01)


def tog_body(a, xl, yl, xh, yh):
    """TOG from (xl, yl) down to (xh, yh): bank-1 $40 = dy >= 0. Then one tail for each sign of dx."""
    ret, neg = L("tre"), L("txn")
    a.ldw(0, ROWP); a.ld_ro(0x41, yl); a.ld_ro(0x42, yh)     # 2 r0, 2 r1
    a.movrr0(0x06, 0x41); a.subrr(0x42, 0x06)                  # 2 n
    a.jmp(ret, cc="NZ", neg=True)
    a.biu(0x40); a.movrr0(0x08, 0x40)                          # 2 dy (ldm_ro's offset, aligned with $60)
    a.movrr(0x43, xh); a.subrr(0x43, xl)                       # dx
    a.bit_i(0x43, 0x80); a.jmp(neg, cc="NZ", neg=True)
    tog_tail(a, xl, yl, False, ret)
    a.label(neg); a.cmp(0x43)
    tog_tail(a, xl, yl, True, ret)


def tog_tail(a, xl, yl, negdx, ret):
    """bank-1 $43 = |dx|, bank-0 $08 = 2 dy, $41 = 2 r0, $42 = 2 n."""
    a.biu(0x43); a.movrr0(0x10, 0x43)                          # 2 |dx| (aligned with $78)
    a.ldw(0, MISC + M_SLR); a.ldm_ro(0x78, 0x10, 2)            # $78 = row's page, $79 = its low byte
    a.movrr0(0x38, 0x79); a.ldm_ro(0x60, 0x08, 2)              # slope
    if negdx: a.cmpm(0x60, 0x61)
    a.ldw(0, S0LP); a.ld_ro(0x62, xl); a.ld(0x78, S0HP >> 8); a.ld_ro(0x63, xl)   # s = 64 x + SOFF
    a.addrr(0x63, DXC)                                                           # + the frame's column offset
    a.ld(0x78, TOFP >> 8); a.ld_ro(0x44, yl)                                     # t0
    s1, s2 = L("ts1"), L("ts2")
    a.movrr0(0x0A, 0x60); a.movrr0(0x0B, 0x61)
    a.bit_i(0x44, 1); a.jmp(s1, cc="NZ"); a.addm(0x62, 0x0A, 2)
    a.label(s1)
    a.biu(0x60); a.rou(0x61); a.movrr0(0x0A, 0x60); a.movrr0(0x0B, 0x61)
    a.bit_i(0x44, 2); a.jmp(s2, cc="NZ"); a.addm(0x62, 0x0A, 2)
    a.label(s2)
    a.biu(0x60); a.rou(0x61); a.movrr0(0x0A, 0x60); a.movrr0(0x0B, 0x61)        # step = 4 slope
    a.addrr(0x41, DY2); a.movrr0(0x38, 0x41); a.ld(0x78, RMP >> 8)              # I0 = RMP + 2 (r0 + dy)
    rl = L("trl")
    a.label(rl)
    a.ldm(0x79, 0x7A, ireg=0)                                  # $79 = page, $7A = mask
    a.movrr0(0x39, 0x63)                                       # column = s >> 8
    a.ld_io(0x1C, 1, 0); a.xorrr(0x7A, 0x1C); a.movrr0(0x1C, 0x7A); a.st_io(0x1C, 1, 0)
    a.addm(0x62, 0x0A, 2)
    a.sb(0x42, 2); a.jmp(rl, cc="NZ")
    if not negdx: a.label(ret)
    a.rtn()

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
    """SEGS: the 24 segments of the circle at IZ (PB, or UB for the equator): imodel.render's inner loop. The points
    alternate between bank-0 $00-$02 and $03-$05 (TOG takes either order), and whether p is in front is where
    the code is: blocks (parity, p in front)."""
    a.label("SEGS12"); a.ld(SEGN, 12); a.jmp("SEGSN")
    a.label("SEGS"); a.ld(SEGN, 24)
    a.label("SEGSN")
    a.ld0(NFR, 0); a.ld0(HSTART, 0); a.ld0(HFEND, 0)
    blk = {(par, pf): L(f"sb{par}{pf}") for par in (0, 1) for pf in (0, 1)}
    end = L("se")
    def front(z, back):
        a.movrr(0x40, z); a.sb(0x40, 1); a.bit_i(0x40, 0x80); a.jmp(back, cc="NZ", neg=True)
    def step(target): a.sb(SEGN, 1); a.jmp(target, cc="NZ"); a.jmp(end)
    def copy_fb(f, b):                                       # CUT's f, b = bank-0 runs f, b (3 each)
        for k in range(3): a.movrr(0x40 + k, f + k); a.movrr(0x43 + k, b + k)
        for k in range(6): a.movrr0(0x08 + k, 0x40 + k)
    a.ld(0x7A, PB >> 8); a.ldm(0x00, 0x02, ireg=2, bank1=False)
    b0 = L("sb0")
    front(0x02, blk[(0, 0)]); a.jmp(blk[(0, 1)])
    for (par, pf), lab in blk.items():
        p, q = (0x00, 0x03) if par == 0 else (0x03, 0x00)
        nxt = lambda f: blk[(1 - par, f)]
        qb = L("sqb")
        a.label(lab)
        a.ld(0x7A, PB >> 8); a.ldm(q, q + 2, ireg=2, bank1=False)
        front(q + 2, qb)
        a.ad(NFR, 1)
        if pf:
            a.cal("TOG"); step(nxt(1))
        else:                                                # coming back to the front: f = q, b = p
            copy_fb(q, p)
            a.cal("CUT"); a.cal("FLIPA"); lxy(a, 0x0E, p, p + 1)
            ns, rj = L("sns"), L("srj")
            a.movrr(0x40, HSTART); a.an(0x40, 0xFF); a.jmp(ns, cc="NZ", neg=True)
            xstate_if_gt(a, START, 0x0E); a.ld0(HSTART, 0); a.jmp(rj)
            a.label(ns); a.movrr(0x40, 0x0E); a.movrr0(FEND, 0x40); a.ld0(HFEND, 1)
            a.label(rj); a.cal("TOG"); step(nxt(1))
        a.label(qb)
        if pf:                                               # leaving the front: f = p, b = q
            copy_fb(p, q)
            a.cal("CUT"); a.movrr(0x40, 0x0E); a.movrr0(START, 0x40); a.ld0(HSTART, 1)
            a.movrr(0x4E, q); a.movrr(0x4F, q + 1)          # q's x, y: TOG keeps bank-1 $4E, $4F
            a.cal("FLIPA"); lxy(a, 0x0E, q, q + 1)
            a.cal("TOG")
            a.movrr0(q, 0x4E); a.movrr0(q + 1, 0x4F)          # q again, for the next segment
        step(nxt(0))
    a.label(end)
    e = L("se")
    a.movrr(0x40, HSTART); a.an(0x40, 0xFF); a.jmp(e, cc="NZ", neg=True)
    a.movrr(0x40, HFEND); a.an(0x40, 0xFF); a.jmp(e, cc="NZ", neg=True)
    xstate_if_gt(a, START, FEND)
    a.label(e); a.rtn()


def limb_lists():
    """The limb pieces' toggles, precomputed (the limb never moves): L1[a] = chord 4v -> a, L2[a] = chord
    a -> 4v + 4 (v = a >> 2; L2[4v] is the whole piece). Each list: a count, then [2 row, column] a toggle (centred; RUNL moves them).
    Returns (pointer tables blob, lists blob)."""
    def tl(a0, a1):
        T = np.zeros((64, 97), bool); I.limb_seg(T, a0, a1)
        return rel(T)
    lists = bytearray(); ptr = bytearray(1024)
    cache = {}
    for kind in (0, 1):
        for a in range(256):
            v4 = a & ~3
            t = tl(v4, a) if kind == 0 else tl(a, v4 + 4)
            key = tuple(t)
            if key not in cache:
                cache[key] = LLS + len(lists)
                lists.append(len(t))
                for e in t: lists += bytes(e)
            adr = cache[key]
            ptr[512 * kind + a] = adr & 255; ptr[512 * kind + 256 + a] = adr >> 8
    # the ring: two toggles in each of its rows: [2 first row, rows], then [left, right] columns a row
    T = I.ring_toggles(); rows = [r for r in range(64) if T[r].any()]
    assert all(T[r].sum() == 2 for r in rows) and rows == list(range(rows[0], rows[-1] + 1))
    adr = LLS + len(lists); lists += bytes([2 * rows[0], len(rows)])
    for r in rows: lists += bytes(int(c) for c in np.nonzero(T[r])[0])
    return ptr, bytes(lists), adr


def rel(T):
    """Toggles of the centred ball as [2 row, column] entries (RUNL adds the frame's offsets)."""
    rows, cols = np.nonzero(T)
    return [(2 * r, c) for r, c in zip(rows, cols)]


LLP = 0x3000                   # pointer tables: L1 lo, L1 hi, L2 lo, L2 hi (a page each)
LLS = 0x3400                   # the lists


_LIMB = limb_lists()
RINGL = _LIMB[2]                 # the ring's list, after the limb's


def run_list(a, src, kind):
    """Apply list L1/L2[bank-0 src]: IY walks it, IZ addresses the bitmap ($3A = column, $7A = page, $7B = mask)."""
    a.ldw(0, LLP + 512 * kind); a.ld_ro(0x40, src); a.ld(0x78, (LLP + 512 * kind + 256) >> 8); a.ld_ro(0x79, src)
    a.movrr0(0x39, 0x40)
    a.cal("RUNL")


def emit_limb(a):
    """LIMB: walk the 64 buckets of FL (imodel.render's last loop), the pieces from the lists; a piece between
    two ends in one bucket by TOG. bank-0 $12 = 4 v, $13 = cur, $14 = to, $15 = v, $16 = 1 while cur = 4 v;
    bank-1 $50 = FL[v], $51 = count."""
    a.label("RUNL")
    e, lp = L("re"), L("rl")
    a.ldm(0x52, 0x52, ireg=1); a.an(0x52, 0xFF); a.jmp(e, cc="NZ", neg=True)
    a.ld(0x78, RMP >> 8)
    a.label(lp)
    a.ldm(0x53, 0x54, ireg=1); a.addrr(0x53, DY2); a.addrr(0x54, DXC)        # 2 row, column, moved
    a.movrr0(0x38, 0x53); a.ldm(0x7A, 0x7B, ireg=0)                         # $7A = page, $7B = mask
    a.movrr0(0x3A, 0x54)
    a.ld_io(0x1C, 2, 0); a.xorrr(0x7B, 0x1C); a.movrr0(0x1C, 0x7B); a.st_io(0x1C, 2, 0)
    a.sb(0x52, 1); a.jmp(lp, cc="NZ")
    a.label(e); a.rtn()
    a.label("SEGA")                                     # TOG from limb angle $13 to $14
    lxy(a, 0x13, 0x00, 0x01); lxy(a, 0x14, 0x03, 0x04); a.jmp("TOG")
    a.label("LIMB")
    a.ld0(0x12, 0); a.ld0(0x15, 0); a.ld(0x51, 64)
    lp, slow, nx = L("ll"), L("lsl"), L("lnx")
    def if_state(skip): a.an(STATE, 1); a.jmp(skip, cc="NZ", neg=True)
    a.label(lp)
    a.ldw(0, FL); a.ld_ro(0x50, 0x15)
    a.an(0x50, 0xFF); a.jmp(slow, cc="NZ")
    if_state(nx); run_list(a, 0x12, 1); a.jmp(nx)
    a.label(slow)
    a.movrr(0x40, 0x12); a.movrr0(0x13, 0x40); a.ld0(0x16, 1)    # cur = 4 v, at the start
    for j in range(4):
        sk, ns, mid, pd = L("lj"), L("lns"), L("lmd"), L("lpd")
        a.bit_i(0x50, 1 << j); a.jmp(sk, cc="NZ")       # NZ: the bit is clear
        a.movrr(0x40, 0x12); a.movrr0(0x14, 0x40)
        if j: a.ad(0x14, j)
        if_state(ns)
        a.movrr(0x40, 0x16); a.an(0x40, 0xFF); a.jmp(mid, cc="NZ", neg=True)
        run_list(a, 0x14, 0); a.jmp(ns)                 # 4 v -> a
        a.label(mid); a.cal("SEGA")                     # end -> end, in one bucket
        a.label(ns); a.xr(STATE, 1); a.movrr(0x40, 0x14); a.movrr0(0x13, 0x40); a.ld0(0x16, 0)
        a.label(sk)
    if_state(nx); run_list(a, 0x13, 1)                  # cur -> 4 v + 4 (L2[4 v] when cur = 4 v)
    a.label(nx)
    a.ad(0x12, 4); a.ad(0x15, 1); a.sb(0x51, 1); a.jmp(lp, cc="NZ")
    a.rtn()

def nch():
    """How many 8-column chunks the ball and ring cover, wherever they are."""
    r0, r1, c0, c1 = I.extent()
    return max(min(11, (c1 + dx) >> 3) - ((c0 + dx) >> 3) + 1 for dx, _ in I_PATH)


def pos_bytes():
    """A frame of the path: [dx, 2 dy, 8 c, c, 12 - NCH - c] (c: the first chunk FINISH works on)."""
    n = nch(); r0, r1, c0, c1 = I.extent(); out = bytearray()
    for dx, dy in I_PATH:
        c = min((c0 + dx) >> 3, 12 - n)
        out += bytes(v & 255 for v in (dx, 2 * dy, 8 * c, c, 12 - n - c))
    return bytes(out)


def emit_ring(a):
    """RING: the ring's two toggles a row, moved; I0 steps through RMP a row at a time."""
    a.label("RING")
    a.ldw(1, RINGL); a.ldm(0x53, 0x54, ireg=1)                              # 2 first row, rows
    a.addrr(0x53, DY2); a.movrr0(0x38, 0x53); a.ld(0x78, RMP >> 8)
    lp = L("rg")
    a.label(lp)
    a.ldm(0x7A, 0x7B, ireg=0); a.movrr0(0x1B, 0x7B)                         # page, mask (kept in $1B)
    a.ldm(0x55, 0x56, ireg=1); a.addrr(0x55, DXC); a.addrr(0x56, DXC)
    for c in (0x55, 0x56):
        a.movrr0(0x3A, c); a.ld_io(0x1C, 2, 0); a.movrr(0x57, 0x1B); a.xorrr(0x57, 0x1C)
        a.movrr0(0x1C, 0x57); a.st_io(0x1C, 2, 0)
    a.sb(0x54, 1); a.jmp(lp, cc="NZ")
    a.rtn()


def emit_finish(a):
    """FINISH: per band, zeros for the chunks left of the ball; NCH chunks XORed along the rows, 8 columns in
    registers, straight to the LCD, each cleared behind it; zeros for the rest."""
    a.label("FINISH")
    n = nch()
    a.ldm_fill(0x58, 0x5F, 0)
    def zeros(cnt):
        sk, lp = L("fz"), L("fzl")
        a.movrr0(0x1D, cnt); a.movrr(0x56, 0x1D); a.an(0x56, 0xFF); a.jmp(sk, cc="NZ", neg=True)
        a.label(lp); a.stlem(0x58, 0x5F, DAT); a.sb(0x56, 1); a.jmp(lp, cc="NZ")
        a.label(sk)
    for b in range(8):
        if b % 4 == 0: DK.gfx_cmd(a, b // 4)
        zeros(CB)
        a.ld(0x79, BM + b); a.movrr0(0x39, C08); a.ld(0x7A, BM + b); a.movrr0(0x3A, C08); a.sbw(2, 1)
        a.ld(0x57, n); a.ld0(0x1D, 0x00)
        g = L("lc"); a.label(g)
        a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.xorrr(0x48, 0x1D)
        for k in range(1, 8): a.movrr0(0x1D, 0x47 + k); a.xorrr(0x48 + k, 0x1D)
        a.movrr0(0x1D, 0x4F); a.stlem(0x48, 0x4F, DAT); a.stm(0x58, 0x5F, ireg=2)
        a.sb(0x57, 1); a.jmp(g, cc="NZ")
        zeros(CA)
    a.rtn()


def emit_clear(a):
    """CLEAR: the whole bitmap to 0 (once: FRAME only rewrites chunks C0..C1)."""
    a.label("CLEAR")
    a.ldw(2, (BM << 8) - 1); a.ldm_fill(0x48, 0x4F, 0); a.ld(0x47, 0)
    g = L("cl"); a.label(g); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp(g, cc="NZ")
    a.rtn()


PPL, PPH = 0x72, 0x2F           # the path pointer: lo bank 1, hi bank 0


def emit_frame(a):
    """FRAME: one picture into the bitmap (not shown): the frame's path entry at PPL:PPH."""
    a.label("FRAME")
    a.movrr0(0x39, PQL); a.movrr(0x79, PQH)             # the position
    a.ldm(DXC, DY2, ireg=1, bank1=False); a.ldm(C08, CA, ireg=1)
    a.cal("RING")                                       # the ring's toggles (FINISH left the bitmap clear)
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
        if ck is None: a.ldw(2, UB)                     # the equator: U itself
        else: a.ld(0x78, KTP[ck] >> 8); a.cal("PARA" if I.NPK[k] == 24 else "PARA12"); a.ldw(2, PB)
        a.cal("SEGS" if I.NPK[k] == 24 else "SEGS12")
        post(a, k)
    for j in range(4):
        a.ldw(1, UB + 9 * j); a.ldm(0x29, 0x2B, ireg=1, bank1=False)
        a.cal("MERI"); a.ldw(2, PB); a.cal("SEGS")
        post(a, 7 + j)
    a.cal("LIMB")
    a.rtn()


def post(a, k):
    """After circle k's segments: the all-front and none-front terms."""
    na, dn = L("pna"), L("pdn")
    a.movrr(0x40, NFR); a.sb(0x40, I.NPK[k]); a.jmp(na, cc="NZ")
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
    emit_segs(a); emit_limb(a); emit_ring(a); emit_finish(a); emit_clear(a); emit_frame(a)


def set_path(a, f):
    p = PATH + 9 * f
    a.ld(PPL, p & 255); a.ld0(PPH, p >> 8)


def set_pos(a, k):
    p = POSP + 5 * k
    a.ld(PQL, p & 255); a.ld0(PQH, p >> 8); a.ld0(PCNT, k)


def build_one(f, show=False):
    """A ROM drawing frame f of the loop once (A .. B), then halting."""
    a = Asm(CODE); a.pst("IE", 0)
    set_path(a, f % I.NF); set_pos(a, f % len(I_PATH)); a.cal("CLEAR")
    a.label("A"); a.cal("FRAME")
    if show: a.cal("FINISH")
    a.label("B"); a.jmp("B")
    emit_subs(a)
    return a


def build_loop():
    a = Asm(CODE); a.pst("IE", 0)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)                # the display on (freezonenative's start)
    a.cal("CLEAR")
    a.label("A")
    set_pos(a, 0)
    a.label("top"); set_path(a, 0); a.ld0(FRM, 0)
    a.label("fr")
    a.cal("FRAME"); a.cal("FINISH")
    a.label("SHOT")
    a.movrr0(0x39, PQL); a.movrr(0x79, PQH); a.adw(1, 5); a.movrr(PQL, 0x39); a.movrr0(PQH, 0x79)
    pn = L("pn")
    a.ad(PCNT, 1); a.movrr(0x40, PCNT); a.sb(0x40, len(I_PATH)); a.jmp(pn, cc="NZ"); set_pos(a, 0)
    a.label(pn)
    a.movrr0(0x39, PPL); a.movrr(0x79, PPH); a.adw(1, 9); a.movrr(PPL, 0x39); a.movrr0(PPH, 0x79)
    a.ad(FRM, 1); a.movrr(0x40, FRM); a.sb(0x40, I.NF); a.jmp("fr", cc="NZ")
    a.label("B")
    a.jmp("top")
    emit_subs(a)
    return a


def rom(a, name):
    spec = os.environ.get("NMOPT", "all")              # tools/nmopt.py; NMOPT=off skips it
    if spec not in ("off", "0", "none", ""):
        import nmopt
        ps = nmopt.PASSES if spec == "all" else tuple(p for p in spec.split(",") if p)
        a.nmopt_stats = nmopt.optimize([a], a.labels["UVEC"], passes=ps)
    b = a.assemble()
    assert CODE + len(b) <= LLP, f"code {len(b)} bytes"
    return N.make_rom([(CODE, b)] + tables(), name), len(b)


def save_gif(frames, cycles, path, hz=910_000):
    """LCD frames (True = dark) at the emulator's own pace: each frame's delay from the cycle counts."""
    from PIL import Image
    ims = [Image.fromarray(np.where(f, 40, 200).astype(np.uint8)).resize((96 * 4, 64 * 4), Image.NEAREST) for f in frames]
    t = [round((c - cycles[0]) * 100 / hz) for c in cycles] + [round((2 * cycles[-1] - cycles[-2] - cycles[0]) * 100 / hz)]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=[10 * (b - a) for a, b in zip(t, t[1:])], loop=0)


def M2ring():
    import model2 as M2
    return M2.ring_template()


def model_bitmap(f):
    """Frame f's toggles, moved to its place (columns 0..96)."""
    T = np.zeros((64, 97), bool); I.render(f % I.NF, T); I.ring_toggles(T)
    dx, dy = I_PATH[f % len(I_PATH)]
    return I.shifted(T, dx, dy)


def test(frames):
    bad = 0
    for f in frames:
        a = build_one(f)
        dst, n = rom(a, "rom-boingtest")
        cyc, ram = N.run(dst, a.labels, ram=(BM << 8, 0x800))
        if ram is None: print("no RAM dump (did it reach B?)", cyc); return 1
        got = unbands(bytes(sum((ram[256 * b:256 * b + 96] for b in range(8)), [])))
        want = model_bitmap(f)[:, :96]
        e = int((got != want).sum()); bad += e
        print(f"frame {f}: {cyc} cycles, {e} toggle bits differ (code {n} bytes)")
    return bad


def record(dst, labels, ms):
    """Run the loop ROM for ms emulated ms, one picture each time a frame is shown (BENCH_SHOT): [(cycle, img)]."""
    import subprocess, tempfile, glob, re
    d = tempfile.mkdtemp()
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_SHOT=f"{labels['SHOT']:04X}")
    sc = os.path.join(d, "s.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nscale 1\nrecord {d}\nwait {ms}\nrecord off\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = [int(l.split()[2]) for l in out.splitlines() if l.startswith("SHOT ")]
    frames = []
    for i, c in enumerate(cyc):
        p = os.path.join(d, f"frame{i:05d}.pgm")
        if os.path.exists(p): frames.append((c, read_pgm(p)))
    return frames


def read_pgm(path):
    b = open(path, "rb").read()
    parts = b.split(maxsplit=4)
    w, h = int(parts[1]), int(parts[2])
    return np.frombuffer(parts[4][-w * h:], np.uint8).reshape(h, w)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "test":
        fs = [int(x) for x in sys.argv[2:]] or [0, 13, 40, 77]
        test(fs)
    elif cmd == "rom":
        dst, n = rom(build_loop(), ROMNAME); print(dst, n, "bytes of code")
    elif cmd == "rec":
        a = build_loop(); dst, n = rom(a, ROMNAME)
        fr = record(dst, a.labels, int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
        cyc = np.diff([c for c, _ in fr])
        print(len(fr), "frames; cycles a frame", cyc.min() if len(cyc) else None, int(cyc.mean()) if len(cyc) else None, cyc.max() if len(cyc) else None)
        period = I.NF * len(I_PATH) // math.gcd(I.NF, len(I_PATH))
        first = fr[0][1] < 128
        f0 = next(f for f in range(period) if (I.picture(model_bitmap(f)) == first).all())   # it ran before the recording
        ok = sum(bool(((img < 128) == I.picture(model_bitmap(f0 + i))).all()) for i, (c, img) in enumerate(fr))
        print(ok, "of", len(fr), f"shown frames match the model exactly (from frame {f0})")
        save_gif([img < 128 for _, img in fr], [c for c, _ in fr], os.path.join(HERE, GIF))
