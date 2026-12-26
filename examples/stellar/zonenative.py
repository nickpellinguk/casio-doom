#!/usr/bin/env python3
"""Native (NM-320) real-time dungeon renderer: zoneint.py's integer model, run on the fx-7000G.

Built on the Doom renderer's routines (doom/native.py: LOG, EXP, MUL) and checked against the
model on the emulator, frame by frame.

    python3 examples/stellar/zonenative.py setup      # milestone checks
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "frak"), os.path.join(ROOT, "doom")]
import native as N                      # doom/native.py
from asm import Asm, CMD, DAT
from mac import ld16, mov16, add16, sub16, mov8, test8, neg8, L, S
import extrom
import zoneint as M

CODE, CODE2 = 0x1800, 0xA0A0          # (CODE2 up to the kept firmware at $B120)
LOGM, EXPM = 0x0000, 0x0100             # (N.LOGM, N.EXPM: LOG and EXP read them there)
SINT = 0x0400                           # 1024 signed bytes
HTAB = 0x0300                           # heights, 2 bytes each
POSE = 0x8000                           # px, pz, a, eyh (2 bytes each) per frame
ZMAP, ZPTR, LISTS = 0x8800, 0x8A00, 0x8B00    # zone of cell (i, j) at ZMAP + 256 (j >> 3) + 32 (j & 7) + i;
RECS, SIDES = 0x9300, 0x9600                  # per zone: list address, count; lists: item record addresses
# RAM
CXT, CZT, ZXT, ZZT = 0x5000, 0x5060, 0x5100, 0x5160      # 30 x 3 bytes each
LDH = 0x5200                            # per height: log lo, hi, eye below, eye at
VARS = 0x5280
LOGBUF = 0x5300                         # (tests) 16 bytes per item visited
LNB = 0x5300                            # per line (ff, fc, bf, bc) 16 bytes: cs ce y0 st vb va Y (lo, hi)
IV = 0x52C0                             # item vars: c0, c1, flags
C0V, C1V, NLV, SWPV, OPNV, BLKN = IV, IV + 1, IV + 2, IV + 3, IV + 4, IV + 5
YAV, YBV = 0x52D0, 0x52D4               # a line's ends, 24-bit
FLV = IV + 15                           # the item's flags
COLS, OPENA = 0x5400, 0x5D00            # per column 16 bytes: top, bottom, Y ff, fc, bf, bc (+0x4000); open (c)
BIAS = 0x407F                           # stored Y + BIAS: its top byte is the row (+64) of (Y + 127) >> 8
BLK = 0x5A00                            # crease list: columns, first rows, rows after (a page each), up to 255
BM = 0x48                               # bitmap pages $48..$4F: row band b, column c at $4800 + 256 b + c
ROWPG, ROWBIT, PFX0, PFX1 = 0x0D00, 0x0D80, 0x0C00, 0x0E00  # (65 rows: row 64 is a dummy page)
DUMMY = 0x5F  # row -> bitmap page, LCD bit; running xor of a byte (LCD order)
# bank-0 registers
PX, PZ, ANG, EYH = 0x30, 0x32, 0x34, 0x36
T1, KP = N.T1, N.KP


def neg16(a, r): N.neg16(a, r)
def isneg(a, r): N.isneg(a, r)


def emit_setup(a):
    """The frame's pose (bank-0 PX..EYH) -> the corner tables and the per-height logs."""
    # sines: sn = SIN[a], cs = SIN[a + 256]
    a.movrr(0x57, ANG + 1); a.an(0x57, 3); a.sb(0x57, (-(SINT >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)
    a.movrr(0x78, 0x1D); a.movrr(0x57, ANG); a.movrr0(0x38, 0x57)
    a.ldm(0x60, 0x60, ireg=0, bank1=True)                                # $60 = sn
    a.movrr(0x57, ANG + 1); a.sb(0x57, 0xFF); a.an(0x57, 3); a.sb(0x57, (-(SINT >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)
    a.movrr(0x78, 0x1D); a.movrr(0x57, ANG); a.movrr0(0x38, 0x57)
    a.ldm(0x61, 0x61, ireg=0, bank1=True)                                # $61 = cs
    a.ld(0x62, 0); a.movrr0(0x1D, 0x60); a.subrr(0x62, 0x1D)            # $62 = -sn
    for base, p, k in ((CXT, PX, 0x61), (CZT, PZ, 0x62), (ZXT, PX, 0x60), (ZZT, PZ, 0x61)):
        mov16(a, T1, p); a.movrr0(KP, k); a.cal("MUL")
        a.ld0(0x00, 0); a.movrr0(0x01, k); a.ld0(0x02, 0)
        sx = L("sx"); a.movrr(0x57, 0x01); a.an(0x57, 0x80); a.jmp(sx, cc="NZ", neg=True); a.ld0(0x02, 0xFF)
        a.label(sx)
        a.ldw(2, base - 1); a.ld(0x5E, 30)
        lp = L("tb"); a.label(lp)
        for r in range(3): a.st_inc(0x50 + r, 2)
        a.addm(0x50, 0x00, 3); a.sb(0x5E, 1); a.jmp(lp, cc="NZ")
    # per height: d = eye - h; [log |d| (lo, hi), d < 0, d == 0]
    a.ld(0x63, len(M.HEIGHTS)); a.ldw(1, HTAB); a.ldw(2, LDH - 1)
    a.label("ldh")
    a.ldm(0x08, 0x09, ireg=1, bank1=False)                                 # h
    mov16(a, 0x00, EYH); sub16(a, 0x00, 0x08)
    a.ld(0x64, 0); a.ld(0x65, 0)
    pz_ = L("lp"); isneg(a, 0x00); a.jmp(pz_, cc="NZ", neg=True); a.ld(0x64, 1); neg16(a, 0x00)
    a.label(pz_)
    nz_ = L("ln"); test8(a, 0x00); a.jmp(nz_, cc="NZ"); test8(a, 0x01); a.jmp(nz_, cc="NZ"); a.ld(0x65, 1)
    a.label(nz_)
    a.cal("LOG")
    a.movrr(0x48, 0x02); a.movrr(0x49, 0x03)
    for r in (0x48, 0x49, 0x64, 0x65): a.st_inc(r, 2)
    a.sb(0x63, 1); a.jmp("ldh", cc="NZ")


# ---------------------------------------------------------------- items
CA, ZA, CB, ZB = 0x08, 0x0A, 0x0C, 0x0E      # the item's ends (bank 0 pairs)
LZA, LZB, MZA, MZB = 0x10, 0x12, 0x14, 0x16
XA, XB = 0x18, 0x1A
NUM, DEN, LT, TMP, TMP2, SA, SB = 0x20, 0x22, 0x24, 0x26, 0x28, 0x2A, 0x2C
TRUA, TRUB, STAT = 0x66, 0x67, 0x65          # bank 1
LCNT, SPLO, SPHI, RLO, RHI = 0x76, 0x6E, 0x6F, 0x74, 0x75


def jneg(a, r, yes): isneg(a, r); a.jmp(yes, cc="NZ")


def jpos(a, r, yes):                         # r > 0 (signed 16)
    no = L("jp"); isneg(a, r); a.jmp(no, cc="NZ")
    test8(a, r); a.jmp(yes, cc="NZ"); test8(a, r + 1); a.jmp(yes, cc="NZ")
    a.label(no)


def jzero(a, r, yes):
    no = L("jz"); test8(a, r); a.jmp(no, cc="NZ"); test8(a, r + 1); a.jmp(yes, cc="NZ", neg=True)
    a.label(no)


def jbelow_near(a, z, yes):                  # z < NEAR (signed)
    no, hz = L("bn"), L("bz")
    a.movrr(0x57, z + 1); a.an(0x57, 0xFF); a.jmp(hz, cc="NZ", neg=True)
    a.an(0x57, 0x80); a.jmp(yes, cc="NZ"); a.jmp(no)
    a.label(hz); a.movrr(0x57, z); a.sb(0x57, M.NEAR); a.jmp(yes, cc="C")
    a.label(no)


def addi16(a, r, v): ld16(a, 0x2E, v & 0xFFFF); add16(a, r, 0x2E)


def sar3(a, dst, src):                       # dst = src >> 3 (arithmetic 16-bit)
    a.movrr(0x40, src); a.movrr(0x41, src + 1)
    for _ in range(3): a.movrr(0x42, src + 1); a.biu(0x42); a.rod(0x41); a.rod(0x40)
    a.movrr0(dst, 0x40); a.movrr0(dst + 1, 0x41)


def emit_corner(a):
    """CORNER: bank-1 $5C = 3i, $5D = 3j -> c in T1 ($04), z in $06: (T[i] + T'[j]) >> 5, 16 bits."""
    a.label("CORNER")
    for tx, tz, dst in ((CXT, CZT, 0x04), (ZXT, ZZT, 0x06)):
        a.movrr0(0x38, 0x5C); a.ld(0x78, tx >> 8); a.ldm(0x50, 0x52, ireg=0, bank1=True)
        a.movrr(0x57, 0x5D) if False else None
        a.movrr0(0x1D, 0x5D); a.movrr(0x57, 0x1D); a.sb(0x57, (-(tz & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
        a.ld(0x78, tz >> 8); a.ldm(0x00, 0x02, ireg=0, bank1=False)
        a.addm(0x50, 0x00, 3)
        a.movrr0(0x1D, 0x52); a.movrr(0x5B, 0x1D); a.an(0x5B, 0x80)
        a.didm(0x52, 0x50); p = L("c4")
        a.an(0x5B, 0xFF); a.jmp(p, cc="NZ", neg=True); a._reg_imm(0x06, 0x52, 0xF0)   # sign fill (OR)
        a.label(p)
        a.movrr0(0x1D, 0x52); a.movrr(0x5B, 0x1D); a.biu(0x5B); a.rod(0x52); a.rod(0x51); a.rod(0x50)   # one more
        a.movrr0(dst, 0x50); a.movrr0(dst + 1, 0x51)
    a.rtn()


def emit_toward(a):
    """TWA: (CA, ZA) moved toward (CB, ZB) by NUM / DEN of the way, each coordinate by logs."""
    emit_tw(a, "TWA", CA, ZA, CB, ZB)
    a.label("SWAP")
    for r0, r1 in ((CA, CB), (ZA, ZB), (LZA, LZB), (MZA, MZB), (SA, SB)):
        mov16(a, TMP, r0); mov16(a, r0, r1); mov16(a, r1, TMP)
    a.movrr0(0x1C, TRUA); a.movrr0(0x1D, TRUB); a.movrr(TRUA, 0x1D); a.movrr(TRUB, 0x1C)
    a.rtn()
    emit_lzp(a, "", CA, ZA, LZA, MZA)


def emit_tw(a, name, CP, ZP, CQ, ZQ):
    a.label(name)
    mov16(a, 0x00, NUM); a.cal("LOG"); mov16(a, LT, 0x02)
    mov16(a, 0x00, DEN); a.cal("LOG"); sub16(a, LT, 0x02)
    for p, q in ((CP, CQ), (ZP, ZQ)):
        sk = L("tw"); mov16(a, TMP, q); sub16(a, TMP, p); jzero(a, TMP, sk)
        a.ld(0x64, 0); ps = L("tp"); isneg(a, TMP); a.jmp(ps, cc="NZ", neg=True); a.ld(0x64, 1); neg16(a, TMP)
        a.label(ps); mov16(a, 0x00, TMP); a.cal("LOG"); add16(a, 0x02, LT); a.cal("EXP")
        pd = L("td"); a.an(0x64, 0xFF); a.jmp(pd, cc="NZ", neg=True); neg16(a, 0x00)
        a.label(pd); add16(a, p, 0x00)
        a.label(sk)
    a.rtn()


def emit_lzp(a, sfx, CA, ZA, LZA, MZA):
    a.label("LZM" + sfx)                                              # LZA = LOG(ZA), MZA = EXP(LZA + LM)
    mov16(a, 0x00, ZA); a.cal("LOG"); mov16(a, LZA, 0x02)
    addi16(a, 0x02, M.LM); a.cal("EXP"); mov16(a, MZA, 0x00); a.rtn()
    a.label("PROJ" + sfx)                                             # TMP = X of (CA, LZA)
    ld16(a, TMP, M.X0); z = L("pz"); jzero(a, CA, z)
    mov16(a, 0x00, CA); a.ld(0x64, 0); ps = L("pp"); isneg(a, 0x00); a.jmp(ps, cc="NZ", neg=True); a.ld(0x64, 1); neg16(a, 0x00)
    a.label(ps); a.cal("LOG"); sub16(a, 0x02, LZA); addi16(a, 0x02, M.LX); a.cal("EXP")
    pn = L("pn"); a.an(0x64, 0xFF); a.jmp(pn, cc="NZ"); add16(a, TMP, 0x00); a.rtn()
    a.label(pn); sub16(a, TMP, 0x00)
    a.label(z); a.rtn()


def emit_items(a, log=False, columns=False):
    """The zone's list: per item up to its projection (the rest is milestone 3)."""
    # zone of the camera's cell
    a.movrr(0x57, PZ + 1); a.shl(0x57, 5); a.movrr0(0x1D, 0x57); a.movrr(0x57, PX + 1); a.addrr(0x57, 0x1D)
    a.movrr0(0x38, 0x57)
    a.movrr(0x57, PZ + 1); a.shr(0x57, 3); a.sb(0x57, (-(ZMAP >> 8)) & 0xFF); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ldm(0x56, 0x56, ireg=0, bank1=True)
    a.movrr0(0x1D, 0x56); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.addrr(0x57, 0x1D)        # 3z
    a.sb(0x57, (-(ZPTR & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, ZPTR >> 8)
    a.ldm(0x48, 0x4A, ireg=0, bank1=True)
    a.movrr0(0x39, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x79, 0x1D); a.movrr(LCNT, 0x1D) if False else None
    a.movrr0(0x1D, 0x4A); a.movrr(LCNT, 0x1D)
    if log: a.ldw(2, LOGBUF - 1)
    a.label("IT")
    a.an(LCNT, 0xFF); a.jmp("IT_done", cc="NZ", neg=True)
    if columns: ldv8(a, 0x57, OPNV); a.an(0x57, 0xFF); a.jmp("IT_done", cc="NZ", neg=True)
    a.sb(LCNT, 1)
    a.ldm(0x48, 0x49, ireg=1, bank1=True)                             # record address
    if columns: a.ldw(0, IV + 6); a.movrr0(0x1D, 0x79); a.st_io(0x39, 0, 0); a.st_io(0x1D, 0, 1)   # the list pointer (I1)
    a.movrr0(0x38, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x78, 0x1D)
    if log: a.movrr(0x4E, 0x48); a.movrr(0x4F, 0x49) if False else None
    a.movrr0(0x1D, 0x48); a.movrr(RLO, 0x1D); a.movrr0(0x1D, 0x49); a.movrr(RHI, 0x1D)   # (kept for the log)
    a.ldm(0x68, 0x6D, ireg=0, bank1=True); a.ldm(0x60, 0x63, ireg=0, bank1=True)
    # side: the camera's cell below pos on the item's axis -> the low side's record
    a.movrr0(0x1D, 0x69); ax = L("ax"); sd = L("sd"); hi_ = L("sh")
    a.an(0x68, 0xFF); a.jmp(ax, cc="NZ")
    a.movrr(0x57, PX + 1); a.subrr(0x57, 0x1D); a.jmp(hi_, cc="C", neg=True); a.jmp(sd)
    a.label(ax); a.movrr(0x57, PZ + 1); a.subrr(0x57, 0x1D); a.jmp(hi_, cc="C", neg=True)
    a.label(sd); a.movrr0(0x1D, 0x6A); a.movrr(SPLO, 0x1D); a.movrr0(0x1D, 0x6B); a.movrr(SPHI, 0x1D); a.jmp(sd + "x")
    a.label(hi_); a.movrr0(0x1D, 0x6C); a.movrr(SPLO, 0x1D); a.movrr0(0x1D, 0x6D); a.movrr(SPHI, 0x1D)
    a.label(sd + "x")
    a.ld(STAT, 1); a.an(SPHI, 0xFF); a.jmp("IT_end", cc="NZ", neg=True)
    a.ld(STAT, 2)
    # corners
    for ci, cj, c, z in ((0x60, 0x61, CA, ZA), (0x62, 0x63, CB, ZB)):
        a.movrr0(0x1D, ci); a.movrr(0x5C, 0x1D); a.movrr0(0x1D, cj); a.movrr(0x5D, 0x1D)
        a.cal("CORNER"); mov16(a, c, 0x04); mov16(a, z, 0x06)
    # quick reject: both beyond one side of |c| < z - z/8, or both nearer than NEAR
    for c, z, dst in ((CA, ZA, SA), (CB, ZB, SB)):
        sar3(a, TMP, z); mov16(a, TMP2, z); sub16(a, TMP2, TMP)                # W
        mov16(a, dst, c); sub16(a, dst, TMP2)                                   # c - W
        mov16(a, NUM if dst == SA else DEN, c); neg16(a, NUM if dst == SA else DEN)
        sub16(a, NUM if dst == SA else DEN, TMP2)                               # -c - W
    q1, q2, q3 = L("q1"), L("q2"), L("q3")
    jpos(a, SA, q1); a.jmp(q2)
    a.label(q1); jpos(a, SB, "IT_end")
    a.label(q2); jpos(a, NUM, q3); a.jmp(q3 + "n")
    a.label(q3); jpos(a, DEN, "IT_end")
    a.label(q3 + "n")
    n0, n1 = L("n0"), L("n1")
    jbelow_near(a, ZA, n0); a.jmp(n1)
    a.label(n0); jbelow_near(a, ZB, "IT_end")
    a.label(n1)
    a.ld(TRUA, 1); a.ld(TRUB, 1)
    # the near plane
    for zp, zq, tw, tr in ((ZA, ZB, "TWA", TRUA), (ZB, ZA, "TWB", TRUB)):
        sk = L("nr")
        jbelow_near(a, zp, sk + "y"); a.jmp(sk)
        a.label(sk + "y")
        ld16(a, NUM, M.NEAR); sub16(a, NUM, zp); mov16(a, DEN, zq); sub16(a, DEN, zp)
        a.cal(tw); ld16(a, zp, M.NEAR); a.ld(tr, 0)
        a.label(sk)
    a.cal("LZM"); a.cal("LZMB")
    # the view's sides
    for sg in (1, -1):
        for c, mz, dst in ((CA, MZA, SA), (CB, MZB, SB)):
            mov16(a, dst, c)
            if sg < 0: neg16(a, dst)
            sub16(a, dst, mz)
        p0, p1, dn = L("s0"), L("s1"), L("sd")
        jpos(a, SA, p0); jpos(a, SB, p1); a.jmp(dn)
        a.label(p0); jpos(a, SB, "IT_end")
        mov16(a, NUM, SA); mov16(a, DEN, SA); sub16(a, DEN, SB)
        a.cal("TWA"); a.ld(TRUA, 0); a.cal("LZM"); a.jmp(dn)
        a.label(p1)
        mov16(a, NUM, SB); mov16(a, DEN, SB); sub16(a, DEN, SA)
        a.cal("TWB"); a.ld(TRUB, 0); a.cal("LZMB")
        a.label(dn)
    # projection
    a.cal("PROJ"); mov16(a, XA, TMP); a.cal("PROJB"); mov16(a, XB, TMP)
    a.ld(STAT, 3)
    if columns: emit_columns(a)
    a.label("IT_end")
    if columns: a.ldw(0, IV + 6); a.ld_io(0x39, 0, 0); a.ld_io(0x1D, 0, 1); a.movrr(0x79, 0x1D)
    if log:
        a.st_inc(RLO, 2); a.st_inc(RHI, 2)
        a.st_inc(STAT, 2)
        a.movrr0(0x1D, TRUB); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.movrr0(0x1D, TRUA); a.addrr(0x57, 0x1D)
        a.st_inc(0x57, 2)
        a.stm(CA, ZB + 1, ireg=2, bank1=False); a.stm(XA, XB + 1, ireg=2, bank1=False)
    a.jmp("IT")
    a.label("IT_done")


# ---------------------------------------------------------------- milestone 3: lines, columns, the screen
def ldv8(a, r, adr): a.ldw(0, adr); a.ldm(r, r, ireg=0, bank1=True)          # bank-1 r <- RAM byte
def stv8(a, r, adr): a.ldw(0, adr); a.movrr0(0x1D, r); a.st_io(0x1D, 0, 0)    # RAM byte <- bank-1 r
def ldv(a, r, adr, n=2): a.ldw(0, adr); a.ldm(r, r + n - 1, ireg=0, bank1=False)   # bank-0 run <- RAM
def stv(a, r, adr, n=2):
    a.ldw(0, adr)
    for k in range(n): a.st_io(r + k, 0, k)


def _opn(a, op, dst, src, n):
    s_ = S(src)
    for k in range(n): a.movrr(s_ + k, dst + k)
    op(s_, src, n)
    for k in range(n): a.movrr0(dst + k, s_ + k)


def add24(a, d, s_): _opn(a, a.addm, d, s_, 3)
def sub24(a, d, s_): _opn(a, a.subm, d, s_, 3)
def mov24(a, d, s_):
    for k in range(3): a.movrr(0x57, s_ + k); a.movrr0(d + k, 0x57)
def ld24(a, d, v):
    for k in range(3): a.ld0(d + k, (v >> (8 * k)) & 0xFF)
def neg24(a, r):
    s_ = S(r); a.ld(s_, 0); a.ld(s_ + 1, 0); a.ld(s_ + 2, 0); a.subm(s_, r, 3)
    for k in range(3): a.movrr0(r + k, s_ + k)
def jneg24(a, r, yes): test8(a, r + 2, 0x80); a.jmp(yes, cc="NZ")
def jzero24(a, r, yes):
    no = L("z3")
    for k in range(3): test8(a, r + k); a.jmp(no, cc="NZ")
    a.jmp(yes); a.label(no)
def sx16(a, d, s_):                            # 24-bit d <- sign-extended 16-bit s_
    mov16(a, d, s_); a.ld0(d + 2, 0); p = L("sx"); test8(a, s_ + 1, 0x80); a.jmp(p, cc="NZ", neg=True); a.ld0(d + 2, 0xFF)
    a.label(p)


V24, T24, YW = 0x04, 0x28, 0x20            # 24-bit scratch (bank 0)
LZC, LW, LDY, LS_ = 0x24, 0x2C, 0x08, 0x0A  # (LZA/LZB are copied out first: LDY, LS_ reuse them)
XR = 0x1F


def emit_m3_subs(a):
    # YAT: YW (24-bit) = Y256 of the height whose LDH offset is bank-1 $5D, at the end whose log z is LZC
    a.label("YAT")
    a.movrr0(0x38, 0x5D); a.ld(0x78, LDH >> 8); a.ldm(0x02, 0x03, ireg=0, bank1=False); a.ldm(0x48, 0x49, ireg=0, bank1=True)
    ld24(a, YW, M.Y0)
    a.an(0x49, 0xFF); nz = L("yz"); a.jmp(nz, cc="NZ", neg=True); a.rtn()
    a.label(nz)
    sub16(a, 0x02, LZC); addi16(a, 0x02, M.LY)
    big, dn = L("yb"), L("yd")
    test8(a, 0x03, 0x80); a.jmp(big + "n", cc="NZ")
    a.movrr(0x57, 0x03); a.sb(0x57, 16); a.jmp(big, cc="C", neg=True)
    a.label(big + "n"); a.cal("EXP"); mov16(a, V24, 0x00); a.ld0(V24 + 2, 0); a.jmp(dn)
    a.label(big); addi16(a, 0x02, -2048); a.cal("EXP"); a.ld0(V24, 0); mov16(a, V24 + 1, 0x00)
    a.label(dn)
    ng = L("yn"); a.an(0x48, 0xFF); a.jmp(ng, cc="NZ"); add24(a, YW, V24); a.rtn()
    a.label(ng); sub24(a, YW, V24); a.rtn()
    # CLAMP: bank-0 pair $00 = YW clamped to LOB..HIB
    a.label("CLAMP")
    slow, t1 = L("cs"), L("ct")
    a.movrr(0x57, YW + 2); a.an(0x57, 0xFF); a.jmp(t1, cc="NZ")
    a.movrr(0x57, YW + 1); a.sb(0x57, 0x7F); a.jmp(slow, cc="C", neg=True); mov16(a, 0x00, YW); a.rtn()
    a.label(t1); a.xr(0x57, 0xFF); a.jmp(slow, cc="NZ")
    a.movrr(0x57, YW + 1); a.sb(0x57, 0xC0); a.jmp(slow, cc="C"); mov16(a, 0x00, YW); a.rtn()
    a.label(slow)
    mov24(a, T24, YW); ld24(a, V24, M.LOB & 0xFFFFFF); sub24(a, T24, V24)
    lo_ = L("cl"); jneg24(a, T24, lo_)
    ld24(a, T24, M.HIB); sub24(a, T24, YW); hi_ = L("ch"); jneg24(a, T24, hi_)
    mov16(a, 0x00, YW); a.rtn()
    a.label(lo_); ld16(a, 0x00, M.LOB & 0xFFFF); a.rtn()
    a.label(hi_); ld16(a, 0x00, M.HIB); a.rtn()
    # LOG24: $02,$03 = log of the 24-bit V24 (top two bytes when the top one is set)
    a.label("LOG24")
    t = L("l3"); test8(a, V24 + 2); a.jmp(t, cc="NZ")
    mov16(a, 0x00, V24); a.cal("LOG"); a.rtn()
    a.label(t); mov16(a, 0x00, V24 + 1); a.cal("LOG"); addi16(a, 0x02, 2048); a.rtn()
    # TOGL: toggle row bank-0 $07 of column XR
    a.label("TOGL")
    a.ldw(0, ROWBIT - 64); a.ld_ro(0x5E, 0x07); a.ldw(0, ROWPG - 64); a.ld_ro(0x5F, 0x07)
    a.movrr(0x57, XR); a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x5F); a.movrr(0x78, 0x1D)
    a.ld_io(0x1C, 0, 0); a.movrr(0x57, 0x1C); a.movrr0(0x1D, 0x5E); a.xorrr(0x57, 0x1D); a.movrr0(0x1C, 0x57)
    a.st_io(0x1C, 0, 0); a.rtn()
    # BLKP: push (bank-1 $5C column, $5D first row, $5E row after) onto the crease list (3 pages)
    a.label("BLKP")
    ldv8(a, 0x5F, BLKN); a.movrr0(0x1D, 0x5F); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); full = L("bf")
    a.jmp(full, cc="NZ", neg=True)
    a.movrr0(0x38, 0x5F)
    for k, r in enumerate((0x5C, 0x5D, 0x5E)):
        a.ld(0x78, (BLK >> 8) + k); a.movrr0(0x1D, r); a.st_io(0x1D, 0, 0)
    a.sb(0x5F, 0xFF); stv8(a, 0x5F, BLKN)
    a.label(full); a.rtn()


def jlt16(a, x, y, yes):                       # x < y (signed, no overflow): sign of x - y
    s_ = S(y); a.movrr(s_, x); a.movrr(s_ + 1, x + 1); a.subm(s_, y, 2); a.an(s_ + 1, 0x80); a.jmp(yes, cc="NZ")


def max16(a, d, x, y):                         # d = max(x, y)
    t = L("mx"); mov16(a, d, x); jlt16(a, y, x, t); mov16(a, d, y); a.label(t)


def min16(a, d, x, y):
    t = L("mn"); mov16(a, d, x); jlt16(a, x, y, t); mov16(a, d, y); a.label(t)


def colq(a, src, add, dst1):
    """bank-1 dst1 = (src + add) >> 4 (unsigned 16-bit; 255 if it doesn't fit a byte)."""
    mov16(a, 0x26, src); addi16(a, 0x26, add)
    a.movrr(0x44, 0x26); a.movrr(0x45, 0x27); ng = L("cg"); a.an(0x45, 0x80); a.jmp(ng, cc="NZ")
    a.movrr(0x45, 0x27); a.shr16(0x44, 0x45, 4)
    a.movrr0(0x1D, 0x44); a.movrr(dst1, 0x1D)
    ok = L("cq"); a.an(0x45, 0xFF); a.jmp(ok, cc="NZ", neg=True); a.ld(dst1, 0xFF); a.jmp(ok)
    a.label(ng); a.ld(dst1, 0)
    a.label(ok)


def b1min(a, d, x):                            # bank-1 d = min(d, bank-1 x) (unsigned)
    t = L("bm"); a.movrr0(0x1D, x); a.movrr(0x57, 0x1D); a.movrr0(0x1C, d); a.subrr(0x57, 0x1C)
    a.jmp(t, cc="C", neg=True); a.movrr(d, 0x1D) if False else None
    a.movrr0(0x1D, x); a.movrr(d, 0x1D); a.label(t)


def b1max(a, d, x):                            # bank-1 d = max(d, bank-1 x) (unsigned)
    t = L("bx"); a.movrr0(0x1D, d); a.movrr(0x57, 0x1D); a.movrr0(0x1C, x); a.subrr(0x57, 0x1C)
    a.jmp(t, cc="C", neg=True); a.movrr0(0x1D, x); a.movrr(d, 0x1D); a.label(t)


YA24, DY24, TP, BT, NT, NBT = 0x14, 0x0C, 0x08, 0x0A, 0x18, 0x1A
YFF, YFC, YBF, YBC, YH, YL = 0x0C, 0x0E, 0x10, 0x12, 0x14, 0x16
CS_, CE_ = 0x73, 0x71                          # bank 1 (line setup); $72 up, $73 outside/beyond
HFF, HFC, HBF, HBC = 0x68, 0x69, 0x6A, 0x6B   # bank 1: the side's height offsets (4k)


def emit_columns(a):
    # left end first
    a.ld(0x56, 0); o = L("or"); mov16(a, 0x26, XB); sub16(a, 0x26, XA); jneg(a, 0x26, o + "s"); a.jmp(o)
    a.label(o + "s"); a.cal("SWAP"); mov16(a, 0x26, XA); mov16(a, XA, XB); mov16(a, XB, 0x26); a.ld(0x56, 1)
    a.label(o); stv8(a, 0x56, SWPV)
    a.movrr0(0x38, SPLO); a.movrr0(0x1D, SPHI); a.movrr(0x78, 0x1D); a.ldm(HFF, HBC, ireg=0, bank1=True)
    a.label("P_scan")
    # anything open where it lands?
    colq(a, XA, 16, 0x70); a.an(0x70, 0xFF); z = L("sz"); a.jmp(z, cc="NZ"); a.ld(0x70, 1)
    a.label(z); a.sb(0x70, 1)                                                       # lo
    colq(a, XB, 16, 0x71); a.ld(0x72, 96); b1min(a, 0x71, 0x72)                     # hi
    a.movrr0(0x1D, 0x70); a.movrr(0x57, 0x71) if False else None
    a.movrr0(0x1D, 0x71); a.movrr(0x57, 0x1D); a.movrr0(0x1C, 0x70); a.subrr(0x57, 0x1C)   # hi - lo
    a.jmp("IT_end", cc="C"); a.jmp("IT_end", cc="NZ", neg=True)
    a.movrr0(0x38, 0x70); a.ld(0x78, OPENA >> 8)
    sc = L("sc"); a.label(sc); a.ldm(0x56, 0x56, ireg=0, bank1=True); a.an(0x56, 0xFF); a.jmp(sc + "y", cc="NZ")
    a.sb(0x57, 1); a.jmp(sc, cc="NZ"); a.jmp("IT_end")
    a.label(sc + "y")
    a.label("P_corner")
    # corner lines at true ends
    ldv8(a, 0x56, SWPV)
    for e, (tru, xr, lz) in enumerate(((TRUA, XA, LZA), (TRUB, XB, LZB))):
        nx = L("ce")
        a.an(tru, 0xFF); a.jmp(nx, cc="NZ", neg=True)
        colq(a, xr, 16, 0x77); a.an(0x77, 0xFF); a.jmp(nx, cc="NZ", neg=True)
        a.movrr0(0x1D, 0x77); a.movrr(0x57, 0x1D); a.sb(0x57, 97); a.jmp(nx, cc="C", neg=True)
        a.sb(0x77, 1)                                                            # the column
        a.movrr0(0x38, 0x77); a.ld(0x78, OPENA >> 8); a.ldm(0x57, 0x57, ireg=0, bank1=True)
        a.an(0x57, 0xFF); a.jmp(nx, cc="NZ", neg=True)
        # its list: SP + 4 (end 0), or past it (end 1); this end is end SWP ^ e
        a.movrr0(0x38, SPLO); a.movrr0(0x1D, SPHI); a.movrr(0x78, 0x1D); a.ldm(0x48, 0x4C, ireg=0, bank1=True)  # (I0 -> n0's list)
        a.movrr0(0x1D, 0x56); a.movrr(0x57, 0x1D); a.xr(0x57, e); f0 = L("c0"); a.jmp(f0, cc="NZ", neg=True)
        a.movrr0(0x1D, 0x4C); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D)            # skip 2 n0 bytes
        sk = L("ck"); a.label(sk); a.an(0x57, 0xFF); a.jmp(f0 + "s", cc="NZ", neg=True)
        a.ldm(0x48, 0x48, ireg=0, bank1=True); a.sb(0x57, 1); a.jmp(sk)
        a.label(f0 + "s"); a.ldm(0x4C, 0x4C, ireg=0, bank1=True)
        a.label(f0)                                                              # $4C = count, I0 at the pairs
        a.movrr0(0x1D, 0x4C); a.movrr(0x71, 0x1D)
        mov16(a, LZC, lz)
        cl = L("cl"); a.label(cl); a.an(0x71, 0xFF); a.jmp(nx, cc="NZ", neg=True)
        a.ldm(0x5D, 0x5D, ireg=0, bank1=True); a.ldm(0x70, 0x70, ireg=0, bank1=True)
        a.movrr0(0x1D, 0x78); a.movrr(0x73, 0x1D); a.movrr(0x57, 0x38); a.movrr0(0x1D, 0x57); a.movrr(0x72, 0x1D)   # save I0
        a.cal("YAT"); a.cal("CLAMP"); mov16(a, YH, 0x00)
        a.movrr0(0x1D, 0x70); a.movrr(0x5D, 0x1D); a.cal("YAT"); a.cal("CLAMP"); mov16(a, YL, 0x00)
        # window of that column
        colptr(a, 0, 0x77); a.ldm_io(TP, BT + 1, 0, 0)
        addi16(a, YH, BIAS); addi16(a, YL, BIAS)
        umax16(a, 0x26, YH, TP); umin16(a, 0x28, YL, BT)
        ns = L("cn"); jult16(a, 0x26, 0x28, ns + "y"); a.jmp(ns)
        a.label(ns + "y")
        a.movrr(0x57, 0x27); a.movrr0(0x1D, 0x57); a.movrr(0x5D, 0x1D)
        a.movrr(0x57, 0x29); a.movrr0(0x1D, 0x57); a.movrr(0x5E, 0x1D)
        a.movrr(0x57, 0x29); a.subrr(0x57, 0x27); a.jmp(ns, cc="C"); a.jmp(ns, cc="NZ", neg=True)
        a.sb(0x5D, BIAS >> 8); a.sb(0x5E, BIAS >> 8)
        a.movrr0(0x1D, 0x77); a.movrr(0x5C, 0x1D); a.cal("BLKP")
        a.label(ns)
        a.movrr0(0x38, 0x72); a.movrr0(0x1D, 0x73); a.movrr(0x78, 0x1D)         # restore I0
        a.sb(0x71, 1); a.jmp(cl)
        a.label(nx)
    if PROF.get("nolines"): a.jmp("IT_end")
    a.label("P_lines")
    # columns c0 .. c1
    colq(a, XA, 23, 0x70); a.an(0x70, 0xFF); z = L("c0"); a.jmp(z, cc="NZ"); a.ld(0x70, 1)
    a.label(z); a.sb(0x70, 1)
    colq(a, XB, 23, 0x71); a.sb(0x71, 1); a.ld(0x72, 96); b1min(a, 0x71, 0x72)
    a.movrr0(0x1D, 0x71); a.movrr(0x57, 0x1D); a.movrr0(0x1C, 0x70); a.subrr(0x57, 0x1C)
    a.jmp("IT_end", cc="C"); a.jmp("IT_end", cc="NZ", neg=True)
    stv8(a, 0x70, C0V); stv8(a, 0x71, C1V)
    mov16(a, 0x00, XB); sub16(a, 0x00, XA); a.cal("LOG"); mov16(a, LW, 0x02)
    # item flags ($47): 1 portal, 2 riser, 4 lintel, 8 dot at the new top, 16 dot at the new bottom
    def hcmp(x, y):                                  # carry: bank-1 x < bank-1 y
        a.movrr0(0x1D, y); a.movrr0(0x1C, x); a.movrr(0x57, 0x1C); a.subrr(0x57, 0x1D)
    def ldh_neg(hreg):                               # $4A = eye below h, $4B = eye at h
        a.movrr0(0x38, hreg); a.ld(0x78, LDH >> 8); a.ldm(0x48, 0x4B, ireg=0, bank1=True)
    a.ld(0x73, 0); fd = L("fg")
    a.movrr0(0x1D, HBF); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF); a.jmp(fd, cc="NZ", neg=True)
    a.ld(0x73, 1)
    n1 = L("f1"); hcmp(HFF, HBF); a.jmp(n1, cc="C", neg=True); a.xr(0x73, 2)
    ldh_neg(HBF); a.movrr0(0x1D, 0x4B); a.orrr(0x4A, 0x1D); a.an(0x4A, 0xFF); a.jmp(n1 + "b", cc="NZ", neg=True); a.xr(0x73, 16)
    a.jmp(n1 + "b")
    a.label(n1); hcmp(HBF, HFF); a.jmp(n1 + "b", cc="C", neg=True); a.xr(0x73, 16)
    a.label(n1 + "b")
    n2 = L("f2"); hcmp(HBC, HFC); a.jmp(n2, cc="C", neg=True); a.xr(0x73, 4)
    ldh_neg(HBC); a.an(0x4A, 0xFF); a.jmp(n2 + "b", cc="NZ"); a.xr(0x73, 8)
    a.jmp(n2 + "b")
    a.label(n2); hcmp(HFC, HBC); a.jmp(n2 + "b", cc="C", neg=True); a.xr(0x73, 8)
    a.label(n2 + "b")
    a.label(fd)
    stv8(a, 0x73, FLV)
    # the lines (bf only under a riser, bc only over a lintel: otherwise never read)
    for k, hr in enumerate((HFF, HFC, HBF, HBC)):
        sk = L("lk")
        if k >= 2: ldv8(a, 0x57, FLV); a.an(0x57, 2 * (k - 1)); a.jmp(sk, cc="NZ", neg=True)
        a.movrr0(0x1D, hr); a.movrr(0x5D, 0x1D); a.ld(0x77, (LNB & 0xFF) + 16 * k); a.cal("LINE")
        a.label(sk)
    a.label("ln_done")
    if PROF.get("noloop"): a.jmp("IT_end")
    if PROF.get("noloop"): a.jmp("IT_end")
    a.label("P_fill")
    # each line's Y for every column, into the column records
    for k in range(4):
        sk = L("fk")
        if k >= 2: ldv8(a, 0x57, FLV); a.an(0x57, 2 * (k - 1)); a.jmp(sk, cc="NZ", neg=True)
        a.ld(0x77, (LNB & 0xFF) + 16 * k); a.ld(0x5D, 4 + 2 * k); a.cal("FILL")
        a.label(sk)
    a.label("fl_done")
    if PROF.get("stop1"):
        a.ldw(0, 0x5E00); a.movrr0(0x00, 0x79); a.st_io(0x39, 0, 0); a.st_io(0x00, 0, 1); a.jmp("B")
    ldv8(a, 0x73, FLV)
    a.label("P_loop")
    # the column loop: I1 at the column's record, I2 at its open byte
    ldv8(a, 0x71, C0V); colptr(a, 1, 0x71)
    a.movrr0(0x3A, 0x71); a.ld(0x7A, OPENA >> 8)
    ldv8(a, 0x72, C1V); a.movrr0(0x1C, 0x71); a.subrr(0x72, 0x1C)                 # columns to go
    ldv8(a, 0x70, OPNV)
    a.label("CL")
    a.ld_io(0x07, 2, 0); a.movrr(0x57, 0x07); a.an(0x57, 0xFF); a.jmp("CLn", cc="NZ", neg=True)
    a.ldm_io(TP, YFC + 1, 1, 0)
    por = L("po")
    def flag(bit, no): a.bit_i(0x73, bit); a.jmp(no, cc="NZ")     # (BIT: flags of ~reg & bit)
    flag(1, por + "n"); a.jmp(por)
    a.label(por + "n"); span(a, YFC, YFF)
    a.jmp("CLc")
    a.label(por); a.ldm_io(YBF, YBC + 1, 1, 8)
    n1 = L("p1"); flag(2, n1); span(a, YBF, YFF); a.label(n1)
    n2 = L("p2"); flag(4, n2); span(a, YFC, YBC); a.label(n2)
    def dot_if(y, bit):
        sk = L("dt"); flag(bit, sk)
        jult16(a, y, TP, sk); jult16(a, y, BT, sk + "y"); a.jmp(sk)
        a.label(sk + "y")
        a.movrr0(0x1D, 0x71); a.movrr(0x5C, 0x1D)
        ld16(a, 0x04, BIAS); a.movrr(0x44, y); a.movrr(0x45, y + 1); a.subm(0x44, 0x04, 2)
        a.movrr0(0x1D, 0x45); a.movrr(0x5D, 0x1D); a.movrr(0x5E, 0x1D); a.sb(0x5E, 0xFF)
        a.cal("BLKP")
        a.label(sk)
    t1 = L("w1")
    flag(4, t1); umax16(a, NT, TP, YBC); dot_if(YBC, 8); a.jmp(t1 + "d")
    a.label(t1); umax16(a, NT, TP, YFC); dot_if(YFC, 8)
    a.label(t1 + "d")
    t2 = L("w2")
    flag(2, t2); umin16(a, NBT, BT, YBF); dot_if(YBF, 16); a.jmp(t2 + "d")
    a.label(t2); umin16(a, NBT, BT, YFF); dot_if(YFF, 16)
    a.label(t2 + "d")
    a.stm_io(NT, NBT + 1, 1, 0)
    jult16(a, NT, NBT, "CLn"); a.jmp("CLx")
    a.label("CLc")                                   # a solid wall closes the column (its window is never read again)
    a.label("CLx")
    a.ld0(0x07, 0); a.st_io(0x07, 2, 0); a.sb(0x70, 1)
    a.label("CLn")
    a.sb(0x71, 0xFF); a.adw(1, 16); a.adw(2, 1)
    a.sb(0x72, 1); a.jmp("CL", cc="NZ")
    stv8(a, 0x70, OPNV)
    a.jmp("IT_end")


def toggle(a, row):
    """Flip bitmap row (bank-0 row + 64) of the column in XR (I0 free)."""
    a.ldw(0, ROWBIT - 64); a.ld_ro(0x5E, row); a.ldw(0, ROWPG - 64); a.ld_ro(0x78, row)
    a.movrr0(0x38, 0x71)
    a.ld_io(0x1C, 0, 0); a.xorrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)


def span(a, yh, yl):
    """White rows of (yh, yl) inside (TP, BT): toggles at the first row and the row after, from top bytes."""
    t, u, no = L("sa"), L("sb"), L("sn")
    a.movrr(0x57, TP + 1); a.subrr(0x57, yh + 1); a.movrr(0x57, yh + 1); a.jmp(t, cc="C")
    a.movrr(0x57, TP + 1)
    a.label(t); a.movrr0(0x06, 0x57)                                     # ra = max
    a.movrr(0x57, BT + 1); a.subrr(0x57, yl + 1); a.movrr(0x57, BT + 1); a.jmp(u, cc="C")
    a.movrr(0x57, yl + 1)
    a.label(u); a.movrr0(0x07, 0x57)                                     # rb = min
    a.subrr(0x57, 0x06); a.jmp(no, cc="C"); a.jmp(no, cc="NZ", neg=True)  # rb <= ra: nothing
    toggle(a, 0x06); toggle(a, 0x07)
    a.label(no)


def jult16(a, x, y, yes):                      # x < y, unsigned (bank-0 pairs)
    s_ = S(y); a.movrr(s_, x); a.movrr(s_ + 1, x + 1); a.tsbm(s_, y, 2); a.jmp(yes, cc="C")


def umax16(a, d, x, y):
    t = L("ux"); mov16(a, d, x); jult16(a, y, x, t); mov16(a, d, y); a.label(t)


def umin16(a, d, x, y):
    t = L("un"); mov16(a, d, x); jult16(a, x, y, t); mov16(a, d, y); a.label(t)


def colptr(a, ireg, c1):
    """I<ireg> = COLS + 16 c, c in bank-1 c1."""
    a.movrr0(0x1D, c1); a.movrr(0x44, 0x1D); a.ld(0x45, 0); a.shl16(0x44, 0x45, 4)
    a.sb(0x45, -(COLS >> 8) & 0xFF)
    a.movrr0(0x38 + ireg, 0x44); a.movrr0(0x1D, 0x45); a.movrr(0x78 + ireg, 0x1D)


def emit_fill(a):
    """FILL: the line record at $52:$77 into the records' Y at offset $5D, columns c0..c1, +BIAS."""
    a.label("FILL")
    a.movrr0(0x38, 0x77); a.ld(0x78, LNB >> 8); a.ldm(0x48, 0x4F, ireg=0, bank1=True); a.ldm(0x50, 0x51, ireg=0, bank1=True)
    # $48 cs, $49 ce, $4A y0, $4C st, $4E vb, $50 va
    ldv8(a, 0x43, C0V); ldv8(a, 0x42, C1V)
    b1min(a, 0x48, 0x42); b1min(a, 0x49, 0x42)
    colptr(a, 1, 0x43)
    # I1 += offset - 1 (stm pre-increments)
    a.movrr0(0x1D, 0x5D); a.movrr(0x57, 0x39); a.addrr(0x57, 0x1D); a.sb(0x57, 1); a.movrr0(0x39, 0x57)
    for r in (0x0A, 0x0E, 0x10): ld16(a, r, BIAS)
    a.addm(0x4A, 0x0A, 2); a.addm(0x4E, 0x0E, 2); a.addm(0x50, 0x10, 2)
    # before cs: vb
    def run(cnt, lo, lbl):                   # store bank-1 pair lo cnt times
        a.movrr0(0x1D, lo); a.movrr(0x40, 0x1D); a.movrr0(0x1D, lo + 1); a.movrr(0x41, 0x1D)
        a.an(cnt, 0xFF); a.jmp(lbl + "x", cc="NZ", neg=True)
        a.label(lbl); a.stm(0x40, 0x41, ireg=1); a.adw(1, 14); a.sb(cnt, 1); a.jmp(lbl, cc="NZ")
        a.label(lbl + "x")
    a.movrr0(0x1D, 0x48); a.movrr(0x46, 0x1D); a.movrr0(0x1C, 0x43); a.subrr(0x46, 0x1C)
    run(0x46, 0x4E, L("fv"))
    # cs .. ce: y0, then += st saturating (BIAS: the band is 0 .. HIB + BIAS)
    a.movrr0(0x1D, 0x49); a.movrr(0x46, 0x1D); a.movrr0(0x1C, 0x48); a.subrr(0x46, 0x1C)
    dn = L("fd"); a.an(0x46, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    a.movrr0(0x1D, 0x4A); a.movrr(0x40, 0x1D); a.movrr0(0x1D, 0x4B); a.movrr(0x41, 0x1D)
    a.movrr0(0x00, 0x4C); a.movrr0(0x01, 0x4D)
    a.stm(0x40, 0x41, ireg=1); a.adw(1, 14); a.sb(0x46, 1)
    ld16(a, 0x08, (M.HIB + BIAS + 1) & 0xFFFF)
    up, dl, cu, cd = L("fu"), L("fl"), L("fcu"), L("fcd")
    a.an(0x4D, 0x80); a.jmp(up + "e", cc="NZ", neg=True)
    ld16(a, 0x08, (M.LOB + BIAS) & 0xFFFF); a.an(0x46, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    a.label(dl)
    a.addm(0x40, 0x00, 2); a.jmp(cd, cc="C", neg=True); a.tsbm(0x40, 0x08, 2); a.jmp(cd, cc="C")
    a.stm(0x40, 0x41, ireg=1); a.adw(1, 14); a.sb(0x46, 1); a.jmp(dl, cc="NZ"); a.jmp(dn)
    a.label(cd); a.ld(0x40, (M.LOB + BIAS) & 0xFF); a.ld(0x41, ((M.LOB + BIAS) >> 8) & 0xFF); a.jmp(cu + "r")
    a.label(up + "e"); a.an(0x46, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    a.label(up)
    a.addm(0x40, 0x00, 2); a.jmp(cu, cc="C"); a.tsbm(0x40, 0x08, 2); a.jmp(cu, cc="C", neg=True)
    a.stm(0x40, 0x41, ireg=1); a.adw(1, 14); a.sb(0x46, 1); a.jmp(up, cc="NZ"); a.jmp(dn)
    a.label(cu); ld16(a, 0x2E, (M.HIB + BIAS) & 0xFFFF); a.movrr(0x40, 0x2E); a.movrr(0x41, 0x2F)
    a.label(cu + "r")
    a.stm(0x40, 0x41, ireg=1); a.adw(1, 14); a.sb(0x46, 1); a.jmp(cu + "r", cc="NZ")
    a.label(dn)
    # ce .. c1: va
    a.movrr0(0x1D, 0x42); a.movrr(0x46, 0x1D); a.movrr0(0x1C, 0x49); a.subrr(0x46, 0x1C)
    run(0x46, 0x50, L("fa"))
    a.rtn()


def emit_m3_subs2(a):
    # SPAN: white rows of (YH, YL) inside (TP, BT): toggles at the first row and the row after
    a.label("SPAN")
    umax16(a, 0x26, YH, TP); umin16(a, 0x28, YL, BT)
    no = L("sn"); jult16(a, 0x26, 0x28, no + "y"); a.rtn()
    a.label(no + "y")
    addi16(a, 0x26, 127); addi16(a, 0x28, 127)
    a.movrr(0x57, 0x29); a.subrr(0x57, 0x27); a.jmp(no, cc="C"); a.jmp(no, cc="NZ", neg=True)
    a.movrr(0x57, 0x27); a.movrr0(0x07, 0x57); a.cal("TOGL")
    a.movrr(0x57, 0x29); a.movrr0(0x07, 0x57); a.sb(0x57, 128); a.jmp(no, cc="C", neg=True); a.cal("TOGL")
    a.label(no); a.rtn()


RXV, RYV, XOV = IV + 8, IV + 10, IV + 13      # RAM: rx, ry (24-bit), xo


def recst(a, off, r, n=2):                      # line record field <- bank-0 run r (I0 = $52:$5B)
    a.movrr0(0x38, 0x77); a.ld(0x78, LNB >> 8)
    for k in range(n): a.st_io(r + k, 0, off + k)


def emit_line(a):
    """LINE: the line record at $52:$5B for the height whose LDH offset is bank-1 $5D (zoneint's LN)."""
    a.label("LINE")
    a.movrr0(0x07, 0x5D)                                            # (kept: YAT reads $5D)
    mov16(a, LZC, LZA); a.cal("YAT"); mov24(a, YA24, YW)
    a.movrr(0x5D, 0x07); mov16(a, LZC, LZB); a.cal("YAT")
    mov24(a, DY24, YW); sub24(a, DY24, YA24)
    nz = L("lz"); jzero24(a, DY24, nz + "z"); a.jmp(nz)
    a.label(nz + "z")
    mov24(a, YW, YA24); a.cal("CLAMP")
    ldv8(a, 0x48, C1V); a.movrr0(0x26, 0x48); a.movrr0(0x27, 0x48); recst(a, 0, 0x26)
    recst(a, 2, 0x00); ld16(a, 0x26, 0); recst(a, 4, 0x26); recst(a, 6, 0x00); recst(a, 8, 0x00); a.rtn()
    a.label(nz)
    a.ld(0x72, 1); mov24(a, V24, DY24); up = L("lu"); jneg24(a, V24, up + "n"); a.jmp(up)
    a.label(up + "n"); a.ld(0x72, 0); neg24(a, V24)
    a.label(up)
    a.cal("LOG24"); mov16(a, LDY, 0x02)
    mov16(a, LS_, LDY); addi16(a, LS_, 1024); sub16(a, LS_, LW)
    mov16(a, 0x02, LS_); a.cal("EXP")
    ok = L("ls"); test8(a, 0x01, 0x80); a.jmp(ok, cc="NZ", neg=True); ld16(a, 0x00, 0x7FFF)
    a.label(ok)
    ok2 = L("lt"); a.an(0x72, 0xFF); a.jmp(ok2, cc="NZ"); neg16(a, 0x00)
    a.label(ok2); recst(a, 4, 0x00)
    # e_in, e_out
    ein, eout = 0x26, 0x28
    dn = L("le"); a.an(0x72, 0xFF); a.jmp(dn + "d", cc="NZ", neg=True)
    ld16(a, ein, M.LOB & 0xFFFF); ld16(a, eout, M.HIB); a.jmp(dn)
    a.label(dn + "d"); ld16(a, ein, M.HIB); ld16(a, eout, M.LOB & 0xFFFF)
    a.label(dn); recst(a, 6, ein); recst(a, 8, eout)
    # outside? (up: ya < LOB; down: ya > HIB)
    outs, ins, rdone = L("lo"), L("li"), L("lr")
    a.an(0x72, 0xFF); a.jmp(outs + "d", cc="NZ", neg=True)
    mov24(a, T24, YA24); ld24(a, V24, M.LOB & 0xFFFFFF); sub24(a, T24, V24); jneg24(a, T24, outs); a.jmp(ins)
    a.label(outs + "d"); ld24(a, T24, M.HIB); sub24(a, T24, YA24); jneg24(a, T24, outs); a.jmp(ins)
    a.label(outs)
    mov16(a, 0x2A, ein); a.cal("CROSS"); stv(a, 0x00, RXV)
    sx16(a, T24, 0x26); stv(a, T24, RYV, 3); a.jmp(rdone)
    a.label(ins); stv(a, XA, RXV); stv(a, YA24, RYV, 3)
    a.label(rdone)
    # beyond? (up: yb > HIB; down: yb < LOB)
    bey, nb, bdone = L("lb"), L("ln"), L("lx")
    a.an(0x72, 0xFF); a.jmp(bey + "d", cc="NZ", neg=True)
    ld24(a, T24, M.HIB); sub24(a, T24, YW); jneg24(a, T24, bey); a.jmp(nb)
    a.label(bey + "d"); mov24(a, T24, YW); ld24(a, V24, M.LOB & 0xFFFFFF); sub24(a, T24, V24); jneg24(a, T24, bey); a.jmp(nb)
    a.label(bey); recst(a, 6, ein) if False else None
    a.movrr0(0x38, 0x77); a.ld(0x78, LNB >> 8); a.ldm(0x2A, 0x2B, ireg=0, bank1=False) if False else None
    ldv(a, 0x2A, LNB + 8) if False else None
    a.movrr0(0x38, 0x77); a.ld(0x78, LNB >> 8); a.ld_io(0x2A, 0, 8); a.ld_io(0x2B, 0, 9)     # e_out
    a.cal("CROSS"); stv(a, 0x00, XOV); a.jmp(bdone)
    a.label(nb); stv(a, XB, XOV)
    a.label(bdone)
    # cs = max(c0, q(rx + 23) - 1); ce = min(c1, q(xo + 23) - 1)
    ldv(a, 0x26, RXV); colq(a, 0x26, 23, 0x70); ldv8(a, 0x71, C0V)
    c1_ = L("lc"); a.movrr0(0x1D, 0x71); a.movrr(0x57, 0x70); a.movrr0(0x1C, 0x70) if False else None
    a.movrr0(0x1C, 0x70); a.movrr(0x57, 0x1D); a.subrr(0x57, 0x1C)                  # c0 - q: carry if q > c0
    a.jmp(c1_, cc="C"); a.movrr0(0x1D, 0x71); a.movrr(CS_, 0x1D); a.jmp(c1_ + "d")
    a.label(c1_); a.movrr0(0x1D, 0x70); a.movrr(CS_, 0x1D); a.sb(CS_, 1)
    a.label(c1_ + "d")
    ldv(a, 0x26, XOV); colq(a, 0x26, 23, 0x70); ldv8(a, 0x71, C1V)
    dg = L("dg")
    a.an(0x70, 0xFF); a.jmp(dg, cc="NZ", neg=True)                                   # q = 0: ce = -1
    a.sb(0x70, 1); b1min(a, 0x70, 0x71)                                              # ce
    a.movrr0(0x1D, CS_); a.movrr(0x57, 0x70); a.movrr0(0x1C, 0x70) if False else None
    a.movrr0(0x1C, 0x70); a.movrr(0x57, 0x1D); a.subrr(0x57, 0x1C)                  # cs - ce: no carry -> ce <= cs
    a.jmp(dg, cc="C", neg=True)
    a.movrr0(0x26, CS_); a.movrr0(0x27, 0x70); recst(a, 0, 0x26)
    # off = 16 cs + 8 - rx; o = off > 0 ? EXP(ls + LOG(off) - 1024) : 0
    a.movrr(0x58, CS_) if False else None
    a.movrr0(0x1D, CS_); a.movrr(0x44, 0x1D); a.ld(0x45, 0); a.shl16(0x44, 0x45, 4)
    a.movrr0(0x26, 0x44); a.movrr0(0x27, 0x45); addi16(a, 0x26, 8); ldv(a, 0x28, RXV); sub16(a, 0x26, 0x28)
    ld16(a, 0x00, 0); zo = L("lq"); jpos(a, 0x26, zo + "p"); a.jmp(zo)
    a.label(zo + "p"); mov16(a, 0x00, 0x26); a.cal("LOG"); add16(a, 0x02, LS_); addi16(a, 0x02, -1024); a.cal("EXP")
    a.label(zo)
    ldv(a, YW, RYV, 3); mov16(a, V24, 0x00); a.ld0(V24 + 2, 0)
    dn2 = L("ly"); a.an(0x72, 0xFF); a.jmp(dn2 + "m", cc="NZ", neg=True); add24(a, YW, V24); a.jmp(dn2)
    a.label(dn2 + "m"); sub24(a, YW, V24)
    a.label(dn2); a.cal("CLAMP"); recst(a, 2, 0x00); a.rtn()
    a.label(dg)                                                                      # (cs, cs, e_out, 0, e_in, e_out)
    a.movrr0(0x26, CS_); a.movrr0(0x27, CS_); recst(a, 0, 0x26)
    a.movrr0(0x38, 0x77); a.ld(0x78, LNB >> 8); a.ld_io(0x26, 0, 8); a.ld_io(0x27, 0, 9); recst(a, 2, 0x26)
    ld16(a, 0x26, 0); recst(a, 4, 0x26); a.rtn()
    # CROSS: $00 = XA + min(XCAP, EXP(LOG24(|e - ya|) + lw - ldy)), e = bank-0 pair $2A
    a.label("CROSS")
    sx16(a, V24, 0x2A); sub24(a, V24, YA24); p_ = L("xp"); jneg24(a, V24, p_ + "n"); a.jmp(p_)
    a.label(p_ + "n"); neg24(a, V24)
    a.label(p_); a.cal("LOG24"); add16(a, 0x02, LW); sub16(a, 0x02, LDY); a.cal("EXP")
    cp = L("xc"); a.movrr(0x57, 0x01); a.sb(0x57, 0x40); a.jmp(cp, cc="C"); ld16(a, 0x00, M.XCAP)
    a.label(cp); add16(a, 0x00, XA); a.rtn()


def emit_frame_start(a):
    """Windows open (top 0, bottom 64 rows), all columns open, no creases, no toggles."""
    a.ld(0x40, BIAS & 0xFF); a.ld(0x41, BIAS >> 8); a.ld(0x42, BIAS & 0xFF); a.ld(0x43, (BIAS >> 8) + 0x40); a.ld(0x44, 1)
    a.ldw(2, COLS - 1); a.ld(0x5E, 96)
    lp = L("fs"); a.label(lp); a.stm(0x40, 0x43, ireg=2); a.adw(2, 12); a.sb(0x5E, 1); a.jmp(lp, cc="NZ")
    a.ldw(2, OPENA - 1); a.ld(0x5E, 96)
    lp = L("fs"); a.label(lp); a.st_inc(0x44, 2); a.sb(0x5E, 1); a.jmp(lp, cc="NZ")
    a.ld(0x57, 96); stv8(a, 0x57, OPNV); a.ld(0x57, 0); stv8(a, 0x57, BLKN)
    a.ldm_fill(0x48, 0x4F, 0)
    for b in range(8):
        a.ldw(2, ((BM + b) << 8) - 1)
        for _ in range(12): a.stm(0x48, 0x4F, ireg=2)


def emit_finish(a):
    """The running xor down each column (black where even), the creases, then the LCD."""
    # per column, band by band: out = (carry ? PFX : ~PFX)[byte]; the carry into the next band is out's bit 0x10 clear
    a.ldw(1, PFX0); a.ldw(2, PFX1); a.ld(0x5F, 0)
    a.label("FP")
    a.movrr0(0x38, 0x5F)
    for c in (0, 1):
        for b in range(c, 8):
            a.label(f"FP{b}{c}")
            a.ld(0x78, BM + b); a.ld_io(0x07, 0, 0); a.ld_ro(0x56, 0x07, ireg=1 + c)
            a.movrr0(0x07, 0x56); a.st_io(0x07, 0, 0)
            if b < 7:
                a.bit_i(0x56, 0x10); a.jmp(f"FP{b + 1}1", cc="NZ")
                if c == 1: a.jmp(f"FP{b + 1}0")
            elif c == 0:
                a.jmp("FPn")
    a.label("FPn")
    a.sb(0x5F, 0xFF); a.movrr0(0x1D, 0x5F); a.movrr(0x57, 0x1D); a.xr(0x57, 96); a.jmp("FP", cc="NZ")
    a.label("P_crease")
    # creases
    ldv8(a, 0x60, BLKN); a.ld(0x61, 0); a.ldw(1, ROWBIT); a.ldw(2, ROWPG)
    a.label("FB"); a.movrr0(0x1D, 0x61); a.movrr(0x57, 0x1D); a.movrr0(0x1C, 0x60); a.subrr(0x57, 0x1C)
    a.jmp("FB_done", cc="C", neg=True)
    for k, r in enumerate((0x62, 0x63, 0x64)):
        a.movrr0(0x38, 0x61); a.ld(0x78, (BLK >> 8) + k); a.ldm(r, r, ireg=0, bank1=True)
    a.label("FBr"); a.movrr0(0x1D, 0x63); a.movrr(0x57, 0x1D); a.movrr0(0x1C, 0x64); a.subrr(0x57, 0x1C)
    a.jmp("FBn", cc="C", neg=True)
    a.movrr0(0x07, 0x63); a.ld_ro(0x5E, 0x07, ireg=1); a.ld_ro(0x78, 0x07, ireg=2); a.movrr0(0x38, 0x62)
    a.ld_io(0x1C, 0, 0); a.orrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
    a.sb(0x63, 0xFF); a.jmp("FBr")
    a.label("FBn"); a.sb(0x61, 0xFF); a.jmp("FB")
    a.label("FB_done")
    a.label("P_lcd")
    # the LCD: bands 0..7, 96 bytes each
    import drawkernel as DK
    for b in range(8):
        if b % 4 == 0: DK.gfx_cmd(a, b // 4)
        a.ldw(1, (BM + b) << 8); a.ld(0x47, 4)
        g = L("lc"); a.label(g)
        for _ in range(3): a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x47, 1); a.jmp(g, cc="NZ")


def emit_subs_b(a):
    emit_tw(a, "TWB", CB, ZB, CA, ZA); emit_lzp(a, "B", CB, ZB, LZB, MZB); emit_fill(a)


def emit_subs(a, split=False):
    if not split: emit_subs_b(a)
    N.emit_log(a); N.emit_exp(a); N.emit_mul(a); emit_corner(a); emit_toward(a)
    emit_m3_subs(a); emit_m3_subs2(a); emit_line(a)


def build_data():
    """ROM blobs: zone map, list table, lists, item records, side records; and record address -> item."""
    ZW = M.ZW
    recs, sides, rec_of = bytearray(), bytearray(), {}
    def side_bytes(sd):
        if sd is None: return None
        (iff, ifc, ibf, ibc), corners = sd
        b = bytes([4 * iff, 4 * ifc, 0xFF if ibf is None else 4 * ibf, 0xFF if ibc is None else 4 * ibc])
        for cl in corners: b += bytes([len(cl)]) + bytes(v for t, bb in cl for v in (4 * t, 4 * bb))
        return b
    for it, (ax, pos, e0, e1, sds) in enumerate(M.RECS):
        ptr = []
        for sd in sds:
            b = side_bytes(sd)
            if b is None: ptr.append(0)
            else: ptr.append(SIDES + len(sides)); sides += b
        adr = RECS + len(recs); rec_of[adr] = it
        recs += bytes([0 if ax == "x" else 1, pos, ptr[0] & 0xFF, ptr[0] >> 8, ptr[1] & 0xFF, ptr[1] >> 8,
                       3 * e0[0], 3 * e0[1], 3 * e1[0], 3 * e1[1]])
    adr_of = {it: a_ for a_, it in rec_of.items()}
    zmap = bytearray([0xFF] * 0x200)
    for (i, j), z in ZW.ZONE_OF.items(): zmap[256 * (j >> 3) + 32 * (j & 7) + i] = z
    lists, zptr = bytearray(), bytearray()
    for order, _ in ZW.lists():
        zptr += bytes([(LISTS + len(lists)) & 0xFF, (LISTS + len(lists)) >> 8, len(order)])
        for it in order: lists += bytes([adr_of[it] & 0xFF, adr_of[it] >> 8])
    assert LISTS + len(lists) <= RECS and RECS + len(recs) <= SIDES and SIDES + len(sides) <= 0x9FD0
    assert len(zptr) <= 256
    return [(ZMAP, bytes(zmap)), (ZPTR, bytes(zptr)), (LISTS, bytes(lists)), (RECS, bytes(recs)), (SIDES, bytes(sides))], rec_of


def rom_tables(labels):
    sin = bytes(v & 0xFF for v in M.SIN)
    ht = b"".join(bytes([h & 0xFF, (h >> 8) & 0xFF]) for h in M.HEIGHTS)
    lcd = [(0x8 >> (w % 4)) << (4 * (w // 4)) for w in range(8)]
    pfx = bytearray()
    for t in range(256):
        run = out = 0
        for w in range(8):
            run ^= 1 if t & lcd[w] else 0
            if run: out |= lcd[w]
        pfx.append(out)
    rows = bytes(BM + (r >> 3) for r in range(64)) + bytes([DUMMY] + [0xFF] * 63) + bytes(lcd[r & 7] for r in range(64)) + bytes([1])
    return [(LOGM, bytes(M.LOGM)), (EXPM, bytes(v - 256 for v in M.EXPM)), (SINT, sin), (HTAB, ht),
            (PFX0, bytes(v ^ 0xFF for v in pfx)), (PFX1, bytes(pfx)), (ROWPG, rows)] + N.log_tables(labels) + N.exp_tables(labels)


def make_rom(blobs, name):
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, blobs)
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst


def pose_bytes(poses):
    out = bytearray()
    for p in poses:
        for v in p: out += bytes([v & 0xFF, (v >> 8) & 0xFF])
    return bytes(out)


def test_setup():
    import random
    rng = random.Random(3); ok = True
    for t in [0.0, 0.13, 0.4, 0.77] + [rng.random() for _ in range(4)]:
        pose = M.pose(t)
        a = Asm(CODE); a.pst("IE", 0)
        a.label("A")
        a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
        emit_setup(a)
        a.label("B"); a.jmp("B")
        emit_subs(a); code = a.assemble()
        dst = make_rom([(CODE, code), (POSE, pose_bytes([pose]))] + rom_tables(a.labels), "rom-zonetest")
        cyc, ram = N.run(dst, a.labels, ram=(CXT, 0x200 + 4 * len(M.HEIGHTS)))
        tabs = M.frame_tables(*pose[:3])
        want = bytearray(0x1C0)
        for base, t_ in zip((CXT, CZT, ZXT, ZZT), tabs):
            for e, v in enumerate(t_):
                o = base - CXT + 3 * e; want[o:o + 3] = bytes([(v >> s_) & 0xFF for s_ in (0, 8, 16)])
        got = bytes(ram[:0x1C0])
        bad_t = sum(got[o] != want[o] for base in (CXT, CZT, ZXT, ZZT) for o in range(base - CXT, base - CXT + 90))
        bad_h = 0
        for k, h in enumerate(M.HEIGHTS):
            d = pose[3] - h; Lv = M.LOG(abs(d))
            w = [Lv & 0xFF, Lv >> 8, int(d < 0), int(d == 0)]
            if ram[0x200 + 4 * k:0x204 + 4 * k] != w: bad_h += 1
        ok &= bad_t == 0 and bad_h == 0
        print(f"pose {pose}: {cyc} cycles; table bytes wrong {bad_t}, heights wrong {bad_h}")
    print("setup exact:", ok)


def test_items(ts):
    data, rec_of = build_data(); ok = True
    for t in ts:
        pose = M.pose(t)
        a = Asm(CODE); a.pst("IE", 0)
        a.label("A")
        a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
        emit_setup(a); emit_items(a, log=True)
        a.label("B"); a.jmp("B")
        emit_subs(a); code = a.assemble()
        dst = make_rom([(CODE, code), (POSE, pose_bytes([pose]))] + rom_tables(a.labels) + data, "rom-zonetest")
        tr = []; M.render(*pose, trace=tr)
        cyc, ram = N.run(dst, a.labels, ram=(LOGBUF, 16 * len(tr)))
        bad = 0
        for k, want in enumerate(tr):
            e = ram[16 * k:16 * k + 16]
            it = rec_of.get(e[0] | e[1] << 8)
            def s16(o): v = e[o] | e[o + 1] << 8; return v - 65536 if v & 0x8000 else v
            got = (it, e[2]) if e[2] != 3 else (it, 3, (bool(e[3] & 1), bool(e[3] & 2)),
                                                 ((s16(4), s16(6)), (s16(8), s16(10))), (s16(12), s16(14)))
            if got != want:
                bad += 1
                if bad <= 3: print("  want", want, "\n  got ", got)
        ok &= bad == 0
        print(f"pose {pose}: {cyc} cycles, {len(tr)} items, {bad} differ")
    print("items exact:", ok)


PROF = {}


def build_frame(poses, name="rom-zonetest", loop=False):
    data, rec_of = build_data()
    a = Asm(CODE); a.pst("IE", 0); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldw(1, POSE); a.movrr0(0x1D, 0x79) if False else None
    a.ld(0x7E, POSE & 0xFF) if False else None
    stv8_ = None
    a.ld(0x6C, len(poses)); a.ld0(0x2E, POSE & 0xFF); a.ld0(0x2F, POSE >> 8); stv(a, 0x2E, VARS)
    a.label("A")
    ldv(a, 0x2E, VARS); a.movrr0(0x1D, 0x2E) if False else None
    a.movrr(0x57, 0x2E); a.movrr0(0x39, 0x57); a.movrr(0x57, 0x2F); a.movrr0(0x1D, 0x57); a.movrr(0x79, 0x1D)
    a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    a.movrr(0x57, 0x39); a.movrr0(0x2E, 0x57); a.movrr0(0x1D, 0x79); a.movrr(0x57, 0x1D); a.movrr0(0x2F, 0x57); stv(a, 0x2E, VARS)
    emit_setup(a); emit_frame_start(a); emit_items(a, columns=PROF.get("cols", True))
    if PROF.get("finish", True): emit_finish(a)
    a.label("FRAME")
    if loop:
        ldv8(a, 0x57, VARS + 2); a.sb(0x57, 1); stv8(a, 0x57, VARS + 2); a.jmp("A", cc="NZ")
        a.ld0(0x2E, POSE & 0xFF); a.ld0(0x2F, POSE >> 8); stv(a, 0x2E, VARS); a.ld(0x57, len(poses)); stv8(a, 0x57, VARS + 2); a.jmp("A")
    a.label("B"); a.jmp("B")
    emit_subs_b(a)
    b = Asm(CODE2); emit_subs(b, split=True)
    a.labels.update(b.labels); b.labels.update(a.labels)
    code, code2 = a.assemble(), b.assemble()
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert CODE2 + len(code2) <= 0xB120, hex(CODE2 + len(code2))
    dst = make_rom([(CODE, code), (CODE2, code2), (POSE, pose_bytes(poses))] + rom_tables(a.labels) + data, name)
    return dst, a.labels, len(code) + len(code2)


def test_frames(ts):
    import drawkernel as DK, numpy as np
    ok = True
    for t in ts:
        pose = M.pose(t)
        dst, labels, n = build_frame([pose])
        shot = "/tmp/claude-0/zn.pgm"
        cyc, _ = N.run(dst, labels, shot=shot)
        got = np.array(DK.read_pgm(shot), bool) if False else None
        from PIL import Image
        img = np.array(Image.open(shot).convert("L"))
        if img.shape != (64, 96): img = np.array(Image.fromarray(img).resize((96, 64), Image.NEAREST))
        got = img < 128
        want = M.render(*pose)
        d = int((got != want).sum()); ok &= d == 0
        print(f"pose {pose}: {cyc} cycles, {d} pixels differ")
        if d: Image.fromarray(np.hstack([np.where(got, 30, 215), np.full((64, 2), 255), np.where(want, 30, 215)]).astype(np.uint8)).resize((194 * 4, 256), Image.NEAREST).save(f"/tmp/claude-0/zn_{t:.2f}.png")
    print("frames exact:", ok, "; code", n, "bytes")


if __name__ == "__main__" and sys.argv[1:2] == ["frame"]:
    test_frames([0.0, 0.3, 0.37, 0.5, 0.52, 0.85])
if __name__ == "__main__" and sys.argv[1:] == ["setup"]:
    test_setup()
if __name__ == "__main__" and sys.argv[1:2] == ["items"]:
    test_items([0.0, 0.3, 0.37, 0.5, 0.52, 0.85])
