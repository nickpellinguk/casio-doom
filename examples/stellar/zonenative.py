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

CODE = 0x1800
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
    a.label("TWA")
    mov16(a, 0x00, NUM); a.cal("LOG"); mov16(a, LT, 0x02)
    mov16(a, 0x00, DEN); a.cal("LOG"); sub16(a, LT, 0x02)
    for p, q in ((CA, CB), (ZA, ZB)):
        sk = L("tw"); mov16(a, TMP, q); sub16(a, TMP, p); jzero(a, TMP, sk)
        a.ld(0x64, 0); ps = L("tp"); isneg(a, TMP); a.jmp(ps, cc="NZ", neg=True); a.ld(0x64, 1); neg16(a, TMP)
        a.label(ps); mov16(a, 0x00, TMP); a.cal("LOG"); add16(a, 0x02, LT); a.cal("EXP")
        pd = L("td"); a.an(0x64, 0xFF); a.jmp(pd, cc="NZ", neg=True); neg16(a, 0x00)
        a.label(pd); add16(a, p, 0x00)
        a.label(sk)
    a.rtn()
    a.label("SWAP")
    for r0, r1 in ((CA, CB), (ZA, ZB), (LZA, LZB), (MZA, MZB), (SA, SB)):
        mov16(a, TMP, r0); mov16(a, r0, r1); mov16(a, r1, TMP)
    a.movrr0(0x1C, TRUA); a.movrr0(0x1D, TRUB); a.movrr(TRUA, 0x1D); a.movrr(TRUB, 0x1C)
    a.rtn()
    a.label("LZM")                                                    # LZA = LOG(ZA), MZA = EXP(LZA + LM)
    mov16(a, 0x00, ZA); a.cal("LOG"); mov16(a, LZA, 0x02)
    addi16(a, 0x02, M.LM); a.cal("EXP"); mov16(a, MZA, 0x00); a.rtn()
    a.label("PROJ")                                                   # TMP = X of (CA, LZA)
    ld16(a, TMP, M.X0); z = L("pz"); jzero(a, CA, z)
    mov16(a, 0x00, CA); a.ld(0x64, 0); ps = L("pp"); isneg(a, 0x00); a.jmp(ps, cc="NZ", neg=True); a.ld(0x64, 1); neg16(a, 0x00)
    a.label(ps); a.cal("LOG"); sub16(a, 0x02, LZA); addi16(a, 0x02, M.LX); a.cal("EXP")
    pn = L("pn"); a.an(0x64, 0xFF); a.jmp(pn, cc="NZ"); add16(a, TMP, 0x00); a.rtn()
    a.label(pn); sub16(a, TMP, 0x00)
    a.label(z); a.rtn()


def emit_items(a, log=False):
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
    a.sb(LCNT, 1)
    a.ldm(0x48, 0x49, ireg=1, bank1=True)                             # record address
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
    for k in (0, 1):
        sk = L("nr")
        if k: a.cal("SWAP")
        jbelow_near(a, ZA, sk + "y"); a.jmp(sk)
        a.label(sk + "y")
        ld16(a, NUM, M.NEAR); sub16(a, NUM, ZA); mov16(a, DEN, ZB); sub16(a, DEN, ZA)
        a.cal("TWA"); ld16(a, ZA, M.NEAR); a.ld(TRUA, 0)
        a.label(sk)
        if k: a.cal("SWAP")
    a.cal("LZM"); a.cal("SWAP"); a.cal("LZM"); a.cal("SWAP")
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
        a.label(p1); a.cal("SWAP")
        mov16(a, NUM, SA); mov16(a, DEN, SA); sub16(a, DEN, SB)
        a.cal("TWA"); a.ld(TRUA, 0); a.cal("LZM"); a.cal("SWAP")
        a.label(dn)
    # projection
    a.cal("PROJ"); mov16(a, XA, TMP); a.cal("SWAP"); a.cal("PROJ"); mov16(a, XB, TMP); a.cal("SWAP")
    a.ld(STAT, 3)
    a.label("IT_end")
    if log:
        a.st_inc(RLO, 2); a.st_inc(RHI, 2)
        a.st_inc(STAT, 2)
        a.movrr0(0x1D, TRUB); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D); a.movrr0(0x1D, TRUA); a.addrr(0x57, 0x1D)
        a.st_inc(0x57, 2)
        a.stm(CA, ZB + 1, ireg=2, bank1=False); a.stm(XA, XB + 1, ireg=2, bank1=False)
    a.jmp("IT")
    a.label("IT_done")


def emit_subs(a):
    N.emit_log(a); N.emit_exp(a); N.emit_mul(a); emit_corner(a); emit_toward(a)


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
    return [(LOGM, bytes(M.LOGM)), (EXPM, bytes(v - 256 for v in M.EXPM)), (SINT, sin), (HTAB, ht)] + \
        N.log_tables(labels) + N.exp_tables(labels)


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


if __name__ == "__main__" and sys.argv[1:] == ["setup"]:
    test_setup()
if __name__ == "__main__" and sys.argv[1:2] == ["items"]:
    test_items([0.0, 0.3, 0.37, 0.5, 0.52, 0.85])
