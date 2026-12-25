#!/usr/bin/env python3
"""Native (NM-320) polygon zone renderer: zonepolyflat.py's model, run on the fx-7000G.

Reuses zonenative.py's frame setup (corner tables, height logs), its projection routines (CORNER,
TWA/TWB, LZM, PROJ) and doom/native.py's LOG, EXP, MUL.

ROM:  POSE $8000, ZMAP $8800, SIDEPT $8A00 (2 bytes a side), TREEPT $8B00 (2 bytes a zone),
      SREC $8C00 (side records), then the trees (each ends with a $FF byte) after them, at $B140 and $1000.
RAM:  POOL $4000: 48 bytes per projected side (a slot):
        +0 c0, +1 c1 (signed), +2 true0, +3 true1, +4 X0, +6 X1, +8 lz0, +10 lz1, +12 swapped,
        +13 record address, +15 lines made (a bit per slot), +16 four lines of 8 bytes;
      SIDXH $5300, SIDXL $5400: per side the slot's address (high 0: not yet; $FF: not seen).

    python3 examples/stellar/zonepolynative.py walk     # stage 1: every node's sides projected
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zonenative as ZN
from zonenative import N, Asm, L, ld16, mov16, add16, sub16, test8, M
from zonenative import (CA, ZA, CB, ZB, LZA, LZB, MZA, MZB, XA, XB, NUM, DEN, TMP, TMP2, SA, SB, TRUA, TRUB,
                        PX, PZ, EYH, jpos, jzero, jbelow_near, sar3, neg16, jlt16, CODE, CODE2)
import zonepolyflat as F
import zoneportal as ZP

POSE, ZMAP, SIDEPT, TREEPT, SREC = 0x8000, 0x8800, 0x8A00, 0x8B00, 0x8C00
POOL, SLOT, NSLOT = 0x4000, 48, 42
SIDXH, SIDXL = 0x5300, 0x5400
VARS = 0x5280                                    # +0 next slot (2)
NXT = VARS
# walk registers (bank 1)
NDEP, NSKIP, NGOP, NCNT, GID = 0x70, 0x71, 0x72, 0x73, 0x74


def build_data():
    zmap = bytearray([0xFF] * 0x200)
    for (i, j), z in ZP.ZONE_OF.items(): zmap[256 * (j >> 3) + 32 * (j & 7) + i] = z
    sidept, srec = bytearray(), bytearray()
    for b in F.SIDEB:
        if ((SREC + len(srec)) & 0xFF) + 16 > 256: srec += bytes(256 - ((SREC + len(srec)) & 0xFF))   # (a header within a page)
        sidept += bytes([(SREC + len(srec)) & 0xFF, (SREC + len(srec)) >> 8]); srec += b
    treept = bytearray()
    regions = [[SREC + len(srec), 0x9FD0, bytearray()], [0xB140, 0xBA00, bytearray()], [0x1000, 0x1800, bytearray()]]
    for b in F.TREEB:
        b += b"\xFF"
        r = next(r for r in regions if r[0] + len(r[2]) + len(b) <= r[1])
        adr = r[0] + len(r[2]); r[2] += b
        treept += bytes([adr & 0xFF, adr >> 8])
    return [(ZMAP, bytes(zmap)), (SIDEPT, bytes(sidept)), (TREEPT, bytes(treept)), (SREC, bytes(srec))] + \
        [(r[0], bytes(r[2])) for r in regions if r[2]]


def b1(a, dst, src): a.movrr0(0x1D, src); a.movrr(dst, 0x1D)       # bank-1 dst <- bank-1 src


def emit_frame_start(a):
    a.ldm_fill(0x48, 0x4F, 0)
    a.ldw(2, SIDXH - 1)
    for _ in range(16): a.stm(0x48, 0x4F, ireg=2)
    a.ld0(0x2E, POOL & 0xFF); a.ld0(0x2F, POOL >> 8); ZN.stv(a, 0x2E, NXT)


def emit_zone(a):
    """I1 = the camera zone's tree."""
    a.movrr(0x57, PZ + 1); a.shl(0x57, 5); a.movrr0(0x1D, 0x57); a.movrr(0x57, PX + 1); a.addrr(0x57, 0x1D)
    a.movrr0(0x38, 0x57)
    a.movrr(0x57, PZ + 1); a.shr(0x57, 3); a.sb(0x57, (-(ZMAP >> 8)) & 0xFF); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ldm(0x56, 0x56, ireg=0, bank1=True)
    a.movrr0(0x1D, 0x56); a.movrr(0x57, 0x1D); a.addrr(0x57, 0x1D)                  # 2z
    a.sb(0x57, (-(TREEPT & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, TREEPT >> 8)
    a.ldm(0x48, 0x49, ireg=0, bank1=True)
    a.movrr0(0x39, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x79, 0x1D)


def emit_proj(a):
    """SPROJ: side bank-1 GID -> its slot (made now if not yet); bank-1 $5E:$5F = the slot's address
    (high byte $FF: not seen). Keeps I1, I2 and $70..$77."""
    a.label("SPROJ")
    a.movrr0(0x38, GID); a.ld(0x78, SIDXH >> 8); a.ldm(0x5F, 0x5F, ireg=0, bank1=True)
    a.an(0x5F, 0xFF); new = L("pn"); a.jmp(new, cc="NZ", neg=True)
    a.movrr0(0x38, GID); a.ld(0x78, SIDXL >> 8); a.ldm(0x5E, 0x5E, ireg=0, bank1=True); a.rtn()
    a.label(new)
    b1(a, 0x57, GID); a.addrr(0x57, 0x1D); a.sb(0x57, (-(SIDEPT & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
    a.ld(0x78, SIDEPT >> 8); a.ldm(0x48, 0x49, ireg=0, bank1=True)
    b1(a, 0x76, 0x48); b1(a, 0x77, 0x49)                                         # the record address
    a.movrr0(0x38, 0x48); a.movrr0(0x1D, 0x49); a.movrr(0x78, 0x1D)
    a.ldm(0x68, 0x6F, ireg=0, bank1=True)
    for k in range(4): b1(a, 0x60 + k, 0x6A + k)
    for ci, cj, c, z in ((0x60, 0x61, CA, ZA), (0x62, 0x63, CB, ZB)):
        a.movrr0(0x1D, ci); a.movrr(0x5C, 0x1D); a.movrr0(0x1D, cj); a.movrr(0x5D, 0x1D)
        a.cal("CORNER"); mov16(a, c, 0x04); mov16(a, z, 0x06)
    for c, z, dst in ((CA, ZA, SA), (CB, ZB, SB)):
        sar3(a, TMP, z); mov16(a, TMP2, z); sub16(a, TMP2, TMP)
        mov16(a, dst, c); sub16(a, dst, TMP2)
        mov16(a, NUM if dst == SA else DEN, c); neg16(a, NUM if dst == SA else DEN)
        sub16(a, NUM if dst == SA else DEN, TMP2)
    q1, q2, q3 = L("q1"), L("q2"), L("q3")
    jpos(a, SA, q1); a.jmp(q2)
    a.label(q1); jpos(a, SB, "PJ_none")
    a.label(q2); jpos(a, NUM, q3); a.jmp(q3 + "n")
    a.label(q3); jpos(a, DEN, "PJ_none")
    a.label(q3 + "n")
    n0, n1 = L("n0"), L("n1")
    jbelow_near(a, ZA, n0); a.jmp(n1)
    a.label(n0); jbelow_near(a, ZB, "PJ_none")
    a.label(n1)
    a.ld(TRUA, 1); a.ld(TRUB, 1)
    for zp, zq, tw, tr in ((ZA, ZB, "TWA", TRUA), (ZB, ZA, "TWB", TRUB)):
        sk = L("nr")
        jbelow_near(a, zp, sk + "y"); a.jmp(sk)
        a.label(sk + "y")
        ld16(a, NUM, M.NEAR); sub16(a, NUM, zp); mov16(a, DEN, zq); sub16(a, DEN, zp)
        a.cal(tw); ld16(a, zp, M.NEAR); a.ld(tr, 0)
        a.label(sk)
    a.cal("LZM"); a.cal("LZMB")
    for sg in (1, -1):
        for c, mz, dst in ((CA, MZA, SA), (CB, MZB, SB)):
            mov16(a, dst, c)
            if sg < 0: neg16(a, dst)
            sub16(a, dst, mz)
        p0, p1, dn = L("s0"), L("s1"), L("sd")
        jpos(a, SA, p0); jpos(a, SB, p1); a.jmp(dn)
        a.label(p0); jpos(a, SB, "PJ_none")
        mov16(a, NUM, SA); mov16(a, DEN, SA); sub16(a, DEN, SB)
        a.cal("TWA"); a.ld(TRUA, 0); a.cal("LZM"); a.jmp(dn)
        a.label(p1)
        mov16(a, NUM, SB); mov16(a, DEN, SB); sub16(a, DEN, SA)
        a.cal("TWB"); a.ld(TRUB, 0); a.cal("LZMB")
        a.label(dn)
    a.cal("PROJ"); mov16(a, XA, TMP); a.cal("PROJB"); mov16(a, XB, TMP)
    # left end first
    a.ld(0x6C, 0); ok = L("sw")
    jlt16(a, XB, XA, ok + "y"); a.jmp(ok)
    a.label(ok + "y"); a.cal("SWAP"); mov16(a, TMP, XA); mov16(a, XA, XB); mov16(a, XB, TMP); a.ld(0x6C, 1)
    a.label(ok)
    for x, dst in ((XA, 0x64), (XB, 0x65)):                                      # c = (X + 7) >> 4
        mov16(a, TMP, x); ZN.addi16(a, TMP, 7); sar3(a, TMP2, TMP)
        a.movrr(0x40, TMP2); a.movrr(0x41, TMP2 + 1); a.movrr(0x42, TMP2 + 1); a.biu(0x42); a.rod(0x41); a.rod(0x40)
        b1(a, dst, 0x40)
    # the slot
    ZN.ldv(a, 0x04, NXT); a.movrr(0x5E, 0x04); a.movrr(0x5F, 0x05)
    a.movrr0(0x38, GID); a.ld(0x78, SIDXL >> 8); a.movrr0(0x1D, 0x5E); a.st_io(0x1D, 0, 0)
    a.ld(0x78, SIDXH >> 8); a.movrr0(0x1D, 0x5F); a.st_io(0x1D, 0, 0)
    a.movrr(0x57, 0x04); a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x5F); a.movrr(0x78, 0x1D)
    for k, r in enumerate((0x64, 0x65, TRUA, TRUB)): a.movrr0(0x1D, r); a.st_io(0x1D, 0, k)
    for k, r in enumerate((XA, XA + 1, XB, XB + 1, LZA, LZA + 1, LZB, LZB + 1)): a.st_io(r, 0, 4 + k)
    for k, r in enumerate((0x6C, 0x76, 0x77)): a.movrr0(0x1D, r); a.st_io(0x1D, 0, 12 + k)
    a.ld0(0x1D, 0)
    for k in range(4): a.st_io(0x1D, 0, 23 + 8 * k)
    ZN.addi16(a, 0x04, SLOT); ZN.stv(a, 0x04, NXT); a.rtn()
    a.label("PJ_none")
    a.movrr0(0x38, GID); a.ld(0x78, SIDXH >> 8); a.ld0(0x1D, 0xFF); a.st_io(0x1D, 0, 0); a.ld(0x5F, 0xFF); a.rtn()


def mklines(a):
    """(tests) after SPROJ: every line of the side."""
    dn = L("ml"); a.movrr(0x57, 0x57) if False else None
    b1(a, 0x57, 0x5F); a.xr(0x57, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    a.movrr0(0x26, 0x5E); a.movrr0(0x27, 0x5F); ZN.stv(a, 0x26, CURS)
    a.movrr0(0x38, 0x5E); a.movrr0(0x1D, 0x5F); a.movrr(0x78, 0x1D); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14)
    a.movrr(0x57, 0x26); a.movrr0(0x38, 0x57); a.movrr(0x57, 0x27); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ld_io(0x26, 0, 8); a.movrr(0x75, 0x26); a.ld(0x66, 0)
    lp = L("mk"); a.label(lp); a.an(0x75, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    a.cal("MKLINE"); a.sb(0x66, 0xFF); a.sb(0x75, 1); a.jmp(lp)
    a.label(dn)


def emit_walk_all(a, lines=False):
    """Stage 1: every node of the tree, its opening and its sides projected."""
    emit_zone(a)
    a.label("ND")
    a.ldm(NDEP, NCNT, ireg=1, bank1=True)
    b1(a, 0x57, NDEP); a.xr(0x57, 0xFF); a.jmp("ND_done", cc="NZ", neg=True)
    a.an(NDEP, 0xFF); sk = L("op"); a.jmp(sk, cc="NZ", neg=True)
    b1(a, GID, NGOP); a.cal("SPROJ")
    if lines: mklines(a)
    a.label(sk)
    lp, dn = L("sd"), L("se")
    a.label(lp); a.an(NCNT, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    a.ldm(GID, GID, ireg=1, bank1=True); a.cal("SPROJ")
    if lines: mklines(a)
    a.sb(NCNT, 1); a.jmp(lp)
    a.label(dn); a.jmp("ND")
    a.label("ND_done")


def emit_subs(a):
    ZN.emit_tw(a, "TWB", CB, ZB, CA, ZA); ZN.emit_lzp(a, "B", CB, ZB, LZB, MZB)
    N.emit_log(a); N.emit_exp(a); N.emit_mul(a); ZN.emit_corner(a); ZN.emit_toward(a)


def test_walk(ts):
    data = build_data(); ok = True
    import zonepolyint as PI
    for t in ts:
        pose = M.pose(t)
        a = Asm(CODE); a.pst("IE", 0)
        a.label("A")
        a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
        ZN.emit_setup(a); emit_frame_start(a); emit_walk_all(a, lines=True)
        a.label("B"); a.jmp("B")
        emit_clip_subs(a); ZN.emit_m3_subs(a)
        b = Asm(CODE2); emit_proj(b); emit_subs(b)
        a.labels.update(b.labels); b.labels.update(a.labels)
        code, code2 = a.assemble(), b.assemble()
        assert CODE2 + len(code2) <= 0xB120, hex(CODE2 + len(code2))
        dst = ZN.make_rom([(CODE, code), (CODE2, code2), (POSE, ZN.pose_bytes([pose]))] + ZN.rom_tables(a.labels) + data, "rom-zonetest")
        cyc, ram = N.run(dst, a.labels, ram=(POOL, 0x1500))
        tabs = M.frame_tables(*pose[:3])
        z0 = ZP.ZONE_OF[(pose[0] >> 8, pose[1] >> 8)]
        tb, gids, o = F.TREEB[z0], set(), 0
        while o < len(tb):
            d, sk, g, n = tb[o:o + 4]
            if d: gids.add(g)
            gids.update(tb[o + 4:o + 4 + n]); o += 4 + n
        bad = 0
        def s16(e, k): v = e[k] | e[k + 1] << 8; return v - 65536 if v & 0x8000 else v
        def s8(v): return v - 256 if v & 0x80 else v
        for g in range(len(F.SIDEP)):
            hi = ram[SIDXH - POOL + g]; lo = ram[SIDXL - POOL + g]
            ax, pos, E0, E1 = F.SIDEP[g][:4]
            want = PI.project_ends(M.corner(tabs, *E0), M.corner(tabs, *E1)) if g in gids else "skip"
            if g not in gids: got = "skip" if hi == 0 else ("made", hi)
            elif hi == 0xFF: got = None
            elif hi == 0: got = "missed"
            else:
                e = ram[(hi << 8 | lo) - POOL:][:16]
                got = dict(c0=s8(e[0]), c1=s8(e[1]), X=[s16(e, 4), s16(e, 6)], lz=[s16(e, 8), s16(e, 10)],
                           true=[bool(e[2]), bool(e[3])], orig=(1, 0) if e[12] else (0, 1))
            if isinstance(got, dict):
                LDH = {}
                for k_, h in enumerate(M.HEIGHTS):
                    d_ = pose[3] - h; LDH[k_] = (M.LOG(abs(d_)), d_ < 0, d_ == 0)
                hs = F.SIDEP[g][6]; lw, lg = [], []
                for k_ in range(len(hs)):
                    Ld = LDH[hs[k_]]; c0, y0, st = PI.make_line(want, PI.y_end(want, 0, Ld), PI.y_end(want, 1, Ld))
                    lw.append((c0 - 2, y0 - 2 * st, st))
                    e = ram[(hi << 8 | lo) - POOL + 16 + 8 * k_:][:8]
                    def s24(o): v = e[o] | e[o + 1] << 8 | e[o + 2] << 16; return v - (1 << 24) if v & 0x800000 else v
                    lg.append((s8(e[0]), s24(1), s24(4)))
                want = dict(want, lines=lw); got = dict(got, lines=lg)
            if got != want:
                bad += 1
                if bad <= 3: print("  side", g, "\n   want", want, "\n   got ", got)
        ok &= bad == 0
        print(f"pose {pose}: {cyc} cycles, {len(gids)} sides, {bad} differ")
    print("walk exact:", ok)




# ---------------------------------------------------------------- stage 2: line values, division, two-line clipping
EV = 0x5290                      # RAM: +0 P, +2 Q, +4 best (BEST); +8 T1, +10 T2, +12 B1, +14 B2, +16 U, +18 LO, +20 OUTP
EP, EQ, EB, ET1, ET2, EB1, EB2, EU, ELO, EOUT = (EV + k for k in (0, 2, 4, 8, 10, 12, 14, 16, 18, 20))
CA_, CB_, NU, NL, CE_, XC = 0x68, 0x69, 0x6B, 0x6C, 0x67, 0x6D     # bank 1: a, b, next top/bottom change, e, c
PS, PE = 0x4E, 0x4F                                                # bank 1: a piece's start, end
from zonenative import add24, sub24, mov24, ld24, neg24, jneg24, jzero24


def ld_ptr(a, r, adr): a.ldw(0, adr); a.ldm(r, r + 1, ireg=0, bank1=True)        # bank-1 pair <- RAM
def st_ptr(a, r, adr): a.ldw(0, adr - 1); a.stm(r, r + 1, ireg=0, bank1=True)    # RAM <- bank-1 pair
def cp_ptr(a, dst, src): ld_ptr(a, 0x6E, src); st_ptr(a, 0x6E, dst)
def b1add(a, d, s_): a.movrr0(0x1C, s_); a.addrr(d, 0x1C)                         # bank-1 d += bank-1 s
def b1sub(a, d, s_): a.movrr0(0x1C, s_); a.subrr(d, 0x1C)


def b1min_(a, d, s_):                            # bank-1 d = min(d, s) (unsigned)
    t = L("mi"); b1(a, 0x57, s_); a.movrr0(0x1C, d); a.subrr(0x57, 0x1C); a.jmp(t, cc="C", neg=True)
    b1(a, d, s_); a.label(t)                    # (s - d borrows: s < d)


def jpos24(a, r, yes):                           # r > 0 (signed 24)
    no = L("p3"); jneg24(a, r, no); jzero24(a, r, no); a.jmp(yes); a.label(no)


def emit_val(a):
    """VAL: bank-0 $00..$02 = y0 + k st of the line at bank-1 $6E:$6F, k = c ($6D) - c0;
    $04..$06 = st. (Uses $08..$0E, $44..$46, $5E, I0.)"""
    a.label("VAL")
    a.movrr0(0x38, 0x6E); a.movrr0(0x1D, 0x6F); a.movrr(0x78, 0x1D); a.ldm(0x08, 0x0E, ireg=0, bank1=False)
    mov24(a, 0x04, 0x0C)
    b1(a, 0x5E, XC); a.subrr(0x5E, 0x08)
    for r in range(3): a.movrr(0x44 + r, 0x09 + r)
    for i in range(7):
        sk = L("vb"); a.bit_i(0x5E, 1 << i); a.jmp(sk, cc="NZ"); a.addm(0x44, 0x0C, 3); a.label(sk)
        if i < 6: a.clc(); a.roum(0x0C, 0x0E)
    for r in range(3): a.movrr0(r, 0x44 + r)
    a.rtn()


def emit_div(a):
    """DIV: bank-1 $4C = min(d // g, cap): d bank-1 $48..$4A (>= 0), g bank-0 $09..$0B (> 0), cap $4D."""
    a.label("DIV")
    a.ld(0x4B, 0); a.ld0(0x08, 0); a.ld(0x4C, 0xFF)
    big = L("dv"); a.tsbm(0x48, 0x08, 4); a.jmp(big, cc="C", neg=True)              # d >= 256 g
    a.ld(0x4C, 0)
    for i in range(8):
        sk = L("db"); a.clc(); a.rodm(0x0B, 0x08); a.biu(0x4C)
        a.tsbm(0x48, 0x08, 4); a.jmp(sk, cc="C"); a.subm(0x48, 0x08, 4); a.sb(0x4C, 0xFF); a.label(sk)
    a.label(big); b1min_(a, 0x4C, 0x4D); a.rtn()


def div_q1(a, dreg, greg, cap_end):
    """bank-1 $57 = c + min(d // g, cap_end - c) + 1 (d bank-0 24-bit dreg >= 0, g greg > 0)."""
    for r in range(3): a.movrr(0x48 + r, dreg + r)
    for r in range(3): a.movrr(0x57, greg + r); a.movrr0(0x09 + r, 0x57)
    b1(a, 0x4D, cap_end); b1sub(a, 0x4D, XC); a.cal("DIV")
    b1(a, 0x57, 0x4C); b1add(a, 0x57, XC); a.sb(0x57, 0xFF)


def emit_best(a, upper):
    """BESTU / BESTL: of lines P, Q (Q's high byte 0: none) at column c, the highest (lowest) by value, then
    by slope -> EB; bank-1 $6A = the first column where the other passes it, or b."""
    a.label("BESTU" if upper else "BESTL")
    def load(ptr, v, st):
        ld_ptr(a, 0x6E, ptr); a.cal("VAL"); mov24(a, v, 0x00); mov24(a, st, 0x04)
        if not upper: neg24(a, v); neg24(a, st)
    never = L("nv")
    load(EP, 0x10, 0x14)
    ld_ptr(a, 0x6E, EQ); a.an(0x6F, 0xFF); a.jmp(never, cc="NZ", neg=True)
    load(EQ, 0x18, 0x20)
    qb, keep, tie = L("qb"), L("kp"), L("ti")
    mov24(a, 0x24, 0x18); sub24(a, 0x24, 0x10); jneg24(a, 0x24, keep); jzero24(a, 0x24, tie); a.jmp(qb)
    a.label(tie); mov24(a, 0x24, 0x20); sub24(a, 0x24, 0x14); jpos24(a, 0x24, qb); a.jmp(keep)
    a.label(qb)                                                                    # Q is the best: swap
    for x, y in ((0x10, 0x18), (0x14, 0x20)): mov24(a, 0x28, x); mov24(a, x, y); mov24(a, y, 0x28)
    ld_ptr(a, 0x60, EP); ld_ptr(a, 0x62, EQ); st_ptr(a, 0x62, EP); st_ptr(a, 0x60, EQ)
    a.label(keep)
    mov24(a, 0x24, 0x20); sub24(a, 0x24, 0x14); pas = L("ps"); jpos24(a, 0x24, pas); a.jmp(never)
    a.label(pas)                                                                   # g > 0: d = vbest - vother
    mov24(a, 0x28, 0x10); sub24(a, 0x28, 0x18)
    div_q1(a, 0x28, 0x24, CB_); b1(a, 0x6A, 0x57); b1min_(a, 0x6A, CB_)
    cp_ptr(a, EB, EP); a.rtn()
    a.label(never); cp_ptr(a, EB, EP); b1(a, 0x6A, CB_); a.rtn()


def emit_piece(a):
    """PIECE: of columns [c, e) ($6D, $67) with top line U and bottom line LO, the columns where U < LO,
    appended (s, e, U, LO) at OUTP (within one page)."""
    a.label("PIECE")
    ld_ptr(a, 0x6E, ELO); a.cal("VAL"); mov24(a, 0x10, 0x00); mov24(a, 0x14, 0x04)
    ld_ptr(a, 0x6E, EU); a.cal("VAL")
    mov24(a, 0x18, 0x10); sub24(a, 0x18, 0x00)                                     # d = lo - u at c
    mov24(a, 0x20, 0x14); sub24(a, 0x20, 0x04)                                     # g = st lo - st u
    b1(a, PS, XC); b1(a, PE, CE_)
    gz, gn, put = L("gz"), L("gn"), L("pu")
    jzero24(a, 0x20, gz); jneg24(a, 0x20, gn)
    jpos24(a, 0x18, put)                                                           # g > 0, d <= 0: s moves
    neg24(a, 0x18); div_q1(a, 0x18, 0x20, CE_); b1(a, PS, 0x57); a.jmp(put)
    a.label(gn); jpos24(a, 0x18, gn + "d"); a.rtn()                                # g < 0: e moves
    a.label(gn + "d"); ld24(a, 0x28, 1); sub24(a, 0x18, 0x28); neg24(a, 0x20)
    div_q1(a, 0x18, 0x20, CE_); b1(a, PE, 0x57); b1min_(a, PE, CE_); a.jmp(put)
    a.label(gz); jpos24(a, 0x18, put); a.rtn()
    a.label(put)                                                                   # e > s?
    b1(a, 0x57, PS); a.movrr0(0x1C, PE); a.subrr(0x57, 0x1C); a.jmp(put + "y", cc="C"); a.rtn()
    a.label(put + "y")
    ld_ptr(a, 0x60, EOUT); ld_ptr(a, 0x62, EU); ld_ptr(a, 0x64, ELO)
    a.movrr0(0x38, 0x60); a.movrr0(0x1D, 0x61); a.movrr(0x78, 0x1D)
    for k, r in enumerate((PS, PE, 0x62, 0x63, 0x64, 0x65)): a.movrr0(0x1D, r); a.st_io(0x1D, 0, k)
    a.sb(0x60, 0xFA); st_ptr(a, 0x60, EOUT); a.rtn()


def emit_inside(a):
    """INSIDE: the columns of [a, b) ($68, $69) where the higher of T1, T2 is above the lower of B1, B2,
    as pieces appended at OUTP."""
    a.label("INSIDE")
    b1(a, 0x57, CA_); a.movrr0(0x1C, CB_); a.subrr(0x57, 0x1C); a.jmp("IN_go", cc="C"); a.rtn()
    a.label("IN_go"); b1(a, XC, CA_)
    a.label("IN_t"); cp_ptr(a, EP, ET1); cp_ptr(a, EQ, ET2); a.cal("BESTU"); cp_ptr(a, EU, EB); b1(a, NU, 0x6A)
    a.jmp("IN_bq")
    a.label("IN_b"); cp_ptr(a, EP, EB1); cp_ptr(a, EQ, EB2); a.cal("BESTL"); cp_ptr(a, ELO, EB); b1(a, NL, 0x6A)
    a.jmp("IN_lp")
    a.label("IN_bq"); a.jmp("IN_b") if False else None
    # (first time through: after the top, do the bottom)
    a.jmp("IN_b")
    a.label("IN_lp")
    b1(a, CE_, NU); b1min_(a, CE_, NL)
    a.cal("PIECE")
    b1(a, XC, CE_)
    b1(a, 0x57, XC); a.movrr0(0x1C, CB_); a.subrr(0x57, 0x1C); a.jmp("IN_c", cc="C"); a.rtn()   # c >= b: done
    a.label("IN_c")
    nt = L("nt"); b1(a, 0x57, NU); a.movrr0(0x1C, XC); a.subrr(0x57, 0x1C); a.jmp(nt, cc="NZ")
    cp_ptr(a, EP, ET1); cp_ptr(a, EQ, ET2); a.cal("BESTU"); cp_ptr(a, EU, EB); b1(a, NU, 0x6A)
    a.label(nt)
    nb = L("nb"); b1(a, 0x57, NL); a.movrr0(0x1C, XC); a.subrr(0x57, 0x1C); a.jmp(nb, cc="NZ")
    cp_ptr(a, EP, EB1); cp_ptr(a, EQ, EB2); a.cal("BESTL"); cp_ptr(a, ELO, EB); b1(a, NL, 0x6A)
    a.label(nb); a.jmp("IN_lp")


CURS = VARS + 2                                  # RAM: the current side's slot address


def exp24(a):
    """bank-0 V24 ($04..$06) = EXP24 of $02:$03."""
    big, dn = L("eb"), L("ed")
    test8(a, 0x03, 0x80); a.jmp(big + "n", cc="NZ")
    a.movrr(0x57, 0x03); a.sb(0x57, 16); a.jmp(big, cc="C", neg=True)
    a.label(big + "n"); a.cal("EXP"); mov16(a, 0x04, 0x00); a.ld0(0x06, 0); a.jmp(dn)
    a.label(big); ZN.addi16(a, 0x02, -2048); a.cal("EXP"); a.ld0(0x04, 0); mov16(a, 0x05, 0x00)
    a.label(dn)


def emit_mkline(a):
    """MKLINE: line k (bank-1 $66) of the side whose slot is at CURS -> bank-1 $6E:$6F = its record
    (made now if not yet): c0 - 2, y0 - 2 st (24), st (24), made."""
    a.label("MKLINE")
    ZN.ldv(a, 0x26, CURS)
    b1(a, 0x57, 0x66); a.shl(0x57, 3); a.sb(0x57, 0xF0)                           # 16 + 8k
    a.movrr0(0x28, 0x57); a.ld0(0x29, 0); add16(a, 0x28, 0x26)
    a.movrr(0x6E, 0x28); a.movrr(0x6F, 0x29)
    a.movrr(0x57, 0x28); a.movrr0(0x38, 0x57); a.movrr(0x57, 0x29); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ld_io(0x2A, 0, 7); test8(a, 0x2A); a.jmp("MK_go", cc="NZ", neg=True); a.rtn()
    a.label("MK_go")
    a.ld0(0x2A, 1); a.st_io(0x2A, 0, 7)
    # the slot: X0, X1, lz0, lz1, record address; the height's LDH offset
    a.movrr(0x57, 0x26); a.movrr0(0x38, 0x57); a.movrr(0x57, 0x27); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ld_io(0x14, 0, 4); a.ld_io(0x15, 0, 5); a.ld_io(0x16, 0, 6); a.ld_io(0x17, 0, 7)
    a.ld_io(0x18, 0, 8); a.ld_io(0x19, 0, 9); a.ld_io(0x1A, 0, 10); a.ld_io(0x1B, 0, 11)
    a.ld_io(0x2C, 0, 13); a.ld_io(0x2D, 0, 14)
    a.movrr(0x57, 0x2C); a.movrr0(0x1D, 0x66); a.addrr(0x57, 0x1D); a.movrr0(0x38, 0x57)
    a.movrr(0x57, 0x2D); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)               # (records don't cross a page at +9..+12)
    a.ld_io(0x2C, 0, 9); a.movrr(0x57, 0x2C); a.shl(0x57, 2); b1(a, 0x5D, 0x57)
    b1(a, 0x63, 0x5D)                                                              # (kept)
    mov16(a, ZN.LZC, 0x18); a.cal("YAT"); mov24(a, 0x08, ZN.YW)                    # ya
    b1(a, 0x5D, 0x63); mov16(a, ZN.LZC, 0x1A); a.cal("YAT"); mov24(a, 0x0C, ZN.YW) # yb
    mov24(a, 0x10, 0x0C); sub24(a, 0x10, 0x08)                                     # dy
    flat, fin = L("mf"), L("mn")
    jzero24(a, 0x10, flat)
    mov16(a, 0x26, 0x16); sub16(a, 0x26, 0x14); jzero(a, 0x26, flat)
    a.ld(0x64, 0); pos_ = L("mp"); jneg24(a, 0x10, pos_ + "n"); a.jmp(pos_)
    a.label(pos_ + "n"); a.ld(0x64, 1); neg24(a, 0x10)
    a.label(pos_)
    mov24(a, ZN.V24, 0x10); a.cal("LOG24"); mov16(a, 0x2C, 0x02); ZN.addi16(a, 0x2C, 1024)
    mov16(a, 0x00, 0x26); a.cal("LOG"); sub16(a, 0x2C, 0x02)                     # ls
    mov16(a, 0x02, 0x2C); exp24(a); mov24(a, 0x28, 0x04)                          # |st|
    # off = ((X0 + 7) & ~15) + 8 - X0
    mov16(a, 0x26, 0x14); ZN.addi16(a, 0x26, 7); a.movrr(0x57, 0x26); a.an(0x57, 0xF0); a.movrr0(0x26, 0x57)
    ZN.addi16(a, 0x26, 8); sub16(a, 0x26, 0x14)
    no = L("mo"); jpos(a, 0x26, no + "p"); a.jmp(no)
    a.label(no + "p")
    mov16(a, 0x00, 0x26); a.cal("LOG"); add16(a, 0x02, 0x2C); ZN.addi16(a, 0x02, -1024); exp24(a)
    sg = L("ms"); a.an(0x64, 0xFF); a.jmp(sg, cc="NZ"); add24(a, 0x08, 0x04); a.jmp(no)
    a.label(sg); sub24(a, 0x08, 0x04)
    a.label(no)
    sg2 = L("mt"); a.an(0x64, 0xFF); a.jmp(sg2, cc="NZ", neg=True); neg24(a, 0x28)
    a.label(sg2); a.jmp(fin)
    a.label(flat); ld24(a, 0x28, 0)
    a.label(fin)                                                                   # y0 - 2 st; c0 - 2
    sub24(a, 0x08, 0x28); sub24(a, 0x08, 0x28)
    ZN.ldv(a, 0x26, CURS); a.movrr(0x57, 0x26); a.movrr0(0x38, 0x57); a.movrr(0x57, 0x27); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)
    a.ld_io(0x2C, 0, 0); a.movrr(0x57, 0x2C); a.sb(0x57, 2); a.movrr0(0x2C, 0x57)
    a.movrr0(0x38, 0x6E); a.movrr0(0x1D, 0x6F); a.movrr(0x78, 0x1D)
    for k, r in enumerate((0x2C, 0x08, 0x09, 0x0A, 0x28, 0x29, 0x2A)): a.st_io(r, 0, k)
    a.rtn()


def emit_clip_subs(a):
    emit_mkline(a); emit_val(a); emit_div(a); emit_best(a, True); emit_best(a, False); emit_piece(a); emit_inside(a)


def test_inside(n=32, seed=1):
    """INSIDE on random lines against the model's inside()."""
    import random
    rng = random.Random(seed)
    lines, cases, want = [], [], []
    LADR = 0x8400
    def mk():
        c0 = rng.randrange(-2, 30); st = rng.choice([0, rng.randrange(-3000, 3000), rng.randrange(-60000, 60000)])
        y0 = rng.randrange(-200000, 200000)
        lines.append((c0, y0, st)); return LADR + 7 * (len(lines) - 1)
    for _ in range(n):
        t = [mk(), mk() if rng.random() < .7 else None]; b = [mk(), mk() if rng.random() < .7 else None]
        lo = rng.randrange(30, 60); hi = rng.randrange(lo - 3, 99)
        cases.append((lo, hi, t, b))
        L_ = lambda p: lines[(p - LADR) // 7]
        ins = F.inside([L_(p) for p in t if p], [L_(p) for p in b if p], lo, hi)
        want.append([(s_, e_, u, l_) for s_, e_, u, l_ in ins])
    blob = bytearray()
    for c0, y0, st in lines: blob += bytes([c0 & 0xFF]) + (y0 & 0xFFFFFF).to_bytes(3, "little") + (st & 0xFFFFFF).to_bytes(3, "little")
    cb = bytearray()
    for lo, hi, t, b in cases:
        for p in t + b: cb += bytes([0, 0]) if p is None else bytes([p & 0xFF, p >> 8])
        cb += bytes([lo, hi])
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A"); a.ldw(1, 0x8000); a.ld(0x77, n); a.ld(0x76, 0x55); a.ld(0x75, 0)
    a.label("T")
    a.ldm(0x70, 0x74, ireg=1, bank1=True); a.ldm(0x60, 0x62, ireg=1, bank1=True)  # T1, T2, B1 lo..; (8 bytes + a, b)
    st_ptr(a, 0x70, ET1); st_ptr(a, 0x72, ET2)
    b1(a, 0x6E, 0x74); b1(a, 0x6F, 0x60); st_ptr(a, 0x6E, EB1)
    b1(a, 0x6E, 0x61); b1(a, 0x6F, 0x62); st_ptr(a, 0x6E, EB2)
    a.ldm(CA_, CB_, ireg=1, bank1=True)
    b1(a, 0x6E, 0x75); a.sb(0x6E, 0xFF); b1(a, 0x6F, 0x76); st_ptr(a, 0x6E, EOUT)
    a.cal("INSIDE")
    ld_ptr(a, 0x6E, EOUT); b1(a, 0x60, 0x75); a.movrr0(0x38, 0x60); a.movrr0(0x1D, 0x76); a.movrr(0x78, 0x1D)
    a.movrr0(0x1D, 0x6E); a.st_io(0x1D, 0, 0)
    a.sb(0x75, 0xC0); nc = L("nc"); a.an(0x75, 0xFF); a.jmp(nc, cc="NZ"); a.sb(0x76, 0xFF)
    a.label(nc); a.sb(0x77, 1); a.jmp("T", cc="NZ")
    a.label("B"); a.jmp("B")
    emit_clip_subs(a)
    code = a.assemble()
    dst = ZN.make_rom([(CODE, code), (0x8000, bytes(cb)), (LADR, bytes(blob))], "rom-zonetest")
    cyc, ram = N.run(dst, a.labels, ram=(0x5500, 64 * n))
    bad = 0
    for k in range(n):
        blk = ram[64 * k:64 * k + 64]; m = ((blk[0] - 64 * k - 1) & 0xFF) // 6
        got = []
        for j in range(max(m, 0)):
            e = blk[1 + 6 * j:7 + 6 * j]
            pu, pl = ((e[2] | e[3] << 8) - LADR) // 7, ((e[4] | e[5] << 8) - LADR) // 7
            got.append((e[0], e[1], lines[pu] if 0 <= pu < len(lines) else hex(e[2] | e[3] << 8), lines[pl] if 0 <= pl < len(lines) else hex(e[4] | e[5] << 8)))
        if got != want[k]:
            bad += 1
            if bad <= 3: print("case", k, cases[k][:2], "\n  want", want[k], "\n  got ", got, blk[0])
    print(f"inside: {n} cases, {bad} differ, {cyc} cycles")


if __name__ == "__main__" and sys.argv[1:2] == ["inside"]:
    test_inside(32, 1); test_inside(32, 2); test_inside(32, 3)


if __name__ == "__main__" and sys.argv[1:2] == ["walk"]:
    test_walk([0.0, 0.3, 0.37, 0.5, 0.52, 0.85])
