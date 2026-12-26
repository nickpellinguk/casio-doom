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
import zonepolybyteflat as F
import zoneportal as ZP

POSE, ZMAP, SIDEPT, TREEPT, SREC = 0x8000, 0x0800, 0x0A00, 0x0B00, 0x8C00
CODE4 = 0x8800                                   # ($8800..$8BFF: MKLINE, SDIV, SEGAT)
POOL, SLOT, NSLOT = 0x4000, 24, 42                 # slot: +16 four line pointers (high byte 0: not made)
MKP, LPOOL = 0x4400, 0x4440                        # MKLINE's scratch; the line pool (n, then n 7-byte segments)
LNXT = 0x5286                                       # RAM: the line pool's next free byte
CLPX, CLPE, CRX, CRE, CRU, LPOLY = 0x5288, 0x5289, 0x528A, 0x528B, 0x528C, 0x528E   # CLIP's / a crease's column, end; u; L
CODE3 = 0xB140                                   # (ROM $B140..$B9FF: the third code block; code cannot run below $1800)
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
    regions = [[SREC + len(srec), 0x9FD0, bytearray()], [0x1000, 0x1800, bytearray()]]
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
    a.ld0(0x2E, LPOOL & 0xFF); a.ld0(0x2F, LPOOL >> 8); ZN.stv(a, 0x2E, LNXT)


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
    # an end cut within two columns of the screen's side: at its edge column
    k0, k1 = L("e0"), L("e1")
    a.an(TRUA, 0xFF); a.jmp(k0, cc="NZ"); b1(a, 0x57, 0x64); a.xr(0x57, 0x80); a.sb(0x57, 131); a.jmp(k0, cc="C", neg=True); a.ld(0x64, 0)
    a.label(k0)
    a.an(TRUB, 0xFF); a.jmp(k1, cc="NZ"); b1(a, 0x57, 0x65); a.xr(0x57, 0x80); a.sb(0x57, 222); a.jmp(k1, cc="C"); a.ld(0x65, 96)
    a.label(k1)
    # the slot
    ZN.ldv(a, 0x04, NXT); a.movrr(0x5E, 0x04); a.movrr(0x5F, 0x05)
    a.movrr0(0x38, GID); a.ld(0x78, SIDXL >> 8); a.movrr0(0x1D, 0x5E); a.st_io(0x1D, 0, 0)
    a.ld(0x78, SIDXH >> 8); a.movrr0(0x1D, 0x5F); a.st_io(0x1D, 0, 0)
    a.movrr(0x57, 0x04); a.movrr0(0x38, 0x57); a.movrr0(0x1D, 0x5F); a.movrr(0x78, 0x1D)
    for k, r in enumerate((0x64, 0x65, TRUA, TRUB)): a.movrr0(0x1D, r); a.st_io(0x1D, 0, k)
    for k, r in enumerate((XA, XA + 1, XB, XB + 1, LZA, LZA + 1, LZB, LZB + 1)): a.st_io(r, 0, 4 + k)
    for k, r in enumerate((0x6C, 0x76, 0x77)): a.movrr0(0x1D, r); a.st_io(0x1D, 0, 12 + k)
    a.ld0(0x1D, 0)
    for k in range(4): a.st_io(0x1D, 0, 17 + 2 * k)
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


YBAND, SMAX = F.YBAND, F.SMAX


def Q(o): return MKP + o                          # MKLINE's scratch (see emit_mkline)


def clampY(a, r):
    """bank-0 24-bit r -> r, r + 1: r clamped to the band (16-bit). (Uses $0C..$0E, $18..$1A.)"""
    lo, dn = L("yl"), L("yd")
    ld24(a, 0x0C, YBAND + 1); mov24(a, 0x18, r); sub24(a, 0x18, 0x0C); jneg24(a, 0x18, lo + "c")
    ld16(a, r, YBAND); a.jmp(dn)
    a.label(lo + "c"); ld24(a, 0x0C, YBAND); mov24(a, 0x18, r); add24(a, 0x18, 0x0C); jneg24(a, 0x18, lo); a.jmp(dn)
    a.label(lo); ld16(a, r, (-YBAND) & 0xFFFF)
    a.label(dn)


def wpt(a, xr, yr):
    """Append the point (bank-0 pairs xr, yr) to MKLINE's points."""
    ZN.ldv(a, 0x2C, Q(27), 1)
    a.movrr(0x57, 0x2C); a.shl(0x57, 2); a.movrr0(0x38, 0x57); a.ld(0x78, MKP >> 8)
    a.st_io(xr, 0, 0); a.st_io(xr + 1, 0, 1); a.st_io(yr, 0, 2); a.st_io(yr + 1, 0, 3)
    a.movrr(0x57, 0x2C); a.sb(0x57, 0xFF); a.movrr0(0x2C, 0x57); ZN.stv(a, 0x2C, Q(27), 1)


def i0_of(a, lo, hi):                             # I0 <- bank-0 pair
    a.movrr(0x57, lo); a.movrr0(0x38, 0x57); a.movrr(0x78, hi)


def emit_mkline(a):
    """MKLINE: line k (bank-1 $66) of the side whose slot is at CURS -> bank-1 $6E:$6F = its polyline record
    (made now if not yet): n, then n segments (cs, v0 (24), st (24)), as zonepolybyteflat.polyline.
    Scratch at MKP: +0 points (X, Y: 4 bytes each), +16 ya, +19 yb, +22 X0, +24 X1, +26 c0, +27 points,
    +28 record, +30 last cs, +31 segments, +32 a record for VAL, +40 a log, +42 B, +45 i, +46 XC, +47 entry."""
    a.label("MKLINE")
    ZN.ldv(a, 0x26, CURS)
    b1(a, 0x57, 0x66); a.shl(0x57, 1); a.sb(0x57, 0xF0)                          # 16 + 2k
    a.movrr0(0x28, 0x57); a.ld0(0x29, 0); add16(a, 0x28, 0x26)
    ZN.stv(a, 0x28, Q(47))
    i0_of(a, 0x28, 0x29); a.ld_io(0x2A, 0, 0); a.ld_io(0x2B, 0, 1)
    test8(a, 0x2B); a.jmp("MK_go", cc="NZ", neg=True)
    a.movrr(0x6E, 0x2A); a.movrr(0x6F, 0x2B); a.rtn()
    a.label("MK_go")
    ZN.ldv(a, 0x2A, LNXT)                                                          # the record (within a page)
    pg = L("mg"); a.movrr(0x57, 0x2A); a.sb(0x57, 235); a.jmp(pg, cc="C")
    a.ld0(0x2A, 0); a.movrr(0x57, 0x2B); a.sb(0x57, 0xFF); a.movrr0(0x2B, 0x57)
    a.label(pg); ZN.stv(a, 0x2A, Q(28))
    # the slot: c0, X0, X1, lz0, lz1, record address; the height's LDH offset
    i0_of(a, 0x26, 0x27)
    a.ld_io(0x10, 0, 0)
    for k in range(8): a.ld_io(0x14 + k, 0, 4 + k)
    a.ld_io(0x2C, 0, 13); a.ld_io(0x2D, 0, 14)
    ZN.stv(a, 0x10, Q(26), 1); ZN.stv(a, 0x14, Q(22), 4)
    a.movrr(0x57, 0x2C); a.movrr0(0x1D, 0x66); a.addrr(0x57, 0x1D); a.movrr0(0x38, 0x57)
    a.movrr(0x78, 0x2D)                                                            # (records don't cross a page at +9..+12)
    a.ld_io(0x2C, 0, 9); a.movrr(0x57, 0x2C); a.shl(0x57, 2); b1(a, 0x5D, 0x57)
    b1(a, 0x63, 0x5D)
    mov16(a, ZN.LZC, 0x18); a.cal("YAT"); ZN.stv(a, ZN.YW, Q(16), 3)              # ya
    b1(a, 0x5D, 0x63); mov16(a, ZN.LZC, 0x1A); a.cal("YAT"); ZN.stv(a, ZN.YW, Q(19), 3)   # yb
    # the points: (X0, ya), the band's crossings, (X1, yb)
    a.ld0(0x26, 0); ZN.stv(a, 0x26, Q(27), 1)
    ZN.ldv(a, 0x10, Q(16), 3); a.cal("CLAMPY"); ZN.ldv(a, 0x14, Q(22), 2); wpt(a, 0x14, 0x10)
    # B: the band's edge met first (-YBAND if yb > ya), then the other
    ZN.ldv(a, 0x18, Q(19), 3); ZN.ldv(a, 0x0C, Q(16), 3); sub24(a, 0x18, 0x0C)
    up = L("bu"); jpos24(a, 0x18, up); ld24(a, 0x18, YBAND); a.jmp(up + "d")
    a.label(up); ld24(a, 0x18, -YBAND & 0xFFFFFF)
    a.label(up + "d"); ZN.stv(a, 0x18, Q(42), 3)
    a.cal("MKCUT"); ZN.ldv(a, 0x18, Q(42), 3); neg24(a, 0x18); ZN.stv(a, 0x18, Q(42), 3); a.cal("MKCUT")
    ZN.ldv(a, 0x10, Q(19), 3); a.cal("CLAMPY"); ZN.ldv(a, 0x16, Q(24), 2); wpt(a, 0x16, 0x10)
    a.jmp("MK_seg")
    a.label("CLAMPY"); clampY(a, 0x10); a.rtn()
    a.label("MKCUT")
    for it in range(1):
        sk, go, pn = L("ck"), L("cg"), L("cp")
        ZN.ldv(a, 0x14, Q(22), 4); mov16(a, 0x12, 0x16); sub16(a, 0x12, 0x14); jzero(a, 0x12, sk)
        ZN.ldv(a, 0x18, Q(42), 3); ZN.ldv(a, 0x0C, Q(16), 3); sub24(a, 0x18, 0x0C)   # s1 = B - ya
        ZN.ldv(a, 0x0C, Q(19), 3); ZN.ldv(a, 0x08, Q(42), 3); sub24(a, 0x0C, 0x08)   # s2 = yb - B
        jpos24(a, 0x18, pn); jneg24(a, 0x18, pn + "n"); a.jmp(sk)
        a.label(pn); jpos24(a, 0x0C, go); a.jmp(sk)
        a.label(pn + "n"); jneg24(a, 0x0C, go); a.jmp(sk)
        a.label(go)
        ab = L("ab"); jneg24(a, 0x18, ab + "n"); a.jmp(ab)
        a.label(ab + "n"); neg24(a, 0x18)
        a.label(ab); mov24(a, ZN.V24, 0x18); a.cal("LOG24"); ZN.stv(a, 0x02, Q(40))
        mov16(a, 0x00, 0x12); a.cal("LOG"); ZN.ldv(a, 0x26, Q(40)); add16(a, 0x26, 0x02); ZN.stv(a, 0x26, Q(40))
        ZN.ldv(a, ZN.V24, Q(19), 3); ZN.ldv(a, 0x0C, Q(16), 3); sub24(a, ZN.V24, 0x0C)
        ab2 = L("ab"); jneg24(a, ZN.V24, ab2 + "n"); a.jmp(ab2)
        a.label(ab2 + "n"); neg24(a, ZN.V24)
        a.label(ab2); a.cal("LOG24")
        ZN.ldv(a, 0x26, Q(40)); sub16(a, 0x26, 0x02); mov16(a, 0x02, 0x26); a.cal("EXP")
        ZN.ldv(a, 0x14, Q(22), 4); mov16(a, 0x26, 0x14); add16(a, 0x26, 0x00)        # x
        c1 = L("cx"); jlt16(a, 0x14, 0x26, c1); a.jmp(sk)
        a.label(c1); jlt16(a, 0x26, 0x16, c1 + "b"); a.jmp(sk)
        a.label(c1 + "b"); ZN.ldv(a, 0x28, Q(42), 2); wpt(a, 0x26, 0x28)
        a.label(sk); a.rtn()
    # the segments
    a.label("MK_seg")
    a.ld0(0x26, 0); ZN.stv(a, 0x26, Q(31), 1); ZN.stv(a, 0x26, Q(45), 1)
    a.label("MK_sl")
    ZN.ldv(a, 0x26, Q(45), 2)                                                      # i, (+46 XC: not used here)
    ZN.ldv(a, 0x28, Q(27), 1)
    a.movrr(0x57, 0x26); a.sb(0x57, 0xFF); a.subrr(0x57, 0x28); a.jmp("MK_dn", cc="C", neg=True)   # i + 1 >= points
    a.movrr(0x57, 0x26); a.shl(0x57, 2); a.movrr0(0x38, 0x57); a.ld(0x78, MKP >> 8)
    a.ldm(0x10, 0x17, ireg=0, bank1=False)                                         # Xp Yp Xq Yq
    first, csd = L("cf"), L("cd")
    test8(a, 0x26); a.jmp(first, cc="NZ", neg=True)
    mov16(a, 0x28, 0x10); ZN.addi16(a, 0x28, 7); sar3(a, 0x2A, 0x28)
    a.movrr(0x40, 0x2A); a.movrr(0x41, 0x2B); a.movrr(0x42, 0x2B); a.biu(0x42); a.rod(0x41); a.rod(0x40)
    b1(a, 0x60, 0x40)
    ZN.ldv8(a, 0x61, Q(30))                                                        # cs <= last cs: replace it
    b1(a, 0x57, 0x61); a.xr(0x57, 0x80); b1(a, 0x58, 0x60); a.xr(0x58, 0x80); a.movrr0(0x1C, 0x58); a.subrr(0x57, 0x1C)
    a.jmp(csd, cc="C")
    ZN.ldv(a, 0x28, Q(31), 1); a.movrr(0x57, 0x28); a.sb(0x57, 1); a.movrr0(0x28, 0x57); ZN.stv(a, 0x28, Q(31), 1)
    a.jmp(csd)
    a.label(first); ZN.ldv8(a, 0x60, Q(26))
    a.label(csd); ZN.stv8(a, 0x60, Q(30))
    # st = 16 (Yq - Yp) / (Xq - Xp), 0 if Xq <= Xp
    ld24(a, 0x18, 0); fl = L("sf")
    jlt16(a, 0x10, 0x14, fl + "y"); a.jmp(fl)
    a.label(fl + "y")
    ZN.sx16(a, 0x18, 0x16); ZN.sx16(a, 0x0C, 0x12); sub24(a, 0x18, 0x0C)
    for _ in range(4): a.clc(); a.roum(0x18, 0x1A)
    mov16(a, 0x0C, 0x14); sub16(a, 0x0C, 0x10); a.cal("SDIV")
    a.label(fl)
    # v0 = (16 Yp + off st) >> 4 (floor), off = 16 cs + 8 - Xp: VAL of (0, 16 Yp, +-st) at column |off|
    a.movrr0(0x28, 0x60); a.ld0(0x29, 0); sx = L("sx"); test8(a, 0x28, 0x80); a.jmp(sx, cc="NZ", neg=True); a.ld0(0x29, 0xFF)
    a.label(sx)
    for _ in range(4): a.clc(); a.roum(0x28, 0x29)
    ZN.addi16(a, 0x28, 8); sub16(a, 0x28, 0x10)
    ZN.sx16(a, 0x08, 0x12)
    for _ in range(4): a.clc(); a.roum(0x08, 0x0A)
    mov24(a, 0x0C, 0x18)
    og = L("og"); test8(a, 0x29, 0x80); a.jmp(og, cc="NZ", neg=True); neg24(a, 0x0C); neg16(a, 0x28)
    a.label(og)
    ZN.stv(a, 0x08, Q(33), 3); ZN.stv(a, 0x0C, Q(36), 3); a.ld0(0x1C, 0); ZN.stv(a, 0x1C, Q(32), 1)
    ZN.stv8(a, XC, Q(46)); a.movrr(XC, 0x28)
    a.ld(0x6E, Q(32) & 0xFF); a.ld(0x6F, Q(32) >> 8); a.cal("VAL"); ZN.ldv8(a, XC, Q(46))
    fn = L("fv"); jneg24(a, 0x00, fn + "n")
    for _ in range(4): a.clc(); a.rodm(0x02, 0x00)
    a.jmp(fn)
    a.label(fn + "n"); neg24(a, 0x00); ld24(a, 0x0C, 15); add24(a, 0x00, 0x0C)
    for _ in range(4): a.clc(); a.rodm(0x02, 0x00)
    neg24(a, 0x00)
    a.label(fn)
    # the segment at record + 1 + 7 n
    ZN.ldv(a, 0x26, Q(28), 2); ZN.ldv(a, 0x28, Q(31), 1)
    a.movrr(0x57, 0x28); a.shl(0x57, 3); a.subrr(0x57, 0x28); a.sb(0x57, 0xFF)
    a.movrr(0x58, 0x26); a.movrr0(0x1C, 0x57); a.addrr(0x58, 0x1C); a.movrr0(0x38, 0x58); a.movrr(0x78, 0x27)
    a.movrr0(0x1D, 0x60); a.st_io(0x1D, 0, 0)
    for k, r in enumerate((0x00, 0x01, 0x02, 0x18, 0x19, 0x1A)): a.st_io(r, 0, 1 + k)
    a.movrr(0x57, 0x28); a.sb(0x57, 0xFF); a.movrr0(0x28, 0x57); ZN.stv(a, 0x28, Q(31), 1)
    ZN.ldv(a, 0x26, Q(45), 1); a.movrr(0x57, 0x26); a.sb(0x57, 0xFF); a.movrr0(0x26, 0x57); ZN.stv(a, 0x26, Q(45), 1)
    a.jmp("MK_sl")
    a.label("MK_dn")
    ZN.ldv(a, 0x26, Q(28), 2); ZN.ldv(a, 0x28, Q(31), 1)
    i0_of(a, 0x26, 0x27); a.st_io(0x28, 0, 0)
    a.movrr(0x57, 0x28); a.shl(0x57, 3); a.subrr(0x57, 0x28); a.sb(0x57, 0xFF)
    a.movrr(0x58, 0x26); a.movrr0(0x1C, 0x57); a.addrr(0x58, 0x1C); a.movrr0(0x2A, 0x58)
    a.movrr(0x57, 0x27); a.movrr0(0x2B, 0x57); ZN.stv(a, 0x2A, LNXT)
    ZN.ldv(a, 0x2A, Q(47)); i0_of(a, 0x2A, 0x2B); a.st_io(0x26, 0, 0); a.st_io(0x27, 0, 1)
    a.movrr(0x6E, 0x26); a.movrr(0x6F, 0x27); a.rtn()


def emit_sdiv(a):
    """SDIV: bank-0 $18..$1A = floor(n / d) capped to +-SMAX: n bank-0 $18..$1A (signed), d $0C:$0D (> 0)."""
    a.label("SDIV")
    p = L("sp"); a.ld(0x5F, 0); jneg24(a, 0x18, p + "n"); a.jmp(p)
    a.label(p + "n"); a.ld(0x5F, 1); neg24(a, 0x18)
    a.label(p)
    for r in range(3): a.movrr(0x48 + r, 0x18 + r)
    a.ld(0x4B, 0)
    a.ld0(0x08, 0); a.ld0(0x09, 0); mov16(a, 0x0A, 0x0C)
    a.clc(); a.rodm(0x0B, 0x08)                                                    # d << 15
    cap, fin, ret = L("sc"), L("sf"), L("sr")
    a.tsbm(0x48, 0x08, 4); a.jmp(cap, cc="C", neg=True)
    a.ld(0x4C, 0); a.ld(0x4D, 0)
    a.ld(0x5E, 15)
    a.label("SD_lp")
    a.clc(); a.rodm(0x0B, 0x08); a.clc(); a.roum(0x4C, 0x4D)
    a.tsbm(0x48, 0x08, 4); a.jmp("SD_sk", cc="C"); a.subm(0x48, 0x08, 4); a.sb(0x4C, 0xFF)
    a.label("SD_sk"); a.sb(0x5E, 1); a.jmp("SD_lp", cc="NZ")
    a.an(0x5F, 0xFF); a.jmp(fin, cc="NZ", neg=True)
    rz = L("sz")                                                                   # negative: -(q + (rem != 0))
    for r in range(0x48, 0x4C): a.an(r, 0xFF); a.jmp(rz + "y", cc="NZ")
    a.jmp(rz)
    a.label(rz + "y"); a.sb(0x4C, 0xFF); a.jmp(rz + "c", cc="C"); a.sb(0x4D, 0xFF)
    a.label(rz + "c")
    b1(a, 0x57, 0x4D); a.xr(0x57, 0x80); a.jmp(rz, cc="NZ")
    a.label(cap); a.ld(0x4C, 0xFF); a.ld(0x4D, 0x7F)
    a.label(rz)
    a.label(fin)
    a.movrr0(0x18, 0x4C); a.movrr0(0x19, 0x4D); a.ld0(0x1A, 0)
    a.an(0x5F, 0xFF); a.jmp(ret, cc="NZ", neg=True); neg24(a, 0x18)
    a.label(ret); a.rtn()


def emit_segat(a):
    """SEGAT: the segment of the polyline at bank-1 $6E:$6F holding column $5A -> $6E:$6F; $5B = the next
    segment's first column ($7F: none). (Uses $57, $5C, $5D, I0.)"""
    a.label("SEGAT")
    a.movrr0(0x38, 0x6E); a.movrr0(0x1D, 0x6F); a.movrr(0x78, 0x1D)
    a.ldm(0x5C, 0x5C, ireg=0, bank1=True); a.sb(0x6E, 0xFF); a.ld(0x5B, 0x7F)
    a.label("SG_lp")
    a.sb(0x5C, 1); a.jmp("SG_go", cc="NZ"); a.rtn()
    a.label("SG_go")
    b1(a, 0x57, 0x6E); a.sb(0x57, (-7) & 0xFF); a.movrr0(0x38, 0x57); a.ldm(0x5D, 0x5D, ireg=0, bank1=True)
    # cs <= c (signed): take it
    b1(a, 0x5B, 0x5D); a.xr(0x5B, 0x80); b1(a, 0x57, 0x5A); a.xr(0x57, 0x80); a.movrr0(0x1C, 0x5B); a.subrr(0x57, 0x1C)
    nx = L("sn"); a.jmp(nx, cc="C")                                                # c < cs: it's the next
    b1(a, 0x57, 0x6E); a.sb(0x57, (-7) & 0xFF); b1(a, 0x6E, 0x57); a.ld(0x5B, 0x7F); a.jmp("SG_lp")
    a.label(nx); b1(a, 0x5B, 0x5D); a.rtn()


def emit_clip_subs(a):
    emit_val(a); emit_div(a); emit_best(a, True); emit_best(a, False); emit_piece(a); emit_inside(a)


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




# ---------------------------------------------------------------- stage 2c: the frame
CT_, CBL = EV + 24, EV + 26                       # CLIP's extra top / bottom line (high byte 0: none)
WINP = 0x52B0                                     # per depth: the window's pieces (address), end (low byte)
L1REC = 0x52E0                                    # a crease line one lower (8 bytes)
CURP, FCNT, CRN, SPN, KEND = 0x52E8, 0x52EA, 0x52EB, 0x52ED, 0x52EF   # record cursor; count; crease segs end; spans end
LSAV, LOSAV = 0x52F2, 0x52F4                     # a crease's line; the piece's bottom line
CT0 = 0x5D70                                      # corner line: U, LW, Y top, Y bottom (24-bit each)
WINB = 0x5500                                     # depth d's pieces at WINB + 128 d
FACEL, CRL1, CRL2 = 0x5C80, 0x5D00, 0x5D40       # pieces of a face; a crease's two steps
CRS, SPANS = 0x5D80, 0x5E00                       # crease segments (line, s, e); corner spans (col, r0, r1)
ROOTW, SCRT, SCRB = 0x0B80, 0x0B90, 0x0B98        # ROM: the screen as one piece; its top and bottom lines


def root_bytes():
    return [(ROOTW, bytes([0, 96, SCRT & 0xFF, SCRT >> 8, SCRB & 0xFF, SCRB >> 8])),
            (SCRT, bytes(8)), (SCRB, bytes([0, 0, 64, 0, 0, 0, 0, 1]))]


def rd(a, r):                                     # bank-1 r <- the record byte at CURP; CURP += 1
    ld_ptr(a, 0x60, CURP); a.movrr0(0x38, 0x60); a.movrr0(0x1D, 0x61); a.movrr(0x78, 0x1D)
    a.ldm(r, r, ireg=0, bank1=True); a.movrr(0x60, 0x38); b1(a, 0x61, 0x78); st_ptr(a, 0x60, CURP)


def set_ireg(a, ireg, lo, hi):                    # I<ireg> <- bank-1 pair
    a.movrr0(0x38 + ireg, lo); a.movrr0(0x1D, hi); a.movrr(0x78 + ireg, 0x1D)


def ld_slot(a):                                   # I0 = the current slot (CURS)
    ld_ptr(a, 0x60, CURS); set_ireg(a, 0, 0x60, 0x61)


def emit_clip(a):
    """CLIP: the pieces at I2 up to low byte $56, each cut to [$58, $59) (unsigned) and by CT_ / CBL,
    appended at OUTP."""
    a.label("CLIP")
    a.label("CL_lp")
    a.movrr(0x57, 0x3A); a.movrr0(0x1C, 0x56); a.subrr(0x57, 0x1C); a.jmp("CL_go", cc="NZ"); a.rtn()
    a.label("CL_go")
    a.ldm(0x50, 0x55, ireg=2, bank1=True)
    b1(a, CA_, 0x50); mx = L("cx"); b1(a, 0x57, 0x58); a.movrr0(0x1C, CA_); a.subrr(0x57, 0x1C)
    a.jmp(mx, cc="C"); b1(a, CA_, 0x58)
    a.label(mx); b1(a, CB_, 0x51); b1min_(a, CB_, 0x59)
    b1(a, 0x57, CA_); a.movrr0(0x1C, CB_); a.subrr(0x57, 0x1C); a.jmp("CL_lp", cc="C", neg=True)
    b1(a, 0x6E, 0x52); b1(a, 0x6F, 0x53); st_ptr(a, 0x6E, ET1)
    b1(a, 0x6E, 0x54); b1(a, 0x6F, 0x55); st_ptr(a, 0x6E, EB1)
    ZN.stv8(a, CA_, CLPX); ZN.stv8(a, CB_, CLPE)
    a.label("CL_sub")                                         # [x, min(e, the next bends of T and B))
    ZN.ldv8(a, CB_, CLPE)
    for src, dst in ((CT_, ET2), (CBL, EB2)):
        no = L("cn")
        ld_ptr(a, 0x6E, src); a.an(0x6F, 0xFF); a.jmp(no, cc="NZ", neg=True)
        ZN.ldv8(a, 0x5A, CLPX); a.cal("SEGAT"); b1min_(a, CB_, 0x5B)
        a.label(no); st_ptr(a, 0x6E, dst)
    ZN.ldv8(a, CA_, CLPX); ZN.stv8(a, CB_, CLPX)
    a.cal("INSIDE")
    ZN.ldv8(a, 0x57, CLPX); ZN.ldv8(a, 0x58, CLPE); a.movrr0(0x1C, 0x58); a.subrr(0x57, 0x1C); a.jmp("CL_sub", cc="C")
    a.jmp("CL_lp")


def clip_call(a, src_lo, src_hi, end_lo, out_adr):
    """CLIP of a list (bank-1 address src, end low byte end) into out_adr; ($58, $59 and CT_, CBL set)."""
    set_ireg(a, 2, src_lo, src_hi); b1(a, 0x56, end_lo)
    a.ld(0x6E, out_adr & 0xFF); a.ld(0x6F, out_adr >> 8); st_ptr(a, 0x6E, EOUT)
    a.cal("CLIP")


def cols_of_slot(a, open_ends):
    """$58, $59 = the side's columns clamped to the screen (open_ends: an end not true is the screen's)."""
    ld_slot(a); a.ld_io(0x26, 0, 0); a.ld_io(0x27, 0, 1); a.ld_io(0x28, 0, 2); a.ld_io(0x29, 0, 3)
    a.movrr(0x58, 0x26); a.movrr(0x59, 0x27)
    if open_ends:
        k0, k1 = L("o0"), L("o1")
        test8(a, 0x28); a.jmp(k0, cc="NZ"); a.ld(0x58, 0); a.label(k0)
        test8(a, 0x29); a.jmp(k1, cc="NZ"); a.ld(0x59, 96); a.label(k1)
    p0, p1 = L("c0"), L("c1")
    a.bit_i(0x58, 0x80); a.jmp(p0, cc="NZ"); a.ld(0x58, 0); a.label(p0)                  # < 0: 0
    a.movrr(0x57, 0x59); a.movrr(0x57, 0x27); a.sb(0x57, 97); a.jmp(p1, cc="C"); a.ld(0x59, 96); a.label(p1)


def emit_tog(a):
    """TOG: per piece of the list at I2 up to low byte $56: toggles at the rows of U and LO, column by column."""
    a.label("TOG")
    a.label("TG_lp")
    a.movrr(0x57, 0x3A); a.movrr0(0x1C, 0x56); a.subrr(0x57, 0x1C); a.jmp("TG_go", cc="NZ"); a.rtn()
    a.label("TG_go")
    a.ldm(0x50, 0x55, ireg=2, bank1=True)
    b1(a, XC, 0x50)
    b1(a, 0x6E, 0x52); b1(a, 0x6F, 0x53); a.cal("VAL"); mov24(a, 0x10, 0x00); mov24(a, 0x14, 0x04)
    b1(a, 0x6E, 0x54); b1(a, 0x6F, 0x55); a.cal("VAL"); mov24(a, 0x18, 0x00); mov24(a, 0x20, 0x04)
    ld24(a, 0x28, 127)
    a.label("TG_c")
    a.movrr0(ZN.XR, XC)
    for v, st in ((0x10, 0x14), (0x18, 0x20)):
        mov24(a, 0x24, v); add24(a, 0x24, 0x28); a.movrr(0x57, 0x25); a.sb(0x57, 0xC0); a.movrr0(0x07, 0x57)
        a.cal("TOGL"); add24(a, v, st)
    a.sb(XC, 0xFF); b1(a, 0x57, XC); a.movrr0(0x1C, 0x51); a.subrr(0x57, 0x1C); a.jmp("TG_c", cc="NZ")
    a.jmp("TG_lp")


DBG = {}


def emit_frame(a):
    """The camera zone's tree: windows, faces (toggles), creases (segments), corner lines (spans)."""
    a.ld(0x6E, CRS & 0xFF); a.ld(0x6F, CRS >> 8); st_ptr(a, 0x6E, CRN)
    a.ld(0x6E, SPANS & 0xFF); a.ld(0x6F, SPANS >> 8); st_ptr(a, 0x6E, SPN)
    emit_zone(a)
    if DBG.get("nodes"): a.ld(0x57, DBG["nodes"]); ZN.stv8(a, 0x57, 0x52FF)
    if DBG.get("log"): a.ld(0x6E, 0x00); a.ld(0x6F, 0x5F); st_ptr(a, 0x6E, 0x52FA)
    if DBG.get("sides"): a.ld(0x57, DBG["sides"]); ZN.stv8(a, 0x57, 0x52FE)
    a.label("FR_nd")
    if DBG.get("nodes"):
        ZN.ldv8(a, 0x57, 0x52FF); a.sb(0x57, 1); ZN.stv8(a, 0x57, 0x52FF); a.jmp("B", cc="NZ", neg=True)
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); st_ptr(a, 0x60, 0x52FC)              # node start
    a.ldm(NDEP, NCNT, ireg=1, bank1=True)
    b1(a, 0x57, NDEP); a.xr(0x57, 0xFF); a.jmp("FR_done", cc="NZ", neg=True)
    # the parent's window: $50 lo, $51 hi, $52 end
    root, have = L("rt"), L("hw")
    a.an(NDEP, 0xFF); a.jmp(root, cc="NZ", neg=True)
    b1(a, 0x57, NDEP); a.sb(0x57, 1); b1(a, 0x58, 0x57); a.addrr(0x57, 0x1D) if False else None
    a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.addrr(0x57, 0x1C)              # 3 (d - 1)
    a.sb(0x57, (-(WINP & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, WINP >> 8)
    a.ldm(0x50, 0x52, ireg=0, bank1=True); a.jmp(have)
    a.label(root); a.ld(0x50, ROOTW & 0xFF); a.ld(0x51, ROOTW >> 8); a.ld(0x52, (ROOTW + 6) & 0xFF)
    a.label(have)
    zero, keep = L("z"), L("kp")
    a.an(NDEP, 0xFF); a.jmp(keep, cc="NZ", neg=True)
    # the opening: the camera in it passes the window through
    b1(a, GID, NGOP); b1(a, 0x6E, 0x50); b1(a, 0x6F, 0x51); b1(a, 0x6D, 0x52)
    a.ldw(0, 0x52A8); a.stm(0x6D, 0x6F, ireg=0, bank1=True) if False else None
    ld_win = 0x52F6
    a.ldw(0, ld_win - 1); a.stm(0x6D, 0x6F, ireg=0, bank1=True)                 # (parent: end, lo, hi)
    b1(a, 0x57, GID); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.sb(0x57, (-(SIDEPT & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, SIDEPT >> 8); a.ldm(0x48, 0x49, ireg=0, bank1=True)
    set_ireg(a, 0, 0x48, 0x49); a.ldm(0x40, 0x47, ireg=0, bank1=True)          # ax, pos, corners, a0, a1
    # d = 2 p - 512 pos (p = px or pz), along = the other
    pz_, dn_ = L("pz"), L("pd")
    a.an(0x40, 0xFF); a.jmp(pz_, cc="NZ")
    mov16(a, 0x10, PX); mov16(a, 0x12, PZ); a.jmp(dn_)
    a.label(pz_); mov16(a, 0x10, PZ); mov16(a, 0x12, PX)
    a.label(dn_)
    add16(a, 0x10, 0x10); a.movrr0(0x14, 0x41); a.ld0(0x15, 0)
    a.movrr(0x57, 0x14); a.movrr0(0x15, 0x57); a.ld0(0x14, 0); add16(a, 0x14, 0x14)          # 512 pos
    sub16(a, 0x10, 0x14)
    notin = L("ni")
    test8(a, 0x11, 0x80); ng = L("ng"); a.jmp(ng, cc="NZ", neg=True); neg16(a, 0x10)
    a.label(ng); a.movrr(0x57, 0x11); a.an(0x57, 0xFF); a.jmp(notin, cc="NZ")
    a.movrr(0x57, 0x10); a.sb(0x57, M.NEAR); a.jmp(notin, cc="C", neg=True)                 # |d| < NEAR
    a.ldw(0, ld_win - 1) if False else None
    ld_ptr(a, 0x6E, SIDEPT) if False else None
    # 256 a0 <= along <= 256 a1: along's high byte vs a0, a1 (along = 256 a1 exactly is in)
    b1(a, 0x57, 0x46); a.movrr0(0x1C, 0x57); a.movrr(0x57, 0x13); a.subrr(0x57, 0x1C); a.jmp(notin, cc="C")
    b1(a, 0x57, 0x47); a.movrr0(0x1C, 0x57); a.movrr(0x58, 0x13); a.subrr(0x58, 0x1C)
    inn = L("in"); a.jmp(inn, cc="C")                                              # hi < a1
    a.jmp(notin, cc="NZ"); test8(a, 0x12); a.jmp(notin, cc="NZ")                    # hi == a1, lo == 0
    a.label(inn)
    ld_ptr(a, 0x6E, ld_win + 1); a.ldw(0, ld_win); a.ldm(0x52, 0x52, ireg=0, bank1=True) if False else None
    a.ldw(0, ld_win); a.ldm(0x52, 0x54, ireg=0, bank1=True)
    b1(a, 0x50, 0x53); b1(a, 0x51, 0x54); a.jmp(keep)
    a.label(notin)
    a.cal("SPROJ")
    b1(a, 0x57, 0x5F); a.xr(0x57, 0xFF); a.jmp("FR_skip", cc="NZ", neg=True)
    a.movrr0(0x26, 0x5E); a.movrr0(0x27, 0x5F); ZN.stv(a, 0x26, CURS)
    # the opening's slots: record + 9 + nh
    ld_slot(a); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14)
    a.movrr(0x60, 0x26); a.movrr(0x61, 0x27); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 8)
    a.movrr(0x57, 0x26); a.movrr0(0x1C, 0x57); a.movrr(0x57, 0x28); a.addrr(0x57, 0x1C) if False else None
    a.movrr(0x57, 0x26); a.addrr(0x57, 0x28); a.movrr0(0x38, 0x57)                # (within a page)
    a.ld_io(0x29, 0, 9); a.ld_io(0x2A, 0, 10)                                     # lo slot, hi slot
    a.movrr(0x66, 0x2A); a.cal("MKLINE"); st_ptr(a, 0x6E, CT_)
    ld_slot(a); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14); a.movrr(0x60, 0x26); a.movrr(0x61, 0x27)
    set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 8); a.movrr(0x57, 0x26); a.addrr(0x57, 0x28); a.movrr0(0x38, 0x57)
    a.ld_io(0x29, 0, 9); a.movrr(0x66, 0x29); a.cal("MKLINE"); st_ptr(a, 0x6E, CBL)
    cols_of_slot(a, True)
    # into depth d's block
    b1(a, 0x57, NDEP); a.shl(0x57, 7); b1(a, 0x5A, 0x57)
    b1(a, 0x57, NDEP); a.shl(0x57, 7) if False else None
    b1(a, 0x57, NDEP); a.movrr0(0x1C, 0x57); a.ld(0x5B, 0); a.shr(0x5B, 0) if False else None
    # (WINB + 128 d: lo = 128 (d & 1), hi = (WINB >> 8) + (d >> 1))
    b1(a, 0x5B, NDEP); a.shr(0x5B, 1); a.sb(0x5B, (-(WINB >> 8)) & 0xFF)
    ld_ptr(a, 0x6E, ld_win + 1)
    set_ireg(a, 2, 0x6E, 0x6F); a.ldw(0, ld_win); a.ldm(0x56, 0x56, ireg=0, bank1=True)
    b1(a, 0x6E, 0x5A); b1(a, 0x6F, 0x5B); st_ptr(a, 0x6E, EOUT)
    a.cal("CLIP")
    b1(a, 0x57, NDEP); a.shl(0x57, 7); b1(a, 0x50, 0x57)
    b1(a, 0x51, NDEP); a.shr(0x51, 1); a.sb(0x51, (-(WINB >> 8)) & 0xFF)
    ld_ptr(a, 0x6E, EOUT); b1(a, 0x52, 0x6E)
    b1(a, 0x57, 0x52); a.movrr0(0x1C, 0x50); a.subrr(0x57, 0x1C); a.jmp("FR_skip", cc="NZ", neg=True)   # empty
    a.label(keep); a.label("FR_keep")
    if DBG.get("log"):
        ld_ptr(a, 0x60, 0x52FA); set_ireg(a, 0, 0x60, 0x61)
        for k, r in enumerate((NDEP, 0x50, 0x51, 0x52)): a.movrr0(0x1D, r); a.st_io(0x1D, 0, k)
        a.sb(0x60, 0xFC); st_ptr(a, 0x60, 0x52FA)
    # WINP[d] = ($50, $51, $52)
    b1(a, 0x57, NDEP); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.addrr(0x57, 0x1C)
    a.sb(0x57, (-((WINP - 1) & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, WINP >> 8)
    a.stm(0x50, 0x52, ireg=0, bank1=True)
    # the sides
    a.label("FR_sd")
    a.an(NCNT, 0xFF); a.jmp("FR_nd", cc="NZ", neg=True)
    a.ldm(GID, GID, ireg=1, bank1=True); a.sb(NCNT, 1)
    if DBG.get("sides"):
        ZN.ldv8(a, 0x57, 0x52FE); a.sb(0x57, 1); ZN.stv8(a, 0x57, 0x52FE); a.jmp("B", cc="NZ", neg=True)
    a.cal("SPROJ")
    b1(a, 0x57, 0x5F); a.xr(0x57, 0xFF); a.jmp("FR_sd", cc="NZ", neg=True)
    a.movrr0(0x26, 0x5E); a.movrr0(0x27, 0x5F); ZN.stv(a, 0x26, CURS)
    if not DBG.get("noside"): a.cal("SIDE")
    a.jmp("FR_sd")
    a.label("FR_skip")                                                             # I1 = node start + skip
    ld_ptr(a, 0x60, 0x52FC); b1(a, 0x57, 0x60); a.movrr0(0x1C, NSKIP); a.addrr(0x57, 0x1C); a.movrr0(0x39, 0x57)
    nc = L("sk"); a.jmp(nc, cc="C", neg=True); a.sb(0x61, 0xFF)
    a.label(nc); b1(a, 0x79, 0x61); a.jmp("FR_nd")
    a.label("FR_done")


def win_of_depth(a):
    """I2, $56 = the current node's window (WINP[NDEP])."""
    b1(a, 0x57, NDEP); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); a.addrr(0x57, 0x1C)
    a.sb(0x57, (-(WINP & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, WINP >> 8)
    a.ldm(0x50, 0x52, ireg=0, bank1=True); set_ireg(a, 2, 0x50, 0x51); b1(a, 0x56, 0x52)


def emit_side(a):
    """SIDE: the current side's faces, creases and corner lines in the current window."""
    a.label("SIDE")
    ld_slot(a); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14)
    a.movrr(0x57, 0x26); a.ld_io(0x28, 0, 8) if False else None
    a.movrr(0x60, 0x26); a.movrr(0x61, 0x27); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 8)
    a.movrr(0x57, 0x26); a.addrr(0x57, 0x28); a.sb(0x57, 0xF5)                     # + 11 + nh: the faces' count
    a.movrr(0x60, 0x57) if False else None
    b1(a, 0x60, 0x57); b1(a, 0x61, 0x61); st_ptr(a, 0x60, CURP)                   # (a header stays in its page)
    rd(a, 0x67); b1(a, 0x57, 0x67); a.movrr0(0x1D, 0x57); ldv8 = ZN.stv8
    ZN.stv8(a, 0x67, FCNT)
    # faces
    fl = L("fa"); a.label(fl)
    ZN.ldv8(a, 0x67, FCNT); a.an(0x67, 0xFF); a.jmp(fl + "d", cc="NZ", neg=True); a.sb(0x67, 1); ZN.stv8(a, 0x67, FCNT)
    rd(a, 0x66); a.cal("MKLINE"); st_ptr(a, 0x6E, CBL)
    rd(a, 0x66); a.cal("MKLINE"); st_ptr(a, 0x6E, CT_)
    cols_of_slot(a, False)
    win_of_depth(a); a.ld(0x6E, FACEL & 0xFF); a.ld(0x6F, FACEL >> 8); st_ptr(a, 0x6E, EOUT); a.cal("CLIP")
    ld_ptr(a, 0x6E, EOUT); b1(a, 0x56, 0x6E); a.ldw(2, FACEL); a.cal("TOG")
    a.jmp(fl)
    a.label(fl + "d")
    # creases
    rd(a, 0x67); ZN.stv8(a, 0x67, FCNT)
    cl = L("cr"); a.label(cl)
    ZN.ldv8(a, 0x67, FCNT); a.an(0x67, 0xFF); a.jmp(cl + "d", cc="NZ", neg=True); a.sb(0x67, 1); ZN.stv8(a, 0x67, FCNT)
    rd(a, 0x66); rd(a, 0x65)                                                         # slot, condition
    # the condition: LDH flags of the height (record + 9 + slot)
    ok = L("ok")
    a.an(0x65, 0xFF); a.jmp(ok, cc="NZ", neg=True)
    ld_slot(a); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14); a.movrr(0x60, 0x26); a.movrr(0x61, 0x27)
    a.movrr0(0x1C, 0x66); a.addrr(0x60, 0x1C); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 9)
    a.movrr(0x57, 0x28); a.shl(0x57, 2); a.sb(0x57, (-(ZN.LDH & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57)
    a.ld(0x78, ZN.LDH >> 8); a.ld_io(0x2A, 0, 2); a.ld_io(0x2B, 0, 3)               # eye below h, eye at h
    c2 = L("c2"); a.bit_i(0x65, 1); a.jmp(c2, cc="NZ")
    test8(a, 0x2A); a.jmp(ok, cc="NZ"); test8(a, 0x2B); a.jmp(ok, cc="NZ"); a.jmp(cl)  # h >= eye
    a.label(c2); test8(a, 0x2A); a.jmp(ok, cc="NZ", neg=True); a.jmp(cl)               # h <= eye
    a.label(ok)
    a.cal("MKLINE"); st_ptr(a, 0x6E, LPOLY)
    ld16(a, 0x26, 0); a.movrr(0x6E, 0x26); a.movrr(0x6F, 0x27); st_ptr(a, 0x6E, CT_); st_ptr(a, 0x6E, CBL)
    cols_of_slot(a, False)
    win_of_depth(a); a.ld(0x6E, FACEL & 0xFF); a.ld(0x6F, FACEL >> 8); st_ptr(a, 0x6E, EOUT); a.cal("CLIP")
    ld_ptr(a, 0x6E, EOUT); b1(a, 0x56, 0x6E); a.ldw(2, FACEL)
    pl = L("pl"); a.label(pl)
    a.movrr(0x57, 0x3A); a.movrr0(0x1C, 0x56); a.subrr(0x57, 0x1C); a.jmp(cl, cc="NZ", neg=True)
    a.ldm(0x50, 0x55, ireg=2, bank1=True)
    a.ldw(0, 0x52DE); b1(a, 0x5C, 0x56); a.movrr(0x5D, 0x3A); a.movrr0(0x1D, 0x5C); a.st_io(0x1D, 0, 0); a.movrr0(0x1D, 0x5D); a.st_io(0x1D, 0, 1)
    b1(a, 0x6E, 0x52); b1(a, 0x6F, 0x53); st_ptr(a, 0x6E, CRU)
    b1(a, 0x6E, 0x54); b1(a, 0x6F, 0x55); st_ptr(a, 0x6E, LOSAV)
    ZN.stv8(a, 0x50, CRX); ZN.stv8(a, 0x51, CRE)
    sbl = L("cb"); a.label(sbl)
    ZN.ldv8(a, 0x5A, CRX); ld_ptr(a, 0x6E, LPOLY); a.cal("SEGAT"); st_ptr(a, 0x6E, LSAV)
    ZN.ldv8(a, CB_, CRE); b1min_(a, CB_, 0x5B); ZN.ldv8(a, CA_, CRX); ZN.stv8(a, CB_, CRX)
    # L1: the segment, one lower (y0 + 1)
    ld_ptr(a, 0x6E, LSAV); set_ireg(a, 0, 0x6E, 0x6F); a.ldm(0x08, 0x0E, ireg=0, bank1=False)
    ld24(a, 0x18, 1); add24(a, 0x09, 0x18)
    a.ldw(0, L1REC)
    for k in range(7): a.st_io(0x08 + k, 0, k)
    # step 1: [s, e) where U < L + 1
    cp_ptr(a, ET1, CRU)
    a.ld(0x6E, L1REC & 0xFF); a.ld(0x6F, L1REC >> 8); st_ptr(a, 0x6E, EB1)
    a.ld(0x6F, 0); st_ptr(a, 0x6E, ET2); st_ptr(a, 0x6E, EB2)
    a.ld(0x6E, CRL1 & 0xFF); a.ld(0x6F, CRL1 >> 8); st_ptr(a, 0x6E, EOUT)
    a.cal("INSIDE")
    ld_ptr(a, 0x6E, EOUT); a.ld(0x57, CRL1 & 0xFF); a.movrr0(0x1C, 0x6E); a.subrr(0x57, 0x1C)
    nx = L("nx"); a.jmp(nx, cc="NZ", neg=True)
    # step 2: within it, L < LO
    a.ldw(0, CRL1); a.ldm(CA_, CB_, ireg=0, bank1=True)
    cp_ptr(a, ET1, LSAV); cp_ptr(a, EB1, LOSAV)
    a.ld(0x6E, CRL2 & 0xFF); a.ld(0x6F, CRL2 >> 8); st_ptr(a, 0x6E, EOUT)
    a.cal("INSIDE")
    ld_ptr(a, 0x6E, EOUT); a.ld(0x57, CRL2 & 0xFF); a.movrr0(0x1C, 0x6E); a.subrr(0x57, 0x1C)
    a.jmp(nx, cc="NZ", neg=True)
    a.ldw(0, CRL2); a.ldm(0x5A, 0x5B, ireg=0, bank1=True)
    ld_ptr(a, 0x62, LSAV); ld_ptr(a, 0x60, CRN); set_ireg(a, 0, 0x60, 0x61)
    for k, r in enumerate((0x62, 0x63, 0x5A, 0x5B)): a.movrr0(0x1D, r); a.st_io(0x1D, 0, k)
    a.sb(0x60, 0xFC); st_ptr(a, 0x60, CRN)
    a.label(nx)
    ZN.ldv8(a, 0x57, CRX); ZN.ldv8(a, 0x58, CRE); a.movrr0(0x1C, 0x58); a.subrr(0x57, 0x1C); a.jmp(sbl, cc="C")
    a.ldw(0, 0x52DE); a.ldm(0x56, 0x57, ireg=0, bank1=True); a.movrr0(0x3A, 0x57)  # (the clip list position)
    a.ld(0x7A, FACEL >> 8)
    a.jmp(pl)
    a.label(cl + "d")
    # corner lines: per true end, the window piece holding its column
    for k in (0, 1):
        a.ld(0x57, k); ZN.stv8(a, 0x57, KEND); a.cal("CORN")
    a.rtn()


def slot_k(a, mul):
    """I0 = the current slot + mul k (k at KEND)."""
    ZN.ldv(a, 0x26, CURS); ZN.ldv(a, 0x28, KEND, 1); a.ld0(0x29, 0)
    if mul == 2: add16(a, 0x28, 0x28)
    add16(a, 0x28, 0x26)
    a.movrr(0x57, 0x28); a.movrr0(0x38, 0x57); a.movrr(0x57, 0x29); a.movrr0(0x1D, 0x57); a.movrr(0x78, 0x1D)


def emit_corner_lines(a):
    """CORN: the corner line at end k (KEND) of the current side, if a true end on screen in the window."""
    a.label("CORN")
    no = L("cn")
    slot_k(a, 1); a.ld_io(0x26, 0, 2); test8(a, 0x26); a.jmp(no + "r", cc="NZ"); a.rtn()
    a.label(no + "r")
    slot_k(a, 2); a.ld_io(0x26, 0, 4); a.ld_io(0x27, 0, 5)                            # X
    test8(a, 0x27, 0x80); a.jmp(no + "x", cc="NZ", neg=True); a.rtn()               # X < 0
    a.label(no + "x")
    a.movrr(0x44, 0x26); a.movrr(0x45, 0x27); a.shr16(0x44, 0x45, 4)
    b1(a, 0x57, 0x45); a.an(0x57, 0xFF); a.jmp(no + "h", cc="NZ", neg=True); a.rtn()
    a.label(no + "h"); b1(a, XC, 0x44); b1(a, 0x57, XC); a.sb(0x57, 96); a.jmp(no + "w", cc="C"); a.rtn()
    a.label(no + "w")
    win_of_depth(a)
    fp = L("fp"); a.label(fp)
    a.movrr(0x57, 0x3A); a.movrr0(0x1C, 0x56); a.subrr(0x57, 0x1C); a.jmp(fp + "g", cc="NZ"); a.rtn()
    a.label(fp + "g"); a.ldm(0x50, 0x55, ireg=2, bank1=True)
    b1(a, 0x57, XC); a.movrr0(0x1C, 0x50); a.subrr(0x57, 0x1C); a.jmp(fp, cc="C")
    b1(a, 0x57, XC); a.movrr0(0x1C, 0x51); a.subrr(0x57, 0x1C); a.jmp(fp, cc="C", neg=True)
    b1(a, 0x6E, 0x52); b1(a, 0x6F, 0x53); a.cal("VAL"); ZN.stv(a, 0x00, CT0, 3)      # U
    b1(a, 0x6E, 0x54); b1(a, 0x6F, 0x55); a.cal("VAL"); ZN.stv(a, 0x00, CT0 + 3, 3)      # LW
    # its spans: record -> ends[k ^ swapped]
    ld_slot(a); a.ld_io(0x26, 0, 12); a.movrr(0x66, 0x26)
    a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14); a.movrr(0x60, 0x26); a.movrr(0x61, 0x27)
    set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 8)
    a.movrr(0x57, 0x26); a.addrr(0x57, 0x28); a.sb(0x57, 0xF5); b1(a, 0x60, 0x57); st_ptr(a, 0x60, CURP)
    def skip_pairs():
        rd(a, 0x67); b1(a, 0x57, 0x67); a.movrr0(0x1C, 0x57); a.addrr(0x57, 0x1C); b1(a, 0x58, 0x57)
        ld_ptr(a, 0x60, CURP); b1add(a, 0x60, 0x58); st_ptr(a, 0x60, CURP)
    skip_pairs(); skip_pairs()                                                       # faces, creases
    e0 = L("e0")
    ZN.ldv8(a, 0x57, KEND); a.movrr0(0x1C, 0x66); a.xorrr(0x57, 0x1C); a.jmp(e0, cc="NZ", neg=True)
    skip_pairs()
    a.label(e0)
    rd(a, 0x67); ZN.stv8(a, 0x67, FCNT)
    sp = L("sp"); a.label(sp)
    ZN.ldv8(a, 0x67, FCNT); a.an(0x67, 0xFF); a.jmp(sp + "d", cc="NZ", neg=True); a.sb(0x67, 1); ZN.stv8(a, 0x67, FCNT)
    rd(a, 0x64); rd(a, 0x65)                                                          # top slot, bottom slot
    a.cal("CNY"); ZN.stv(a, ZN.YW, CT0 + 6, 3)
    b1(a, 0x64, 0x65); a.cal("CNY"); ZN.stv(a, ZN.YW, CT0 + 9, 3)
    ZN.ldv(a, 0x10, CT0, 3); ZN.ldv(a, 0x14, CT0 + 3, 3); ZN.ldv(a, 0x18, CT0 + 6, 3); ZN.ldv(a, 0x20, CT0 + 9, 3)
    m1, m2 = L("m1"), L("m2")
    mov24(a, 0x24, 0x18); sub24(a, 0x24, 0x10); jneg24(a, 0x24, m1); mov24(a, 0x10, 0x18)
    a.label(m1)
    mov24(a, 0x24, 0x20); sub24(a, 0x24, 0x14); jneg24(a, 0x24, m2 + "y"); a.jmp(m2)
    a.label(m2 + "y"); mov24(a, 0x14, 0x20)
    a.label(m2)
    mov24(a, 0x24, 0x14); sub24(a, 0x24, 0x10); jpos24(a, 0x24, sp + "y"); a.jmp(sp)
    a.label(sp + "y")
    ld24(a, 0x28, 127); add24(a, 0x10, 0x28); add24(a, 0x14, 0x28)
    a.cal("CNR"); b1(a, 0x5D, 0x5C); mov24(a, 0x10, 0x14); a.cal("CNR")
    ld_ptr(a, 0x60, SPN); set_ireg(a, 0, 0x60, 0x61)
    for kk, r in enumerate((XC, 0x5D, 0x5C)): a.movrr0(0x1D, r); a.st_io(0x1D, 0, kk)
    a.sb(0x60, 0xFD); st_ptr(a, 0x60, SPN)
    a.jmp(sp)
    a.label(sp + "d"); a.rtn()
    # CNY: YW = Y of the height in slot $64 at end k
    a.label("CNY")
    ld_slot(a); a.ld_io(0x26, 0, 13); a.ld_io(0x27, 0, 14); a.movrr(0x60, 0x26); a.movrr(0x61, 0x27)
    a.movrr0(0x1C, 0x64); a.addrr(0x60, 0x1C); set_ireg(a, 0, 0x60, 0x61); a.ld_io(0x28, 0, 9)
    a.movrr(0x57, 0x28); a.shl(0x57, 2); b1(a, 0x5D, 0x57)
    slot_k(a, 2); a.ld_io(ZN.LZC, 0, 8); a.ld_io(ZN.LZC + 1, 0, 9)
    a.cal("YAT"); a.rtn()
    # CNR: $5C = clamp(bank-0 24-bit $10 >> 8, 0, 64)
    a.label("CNR")
    z, big = L("r0"), L("rb")
    jneg24(a, 0x10, z); test8(a, 0x12); a.jmp(big, cc="NZ")
    a.movrr(0x57, 0x11); a.sb(0x57, 64); a.jmp(big, cc="C", neg=True)
    a.movrr(0x5C, 0x11); a.rtn()
    a.label(z); a.ld(0x5C, 0); a.rtn()
    a.label(big); a.ld(0x5C, 64); a.rtn()


def emit_finish(a):
    """The fill, the crease segments, the corner spans, the LCD (zonenative.py's, its crease list replaced)."""
    a.ldw(1, ZN.PFX0); a.ldw(2, ZN.PFX1); a.ld(0x5F, 0)
    a.label("FP")
    a.movrr0(0x38, 0x5F)
    for c in (0, 1):
        for b in range(c, 8):
            a.label(f"FP{b}{c}")
            a.ld(0x78, ZN.BM + b); a.ld_io(0x07, 0, 0); a.ld_ro(0x56, 0x07, ireg=1 + c)
            a.movrr0(0x07, 0x56); a.st_io(0x07, 0, 0)
            if b < 7:
                a.bit_i(0x56, 0x10); a.jmp(f"FP{b + 1}1", cc="NZ")
                if c == 1: a.jmp(f"FP{b + 1}0")
            elif c == 0:
                a.jmp("FPn")
    a.label("FPn")
    a.sb(0x5F, 0xFF); a.movrr0(0x1D, 0x5F); a.movrr(0x57, 0x1D); a.xr(0x57, 96); a.jmp("FP", cc="NZ")
    # crease segments: per column, the pixel at row v >> 8 (if on screen)
    a.ldw(2, CRS)
    a.label("FC")
    ld_ptr(a, 0x60, CRN); a.movrr(0x57, 0x3A); a.movrr0(0x1C, 0x60); a.subrr(0x57, 0x1C); a.jmp("FC_done", cc="NZ", neg=True)
    a.ldm(0x6E, 0x6F, ireg=2, bank1=True); a.ldm(XC, XC, ireg=2, bank1=True); a.ldm(0x65, 0x65, ireg=2, bank1=True)
    a.cal("VAL"); mov24(a, 0x10, 0x00); mov24(a, 0x14, 0x04)
    a.label("FCc")
    nd = L("nd"); jneg24(a, 0x10, nd); test8(a, 0x12); a.jmp(nd, cc="NZ")
    a.movrr(0x57, 0x11); a.sb(0x57, 64); a.jmp(nd, cc="C", neg=True)
    a.movrr(0x57, 0x11); a.movrr0(0x07, 0x57)
    a.ldw(0, ZN.ROWBIT); a.ld_ro(0x5E, 0x07); a.ldw(0, ZN.ROWPG); a.ld_ro(0x78, 0x07); a.movrr0(0x38, XC)
    a.ld_io(0x1C, 0, 0); a.orrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
    a.label(nd)
    add24(a, 0x10, 0x14); a.sb(XC, 0xFF); b1(a, 0x57, XC); a.movrr0(0x1C, 0x65); a.subrr(0x57, 0x1C); a.jmp("FCc", cc="NZ")
    a.jmp("FC")
    a.label("FC_done")
    # corner spans
    a.ldw(2, SPANS)
    a.label("FS")
    ld_ptr(a, 0x60, SPN); a.movrr(0x57, 0x3A); a.movrr0(0x1C, 0x60); a.subrr(0x57, 0x1C); a.jmp("FS_done", cc="NZ", neg=True)
    a.ldm(0x62, 0x64, ireg=2, bank1=True)
    a.label("FSr"); a.movrr0(0x1D, 0x63); a.movrr(0x57, 0x1D); a.movrr0(0x1C, 0x64); a.subrr(0x57, 0x1C)
    a.jmp("FS", cc="C", neg=True)
    a.movrr0(0x07, 0x63); a.ldw(0, ZN.ROWBIT); a.ld_ro(0x5E, 0x07); a.ldw(0, ZN.ROWPG); a.ld_ro(0x78, 0x07); a.movrr0(0x38, 0x62)
    a.ld_io(0x1C, 0, 0); a.orrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)
    a.sb(0x63, 0xFF); a.jmp("FSr")
    a.label("FS_done")
    import drawkernel as DK
    for b in range(8):
        if b % 4 == 0: DK.gfx_cmd(a, b // 4)
        a.ldw(1, (ZN.BM + b) << 8); a.ld(0x47, 4)
        g = L("lc"); a.label(g)
        for _ in range(3): a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.stlem(0x48, 0x4F, ZN.DAT)
        a.sb(0x47, 1); a.jmp(g, cc="NZ")


def frame_start2(a):
    emit_frame_start(a)
    a.ldm_fill(0x48, 0x4F, 0)
    for b in range(8):
        a.ldw(2, ((ZN.BM + b) << 8) - 1)
        for _ in range(12): a.stm(0x48, 0x4F, ireg=2)


def build_frame(poses, name="rom-zonepolybyte"):
    data = build_data() + root_bytes()
    a = Asm(CODE); a.pst("IE", 0); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, ZN.CMD)
    a.label("A")
    a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    ZN.emit_setup(a); frame_start2(a); emit_frame(a); emit_finish(a)
    a.label("B"); a.jmp("B")
    emit_clip_subs(a); emit_clip(a); emit_tog(a); emit_corner_lines(a); emit_mkline(a)
    b = Asm(CODE2); emit_proj(b); emit_subs(b)
    c = Asm(CODE3); emit_side(c); ZN.emit_m3_subs(c)
    d = Asm(CODE4); emit_sdiv(d); emit_segat(d)
    for x in (a, b, c, d):
        for y in (a, b, c, d): x.labels.update(y.labels)
    code, code2, code3, code4 = a.assemble(), b.assemble(), c.assemble(), d.assemble()
    assert CODE4 + len(code4) <= 0x8C00, hex(CODE4 + len(code4))
    assert CODE3 + len(code3) <= 0xBA00, hex(CODE3 + len(code3))
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert CODE2 + len(code2) <= 0xB120, hex(CODE2 + len(code2))
    dst = ZN.make_rom([(CODE, code), (CODE2, code2), (CODE3, code3), (CODE4, code4), (POSE, ZN.pose_bytes(poses))] + ZN.rom_tables(a.labels) + data, name)
    return dst, a.labels, len(code) + len(code2) + len(code3)


def test_frames(ts):
    import numpy as np
    from PIL import Image
    ok = True
    for t in ts:
        pose = M.pose(t)
        dst, labels, n = build_frame([pose])
        shot = "/tmp/claude-0/zp.pgm"
        cyc, _ = N.run(dst, labels, shot=shot)
        img = np.array(Image.open(shot).convert("L"))
        if img.shape != (64, 96): img = np.array(Image.fromarray(img).resize((96, 64), Image.NEAREST))
        got = img < 128
        want = F.render(*pose)
        d = int((got != want).sum()); ok &= d == 0
        print(f"pose {pose}: {cyc} cycles, {d} pixels differ")
        Image.fromarray(np.hstack([np.where(got, 30, 215), np.full((64, 2), 255), np.where(want, 30, 215)]).astype(np.uint8)).resize((194 * 4, 256), Image.NEAREST).save(f"/tmp/claude-0/zp_{t:.2f}.png")
    print("frames exact:", ok, "; code", n, "bytes")


if __name__ == "__main__" and sys.argv[1:2] == ["walk"]:
    test_walk([0.0, 0.3, 0.37, 0.5, 0.52, 0.85])
if __name__ == "__main__" and sys.argv[1:2] == ["frame"]:
    test_frames([0.0, 0.3, 0.37, 0.5, 0.52, 0.85])
