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
    a.ld(0x78, SIDXL >> 8); a.ldm(0x5E, 0x5E, ireg=0, bank1=True); a.rtn()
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
    a.ld0(0x1D, 0); a.st_io(0x1D, 0, 15)
    ZN.addi16(a, 0x04, SLOT); ZN.stv(a, 0x04, NXT); a.rtn()
    a.label("PJ_none")
    a.movrr0(0x38, GID); a.ld(0x78, SIDXH >> 8); a.ld0(0x1D, 0xFF); a.st_io(0x1D, 0, 0); a.ld(0x5F, 0xFF); a.rtn()


def emit_walk_all(a):
    """Stage 1: every node of the tree, its opening and its sides projected."""
    emit_zone(a)
    a.label("ND")
    a.ldm(NDEP, NCNT, ireg=1, bank1=True)
    b1(a, 0x57, NDEP); a.xr(0x57, 0xFF); a.jmp("ND_done", cc="NZ", neg=True)
    a.an(NDEP, 0xFF); sk = L("op"); a.jmp(sk, cc="NZ", neg=True)
    b1(a, GID, NGOP); a.cal("SPROJ")
    a.label(sk)
    lp, dn = L("sd"), L("se")
    a.label(lp); a.an(NCNT, 0xFF); a.jmp(dn, cc="NZ", neg=True)
    a.ldm(GID, GID, ireg=1, bank1=True); a.cal("SPROJ"); a.sb(NCNT, 1); a.jmp(lp)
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
        ZN.emit_setup(a); emit_frame_start(a); emit_walk_all(a)
        a.label("B"); a.jmp("B")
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
            if got != want:
                bad += 1
                if bad <= 3: print("  side", g, "\n   want", want, "\n   got ", got)
        ok &= bad == 0
        print(f"pose {pose}: {cyc} cycles, {len(gids)} sides, {bad} differ")
    print("walk exact:", ok)


if __name__ == "__main__" and sys.argv[1:2] == ["walk"]:
    test_walk([0.0, 0.3, 0.37, 0.5, 0.52, 0.85])
