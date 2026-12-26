#!/usr/bin/env python3
"""zonestep.py natively: the vertex stage.

VTX: vertex id (bank-1 $5F) -> its 16-byte record at VREC + 16 id:
    +0 c (2), +2 z (2), +4 clean, +5 X (2), +7 S (3), +10 A (3), +13 log z (2)
(c, z: the corner tables, as today; clean: z >= NEAR and |c| >> 2 <= z; then log z, X by PROJ, and
S = EXP24(L_S - lz), A = EXP24(LEA - lz), with LEA = LOG(eye) + L_A once a frame.)

    python3 examples/stellar/zonestepnative.py       # every vertex at the walk's poses against zonestep.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zonenative as ZN
from zonenative import N, Asm, L, ld16, mov16, add16, sub16, test8, M, neg16
from zonenative import PX, EYH
import zonepolynative as B
from zonepolynative import b1, set_ireg, CODE, CODE2, POSE, exp24, CA, ZA, LZA, TMP, TMP2, NUM
import zonescreenflat as F
import zonestep as S

EJ24 = 0x1480                                     # ROM: EXP24's endings (low bytes, one page)
VIJ = 0x1500                                      # ROM: per vertex id, 8 i and 8 j
VTI, VTJ, VST = 0x5000, 0x5100, 0x5200            # RAM: corner tables (30 x 8 bytes: c lane, z lane); their starts, steps
VREC = 0x5601                                     # RAM: 16 bytes a vertex (from $5601: the record - 1 is a page offset)
LEA = 0x2E                                        # bank 0: LOG(eye) + L_A for the frame (pair; addi16 uses $2E too, so set last)
LEA_R = 0x5A96                                    # RAM copy of it

VERTS = sorted({e for sp in F.SIDEP for e in sp[2:4]})


def vtables():
    assert len(VERTS) <= 128
    return [(VIJ, bytes(b for i, j in VERTS for b in (8 * i, 8 * j)))]


def emit_vsetup(a):
    """The corner tables, two lanes an entry: VTI[i] = (CX[i], ZX[i]), VTJ[j] = (CZ[j], ZZ[j]), each lane
    8 T + 2^24 (32-bit): a corner is one 8-byte add, c and z its lanes' bytes 1, 2 (= (T + T') >> 5, the
    bias and the lanes' carries above them)."""
    a.movrr(0x57, ZN.ANG + 1); a.an(0x57, 3); a.sb(0x57, (-(ZN.SINT >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)
    a.movrr(0x78, 0x1D); a.movrr(0x57, ZN.ANG); a.movrr0(0x38, 0x57)
    a.ldm(0x60, 0x60, ireg=0, bank1=True)                                # $60 = sn
    a.movrr(0x57, ZN.ANG + 1); a.sb(0x57, 0xFF); a.an(0x57, 3); a.sb(0x57, (-(ZN.SINT >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)
    a.movrr(0x78, 0x1D); a.movrr(0x57, ZN.ANG); a.movrr0(0x38, 0x57)
    a.ldm(0x61, 0x61, ireg=0, bank1=True)                                # $61 = cs
    a.ld(0x62, 0); a.movrr0(0x1D, 0x60); a.subrr(0x62, 0x1D)            # $62 = -sn
    def x8(r):
        for _ in range(3): a.biu(r); a.rou(r + 1); a.rou(r + 2); a.rou(r + 3)
    for off, p, k in ((0, PX, 0x61), (4, PX, 0x60), (8, ZN.PZ, 0x62), (12, ZN.PZ, 0x61)):
        mov16(a, ZN.T1, p); a.movrr0(ZN.KP, k); a.cal("MUL")             # -(p k)
        a.ld(0x53, 0); a.ld(0x5B, 0); sx = L("sx"); a.bit_i(0x52, 0x80); a.jmp(sx, cc="NZ"); a.ld(0x53, 0xFF)
        a.label(sx); x8(0x50); a.sb(0x53, 0xFF)                          # 8 T + 2^24
        a.ld(0x58, 0); b1(a, 0x59, k); a.ld(0x5A, 0); sk = L("sk"); a.bit_i(0x59, 0x80); a.jmp(sk, cc="NZ")
        a.ld(0x5A, 0xFF); a.ld(0x5B, 0xFF)
        a.label(sk); x8(0x58)                                            # 8 (256 k)
        a.ldw(2, VST + off - 1); a.stm(0x50, 0x53, ireg=2)
        a.ldw(2, VST + 16 + off - 1); a.stm(0x58, 0x5B, ireg=2)
    for t, o in ((VTI, 0), (VTJ, 8)):
        a.ldw(0, VST + o); a.ldm(0x48, 0x4F, ireg=0, bank1=True)
        a.ldw(0, VST + 16 + o); a.ldm(0x00, 0x07, ireg=0, bank1=False)
        a.ldw(2, t - 1); a.ld(0x5E, 30); lp = L("vt"); a.label(lp)
        a.stm(0x48, 0x4F, ireg=2); a.addm(0x48, 0x00, 4); a.addm(0x4C, 0x04, 4)
        a.sb(0x5E, 1); a.jmp(lp, cc="NZ")


def _e24_ends(a):
    """EXP24's 16 endings (i = 0..15; i 16..23 come here as i - 8 with $5D set: stored a byte up)."""
    for i in range(16):
        a.label(f"e24_i{i}")
        if i == 0: a.ld(0x58, 1); a.byu(0x59)
        elif i < 8:
            n = 8 - i
            if n >= 4: a.didm(0x59, 0x58); n -= 4
            for _ in range(n): a.rod(0x59); a.rod(0x58)
            a.byu(0x59)
        elif i > 8:
            n = i - 8
            if n >= 4: a.dium(0x58, 0x59); n -= 4
            for _ in range(n): a.biu(0x58); a.rou(0x59)
        if i < 8: a.movrr0(0x04, 0x58); a.ld0(0x05, 0); a.ld0(0x06, 0); a.rtn()
        else: a.jmp("e24_st")


def emit_exp24(a):
    """EXP24: bank-0 $02 frac, $03 int (signed) -> $04..$06 = 2^(L/256) (24-bit: zoneint.EXP24; 0 if L < 0).
    Clobbers $03."""
    a.label("EXP24")
    a.ld(0x5D, 0)
    test8(a, 0x03, 0x80); a.jmp("e24_z", cc="NZ")
    a.movrr(0x57, 0x03); a.sb(0x57, 24); a.jmp("e24_big", cc="C", neg=True)
    lo = L("el"); a.movrr(0x57, 0x03); a.sb(0x57, 16); a.jmp(lo, cc="C")
    a.ld(0x5D, 1); a.movrr(0x57, 0x03); a.sb(0x57, 8); a.movrr0(0x03, 0x57)
    a.label(lo)
    a.ldw(0, ZN.EXPM); a.ld_ro(0x58, 0x02); a.ld(0x59, 1)
    a.ldw(0, EJ24); a.ld_ro(0x5B, 0x03)
    a.movrr0(0x1E, 0x5B); pg = len(a.buf); a.ld(0x5C, 0); a.ijmp(0x1E, 0x5C)
    t = Asm(0); _e24_ends(t); t.label("e24_st"); t.assemble(); N.in_page(a, t.labels["e24_i15"] + 1)
    a.label("e24_run"); a.buf[pg + 2] = a.labels["e24_run"] >> 8
    _e24_ends(a)
    a.label("e24_st"); a.an(0x5D, 0xFF); hi = L("eh"); a.jmp(hi, cc="NZ")
    a.movrr0(0x04, 0x58); a.movrr0(0x05, 0x59); a.ld0(0x06, 0); a.rtn()
    a.label(hi); a.ld0(0x04, 0); a.movrr0(0x05, 0x58); a.movrr0(0x06, 0x59); a.rtn()
    a.label("e24_z"); a.ld0(0x04, 0); a.ld0(0x05, 0); a.ld0(0x06, 0); a.rtn()
    a.label("e24_big"); a.ld0(0x04, 0); a.ld0(0x05, 0xFF); a.ld0(0x06, 0xFF); a.rtn()


def e24_table(labels):
    adr = [labels[f"e24_i{i}"] for i in range(16)]
    assert len({x >> 8 for x in adr}) == 1
    return [(EJ24, bytes(x & 0xFF for x in adr))]


def emit_frame_vtx(a):
    """Once a frame: LEA_R = LOG(eye) + L_A."""
    mov16(a, 0x00, EYH); a.cal("LOG"); ZN.addi16(a, 0x02, S.L_A)
    a.movrr(0x57, 0x02); a.movrr0(0x1C, 0x57); a.movrr(0x57, 0x03); a.movrr0(0x1D, 0x57)
    a.ldw(0, LEA_R); a.st_io(0x1C, 0, 0); a.st_io(0x1D, 0, 1)


def emit_vtx(a):
    """VTX: vertex bank-1 $5F -> its record (see the top). Keeps $70..$77, I1."""
    a.label("VTX")
    b1(a, 0x57, 0x5F); a.shl(0x57, 1); a.movrr0(0x38, 0x57); a.ld(0x78, VIJ >> 8); a.ldm(0x5C, 0x5D, ireg=0, bank1=True)
    a.movrr0(0x38, 0x5C); a.ld(0x78, VTI >> 8); a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    a.movrr0(0x38, 0x5D); a.ld(0x78, VTJ >> 8); a.ldm(0x00, 0x07, ireg=0, bank1=False)
    a.addm(0x48, 0x00, 8)                                                        # c: $49, $4A; z: $4D, $4E
    # the record: I2 = its address - 1; c, z (I2 -> +3)
    b1(a, 0x60, 0x5F); a.shl(0x60, 4); b1(a, 0x61, 0x5F); a.shr(0x61, 4); a.sb(0x61, (-((VREC - 1) >> 8)) & 0xFF)
    set_ireg(a, 2, 0x60, 0x61); a.stm(0x49, 0x4A, ireg=2); a.stm(0x4D, 0x4E, ireg=2)
    def st(r, k): a.st_io(r, 2, k - 3)
    no = L("vn")
    a.bit_i(0x4E, 0x80); a.jmp(no, cc="NZ", neg=True)                           # z < 0
    a.movrr0(0x00, 0x4D); a.movrr(0x57, 0x4E); a.an(0x57, 0xFF); hz = L("vh"); a.jmp(hz, cc="NZ")
    a.movrr(0x57, 0x4D); a.sb(0x57, M.NEAR); a.jmp(no, cc="C")                   # z < NEAR
    a.label(hz)
    # |c| -> $44, $45; |c| >> 2 < z
    b1(a, 0x44, 0x49); b1(a, 0x45, 0x4A); ps = L("vp"); a.bit_i(0x4A, 0x80); a.jmp(ps, cc="NZ")
    a.movrr0(0x04, 0x49); a.movrr0(0x05, 0x4A); a.ld(0x44, 0); a.ld(0x45, 0); a.subm(0x44, 0x04, 2)
    a.label(ps)
    b1(a, 0x42, 0x44); b1(a, 0x43, 0x45)
    for _ in range(2): a.ld(0x47, 0); a.biu(0x47); a.rod(0x43); a.rod(0x42)
    a.movrr0(0x02, 0x4D); a.movrr0(0x03, 0x4E); a.subm(0x42, 0x02, 2); a.jmp(no, cc="C", neg=True)
    # log z; L_S - lz, LX - lz, LEA - lz
    a.movrr0(0x00, 0x4D); a.movrr0(0x01, 0x4E); a.cal("LOG"); st(0x02, 13); st(0x03, 14)
    a.ld(0x52, S.L_S & 0xFF); a.ld(0x53, S.L_S >> 8); a.subm(0x52, 0x02, 2)
    a.ld(0x62, M.LX & 0xFF); a.ld(0x63, M.LX >> 8); a.subm(0x62, 0x02, 2)
    a.ldw(0, LEA_R); a.ldm(0x6A, 0x6B, ireg=0, bank1=True); a.subm(0x6A, 0x02, 2)
    # X = X0 +- EXP(LOG |c| + LX - lz)
    a.movrr0(0x00, 0x44); a.movrr0(0x01, 0x45); a.ld(0x40, M.X0 & 0xFF); a.ld(0x41, M.X0 >> 8)
    z0, nz = L("vz"), L("vy")
    a.movrr(0x57, 0x44); a.an(0x57, 0xFF); a.jmp(nz, cc="NZ"); a.movrr(0x57, 0x45); a.an(0x57, 0xFF); a.jmp(z0, cc="NZ", neg=True)
    a.label(nz)
    a.cal("LOG"); a.addm(0x62, 0x02, 2); a.movrr0(0x02, 0x62); a.movrr0(0x03, 0x63); a.cal("EXP")
    ng = L("vx"); a.bit_i(0x4A, 0x80); a.jmp(ng, cc="NZ", neg=True); a.addm(0x40, 0x00, 2); a.jmp(z0)
    a.label(ng); a.subm(0x40, 0x00, 2)
    a.label(z0); a.movrr0(0x04, 0x40); a.movrr0(0x05, 0x41); st(0x04, 5); st(0x05, 6)
    # S, A
    a.movrr0(0x02, 0x52); a.movrr0(0x03, 0x53); a.cal("EXP24")
    for k in range(3): st(0x04 + k, 7 + k)
    a.movrr0(0x02, 0x6A); a.movrr0(0x03, 0x6B); a.cal("EXP24")
    for k in range(3): st(0x04 + k, 10 + k)
    a.ld0(0x1C, 1); st(0x1C, 4); a.rtn()
    a.label(no); a.ld0(0x1C, 0); st(0x1C, 4); a.rtn()


def build(pose, loop=True, name="rom-zonestepv"):
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    a.label("V0")
    emit_vsetup(a)
    a.label("V1")
    emit_frame_vtx(a)
    if loop:
        a.ld(0x70, 0); lp = L("lp"); a.label(lp)
        b1(a, 0x5F, 0x70); a.cal("VTX")
        a.sb(0x70, 0xFF); b1(a, 0x57, 0x70); a.xr(0x57, len(VERTS)); a.jmp(lp, cc="NZ")
    a.label("B"); a.jmp("B")
    emit_vtx(a); emit_exp24(a)
    b = Asm(CODE2); B.emit_subs(b)
    a.labels.update(b.labels); b.labels.update(a.labels)
    code, code2 = a.assemble(), b.assemble()
    dst = ZN.make_rom([(CODE, code), (CODE2, code2), (POSE, ZN.pose_bytes([pose]))] + ZN.rom_tables(a.labels) + vtables() + e24_table(a.labels), name)
    return dst, a.labels


def s16(v): return v - 0x10000 if v & 0x8000 else v


def test(ts):
    ok, per = True, []
    for t in ts:
        pose = M.pose(t)
        dst, lab = build(pose, loop=False); c0, _ = N.run(dst, lab)
        dst, lab = build(pose); c1, d = N.run(dst, lab, ram=(VREC, 16 * len(VERTS)))
        tabs = M.frame_tables(*pose[:3]); LEA_ = M.LOG(pose[3]) + S.L_A
        bad, nclean = 0, 0
        for k, E in enumerate(VERTS):
            r = d[16 * k:16 * k + 16]; v = S.vertex_of(tabs, LEA_, E)
            got = dict(c=s16(r[0] | r[1] << 8), z=s16(r[2] | r[3] << 8), clean=bool(r[4]))
            if r[4]:
                got.update(lz=r[13] | r[14] << 8, X=s16(r[5] | r[6] << 8), S=r[7] | r[8] << 8 | r[9] << 16, A=r[10] | r[11] << 8 | r[12] << 16)
                nclean += 1
            if got != v:
                bad += 1
                if bad <= 3: print("  vertex", k, E, "got", got, "want", v)
        ok &= bad == 0; per.append((c1 - c0) / len(VERTS))
        print(f"pose {t}: {len(VERTS)} vertices ({nclean} clean), {bad} wrong; {(c1 - c0) / len(VERTS):.0f} cycles a vertex")
    print("vertices exact:", ok, f"; mean {sum(per) / len(per):.0f} cycles a vertex")


if __name__ == "__main__":
    test([float(x) for x in sys.argv[1:]] or [i / 10 for i in range(10)])
