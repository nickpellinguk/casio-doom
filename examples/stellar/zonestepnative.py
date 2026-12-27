#!/usr/bin/env python3
"""zonestep.py natively: vertices, clipping, heights and edges.

VTX: vertex id (bank-1 $5F) -> its 16-byte record at VREC + 16 id:
    +0 c (2), +2 z (2), +4 clean, +5 X (2), +7 SM, +8 SN, +9 log z (2), +11 t (2)
  c, z: one 8-byte add of two-lane corner tables; clean: z >= NEAR, z -+ (c >> 2) > 0; then VCZ:
  log z, X = X0 +- EXP(LOG |c| - lz + LX), and S = (256 + SM) 2^(10 - SN) read straight off L_S - lz
  (EXP's mantissa byte and 18 - its integer part: no EXP).
CLIP: two records (not both clean) -> the side's part within the planes, as two records TRA, TRB with
  their t (8 bits: a DIV of at most 8 steps), the points by LRP (8 x 16: two MUL88s), or none.
YQ: a record, a height h and the edge's other-end height h1 -> y (quarter rows): h moved by t (LRP),
  y = 128 +- min(YQ, round((256 + SM) |eye - h| >> SN)): two MUL88s and a byte move, the shift
  straight-line by SN - 1's bits.
EDGE: (ca, ya), (cb, yb) -> the screen's columns: Bresenham (DIV for the step: as many steps as q has bits),
  y as a screen byte and an off-screen flag (col_bytes). Starting left of the screen and ending on it: drawn from the right end, backwards
  (dy negated, q and r by complements: no multiply or divide, exact). Off both sides: (2 k0 + 1) q and
  (2 k0 + 1) r by MULS on small operands and a short DIV for the first column.

    python3 examples/stellar/zonestepnative.py       # the walk's poses: every side's edges against zonestep.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zonenative as ZN
from zonenative import N, Asm, L, ld16, mov16, add16, sub16, test8, M, neg16
from zonenative import PX, EYH
import zonepolynative as B
from zonepolynative import b1, set_ireg, ld_ptr, st_ptr, CODE, CODE2, POSE
import zonescreennative as SN
import zonescreenflat as F
import zoneportal as ZP
import zonestep as S
from zonescreenbyte import SIDEP

VIJ = 0x1500                                      # ROM: per vertex id, 8 i and 8 j
VTI, VTJ, VST = 0x5000, 0x5100, 0x5200            # RAM: corner tables (30 x 8 bytes: c lane, z lane); their starts, steps
VREC = 0x5601                                     # RAM: 16 bytes a vertex (from $5601: the record - 1 is a page offset)
TRA, TRB = 0x5B01, 0x5B11                         # RAM: a clipped side's two end records
JP, OPV = 0x5A90, 0x5A92                          # RAM: (test) the job pointer, the output pointer
JOBS, OUT = 0x8100, 0x4000                        # (test) ROM jobs; RAM output
HE = 0x5970                                       # RAM: per height e = eye - h (2 bytes each; HEB, once a frame)
HT = 0x15C0                                       # ROM: the heights (2 bytes each)
VDN = 0x5E80                                      # RAM: per vertex id, 1 once it is projected this frame ($5F00: the bitmap's dummy page)
YT, YL, YH = 0x5300, 0x5400, 0x5C00               # RAM: the y cache's 128 slots: tag (vertex id + 1; 0 empty), y lo, y hi
YVB, YHR = 0x3E00, 0x3E40                          # ROM: per vertex id its slot base; per height index its slot offset
CAB = 0x5B40                                      # RAM: the side's edges' columns (ESIDE)

VERTS = sorted({e for sp in F.SIDEP for e in sp[2:4]})
VID = {v: k for k, v in enumerate(VERTS)}


def vtables():
    assert len(VERTS) <= 128
    assert VIJ + 2 * len(VERTS) <= HT and len(M.HEIGHTS) <= 32 and VDN + len(VERTS) <= 0x5F00 and len(VERTS) <= 64
    return [(VIJ, bytes(b for i, j in VERTS for b in (8 * i, 8 * j))),
            (HT, bytes(b for h in M.HEIGHTS for b in (h & 255, h >> 8))),
            (YVB, bytes(yslots()[0])), (YHR, bytes(yslots()[1]))]


def ypairs():
    """Every (vertex id, height index) a side can ask y for: its ends at its heights, and its corners' spans."""
    P = set()
    for g, sp in enumerate(S.SIDEP):
        for k, E in ((0, sp[2]), (1, sp[3])):
            P |= {(VID[E], h) for h in sp[6]}
            P |= {(VID[E], h) for ht, lt in S.X.OWN.get((g, k), ()) for h in (ht, lt)}
    return P


_YS = []
def yslots():
    """The y cache's mapping, fixed at build time: slot = (YVB[v] + YHR[h]) & 127. YHR's values differ (mod 128),
    so a vertex's heights never share a slot; each YVB[v] is chosen greedily to share as few slots as it can with
    the vertices already placed (fewest pairs first, so the busiest vertices pick last from the most room)."""
    if _YS: return _YS
    P = ypairs(); hr = [(37 * h) & 127 for h in range(len(M.HEIGHTS))]
    assert len({x for x in hr}) == len(hr)
    use = [0] * 128; vb = [0] * len(VERTS)
    for v in sorted(range(len(VERTS)), key=lambda v: -sum(1 for w, h in P if w == v)):
        hs = [h for w, h in P if w == v]
        vb[v] = min(range(128), key=lambda b: (sum(use[(b + hr[h]) & 127] for h in hs), b))
        for h in hs: use[(vb[v] + hr[h]) & 127] += 1
    _YS[:] = [vb, hr]; return _YS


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


def sar2(a, dst, src):                            # bank-0 pair dst = src >> 2 (arithmetic)
    a.movrr(0x40, src); a.movrr(0x41, src + 1)
    for _ in range(2): b1(a, 0x42, 0x41); a.biu(0x42); a.rod(0x41); a.rod(0x40)
    a.movrr0(dst, 0x40); a.movrr0(dst + 1, 0x41)


def emit_yqc(a):
    """YQC: record bank-1 $6E:$6F, its vertex id bank-1 $60 ($FF: none, so no cache), height indices bank-1
    $6C (h), $6D (h1) -> bank-0 $24:$25 = y. YQE0, YQE1: the same for a side's end 0 (record $68, h $64, h1 $65,
    vertex $70), end 1 ($6A, $65, $64, $71). A vertex's y per height: one slot, (YVB[v] + YHR[h]) & 127 (yslots,
    fixed at build time), tagged v + 1 (the frame start empties the tags); another pair in it: a miss, stored over it."""
    def gen(name, rp, h, h1, v):
        a.label(name)
        nc, ms = L("qn"), L("qm")
        b1(a, 0x57, v); a.xr(0x57, 0xFF); a.jmp(nc, cc="NZ", neg=True)
        for r, t, tb in ((v, 0x1C, YVB), (h, 0x1D, YHR)):                              # YVB[v], YHR[h]
            b1(a, 0x57, r); a.sb(0x57, (-(tb & 255)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, tb >> 8); a.ld_io(t, 0, 0)
        a.movrr(0x57, 0x1C); a.addrr(0x57, 0x1D); a.an(0x57, 0x7F); a.movrr0(0x2D, 0x57); a.movrr0(0x38, 0x57)
        a.ld(0x78, YT >> 8); a.ld_io(0x1C, 0, 0)
        b1(a, 0x57, v); a.sb(0x57, 0xFF); a.subrr(0x57, 0x1C); a.jmp(ms, cc="NZ")   # tag = v + 1: a hit
        a.ld(0x78, YL >> 8); a.ld_io(0x24, 0, 0); a.ld(0x78, YH >> 8); a.ld_io(0x25, 0, 0); a.rtn()
        a.label(ms); yq_args(); a.cal("YQ")                                            # (YQ keeps bank-0 $2D)
        a.movrr(0x57, 0x2D); a.movrr0(0x38, 0x57); a.ld(0x78, YT >> 8)
        b1(a, 0x57, v); a.sb(0x57, 0xFF); a.movrr0(0x1C, 0x57); a.st_io(0x1C, 0, 0)
        a.ld(0x78, YL >> 8); a.st_io(0x24, 0, 0); a.ld(0x78, YH >> 8); a.st_io(0x25, 0, 0); a.rtn()
        a.label(nc); yq_args(); a.jmp("YQ")
    def yq_args_for(rp, h, h1):
        def f():
            if rp != 0x6E: b1(a, 0x6E, rp); b1(a, 0x6F, rp + 1)
            for i, r in ((h, 0x20), (h1, 0x22)):                                        # e, e1 from HE
                b1(a, 0x57, i); a.shl(0x57, 1); a.sb(0x57, (-(HE & 255)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, HE >> 8)
                a.ldm(r, r + 1, ireg=0, bank1=False)
        return f
    for name, rp, h, h1, v in (("YQC", 0x6E, 0x6C, 0x6D, 0x60), ("YQE0", 0x68, 0x64, 0x65, 0x70), ("YQE1", 0x6A, 0x65, 0x64, 0x71)):
        yq_args = yq_args_for(rp, h, h1); gen(name, rp, h, h1, v)


def emit_vtx(a):
    """VTX: vertex bank-1 $5F -> its record. VCZ: c (bank-1 $49, $4A), z ($4D, $4E), I2 = a record - 1 ->
    the record (clean). Both keep $64..$77, I1."""
    a.label("VTX1")                                                              # once a frame: VTX
    b1(a, 0x57, 0x5F); a.sb(0x57, (-(VDN & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, VDN >> 8); a.ld_io(0x1C, 0, 0)
    dn = L("v1"); test8(a, 0x1C); a.jmp(dn, cc="NZ")
    a.ld0(0x1C, 1); a.st_io(0x1C, 0, 0)
    a.jmp("VTX")
    a.label(dn); a.rtn()
    a.label("VTX")
    b1(a, 0x57, 0x5F); a.shl(0x57, 1); a.movrr0(0x38, 0x57); a.ld(0x78, VIJ >> 8); a.ldm(0x5C, 0x5D, ireg=0, bank1=True)
    a.movrr0(0x38, 0x5C); a.ld(0x78, VTI >> 8); a.ldm(0x48, 0x4F, ireg=0, bank1=True)
    a.movrr0(0x38, 0x5D); a.ld(0x78, VTJ >> 8); a.ldm(0x00, 0x07, ireg=0, bank1=False)
    a.addm(0x48, 0x00, 8)                                                        # c: $49, $4A; z: $4D, $4E
    b1(a, 0x60, 0x5F); a.shl(0x60, 4); b1(a, 0x61, 0x5F); a.shr(0x61, 4); a.sb(0x61, (-((VREC - 1) >> 8)) & 0xFF)
    set_ireg(a, 2, 0x60, 0x61); a.stm(0x49, 0x4A, ireg=2); a.stm(0x4D, 0x4E, ireg=2)
    def st(r, k): a.st_io(r, 2, k - 3)
    a.ld0(0x1C, 0); st(0x1C, 11); st(0x1C, 12)                                   # t = 0
    no = L("vn")
    a.bit_i(0x4E, 0x80); a.jmp(no, cc="NZ", neg=True)                           # z < 0
    b1(a, 0x57, 0x4E); a.an(0x57, 0xFF); hz = L("vh"); a.jmp(hz, cc="NZ")
    b1(a, 0x57, 0x4D); a.sb(0x57, M.NEAR); a.jmp(no, cc="C")                   # z < NEAR
    a.label(hz)
    # z - (c >> 2) > 0 and z + (c >> 2) > 0
    a.movrr0(0x08, 0x49); a.movrr0(0x09, 0x4A); sar2(a, 0x0C, 0x08)               # bank 0 $0C:$0D = c >> 2
    for op_ in ("sub", "add"):                                                   # bank 1 $44:$45 = z -+ (c >> 2)
        b1(a, 0x44, 0x4D); b1(a, 0x45, 0x4E); (a.subm if op_ == "sub" else a.addm)(0x44, 0x0C, 2)
        a.bit_i(0x45, 0x80); a.jmp(no, cc="NZ", neg=True)                       # (bit_i: Z when set) negative
        nz = L("vq"); b1(a, 0x57, 0x45); a.an(0x57, 0xFF); a.jmp(nz, cc="NZ")
        b1(a, 0x57, 0x44); a.an(0x57, 0xFF); a.jmp(no, cc="NZ", neg=True)        # zero
        a.label(nz)
    a.jmp("VC_b")
    a.label(no); a.ld0(0x1C, 0); st(0x1C, 4); a.rtn()
    a.label("VCZ")
    a.stm(0x49, 0x4A, ireg=2); a.stm(0x4D, 0x4E, ireg=2)
    a.label("VC_b")
    # |c| -> $44, $45
    b1(a, 0x44, 0x49); b1(a, 0x45, 0x4A); ps = L("vp"); a.bit_i(0x4A, 0x80); a.jmp(ps, cc="NZ")
    a.movrr0(0x04, 0x49); a.movrr0(0x05, 0x4A); a.ld(0x44, 0); a.ld(0x45, 0); a.subm(0x44, 0x04, 2)
    a.label(ps)
    # log z; L_S - lz (S's log), LX - lz
    a.movrr0(0x00, 0x4D); a.movrr0(0x01, 0x4E); a.cal("LOG"); st(0x02, 9); st(0x03, 10)
    a.ld(0x52, S.L_S & 0xFF); a.ld(0x53, S.L_S >> 8); a.subm(0x52, 0x02, 2)
    a.ld(0x62, M.LX & 0xFF); a.ld(0x63, M.LX >> 8); a.subm(0x62, 0x02, 2)
    # X = X0 +- EXP(LOG |c| + LX - lz)
    a.movrr0(0x00, 0x44); a.movrr0(0x01, 0x45); a.ld(0x40, M.X0 & 0xFF); a.ld(0x41, M.X0 >> 8)
    z0, nz = L("vz"), L("vy")
    b1(a, 0x57, 0x44); a.an(0x57, 0xFF); a.jmp(nz, cc="NZ"); b1(a, 0x57, 0x45); a.an(0x57, 0xFF); a.jmp(z0, cc="NZ", neg=True)
    a.label(nz)
    a.cal("LOG"); a.addm(0x62, 0x02, 2); a.movrr0(0x02, 0x62); a.movrr0(0x03, 0x63); a.cal("EXP")
    ng = L("vx"); a.bit_i(0x4A, 0x80); a.jmp(ng, cc="NZ", neg=True); a.addm(0x40, 0x00, 2); a.jmp(z0)
    a.label(ng); a.subm(0x40, 0x00, 2)
    a.label(z0); a.movrr0(0x04, 0x40); a.movrr0(0x05, 0x41); st(0x04, 5); st(0x05, 6)
    # S as EXP's mantissa (EXPM byte) and shift 18 - int, straight from its log
    a.movrr0(0x02, 0x52); a.ldw(0, N.EXPM); a.ld_ro(0x58, 0x02)
    a.ld(0x57, 18); a.movrr0(0x1C, 0x53); a.subrr(0x57, 0x1C); a.movrr0(0x04, 0x58); st(0x04, 7)
    zs = L("vs"); a.sb(0x57, 1); a.movrr0(0x02, 0x57); a.an(0x57, 0xF0); a.ld(0x57, (YSL + 16) & 0xFF); a.jmp(zs, cc="NZ")   # n - 1 past 15: YSZ
    a.ldw(0, YSL); a.ld_ro(0x57, 0x02)
    a.label(zs); a.movrr0(0x05, 0x57); st(0x05, 8)                              # +8: YQ's shift entry (YSL; or YSZ's)
    # the column (X + 8) >> 4 (signed) at +13, +14: once a vertex, not per side end (SPROJ)
    a.ld0(0x00, 8); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2)
    ps = L("vc"); a.didm(0x41, 0x40); a.bit_i(0x41, 0x08); a.jmp(ps, cc="NZ"); a.sb(0x41, 0x10)
    a.label(ps); a.movrr0(0x04, 0x40); a.movrr0(0x05, 0x41); st(0x04, 13); st(0x05, 14)
    a.ld0(0x1C, 1); st(0x1C, 4); a.rtn()


def emit_lrp(a):
    """LRP: bank-0 $0C:$0D a, $10:$11 d (signed), $0E t (8 bits) -> $0C:$0D = a +- (|d| t) >> 8: two MUL88s.
    (Uses $04, $05, $0F, $18, $19, bank 1 $40..$45, $50 and MUL88's.)"""
    a.label("LRP")
    dn, ps = L("lr"), L("lp")
    a.ld0(0x0F, 0); test8(a, 0x10); a.jmp(ps + "z", cc="NZ"); test8(a, 0x11); a.jmp(dn, cc="NZ", neg=True)
    a.label(ps + "z"); test8(a, 0x11, 0x80); a.jmp(ps, cc="NZ", neg=True); neg16(a, 0x10); a.ld0(0x0F, 1)
    a.label(ps)
    a.movrr(0x5C, 0x0E); a.movrr(0x5D, 0x10); a.cal("MUL88"); b1(a, 0x50, 0x5F)
    a.movrr(0x5C, 0x0E); a.movrr(0x5D, 0x11); a.cal("MUL88")
    b1(a, 0x40, 0x5E); b1(a, 0x41, 0x5F); a.movrr0(0x18, 0x50); a.ld0(0x19, 0); a.addm(0x40, 0x18, 2)
    a.movrr0(0x04, 0x40); a.movrr0(0x05, 0x41); a.movrr(0x44, 0x0C); a.movrr(0x45, 0x0D)
    ng = L("ln"); test8(a, 0x0F); a.jmp(ng, cc="NZ"); a.addm(0x44, 0x04, 2); a.jmp(ng + "d")
    a.label(ng); a.subm(0x44, 0x04, 2)
    a.label(ng + "d"); a.movrr0(0x0C, 0x44); a.movrr0(0x0D, 0x45)
    a.label(dn); a.rtn()


def emit_yq(a):
    """YQ: record at bank-1 $6E:$6F, e = eye - h bank-0 $20:$21, e1 $22:$23 (HE) -> bank-0 $24:$25 = y = 128 +-
    min(YQ, round(P >> n)), P = (256 + SM) |e|: one MUL88 (SM e0), |e| >> 8 (0..4) adds of SM << 8, a byte move;
    e first moved by t (LRP: lerp8 rounds toward 0, so eye - lerp8(h, d, t) = lerp8(e, -d, t)). (Uses bank 0
    $00..$2C, bank 1 $40..$5F, I0.)"""
    emit_lrp(a); a.label("YQ")
    set_ireg(a, 0, 0x6E, 0x6F); a.ld_io(0x0E, 0, 11); a.ld_io(0x2A, 0, 7); a.ld_io(0x2B, 0, 8)
    dn = L("yd")
    test8(a, 0x0E); a.jmp(dn, cc="NZ", neg=True)
    mov16(a, 0x10, 0x22); sub16(a, 0x10, 0x20); mov16(a, 0x0C, 0x20); a.cal("LRP"); mov16(a, 0x20, 0x0C)
    a.label(dn)
    mov16(a, 0x10, 0x20); a.ld0(0x2C, 0)
    ps = L("ys"); test8(a, 0x11, 0x80); a.jmp(ps, cc="NZ", neg=True); neg16(a, 0x10); a.ld0(0x2C, 1)
    a.label(ps)
    # P ($50..$53) = SM e0 + (SM e1 + e) << 8
    a.movrr(0x5C, 0x2A); a.movrr(0x5D, 0x10); a.cal("MUL88"); b1(a, 0x50, 0x5E); b1(a, 0x51, 0x5F); a.ld(0x52, 0); a.ld(0x53, 0)
    a.ld0(0x18, 0); a.movrr(0x57, 0x2A); a.movrr0(0x19, 0x57); a.ld0(0x1A, 0); a.ld0(0x1B, 0)   # + (SM e1) << 8: e1 adds
    ml, md = L("ym"), L("yM"); a.movrr(0x40, 0x11); a.an(0x40, 0xFF); a.jmp(md, cc="NZ", neg=True)
    a.label(ml); a.addm(0x50, 0x18, 4); a.sb(0x40, 1); a.jmp(ml, cc="NZ")
    a.label(md)
    a.movrr(0x40, 0x10); a.movrr0(0x19, 0x40); a.movrr(0x40, 0x11); a.movrr0(0x1A, 0x40); a.addm(0x50, 0x18, 4)
    # >> (n - 1), + 1, >> 1: n - 1 < 16 by its bits (a byte move, a nibble shift, two rotates, one)
    # (P < 2^19: $50..$52, $53 = 0) a straight sequence per n - 1 (YSH: YSHT's entries)
    a.ld(0x5C, YSHT >> 8); a.ijmp(0x2B, 0x5C)                                   # (the record's +8: VTX)
    a.label("YQr")
    rd = L("yr"); a.sb(0x50, 0xFF); a.jmp(rd, cc="C"); a.sb(0x51, 0xFF); a.jmp(rd, cc="C"); a.sb(0x52, 0xFF)   # + 1
    a.label(rd); a.clc(); a.rodm(0x52, 0x50)
    # at most YQ
    ok, cap = L("yo"), L("yc")
    b1(a, 0x57, 0x53); a.an(0x57, 0xFF); a.jmp(cap, cc="NZ"); b1(a, 0x57, 0x52); a.an(0x57, 0xFF); a.jmp(cap, cc="NZ")
    b1(a, 0x57, 0x51); a.an(0x57, 0xC0); a.jmp(ok, cc="NZ", neg=True)
    a.label(cap); a.ld(0x50, S.YQ & 255); a.ld(0x51, S.YQ >> 8)
    a.label(ok); a.label("YQo")
    a.movrr0(0x04, 0x50); a.movrr0(0x05, 0x51); a.ld(0x44, 128); a.ld(0x45, 0)
    ng = L("yn"); test8(a, 0x2C); a.jmp(ng, cc="NZ"); a.addm(0x44, 0x04, 2); a.jmp(ng + "d")
    a.label(ng); a.subm(0x44, 0x04, 2)
    a.label(ng + "d"); a.movrr0(0x24, 0x44); a.movrr0(0x25, 0x45); a.rtn()


YSL = 0xAF00                                       # ROM: per n - 1 (0..15) the low byte of its YSH entry
YSHT = 0xAF00                                       # ROM: YQ's shift entries, then YSH


def emit_ysh(a):
    """YSH: $50..$52 >> s for s = 0..15, each straight: left rotates first, byte moves, a nibble, right rotates
    (3 = left, nibble; 6, 7 = left(s), byte); back to YQr. YSHT: 16 entries (lo, hi), filled by yq_table."""
    a.label("YSHT"); a.raw(*([0] * 16))
    a.label("YSZ"); a.ld(0x50, 0); a.ld(0x51, 0); a.jmp("YQo")                  # (n > 16: 0)
    R = lambda: (a.clc(), a.rodm(0x52, 0x50)); Lf = lambda: (a.clc(), a.roum(0x50, 0x52))
    N = lambda: a.didm(0x52, 0x50); B = lambda: (b1(a, 0x50, 0x51), b1(a, 0x51, 0x52), a.ld(0x52, 0))
    for sh in range(8, 16): a.label(f"YS{sh}"); B(); a.jmp(f"YS{sh - 8}")          # (a byte, then the rest)
    for r in (0, 4, 1, 3, 5, 2, 7, 6):                                            # (shortest first: the entries in one page)
        a.label(f"YS{r}")
        nl, nb, nn, nr = {0: (0, 0, 0, 0), 1: (0, 0, 0, 1), 2: (0, 0, 0, 2), 3: (1, 0, 1, 0), 4: (0, 0, 1, 0),
                          5: (0, 0, 1, 1), 6: (2, 1, 0, 0), 7: (1, 1, 0, 0)}[r]
        for _ in range(nl): Lf()
        for _ in range(nb): B()
        for _ in range(nn): N()
        for _ in range(nr): R()
        a.jmp("YQr")


def yq_table(c, labels):
    t = labels["YSHT"] - c.org; assert labels["YSHT"] == YSHT == YSL and YSHT & 0xFF == 0
    assert all(labels[k] >> 8 == YSHT >> 8 for k in ["YSZ"] + [f"YS{sh}" for sh in range(16)]), "YSH past a page"
    assert labels["YSZ"] == YSL + 16                                              # (VTX's byte for n - 1 past 15)
    for sh in range(16): c.buf[t + sh] = labels[f"YS{sh}"] & 0xFF


def emit_cdv(a):
    """CDV: bank-1 $40:$41 P, bank-0 $18:$19 D (0 < P <= D) -> bank-0 $10:$11 = ceil(256 P / D) (0..256):
    8 restoring steps (the remainder R <= D throughout), + 1 when R is not 0. (Uses bank 1 $44, $45, $47.)"""
    a.label("CDV"); lp, sk, ok = L("cv"), L("cs"), L("co")
    a.ld(0x44, 0); a.ld(0x45, 8)
    a.label(lp); a.biu(0x44); a.biu(0x40); a.rou(0x41); a.jmp(sk + "o", cc="C")         # (2 R past 16 bits: >= D)
    a.tsbm(0x40, 0x18, 2); a.jmp(sk, cc="C")
    a.label(sk + "o"); a.subm(0x40, 0x18, 2); a.sb(0x44, 0xFF)
    a.label(sk); a.sb(0x45, 1); a.jmp(lp, cc="NZ")
    a.ld(0x47, 0); b1(a, 0x57, 0x40); a.an(0x57, 0xFF); a.jmp(ok + "r", cc="NZ"); b1(a, 0x57, 0x41); a.an(0x57, 0xFF); a.jmp(ok, cc="NZ", neg=True)
    a.label(ok + "r"); a.sb(0x44, 0xFF); a.jmp(ok, cc="C"); a.ld(0x47, 1)
    a.label(ok); a.movrr0(0x10, 0x44); a.movrr0(0x11, 0x47); a.rtn()


def emit_heb(a):
    """HEB: HE[i] = eye - HT[i] for every height (once a frame, before the walk)."""
    a.label("HEB"); lp = L("hb")
    a.ldw(1, HT); a.ldw(2, HE - 1); a.ld(0x44, len(M.HEIGHTS))
    a.label(lp); a.ldm(0x02, 0x03, ireg=1, bank1=False); a.movrr(0x42, EYH); a.movrr(0x43, EYH + 1); a.subm(0x42, 0x02, 2)
    a.stm(0x42, 0x43, ireg=2, bank1=True); a.sb(0x44, 1); a.jmp(lp, cc="NZ"); a.rtn()


def emit_clip(a):
    """CLIP: records at bank-1 $68:$69 (A), $6A:$6B (B) -> TRA, TRB and bank-1 $5F = 1, or $5F = 0 (none).
    Planes z - NEAR, z - (c >> 2), z + (c >> 2): tA = max ceil(-fa 256 / (fb - fa)) over fa < 0 (8 bits), tB
    likewise; the points by LRP."""
    a.label("CLIP")
    for rp, r in ((0x68, 0x20), (0x6A, 0x24)):                                  # ca, za; cb, zb (bank 0)
        set_ireg(a, 0, rp, rp + 1)
        for k in range(4): a.ld_io(r + k, 0, k)
    a.ld(0x64, 0); a.ld(0x65, 0); a.ld(0x66, 0); a.ld(0x67, 0)                  # tA, tB
    none = L("cn")
    for pl in range(3):
        for z_, c_, f in ((0x22, 0x20, 0x28), (0x26, 0x24, 0x2A)):
            mov16(a, f, z_)
            if pl == 0: ZN.addi16(a, f, -M.NEAR)
            else:
                sar2(a, 0x0C, c_)
                (sub16 if pl == 1 else add16)(a, f, 0x0C)
        nb, done = L("cb"), L("cd")
        test8(a, 0x29, 0x80); a.jmp(nb, cc="NZ", neg=True)                       # fa < 0
        test8(a, 0x2B, 0x80); a.jmp(none, cc="NZ")
        for fp, fq, tr in ((0x28, 0x2A, 0x64), (0x2A, 0x28, 0x66)):
            if fp == 0x2A: a.label(nb); test8(a, 0x2B, 0x80); a.jmp(done, cc="NZ", neg=True)
            # t = -floor((fp << 8) / (fq - fp)): 8 fractional bits, rounded up (a short DIV)
            mov16(a, 0x18, fq); sub16(a, 0x18, fp)
            p_ = 0x40 | (fp & 7); a.ld(p_, 0); a.ld(p_ + 1, 0); a.subm(p_, fp, 2)       # P = -fp
            if p_ != 0x40: b1(a, 0x40, p_); b1(a, 0x41, p_ + 1)
            a.cal("CDV")
            mx = L("cx"); src = 0x08 | (tr & 7)                                  # (array: same low bits)
            mov16(a, src, 0x10); a.tsbm(tr, src, 2); a.jmp(mx, cc="C", neg=True)     # t >= q: keep (unsigned)
            a.movrr(tr, src); a.movrr(tr + 1, src + 1)
            a.label(mx)
            if fp == 0x28: a.jmp(nb)
        a.label(done)
    # tA + tB >= 256: none
    a.movrr0(0x08, 0x64); a.movrr0(0x09, 0x65); a.movrr(0x40, 0x08); a.movrr(0x41, 0x09)
    a.movrr0(0x08, 0x66); a.movrr0(0x09, 0x67); a.addm(0x40, 0x08, 2); b1(a, 0x57, 0x41); a.an(0x57, 0xFF); a.jmp(none, cc="NZ")
    # the points
    for tr, (cp, zp, cq, zq), rec in ((0x64, (0x20, 0x22, 0x24, 0x26), TRA), (0x66, (0x24, 0x26, 0x20, 0x22), TRB)):
        a.movrr0(0x0C, tr); a.movrr0(0x0D, tr + 1); mov16(a, 0x2C, cp); mov16(a, 0x2A, zp)
        sk = L("ct"); test8(a, 0x0C); a.jmp(sk + "y", cc="NZ"); test8(a, 0x0D); a.jmp(sk, cc="NZ", neg=True)
        a.label(sk + "y")
        for d_, p_, q_ in ((0x2C, cp, cq), (0x2A, zp, zq)):
            mov16(a, 0x10, q_); sub16(a, 0x10, p_); mov16(a, 0x0C, d_); a.movrr0(0x0E, tr); a.cal("LRP"); mov16(a, d_, 0x0C)
        nr = L("cz"); mov16(a, 0x0E, 0x2A); ZN.addi16(a, 0x0E, -M.NEAR); test8(a, 0x0F, 0x80); a.jmp(nr, cc="NZ", neg=True)
        ld16(a, 0x2A, M.NEAR)
        a.label(nr)
        a.label(sk)
        a.movrr(0x49, 0x2C); a.movrr(0x4A, 0x2D); a.movrr(0x4D, 0x2A); a.movrr(0x4E, 0x2B)
        a.ldw(2, rec - 1); a.cal("VCZ")
        a.movrr0(0x0C, tr); a.movrr0(0x0D, tr + 1); a.st_io(0x0C, 2, 11 - 3); a.st_io(0x0D, 2, 12 - 3)
    a.ld(0x5F, 1); a.rtn()
    a.label(none); a.ld(0x5F, 0); a.rtn()


def emit_eside(a):
    """ESIDE: the side's columns bank-0 $20:$21 ca, $24:$25 cb -> CAB: 1 when it has screen columns (2 when it
    starts left of the screen and ends on it: EDGE draws it from the right end), dc, 2 dc,
    k0 = max(0, -ca), n (its screen columns), the first."""
    a.label("ESIDE")
    no, st_ = L("sn"), L("ss")
    a.ld0(0x1C, 0)
    # bank 1: $40:$41 d = cb - ca; $42:$43 cb; $44:$45 ca (16-bit signed)
    a.movrr(0x40, 0x24); a.movrr(0x41, 0x25); a.subm(0x40, 0x20, 2)
    a.bit_i(0x41, 0x80); a.jmp(st_, cc="NZ", neg=True); b1(a, 0x57, 0x41); a.an(0x57, 0xFF); a.jmp(no + "a", cc="NZ")
    b1(a, 0x57, 0x40); a.an(0x57, 0xFF); a.jmp(st_, cc="NZ", neg=True)                       # cb <= ca
    a.label(no + "a")
    a.movrr(0x43, 0x25); a.bit_i(0x43, 0x80); a.jmp(st_, cc="NZ", neg=True); a.an(0x43, 0xFF); a.jmp(no + "b", cc="NZ")
    a.movrr(0x42, 0x24); a.an(0x42, 0xFF); a.jmp(st_, cc="NZ", neg=True)                      # cb <= 0
    a.label(no + "b")
    a.movrr(0x45, 0x21); a.bit_i(0x45, 0x80); a.jmp(no, cc="NZ", neg=True); a.an(0x45, 0xFF); a.jmp(st_, cc="NZ")
    a.movrr(0x44, 0x20); a.sb(0x44, 96); a.jmp(st_, cc="C", neg=True)                          # ca >= W
    a.label(no)
    a.ld0(0x1F, 1); ld16(a, 0x2A, 0); a.ld0(0x1D, 0); p = L("sp")
    a.movrr(0x45, 0x21); a.bit_i(0x45, 0x80); a.jmp(p, cc="NZ", neg=True); a.movrr(0x57, 0x20); a.movrr0(0x1D, 0x57); a.jmp(p + "d")
    a.label(p); a.ld(0x48, 0); a.ld(0x49, 0); a.subm(0x48, 0x20, 2); a.movrr0(0x2A, 0x48); a.movrr0(0x2B, 0x49); a.ld0(0x1F, 2)   # k0 = -ca
    a.label(p + "d")
    e = L("se"); a.movrr(0x43, 0x25); a.an(0x43, 0xFF); a.jmp(e, cc="NZ")
    a.movrr(0x57, 0x24); a.sb(0x57, 96); a.jmp(e + "c", cc="C"); a.label(e)
    a.ld0(0x1F, 1); a.ld(0x57, 96); a.jmp(e + "d")
    a.label(e + "c"); a.movrr(0x57, 0x24)
    a.label(e + "d"); a.subrr(0x57, 0x1D); a.movrr0(0x1B, 0x57)                              # n = end - start
    a.movrr0(0x18, 0x40); a.movrr0(0x19, 0x41); a.addm(0x40, 0x18, 2); a.movrr0(0x16, 0x40); a.movrr0(0x17, 0x41)
    a.movrr(0x57, 0x1F); a.movrr0(0x1C, 0x57)
    a.label(st_)
    a.ldw(2, CAB - 1); a.stm(0x1C, 0x1C, ireg=2, bank1=False)
    for r in (0x18, 0x16, 0x2A): a.stm(r, r + 1, ireg=2, bank1=False)
    a.stm(0x1B, 0x1B, ireg=2, bank1=False); a.stm(0x1D, 0x1D, ireg=2, bank1=False); a.rtn()


CELLS2 = 0x8D80                                   # ROM: the clamped chains (emit_cells' second part)
CELLS, NCELL = 0xBD10, 4                          # ROM: the column cells (emit_cells): per chain its entry table, then the cells


def emit_cells(c, c2):
    """The column cells (as space/lines2.py's): an edge with 2 dc < 256 whose first column is on the screen is walked
    with no count or compare per column. Bank-1 $62 y, $60 D = 2 dc - 1 - f; bank-0 $02 q, $00 2 r, $08 2 dc; bank-1
    $6C the blocks of NCELL. A G cell adds q to y, stores it, takes 2 r from D: a borrow (f + 2 r >= 2 dc) goes to
    the H chain, whose cell adds q + 1 and stores, then adds 2 dc - 2 r to D: a carry (no step) goes back to G.
    A line enters its chain NCELL - (n mod NCELL) in (Duff), after that cell's add; each chain's end counts blocks.
    Chains: (both ends on the screen, clamped with q >= 0, clamped with q < 0) x (left to right, right to left:
    I2 4 a column up or down). y is monotone, so a clamped edge leaves the screen once: q >= 0 by the add's carry
    (past 255), q < 0 by a borrow (the chain takes |q|, |q| - 1); every column from there is the clamp (XF)."""
    c.label("CELLT")
    c.raw(*([0] * (2 * 6 * NCELL)))                                                # (filled in by cell_table)
    # a steep edge (|dy| >= dc) with dy, dc in a byte: q, r by subtracting dc (q is small: 5 on average), as the
    # shallow test's registers: bank-1 $40:$41 dy (SDP) or dy + dc < 0 (SDN), bank-0 $18:$19 dc -> $64:$65 q, $40:$41 r
    c.label("SDP"); lp = L("sp")
    b1(c, 0x57, 0x41); c.an(0x57, 0xFF); c.jmp("EDV", cc="NZ"); test8(c, 0x19); c.jmp("EDV", cc="NZ")
    c.ld(0x64, 0)
    c.label(lp); c.sb(0x64, 0xFF); c.subrr(0x40, 0x18); c.jmp(lp, cc="C", neg=True)
    c.sb(0x64, 1); c.addrr(0x40, 0x18); c.ld(0x65, 0); c.ld(0x41, 0); c.jmp("ESH")
    c.label("SDN"); lp = L("sn")                                                  # dy = q dc + x: q = -1, x = dy + dc
    b1(c, 0x57, 0x41); c.xr(0x57, 0xFF); c.jmp("EDV", cc="NZ"); test8(c, 0x19); c.jmp("EDV", cc="NZ")
    c.ld(0x64, 0xFF)
    c.label(lp); c.sb(0x64, 1); c.addrr(0x40, 0x18); c.jmp(lp, cc="C", neg=True)
    c.ld(0x65, 0xFF); c.ld(0x41, 0); c.jmp("ESH")
    # clamped: q's range and sign; the clamp; bank-0 $10 = NCELL chain
    c0 = c; c = c2
    c.label("CELLC"); ng, fl = L("cn"), L("cf")                                  # (bank-0 $10 = NCELL d)
    c.movrr(0x57, 0x03); c.an(0x57, 0x80); c.jmp(ng, cc="NZ")
    c.movrr(0x57, 0x03); c.an(0x57, 0xFF); c.jmp(fl, cc="NZ")
    c.movrr(0x57, 0x02); c.xr(0x57, 0xFF); c.jmp(fl, cc="NZ", neg=True)                           # q < 255
    c.ld0(0x0A, 0xFF); c.ld0(0x0B, 0x01); c.movrr(0x58, 0x02); c.sb(0x58, 0xFF); c.ld(0x57, 2 * NCELL); c.jmp(ng + "e")   # below; q + 1
    c.label(ng)
    c.movrr(0x57, 0x03); c.xr(0x57, 0xFF); c.jmp(fl, cc="NZ")
    c.movrr(0x57, 0x02); c.an(0x57, 0xFF); c.jmp(fl, cc="NZ", neg=True)                           # q > -256
    c.ld0(0x0A, 0x00); c.ld0(0x0B, 0xFF)                                                           # above
    c.ld(0x58, 0); c.subrr(0x58, 0x02); c.movrr0(0x02, 0x58); c.sb(0x58, 1); c.ld(0x57, 4 * NCELL)   # |q|, |q| - 1
    c.label(ng + "e"); c.addrr(0x57, 0x10); c.movrr0(0x10, 0x57); c.jmp("CELLEc")
    c.label(fl); test8(c, 0x10); c.jmp("EOLD0", cc="NZ", neg=True); c.jmp("EOLD1")
    c = c0
    emit_heb(c); emit_cdv(c)
    # the entry: bank-0 $10 = NCELL chain; $04 = q + 1 (or |q| - 1)
    c.label("CELLE"); c.movrr(0x58, 0x02); c.sb(0x58, 0xFF)
    c.label("CELLEc"); c.movrr0(0x04, 0x58)
    c.movrr(0x57, 0x08); c.sb(0x57, 1); c.movrr0(0x1C, 0x60); c.subrr(0x57, 0x1C); b1(c, 0x60, 0x57)   # D
    c.ld(0x57, 0); c.movrr0(0x1C, 0x6C); c.subrr(0x57, 0x1C); c.an(0x57, NCELL - 1)              # s
    c.sb(0x6C, (-(NCELL - 1)) & 0xFF); c.shr(0x6C, NCELL.bit_length() - 1)                      # blocks
    c.movrr(0x58, 0x08); c.subrr(0x58, 0x00); c.movrr0(0x05, 0x58)                 # 2 dc - 2 r
    c.movrr0(0x1C, 0x57)
    c.movrr(0x58, 0x10); c.addrr(0x58, 0x1C); c.movrr0(0x10, 0x58)
    c.ldw(1, CELLS); c.ld_ro(0x58, 0x10, ireg=1); c.movrr0(0x15, 0x58)
    c.ldw(1, CELLS + 6 * NCELL); c.ld_ro(0x58, 0x10, ireg=1); c.ijmp(0x15, 0x58)
    for d in (0, 1):
        nxt = (lambda: c.adw(2, 2)) if d == 0 else (lambda: c.sbw(2, 6))
        X = lambda k: f"CX{d}_{k}"
        for m in (0, 1, 2):
            c = c0 if m == 0 else c2
            G, H, E = (lambda k: f"CG{m}{d}_{k}"), (lambda k: f"CH{m}{d}_{k}"), (lambda k: f"CE{m}{d}_{k}")
            op = c.subrr if m == 2 else c.addrr
            for k in range(NCELL):
                c.label(G(k)); op(0x62, 0x02)
                if m: c.jmp(X(k), cc="C")
                c.label(E(k)); c.stm(0x62, 0x63, ireg=2); nxt(); c.subrr(0x60, 0x00); c.jmp(H(k + 1), cc="C")
            c.label(G(NCELL)); c.sb(0x6C, 1); c.jmp(G(0), cc="NZ"); c.jmp("EDGE_z")
            for k in range(NCELL):
                c.label(H(k)); op(0x62, 0x04)
                if m: c.jmp(X(k), cc="C")
                c.stm(0x62, 0x63, ireg=2); nxt(); c.addrr(0x60, 0x05); c.jmp(G(k + 1), cc="C")
            c.label(H(NCELL)); c.sb(0x6C, 1); c.jmp(H(0), cc="NZ"); c.jmp("EDGE_z")
        c = c2
        # off the screen at cell k: the rest, NCELL - k + NCELL (blocks - 1) columns, the clamp
        for k in range(NCELL): c.label(X(k)); c.ld(0x57, NCELL - k); c.jmp(f"XF{d}")
        c.label(f"XF{d}"); b1(c, 0x58, 0x6C); c.sb(0x58, 1); c.shl(0x58, NCELL.bit_length() - 1); c.movrr0(0x1C, 0x57); c.addrr(0x58, 0x1C)
        c.label(f"XF{d}l"); c.stm(0x0A, 0x0B, ireg=2, bank1=False); nxt(); c.sb(0x58, 1); c.jmp(f"XF{d}l", cc="NZ"); c.jmp("EDGE_z")
        c = c0


def cell_table(c, labels):
    """CELLT: per chain (NCELL m + 2 d... as CELLC's $10) and entry s the address past its first add: lo at
    NCELL chain + s, hi at + 6 NCELL."""
    t = labels["CELLT"] - c.org; lo, hi = bytearray(), bytearray()
    for ch in range(6):
        m, d = ch >> 1, ch & 1
        ad = [labels[f"CE{m}{d}_{k}"] for k in range(NCELL)]; lo += bytes(x & 0xFF for x in ad); hi += bytes(x >> 8 for x in ad)
    c.buf[t:t + 12 * NCELL] = lo + hi


def emit_edge(a, stream=True):
    """EDGE: the side's CAB, bank-0 $22:$23 ya, $26:$27 yb -> at OPV: n, the first column, then each column's
    y as 2 bytes (col_bytes: the screen's byte and 0, or off it): y0, f = divmod((2 k0 + 1) dy, 2 dc), then y += q, f += 2 r (q, r = divmod(dy, dc)), past 2 dc
    one more. Clamps only when an end is off the screen."""
    a.label("EDGE")
    if stream: ld_ptr(a, 0x6E, OPV); set_ireg(a, 2, 0x6E, 0x6F)                      # (else I2: the column buffer - 1, 4 bytes a column)
    # both ends on the screen (y 0..255): no clamps (bank-0 $1B = 1)
    a.ld0(0x1B, 0); cl = L("eq")                                                 # (2: only the right end is)
    test8(a, 0x27); a.jmp(cl, cc="NZ"); a.ld0(0x1B, 2); test8(a, 0x23); a.jmp(cl, cc="NZ")
    a.ld0(0x1B, 1)
    a.label(cl)
    # wholly above the screen (both ends' y < 0) or below it (both > 255): every column the same, no Bresenham
    off, fill = L("eO"), L("eF")
    test8(a, 0x23, 0x80); a.jmp(off + "b", cc="NZ", neg=True); test8(a, 0x27, 0x80); a.jmp(off, cc="NZ", neg=True)
    ld16(a, 0x0A, 0xFF00); a.jmp(fill)                                             # (0, $FF): above
    a.label(off + "b")
    test8(a, 0x23); a.jmp(off, cc="NZ", neg=True); test8(a, 0x27, 0x80); a.jmp(off, cc="NZ")
    test8(a, 0x27); a.jmp(off, cc="NZ", neg=True)
    ld16(a, 0x0A, 0x01FF)                                                          # ($FF, 1): below
    a.label(fill)
    a.ldw(0, CAB + 7); a.ldm(0x6C, 0x6D, ireg=0, bank1=True); a.ld0(0x1C, 0)
    if stream: a.stm(0x6C, 0x6D, ireg=2)
    a.label(fill + "l"); a.stm(0x0A, 0x0B, ireg=2, bank1=False)
    if not stream: a.adw(2, 2)
    a.sb(0x6C, 1); a.jmp(fill + "l", cc="NZ"); a.jmp("EDGE_z")
    a.label(off)
    # dy (bank 0 $26); the side: dc $18, 2 dc $16, k0 $2A, n, start (bank 1 $6C, $6D)
    a.movrr(0x42, 0x26); a.movrr(0x43, 0x27); a.subm(0x42, 0x22, 2); a.movrr0(0x26, 0x42); a.movrr0(0x27, 0x43)
    a.movrr0(0x14, 0x42); a.movrr0(0x15, 0x43); a.ld0(0x16, 0); sg = L("eg"); a.bit_i(0x43, 0x80); a.jmp(sg, cc="NZ"); a.ld0(0x16, 0xFF)
    a.label(sg)
    a.ldw(0, CAB + 1); a.ldm(0x18, 0x19, ireg=0, bank1=False); a.ldm(0x2C, 0x2D, ireg=0, bank1=False)
    a.ldm(0x2A, 0x2B, ireg=0, bank1=False); a.ldm(0x6C, 0x6D, ireg=0, bank1=True)
    a.movrr(0x6E, 0x2C); a.movrr(0x6F, 0x2D)                                         # 2 dc (bank 1 $6E: I2 holds OPV)
    # q $64:$65, r $66:$67 (and bank 0 $10..$13): a shallow edge (-dc <= dy < dc) needs no divide (q 0, r dy; or q -1, r dy + dc)
    dv, ng, sh = L("eD"), L("eN"), L("eS")
    b1(a, 0x40, 0x42); b1(a, 0x41, 0x43); b1(a, 0x57, 0x43); a.an(0x57, 0x80); a.jmp(ng, cc="NZ")
    a.tsbm(0x40, 0x18, 2); a.jmp("SDP" if not stream else dv, cc="C", neg=True)
    a.ld(0x64, 0); a.ld(0x65, 0); a.jmp(sh)
    a.label(ng); a.addm(0x40, 0x18, 2); b1(a, 0x57, 0x41); a.an(0x57, 0x80); a.jmp("SDN" if not stream else dv, cc="NZ")
    a.ld(0x64, 0xFF); a.ld(0x65, 0xFF)
    a.label(sh)
    if not stream: a.label("ESH")
    b1(a, 0x66, 0x40); b1(a, 0x67, 0x41)
    for k in range(4): a.movrr0(0x10 + k, 0x64 + k)
    a.jmp(dv + "x")
    a.label(dv)
    if not stream: a.label("EDV")
    a.cal("DIV")
    for k in range(4): a.movrr(0x64 + k, 0x10 + k)
    a.label(dv + "x")
    # the first column: y bank 1 $62:$63 (+ $8000), f $60:$61
    k0, dn, z0, rv = L("ek"), L("ed"), L("e0"), L("er")
    a.ld0(0x1C, 0)                                                                 # 1: drawn from the right end
    test8(a, 0x2A); a.jmp(k0, cc="NZ"); test8(a, 0x2B); a.jmp(k0, cc="NZ")
    if not stream:                                                                 # from the right end: its y and column on the screen
        test8(a, 0x1B, 2); a.jmp(z0, cc="NZ", neg=True); test8(a, 0x19); a.jmp(z0, cc="NZ")
        a.ldw(0, CAB + 7); a.ldm(0x57, 0x57, ireg=0, bank1=True); a.movrr0(0x1E, 0x57)              # n (CAB: DIV takes $6C)
        a.movrr(0x57, 0x18); a.subrr(0x57, 0x1E); a.jmp(rv + "f", cc="NZ", neg=True)
    a.label(z0)
    # k0 = 0: dy = q dc + r, so y0 = q >> 1, f = r (+ dc when q is odd)
    a.movrr(0x60, 0x12); a.movrr(0x61, 0x13); ev = L("eo"); test8(a, 0x10, 1); a.jmp(ev, cc="NZ", neg=True); a.addm(0x60, 0x18, 2)
    a.label(ev)
    a.movrr(0x62, 0x10); a.movrr(0x63, 0x11); a.movrr(0x42, 0x11); a.biu(0x42); a.rod(0x63); a.rod(0x62); a.jmp(dn)
    a.label(k0)
    # starting left of the screen and ending on it: from the right end, dy -> -dy (y at column cb - 1 - j is
    # yb + floor((2 j + 1) (-dy) / 2 dc): the same Bresenham), q, r -> -q - (r > 0), dc - r (r > 0)
    a.ldw(0, CAB); a.ldm(0x57, 0x57, ireg=0, bank1=True); a.xr(0x57, 2); a.jmp(rv + "x", cc="NZ")
    a.label(rv + "f")
    a.movrr(0x46, 0x22); a.movrr(0x47, 0x23); a.addm(0x46, 0x26, 2); a.movrr0(0x22, 0x46); a.movrr0(0x23, 0x47)
    a.inv(0x64); a.inv(0x65)
    a.an(0x66, 0xFF); a.jmp(rv + "z", cc="NZ"); a.an(0x67, 0xFF); a.jmp(rv + "z", cc="NZ")
    a.sb(0x64, 0xFF); a.jmp(rv + "q", cc="C"); a.sb(0x65, 0xFF); a.jmp(rv + "q")
    a.label(rv + "z")
    a.inv(0x66); a.inv(0x67); mov16(a, 0x1E, 0x18); a.addm(0x66, 0x1E, 2); a.sb(0x66, 0xFF); a.jmp(rv + "q", cc="C"); a.sb(0x67, 0xFF)
    a.label(rv + "q")
    for k in range(4): a.movrr0(0x10 + k, 0x64 + k)
    a.ld0(0x1C, 1); a.jmp(z0)
    a.label(rv + "x")
    # both ends off the screen: (2 k0 + 1) dy = Y dc + R, Y = (2 k0 + 1) q = 2 a + b, R = (2 k0 + 1) r: y0 = a + u, f where
    # u, f = divmod(b dc + R, 2 dc) (u <= k0 + 1: a short divide)
    def kk(): mov16(a, 0x10, 0x2A); add16(a, 0x10, 0x10); ZN.addi16(a, 0x10, 1)
    kk(); a.movrr0(0x12, 0x64); a.movrr0(0x13, 0x65); a.cal("MULS")
    a.movrr(0x40, 0x14); a.movrr(0x41, 0x15); a.movrr(0x42, 0x16); a.clc(); a.rodm(0x42, 0x40)
    b1(a, 0x62, 0x40); b1(a, 0x63, 0x41); a.movrr(0x60, 0x14); a.an(0x60, 1)        # a, b
    kk(); a.movrr0(0x12, 0x66); a.movrr0(0x13, 0x67); a.cal("MULS")
    for k in range(4): a.movrr(0x44 + k, 0x14 + k)
    ev2 = L("eb"); a.an(0x60, 0xFF); a.jmp(ev2, cc="NZ", neg=True)
    a.ldw(0, CAB + 1); a.ldm(0x0C, 0x0D, ireg=0, bank1=False); a.ld0(0x0E, 0); a.ld0(0x0F, 0); a.addm(0x44, 0x0C, 4)
    a.label(ev2)
    for k in range(4): a.movrr0(0x14 + k, 0x44 + k)
    a.movrr0(0x18, 0x6E); a.movrr0(0x19, 0x6F)
    fd = L("ef"); b1(a, 0x57, 0x47); a.an(0x57, 0xFF); a.jmp(fd, cc="NZ"); a.bit_i(0x46, 0x80); a.jmp(fd, cc="NZ", neg=True)
    a.cal("DIV"); a.jmp(fd + "d")
    a.label(fd); a.cal("FDIV")                                                  # (R past 23 bits)
    a.label(fd + "d")
    mov16(a, 0x0A, 0x10); a.addm(0x62, 0x0A, 2); a.movrr(0x60, 0x12); a.movrr(0x61, 0x13)
    a.label(dn)
    a.addm(0x62, 0x22, 2)                                                           # + ya
    # loop registers (bank 0): 2 r $00:$01, q $02:$03, 2 dc $08:$09
    a.movrr0(0x02, 0x64); a.movrr0(0x03, 0x65); a.biu(0x66); a.rou(0x67); a.movrr0(0x00, 0x66); a.movrr0(0x01, 0x67)
    a.movrr0(0x08, 0x6E); a.movrr0(0x09, 0x6F)
    if stream: a.stm(0x6C, 0x6D, ireg=2)
    done = L("ez")
    st = 2 if stream else 4                                                        # bytes a column
    def loops(nxt, d):
        lp, st_, nx = L("el"), L("ew"), L("ex")
        fl, fn = L("ef"), L("eh")
        test8(a, 0x1B, 1); a.jmp(lp + "s", cc="NZ", neg=True)
        if not stream:                                                           # the cells, when 2 dc < 256
            test8(a, 0x09); a.jmp(fl, cc="NZ"); a.ld0(0x10, NCELL * d); a.jmp("CELLE")
        a.label(fl)
        a.stm(0x62, 0x63, ireg=2); nxt()                                         # (on the screen: y a byte, $63 = 0)
        a.addrr(0x62, 0x02); a.addm(0x60, 0x00, 2); a.tsbm(0x60, 0x08, 2); a.jmp(fn, cc="C")
        a.subm(0x60, 0x08, 2); a.sb(0x62, 0xFF)
        a.label(fn); a.sb(0x6C, 1); a.jmp(fl, cc="NZ"); a.jmp(done)
        # with clamps, by y's high byte: above the screen (0, $FF) $0A:$0B, below ($FF, 1) $14:$15
        a.label(lp + "s")
        if not stream:                                                           # clamped cells: the first column on the screen
            test8(a, 0x09); a.jmp(f"EOLD{d}", cc="NZ"); b1(a, 0x57, 0x63); a.an(0x57, 0xFF); a.jmp(f"EOLD{d}", cc="NZ")
            a.ld0(0x10, NCELL * d); a.jmp("CELLC")
            a.label(f"EOLD{d}")
        ld16(a, 0x0A, 0xFF00); ld16(a, 0x14, 0x01FF)
        a.label(lp)
        lo, hi = L("elo"), L("ehi")
        a.an(0x63, 0xFF); a.jmp(hi + "t", cc="NZ"); a.stm(0x62, 0x63, ireg=2); a.jmp(st_)
        a.label(hi + "t"); a.bit_i(0x63, 0x80); a.jmp(hi, cc="NZ")
        a.label(lo); a.stm(0x0A, 0x0B, ireg=2, bank1=False); a.jmp(st_)
        a.label(hi); a.stm(0x14, 0x15, ireg=2, bank1=False)
        a.label(st_); nxt()
        a.addm(0x62, 0x02, 2); a.addm(0x60, 0x00, 2); a.tsbm(0x60, 0x08, 2); a.jmp(nx, cc="C")
        a.subm(0x60, 0x08, 2); a.sb(0x62, 0xFF); a.jmp(nx, cc="C"); a.sb(0x63, 0xFF)
        a.label(nx); a.sb(0x6C, 1); a.jmp(lp, cc="NZ"); a.jmp(done)
    bk = L("eb")
    test8(a, 0x1C); a.jmp(bk, cc="NZ")
    loops((lambda: None) if stream else (lambda: a.adw(2, 2)), 0)
    # from the right end: I2 += st (n - 1), then back st a column; (stream) the end kept in bank 1 $5C:$5D
    a.label(bk)
    b1(a, 0x40, 0x6C); a.sb(0x40, 1); a.ld(0x41, 0); a.shl16(0x40, 0x41, st.bit_length() - 1)
    a.movrr0(0x04, 0x40); a.movrr0(0x05, 0x41); a.movrr(0x44, 0x3A); b1(a, 0x45, 0x7A); a.addm(0x44, 0x04, 2)
    if stream:                                                                   # the stream's end: I2 + 2 n
        b1(a, 0x40, 0x6C); a.ld(0x41, 0); a.shl16(0x40, 0x41, 1); a.movrr0(0x04, 0x40); a.movrr0(0x05, 0x41)
        a.movrr(0x5C, 0x3A); b1(a, 0x5D, 0x7A); a.addm(0x5C, 0x04, 2)
    set_ireg(a, 2, 0x44, 0x45)
    loops(lambda: a.sbw(2, st + 2), 1)
    a.label(done); a.label("EDGE_z")
    if stream:
        fw = L("eF"); test8(a, 0x1C); a.jmp(fw, cc="NZ", neg=True); set_ireg(a, 2, 0x5C, 0x5D); a.label(fw)
    if stream: a.movrr(0x6E, 0x3A); b1(a, 0x6F, 0x7A); st_ptr(a, 0x6E, OPV)
    a.rtn()


def emit_jobs(a):
    """(test) Per job (ROM): ids E0, E1, edge count, then per edge h0, h1 (the side's end order); $FF ends.
    Out: 1 (projected) or 0; then per edge EDGE's stream (or 0 when cb <= ca)."""
    a.cal("HEB")                                                                  # e = eye - h per height (YQ)
    a.ld(0x60, JOBS & 0xFF); a.ld(0x61, JOBS >> 8); st_ptr(a, 0x60, JP)
    a.ld(0x60, (OUT - 1) & 0xFF); a.ld(0x61, (OUT - 1) >> 8); st_ptr(a, 0x60, OPV)
    a.label("J")
    ld_ptr(a, 0x60, JP); set_ireg(a, 1, 0x60, 0x61); a.ldm(0x70, 0x72, ireg=1, bank1=True)
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); st_ptr(a, 0x60, JP)
    b1(a, 0x57, 0x70); a.xr(0x57, 0xFF); a.jmp("JD", cc="NZ", neg=True)
    for v in (0x70, 0x71): b1(a, 0x5F, v); a.cal("VTX1")
    # the records: VREC + 16 id
    for v, rp in ((0x70, 0x68), (0x71, 0x6A)):
        b1(a, rp, v); a.shl(rp, 4); b1(a, rp + 1, v); a.shr(rp + 1, 4); a.sb(rp + 1, (-(VREC >> 8)) & 0xFF); a.sb(rp, 0xFF)
    both, go = L("jb"), L("jg")
    for rp in (0x68, 0x6A):
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x1C, 0, 4); test8(a, 0x1C); a.jmp(both + "c", cc="NZ", neg=True)
    a.jmp(go)
    a.label(both + "c")
    a.cal("CLIP"); b1(a, 0x57, 0x5F); a.an(0x57, 0xFF); a.jmp("JN", cc="NZ", neg=True)
    a.ld(0x68, TRA & 0xFF); a.ld(0x69, TRA >> 8); a.ld(0x6A, TRB & 0xFF); a.ld(0x6B, TRB >> 8)
    a.ld(0x70, 0xFF); a.ld(0x71, 0xFF)                                            # (no y cache)
    a.label(go)
    # left end first: X
    a.ld(0x73, 0)
    set_ireg(a, 0, 0x68, 0x69); a.ld_io(0x20, 0, 5); a.ld_io(0x21, 0, 6)
    set_ireg(a, 0, 0x6A, 0x6B); a.ld_io(0x22, 0, 5); a.ld_io(0x23, 0, 6)
    sw = L("js"); mov16(a, 0x08, 0x22); sub16(a, 0x08, 0x20); test8(a, 0x09, 0x80); a.jmp(sw, cc="NZ", neg=True)
    a.ld(0x73, 1)
    for k in range(2): b1(a, 0x57, 0x68 + k); b1(a, 0x68 + k, 0x6A + k); b1(a, 0x6A + k, 0x57)
    b1(a, 0x57, 0x70); b1(a, 0x70, 0x71); b1(a, 0x71, 0x57)
    a.label(sw)
    def out1(v): ld_ptr(a, 0x6E, OPV); set_ireg(a, 2, 0x6E, 0x6F); a.ld(0x57, v); a.stm(0x57, 0x57, ireg=2); a.movrr(0x6E, 0x3A); b1(a, 0x6F, 0x7A); st_ptr(a, 0x6E, OPV)
    out1(1)
    # the side's columns: (X + 8) >> 4 (arithmetic); and whether cb > ca
    for rp, dst in ((0x68, 0x20), (0x6A, 0x24)):
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x08, 0, 5); a.ld_io(0x09, 0, 6)
        a.movrr(0x40, 0x08); a.movrr(0x41, 0x09); a.ld0(0x00, 8); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2)
        ps = L("jx"); a.didm(0x41, 0x40); a.bit_i(0x41, 0x08); a.jmp(ps, cc="NZ"); a.sb(0x41, 0x10)   # a nibble down, sign in
        a.label(ps); a.movrr0(dst, 0x40); a.movrr0(dst + 1, 0x41)
    a.cal("ESIDE")
    a.label("JE")
    a.an(0x72, 0xFF); a.jmp("J", cc="NZ", neg=True); a.sb(0x72, 1)
    ld_ptr(a, 0x60, JP); set_ireg(a, 1, 0x60, 0x61); a.ldm(0x64, 0x65, ireg=1, bank1=True)   # i0, i1
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); st_ptr(a, 0x60, JP)
    ns = L("jn"); a.an(0x73, 0xFF); a.jmp(ns, cc="NZ", neg=True)
    b1(a, 0x57, 0x64); b1(a, 0x64, 0x65); b1(a, 0x65, 0x57)                       # iL $64, iR $65
    a.label(ns)
    # yL, yR (bank 1 $74..$77)
    for rp, h, h1, v, dst in ((0x68, 0x64, 0x65, 0x70, 0x74), (0x6A, 0x65, 0x64, 0x71, 0x76)):
        b1(a, 0x6E, rp); b1(a, 0x6F, rp + 1); b1(a, 0x6C, h); b1(a, 0x6D, h1); b1(a, 0x60, v)
        a.cal("YQC"); a.movrr(dst, 0x24); a.movrr(dst + 1, 0x25)
    a.ldw(0, CAB); a.ldm(0x1C, 0x1C, ireg=0, bank1=False)
    a.movrr0(0x22, 0x74); a.movrr0(0x23, 0x75); a.movrr0(0x26, 0x76); a.movrr0(0x27, 0x77)
    z = L("jz"); test8(a, 0x1C); a.jmp(z, cc="NZ", neg=True)
    a.cal("EDGE"); a.jmp("JE")
    a.label(z); out1(0); a.jmp("JE")
    a.label("JN")                                                                 # none: skip the edges
    out1(0)
    ld_ptr(a, 0x60, JP); b1(a, 0x57, 0x72); a.shl(0x57, 1); a.movrr0(0x1C, 0x57); a.addrr(0x60, 0x1C)
    c_ = L("jc"); a.jmp(c_, cc="C", neg=True); a.sb(0x61, 0xFF)
    a.label(c_); st_ptr(a, 0x60, JP); a.jmp("J")
    a.label("JD")


def col_bytes(y):
    """An edge column as EDGE stores it: y on the screen (0..255) and 0, or just above it (0, $FF), or below ($FF, 1)."""
    return bytes([0, 0xFF]) if y < 0 else bytes([0xFF, 1]) if y > 255 else bytes([y, 0])


def jobs_of(pose):
    """The pose's sector list: every side (and opening) as a job; and zonestep's expected output stream."""
    tabs = M.frame_tables(*pose[:3]); eyh = pose[3]; Hh = M.HEIGHTS
    SEC = S.sectors(); z0 = ZP.ZONE_OF[(pose[0] >> 8, pose[1] >> 8)]
    nodes = S.parse(SEC[(z0, S.sector(pose[2]))])
    gs = []
    for o, d, g, sd in nodes:
        if d: gs.append(g)
        gs += sd
    out, V = [], {}
    def vertex(E):
        if E not in V: V[E] = S.vertex_of(tabs, E)
        return V[E]
    for g in gs:
        sp = SIDEP[g]; hs = sp[6]; edges = []
        for f in sp[8]:
            lo, hi = f[0], f[1]; lo1, hi1 = (f[2], f[3]) if len(f) > 2 else (lo, hi)
            edges += [(hs[hi], hs[hi1]), (hs[lo], hs[lo1])]
        for sl, cond in sp[9]: edges.append((hs[sl], hs[sl]))
        if sp[7][0] != 255: edges += [(hs[sp[7][1]],) * 2, (hs[sp[7][0]],) * 2]
        jobs = bytes([VID[sp[2]], VID[sp[3]], len(edges)]) + bytes(i for e in edges for i in e)
        want = bytearray(); out.append((jobs, want))
        p = S.project_side(tabs, g, vertex)
        if p is None: want.append(0); continue
        want.append(1)
        for i0, i1 in edges:
            h0, h1 = Hh[i0], Hh[i1]
            hL, hR = (h0, h1) if p["orig"] == (0, 1) else (h1, h0)
            yL, yR = S.yq(p["V"][0], eyh, hL, hR), S.yq(p["V"][1], eyh, hR, hL)
            ca, cb = (p["X"][0] + 8) >> 4, (p["X"][1] + 8) >> 4
            if cb <= ca: want.append(0); continue
            e = S.edge((ca, yL), (cb, yR))
            if not e: want.append(0); continue
            want += bytes([len(e), min(e)]) + b"".join(col_bytes(y) for c, y in sorted(e.items()))
    chunks, cj, cw = [], b"", b""                                      # (the output buffer: 4 KB)
    for j, w in out:
        if len(cw) + len(w) > 3800: chunks.append((cj + b"\xFF", cw)); cj, cw = b"", b""
        cj += j; cw += bytes(w)
    return chunks + [(cj + b"\xFF", cw)]


def build(pose, jobs, name="rom-zonestepv"):
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    emit_vsetup(a)
    a.ldw(2, VDN - 1); a.ld(0x48, 0)
    for k in range(1, 8): b1(a, 0x48 + k, 0x48)
    for _ in range((len(VERTS) + 7) // 8): a.stm(0x48, 0x4F, ireg=2)
    a.ldw(2, YT - 1)
    for _ in range(16): a.stm(0x48, 0x4F, ireg=2)
    emit_jobs(a)
    a.label("B"); a.jmp("B")
    emit_vtx(a); emit_yqc(a); emit_yq(a); emit_clip(a); emit_eside(a); emit_edge(a); emit_heb(a); emit_cdv(a); SN.emit_arith(a)
    b = Asm(CODE2); B.emit_subs(b); y = Asm(YSHT); emit_ysh(y)
    a.labels.update(b.labels); a.labels.update(y.labels); b.labels.update(a.labels); y.labels.update(a.labels)
    code, code2 = a.assemble(), b.assemble(); y.assemble(); yq_table(y, a.labels)
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert JOBS + len(jobs) <= 0xA000
    dst = ZN.make_rom([(CODE, code), (CODE2, code2), (YSHT, bytes(y.buf)), (POSE, ZN.pose_bytes([pose])), (JOBS, jobs), (SN.QSQ, SN.qsq_bytes())]
                      + ZN.rom_tables(a.labels) + vtables(), name)
    return dst, a.labels, len(code)


def test(ts):
    ok = True
    for t in ts:
        pose = M.pose(t)
        for ci, (jobs, want) in enumerate(jobs_of(pose)):
            dst, lab, n = build(pose, jobs)
            cyc, d = N.run(dst, lab, ram=(OUT, len(want)))
            got = bytes(d) if d else b""
            bad = next((k for k in range(len(want)) if k >= len(got) or got[k] != want[k]), None)
            ok &= bad is None
            print(f"pose {t} ({ci}): {len(want)} out bytes, {cyc} cycles" + ("" if bad is None else f"; first difference at byte {bad}: got {got[bad:bad + 8].hex()} want {want[bad:bad + 8].hex()}"))
    print("edges exact:", ok)


if __name__ == "__main__":
    test([float(x) for x in sys.argv[1:]] or [i / 10 for i in range(10)])
