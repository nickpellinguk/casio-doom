#!/usr/bin/env python3
"""(An FX-8000G demo: about 5.4 KB of the 8 KB RAM; not for the 2 KB fx-7000G.) zonestep.py's window stage natively: the walk, windows, faces, openings, creases, corners.

Windows are column spans in RAM: x0, x1, then per column (top, bottom) in quarter rows (bytes: the screen is
0..255); (255, 0) is an empty column. The screen's window is the arena's first; a node's window is cut from
its parent's (OPEN) and stored after it, so a path's windows sit one after another.
A side (PROJ, zonestepnative.py's vertices, clipping and ESIDE) draws:
  - faces: two edges (EY: their ends' y; EDGE into the column buffer EB, top and bottom), then per column
    lo = max(top, window top), hi = min(bottom, window bottom), its span when lo < hi (FACE);
  - creases: one edge, per column a dot's row where window top <= y <= bottom (CREASE);
  - corners: at a true end's column X >> 4, per owner pair the window-clamped span (at that column and the next).
The walk (a hybrid): the camera's zone from stored lists (its sides, its openings walked into: each with a mask of
the view sectors that keep it); beyond, each zone's sides at run time, back-facing ones skipped (FACING).
An opening: its camera test, else its quad cut to the parent window (empty: not walked into).
Toggles run along the rows: a toggle flips the colour from its column on. Each face, crease or corner toggles the
rows where its span differs from its last column's (RT: a row range XORed into a column; BT: one row); the fill is
then a byte XOR from column to column, 8 columns at a time, straight to the LCD.

    python3 examples/stellar/zonewalknative.py       # the walk's poses: the toggle bitmap against zonestep.py
    RAMPS=1 python3 examples/stellar/zonewalknative.py walk  # the looping walk ROM (out/rom-zoneramps), frame 0's cycles, the LCD checked
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import zonenative as ZN
from zonenative import N, Asm, L, ld16, mov16, add16, sub16, test8, M
from zonenative import PX, PZ, EYH
import zonepolynative as B
from zonepolynative import b1, set_ireg, ld_ptr, st_ptr, CODE, CODE2, POSE
import zonescreennative as SN
import zonescreenxor as X
import zoneportal as ZP
import zonestep as S
import zonestepnative as Z
from zonestepnative import VREC, TRA, TRB, CAB, VID
CODE3, CODE4, CODE5, CODE6 = 0xB140, 0xB5A0, 0x8010, 0xAA00                                   # ROM: free past the kept firmware at $B120..$B13F
from zonescreenbyte import SIDEP

TCR = 0xAE00                                      # ROM: (the end of CODE6's room)
TPG, TBT = 0x1600, 0x1700                         # ROM: per byte y its row; per row its in-byte suffix bits (+ $80: per byte index its page)
POSK = 0x9580                                     # ROM (the hybrid walk): per side its facing key (FACING)
FARS, ZLT, SBT = 0x9600, 0x9700, 0x97E0   # ROM: per side its far zone ($1F: not an opening) | $80 on
                                                  # z | $40 when its inside is below its plane, and (+ $80) the
                                                  # far zone's side behind it; per zone its side list (lo, hi + $20) and
                                                  # its stored lists (+ $40, + $60); per sector its mask bits
ZDAT, HYBC = 0x9800, 0x9A30                       # ROM: the lists; the walk's code (to $9FD0)
SIDT = 0x8400                                     # ROM: per side its record's address (lo: SIDT, hi: SIDT + $80); records
EB = 0x4000                                       # RAM: the column buffer: per column the top edge's y, the bottom's (+ $8000)
ARENA, ARENA_END = 0x4180, 0x4800                 # RAM: windows
WPT = 0x5A30                                      # RAM: per depth its window's address
NO, SG, SNN, WD, CW, SR, NW, FP, FN = 0x5A50, 0x5A52, 0x5A54, 0x5A56, 0x5A5A, 0x5A5C, 0x5A5E, 0x5A60, 0x5A62
CC, RG, CK = 0x5A63, 0x5A64, 0x5A66               # a corner: its column, its window pair; the end
OSLOT, SLT, PLT = 0x9100, 0x9180, 0x90E0           # ROM: per side its cache slot ($FF: none); slot addresses (lo, hi + $40); pool (lo, hi + $10)
VAL, POOLN, GSIDE = 0x5DA0, 0x5A88, 0x5A89         # RAM: per slot 1 once cached this frame; clipped records used; the side
NPOOL = 8
DEP, ZCAM, BLH, RBP, CAM4, RST = 0x5A76, 0x5A77, 0x5A78, 0x5A7A, 0x5A7C, 0x5940   # RAM: the depth; the camera's zone;
                                                  # the sector's mask bits; the stored lists' pointer; its facing bytes;
                                                  # per depth (list lo, hi, came, -) kept while deeper (the CPU stack
                                                  # grows down from $5940)
CUR = 0x5A72                                      # RAM: the depth's list pointer (lo, hi), came, -
# FACING: a side at pos on axis ax faces the camera (coordinate p, 1/256ths) when p > 256 pos (its inside above), i.e.
# (p - 1) >> 8 >= pos; or p < 256 pos (below), i.e. 255 - (p >> 8) >= 256 - pos. Per frame CAM4 = those bytes for x
# (above, below), z (above, below); per side its key (pos, or 256 - pos) and (FARS bits 7, 6) which byte.
MAXD = 11                                         # (RST to HE)
WX = 0x5A80                                       # RAM: the node's window x0, x1 (set with its CW)
HDR = 15                                          # side record: id0, id1, ax, 512 pos, 256 a0, 256 a1, opening top, bottom,
                                                  # creases' offset, owners' offsets (end 0, 1), faces; then the lists


def tog_tables():
    """Row toggles (a toggle flips the colour from its column on, along its row): per byte y its row (y + 2) >> 2
    (64: off the bottom); per row r the bits of rows r.. in r's byte (64: 0), and (+ $80) r's page (64: BM + 8, not written)."""
    rows = bytes(min((v + 2) >> 2, 64) for v in range(256))
    lcd = [(0x8 >> (w % 4)) << (4 * (w // 4)) for w in range(8)]
    suf = bytes(sum(lcd[w] for w in range(r & 7, 8)) if r < 64 else 0 for r in range(65))
    pgr = bytes(ZN.BM + (r >> 3) for r in range(65))
    return [(TPG, rows), (TBT, suf), (TBT + 0x80, pgr)]


def hybrid():
    """The hybrid walk's level data (zonestep.py's HYB) and the stored lists from the sector lists: the camera
    zone's sides and its openings walked into, each with a mask of the sectors that keep it."""
    h = S.HYB
    out = dict(far=[0x7F if f is None else f for f in h["far"]], back=[0xFF if b is None else b for b in h["back"]],
               sgn=h["sgn"], zs=h["zs"], nz=len(h["zs"]), root={})
    for (z, sec), tb in S.sectors().items():
        for o, d, g, sd in S.parse(tb):
            if d == 0:
                for x in sd: out["root"][(z, 0, x)] = out["root"].get((z, 0, x), 0) | 1 << sec
            elif d == 1: out["root"][(z, 1, g)] = out["root"].get((z, 1, g), 0) | 1 << sec
    return out


HY = hybrid()


def hybrid_tables():
    ng, nz = len(SIDEP), HY["nz"]
    assert ng <= 0x80 and nz <= 0x20
    fars = bytearray(0x100); posk = bytearray(0x80); zlt = bytearray(0x80); data = bytearray()
    import zonepolyflat as PF
    assert nz < 0x1F
    for (z, si), g in PF.GID.items():
        ax, pos, a0, a1, sg, fz = ZP.SIDES[z][si]; neg = sg < 0; assert 1 <= pos <= 255
        fars[g] = (0x1F if HY["far"][g] == 0x7F else HY["far"][g]) | (0x80 if ax == "z" else 0) | (0x40 if neg else 0)
        fars[0x80 + g] = HY["back"][g]; posk[g] = 256 - pos if neg else pos
    for z in range(nz):
        adr = ZDAT + len(data); zlt[z], zlt[0x20 + z] = adr & 0xFF, adr >> 8; data += bytes(HY["zs"][z]) + b"\xFF"
    for z in range(nz):
        adr = ZDAT + len(data); zlt[0x40 + z], zlt[0x60 + z] = adr & 0xFF, adr >> 8
        for k in (0, 1):
            for (z_, k_, g), m in sorted(HY["root"].items()):
                if z_ == z and k_ == k: data += bytes([g, m & 0xFF, m >> 8])
            data += b"\xFF"
    sbt = b"".join(bytes([1 << s if s < 8 else 0, 1 << (s - 8) if s >= 8 else 0]) for s in range(16))
    assert ZDAT + len(data) <= HYBC, hex(ZDAT + len(data))
    return [(POSK, bytes(posk)), (FARS, bytes(fars)), (ZLT, bytes(zlt)), (SBT, sbt), (ZDAT, bytes(data))]


def cache_tables():
    """Projection cache: a slot (17 bytes in the bitmap pages' unused columns $60..) per side that is an opening."""
    ops = sorted(g for g in range(len(SIDEP)) if HY["far"][g] != 0x7F)
    assert len(ops) <= 45
    osl = bytearray([0xFF] * 128)
    for k, g in enumerate(ops): osl[g] = k
    sl = [((ZN.BM + k // 9) << 8) + 0x60 + 17 * (k % 9) for k in range(len(ops))]
    pl = [((ZN.BM + 5 + j // 4) << 8) + 0x61 + 0x20 * (j % 4) for j in range(NPOOL)]
    st = bytearray(0x80); pt = bytearray(0x20)
    for k, v in enumerate(sl): st[k], st[0x40 + k] = v & 0xFF, v >> 8
    for j, v in enumerate(pl): pt[j], pt[0x10 + j] = v & 0xFF, v >> 8
    return [(OSLOT, bytes(osl)), (SLT, bytes(st)), (PLT, bytes(pt))]


def emit_sprojc(a):
    """SPROJC: SPROJ for side GSIDE, kept for the frame when the side is an opening (its parent node draws it first)."""
    def ld8(r, adr): a.ldw(0, adr); a.ldm(r, r, ireg=0, bank1=True)
    def st8(r, adr): a.ldw(0, adr - 1); a.stm(r, r, ireg=0, bank1=True)
    def slot_k():                                # bank-1 $4E = the side's slot
        ld8(0x4F, GSIDE); a.movrr0(0x38, 0x4F); a.ld(0x78, OSLOT >> 8); a.ld_io(0x1C, 0, 0); a.movrr(0x4E, 0x1C)
    def val_i0():                                # I0 = VAL + k
        b1(a, 0x57, 0x4E); a.sb(0x57, (-(VAL & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, VAL >> 8)
    def slot_ptr():                              # bank-1 $40:$41 = the slot's address
        b1(a, 0x57, 0x4E); a.sb(0x57, (-(SLT & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, SLT >> 8); a.ld_io(0x1C, 0, 0); a.ld_io(0x1D, 0, 0x40); a.movrr(0x40, 0x1C); a.movrr(0x41, 0x1D)
    a.label("SPROJC")
    slot_k(); b1(a, 0x57, 0x4E); a.xr(0x57, 0xFF); a.jmp("SPROJ", cc="NZ", neg=True)
    val_i0(); a.ld_io(0x1C, 0, 0); a.movrr(0x57, 0x1C); a.an(0x57, 0xFF); a.jmp("SC_m", cc="NZ", neg=True)
    slot_ptr(); set_ireg(a, 1, 0x40, 0x41)
    a.ldm(0x68, 0x6B, ireg=1, bank1=True); a.ldm(0x70, 0x73, ireg=1, bank1=True)
    a.ldm(0x08, 0x0F, ireg=1, bank1=False); a.ldm(0x10, 0x10, ireg=1, bank1=False)
    a.ldw(2, CAB - 1); a.stm(0x08, 0x0F, ireg=2, bank1=False); a.stm(0x10, 0x10, ireg=2, bank1=False); a.rtn()
    a.label("SC_m")
    a.cal("SPROJ"); slot_k()
    nc = L("sc")
    b1(a, 0x57, 0x70); a.xr(0x57, 0xFF); a.jmp(nc, cc="NZ")
    # clipped: its end records (TRA, TRB) to the pool
    ld8(0x4D, POOLN); b1(a, 0x57, 0x4D); a.xr(0x57, NPOOL); a.jmp("SC_x", cc="NZ", neg=True)
    b1(a, 0x4C, 0x4D); a.sb(0x4D, 0xFF); st8(0x4D, POOLN)
    b1(a, 0x57, 0x4C); a.sb(0x57, (-(PLT & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, PLT >> 8); a.ld_io(0x1C, 0, 0); a.ld_io(0x1D, 0, 0x10); a.movrr(0x40, 0x1C); a.movrr(0x41, 0x1D)
    b1(a, 0x42, 0x40); b1(a, 0x43, 0x41); a.sb(0x42, 1); set_ireg(a, 2, 0x42, 0x43)        # (stm pre-increments)
    a.ldw(1, TRA)
    for _ in range(4): a.ldm(0x08, 0x0F, ireg=1, bank1=False); a.stm(0x08, 0x0F, ireg=2, bank1=False)
    b1(a, 0x57, 0x40); a.sb(0x57, 1); a.movrr0(0x1C, 0x57)                              # records: - TRA + the entry
    for rp in (0x68, 0x6A): a.addrr(rp, 0x1C); b1(a, rp + 1, 0x41)
    a.label(nc)
    slot_ptr(); a.sb(0x40, 1); set_ireg(a, 2, 0x40, 0x41)                                # (no carry: slots don't start at $00)
    a.stm(0x68, 0x6B, ireg=2, bank1=True); a.stm(0x70, 0x73, ireg=2, bank1=True)
    a.ldw(1, CAB); a.ldm(0x08, 0x0F, ireg=1, bank1=False); a.ldm(0x10, 0x10, ireg=1, bank1=False)
    a.stm(0x08, 0x0F, ireg=2, bank1=False); a.stm(0x10, 0x10, ireg=2, bank1=False)
    val_i0(); a.ld0(0x1C, 1); a.st_io(0x1C, 0, 0)
    a.label("SC_x"); a.rtn()


def side_records():
    recs = []
    for g, sp in enumerate(SIDEP):
        ax, pos, E0, E1, a0, a1, hs, opn, faces, creases, ends = sp
        w = lambda v: [v & 0xFF, (v >> 8) & 0xFF]
        ot, ob = (hs[opn[1]], hs[opn[0]]) if opn[0] != 255 else (0, 0)
        fb = []
        for f in faces:
            lo, hi = f[0], f[1]; lo1, hi1 = (f[2], f[3]) if len(f) > 2 else (lo, hi)
            fb += [hs[hi], hs[hi1], hs[lo], hs[lo1]]
        cb = [len(creases)] + [v for sl, cond in creases for v in (hs[sl], cond)]
        ow = [[len(X.OWN.get((g, e), []))] + [v for t in X.OWN.get((g, e), []) for v in t] for e in (0, 1)]
        oc = HDR + len(fb); o0 = oc + len(cb); o1 = o0 + len(ow[0])
        r = bytes([VID[E0], VID[E1], ax] + w(512 * pos) + w(256 * a0) + w(256 * a1) + [ot, ob, oc, o0, o1, len(faces) | (0x40 if creases else 0) | (0x80 if ow[0][0] or ow[1][0] else 0)]
                  + fb + cb + ow[0] + ow[1])
        assert len(r) < 256 and len(faces) <= 1
        recs.append(r)
    adr, data = SIDT + 0x100, bytearray()
    lo, hi = bytearray(0x80), bytearray(0x80)
    for g, r in enumerate(recs): a_ = adr + len(data); lo[g], hi[g] = a_ & 0xFF, a_ >> 8; data += r
    return [(SIDT, bytes(lo + hi) + bytes(data))]


def emit_walk(a, o=None, w=None):
    def ld8(r, adr): a.ldw(0, adr); a.ldm(r, r, ireg=0, bank1=True)
    def st8(r, adr): a.ldw(0, adr - 1); a.stm(r, r, ireg=0, bank1=True)

    def sat(dst, lo, hi, bias=True):             # bank-1 dst = y (lo, hi; + $8000 when bias) clamped to 0..255
        k = L("st"); b1(a, 0x57, hi)
        if bias: a.xr(0x57, 0x80)
        else: a.an(0x57, 0xFF)
        a.jmp(k + "o", cc="NZ"); b1(a, dst, lo); a.jmp(k + "d")
        a.label(k + "o"); a.ld(dst, 0); a.bit_i(hi, 0x80); a.jmp(k + "d", cc="NZ" if bias else "NZ", neg=not bias)
        a.ld(dst, 0xFF)
        a.label(k + "d")

    # RT: rows row(y bank-1 $58) .. row(y $59) (either order; none when equal) toggled at column bank-1 $74. BT: row bank-1
    # $58 toggled at $74. (Use I0, bank-0 $06, $07, $1C, bank-1 $57, $5A..$5F.)
    a.label("RT")
    a.ldw(0, TPG); a.movrr0(0x06, 0x58); a.ld_ro(0x5A, 0x06, ireg=0); a.movrr0(0x06, 0x59); a.ld_ro(0x5B, 0x06, ireg=0)
    a.label("RTR")                                                                  # (rows given: $5A, $5B)
    ok, df, lp, ls = L("ro"), L("rd"), L("rl"), L("rs")
    a.movrr0(0x1C, 0x5B); b1(a, 0x57, 0x5A); a.subrr(0x57, 0x1C); a.jmp("RT_x", cc="NZ", neg=True); a.jmp(ok, cc="C")
    b1(a, 0x57, 0x5A); b1(a, 0x5A, 0x5B); b1(a, 0x5B, 0x57)
    a.label(ok)                                                                     # rows a = $5A < b = $5B
    a.ldw(0, TBT); a.movrr0(0x06, 0x5A); a.ld_ro(0x5C, 0x06, ireg=0); a.movrr0(0x07, 0x5B); a.ld_ro(0x5D, 0x07, ireg=0)
    a.ldw(0, TBT + 0x80); a.ld_ro(0x5E, 0x06, ireg=0); a.ld_ro(0x5F, 0x07, ireg=0)  # their pages
    a.movrr0(0x38, 0x74); b1(a, 0x78, 0x5E)                                          # I0: a's byte
    def xm(m):                                   # [I0] ^= bank-1 m
        a.movrr0(0x1C, m); a.ld_dec(0x57, 0); a.xorrr(0x57, 0x1C); a.st_inc(0x57, 0)
    a.movrr0(0x1C, 0x5F); b1(a, 0x57, 0x5E); a.subrr(0x57, 0x1C); a.jmp(df, cc="NZ")
    a.movrr0(0x1C, 0x5D); a.xorrr(0x5C, 0x1C); xm(0x5C); a.rtn()                     # one byte: rows a .. b - 1
    a.label(df); xm(0x5C)                                                           # a's byte: rows a ..
    a.label(lp); a.sb(0x78, 0xFF)
    a.movrr0(0x1C, 0x5F); b1(a, 0x57, 0x78); a.subrr(0x57, 0x1C); a.jmp(ls, cc="NZ", neg=True)
    a.ld_dec(0x57, 0); a.xr(0x57, 0xFF); a.st_inc(0x57, 0); a.jmp(lp)                # whole bytes between
    a.label(ls); b1(a, 0x57, 0x5F); a.xr(0x57, ZN.BM + 8); a.jmp("RT_x", cc="NZ", neg=True)   # b = 64: nothing below
    a.xr(0x5D, 0xFF); xm(0x5D)                                                      # b's byte: rows .. b - 1
    a.label("RT_x"); a.rtn()
    a.label("BT")
    a.movrr0(0x06, 0x58); a.ldw(0, ZN.ROWPG); a.ld_ro(0x5A, 0x06, ireg=0); a.ldw(0, ZN.ROWBIT); a.ld_ro(0x5B, 0x06, ireg=0)
    b1(a, 0x78, 0x5A); a.movrr0(0x38, 0x74); a.ld_io(0x07, 0, 0); a.xorrr(0x5B, 0x07); a.movrr0(0x07, 0x5B); a.st_io(0x07, 0, 0)
    a.rtn()

    # SPROJ: side record at SR -> records $68, $6A (left end first), ids $70, $71 ($FF: clipped), $73 = 1 when
    # swapped, CAB (ESIDE); bank-1 $72 = 1, or 0 (nothing in front)
    a.label("SPROJ")
    ld_ptr(a, 0x74, SR); set_ireg(a, 1, 0x74, 0x75); a.ldm(0x70, 0x71, ireg=1, bank1=True)
    for v in (0x70, 0x71): b1(a, 0x5F, v); a.cal("VTX1")
    for v, rp in ((0x70, 0x68), (0x71, 0x6A)):
        b1(a, rp, v); a.shl(rp, 4); b1(a, rp + 1, v); a.shr(rp + 1, 4); a.sb(rp + 1, (-(VREC >> 8)) & 0xFF); a.sb(rp, 0xFF)
    both, go = L("pb"), L("pg")
    for rp in (0x68, 0x6A):
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x1C, 0, 4); test8(a, 0x1C); a.jmp(both, cc="NZ", neg=True)
    a.jmp(go)
    a.label(both)
    a.cal("CLIP"); b1(a, 0x57, 0x5F); a.an(0x57, 0xFF); a.jmp("PR_n", cc="NZ", neg=True)
    a.ld(0x68, TRA & 0xFF); a.ld(0x69, TRA >> 8); a.ld(0x6A, TRB & 0xFF); a.ld(0x6B, TRB >> 8)
    a.ld(0x70, 0xFF); a.ld(0x71, 0xFF)
    a.label(go)
    a.ld(0x73, 0)
    set_ireg(a, 0, 0x68, 0x69); a.ld_io(0x20, 0, 5); a.ld_io(0x21, 0, 6)
    set_ireg(a, 0, 0x6A, 0x6B); a.ld_io(0x22, 0, 5); a.ld_io(0x23, 0, 6)
    sw = L("ps"); a.movrr(0x40, 0x22); a.movrr(0x41, 0x23); a.subm(0x40, 0x20, 2)
    a.bit_i(0x41, 0x80); a.jmp(sw, cc="NZ")                                     # XB - XA >= 0: in order (bit_i: NZ when clear)
    a.ld(0x73, 1)
    for k in range(2): b1(a, 0x57, 0x68 + k); b1(a, 0x68 + k, 0x6A + k); b1(a, 0x6A + k, 0x57)
    b1(a, 0x57, 0x70); b1(a, 0x70, 0x71); b1(a, 0x71, 0x57)
    a.label(sw)
    for rp, dst in ((0x68, 0x20), (0x6A, 0x24)):
        set_ireg(a, 0, rp, rp + 1); a.ld_io(dst, 0, 13); a.ld_io(dst + 1, 0, 14)              # the column (VTX)
    a.cal("ESIDE"); a.ld(0x72, 1); a.rtn()
    a.label("PR_n"); a.ld(0x72, 0); a.rtn()

    # EY: height indices bank-1 $64 (the side's end 0), $65 (end 1) -> bank-0 $22:$23 yL, $26:$27 yR
    a.label("EY")
    ns = L("ey"); a.an(0x73, 0xFF); a.jmp(ns, cc="NZ", neg=True)
    b1(a, 0x57, 0x64); b1(a, 0x64, 0x65); b1(a, 0x65, 0x57)
    a.label(ns)
    for e, dst in ((0, 0x74), (1, 0x76)):
        a.cal(f"YQE{e}"); a.movrr(dst, 0x24); a.movrr(dst + 1, 0x25)
    a.movrr0(0x22, 0x74); a.movrr0(0x23, 0x75); a.movrr0(0x26, 0x76); a.movrr0(0x27, 0x77); a.rtn()

    # EDS0, EDS1: EDGE into the column buffer's top, bottom slot
    for slot in (0, 1):
        a.label(f"EDS{slot}")
        ld8(0x40, CAB + 8); b1(a, 0x41, 0x40); a.shl(0x40, 2); a.shr(0x41, 6)
        adr = EB - 1 + 2 * slot; a.ld0(0x00, adr & 0xFF); a.ld0(0x01, adr >> 8); a.addm(0x40, 0x00, 2)
        set_ireg(a, 2, 0x40, 0x41); a.jmp("EDGE")

    # RNG: the side's columns (CAB) within window CW -> bank-1 $74 the first, $75 the count (0: none),
    # $44, $45 the window's x0, x1, $76:$77 CW; I1 its pair at $74, I2 the column buffer's
    a.label("RNG")
    ld_ptr(a, 0x76, CW); set_ireg(a, 0, 0x76, 0x77); a.ldm(0x44, 0x45, ireg=0, bank1=True)
    a.ldw(0, CAB + 7); a.ldm(0x46, 0x47, ireg=0, bank1=True)                        # n, start
    b1(a, 0x42, 0x47); a.movrr0(0x1C, 0x46); a.addrr(0x42, 0x1C)                    # end
    k1, k2, no = L("r1"), L("r2"), L("rn")
    b1(a, 0x74, 0x47); a.movrr0(0x1C, 0x44); b1(a, 0x57, 0x74); a.subrr(0x57, 0x1C); a.jmp(k1, cc="C", neg=True); b1(a, 0x74, 0x44)
    a.label(k1)
    a.movrr0(0x1C, 0x45); b1(a, 0x57, 0x42); a.subrr(0x57, 0x1C); a.jmp(k2, cc="C"); b1(a, 0x42, 0x45)
    a.label(k2)
    b1(a, 0x75, 0x42); a.movrr0(0x1C, 0x74); a.subrr(0x75, 0x1C); a.jmp(no, cc="C"); a.jmp(no, cc="NZ", neg=True)
    b1(a, 0x57, 0x74); a.movrr0(0x1C, 0x44); a.subrr(0x57, 0x1C); a.shl(0x57, 1); a.sb(0x57, 0xFE)
    b1(a, 0x40, 0x76); b1(a, 0x41, 0x77); a.movrr0(0x00, 0x57); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); set_ireg(a, 1, 0x40, 0x41)
    b1(a, 0x40, 0x74); b1(a, 0x41, 0x74); a.shl(0x40, 2); a.shr(0x41, 6); (EB & 0xFF) == 0 or exit('EB'); a.sb(0x41, (-(EB >> 8)) & 0xFF)   # EB + 4 s (EB's low byte 0)
    set_ireg(a, 2, 0x40, 0x41); a.rtn()
    a.label(no); a.ld(0x75, 0); a.rtn()

    # FACE: the column buffer's two edges in window CW -> row toggles: per column the rows where its span
    # rows (lo, hi) differ from the last column's (bank-0 $0E, $0F; an empty span: (lo, lo) of the last), and after the
    # last column its span again ($0D = 1 until a span is seen)
    a.label("FACE")
    a.cal("RNG"); a.an(0x75, 0xFF); a.jmp("FA_x", cc="NZ", neg=True)
    a.ld0(0x0D, 1)
    # the screen's window (depth 0): every pair (0, 255), so no clamps (EDGE's bytes are on the screen)
    fl_ = L("fw"); b1(a, 0x57, 0x76); a.xr(0x57, ARENA & 0xFF); a.jmp(fl_, cc="NZ")    # (RNG: CW in $76:$77)
    b1(a, 0x57, 0x77); a.xr(0x57, ARENA >> 8); a.jmp("FA_s", cc="NZ", neg=True)
    a.label(fl_)
    def span(a, nx):                             # bank-1 $46 lo, $47 hi this column (lo >= hi: empty) -> toggles
        ne, nf, s1, s2 = L("fe"), L("ff"), L("f1"), L("f2")
        a.ldw(0, TPG); a.movrr0(0x06, 0x46); a.ld_ro(0x46, 0x06, ireg=0); a.movrr0(0x06, 0x47); a.ld_ro(0x47, 0x06, ireg=0)  # rows
        a.movrr0(0x1C, 0x47); b1(a, 0x57, 0x46); a.subrr(0x57, 0x1C); a.jmp(ne, cc="C")             # lo < hi
        a.an0(0x0D, 0xFF); a.jmp(nx, cc="NZ"); a.movrr(0x46, 0x0E); a.movrr(0x47, 0x0E); a.jmp(nf)  # empty
        a.label(ne); a.an0(0x0D, 0xFF); a.jmp(nf, cc="NZ", neg=True)
        a.movrr0(0x0E, 0x46); a.movrr0(0x0F, 0x46); a.ld0(0x0D, 0)                                  # the first
        a.label(nf)
        for v, pv, sk in ((0x46, 0x0E, s1), (0x47, 0x0F, s2)):
            a.tsbm(v, pv, 1); a.jmp(sk, cc="NZ", neg=True)
            # rows v, pv in one byte (most): its bits SUF[v] ^ SUF[pv] (either order), else RTR
            sl = L("fl")
            a.ldw(0, TBT + 0x80); a.movrr0(0x06, v); a.ld_ro(0x5E, 0x06, ireg=0); a.ld_ro(0x5F, pv, ireg=0)
            a.movrr0(0x1C, 0x5F); b1(a, 0x57, 0x5E); a.subrr(0x57, 0x1C); a.jmp(sl, cc="NZ")
            a.ldw(0, TBT); a.ld_ro(0x5C, 0x06, ireg=0); a.ld_ro(0x5D, pv, ireg=0); a.movrr0(0x1C, 0x5D); a.xorrr(0x5C, 0x1C)
            a.movrr0(0x38, 0x74); b1(a, 0x78, 0x5E); a.movrr0(0x1C, 0x5C); a.ld_dec(0x57, 0); a.xorrr(0x57, 0x1C); a.st_inc(0x57, 0)
            a.jmp(sk)
            a.label(sl); b1(a, 0x5A, v); a.movrr(0x5B, pv); a.cal("RTR")
            a.label(sk)
        a.movrr0(0x0E, 0x46); a.movrr0(0x0F, 0x47)
    def close(a):                                # after the last column: its span toggled once more (on the screen)
        k = L("fc"); a.an0(0x0D, 0xFF); a.jmp(k, cc="NZ"); b1(a, 0x57, 0x74); a.sb(0x57, 96); a.jmp(k, cc="C", neg=True)
        a.movrr(0x5A, 0x0E); a.movrr(0x5B, 0x0F); a.cal("RTR")
        a.label(k); a.rtn()
    a.label("FA_l")
    a.ldm(0x40, 0x43, ireg=2, bank1=True); a.ldm(0x1E, 0x1F, ireg=1, bank1=False)      # the window's pair: bank 0, by lo, hi
    m1, m2, nx = L("m1"), L("m2"), L("fn")
    b1(a, 0x46, 0x40); a.tsbm(0x46, 0x1E, 1); a.jmp(m1, cc="C", neg=True); a.movrr(0x46, 0x1E)   # lo = max(top, the pair's)
    a.label(m1)
    b1(a, 0x47, 0x42); a.tsbm(0x47, 0x1F, 1); a.jmp(m2, cc="C"); a.movrr(0x47, 0x1F)             # hi = min(bottom, the pair's)
    a.label(m2)
    span(a, nx)
    a.label(nx); a.sb(0x74, 0xFF); a.sb(0x75, 1); a.jmp("FA_l", cc="NZ")
    close(a)
    a.label("FA_x"); a.rtn()
    # FA_s: the screen's window: no clamps, and a face's top row is never below its bottom row, so each edge is its
    # own: the first column toggles rows top .. bottom; after it, an edge toggles rows where its row changes (from
    # the last column's, bank-0 $0E top, $0F bottom); one column past the last, top .. bottom again. I0 = TPG
    # (the rows) between changes.
    s_ = o or a                                                                 # (in OPEN's block: ROM)
    def rng(a, v, pv, done):                     # rows bank-1 v, bank-0 pv toggled at $74 (one byte inline, else RTR)
        sl = L("fl")
        a.ldw(0, TBT + 0x80); a.movrr0(0x06, v); a.ld_ro(0x5E, 0x06, ireg=0); a.ld_ro(0x5F, pv, ireg=0)
        a.movrr0(0x1C, 0x5F); b1(a, 0x57, 0x5E); a.subrr(0x57, 0x1C); a.jmp(sl, cc="NZ")
        a.ldw(0, TBT); a.ld_ro(0x5C, 0x06, ireg=0); a.ld_ro(0x5D, pv, ireg=0); a.movrr0(0x1C, 0x5D); a.xorrr(0x5C, 0x1C)
        a.movrr0(0x38, 0x74); b1(a, 0x78, 0x5E); a.movrr0(0x1C, 0x5C); a.ld_dec(0x57, 0); a.xorrr(0x57, 0x1C); a.st_inc(0x57, 0)
        a.jmp(done)
        a.label(sl); b1(a, 0x5A, v); a.movrr(0x5B, pv); a.cal("RTR"); a.jmp(done)
    s_.label("FA_s")
    s_.ldm(0x40, 0x43, ireg=2, bank1=True)
    s_.ldw(0, TPG); s_.movrr0(0x06, 0x40); s_.ld_ro(0x46, 0x06, ireg=0); s_.movrr0(0x07, 0x42); s_.ld_ro(0x47, 0x07, ireg=0)
    s_.movrr0(0x0E, 0x46); s_.movrr0(0x0F, 0x47); b1(s_, 0x5A, 0x46); b1(s_, 0x5B, 0x47); s_.cal("RTR")
    lp, ct, cb, tk, bk, cl = L("sl"), L("st"), L("sb"), L("sk"), L("sq"), L("sc")
    s_.ldw(0, TPG)
    s_.label(bk); s_.sb(0x74, 0xFF); s_.sb(0x75, 1); s_.jmp(cl, cc="NZ", neg=True)
    s_.label(lp)
    s_.ldm(0x40, 0x43, ireg=2, bank1=True)
    s_.movrr0(0x06, 0x40); s_.ld_ro(0x46, 0x06, ireg=0); s_.tsbm(0x46, 0x0E, 1); s_.jmp(ct, cc="NZ")
    s_.label(tk)
    s_.movrr0(0x07, 0x42); s_.ld_ro(0x47, 0x07, ireg=0); s_.tsbm(0x47, 0x0F, 1); s_.jmp(cb, cc="NZ")
    s_.sb(0x74, 0xFF); s_.sb(0x75, 1); s_.jmp(lp, cc="NZ"); s_.jmp(cl)
    d1, d2 = L("s1"), L("s2")
    s_.label(ct); rng(s_, 0x46, 0x0E, d1)
    s_.label(d1); s_.movrr0(0x0E, 0x46); s_.ldw(0, TPG); s_.jmp(tk)
    s_.label(cb); rng(s_, 0x47, 0x0F, d2)
    s_.label(d2); s_.movrr0(0x0F, 0x47); s_.ldw(0, TPG); s_.jmp(bk)
    s_.label(cl); b1(s_, 0x57, 0x74); s_.sb(0x57, 96); k = L("sx"); s_.jmp(k, cc="C", neg=True)
    s_.movrr(0x5A, 0x0E); s_.movrr(0x5B, 0x0F); s_.cal("RTR")
    s_.label(k); s_.rtn()

    # OPEN: the column buffer's two edges cut to window CW -> the child window at CW's end (NW); bank-1 $72 = 1
    # when it has a column. A window: x0, x1, the pairs, then bounds L <= every lo, B >= every hi. An edge's
    # ends bound it between them, so an edge that never reaches into the window skips its clamp, and with both
    # skipped the child is the parent's pairs copied.
    a_ = a; a = o or a                           # (OPEN in its own block)
    a.label("OPEN")
    a.ld(0x72, 0); a.cal("RNG"); a.an(0x75, 0xFF); a.jmp("OP_x", cc="NZ", neg=True)
    def mx(dst, x, y, big):                      # bank-1 dst = max (big) or min of bank-0 x, y
        k = L("ox"); a.movrr(dst, x); a.movrr(0x57, x); a.subrr(0x57, y); a.jmp(k, cc="C", neg=big); a.movrr(dst, y); a.label(k)
    # the parent's bounds (bank-0 $10, $11) at CW + 2 + 2 (x1 - x0); NW 2 on; the child's header
    b1(a, 0x57, 0x45); a.movrr0(0x1C, 0x44); a.subrr(0x57, 0x1C); a.shl(0x57, 1); a.sb(0x57, 0xFE)
    b1(a, 0x48, 0x76); b1(a, 0x49, 0x77); a.movrr0(0x00, 0x57); a.ld0(0x01, 0); a.addm(0x48, 0x00, 2)
    b1(a, 0x4E, 0x48); b1(a, 0x4F, 0x49)                                         # (the parent's bounds' address)
    a.ld0(0x00, 2); a.addm(0x48, 0x00, 2); st_ptr(a, 0x48, NW)
    set_ireg(a, 0, 0x48, 0x49); a.movrr0(0x1C, 0x74); a.st_io(0x1C, 0, 0)
    b1(a, 0x57, 0x74); a.movrr0(0x1C, 0x75); a.addrr(0x57, 0x1C); a.movrr0(0x1C, 0x57); a.st_io(0x1C, 0, 1); a.adw(0, 1)
    tb, bb, tf = L("ot"), L("ob"), L("of")
    # the child's bounds: the parent's, tightened where an edge binds
    a.ld0(0x16, 0); a.ld0(0x17, 0xFF)
    b1(a, 0x57, 0x75); a.sb(0x57, 12); a.jmp(bb, cc="C")                     # narrow: no tests, bounds 0, 255 (always true)
    set_ireg(a, 0, 0x4E, 0x4F); a.ld_io(0x10, 0, 0); a.ld_io(0x11, 0, 1)
    for r in (0x16, 0x17): a.movrr(0x57, {0x16: 0x10, 0x17: 0x11}[r]); a.movrr0(r, 0x57)
    # the edges' ends: bank-0 $12, $13 (first column's top, bottom), $14, $15 (last's)
    a.ld_io(0x12, 2, 0); a.ld_io(0x13, 2, 2)
    b1(a, 0x4A, 0x74); a.movrr0(0x1C, 0x75); a.addrr(0x4A, 0x1C); a.sb(0x4A, 1)
    b1(a, 0x4B, 0x4A); a.shl(0x4A, 2); a.shr(0x4B, 6); a.ld0(0x02, EB & 0xFF); a.ld0(0x03, EB >> 8); a.addm(0x4A, 0x02, 2)
    set_ireg(a, 0, 0x4A, 0x4B); a.ld_io(0x14, 0, 0); a.ld_io(0x15, 0, 2)
    set_ireg(a, 0, 0x48, 0x49); a.adw(0, 1)
    tk, bk2 = L("o3"), L("o4")
    mx(0x4C, 0x12, 0x14, True); mx(0x4D, 0x13, 0x15, False)                                        # top max, bottom min
    a.movrr(0x57, 0x10); a.movrr0(0x1C, 0x4C); a.subrr(0x57, 0x1C); a.jmp(tk, cc="C", neg=True)    # L >= top max: free
    mx(0x4E, 0x12, 0x14, False); a.movrr0(0x1C, 0x4E); mx(0x4E, 0x10, 0x1C, True); a.movrr0(0x16, 0x4E)
    a.label(tk)
    b1(a, 0x57, 0x4D); a.subrr(0x57, 0x11); a.jmp(bk2, cc="C", neg=True)                           # bottom min >= B: free
    mx(0x4E, 0x13, 0x15, True); a.movrr0(0x1C, 0x4E); mx(0x4E, 0x11, 0x1C, False); a.movrr0(0x17, 0x4E)
    a.label(bk2)
    a.movrr(0x57, 0x10); a.movrr0(0x1C, 0x4C); a.subrr(0x57, 0x1C); a.jmp(tb, cc="C")              # L < top max: binds
    b1(a, 0x57, 0x4D); a.subrr(0x57, 0x11); a.jmp(tf, cc="C")                                      # bottom min < B
    # neither binds: the parent's pairs, copied (BUP: I0 the source - 1, I1 its last byte, I2 the child - 1)
    a.movrr(0x4A, 0x39); b1(a, 0x4B, 0x79); a.ld0(0x02, 1); a.ld0(0x03, 0); a.subm(0x4A, 0x02, 2)
    a.movrr(0x4E, 0x38); b1(a, 0x4F, 0x78); set_ireg(a, 2, 0x4E, 0x4F)
    set_ireg(a, 0, 0x4A, 0x4B)
    b1(a, 0x57, 0x75); a.shl(0x57, 1); a.movrr0(0x02, 0x57); a.addm(0x4A, 0x02, 2); set_ireg(a, 1, 0x4A, 0x4B)
    a.bup(); a.ld(0x72, 1)
    a.movrr(0x46, 0x16); a.movrr(0x47, 0x17); a.stm(0x46, 0x47, ireg=2, bank1=True); a.rtn()
    a.label(tb)
    b1(a, 0x57, 0x4D); a.subrr(0x57, 0x11); a.jmp(bb, cc="C")
    for lab, top, bot in ((tb, True, False), (tf, False, True), (bb, True, True)):
        if lab != tb: a.label(lab)
        lp = L("ol"); a.label(lp)
        a.ldm(0x40, 0x43, ireg=2, bank1=True); a.ldm(0x1E, 0x1F, ireg=1, bank1=False)   # the window's pair: bank 0, by lo, hi
        if top: k = L("o1"); b1(a, 0x46, 0x40); a.tsbm(0x46, 0x1E, 1); a.jmp(k, cc="C", neg=True); a.movrr(0x46, 0x1E); a.label(k)
        else: a.movrr(0x46, 0x1E)
        if bot: k = L("o2"); b1(a, 0x47, 0x42); a.tsbm(0x47, 0x1F, 1); a.jmp(k, cc="C"); a.movrr(0x47, 0x1F); a.label(k)
        else: a.movrr(0x47, 0x1F)
        a.movrr0(0x1C, 0x47); b1(a, 0x57, 0x46); a.subrr(0x57, 0x1C)
        e = L("oe"); a.jmp(e, cc="C", neg=True); a.ld(0x72, 1); a.jmp(e + "s")
        a.label(e); a.ld(0x46, 0xFF); a.ld(0x47, 0)
        a.label(e + "s"); a.stm(0x46, 0x47, ireg=0, bank1=True)
        a.sb(0x75, 1); a.jmp(lp, cc="NZ"); a.jmp("OP_t")
    a.label("OP_t"); a.movrr(0x46, 0x16); a.movrr(0x47, 0x17); a.stm(0x46, 0x47, ireg=0, bank1=True)
    a.label("OP_x"); a.rtn()
    a = a_

    # CREASE: the column buffer's top edge in window CW -> a dot's row y / 4 per column where window top <= y <= bottom,
    # as row toggles: the last column's dot row and this one's, where they differ (bank-0 $0C: the last's, $FF none);
    # after the last column the last dot again
    a.label("CREASE")
    a.cal("RNG"); a.an(0x75, 0xFF); a.jmp("CR_x", cc="NZ", neg=True)
    a.ld0(0x0C, 0xFF)
    a.label("CR_l")
    ck, nx, p1, p2 = L("cc"), L("cn"), L("c1"), L("c2")
    a.ldm(0x50, 0x53, ireg=2, bank1=True); a.ldm(0x18, 0x19, ireg=1, bank1=False)   # y; the window's top, bottom
    a.ld(0x5C, 0xFF)
    a.an(0x51, 0xFF); a.jmp(ck, cc="NZ")                                            # off the screen
    a.tsbm(0x50, 0x18, 1); a.jmp(ck, cc="C")                                        # y < top
    b1(a, 0x59, 0x50); a.tsbm0(0x19, 0x59, 1); a.jmp(ck, cc="C")                    # bottom < y
    b1(a, 0x5C, 0x50); a.shr(0x5C, 2)
    a.label(ck); a.tsbm(0x5C, 0x0C, 1); a.jmp(nx, cc="NZ", neg=True)               # the same row: nothing
    a.movrr(0x58, 0x0C); a.xr(0x58, 0xFF); a.jmp(p1, cc="NZ", neg=True); a.movrr(0x58, 0x0C); a.cal("BT")
    a.label(p1); b1(a, 0x58, 0x5C); a.xr(0x58, 0xFF); a.jmp(p2, cc="NZ", neg=True); b1(a, 0x58, 0x5C); a.cal("BT")
    a.label(p2); a.movrr0(0x0C, 0x5C)
    a.label(nx); a.sb(0x74, 0xFF); a.sb(0x75, 1); a.jmp("CR_l", cc="NZ")
    a.movrr(0x58, 0x0C); a.xr(0x58, 0xFF); a.jmp("CR_x", cc="NZ", neg=True)
    b1(a, 0x57, 0x74); a.sb(0x57, 96); a.jmp("CR_x", cc="C", neg=True); a.movrr(0x58, 0x0C); a.cal("BT")
    a.label("CR_x"); a.rtn()

    # SIDE: side record SR in window CW
    def rd_sr(r0, off, n=1, bank1=True):        # registers <- the side record's bytes at off
        ld_ptr(a, 0x40, SR); a.ld0(0x00, off); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); set_ireg(a, 1, 0x40, 0x41)
        a.ldm(r0, r0 + n - 1, ireg=1, bank1=bank1)
    def rd_so(r0, off):                         # a bank-1 register <- the side record's byte at off (I1 = SR)
        ld_ptr(a, 0x40, SR); set_ireg(a, 1, 0x40, 0x41); a.ld_io(0x00, 1, off); a.movrr(r0, 0x00)
    a.label("SIDE")
    a.cal("SPROJC"); a.an(0x72, 0xFF); a.jmp("SD_x", cc="NZ", neg=True)
    a.ldw(0, CAB); a.ldm(0x57, 0x57, ireg=0, bank1=True); a.an(0x57, 0xFF); a.jmp("SD_c", cc="NZ", neg=True)
    # no column in the window: no faces, no creases (corners: their own column test)
    a.ldw(0, WX); a.ldm(0x46, 0x47, ireg=0, bank1=True)                                            # the window's x0, x1
    a.ldw(0, CAB + 7); a.ldm(0x44, 0x45, ireg=0, bank1=True)   # the side's n, start
    a.movrr0(0x1C, 0x47); b1(a, 0x57, 0x45); a.subrr(0x57, 0x1C); a.jmp("SD_c", cc="C", neg=True)  # start >= x1
    b1(a, 0x57, 0x45); a.movrr0(0x1C, 0x44); a.addrr(0x57, 0x1C); a.movrr0(0x1C, 0x57)
    b1(a, 0x57, 0x46); a.subrr(0x57, 0x1C); a.jmp("SD_c", cc="C", neg=True)                        # start + n <= x0
    # faces
    # the header's flags byte (+14): bit 0 a face (at most one), bit 6 creases, bit 7 corner owners
    rd_sr(0x74, HDR - 1); st8(0x74, FN)                                         # (I1: the face, at HDR)
    a.label("SD_f")
    b1(a, 0x57, 0x74); a.an(0x57, 1); a.jmp("SD_r", cc="NZ", neg=True)
    a.ldm(0x64, 0x65, ireg=1, bank1=True); a.ldm(0x66, 0x67, ireg=1, bank1=True)
    a.ldw(0, WD - 1); a.stm(0x66, 0x67, ireg=0, bank1=True)                          # (the bottom's indices)
    a.cal("EY"); a.cal("EDS0")
    a.ldw(0, WD); a.ldm(0x64, 0x65, ireg=0, bank1=True); a.cal("EY"); a.cal("EDS1")
    a.cal("FACE")
    # creases
    a.label("SD_r")
    ld8(0x57, FN); a.an(0x57, 0x40); a.jmp("SD_c", cc="NZ", neg=True)
    rd_so(0x74, 11); ld_ptr(a, 0x40, SR); a.movrr0(0x00, 0x74); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2)
    set_ireg(a, 1, 0x40, 0x41); a.ldm(0x74, 0x74, ireg=1, bank1=True); st8(0x74, FN)
    a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, FP)
    a.label("SD_k")
    ld8(0x74, FN); a.an(0x74, 0xFF); a.jmp("SD_c", cc="NZ", neg=True); a.sb(0x74, 1); st8(0x74, FN)
    ld_ptr(a, 0x40, FP); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x64, 0x65, ireg=1, bank1=True)   # h, cond
    a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, FP)
    go = L("kg")
    a.an(0x65, 0xFF); a.jmp(go, cc="NZ", neg=True)
    # cond 1: H >= eye; 2: H <= eye
    b1(a, 0x57, 0x64); a.shl(0x57, 1); a.sb(0x57, (-(Z.HT & 255)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, Z.HT >> 8)
    a.ldm(0x08, 0x09, ireg=0, bank1=False)
    c2 = L("k2")
    b1(a, 0x57, 0x65); a.xr(0x57, 1); a.jmp(c2, cc="NZ")
    mov16(a, 0x0A, 0x08); sub16(a, 0x0A, EYH); test8(a, 0x0B, 0x80); a.jmp("SD_k", cc="NZ"); a.jmp(go)
    a.label(c2); mov16(a, 0x0A, EYH); sub16(a, 0x0A, 0x08); test8(a, 0x0B, 0x80); a.jmp("SD_k", cc="NZ")
    a.label(go)
    b1(a, 0x65, 0x64); a.cal("EY"); a.cal("EDS0"); a.cal("CREASE"); a.jmp("SD_k")
    # corners: per end k (left, right) that is true, its column in the window: the owners' spans
    a.label("SD_c")
    rd_so(0x57, HDR - 1); a.an(0x57, 0x80); a.jmp("SD_x", cc="NZ", neg=True)     # (the faces byte's bit 7: an end has owners)
    for k, rp, vid in ((0, 0x68, 0x70), (1, 0x6A, 0x71)):
        nk = L("ck")
        # the owners first (most ends have none): the side's end orig = k ^ swapped
        b1(a, 0x57, 0x73); a.xr(0x57, k); o1 = L("co")
        ld_ptr(a, 0x40, SR); set_ireg(a, 1, 0x40, 0x41)
        a.an(0x57, 0xFF); a.jmp(o1, cc="NZ"); a.ld_io(0x00, 1, 12); a.jmp(o1 + "d")
        a.label(o1); a.ld_io(0x00, 1, 13)
        a.label(o1 + "d")
        a.ld_ro(0x74, 0x00, 1); a.an(0x74, 0xFF); a.jmp(nk, cc="NZ", neg=True)          # the owners' count at SR + off
        a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); set_ireg(a, 1, 0x40, 0x41); a.adw(1, 1)
        st8(0x74, FN); a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, FP)
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x0C, 0, 11); a.ld_io(0x0D, 0, 12)
        test8(a, 0x0C); a.jmp(nk, cc="NZ"); test8(a, 0x0D); a.jmp(nk, cc="NZ")
        a.ld_io(0x08, 0, 5); a.ld_io(0x09, 0, 6); a.movrr(0x40, 0x08); a.movrr(0x41, 0x09)
        ps = L("cx"); a.didm(0x41, 0x40); a.bit_i(0x41, 0x08); a.jmp(ps, cc="NZ"); a.sb(0x41, 0x10)
        a.label(ps)
        a.an(0x41, 0xFF); a.jmp(nk, cc="NZ")                                          # off the screen
        ld_ptr(a, 0x44, CW); set_ireg(a, 0, 0x44, 0x45); a.ldm(0x46, 0x47, ireg=0, bank1=True)   # x0, x1
        a.movrr0(0x1C, 0x46); b1(a, 0x57, 0x40); a.subrr(0x57, 0x1C); a.jmp(nk, cc="C")     # cc < x0
        a.movrr0(0x1C, 0x47); b1(a, 0x57, 0x40); a.subrr(0x57, 0x1C); a.jmp(nk, cc="C", neg=True)   # cc >= x1
        st8(0x40, CC)
        b1(a, 0x57, 0x40); a.movrr0(0x1C, 0x46); a.subrr(0x57, 0x1C); a.shl(0x57, 1); a.sb(0x57, 0xFE)
        a.movrr0(0x04, 0x57); a.ld0(0x05, 0); a.addm(0x44, 0x04, 2); set_ireg(a, 0, 0x44, 0x45)
        a.ldm(0x46, 0x47, ireg=0, bank1=True); a.ldw(0, RG - 1); a.stm(0x46, 0x47, ireg=0, bank1=True)
        lp = L("cl")
        a.label(lp)
        ld8(0x74, FN); a.an(0x74, 0xFF); a.jmp(nk, cc="NZ", neg=True); a.sb(0x74, 1); st8(0x74, FN)
        ld_ptr(a, 0x40, FP); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x74, 0x75, ireg=1, bank1=True)   # ht, lt
        a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, FP)
        a.ldw(0, WD - 1); a.stm(0x75, 0x75, ireg=0, bank1=True)
        for h, j in ((0x74, 0), (None, 1)):
            if h is None: ld8(0x74, WD)
            b1(a, 0x6E, rp); b1(a, 0x6F, rp + 1); b1(a, 0x6C, 0x74); b1(a, 0x6D, 0x74); b1(a, 0x60, vid)
            a.cal("YQC"); a.movrr(0x40, 0x24); a.movrr(0x41, 0x25); sat(0x46, 0x40, 0x41, bias=False)
            st8(0x46, WD + 1 + j)
        ld8(0x46, WD + 1); ld8(0x47, WD + 2); a.ldw(0, RG); a.ldm(0x44, 0x45, ireg=0, bank1=True)
        m1, m2 = L("q1"), L("q2")
        a.movrr0(0x1C, 0x44); b1(a, 0x57, 0x46); a.subrr(0x57, 0x1C); a.jmp(m1, cc="C", neg=True); b1(a, 0x46, 0x44)
        a.label(m1)
        a.movrr0(0x1C, 0x45); b1(a, 0x57, 0x47); a.subrr(0x57, 0x1C); a.jmp(m2, cc="C"); b1(a, 0x47, 0x45)
        a.label(m2)
        # rows ((y >> 1) + 1) >> 1: toggles when the bottom's row > the top's
        for r, s_ in ((0x46, 0x44), (0x47, 0x45)):
            b1(a, s_, r); a.shr(s_, 1); a.sb(s_, 0xFF); a.shr(s_, 1)
        a.movrr0(0x1C, 0x45); b1(a, 0x57, 0x44); a.subrr(0x57, 0x1C); a.jmp(lp, cc="C", neg=True)
        ld8(0x74, CC); b1(a, 0x58, 0x46); b1(a, 0x59, 0x47); a.cal("RT")              # its column and the next
        a.sb(0x74, 0xFF); b1(a, 0x57, 0x74); a.sb(0x57, 96); a.jmp(lp, cc="C", neg=True)
        b1(a, 0x58, 0x46); b1(a, 0x59, 0x47); a.cal("RT"); a.jmp(lp)
        a.label(nk)
    a.label("SD_x"); a.rtn()


    # OPT: opening GSIDE (record SR) in window CW -> bank-1 $72 = 1 and its window at NW (the camera in it: CW), or 0
    a = w
    a.label("OPT")
    ld_ptr(a, 0x40, SR)
    # the camera in the opening: |d| < NEAR and a0 <= along <= a1 (d = 2 px - 512 pos, along = pz; or z, x)
    set_ireg(a, 1, 0x40, 0x41); a.adw(1, 2); a.ldm(0x10, 0x16, ireg=1, bank1=False)    # ax, P, A0, A1
    cz, cm, out = L("wz"), L("wm"), L("wo")
    test8(a, 0x10); a.jmp(cz, cc="NZ")
    mov16(a, 0x08, PX); mov16(a, 0x0A, PZ); a.jmp(cm)
    a.label(cz); mov16(a, 0x08, PZ); mov16(a, 0x0A, PX)
    a.label(cm)
    add16(a, 0x08, 0x08); sub16(a, 0x08, 0x11); ZN.addi16(a, 0x08, M.NEAR - 1)
    test8(a, 0x09); a.jmp(out, cc="NZ"); a.movrr(0x57, 0x08); a.sb(0x57, 2 * M.NEAR - 1); a.jmp(out, cc="C", neg=True)
    mov16(a, 0x0C, 0x0A); sub16(a, 0x0C, 0x13); test8(a, 0x0D, 0x80); a.jmp(out, cc="NZ")
    mov16(a, 0x0C, 0x15); sub16(a, 0x0C, 0x0A); test8(a, 0x0D, 0x80); a.jmp(out, cc="NZ")
    ld_ptr(a, 0x40, CW); st_ptr(a, 0x40, NW); a.ld(0x72, 1); a.rtn()                    # in it: the parent's window
    a.label(out)
    a.cal("SPROJC"); a.an(0x72, 0xFF); a.jmp("OT_n", cc="NZ", neg=True)
    a.ldw(0, CAB); a.ldm(0x57, 0x57, ireg=0, bank1=True); a.an(0x57, 0xFF); a.jmp("OT_n", cc="NZ", neg=True)
    # no column in the parent's window: nothing through it
    ld_ptr(a, 0x44, CW); set_ireg(a, 0, 0x44, 0x45); a.ldm(0x46, 0x47, ireg=0, bank1=True)       # the window's x0, x1
    a.ldw(0, CAB + 7); a.ldm(0x44, 0x45, ireg=0, bank1=True)                                       # the side's n, start
    a.movrr0(0x1C, 0x47); b1(a, 0x57, 0x45); a.subrr(0x57, 0x1C); a.jmp("OT_n", cc="C", neg=True)  # start >= x1
    b1(a, 0x57, 0x45); a.movrr0(0x1C, 0x44); a.addrr(0x57, 0x1C); a.movrr0(0x1C, 0x57)
    b1(a, 0x57, 0x46); a.subrr(0x57, 0x1C); a.jmp("OT_n", cc="C", neg=True)                        # start + n <= x0
    rd_so(0x64, 9); b1(a, 0x65, 0x64); a.cal("EY"); a.cal("EDS0")
    rd_so(0x64, 10); b1(a, 0x65, 0x64); a.cal("EY"); a.cal("EDS1")
    a.jmp("OPEN")                                                                   # ($72: 1 and NW, or 0)
    a.label("OT_n"); a.ld(0x72, 0); a.rtn()

    # WALK: the camera's zone ZCAM from its stored lists (ZLT + $40): its sides, then the openings walked into,
    # each kept when its sector mask has the view sector's bit. Beyond, each zone from its side list at run
    # time (zonestep.py's render; FARS, BACK): the side came through and back-facing sides skipped; the rest drawn
    # (SIDE), an opening walked into when its window isn't empty. The depth's list pointer and the side came through
    # at CUR (RST + 4 depth while deeper). WPT[depth]: the window.
    def sidt(g):                                 # SR, GSIDE = side bank-1 g's record, g
        st8(g, GSIDE); b1(a, 0x40, g); a.ld(0x41, SIDT >> 8); set_ireg(a, 0, 0x40, 0x41)
        a.ld_io(0x08, 0, 0); a.ld_io(0x09, 0, 0x80); a.movrr(0x40, 0x08); a.movrr(0x41, 0x09); st_ptr(a, 0x40, SR)
    def tab(dst, g, adr):                        # bank-1 dst = ROM [adr + g] (adr's low byte: $00 or $80)
        a.movrr0(0x38, g); a.ld(0x78, adr >> 8); a.ld_io(0x1C, 0, adr & 0xFF); a.movrr(dst, 0x1C)
    def rst_i(d, ireg, pre):                     # I = RST + 4 d (- 1: for stm)
        b1(a, 0x57, d); a.shl(0x57, 2); a.sb(0x57, (-((RST - pre) & 0xFF)) & 0xFF)
        a.movrr0(0x38 + ireg, 0x57); a.ld(0x78 + ireg, RST >> 8)
    def wpt_i(d, ireg, pre):                     # I = WPT + 2 d (- 1)
        b1(a, 0x57, d); a.shl(0x57, 1); a.sb(0x57, (-((WPT - pre) & 0xFF)) & 0xFF)
        a.movrr0(0x38 + ireg, 0x57); a.ld(0x78 + ireg, WPT >> 8)
    def set_cw(r0):                              # CW = bank-1 r0 pair; WX = its x0, x1
        st_ptr(a, r0, CW); set_ireg(a, 0, r0, r0 + 1); a.ldm(0x46, 0x47, ireg=0, bank1=True); st_ptr(a, 0x46, WX)
    def masked(no):                              # bank-1 $45, $46: an entry's mask -> no when the sector's bit is clear
        ok = L("mk"); a.ldw(0, BLH); a.ldm(0x1C, 0x1D, ireg=0, bank1=False)
        a.andrr(0x45, 0x1C); a.an(0x45, 0xFF); a.jmp(ok, cc="NZ"); a.andrr(0x46, 0x1D); a.an(0x46, 0xFF); a.jmp(no, cc="NZ", neg=True)
        a.label(ok)
    a.label("WALK"); a.cal("HEB")
    # the view sector s = (angle >> 6) & 15: its mask bits (SBT + 2 s)
    a.movrr(0x40, ZN.ANG); a.shr(0x40, 6); a.movrr(0x41, ZN.ANG + 1); a.shl(0x41, 2); a.an(0x41, 0x0C)
    a.movrr0(0x1C, 0x41); a.addrr(0x40, 0x1C); a.shl(0x40, 1); a.sb(0x40, (-(SBT & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x40); a.ld(0x78, SBT >> 8); a.ldm(0x40, 0x41, ireg=0, bank1=True); st_ptr(a, 0x40, BLH)
    for k, pr in enumerate((PX, PZ)):          # CAM4: (p - 1) >> 8, 255 - (p >> 8)
        dn = L("c4"); a.movrr(0x40, pr); a.movrr(0x41 + 2 * k, pr + 1); b1(a, 0x42 + 2 * k, 0x41 + 2 * k)
        a.an(0x40, 0xFF); a.jmp(dn, cc="NZ"); a.sb(0x41 + 2 * k, 1)
        a.label(dn); a.xr(0x42 + 2 * k, 0xFF)
    a.ldw(0, CAM4 - 1); a.stm(0x41, 0x44, ireg=0, bank1=True)
    a.ld(0x44, 0); st8(0x44, DEP)
    a.ld(0x40, ARENA & 0xFF); a.ld(0x41, ARENA >> 8); st_ptr(a, 0x40, WPT); set_cw(0x40)
    ld8(0x44, ZCAM); tab(0x40, 0x44, ZLT + 0x40); tab(0x41, 0x44, ZLT + 0x60)
    a.label("RA_n")                                                                 # the camera zone's sides
    st_ptr(a, 0x40, RBP); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x44, 0x46, ireg=1, bank1=True)       # g, mask
    a.movrr(0x40, 0x39); b1(a, 0x41, 0x79)
    b1(a, 0x57, 0x44); a.xr(0x57, 0xFF); a.jmp("RB_s", cc="NZ", neg=True)
    st_ptr(a, 0x40, RBP); masked("RA_c")
    sidt(0x44); a.cal("SIDE")
    a.label("RA_c"); ld_ptr(a, 0x40, RBP); a.jmp("RA_n")
    a.label("RB_s"); a.ld0(0x00, 0xFE); a.ld0(0x01, 0xFF); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, RBP)   # (the end: 1 byte)
    a.label("RB_n")                                                                 # its openings walked into
    ld_ptr(a, 0x40, RBP); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x44, 0x46, ireg=1, bank1=True)
    a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, RBP)
    b1(a, 0x57, 0x44); a.xr(0x57, 0xFF); a.jmp("RW_x", cc="NZ", neg=True)
    masked("RB_n")
    b1(a, 0x4C, 0x44); sidt(0x4C); a.cal("OPT"); a.an(0x72, 0xFF); a.jmp("RB_n", cc="NZ", neg=True)
    a.label("RW_p")                                                                 # into opening GSIDE: window NW
    ld8(0x4C, GSIDE); ld8(0x44, DEP); a.sb(0x44, 0xFF); st8(0x44, DEP)
    a.ldw(0, CUR); a.ldm(0x40, 0x43, ireg=0, bank1=True); rst_i(0x44, 2, 1); a.stm(0x40, 0x43, ireg=2, bank1=True)
    tab(0x4D, 0x4C, FARS); a.an(0x4D, 0x1F)
    tab(0x40, 0x4D, ZLT); tab(0x41, 0x4D, ZLT + 0x20)
    tab(0x42, 0x4C, FARS + 0x80)
    a.ldw(0, CUR - 1); a.stm(0x40, 0x43, ireg=0, bank1=True)
    ld_ptr(a, 0x40, NW); wpt_i(0x44, 2, 1); a.stm(0x40, 0x41, ireg=2, bank1=True); set_cw(0x40)
    a.label("RW_n")                                                                 # the next side of the zone at DEP
    a.ldw(0, CUR); a.ldm(0x40, 0x43, ireg=0, bank1=True)                             # pointer, came, jamb
    set_ireg(a, 1, 0x40, 0x41); a.ldm(0x4C, 0x4C, ireg=1, bank1=True)
    b1(a, 0x57, 0x4C); a.xr(0x57, 0xFF); a.jmp("RW_u", cc="NZ", neg=True)
    a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); a.ldw(0, CUR - 1); a.stm(0x40, 0x41, ireg=0, bank1=True)
    a.movrr0(0x1C, 0x42); b1(a, 0x57, 0x4C); a.subrr(0x57, 0x1C); a.jmp("RW_n", cc="NZ", neg=True)   # came through it
    # FACING: CAM4[FARS >> 6] >= POSK
    tab(0x4D, 0x4C, FARS); b1(a, 0x57, 0x4D); a.shr(0x57, 6); a.sb(0x57, (-(CAM4 & 0xFF)) & 0xFF)
    a.movrr0(0x38, 0x57); a.ld(0x78, CAM4 >> 8); a.ld_io(0x1C, 0, 0); a.movrr(0x57, 0x1C)
    a.movrr0(0x38, 0x4C); a.ld(0x78, POSK >> 8); a.ld_io(0x1C, 0, 0x80); a.subrr(0x57, 0x1C)
    a.jmp("RW_n", cc="C")
    sidt(0x4C); a.cal("SIDE")
    ld8(0x4C, GSIDE); tab(0x4D, 0x4C, FARS); a.an(0x4D, 0x1F); a.xr(0x4D, 0x1F); a.jmp("RW_n", cc="NZ", neg=True)
    a.cal("OPT"); a.an(0x72, 0xFF); a.jmp("RW_n", cc="NZ", neg=True); a.jmp("RW_p")
    a.label("RW_u")                                                                 # the zone's end: back out
    ld8(0x44, DEP); rst_i(0x44, 0, 0); a.ldm(0x40, 0x43, ireg=0, bank1=True); a.ldw(0, CUR - 1); a.stm(0x40, 0x43, ireg=0, bank1=True)
    a.sb(0x44, 1); st8(0x44, DEP); wpt_i(0x44, 0, 0); a.ldm(0x40, 0x41, ireg=0, bank1=True); set_cw(0x40)
    a.an(0x44, 0xFF); a.jmp("RW_n", cc="NZ"); a.jmp("RB_n")
    a.label("RW_x"); a.rtn()


def emit_finish(a):
    """The fill along the rows, straight to the LCD: per band, a byte (8 rows of a column) is the last column's
    XOR its toggles (the colour left of column 0: black), 8 columns at a time in registers."""
    import drawkernel as DK
    for b in range(8):
        if b % 4 == 0: DK.gfx_cmd(a, b // 4)
        a.ldw(1, (ZN.BM + b) << 8); a.ld(0x47, 12); a.ld0(0x1D, 0xFF)
        g = L("lc"); a.label(g)
        a.ldm(0x48, 0x4F, ireg=1, bank1=True); a.xorrr(0x48, 0x1D)
        for k in range(1, 8): a.movrr0(0x1D, 0x47 + k); a.xorrr(0x48 + k, 0x1D)
        a.movrr0(0x1D, 0x4F); a.stlem(0x48, 0x4F, ZN.DAT)
        a.sb(0x47, 1); a.jmp(g, cc="NZ")


def emit_frame_start(a):
    """The bitmap cleared; the screen's window at ARENA; no vertex projected yet."""
    a.ldm_fill(0x48, 0x4F, 0)
    for b in range(8):
        a.ldw(2, ((ZN.BM + b) << 8) - 1)
        for _ in range(12): a.stm(0x48, 0x4F, ireg=2)
    a.ldw(2, Z.VDN - 1)
    for _ in range((len(Z.VERTS) + 7) // 8): a.stm(0x48, 0x4F, ireg=2)
    a.ldw(2, Z.YT - 1)
    for _ in range(16): a.stm(0x48, 0x4F, ireg=2)
    a.ldw(2, VAL - 1)
    for _ in range(6): a.stm(0x48, 0x4F, ireg=2)
    a.ldw(2, POOLN - 1); a.stm(0x48, 0x48, ireg=2)
    a.ldw(2, ARENA - 1); a.ld(0x48, 0); a.ld(0x49, 96); a.stm(0x48, 0x49, ireg=2)
    a.ld(0x48, 0); a.ld(0x49, 255)
    for k in range(2, 8): b1(a, 0x48 + k, 0x48 + (k & 1))
    for _ in range(24): a.stm(0x48, 0x4F, ireg=2)
    a.stm(0x48, 0x49, ireg=2)                                                      # its bounds


def build(pose, name="rom-zonewalkv"):
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    Z.emit_vsetup(a)
    emit_frame_start(a)
    a.ld(0x40, ZP.ZONE_OF[(pose[0] >> 8, pose[1] >> 8)]); a.ldw(0, ZCAM - 1); a.stm(0x40, 0x40, ireg=0, bank1=True); a.cal("WALK")
    a.label("B"); a.jmp("B")
    Z.emit_vtx(a); Z.emit_yqc(a); Z.emit_yq(a); Z.emit_clip(a)
    f = Asm(CODE6); h = Asm(HYBC); emit_walk(a, o=f, w=h)
    b = Asm(CODE2); B.emit_subs(b)
    d = Asm(CODE4); Z.emit_edge(d, stream=False); e = Asm(CODE5); Z.emit_eside(e); emit_sprojc(e)
    g = Asm(Z.CELLS); g2 = Asm(Z.CELLS2); Z.emit_cells(g, g2); y = Asm(Z.YSHT); Z.emit_ysh(y)
    c = Asm(CODE3); SN.emit_arith(c)                                             # (the multiplies and divides)
    for x in (b, c, d, e, f, g, g2, y, h): a.labels.update(x.labels)
    for x in (b, c, d, e, f, g, g2, y, h): x.labels.update(a.labels)
    code, code2, code3, code4, code5, code6 = a.assemble(), b.assemble(), c.assemble(), d.assemble(), e.assemble(), f.assemble()
    code7 = g.assemble(); Z.cell_table(g, a.labels); code7 = bytes(g.buf); assert Z.CELLS + len(code7) <= 0xC000, hex(Z.CELLS + len(code7))
    code8 = g2.assemble(); assert Z.CELLS2 + len(code8) <= PLT, hex(Z.CELLS2 + len(code8))
    y.assemble(); Z.yq_table(y, a.labels); code9 = bytes(y.buf); assert Z.YSHT + len(code9) <= 0xB120, hex(Z.YSHT + len(code9))
    assert CODE6 + len(code6) <= TCR, hex(CODE6 + len(code6))
    codeh = h.assemble(); assert HYBC + len(codeh) <= 0x9FD0, hex(HYBC + len(codeh))
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert CODE4 + len(code4) <= 0xBA00 and CODE5 + len(code5) <= SIDT, (hex(CODE4 + len(code4)), hex(CODE5 + len(code5)))
    dst = ZN.make_rom([(CODE, code), (CODE2, code2), (CODE3, code3), (CODE4, code4), (CODE5, code5), (CODE6, code6), (Z.CELLS, code7), (Z.CELLS2, code8), (Z.YSHT, code9), (HYBC, codeh), (POSE, ZN.pose_bytes([pose])), (SN.QSQ, SN.qsq_bytes())]
                      + ZN.rom_tables(a.labels) + Z.vtables() + tog_tables() + cache_tables() + side_records() + hybrid_tables(), name)
    return dst, a.labels, (len(code), CODE2 + len(code2))


WDAT = 0x9200                                     # ROM (the walk ROM): per pose its 8 bytes, its zone, 0
WPP = 0x5A70                                      # RAM: the next pose's entry


def build_walk(n=80, name="rom-zoneramps"):
    """The whole walk, n poses round and round, drawn to the LCD (fill and LCD as zonescreennative.py's)."""
    poses = [M.pose(i / n) for i in range(n)]
    tab = b"".join(ZN.pose_bytes([p]) + bytes([ZP.ZONE_OF[(p[0] >> 8, p[1] >> 8)], 0]) for p in poses)
    end = WDAT + 10 * n
    assert end <= POSK, hex(end)
    a = Asm(CODE); a.pst("IE", 0); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, ZN.CMD)
    a.ld(0x60, WDAT & 0xFF); a.ld(0x61, WDAT >> 8); st_ptr(a, 0x60, WPP)
    a.label("A")
    ld_ptr(a, 0x60, WPP); set_ireg(a, 1, 0x60, 0x61)
    a.ldm(PX, EYH + 1, ireg=1, bank1=False); a.ldm(0x40, 0x41, ireg=1, bank1=True); a.ldw(0, ZCAM - 1); a.stm(0x40, 0x40, ireg=0, bank1=True)
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); w = L("ww")
    b1(a, 0x57, 0x60); a.xr(0x57, end & 0xFF); a.jmp(w, cc="NZ"); b1(a, 0x57, 0x61); a.xr(0x57, end >> 8); a.jmp(w, cc="NZ")
    a.ld(0x60, WDAT & 0xFF); a.ld(0x61, WDAT >> 8)
    a.label(w); st_ptr(a, 0x60, WPP)
    Z.emit_vsetup(a); emit_frame_start(a); a.cal("WALK"); a.label("FW"); emit_finish(a)
    a.label("FD"); a.jmp("A")
    a.label("B"); a.jmp("B")
    Z.emit_vtx(a); Z.emit_yqc(a); Z.emit_yq(a); Z.emit_clip(a)
    f = Asm(CODE6); h = Asm(HYBC); emit_walk(a, o=f, w=h)
    b = Asm(CODE2); B.emit_subs(b)
    d = Asm(CODE4); Z.emit_edge(d, stream=False); e = Asm(CODE5); Z.emit_eside(e); emit_sprojc(e)
    g = Asm(Z.CELLS); g2 = Asm(Z.CELLS2); Z.emit_cells(g, g2); y = Asm(Z.YSHT); Z.emit_ysh(y)
    c = Asm(CODE3); SN.emit_arith(c)
    for x in (b, c, d, e, f, g, g2, y, h): a.labels.update(x.labels)
    for x in (b, c, d, e, f, g, g2, y, h): x.labels.update(a.labels)
    code, code2, code3, code4, code5, code6 = a.assemble(), b.assemble(), c.assemble(), d.assemble(), e.assemble(), f.assemble()
    code7 = g.assemble(); Z.cell_table(g, a.labels); code7 = bytes(g.buf); assert Z.CELLS + len(code7) <= 0xC000, hex(Z.CELLS + len(code7))
    code8 = g2.assemble(); assert Z.CELLS2 + len(code8) <= PLT, hex(Z.CELLS2 + len(code8))
    y.assemble(); Z.yq_table(y, a.labels); code9 = bytes(y.buf); assert Z.YSHT + len(code9) <= 0xB120, hex(Z.YSHT + len(code9))
    assert CODE6 + len(code6) <= TCR, hex(CODE6 + len(code6))
    codeh = h.assemble(); assert HYBC + len(codeh) <= 0x9FD0, hex(HYBC + len(codeh))
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert CODE4 + len(code4) <= 0xBA00 and CODE5 + len(code5) <= SIDT, (hex(CODE4 + len(code4)), hex(CODE5 + len(code5)))
    dst = ZN.make_rom([(CODE, code), (CODE2, code2), (CODE3, code3), (CODE4, code4), (CODE5, code5), (CODE6, code6), (Z.CELLS, code7), (Z.CELLS2, code8), (Z.YSHT, code9), (HYBC, codeh), (WDAT, tab), (SN.QSQ, SN.qsq_bytes())]
                      + ZN.rom_tables(a.labels) + Z.vtables() + tog_tables() + cache_tables() + side_records() + hybrid_tables(), name)
    return dst, a.labels, poses


def test_walk():
    """The walk ROM: frame 0's cycles; the LCD (a few frames on) against zonestep.py's pictures."""
    from PIL import Image
    dst, lab, poses = build_walk()
    lab = dict(lab, B=lab["FD"])
    shot = "/tmp/claude-0/zw.pgm"
    cyc, _ = N.run(dst, lab, shot=shot, script="wait 2500\npress AC\nwait 1200\n")
    img = np.array(Image.open(shot).convert("L"))
    if img.shape != (64, 96): img = np.array(Image.fromarray(img).resize((96, 64), Image.NEAREST))
    SEC = S.sectors(); d = [int(((img < 128) != S.render(*p, SEC)).sum()) for p in poses]
    print(f"frame 0: {cyc} cycles; the LCD shows pose {int(np.argmin(d))} of the loop, {min(d)} pixels differ"); return dst


def want_toggles(pose):
    """The row toggles: the model's picture XOR itself one column left (left of column 0: black)."""
    img = S.render(*pose, S.sectors())
    return img ^ np.concatenate([np.ones((64, 1), bool), img[:, :-1]], axis=1)


def bitmap(ram):
    out = np.zeros((64, 96), bool)
    for r in range(64):
        bit = (0x8 >> (r % 4)) << (4 * ((r % 8) // 4))
        for c in range(96): out[r, c] = bool(ram[256 * (r >> 3) + c] & bit)
    return out


def test(ts):
    ok = True
    for t in ts:
        pose = M.pose(t)
        dst, lab, sz = build(pose)
        cyc, d = N.run(dst, lab, ram=(ZN.BM << 8, 0x800))
        got, want = bitmap(d), want_toggles(pose)
        bad = int((got != want).sum()); ok &= bad == 0
        print(f"pose {t}: {cyc} cycles, {bad} toggle bits differ" + (f" (first at row, column {tuple(np.argwhere(got != want)[0])})" if bad else ""))
    print("toggles exact:", ok)


if __name__ == "__main__" and sys.argv[1:2] == ["walk"]:
    test_walk(); sys.exit()
if __name__ == "__main__":
    test([float(x) for x in sys.argv[1:]] or [i / 10 for i in range(10)])
