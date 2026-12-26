#!/usr/bin/env python3
"""zonestep.py's window stage natively: the sector list's walk, windows, faces, openings, creases, corners.

Windows are column spans in RAM: x0, x1, then per column (top, bottom) in quarter rows (bytes: the screen is
0..255); (255, 0) is an empty column. The screen's window is the arena's first; a node's window is cut from
its parent's (OPEN) and stored after it, so a path's windows sit one after another.
A side (PROJ, zonestepnative.py's vertices, clipping and ESIDE) draws:
  - faces: two edges (EY: their ends' y; EDGE into the column buffer EB, top and bottom), then per column
    lo = max(top, window top), hi = min(bottom, window bottom), toggles at both when lo < hi (FACE);
  - creases: one edge, per column a dot (two toggles) where window top <= y <= bottom (CREASE);
  - corners: at a true end's column X >> 4, per owner pair the window-clamped span's two toggles.
A node: its opening's camera test, else the opening's quad cut to the parent window (empty: skip the subtree).
Toggles: the byte y's bitmap page and bit (TPG, TBT), XOR into the bitmap (the fill as zonescreennative.py's).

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
CODE3, CODE4, CODE5 = 0xB140, 0xB5A0, 0x8010                                    # ROM: free past the kept firmware at $B120..$B13F
from zonescreenbyte import SIDEP

TPG, TBT = 0x1600, 0x1700                         # ROM: per byte y, its toggle row's bitmap page and bit (row 64: dummy)
SECL = 0x9440                                     # ROM: (test) the pose's sector list, $FF after
SIDT = 0x8800                                     # ROM: per side its record's address (lo: SIDT, hi: SIDT + $80); records
EB = 0x4000                                       # RAM: the column buffer: per column the top edge's y, the bottom's (+ $8000)
ARENA, ARENA_END = 0x4180, 0x4800                 # RAM: windows
WPT = 0x5A30                                      # RAM: per depth its window's address
NO, SG, SNN, WD, CW, SR, NW, FP, FN = 0x5A50, 0x5A52, 0x5A54, 0x5A56, 0x5A5A, 0x5A5C, 0x5A5E, 0x5A60, 0x5A62
CC, RG, CK = 0x5A63, 0x5A64, 0x5A66               # a corner: its column, its window pair; the end
SCRL = 0xBD20                                     # ROM: the screen's lines: per column (0, 0, 255, 0) (top line SCRL, bottom SCRL + 2)
PP, PN, OBUF, OBF, CPP, CN = 0x5A74, 0x5A76, 0x5A78, 0x5A7A, 0x5A7C, 0x5A7E      # RAM: piece walk; an opening's edges, child pieces
BA, BB, BX0, BX1, SGP = 0x5A80, 0x5A82, 0x5A84, 0x5A85, 0x5A86                  # RAM: BIND's lines, range, segment pointer
SEGT, SEGB = 0x5AA0, 0x5AB0                       # RAM: BIND's segments (end, line) for the top, the bottom
HDR = 15                                          # side record: id0, id1, ax, 512 pos, 256 a0, 256 a1, opening top, bottom,
                                                  # creases' offset, owners' offsets (end 0, 1), faces; then the lists


def tog_tables():
    rows = [min((v + 2) >> 2, 64) for v in range(256)]
    pg = bytes(ZN.BM + (r >> 3) if r < 64 else ZN.DUMMY for r in rows)
    bt = bytes(((0x8 >> (r % 4)) << (4 * ((r % 8) // 4))) if r < 64 else 1 for r in rows)
    return [(TPG, pg), (TBT, bt), (SCRL, bytes([0, 0, 255, 0]) * 96)]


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
        r = bytes([VID[E0], VID[E1], ax] + w(512 * pos) + w(256 * a0) + w(256 * a1) + [ot, ob, oc, o0, o1, len(faces)]
                  + fb + cb + ow[0] + ow[1])
        assert len(r) < 256
        recs.append(r)
    adr, data = SIDT + 0x100, bytearray()
    lo, hi = bytearray(0x80), bytearray(0x80)
    for g, r in enumerate(recs): a_ = adr + len(data); lo[g], hi[g] = a_ & 0xFF, a_ >> 8; data += r
    return [(SIDT, bytes(lo + hi) + bytes(data))]


def emit_walk(a, secp=None):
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

    def tog(v, c=0x74):                          # toggle row(y = bank-1 v) at column bank-1 c. (Uses I0, bank-0 $06, $1C, bank-1 $5E.)
        a.movrr0(0x06, v); a.ldw(0, TBT); a.ld_ro(0x5E, 0x06, ireg=0); a.ldw(0, TPG); a.ld_ro(0x78, 0x06, ireg=0)
        a.movrr0(0x38, c); a.ld_io(0x1C, 0, 0); a.xorrr(0x5E, 0x1C); a.movrr0(0x1C, 0x5E); a.st_io(0x1C, 0, 0)

    def lohi():                                  # $40..$43 the edges, $44, $45 the window -> $46 lo, $47 hi; C clear: lo < hi
        b1(a, 0x46, 0x40); b1(a, 0x47, 0x42)                                    # (EDGE's screen bytes)
        m1, m2 = L("m1"), L("m2")
        a.movrr0(0x1C, 0x44); b1(a, 0x57, 0x46); a.subrr(0x57, 0x1C); a.jmp(m1, cc="C", neg=True); b1(a, 0x46, 0x44)
        a.label(m1)
        a.movrr0(0x1C, 0x45); b1(a, 0x57, 0x47); a.subrr(0x57, 0x1C); a.jmp(m2, cc="C"); b1(a, 0x47, 0x45)
        a.label(m2)
        a.movrr0(0x1C, 0x47); b1(a, 0x57, 0x46); a.subrr(0x57, 0x1C)                # C: lo < hi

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
    sw = L("ps"); mov16(a, 0x08, 0x22); sub16(a, 0x08, 0x20); test8(a, 0x09, 0x80); a.jmp(sw, cc="NZ", neg=True)
    a.ld(0x73, 1)
    for k in range(2): b1(a, 0x57, 0x68 + k); b1(a, 0x68 + k, 0x6A + k); b1(a, 0x6A + k, 0x57)
    b1(a, 0x57, 0x70); b1(a, 0x70, 0x71); b1(a, 0x71, 0x57)
    a.label(sw)
    for rp, dst in ((0x68, 0x20), (0x6A, 0x24)):
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x08, 0, 5); a.ld_io(0x09, 0, 6)
        a.movrr(0x40, 0x08); a.movrr(0x41, 0x09); a.ld0(0x00, 8); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2)
        ps = L("px"); a.didm(0x41, 0x40); a.bit_i(0x41, 0x08); a.jmp(ps, cc="NZ"); a.sb(0x41, 0x10)
        a.label(ps); a.movrr0(dst, 0x40); a.movrr0(dst + 1, 0x41)
    a.cal("ESIDE"); a.ld(0x72, 1); a.rtn()
    a.label("PR_n"); a.ld(0x72, 0); a.rtn()

    # EY: height indices bank-1 $64 (the side's end 0), $65 (end 1) -> bank-0 $22:$23 yL, $26:$27 yR
    a.label("EY")
    ns = L("ey"); a.an(0x73, 0xFF); a.jmp(ns, cc="NZ", neg=True)
    b1(a, 0x57, 0x64); b1(a, 0x64, 0x65); b1(a, 0x65, 0x57)
    a.label(ns)
    for rp, h, h1, v, dst in ((0x68, 0x64, 0x65, 0x70, 0x74), (0x6A, 0x65, 0x64, 0x71, 0x76)):
        b1(a, 0x6E, rp); b1(a, 0x6F, rp + 1); b1(a, 0x6C, h); b1(a, 0x6D, h1); b1(a, 0x60, v)
        a.cal("YQC"); a.movrr(dst, 0x24); a.movrr(dst + 1, 0x25)
    a.movrr0(0x22, 0x74); a.movrr0(0x23, 0x75); a.movrr0(0x26, 0x76); a.movrr0(0x27, 0x77); a.rtn()

    # EDS0, EDS1: EDGE into the column buffer's top, bottom slot
    for slot in (0, 1):
        a.label(f"EDS{slot}")
        ld8(0x40, CAB + 8); b1(a, 0x41, 0x40); a.shl(0x40, 2); a.shr(0x41, 6)
        adr = EB - 1 + 2 * slot; a.ld0(0x00, adr & 0xFF); a.ld0(0x01, adr >> 8); a.addm(0x40, 0x00, 2)
        set_ireg(a, 2, 0x40, 0x41); a.jmp("EDGE")
        a.label(f"EDO{slot}")
        ld_ptr(a, 0x40, OBUF); a.ld0(0x00, (2 * slot - 1) & 0xFF); a.ld0(0x01, 0 if slot else 0xFF); a.addm(0x40, 0x00, 2)
        set_ireg(a, 2, 0x40, 0x41); a.jmp("EDGE")

    # Windows: [n] then n pieces (x0, x1, top line, bottom line); a line's column c is its address + 4 c
    # (the screen's: SCRL; an opening's: its edges, stepped into the arena like the column buffer).
    def p4(dst, ptr, col):                       # bank-1 dst pair = bank-1 ptr pair + 4 col  (dst: a multiple of 8)
        b1(a, dst, col); b1(a, dst + 1, col); a.shl(dst, 2); a.shr(dst + 1, 6)
        a.movrr0(0x00, ptr); a.movrr0(0x01, ptr + 1); a.addm(dst, 0x00, 2)

    def at(r0, ptr, col):                        # bank-0 r0 = the line ptr's byte at column col
        p4(0x48, ptr, col); set_ireg(a, 0, 0x48, 0x49); a.ld_io(r0, 0, 0)

    def save_i1(var): a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, var)

    def pieces(name, body):
        """name: per piece of window CW, the side's columns in it: $74 the first, $75 the count, I1 the top line,
        bank-1 $4C:$4D the bottom line, I2 the column buffer, bank-0 $04:$05 = 4; body loops, then jumps to name_p."""
        a.label(name)
        ld_ptr(a, 0x40, CW); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x4F, 0x4F, ireg=1, bank1=True); st8(0x4F, PN); save_i1(PP)
        a.label(name + "_p")
        ld8(0x4F, PN); a.an(0x4F, 0xFF); a.jmp(name + "_x", cc="NZ", neg=True); a.sb(0x4F, 1); st8(0x4F, PN)
        ld_ptr(a, 0x40, PP); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x50, 0x55, ireg=1, bank1=True); save_i1(PP)
        a.ldw(0, CAB + 7); a.ldm(0x46, 0x47, ireg=0, bank1=True)                    # n, start
        b1(a, 0x42, 0x47); a.movrr0(0x1C, 0x46); a.addrr(0x42, 0x1C)                # end
        k1, k2 = L("r1"), L("r2")
        b1(a, 0x74, 0x47); a.movrr0(0x1C, 0x50); b1(a, 0x57, 0x74); a.subrr(0x57, 0x1C); a.jmp(k1, cc="C", neg=True); b1(a, 0x74, 0x50)
        a.label(k1)
        a.movrr0(0x1C, 0x51); b1(a, 0x57, 0x42); a.subrr(0x57, 0x1C); a.jmp(k2, cc="C"); b1(a, 0x42, 0x51)
        a.label(k2)
        b1(a, 0x75, 0x42); a.movrr0(0x1C, 0x74); a.subrr(0x75, 0x1C); a.jmp(name + "_p", cc="C"); a.jmp(name + "_p", cc="NZ", neg=True)
        p4(0x48, 0x54, 0x74); b1(a, 0x4C, 0x48); b1(a, 0x4D, 0x49)
        p4(0x48, 0x52, 0x74); set_ireg(a, 1, 0x48, 0x49)
        b1(a, 0x40, 0x74); b1(a, 0x41, 0x74); a.shl(0x40, 2); a.shr(0x41, 6)
        a.ld0(0x00, EB & 0xFF); a.ld0(0x01, EB >> 8); a.addm(0x40, 0x00, 2); set_ireg(a, 2, 0x40, 0x41)
        a.ld0(0x04, 4); a.ld0(0x05, 0)
        body()
        a.label(name + "_x"); a.rtn()

    def wread():                                 # bank-1 $44, $45: the window's top, bottom at this column
        a.ldm(0x44, 0x44, ireg=1, bank1=True); a.adw(1, 3)
        set_ireg(a, 0, 0x4C, 0x4D); a.ld_io(0x1C, 0, 0); a.movrr(0x45, 0x1C); a.addm(0x4C, 0x04, 2)

    def screen_piece(gen):                       # -> gen unless the piece's lines are the screen's (no window clamp)
        for r, v in ((0x52, SCRL & 0xFF), (0x53, SCRL >> 8), (0x54, (SCRL + 2) & 0xFF), (0x55, (SCRL + 2) >> 8)):
            b1(a, 0x57, r); a.xr(0x57, v); a.jmp(gen, cc="NZ")

    # FACE: the column buffer's two edges in window CW -> toggles
    def face():
        screen_piece("FA_l")
        a.label("FA_f")                          # (the edges' bytes are on the screen already)
        a.ldm(0x40, 0x43, ireg=2, bank1=True); nx = L("ff")
        a.movrr0(0x1C, 0x42); b1(a, 0x57, 0x40); a.subrr(0x57, 0x1C); a.jmp(nx, cc="C", neg=True)
        tog(0x40); tog(0x42)
        a.label(nx); a.sb(0x74, 0xFF); a.sb(0x75, 1); a.jmp("FA_f", cc="NZ"); a.jmp("FACE_p")
        a.label("FA_l")
        a.ldm(0x40, 0x43, ireg=2, bank1=True); wread()
        lohi(); nx = L("fn"); a.jmp(nx, cc="C", neg=True)
        tog(0x46); tog(0x47)
        a.label(nx); a.sb(0x74, 0xFF); a.sb(0x75, 1); a.jmp("FA_l", cc="NZ"); a.jmp("FACE_p")
    pieces("FACE", face)

    # CREASE: the column buffer's top edge in window CW -> dots
    def crease():
        screen_piece("CR_l")
        a.label("CR_f"); nx = L("cf")
        a.ldm(0x40, 0x43, ireg=2, bank1=True)
        b1(a, 0x57, 0x41); a.an(0x57, 0xFF); a.jmp(nx, cc="NZ")                              # off the screen
        b1(a, 0x46, 0x40); a.an(0x46, 0xFC); tog(0x46)
        b1(a, 0x57, 0x46); a.xr(0x57, 0xFC); a.jmp(nx, cc="NZ", neg=True)
        a.sb(0x46, 0xFC); tog(0x46)
        a.label(nx); a.sb(0x74, 0xFF); a.sb(0x75, 1); a.jmp("CR_f", cc="NZ"); a.jmp("CREASE_p")
        a.label("CR_l")
        a.ldm(0x40, 0x43, ireg=2, bank1=True); wread()
        nx = L("cn")
        b1(a, 0x57, 0x41); a.an(0x57, 0xFF); a.jmp(nx, cc="NZ")                              # off the screen
        a.movrr0(0x1C, 0x44); b1(a, 0x57, 0x40); a.subrr(0x57, 0x1C); a.jmp(nx, cc="C")      # y < top
        a.movrr0(0x1C, 0x40); b1(a, 0x57, 0x45); a.subrr(0x57, 0x1C); a.jmp(nx, cc="C")      # bottom < y
        b1(a, 0x46, 0x40); a.an(0x46, 0xFC); tog(0x46)
        b1(a, 0x57, 0x46); a.xr(0x57, 0xFC); a.jmp(nx, cc="NZ", neg=True)                    # (row 64: none)
        a.sb(0x46, 0xFC); tog(0x46)
        a.label(nx); a.sb(0x74, 0xFF); a.sb(0x75, 1); a.jmp("CR_l", cc="NZ"); a.jmp("CREASE_p")
    pieces("CREASE", crease)

    # WIN, BIND (t: the top, the larger binds; b: the bottom, the smaller): lines BA, BB
    for s_, top in (("t", True), ("b", False)):
        a.label("WIN" + s_)                      # column bank-1 $4E -> $4F: 1 BA binds, $FF BB, 0 either
        at(0x0A, 0x5A, 0x4E); at(0x0B, 0x5E, 0x4E)
        z, lt = L("wz"), L("wl")
        a.movrr(0x57, 0x0A); a.subrr(0x57, 0x0B); a.jmp(z, cc="NZ", neg=True); a.jmp(lt, cc="C")
        a.ld(0x4F, 1 if top else 0xFF); a.rtn()
        a.label(lt); a.ld(0x4F, 0xFF if top else 1); a.rtn()
        a.label(z); a.ld(0x4F, 0); a.rtn()

        def append(endr, var):
            ld_ptr(a, 0x42, var); ld_ptr(a, 0x40, SGP); set_ireg(a, 0, 0x40, 0x41)
            a.movrr0(0x1C, endr); a.st_io(0x1C, 0, 0); a.movrr0(0x1C, 0x42); a.st_io(0x1C, 0, 1); a.movrr0(0x1C, 0x43); a.st_io(0x1C, 0, 2)
            a.ld0(0x00, 3); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, SGP)

        a.label("BIND" + s_)                     # [BX0, BX1) -> segments at SGP: (end, the binding line)
        lp, ag, cl, fd = L("bl"), L("ba"), L("bc"), L("bf")
        ld_ptr(a, 0x5A, BA); ld_ptr(a, 0x5E, BB)
        sl = SCRL + (0 if top else 2); gen = L("bg")    # against the screen's line: BA binds the whole way (edges are on it)
        b1(a, 0x57, 0x5E); a.xr(0x57, sl & 0xFF); a.jmp(gen, cc="NZ"); b1(a, 0x57, 0x5F); a.xr(0x57, sl >> 8); a.jmp(gen, cc="NZ")
        ld8(0x4E, BX1); append(0x4E, BA); a.rtn()
        a.label(gen)
        a.label(lp)
        ld8(0x4E, BX0); a.cal("WIN" + s_); b1(a, 0x4C, 0x4F)
        ld8(0x4E, BX1); a.sb(0x4E, 1); a.cal("WIN" + s_); b1(a, 0x4D, 0x4F)
        a.an(0x4C, 0xFF); a.jmp(ag, cc="NZ", neg=True); a.an(0x4D, 0xFF); a.jmp(ag, cc="NZ", neg=True)
        a.movrr0(0x1C, 0x4D); b1(a, 0x57, 0x4C); a.subrr(0x57, 0x1C); a.jmp(ag, cc="NZ", neg=True)
        ld8(0x4E, BX0)                            # the ends disagree: the lines cross; the first column the end's binds
        a.label(cl); a.cal("WIN" + s_); a.movrr0(0x1C, 0x4D); b1(a, 0x57, 0x4F); a.subrr(0x57, 0x1C); a.jmp(fd, cc="NZ", neg=True)
        a.sb(0x4E, 0xFF); a.jmp(cl)
        a.label(fd); k = L("bk")
        b1(a, 0x57, 0x4C); a.xr(0x57, 1); a.jmp(k, cc="NZ"); append(0x4E, BA); a.jmp(k + "d")
        a.label(k); append(0x4E, BB)
        a.label(k + "d"); st8(0x4E, BX0); a.jmp(lp)
        a.label(ag); k = L("bw")                  # w = e0, or e1 when e0 = 0; BA unless w = $FF
        a.an(0x4C, 0xFF); a.jmp(k, cc="NZ"); b1(a, 0x4C, 0x4D)
        a.label(k); ld8(0x4E, BX1); b1(a, 0x57, 0x4C); a.xr(0x57, 0xFF); a.jmp(k + "b", cc="NZ", neg=True)
        append(0x4E, BA); a.rtn()
        a.label(k + "b"); append(0x4E, BB); a.rtn()

    # OPEN: the opening's edges (at OBF's lines) cut window CW -> the child's pieces at NW; bank-1 $72 = 1 when
    # a column of it is open
    a.label("OPEN")
    a.ld(0x72, 0)
    ld_ptr(a, 0x40, NW); a.ld0(0x00, 1); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, CPP); a.ld(0x4F, 0); st8(0x4F, CN)
    ld_ptr(a, 0x40, CW); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x4F, 0x4F, ireg=1, bank1=True); st8(0x4F, PN); save_i1(PP)
    a.label("OP_p")
    ld8(0x4F, PN); a.an(0x4F, 0xFF); a.jmp("OP_e", cc="NZ", neg=True); a.sb(0x4F, 1); st8(0x4F, PN)
    ld_ptr(a, 0x40, PP); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x50, 0x55, ireg=1, bank1=True); save_i1(PP)
    a.ldw(0, CAB + 7); a.ldm(0x46, 0x47, ireg=0, bank1=True)
    b1(a, 0x58, 0x47); a.movrr0(0x1C, 0x46); a.addrr(0x58, 0x1C)
    k1, k2 = L("o1"), L("o2")
    b1(a, 0x56, 0x47); a.movrr0(0x1C, 0x50); b1(a, 0x57, 0x56); a.subrr(0x57, 0x1C); a.jmp(k1, cc="C", neg=True); b1(a, 0x56, 0x50)
    a.label(k1)
    a.movrr0(0x1C, 0x51); b1(a, 0x57, 0x58); a.subrr(0x57, 0x1C); a.jmp(k2, cc="C"); b1(a, 0x58, 0x51)
    a.label(k2)
    a.movrr0(0x1C, 0x56); b1(a, 0x57, 0x58); a.subrr(0x57, 0x1C); a.jmp("OP_p", cc="C"); a.jmp("OP_p", cc="NZ", neg=True)
    for s_, off, tl, seg in (("t", 0, 0x52, SEGT), ("b", 2, 0x54, SEGB)):
        ld_ptr(a, 0x40, OBF); a.ld0(0x00, off); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, BA)
        b1(a, 0x40, tl); b1(a, 0x41, tl + 1); st_ptr(a, 0x40, BB); st8(0x56, BX0); st8(0x58, BX1)
        a.ld(0x40, seg & 0xFF); a.ld(0x41, seg >> 8); st_ptr(a, 0x40, SGP); a.cal("BIND" + s_)
    a.ld(0x5C, SEGT & 0xFF); a.ld(0x5D, SEGB & 0xFF)
    mg = L("mg"); a.label(mg)
    a.movrr0(0x38, 0x5C); a.ld(0x78, SEGT >> 8); a.ld_io(0x0C, 0, 0); a.ld_io(0x0D, 0, 1); a.ld_io(0x0E, 0, 2)
    a.movrr0(0x38, 0x5D); a.ld_io(0x10, 0, 0); a.ld_io(0x11, 0, 1); a.ld_io(0x12, 0, 2)
    k = L("me")
    a.movrr(0x57, 0x0C); a.subrr(0x57, 0x10); a.jmp(k, cc="C"); a.movrr(0x57, 0x10); a.jmp(k + "d")
    a.label(k); a.movrr(0x57, 0x0C)
    a.label(k + "d"); a.movrr0(0x0F, 0x57)
    ld_ptr(a, 0x40, CPP); set_ireg(a, 0, 0x40, 0x41)
    a.movrr0(0x1C, 0x56); a.st_io(0x1C, 0, 0)
    for o, r in ((1, 0x0F), (2, 0x0D), (3, 0x0E), (4, 0x11), (5, 0x12)): a.st_io(r, 0, o)
    a.ld0(0x00, 6); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, CPP)
    ld8(0x4F, CN); a.sb(0x4F, 0xFF); st8(0x4F, CN)
    k2, k3 = L("m2"), L("m3")
    a.movrr(0x57, 0x0C); a.subrr(0x57, 0x0F); a.jmp(k2, cc="NZ"); a.sb(0x5C, 0xFD)
    a.label(k2); a.movrr(0x57, 0x10); a.subrr(0x57, 0x0F); a.jmp(k3, cc="NZ"); a.sb(0x5D, 0xFD)
    a.label(k3); a.movrr(0x56, 0x0F)
    b1(a, 0x57, 0x56); a.movrr0(0x1C, 0x58); a.subrr(0x57, 0x1C); a.jmp(mg, cc="NZ")
    a.jmp("OP_p")
    a.label("OP_e")                               # the count; open when a column's top < its bottom
    ld8(0x5E, CN); ld_ptr(a, 0x40, NW); set_ireg(a, 1, 0x40, 0x41); a.movrr0(0x1C, 0x5E)
    set_ireg(a, 0, 0x40, 0x41); a.st_io(0x1C, 0, 0); a.adw(1, 1)
    ep, ec, ne = L("ep"), L("ec"), L("ne")
    a.label(ep)
    a.an(0x5E, 0xFF); a.jmp("OP_x", cc="NZ", neg=True); a.sb(0x5E, 1)
    a.ldm(0x50, 0x55, ireg=1, bank1=True); b1(a, 0x4E, 0x50)
    a.label(ec)
    at(0x0A, 0x52, 0x4E); at(0x0B, 0x54, 0x4E)
    a.movrr(0x57, 0x0A); a.subrr(0x57, 0x0B); a.jmp(ne, cc="C")
    a.sb(0x4E, 0xFF); a.movrr0(0x1C, 0x51); b1(a, 0x57, 0x4E); a.subrr(0x57, 0x1C); a.jmp(ec, cc="NZ")
    a.jmp(ep)
    a.label(ne); a.ld(0x72, 1)
    a.label("OP_x"); a.rtn()

    # SIDE: side record SR in window CW
    def rd_sr(r0, off, n=1, bank1=True):        # registers <- the side record's bytes at off
        ld_ptr(a, 0x40, SR); a.ld0(0x00, off); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); set_ireg(a, 1, 0x40, 0x41)
        a.ldm(r0, r0 + n - 1, ireg=1, bank1=bank1)
    a.label("SIDE")
    a.cal("SPROJ"); a.an(0x72, 0xFF); a.jmp("SD_x", cc="NZ", neg=True)
    a.ldw(0, CAB); a.ldm(0x57, 0x57, ireg=0, bank1=True); a.an(0x57, 0xFF); a.jmp("SD_c", cc="NZ", neg=True)
    # faces
    rd_sr(0x74, HDR - 1); st8(0x74, FN)
    ld_ptr(a, 0x40, SR); a.ld0(0x00, HDR); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, FP)
    a.label("SD_f")
    ld8(0x74, FN); a.an(0x74, 0xFF); a.jmp("SD_r", cc="NZ", neg=True); a.sb(0x74, 1); st8(0x74, FN)
    ld_ptr(a, 0x40, FP); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x64, 0x65, ireg=1, bank1=True); a.ldm(0x66, 0x67, ireg=1, bank1=True)
    a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, FP)
    a.ldw(0, WD - 1); a.stm(0x66, 0x67, ireg=0, bank1=True)                          # (the bottom's indices)
    a.cal("EY"); a.cal("EDS0")
    a.ldw(0, WD); a.ldm(0x64, 0x65, ireg=0, bank1=True); a.cal("EY"); a.cal("EDS1")
    a.cal("FACE"); a.jmp("SD_f")
    # creases
    a.label("SD_r")
    rd_sr(0x74, 11); ld_ptr(a, 0x40, SR); a.movrr0(0x00, 0x74); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2)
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
    for k, rp, vid in ((0, 0x68, 0x70), (1, 0x6A, 0x71)):
        nk = L("ck")
        set_ireg(a, 0, rp, rp + 1); a.ld_io(0x0C, 0, 11); a.ld_io(0x0D, 0, 12)
        test8(a, 0x0C); a.jmp(nk, cc="NZ"); test8(a, 0x0D); a.jmp(nk, cc="NZ")
        a.ld_io(0x08, 0, 5); a.ld_io(0x09, 0, 6); a.movrr(0x40, 0x08); a.movrr(0x41, 0x09)
        ps = L("cx"); a.didm(0x41, 0x40); a.bit_i(0x41, 0x08); a.jmp(ps, cc="NZ"); a.sb(0x41, 0x10)
        a.label(ps)
        a.an(0x41, 0xFF); a.jmp(nk, cc="NZ")                                          # off the screen
        st8(0x40, CC); b1(a, 0x4E, 0x40)                                             # its piece of the window
        ld_ptr(a, 0x44, CW); set_ireg(a, 1, 0x44, 0x45); a.ldm(0x4F, 0x4F, ireg=1, bank1=True)
        lk = L("cw"); a.label(lk)
        a.an(0x4F, 0xFF); a.jmp(nk, cc="NZ", neg=True); a.sb(0x4F, 1); a.ldm(0x50, 0x55, ireg=1, bank1=True)
        a.movrr0(0x1C, 0x50); b1(a, 0x57, 0x4E); a.subrr(0x57, 0x1C); a.jmp(lk, cc="C")              # cc < x0
        a.movrr0(0x1C, 0x51); b1(a, 0x57, 0x4E); a.subrr(0x57, 0x1C); a.jmp(lk, cc="C", neg=True)    # cc >= x1
        at(0x1C, 0x52, 0x4E); a.movrr(0x46, 0x1C); at(0x1C, 0x54, 0x4E); a.movrr(0x47, 0x1C)
        a.ldw(0, RG - 1); a.stm(0x46, 0x47, ireg=0, bank1=True)
        # the owners: the side's end orig = k ^ swapped
        b1(a, 0x57, 0x73); a.xr(0x57, k); o1 = L("co")
        a.an(0x57, 0xFF); a.jmp(o1, cc="NZ"); rd_sr(0x74, 12); a.jmp(o1 + "d")
        a.label(o1); rd_sr(0x74, 13)
        a.label(o1 + "d")
        ld_ptr(a, 0x40, SR); a.movrr0(0x00, 0x74); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2)
        set_ireg(a, 1, 0x40, 0x41); a.ldm(0x74, 0x74, ireg=1, bank1=True); st8(0x74, FN)
        a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, FP)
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
        ld8(0x74, CC); tog(0x46); tog(0x47); a.jmp(lp)
        a.label(nk)
    a.label("SD_x"); a.rtn()

    # WALK: the sector list at SECL
    a.label("WALK")
    if secp is None: a.ld(0x40, SECL & 0xFF); a.ld(0x41, SECL >> 8)
    else: ld_ptr(a, 0x40, secp)
    st_ptr(a, 0x40, NO)
    a.label("WK_n")
    ld_ptr(a, 0x40, NO); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x44, 0x47, ireg=1, bank1=True)    # depth, skip, g, n
    a.ldw(0, WD - 1); a.stm(0x44, 0x47, ireg=0, bank1=True)
    b1(a, 0x57, 0x44); a.xr(0x57, 0xFF); a.jmp("WK_d", cc="NZ", neg=True)
    st_ = L("ws")
    a.ld(0x40, ARENA & 0xFF); a.ld(0x41, ARENA >> 8); st_ptr(a, 0x40, CW)
    a.an(0x44, 0xFF); a.jmp(st_, cc="NZ", neg=True)
    # the parent's window: WPT[depth - 1]
    b1(a, 0x57, 0x44); a.shl(0x57, 1); a.sb(0x57, (-((WPT - 2) & 0xFF)) & 0xFF); a.movrr0(0x38, 0x57); a.ld(0x78, WPT >> 8)
    a.ldm(0x40, 0x41, ireg=0, bank1=True); st_ptr(a, 0x40, CW)
    # the opening's side record
    b1(a, 0x57, 0x46); a.ld(0x41, SIDT >> 8); b1(a, 0x40, 0x57)
    set_ireg(a, 0, 0x40, 0x41); a.ld_io(0x08, 0, 0); a.ld_io(0x09, 0, 0x80)
    a.movrr(0x40, 0x08); a.movrr(0x41, 0x09); st_ptr(a, 0x40, SR)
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
    a.jmp(st_)                                                                      # in it: the parent's window
    a.label(out)
    a.cal("SPROJ"); a.an(0x72, 0xFF); a.jmp("WK_s", cc="NZ", neg=True)
    a.ldw(0, CAB); a.ldm(0x57, 0x57, ireg=0, bank1=True); a.an(0x57, 0xFF); a.jmp("WK_s", cc="NZ", neg=True)
    # its edges' buffer after the parent's pieces (OBUF; lines OBF = OBUF - 4 start), the child's pieces after it (NW)
    ld_ptr(a, 0x40, CW); set_ireg(a, 0, 0x40, 0x41); a.ld_io(0x1C, 0, 0)
    a.movrr(0x57, 0x1C); a.shl(0x57, 1); b1(a, 0x5E, 0x57); a.shl(0x57, 1); a.movrr0(0x1C, 0x5E); a.addrr(0x57, 0x1C); a.sb(0x57, 0xFF)
    a.movrr0(0x00, 0x57); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, OBUF)
    a.ldw(0, CAB + 7); a.ldm(0x46, 0x47, ireg=0, bank1=True)
    b1(a, 0x48, 0x47); b1(a, 0x49, 0x47); a.shl(0x48, 2); a.shr(0x49, 6); a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
    a.subm(0x40, 0x00, 2); st_ptr(a, 0x40, OBF)
    b1(a, 0x48, 0x46); b1(a, 0x49, 0x46); a.shl(0x48, 2); a.shr(0x49, 6); a.movrr0(0x00, 0x48); a.movrr0(0x01, 0x49)
    ld_ptr(a, 0x40, OBUF); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, NW)
    rd_sr(0x64, 9); b1(a, 0x65, 0x64); a.cal("EY"); a.cal("EDO0")
    rd_sr(0x64, 10); b1(a, 0x65, 0x64); a.cal("EY"); a.cal("EDO1")
    a.cal("OPEN"); a.an(0x72, 0xFF); a.jmp("WK_s", cc="NZ", neg=True)
    ld_ptr(a, 0x40, NW); st_ptr(a, 0x40, CW)
    a.label(st_)
    # WPT[depth] = CW; the sides
    ld_ptr(a, 0x40, CW); ld8(0x44, WD)
    b1(a, 0x57, 0x44); a.shl(0x57, 1); a.sb(0x57, (-((WPT - 1) & 0xFF)) & 0xFF); a.movrr0(0x3A, 0x57); a.ld(0x7A, WPT >> 8)
    a.stm(0x40, 0x41, ireg=2, bank1=True)
    ld_ptr(a, 0x40, NO); a.ld0(0x00, 4); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, SG)
    ld8(0x47, WD + 3); st8(0x47, SNN)
    a.label("WK_g")
    ld8(0x47, SNN); a.an(0x47, 0xFF); a.jmp("WK_e", cc="NZ", neg=True); a.sb(0x47, 1); st8(0x47, SNN)
    ld_ptr(a, 0x40, SG); set_ireg(a, 1, 0x40, 0x41); a.ldm(0x46, 0x46, ireg=1, bank1=True)
    a.movrr(0x40, 0x39); b1(a, 0x41, 0x79); st_ptr(a, 0x40, SG)
    b1(a, 0x40, 0x46); a.ld(0x41, SIDT >> 8); set_ireg(a, 0, 0x40, 0x41); a.ld_io(0x08, 0, 0); a.ld_io(0x09, 0, 0x80)
    a.movrr(0x40, 0x08); a.movrr(0x41, 0x09); st_ptr(a, 0x40, SR)
    a.cal("SIDE"); a.jmp("WK_g")
    a.label("WK_e")                                                                # the next node: + 4 + n
    ld_ptr(a, 0x40, SG); st_ptr(a, 0x40, NO); a.jmp("WK_n")
    a.label("WK_s")                                                                # skip the subtree
    ld_ptr(a, 0x40, NO); ld8(0x46, WD + 1); a.movrr0(0x00, 0x46); a.ld0(0x01, 0); a.addm(0x40, 0x00, 2); st_ptr(a, 0x40, NO)
    a.jmp("WK_n")
    a.label("WK_d"); a.rtn()


def emit_frame_start(a):
    """The bitmap cleared; the screen's window at ARENA; no vertex projected yet."""
    a.ldm_fill(0x48, 0x4F, 0)
    for b in range(8):
        a.ldw(2, ((ZN.BM + b) << 8) - 1)
        for _ in range(12): a.stm(0x48, 0x4F, ireg=2)
    a.ldw(2, Z.VDN - 1)
    for _ in range((len(Z.VERTS) + 7) // 8): a.stm(0x48, 0x4F, ireg=2)
    a.ldw(2, ARENA - 1); a.ld(0x48, 1); a.ld(0x49, 0); a.ld(0x4A, 96)
    a.ld(0x4B, SCRL & 0xFF); a.ld(0x4C, SCRL >> 8); a.ld(0x4D, (SCRL + 2) & 0xFF); a.ld(0x4E, (SCRL + 2) >> 8)
    a.stm(0x48, 0x4E, ireg=2)


def build(pose, sec, name="rom-zonewalkv"):
    a = Asm(CODE); a.pst("IE", 0)
    a.label("A")
    a.ldw(1, POSE); a.ldm(PX, EYH + 1, ireg=1, bank1=False)
    Z.emit_vsetup(a)
    emit_frame_start(a)
    a.cal("WALK")
    a.label("B"); a.jmp("B")
    Z.emit_vtx(a); Z.emit_yqc(a); Z.emit_yq(a)
    emit_walk(a)
    b = Asm(CODE2); B.emit_subs(b)
    d = Asm(CODE4); Z.emit_edge(d, stream=False); e = Asm(CODE5); Z.emit_eside(e); Z.emit_clip(e)
    c = Asm(CODE3); SN.emit_arith(c)                                             # (the multiplies and divides)
    for x in (b, c, d, e): a.labels.update(x.labels)
    for x in (b, c, d, e): x.labels.update(a.labels)
    code, code2, code3, code4, code5 = a.assemble(), b.assemble(), c.assemble(), d.assemble(), e.assemble()
    assert CODE5 + len(code5) <= SIDT, hex(CODE5 + len(code5))
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert CODE4 + len(code4) <= 0xBA00, hex(CODE4 + len(code4))
    dst = ZN.make_rom([(CODE, code), (CODE2, code2), (CODE3, code3), (CODE4, code4), (CODE5, code5), (POSE, ZN.pose_bytes([pose])), (SECL, sec + b"\xFF"), (SN.QSQ, SN.qsq_bytes())]
                      + ZN.rom_tables(a.labels) + Z.vtables() + tog_tables() + side_records(), name)
    return dst, a.labels, (len(code), CODE2 + len(code2))


WDAT = 0x9440                                     # ROM (the walk ROM): per pose its 8 bytes and its sector list's address; the lists
WPP, WSL = 0x5A70, 0x5A72                         # RAM: the next pose's entry; its sector list


def build_walk(n=80, name="rom-zoneramps"):
    """The whole walk, n poses round and round, drawn to the LCD (fill and LCD as zonescreennative.py's)."""
    SEC = S.sectors(); poses = [M.pose(i / n) for i in range(n)]
    keys = [(ZP.ZONE_OF[(p[0] >> 8, p[1] >> 8)], S.sector(p[2])) for p in poses]
    lists, at, adr = bytearray(), {}, WDAT + 10 * n
    for k in keys:
        if k not in at: at[k] = adr + len(lists); lists += SEC[k] + b"\xFF"
    tab = b"".join(ZN.pose_bytes([p]) + bytes([at[k] & 0xFF, at[k] >> 8]) for p, k in zip(poses, keys))
    end = WDAT + 10 * n
    assert adr + len(lists) <= 0x9FD0, hex(adr + len(lists))                 # (kept firmware at $9FD0)
    a = Asm(CODE); a.pst("IE", 0); a.ld(0x40, 0x14); a.stlem(0x40, 0x40, ZN.CMD)
    a.ld(0x60, WDAT & 0xFF); a.ld(0x61, WDAT >> 8); st_ptr(a, 0x60, WPP)
    a.label("A")
    ld_ptr(a, 0x60, WPP); set_ireg(a, 1, 0x60, 0x61)
    a.ldm(PX, EYH + 1, ireg=1, bank1=False); a.ldm(0x40, 0x41, ireg=1, bank1=True); st_ptr(a, 0x40, WSL)
    a.movrr(0x60, 0x39); b1(a, 0x61, 0x79); w = L("ww")
    b1(a, 0x57, 0x60); a.xr(0x57, end & 0xFF); a.jmp(w, cc="NZ"); b1(a, 0x57, 0x61); a.xr(0x57, end >> 8); a.jmp(w, cc="NZ")
    a.ld(0x60, WDAT & 0xFF); a.ld(0x61, WDAT >> 8)
    a.label(w); st_ptr(a, 0x60, WPP)
    Z.emit_vsetup(a); emit_frame_start(a); a.cal("WALK"); a.label("FW"); SN.emit_finish(a)
    a.label("FD"); a.jmp("A")
    a.label("B"); a.jmp("B")
    Z.emit_vtx(a); Z.emit_yqc(a); Z.emit_yq(a)
    emit_walk(a, secp=WSL)
    b = Asm(CODE2); B.emit_subs(b)
    d = Asm(CODE4); Z.emit_edge(d, stream=False); e = Asm(CODE5); Z.emit_eside(e); Z.emit_clip(e)
    c = Asm(CODE3); SN.emit_arith(c)
    for x in (b, c, d, e): a.labels.update(x.labels)
    for x in (b, c, d, e): x.labels.update(a.labels)
    code, code2, code3, code4, code5 = a.assemble(), b.assemble(), c.assemble(), d.assemble(), e.assemble()
    assert CODE5 + len(code5) <= SIDT, hex(CODE5 + len(code5))
    assert CODE + len(code) <= 0x4000, hex(CODE + len(code))
    assert CODE4 + len(code4) <= 0xBA00, hex(CODE4 + len(code4))
    dst = ZN.make_rom([(CODE, code), (CODE2, code2), (CODE3, code3), (CODE4, code4), (CODE5, code5), (WDAT, tab + bytes(lists)), (SN.QSQ, SN.qsq_bytes())]
                      + ZN.rom_tables(a.labels) + Z.vtables() + tog_tables() + side_records(), name)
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
    SEC = S.sectors(); S.render(*pose, SEC)
    return S.LAST_TOG[:64]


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
        SEC = S.sectors(); z0 = ZP.ZONE_OF[(pose[0] >> 8, pose[1] >> 8)]
        dst, lab, sz = build(pose, SEC[(z0, S.sector(pose[2]))])
        cyc, d = N.run(dst, lab, ram=(ZN.BM << 8, 0x800))
        got, want = bitmap(d), want_toggles(pose)
        bad = int((got != want).sum()); ok &= bad == 0
        print(f"pose {t}: {cyc} cycles, {bad} toggle bits differ" + (f" (first at row, column {tuple(np.argwhere(got != want)[0])})" if bad else ""))
    print("toggles exact:", ok)


if __name__ == "__main__" and sys.argv[1:2] == ["walk"]:
    test_walk(); sys.exit()
if __name__ == "__main__":
    test([float(x) for x in sys.argv[1:]] or [i / 10 for i in range(10)])
