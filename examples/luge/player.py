#!/usr/bin/env python3
"""The Cortina luge run, drawn live on the calculator: examples/trench's player with the luge track (luge.py).

The trench player's notes:

Per frame the ROM streams one 2D transform per ring: a roll angle a and the ring's bend offset
(ox, oy), camera-relative. The calculator does the rest:

  1. rings: cos and sin of a from a table; six quarter-square multiplies by the depth slot's
     scales (half-width, height above the eye, depth below it) and two for the offset; then
     the four corners of the U, as 16-bit screen points, into RAM;
  2. panels: for every filled panel (walls and floor alternate, on opposite beats), its four
     edges are walked as boundaries into the edge-flag frame buffer. Rows are unrolled by their
     place in the 8-row band: each ORs its bit into an accumulator, and the column's byte is
     toggled once, when the column moves or the band ends. Edges off screen are clamped: left of
     it is column 0 (the fill's xor from the left makes that exact), right of it is dropped; a
     whole edge off the right is skipped, one off the left is a column-0 run;
  3. fill: the running xor along each row as the frame goes to the LCD (flight.py's `lcdf`).

Integer arithmetic throughout, mirrored by `reference()`, so frames are checked pixel for pixel.

    python3 player.py        build out/rom-luge, check frames, time them
    python3 player.py gif    ... and record trench.gif on the emulator
"""
import math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SPACE = os.path.join(HERE, os.pardir, "space")
sys.path[:0] = [HERE, SPACE, os.path.join(HERE, os.pardir, os.pardir, "tools")]
_argv = sys.argv; sys.argv = sys.argv[:1]               # flight.py reads its mode from argv: the ship's
import flight as FL
sys.argv = _argv
import solid as SD
import numpy as np
import extrom as XR
from asm import Asm, CMD, DAT
import luge as T

ROOT = FL.ROOT
CODE = 0x8800
NRING = 11                       # the closing ring at the camera, then 10
Z0 = 0.35                        # the closing ring's depth
NFR = round(T.LENGTH/T.SPEED) - 44   # frames: the whole run (to where the rings would run out of track)
PT, EPV = 0x5000, 0x5100         # RAM: ring corners (16 bytes a ring); the edge pointer and count
SIDE = 1                         # which side of each panel edge (as listed) its inside is
CORN = [(-1, 1), (-1, -1), (1, -1), (1, 1)]   # the U's corners: (x sign, top / bottom)


# ---------------------------------------------------------------- the stream and the tables

def zs(ph):
    return [Z0] + [T.DZ*(i + 1) - ph*T.SPEED for i in range(NRING - 1)]


def slot_tables():
    """Per depth slot (ph*16 + ring): scales so that px = (K * 64cos) >> 5, and KO: px = (KO * o16) >> 4."""
    KW, KT, KD, KO = (bytearray(64) for _ in range(4))
    TOP, BOT = T.U[1][1], -T.U[2][1]
    for ph in range(4):
        for i, z in enumerate(zs(ph)):
            KW[ph*16 + i] = round(T.FOCAL*T.TW/(2*z)); KT[ph*16 + i] = round(T.FOCAL*TOP/(2*z))
            KD[ph*16 + i] = round(T.FOCAL*BOT/(2*z)); KO[ph*16 + i] = round(T.FOCAL/z)
    for k in (KW, KT, KD, KO): assert max(k) <= 127        # 7-bit multipliers / lanes
    return bytes(KW), bytes(KT), bytes(KD), bytes(KO)


def centre_tables(KO):
    """bx = (KO (ox + 128)) >> 4 + 48 - 8 KO,  by = 30 + 8 KO - (KO (oy + 128)) >> 4  (16-bit constants)."""
    bxc = [(48 - 8*k) & 0xFFFF for k in KO]; byc = [(30 + 8*k) & 0xFFFF for k in KO]
    return (bytes(v & 0xFF for v in bxc), bytes(v >> 8 for v in bxc), bytes(v & 0xFF for v in byc), bytes(v >> 8 for v in byc))


TRIG = bytes(round(64*math.sin(2*math.pi*t/256)) & 0xFF for t in range(256 + 64))


def sb(v): return v - 256 if v >= 128 else v


def frame_data(n):
    """(ph, parity of segment 0, [(a, ox, oy)] per ring) for frame n, from the luge track."""
    s0 = n*T.SPEED
    ph = n % 4
    r0 = T.roll(s0); h = 0.05
    slope = (T.rel(s0, s0 + h)[1])/h
    ar = -r0                                              # the sled rides up the wall: the whole view rolls
    rings = []
    for z in zs(ph):
        lx, ly, _ = T.rel(s0, s0 + z)
        ox, oy = lx, ly - slope*z
        ox, oy = ox*math.cos(ar) - oy*math.sin(ar), ox*math.sin(ar) + oy*math.cos(ar)
        a = round(-r0/(2*math.pi)*256) & 0xFF                  # (the channel itself doesn't twist)
        rings.append((a, max(-120, min(120, round(ox*16))), max(-120, min(120, round(oy*16)))))
    par = (n//4 - 1) & 1
    return ph, par, rings


def stream():
    """Per frame: ph*16, parity, the roll, then (ox, oy) per ring."""
    out = []
    for n in range(NFR):
        ph, par, rings = frame_data(n)
        assert len({r[0] for r in rings}) == 1
        out.append(bytes([ph*16, par | caption_id(n) << 1, rings[0][0]]) + b"".join(bytes([ox & 0xFF, oy & 0xFF]) for a, ox, oy in rings))
    return out


# ---------------------------------------------------------------- captions: the curve as you reach it, on the top line

FONT3 = {                                           # 3x5, columns left to right, bit 0 the top row
    " ": (0, 0, 0), "C": (14, 17, 17), "U": (15, 16, 15), "R": (31, 5, 26), "V": (7, 24, 7), "E": (31, 21, 17),
    "L": (31, 16, 16), "A": (30, 5, 30), "B": (31, 21, 10), "I": (17, 31, 17), "N": (31, 2, 31), "T": (1, 31, 1),
    "0": (31, 17, 31), "1": (18, 31, 16), "2": (25, 21, 18), "3": (17, 21, 31), "4": (7, 4, 31), "5": (23, 21, 9),
    "6": (31, 21, 29), "7": (1, 29, 3), "8": (31, 21, 31), "9": (23, 21, 31),
}
GLYPHS = sorted(FONT3)
NAMES = {4: "LABIRINTI"}                            # the only curve name confirmed in public sources
CAP_X0 = 2                                          # the caption's first column


def caption_text(c): return f"CURVE {c}" + (f" {NAMES[c]}" if c in NAMES else "")


def caption_id(n):
    """The curve whose caption frame n shows (0: none): from 5 track units before its entry to 4 after."""
    s0 = n*T.SPEED; c = 0
    for m, k in T.MARKS:
        if m - 5 <= s0 <= m + 4 and (c == 0 or k != c): c = k
    return c


def lcd_byte(col):
    """A column of 8 pixels (bit r: row r black) as the LCD takes it: rows 0-3 the low nibble, 4-7 the high, MSB first."""
    b = 0
    for r in range(8):
        if col >> r & 1: b |= 1 << ((3 - r) if r < 4 else (7 - (r - 4) + 0))
    return b


def caption_cols(c):
    cols = [0]*96
    x = CAP_X0
    for ch in caption_text(c):
        for v in FONT3[ch]: cols[x] = v << 1; x += 1      # rows 1-5
        x += 1
    return cols


def font_bytes(): return b"".join(bytes(lcd_byte(v << 1) for v in FONT3[g]) + b"\0" for g in GLYPHS)


def caption_strings():
    """Per curve 1 .. 16: glyph offsets (4 a glyph) into the font, then $FF."""
    return {c: bytes(4*GLYPHS.index(ch) for ch in caption_text(c)) + b"\xff" for c in range(1, 17)}


def edge_lists():
    """For each parity of segment 0: (offset of A, offset of B) in PT for every filled panel's edges."""
    out = []
    for p0 in (0, 1):
        el = []
        for i in range(NRING - 1):
            par = (p0 + i) & 1
            for j in ((1,) if par else (0, 2)):            # floor (corners 1-2) or the walls (0-1, 2-3)
                A0, A1, B1, B0 = 16*i + 4*j, 16*i + 4*(j + 1), 16*(i + 1) + 4*(j + 1), 16*(i + 1) + 4*j
                q = [A0, A1, B1, B0]
                el += [(q[e], q[(e + 1) % 4]) for e in range(4)]
        out.append(el)
    return out


# ---------------------------------------------------------------- the reference (the native arithmetic)

def corners(n):
    ph, par, rings = frame_data(n)
    KW, KT, KD, KO = slot_tables()
    pts = []
    for i, (a, ox, oy) in enumerate(rings):
        s, c = sb(TRIG[a]), sb(TRIG[a + 64]); k = ph*16 + i
        sg = lambda v, K: ((K*abs(v)) >> 5) * (1 if v >= 0 else -1)   # lanes: |c| K, shifted, sign after
        Ax, Ay, Tc, Ts, Dc, Ds = (sg(v, K[k]) for K, v in ((KW, c), (KW, s), (KT, c), (KT, s), (KD, c), (KD, s)))
        bx = ((KO[k]*((ox & 0xFF) ^ 0x80)) >> 4) + 48 - 8*KO[k]
        by = 30 + 8*KO[k] - ((KO[k]*((oy & 0xFF) ^ 0x80)) >> 4)
        pts.append([(bx - Ax - Ts, by + Ay - Tc), (bx - Ax + Ds, by + Ay + Dc),
                    (bx + Ax + Ds, by - Ay + Dc), (bx + Ax - Ts, by - Ay - Tc)])
    return par, pts


def reference(n):
    par, pts = corners(n)
    flat = [p for r in pts for p in r]
    buf = SD.Buf()
    for oa, ob in edge_lists()[par]:
        A, B = flat[oa//4], flat[ob//4]
        if SIDE ^ (B[1] > A[1]):                            # radj: the face's right-hand edge, a column on
            A, B = (A[0] + 1, A[1]), (B[0] + 1, B[1])
        SD.boundary(buf, A, B)
    img = buf.image() ^ 1
    c = caption_id(n)
    if c:
        cols = caption_cols(c)
        for x in range(96):
            for r in range(8): img[r, x] = 1 if cols[x] >> r & 1 else 0   # (a black bar, the text white)
    return img


# ---------------------------------------------------------------- native

def emit(a, nfr, stop_after=None, delays=None):
    KWA, KTA, KDA, KOA, TRIGA, ELA, DLYA = ADDR["KW"], ADDR["KT"], ADDR["KD"], ADDR["KO"], ADDR["TRIG"], ADDR["EL"], ADDR["DLY"]
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0)                                   # clear the frame buffer
    a.ldw(2, FL.FB + 7); a.ld(0x46, 8)
    a.label("t_clb"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("t_clr"); a.stm(0x70, 0x73, ireg=2); a.stm(0x74, 0x77, ireg=2)
    a.sb(0x47, 1); a.jmp("t_clr", cc="NZ")
    a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp("t_clb", cc="NZ")
    a.ldw(2, EPV + 6); a.st_imm(2, 0, "w"); a.ldw(2, EPV + 7); a.st_imm(2, 0, "w")                     # frame number
    if stop_after is not None: a.ldw(2, EPV + 8); a.st_imm(2, stop_after & 0xFF, "w"); a.ldw(2, EPV + 9); a.st_imm(2, stop_after >> 8, "w")
    a.label("A")
    # rings: I0 = the stream
    a.ldw(1, EPV + 6); a.ldm(0x44, 0x45, ireg=1); a.movrr0(0x10, 0x44); a.movrr0(0x11, 0x45)   # frame number (16-bit)
    a.ldw(1, ADDR["FTL"]); a.addrr(0x79, 0x11); a.ld_ro(0x44, 0x10, ireg=1)          # (the high byte: the table's page)
    a.ldw(1, ADDR["FTH"]); a.addrr(0x79, 0x11); a.ld_ro(0x45, 0x10, ireg=1)
    a.movrr0(0x38, 0x44); a.movrr0(0x1E, 0x45); a.movrr(0x78, 0x1E)
    a.ldm(0x44, 0x46, ireg=0)                                   # ph*16, parity, the roll (the same for every ring)
    a.movrr0(0x30, 0x44); a.movrr0(0x32, 0x45); a.movrr0(0x33, 0x46)   # bank 0: $30 slot, $32 parity, $33 roll
    a.ldw(2, EPV + 9); a.stm(0x45, 0x45, ireg=2)                # (the caption: the parity byte's upper bits, kept)
    a.ldw(2, PT - 1); a.ld0(0x31, NRING)
    a.label("t_ring")
    a.ldm(0x41, 0x42, ireg=0); a.movrr(0x40, 0x33)              # ox, oy; a
    a.movrr0(0x14, 0x40)
    a.ldw(1, TRIGA); a.ld_ro(0x43, 0x14, ireg=1)                # sin
    a.ldw(1, TRIGA + 64); a.ld_ro(0x44, 0x14, ireg=1)           # cos
    for r, base in ((0x45, KWA), (0x46, KTA), (0x47, KDA), (0x48, KOA)):
        a.ldw(1, base); a.ld_ro(r, 0x30, ireg=1)
    # Products by temporal SIMD: four 16-bit lanes in the run $60-$67, times one 7-bit multiplier m,
    # Horner from the top bit: acc = 2 acc (+ lanes if the bit is set). The lanes stay non-negative and
    # below 2^15, so ROUM and ADM never carry across a lane.
    def horner(m, tag):
        a.ldm_fill(0x60, 0x67, 0)
        for b in range(6, -1, -1):
            st, nx = f"{tag}s{b}", f"{tag}n{b}"
            a.bit_i(m, 1 << b); a.jmp(st, cc="NZ", neg=True)        # bit set: Z
            a.roum(0x60, 0x67); a.jmp(nx)
            a.label(st); a.roum(0x60, 0x67); a.addm(0x60, 0x00, 8)
            a.label(nx)
    # bank 0 terms, grouped by what they add to: x terms 0 mod 8 (dst $60), y terms 2 mod 8 (dst $62)
    AX, AY, TC, TS, DC, DS, BX, BY = 0x18, 0x1A, 0x0A, 0x08, 0x22, 0x20, 0x28, 0x2A
    # pass 1: KO x (ox + 128, oy + 128) -> bx, by
    a.xr(0x41, 0x80); a.xr(0x42, 0x80)
    for k in range(8): a.ld0(k, 0)
    a.movrr0(0x00, 0x41); a.movrr0(0x02, 0x42)
    horner(0x48, "t_ho")
    a.didm(0x61, 0x60); a.didm(0x63, 0x62)                      # >> 4, each lane
    a.ldw(1, ADDR["BXL"]); a.ld_ro(0x68, 0x30, ireg=1); a.ldw(1, ADDR["BXH"]); a.ld_ro(0x69, 0x30, ireg=1)
    a.movrr0(BX, 0x68); a.movrr0(BX + 1, 0x69); a.addm(0x60, BX, 2); a.movrr0(BX, 0x60); a.movrr0(BX + 1, 0x61)
    a.ldw(1, ADDR["BYL"]); a.ld_ro(0x6A, 0x30, ireg=1); a.ldw(1, ADDR["BYH"]); a.ld_ro(0x6B, 0x30, ireg=1)
    a.movrr0(BY, 0x62); a.movrr0(BY + 1, 0x63); a.subm(0x6A, BY, 2); a.movrr0(BY, 0x6A); a.movrr0(BY + 1, 0x6B)
    # passes 2 and 3: |c|, |s| x (KW, KT, KD) -> (K |v|) >> 5 as the high byte of acc << 3, then the sign
    for k in range(8): a.ld0(k, 0)
    a.movrr0(0x00, 0x45); a.movrr0(0x02, 0x46); a.movrr0(0x04, 0x47)
    for v, dsts, tag in ((0x44, (AX, TC, DC), "t_hc"), (0x43, (AY, TS, DS), "t_hs")):
        a.ld(0x4F, 0); a.bit_i(v, 0x80); a.jmp(f"{tag}p", cc="NZ"); a.cmp(v); a.ld(0x4F, 1)
        a.label(f"{tag}p")
        horner(v, tag)
        for _ in range(3): a.roum(0x60, 0x67)
        for j, d in enumerate(dsts):
            a.movrr0(0x14, 0x61 + 2*j); a.movrr(0x6C, 0x14); a.ld(0x6D, 0)
            a.an(0x4F, 1); a.jmp(f"{tag}q{j}", cc="NZ", neg=True); a.cmpm(0x6C, 0x6D)
            a.label(f"{tag}q{j}"); a.movrr0(d, 0x6C); a.movrr0(d + 1, 0x6D)
    for (sx, tb) in CORN:                                       # x = bx +- Ax (- Ts | + Ds), y = by -+ Ay (- Tc | + Dc)
        for k, r in enumerate((BX, BX + 1, BY, BY + 1)): a.movrr(0x60 + k, r)
        (a.addm if sx > 0 else a.subm)(0x60, AX, 2)
        (a.subm if tb > 0 else a.addm)(0x60, TS if tb > 0 else DS, 2)
        (a.subm if sx > 0 else a.addm)(0x62, AY, 2)
        (a.subm if tb > 0 else a.addm)(0x62, TC if tb > 0 else DC, 2)
        a.stm(0x60, 0x63, ireg=2)
    a.ad(0x30, 1); a.movrr(0x57, 0x31); a.sb(0x57, 1); a.movrr0(0x31, 0x57); a.jmp("t_ring", cc="NZ")
    # the edges, unrolled per parity: each end's corner straight from its RAM address, then t_draw
    a.movrr(0x57, 0x32); a.an(0x57, 1); a.jmp("t_ep1", cc="NZ")
    for par in (0, 1):
        if par: a.label("t_ep1")
        for oa, ob in EL[par]:
            a.ldw(2, PT + oa); a.ldm(0x18, 0x1B, ireg=2, bank1=False)
            a.ldw(2, PT + ob); a.ldm(0x1C, 0x1F, ireg=2, bank1=False)
            a.cal("t_draw")
        a.jmp("t_ep2")
    a.label("t_draw")
    # fast path: both ends on screen (bytes, x < 96, y <= 64): a plain Bresenham, one toggle per row
    a.movrr(0x57, 0x19); a.orrr(0x57, 0x1B); a.orrr(0x57, 0x1D); a.orrr(0x57, 0x1F); a.jmp("t_slow", cc="NZ")
    for r, lim in ((0x1A, 65), (0x1E, 65), (0x18, 96), (0x1C, 96)):
        a.movrr(0x57, r); a.sb(0x57, lim); a.jmp("t_slow", cc="C", neg=True)
    assert SIDE == 1                                            # radj: an edge running up is the right-hand one
    a.movrr(0x50, 0x1E); a.subrr(0x50, 0x1A); a.jmp("t_ret", cc="NZ", neg=True)     # n = yb - ya; level: nothing
    a.jmp("t_bup", cc="C")
    a.movrr(0x51, 0x1C); a.subrr(0x51, 0x18)                    # A on top: dx = xb - xa
    a.movrr(0x57, 0x18); a.movrr0(0x38, 0x57); a.ad(0x38, 8)
    a.movrr(0x57, 0x1A); a.movrr0(0x16, 0x57); a.jmp("t_eg")
    a.label("t_bup"); a.cmp(0x50)                               # B on top: n = ya - yb, dx = xa - xb, a column on
    a.movrr(0x51, 0x18); a.subrr(0x51, 0x1C)
    a.movrr(0x57, 0x1C); a.movrr0(0x38, 0x57); a.ad(0x38, 9)
    a.movrr(0x57, 0x1E); a.movrr0(0x16, 0x57)
    a.label("t_eg")
    a.movrr0(0x12, 0x50); a.movrr(0x54, 0x12)                   # n (bank 0), the row count
    a.ldw(2, FL.ROWHI); a.ld_ro(0x78, 0x16, ireg=2)
    a.bit_i(0x51, 0x80); a.jmp("t_rp", cc="NZ"); a.cmp(0x51)
    for k in ("fm", "fp"):
        if k == "fp": a.label("t_rp")
        a.movrr0(0x13, 0x51); a.movrr(0x51, 0x12); a.sb(0x51, 1); enter(a, k)
    a.label("t_slow")
    emit_clamp(a)
    a.label("t_ret"); a.rtn()
    a.label("t_ep2")
    # fill and show (flight's lcdf): the running xor along each row, clearing as it goes
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(0, FL.FB + 8); a.ldw(2, FL.FB + 7)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"t_lfx{half}"); a.ld0(0x38, 8); a.ld0(0x3A, 7); a.ld(0x47, 12); a.ld0(0x30, 0xFF)      # seeded with $FF: space is black
        a.label(f"t_lfy{half}")
        a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
        for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
        a.movrr0(0x30, 0x4F); a.swpm(0x48, 0x08, 8)
        a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"t_lfy{half}", cc="NZ")
        a.sb(0x78, -1 & 0xFF); a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp(f"t_lfx{half}", cc="NZ")
    a.cal(ADDR.get("CAPC", 0))                                  # the caption (its own block in free ROM)
    a.label("B")
    if stop_after is not None:
        a.ldw(1, EPV + 8); a.ldm(0x44, 0x45, ireg=1)
        a.sb(0x44, 1); a.jmp("t_go", cc="C", neg=True); a.sb(0x45, 1); a.jmp("t_halt", cc="C")
        a.label("t_go"); a.ldw(2, EPV + 7); a.stm(0x44, 0x45, ireg=2)
    a.ldw(1, EPV + 6); a.ldm(0x44, 0x45, ireg=1); a.movrr0(0x10, 0x44); a.movrr0(0x11, 0x45)
    if delays is not None:
        a.ldw(1, DLYA); a.addrr(0x79, 0x11); a.ld_ro(0x50, 0x10, ireg=1); a.an(0x50, 0xFF); a.jmp("t_nod", cc="NZ", neg=True)
        a.label("t_dl"); a.ld(0x51, 16); a.label("t_di"); a.sb(0x51, 1); a.jmp("t_di", cc="NZ")
        a.sb(0x50, 1); a.jmp("t_dl", cc="NZ")
        a.label("t_nod")
    a.movrr(0x44, 0x10); a.movrr(0x45, 0x11)                   # the next frame (16-bit), back to 0 after the last
    a.sb(0x44, 0xFF); a.jmp("t_i1", cc="C"); a.sb(0x45, 0xFF); a.label("t_i1")
    a.movrr0(0x1D, 0x44); a.movrr(0x57, 0x1D); a.xr(0x57, nfr & 0xFF); a.jmp("t_nw", cc="NZ")
    a.movrr0(0x1D, 0x45); a.movrr(0x57, 0x1D); a.xr(0x57, nfr >> 8); a.jmp("t_nw", cc="NZ")
    a.ld(0x44, 0); a.ld(0x45, 0)
    a.label("t_nw"); a.ldw(2, EPV + 5); a.stm(0x44, 0x45, ireg=2)
    a.jmp("A")
    a.label("t_halt"); a.jmp("t_halt")


def emit_caption(a):
    """At the end of a frame: if it has a caption, the top band again: the curve's number and name, white on a black bar."""
    # the top band again
    a.ldw(1, EPV + 10); a.ldm(0x57, 0x57, ireg=1); a.shr(0x57, 1); a.an(0x57, 0xFF); a.jmp("t_nocap", cc="NZ", neg=True)
    a.movrr0(0x14, 0x57)
    a.ldw(1, ADDR["CAPL"]); a.ld_ro(0x44, 0x14, ireg=1); a.ldw(1, ADDR["CAPH"]); a.ld_ro(0x45, 0x14, ireg=1)
    a.movrr0(0x39, 0x44); a.movrr0(0x1D, 0x45); a.movrr(0x79, 0x1D)                          # IY: its glyphs
    a.ld(0x40, 0x02 | (((0x4 << 1) | 0) << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
    a.ld(0x50, 0); a.ld(0x56, 96 - CAP_X0)
    for _ in range(CAP_X0): a.stlem(0x50, 0x50, DAT)
    a.label("t_cg"); a.ldm(0x44, 0x44, ireg=1); a.movrr0(0x1D, 0x44); a.movrr(0x57, 0x1D); a.xr(0x57, 0xFF)
    a.jmp("t_cp", cc="NZ", neg=True)
    a.ldw(0, ADDR["FONT"]); a.movrr0(0x15, 0x44)
    for k in range(4):
        a.ld_ro(0x48 + k, 0x15, ireg=0)
        if k < 3: a.ad(0x15, 1)
    a.stlem(0x48, 0x4B, DAT); a.sb(0x56, 4); a.jmp("t_cg")
    a.label("t_cp"); a.stlem(0x50, 0x50, DAT); a.sb(0x56, 1); a.jmp("t_cp", cc="NZ")
    a.label("t_nocap"); a.rtn()


def emit_clamp(a):
    """Edges with an end off screen (16-bit): SD.boundary step for step. Rows are cut to the screen (one
    k |dx| / n division when the edge starts above it); a column left of the screen is column 0, right of
    it nothing. x walks three stretches: off one side (a count d of column steps to the edge), on screen
    (the lean rows, with a bound check per column step), then column 0 or done. n >= 256: 16-bit err."""
    Z = dict(cc="NZ", neg=True); NC = dict(cc="C", neg=True)
    a.movrr(0x4A, 0x1E); a.movrr(0x4B, 0x1F); a.subm(0x4A, 0x1A, 2)          # N = yb - ya
    a.movrr(0x48, 0x1C); a.movrr(0x49, 0x1D); a.subm(0x48, 0x18, 2)          # D = xb - xa
    a.bit_i(0x4B, 0x80); a.jmp("g_a", cc="NZ")
    a.cmpm(0x4A, 0x4B); a.cmpm(0x48, 0x49)                                   # B on top: a column on (radj)
    a.movrr(0x40, 0x1C); a.movrr(0x41, 0x1D); a.adm_i(0x40, 0x41, 1); a.movrr(0x42, 0x1E); a.movrr(0x43, 0x1F)
    a.jmp("g_t")
    a.label("g_a"); a.movrr(0x40, 0x18); a.movrr(0x41, 0x19); a.movrr(0x42, 0x1A); a.movrr(0x43, 0x1B)
    a.an(0x4A, 0xFF); a.jmp("g_t", cc="NZ"); a.an(0x4B, 0xFF); a.jmp("t_ret", **Z)    # level: nothing
    a.label("g_t")
    # the whole edge right of the screen: nothing; left of it: column 0 only (no err, no division)
    a.movrr0(0x10, 0x40); a.movrr0(0x11, 0x41); a.movrr0(0x14, 0x48); a.movrr0(0x15, 0x49)
    a.movrr(0x60, 0x14); a.movrr(0x61, 0x15); a.addm(0x60, 0x10, 2)        # xb' = xt + D
    a.ld(0x4F, 0)
    for lo, hi, tag in ((0x40, 0x41, "g_wa"), (0x60, 0x61, "g_wb")):        # both >= 96: nothing
        a.bit_i(hi, 0x80); a.jmp("g_wl", cc="NZ", neg=True)
        a.an(hi, 0xFF); a.jmp(tag, cc="NZ")
        a.movrr0(0x14, lo); a.movrr(0x57, 0x14); a.sb(0x57, 96); a.jmp("g_wd", cc="C")
        a.label(tag)
    a.rtn()
    a.label("g_wl")                                                         # both < 0: column 0
    a.bit_i(0x41, 0x80); a.jmp("g_wd", cc="NZ"); a.bit_i(0x61, 0x80); a.jmp("g_wd", cc="NZ"); a.ld(0x4F, 1)
    a.label("g_wd")
    a.ld(0x4E, 0); a.bit_i(0x49, 0x80); a.jmp("g_s", cc="NZ"); a.cmpm(0x48, 0x49); a.ld(0x4E, 1)   # |dx|, sx
    a.label("g_s")
    a.movrr0(0x13, 0x48); a.movrr0(0x02, 0x48); a.ld0(0x03, 0)              # |dx| (< 256)
    a.movrr0(0x12, 0x4A); a.movrr0(0x0A, 0x4A); a.movrr0(0x0B, 0x4B)        # N
    a.movrr0(0x10, 0x42); a.movrr0(0x11, 0x43)                              # yt (bank 0)
    a.bit_i(0x43, 0x80); a.jmp("g_n", **Z)
    a.an(0x43, 0xFF); a.jmp("t_ret", cc="NZ")
    a.movrr(0x57, 0x10); a.sb(0x57, 64); a.jmp("t_ret", **NC)               # below the screen
    a.ld(0x57, 64); a.subrr(0x57, 0x10); a.movrr0(0x11, 0x57); a.movrr(0x54, 0x11)   # rows = min(N, 64 - yt)
    a.an(0x4B, 0xFF); a.jmp("g_r0", cc="NZ")
    a.movrr(0x57, 0x12); a.subrr(0x57, 0x11); a.jmp("g_r0", **NC); a.movrr(0x54, 0x12)
    a.label("g_r0")
    a.movrr0(0x16, 0x42)
    a.movrr(0x5A, 0x0A); a.movrr(0x5B, 0x0B); a.ld0(0x1A, 1); a.ld0(0x1B, 0); a.subm(0x5A, 0x1A, 2)   # e = N - 1
    a.jmp("g_x")
    a.label("g_n")                                                          # above the screen
    a.movrr(0x60, 0x0A); a.movrr(0x61, 0x0B); a.addm(0x60, 0x10, 2)         # bottom = yt + N
    a.bit_i(0x61, 0x80); a.jmp("t_ret", **Z)
    a.ld(0x54, 64); a.an(0x61, 0xFF); a.jmp("g_nb", cc="NZ")
    a.an(0x60, 0xFF); a.jmp("t_ret", **Z)
    a.movrr0(0x14, 0x60); a.movrr(0x57, 0x14); a.sb(0x57, 64); a.jmp("g_nb", **NC); a.movrr(0x54, 0x14)
    a.label("g_nb")
    a.an(0x4F, 0xFF); a.jmp("g_c0n", cc="NZ")
    a.movrr(0x6C, 0x10); a.cmp(0x6C); a.ld(0x6D, 0)                         # k = -yt
    a.movrr0(0x10, 0x48); a.ld0(0x11, 0); a.ld0(0x12, 0); a.ld0(0x13, 0)
    a.cal("mu16"); a.cal("dv32")                                            # q, rem = k |dx| / N
    a.movrr0(0x10, 0x68); a.ld0(0x11, 0)
    a.an(0x4E, 0xFF); a.jmp("g_qm", cc="NZ"); a.addm(0x40, 0x10, 2); a.jmp("g_qe")
    a.label("g_qm"); a.subm(0x40, 0x10, 2)
    a.label("g_qe")
    a.movrr(0x5A, 0x0A); a.movrr(0x5B, 0x0B); a.ld0(0x1A, 1); a.ld0(0x1B, 0); a.subm(0x5A, 0x1A, 2)
    a.movrr0(0x1A, 0x6A); a.movrr0(0x1B, 0x6B); a.subm(0x5A, 0x1A, 2)       # e = N - 1 - rem
    a.movrr0(0x13, 0x48); a.movrr0(0x12, 0x4A); a.ld0(0x16, 0)
    a.label("g_x")
    a.an(0x4F, 0xFF); a.jmp("g_c0go", cc="NZ")
    a.movrr0(0x14, 0x5A); a.movrr(0x51, 0x14)                               # 8-bit e
    a.ldw(2, FL.ROWHI); a.ld_ro(0x78, 0x16, ireg=2); a.ldw(2, FL.BITY); a.ld_ro(0x5D, 0x16, ireg=2)
    a.movrr0(0x14, 0x40)
    for W in (8, 16):
        a.label(f"g_x{W}")
        if W == 8: a.an(0x4B, 0xFF); a.jmp("g_x16", cc="NZ")
        a.bit_i(0x41, 0x80); a.jmp(f"g{W}L", **Z)
        a.an(0x41, 0xFF); a.jmp(f"g{W}R", cc="NZ")
        a.movrr(0x57, 0x14); a.sb(0x57, 96); a.jmp(f"g{W}R", **NC)
        a.movrr0(0x38, 0x40); a.ad(0x38, 8)
        a.an(0x4E, 0xFF); a.jmp(f"g{W}mE", cc="NZ")
        if W == 8: enter(a, "up")
        else: a.jmp(f"g{W}pr")
        a.label(f"g{W}mE")
        if W == 8: enter(a, "um")
        else: a.jmp(f"g{W}mr")
        a.label(f"g{W}L"); a.ld0(0x38, 8)
        a.an(0x4E, 0xFF); a.jmp("g_c0go", cc="NZ")
        a.movrr(0x56, 0x14); a.cmp(0x56); a.jmp(f"g{W}pPr")                 # d = -x
        a.label(f"g{W}R")
        a.an(0x4E, 0xFF); a.jmp("t_ret", **Z)
        a.movrr(0x56, 0x14); a.sb(0x56, 95); a.jmp(f"g{W}mPr")              # d = x - 95
    def nxt(tag, row):
        a.shr(0x5D, 1); a.jmp(tag, cc="NZ"); a.ld(0x5D, 0x80); a.sb(0x78, -1 & 0xFF)
        a.label(tag); a.sb(0x54, 1); a.jmp(row, cc="NZ"); a.rtn()
    def tog(): a.ld_io(0x15, 0, 0); a.xrm0(0x15, 0x5D, 1); a.st_io(0x15, 0, 0)
    for W in (8, 16):
        sub = (lambda: a.subrr(0x51, 0x13)) if W == 8 else (lambda: a.subm(0x5A, 0x02, 2))
        add = (lambda: a.addrr(0x51, 0x12)) if W == 8 else (lambda: a.addm(0x5A, 0x0A, 2))
        for sx in (1, -1):
            t = f"g{W}{'p' if sx > 0 else 'm'}"
            a.label(t + "r"); tog()
            sub(); a.jmp(t + "k", **NC)
            a.label(t + "w"); a.ad(0x38, sx & 0xFF)
            a.movrr(0x57, 0x38)
            if sx > 0: a.sb(0x57, 104); a.jmp("t_ret", **Z)
            else: a.sb(0x57, 7); a.jmp("g_c0k", **Z)
            add(); a.jmp(t + "w", **NC)
            a.label(t + "k"); nxt(t + "k2", t + "r")
            # off one side: d column steps to the edge (left: column 0 toggled meanwhile)
            a.label(t + "Pr")
            if sx > 0: tog()
            sub(); a.jmp(t + "Pk", **NC)
            a.label(t + "Pw"); a.sb(0x56, 1); a.jmp(t + "Pe", **Z); add(); a.jmp(t + "Pw", **NC)
            a.label(t + "Pk"); nxt(t + "Pk2", t + "Pr")
            a.label(t + "Pe")
            if sx < 0: a.ld0(0x38, 103)
            add(); a.jmp(t + "w", **NC); a.jmp(t + "k")
    a.label("g_c0k"); a.ld0(0x38, 8); nxt("g_c0k2", "g_c0r")
    a.label("g_c0r"); tog(); a.jmp("g_c0k2x")
    a.label("g_c0k2x"); a.shr(0x5D, 1); a.jmp("g_c0k3", cc="NZ"); a.ld(0x5D, 0x80); a.sb(0x78, -1 & 0xFF)
    a.label("g_c0k3"); a.sb(0x54, 1); a.jmp("g_c0r", cc="NZ"); a.rtn()

    # the common case, 8-bit err starting on screen: the unrolled rows, a bound check per column step
    for sx, t in ((1, "up"), (-1, "um")):
        def onstep(j, t=t, sx=sx):
            a.ad(0x38, sx & 0xFF); a.movrr(0x57, 0x38)
            if sx > 0: a.sb(0x57, 104); a.jmp("t_ret", cc="NZ", neg=True)
            else: a.sb(0x57, 7); a.jmp(f"{t}{j}c", cc="NZ", neg=True)
        rows_loop(a, t, lambda: a.subrr(0x51, 0x13), lambda: a.addrr(0x51, 0x12), onstep, toggle=True, flush_on_step=True)
        if sx < 0:
            for j in range(8): a.label(f"{t}{j}c"); a.ld0(0x38, 8); a.jmp(f"c0{j}n")      # off the left: column 0
    a.label("g_c0n"); a.ld0(0x16, 0)
    a.label("g_c0go"); a.ldw(2, FL.ROWHI); a.ld_ro(0x78, 0x16, ireg=2); a.ld0(0x38, 8); enter(a, "c0")
    rows_loop(a, "c0", None, None, None, toggle=True, flush_on_step=False)
    for sx, k in ((-1, "fm"), (1, "fp")):
        rows_loop(a, k, lambda: a.subrr(0x51, 0x13), lambda: a.addrr(0x51, 0x12), lambda j, sx=sx: a.ad(0x38, sx & 0xFF), toggle=True, flush_on_step=True)


ACC = 0x55                                       # bank 1: this band's rows still to toggle in the current column
KINDS = ["fp", "fm", "up", "um", "c0"]


def enter(a, k):
    """Jump into loop k at row position y & 7 (bank 0 $16 = the row), the accumulator empty."""
    a.movrr(0x57, 0x16); a.an(0x57, 7); a.movrr0(0x14, 0x57); a.ld(ACC, 0)
    a.ldw(1, ADDR["JT"] + 16*KINDS.index(k)); a.ld_ro(0x4C, 0x14, ireg=1); a.movrr0(0x15, 0x4C)
    a.ldw(1, ADDR["JT"] + 16*KINDS.index(k) + 8); a.ld_ro(0x4D, 0x14, ireg=1)
    a.ijmp(0x15, 0x4D)


def flush(a):
    a.ld_io(0x15, 0, 0); a.xrm0(0x15, ACC, 1); a.st_io(0x15, 0, 0); a.ld(ACC, 0)


def rows_loop(a, t, sub, add, step, toggle, flush_on_step):
    """Rows unrolled by position in the band (bit 0x80 >> j): each row ORs its bit into ACC; the column's
    byte is toggled once, when the column moves or the band ends. Labels t{j} (row), t{j}w (a column
    step), t{j}n (the row done)."""
    for j in range(8):
        a.label(f"{t}{j}")
        if toggle: FL.or1(a, ACC, 0x80 >> j)
        if sub:
            sub(); a.jmp(f"{t}{j}n", cc="C", neg=True)
            if flush_on_step: flush(a)
            a.label(f"{t}{j}w"); step(j); add(); a.jmp(f"{t}{j}w", cc="C", neg=True)
        a.label(f"{t}{j}n"); a.sb(0x54, 1); a.jmp(f"{t}x", cc="NZ", neg=True)
        if j == 7:
            if toggle: flush(a)
            a.sb(0x78, -1 & 0xFF); a.jmp(f"{t}0")
    a.label(f"{t}x")
    if toggle: a.ld_io(0x15, 0, 0); a.xrm0(0x15, ACC, 1); a.st_io(0x15, 0, 0)
    a.rtn()


EL = edge_lists()
ADDR = {}


def flight_blobs():
    """The space engine's routines and tables (its edge walker, divisions, multiply, row tables)."""
    sb_ = FL.subs(); sub = sb_.assemble(); clipc = sb_.clip.assemble(); solc = [b.assemble() for b in sb_.sol]
    rows = bytes((FL.FB >> 8) + (y >> 3) for y in range(64)) + bytes(y & 7 for y in range(64)) + bytes(8*(y & 7) for y in range(64))
    la = FL.line_code(); lcode = la.assemble()
    blobs = [(FL.MISC, FL.ship.misc().assemble())] + FL.mat.pages() + [(FL.SUBS, sub), (FL.CLIPC, clipc), (FL.ROWHI, rows),
             (FL.LINE, lcode), (FL.LTABS, FL.L.tables()), (FL.LENTS, FL.L.entries(la.labels))] + FL.tables() + \
            list(zip(FL.SOLC, solc)) + FL.solid_tables()
    return blobs, sb_.labels


def free_ranges(blobs, lo, hi):
    used = sorted((c, c + len(b)) for c, b in blobs)
    out, p = [], lo
    for u0, u1 in used:
        if u1 <= p or u0 >= hi: continue
        if u0 > p: out.append([p, u0])
        p = max(p, u1)
    if p < hi: out.append([p, hi])
    return out


def build(stop_after=None, name="rom-luge", delays=None):
    blobs, labs = flight_blobs()
    KW, KT, KD, KO = slot_tables()
    st = stream()
    el = bytes(x for lst in EL for e in lst for x in e)
    if delays is None: delays = pace()
    BXL, BXH, BYL, BYH = centre_tables(KO)
    datas = dict(KW=KW, KT=KT, KD=KD, KO=KO, BXL=BXL, BXH=BXH, BYL=BYL, BYH=BYH, TRIG=TRIG, EL=el, DLY=bytes(delays), FTL=bytes(NFR), FTH=bytes(NFR))
    datas.update({f"S{n}": s for n, s in enumerate(st)})
    datas["FONT"] = font_bytes()
    for c, b in caption_strings().items(): datas[f"C{c}"] = b
    datas["CAPL"] = bytes(17); datas["CAPH"] = bytes(17)
    datas["CAPC"] = bytes(200)
    # code first (its size), then the data into free ROM
    for k in datas: ADDR.setdefault(k, 0)
    datas["JT"] = bytes(16*len(KINDS)); ADDR.setdefault("JT", 0)
    for it in range(3):
        if it: datas["JT"] = b"".join(bytes(a.labels[f"{k}{j}"] & 0xFF for j in range(8)) + bytes(a.labels[f"{k}{j}"] >> 8 for j in range(8)) for k in KINDS)
        a = Asm(CODE); a.labels.update({k: v for k, v in labs.items() if k not in ("A", "B")})
        emit(a, NFR, stop_after, delays); code = a.assemble()
        ca = Asm(ADDR["CAPC"]); emit_caption(ca); datas["CAPC"] = ca.assemble() + bytes(max(0, 200 - len(ca.buf)))
        assert len(ca.buf) <= 200
        keep = [(k0 + 0x4000, b"\0"*(k1 - k0)) for k0, k1 in XR.KEEP]
        free = free_ranges(blobs + keep + [(CODE, code)], CODE, 0xC000) + free_ranges(blobs, 0x0000, 0x3000)
        free += free_ranges(blobs, 0x3000, 0x3900)
        for k in sorted(datas, key=lambda k: (k != "CAPC", -len(datas[k]))):   # (CAPC, code, first: into the high ROM)
            r = next(r for r in free if r[1] - r[0] >= len(datas[k]))
            ADDR[k] = r[0]; r[0] += len(datas[k])
        datas["FTL"] = bytes(ADDR[f"S{n}"] & 0xFF for n in range(NFR)); datas["FTH"] = bytes(ADDR[f"S{n}"] >> 8 for n in range(NFR))
        datas["CAPL"] = bytes([0] + [ADDR.get(f"C{c}", 0) & 0xFF for c in range(1, 17)]); datas["CAPH"] = bytes([0] + [ADDR.get(f"C{c}", 0) >> 8 for c in range(1, 17)])
    assert (ADDR["FONT"] & 0xFF) + len(datas["FONT"]) <= 0x100, "the font must not cross a page (ld_ro's offset)"
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, blobs + [(CODE, code)] + [(ADDR[k], v) for k, v in datas.items()])
    rom1[FL.HOOK:FL.HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code)


def bench(dst, labels, script, mark=False):
    sc = os.path.join(ROOT, "out", "luge.txt"); open(sc, "w").write(script)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}")
    if mark: env["BENCH_M"] = f"{labels['A']:04X}"
    return subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr


FPS = 4.1                         # steady: the slowest frame (220k cycles, with its caption) fits


def marks(delays):
    labels, dst, _ = build(name="rom-luge-test", delays=delays)
    out = bench(dst, labels, f"wait 2500\npress AC\nwait {NFR*400 + 500}\n", mark=True)
    m = [int(l.split()[1]) for l in out.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])][:NFR]


def pace():
    p = os.path.join(HERE, "delays.bin")
    if os.path.exists(p) and len(open(p, "rb").read()) == NFR: return list(open(p, "rb").read())
    d0 = marks([0]*NFR); d1 = marks([100]*NFR)
    step = (sum(d1) - sum(d0))/(100*NFR)
    Tgt = 910000/FPS
    print("unpaced cycles", min(d0), max(d0), "target", round(Tgt))
    dl = [max(0, min(255, round((Tgt - c)/step))) for c in d0]
    open(p, "wb").write(bytes(dl))
    return dl


def run(n):
    labels, dst, cs = build(stop_after=n, name="rom-luge-test")
    shot = os.path.join(ROOT, "out", "luge.pgm")
    out = bench(dst, labels, f"wait 2500\npress AC\nwait 200\nwait {1500 + n*400}\nscale 1\nshot {shot}\n")
    import drawkernel as D
    return D.read_pgm(shot), cs


def record_gif(path=os.path.join(HERE, "luge.gif"), ms=100):
    from PIL import Image
    labels, dst, _ = build()
    rec = os.path.join(ROOT, "out", "luge-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    bench(dst, labels, f"wait 2500\npress AC\nscale 3\nwait 200\nrecord {rec} 20\nwait {round(NFR*2*1000/FPS)}\nrecord off\n")
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    w0 = reference(0).astype(bool)
    k = next(i for i, f in enumerate(fr) if ((np.asarray(f)[1::3, 1::3] < 128) == w0).all())
    fr = fr[k::ms // 20][:round(NFR*1000/FPS/ms)]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


if __name__ == "__main__":
    ok = True
    for n in (0, 1, 5, 17, 40, 77, 100, 150, 191, 250, NFR - 1):
        got, cs = run(n)
        want = reference(n % NFR)
        diff = int((np.array(got) != want).sum()); ok &= diff == 0
        print(f"frame {n:3d}: pixel diffs {diff}")
    print(f"code {cs} bytes; all exact: {ok}")
    build()
    if "gif" in sys.argv[1:]: print("gif frames:", record_gif())
