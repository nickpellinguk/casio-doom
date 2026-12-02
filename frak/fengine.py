#!/usr/bin/env python3
"""Frak! on the Casio fx-7000G (quarter scale), native engine, built from external ROM.

Milestone 1: a level is drawn into a RAM bitmap at load time, and a 96-column window
of it is copied to the LCD each frame (left/right scroll).

RAM bitmap: band-major, page $48+b holds rows 8b..8b+7 for columns 0..255, one byte per
column in the LCD's own bit order (so the screen copy is a plain blit). Pages $47 and $50 are guard bands for sprites that poke out.
Sprites (ROM): 4 bytes per column (ink lo, ink hi, mask lo, mask hi; bit j = row j).
Sprites are shifted in plain bit order (bit k = row k) and their bytes converted with T.
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from asm import Asm, CMD, DAT
import drawkernel as D
import fconvert as C

ROOT = os.path.join(HERE, "..")
HOOK, CODE = 0x7138, 0x1800
TT, SPT, SPD = 0x0000, 0x0100, 0x0300          # bit-order table, sprite table (2 pages), sprite data
BM = 0x48                                       # bitmap pages $48..$4F (guards $47, $50)
_n = [0]
def L(s): _n[0] += 1; return f"{s}{_n[0]}"
ORDER = {"oLadder": 0, "oPlatform": 1, "oStaticObject": 1, "oPickup": 2, "oMeanie": 3, "oTrogg": 4}


def lcd_bits(v):                                # bit k = row k  ->  LCD byte
    out = 0
    for w in range(8):
        if v >> w & 1: out |= (0x8 >> (w % 4)) << (4 * (w // 4))
    return out


def pieces(spr):
    """A sprite as stacked pieces of at most 16 rows: [(ink, mask, xo, yo)]."""
    ink, mask, xo, yo = spr; out = []
    for r0 in range(0, len(ink), 16):
        out.append((ink[r0:r0 + 16], mask[r0:r0 + 16], xo, yo - r0))
    return out


def build_data(level, static_only=False):
    """static_only: leave out what the game draws itself (Trogg, pickups, meanies)."""
    lv = C.levels()[level]; sprites = {}; names = []
    skip = ("oTrogg", "oPickup", "oMeanie") if static_only else ("oTrogg",)
    objs = sorted((t for t in lv["objs"] if t[0] != "oTrogg" and C.kind_of(t[0]) not in skip),
                  key=lambda t: ORDER[C.kind_of(t[0])])
    for o, *_ in objs:
        s = C.OBJS[o]["sprite"]
        if s not in sprites: sprites[s] = pieces(C.sprite(s)); names.append(s)
    spt = bytearray(512); spd = bytearray(); first = {}; n = 0
    for s in names:
        first[s] = 4 * n
        for ink, mask, xo, yo in sprites[s]:
            n = add_piece(spt, spd, n, ink, mask, xo, yo)
    lev = bytearray()
    for o, x, y, _ in objs:
        s = C.OBJS[o]["sprite"]
        for k in range(len(sprites[s])):
            lev += bytes([first[s] + 4 * k, x & 0xFF, y & 0xFF])
    lev += b"\xff"
    return lv, bytes(lcd_bits(v) for v in range(256)), spt, spd, lev


def add_piece(spt, spd, n, ink, mask, xo, yo):
    """Append sprite piece n (columns: ink lo/hi, mask lo/hi) to the 2-page table; returns n + 1."""
    assert n < 64 and len(ink) <= 16
    w = len(ink[0]); p = SPD + len(spd)
    for i in range(w):
        iv = sum(ink[j][i] << j for j in range(len(ink))); mv = sum(mask[j][i] << j for j in range(len(ink)))
        spd += bytes([iv & 0xFF, iv >> 8, mv & 0xFF, mv >> 8])
    spt[4 * n: 4 * n + 3] = bytes([w, xo & 0xFF, yo & 0xFF]); spt[0x100 + 4 * n: 0x102 + 4 * n] = bytes([p & 0xFF, p >> 8])
    return n + 1


SAVE_BASE = 0x4600                  # side stack of saved bytes (grows up, pre-increment)
SP_LO, SP_HI = 0x76, 0x77           # bank 1: stack pointer (last byte written)


def _push(a, reg):                  # push a bank-1 byte onto the side stack (uses IZ)
    a.movrr0(0x3A, SP_LO); a.movrr0(0x1D, SP_HI); a.movrr(0x7A, 0x1D); a.st_inc(reg, 2)
    a.movrr(SP_LO, 0x3A); a.movrr0(0x1D, 0x7A); a.movrr(SP_HI, 0x1D)


def variants(ink, mask):
    """A sprite piece pre-shifted down by s = 0..7 rows, in the LCD's bit order: for s, nb bands
    (8-row bitmap pages) of w columns each, band by band, [ink, ~mask] a column."""
    w, h = len(ink[0]), len(ink); out = []
    for s in range(8):
        nb = (h + s + 7) // 8; d = bytearray()
        for k in range(nb):
            for i in range(w):
                iv = sum(ink[j][i] << j for j in range(h)) << s; mv = sum(mask[j][i] << j for j in range(h)) << s
                d += bytes([lcd_bits(iv >> 8 * k & 0xFF), lcd_bits(~(mv >> 8 * k) & 0xFF)])
        out.append((nb, bytes(d)))
    return out


def emit_split(a):
    """$5C = w1, $5D = w2: the w columns from X ($16, bank 0; w in bank-0 $20) up to the page's end, then
    the rest (wrapped to column 0 of the same page, as one column at a time would)."""
    a.movrr(0x5C, 0x20); a.ld(0x5D, 0)
    dn = L("sp")
    a.movrr(0x57, 0x16); a.an(0x57, 0xFF); a.jmp(dn, cc="NZ", neg=True)        # X = 0: no wrap
    a.ld(0x57, 0); a.subrr(0x57, 0x16)                                          # room = 256 - X
    a.movrr0(0x1D, 0x57); a.movrr(0x56, 0x20); a.subrr(0x56, 0x1D)              # w - room
    a.jmp(dn, cc="C"); a.jmp(dn, cc="NZ", neg=True)
    a.movrr0(0x1E, 0x56); a.movrr(0x5D, 0x1E); a.movrr(0x5C, 0x1D)
    a.label(dn)


def _seg(a, body, wreg, wrap):
    """body over the w1 ($5C) columns, then (if any) wrap() and body over the w2 ($5D)."""
    lp = L("lp"); a.movrr0(0x1D, wreg); a.movrr(0x5E, 0x1D)
    a.label(lp); body(); a.sb(0x5E, 1); a.jmp(lp, cc="NZ")


def emit_band_ptrs(a, read=True, write=True):
    """IY = (page $19, X $16) to read; IZ = the same less 1 to write (pre-increment)."""
    if read: a.movrr(0x57, 0x16); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x19)
    if write:
        a.movrr(0x57, 0x16); a.sb(0x57, 1); a.movrr0(0x3A, 0x57); a.movrr(0x7A, 0x19)
        nb = L("pz"); a.jmp(nb, cc="C", neg=True); a.sb(0x7A, 1)               # X = 0: page below
        a.label(nb)


def emit_save_band(a):
    """Push the band's bytes (page $19, X $16, w1/w2 in $5C/$5D) onto the side stack."""
    emit_band_ptrs(a, write=False)
    a.movrr0(0x3A, SP_LO); a.movrr0(0x1D, SP_HI); a.movrr(0x7A, 0x1D)
    body = lambda: (a.ldm(0x56, 0x56, ireg=1, bank1=True), a.st_inc(0x56, 2))
    _seg(a, body, 0x5C, None)
    w2 = L("w2"); a.an(0x5D, 0xFF); a.jmp(w2, cc="NZ", neg=True)
    a.sb(0x79, 1); _seg(a, body, 0x5D, None)
    a.label(w2)
    a.movrr(SP_LO, 0x3A); a.movrr0(0x1D, 0x7A); a.movrr(SP_HI, 0x1D)


def emit_draw(a, save=False, vt=0x0300):
    """Sprite at ($10 x, $11 y) with table entry offset $12: masked into the bitmap, band by band,
    from its pre-shifted variant (VT page + s: [ptr lo, ptr hi, nb] at the entry offset).
    save=True ("draws"): each band's bytes are pushed onto the side stack first, then a header
    [X0, page, w, nb], so restore_all can put the level back."""
    p = "draws" if save else "draw"
    a.label(p)
    a.movrr(0x57, 0x12); a.movrr0(0x38, 0x57); a.ld(0x78, SPT >> 8); a.ldm(0x20, 0x22, ireg=0, bank1=False)
    # X = x - xo ; Y' = y - yo + 8 ; page = $47 + Y'>>3 ; s = Y' & 7
    a.movrr(0x57, 0x10); a.subrr(0x57, 0x21); a.movrr0(0x16, 0x57)                 # X
    a.movrr(0x57, 0x11); a.subrr(0x57, 0x22); a.sb(0x57, 0xF8); a.movrr0(0x17, 0x57)   # Y'
    a.an(0x57, 0x07); a.sb(0x57, (256 - (vt >> 8)) & 0xFF); a.movrr0(0x1D, 0x57)   # VT page + s
    a.movrr(0x57, 0x17)
    for _ in range(3): a.clc(); a.rod(0x57)
    a.sb(0x57, (256 - (BM - 1)) & 0xFF); a.movrr0(0x19, 0x57)                      # page
    a.movrr(0x78, 0x1D); a.movrr(0x57, 0x12); a.movrr0(0x38, 0x57)
    a.ldm(0x21, 0x22, ireg=0, bank1=False); a.ldm(0x1A, 0x1A, ireg=0, bank1=False)  # variant: ptr, nb
    a.movrr(0x5B, 0x1A)                                                             # bands
    # clip to the bitmap and its guard pages ($47..$50): bands below $50 would land on the RAM
    # after it (a page past $50, or wrapped above the top: one band into the guard page instead)
    cl, ok = L("cl"), L("cok")
    a.movrr(0x57, 0x19); a.sb(0x57, BM + 9); a.jmp(cl, cc="C")
    a.ld0(0x19, BM + 8); a.ld(0x5B, 1); a.jmp(ok)
    a.label(cl)
    a.ld(0x57, BM + 9); a.subrr(0x57, 0x19); a.movrr0(0x1D, 0x57)                 # room = $51 - page
    a.movrr0(0x1E, 0x5B); a.movrr(0x56, 0x1E); a.subrr(0x56, 0x1D); a.jmp(ok, cc="C")
    a.movrr(0x5B, 0x1D)                                                             # nb = room
    a.label(ok)
    if save: a.movrr0(0x1D, 0x5B); a.movrr(0x5F, 0x1D)
    a.movrr(0x57, 0x21); a.movrr0(0x38, 0x57); a.movrr(0x78, 0x22)                # IX = its data
    emit_split(a)
    if save: a.movrr(0x60, 0x16); a.movrr(0x61, 0x19); a.movrr(0x62, 0x20)       # header
    a.label(p + "_band")
    if save: emit_save_band(a)
    emit_band_ptrs(a)
    def body():
        a.ldm(0x1A, 0x1B, ireg=0, bank1=False); a.ldm(0x56, 0x56, ireg=1, bank1=True)
        a.andrr(0x56, 0x1B); a.orrr(0x56, 0x1A); a.st_inc(0x56, 2)
    _seg(a, body, 0x5C, None)
    w2 = L("w2"); a.an(0x5D, 0xFF); a.jmp(w2, cc="NZ", neg=True)
    a.sb(0x79, 1); a.sb(0x7A, 1); _seg(a, body, 0x5D, None)
    a.label(w2)
    a.ad(0x19, 1); a.sb(0x5B, 1); a.jmp(p + "_band", cc="NZ")
    if save:
        a.movrr0(0x3A, SP_LO); a.movrr0(0x1D, SP_HI); a.movrr(0x7A, 0x1D)
        for r in (0x60, 0x61, 0x62, 0x5F): a.st_inc(r, 2)
        a.movrr(SP_LO, 0x3A); a.movrr0(0x1D, 0x7A); a.movrr(SP_HI, 0x1D)
    a.rtn()


def emit_draw_shift(a, save=False):
    """Sprite at ($10 x, $11 y) with table entry offset $12: masked into the bitmap.
    save=True ("draws"): each overwritten byte is pushed onto the side stack first, then a
    header [X0, page, w], so restore_all can put the level back."""
    p = "draws" if save else "draw"
    a.label(p)
    # sprite id = 4 * index: [w, xo, yo, -] at SPT + id, [ptr lo, ptr hi] at SPT + $100 + id
    a.movrr(0x57, 0x12); a.movrr0(0x38, 0x57); a.ld(0x78, SPT >> 8); a.ldm(0x20, 0x22, ireg=0, bank1=False)
    a.movrr(0x57, 0x12); a.movrr0(0x38, 0x57); a.ld(0x78, (SPT >> 8) + 1); a.ldm(0x24, 0x25, ireg=0, bank1=False)
    # X = x - xo ; Y' = y - yo + 8 ; page = $47 + Y'>>3 ; s = Y' & 7
    a.movrr(0x57, 0x10); a.subrr(0x57, 0x21); a.movrr0(0x16, 0x57)                 # X
    a.movrr(0x57, 0x11); a.subrr(0x57, 0x22); a.sb(0x57, 0xF8); a.movrr0(0x17, 0x57)   # Y'
    a.an(0x57, 0x07); a.movrr0(0x18, 0x57)                                          # s
    a.movrr(0x57, 0x17)
    for _ in range(3): a.clc(); a.rod(0x57)
    a.sb(0x57, (256 - (BM - 1)) & 0xFF); a.movrr0(0x19, 0x57)                      # page
    if save: a.movrr(0x60, 0x16); a.movrr(0x61, 0x19); a.movrr(0x62, 0x20)          # header
    a.movrr(0x57, 0x24); a.movrr0(0x38, 0x57); a.movrr(0x78, 0x25)                # I0 = column data
    a.movrr(0x5E, 0x20)                                                             # columns left
    a.label(p + "_col")
    a.ldm(0x50, 0x53, ireg=0, bank1=True)                    # ink lo,hi ; mask lo,hi
    a.ld(0x54, 0); a.ld(0x55, 0)                              # 3rd bytes
    a.movrr(0x46, 0x18)                                       # (not $5F: clc uses it)
    sh, sd = L("sh"), L("sd")
    a.label(sh); a.an(0x46, 0xFF); a.jmp(sd, cc="NZ", neg=True)
    a.clc(); a.rou(0x50); a.rou(0x51); a.rou(0x54)
    a.clc(); a.rou(0x52); a.rou(0x53); a.rou(0x55)
    a.sb(0x46, 1); a.jmp(sh)
    a.label(sd)
    # the shifted ink and mask bytes into the LCD's bit order (T is a bit permutation, so
    # AND/OR/NOT commute with it): 6 lookups, sprite pointer I0 saved round them
    a.movrr(0x5B, 0x38); a.movrr0(0x1B, 0x78)
    for r in (0x50, 0x51, 0x54, 0x52, 0x53, 0x55):
        a.movrr0(0x38, r); a.ld(0x78, TT >> 8); a.ldm(r, r, ireg=0, bank1=True)
    a.movrr0(0x38, 0x5B); a.movrr(0x78, 0x1B)
    # three bitmap bytes at (page+k, X): b = (b & ~mask) | ink
    for k, (ink, msk) in enumerate(((0x50, 0x52), (0x51, 0x53), (0x54, 0x55))):
        a.movrr(0x57, 0x16); a.movrr0(0x39, 0x57)             # IY lo = X
        a.movrr(0x79, 0x19)
        if k: a.sb(0x79, (256 - k) & 0xFF)                    # page + k
        a.ldm(0x56, 0x56, ireg=1, bank1=True)                 # b
        if save: _push(a, 0x56)
        a.movrr0(0x1E, msk); a.movrr(0x5D, 0x1E); a.inv(0x5D); a.movrr0(0x1E, 0x5D); a.andrr(0x56, 0x1E)
        a.movrr0(0x1E, ink); a.orrr(0x56, 0x1E)
        emit_bm_store(a, k)
    a.movrr(0x57, 0x16); a.sb(0x57, 0xFF); a.movrr0(0x16, 0x57)                    # X += 1
    a.sb(0x5E, 1); a.jmp(p + "_col", cc="NZ")
    if save:
        for r in (0x60, 0x61, 0x62): _push(a, r)
    a.rtn()


def emit_bm_store(a, k):
    """Store bank-1 $56 at bitmap (page $19 + k, column $16), via IZ (pre-increment)."""
    a.movrr(0x57, 0x16); a.sb(0x57, 1); a.movrr0(0x3A, 0x57)          # IZ = addr - 1
    a.movrr(0x7A, 0x19)
    if k: a.sb(0x7A, (256 - k) & 0xFF)
    nb = L("nb"); a.movrr0(0x1E, 0x57); a.movrr(0x57, 0x1E); a.xr(0x57, 0xFF); a.jmp(nb, cc="NZ")
    a.sb(0x7A, 1)                                             # X = 0: the byte before is on the page below
    a.label(nb)
    a.st_inc(0x56, 2)


def emit_restore(a):
    """Pop the side stack (last sprite first) and write the saved bytes back."""
    from mac import ld16, mov16, sub16, add16
    a.label("restore_all")
    a.label("rs_top")
    # empty? (stack pointer == base - 1)
    a.movrr0(0x0C, SP_LO); a.movrr0(0x0D, SP_HI)
    ld16(a, 0x0A, SAVE_BASE - 1)
    ne = L("ne")
    a.movrr(0x57, 0x0C); a.xr(0x57, (SAVE_BASE - 1) & 0xFF); a.jmp(ne, cc="NZ")
    a.movrr(0x57, 0x0D); a.xr(0x57, (SAVE_BASE - 1) >> 8); a.jmp(ne, cc="NZ")
    a.rtn()
    a.label(ne)
    a.cal("restore_one"); a.jmp("rs_top")
    a.label("restore_one")                                    # pop one entry (stack not empty)
    a.movrr0(0x0C, SP_LO); a.movrr0(0x0D, SP_HI)
    ld16(a, 0x0A, 3); sub16(a, 0x0C, 0x0A)                   # header at sp - 3
    a.movrr(0x57, 0x0C); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x0D)
    a.ldm(0x60, 0x62, ireg=1, bank1=True); a.ldm(0x5F, 0x5F, ireg=1, bank1=True)   # X0, page, w, nb
    a.movrr0(0x16, 0x60); a.movrr0(0x19, 0x61); a.movrr0(0x20, 0x62)
    # data start = header - nb w
    a.movrr0(0x0A, 0x62); a.ld0(0x0B, 0); a.movrr0(0x1D, 0x5F); a.movrr(0x5B, 0x1D)
    sz = L("sz"); a.label(sz); sub16(a, 0x0C, 0x0A); a.sb(0x5B, 1); a.jmp(sz, cc="NZ")
    a.movrr(0x57, 0x0C); a.movrr0(0x39, 0x57); a.movrr(0x79, 0x0D)
    emit_split(a)
    a.movrr0(0x1D, 0x5F); a.movrr(0x5B, 0x1D)
    a.label("rs_band")
    emit_band_ptrs(a, read=False)
    body = lambda: (a.ldm(0x56, 0x56, ireg=1, bank1=True), a.st_inc(0x56, 2))
    _seg(a, body, 0x5C, None)
    w2 = L("w2"); a.an(0x5D, 0xFF); a.jmp(w2, cc="NZ", neg=True)
    a.sb(0x7A, 1); _seg(a, body, 0x5D, None)
    a.label(w2)
    a.ad(0x19, 1); a.sb(0x5B, 1); a.jmp("rs_band", cc="NZ")
    # sp = data start - 1
    ld16(a, 0x0A, 1); sub16(a, 0x0C, 0x0A)
    a.movrr(SP_LO, 0x0C); a.movrr(SP_HI, 0x0D)
    a.rtn()


def reset_stack(a):
    a.ld(SP_LO, (SAVE_BASE - 1) & 0xFF); a.ld(SP_HI, (SAVE_BASE - 1) >> 8)


def build(level="room_A_1", cx0=0):
    lv, tt, spt, spd, lev = build_data(level)
    LEV = SPD + len(spd)
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    # clear pages $47..$50
    a.ldw(2, ((BM - 1) << 8) - 1); a.ld(0x56, 0); a.ld(0x5E, 10); a.ld(0x5F, 0)
    a.label("clr"); a.st_inc(0x56, 2); a.sb(0x5F, 1); a.jmp("clr", cc="NZ"); a.sb(0x5E, 1); a.jmp("clr", cc="NZ")
    # draw the level's objects
    a.ldw(1, LEV)
    a.label("obj")
    a.ldm(0x12, 0x12, ireg=1, bank1=False)
    a.movrr(0x57, 0x12); a.xr(0x57, 0xFF); a.jmp("objd", cc="NZ", neg=True)
    a.ldm(0x10, 0x11, ireg=1, bank1=False)
    a.movrr(0x5C, 0x39); a.movrr0(0x1C, 0x79)                # save list pointer
    a.cal("draw")
    a.movrr0(0x39, 0x5C); a.movrr(0x79, 0x1C)
    a.jmp("obj")
    a.label("objd")
    a.ld0(0x14, cx0)                                          # camera x
    a.label("frame"); a.label("A")
    # keys: left/right scroll by 2
    a.pst("KO", 0x44); a.gst_ki(0x45); a.movrr0(0x1D, 0x45)
    nl, nr = L("nl"), L("nr")
    a.movrr(0x57, 0x1D); a.an(0x57, 0x08); a.jmp(nl, cc="NZ", neg=True)
    a.movrr(0x57, 0x14); a.sb(0x57, 2); a.jmp(nl, cc="C"); a.movrr0(0x14, 0x57)
    a.label(nl)
    a.movrr(0x57, 0x1D); a.an(0x57, 0x10); a.jmp(nr, cc="NZ", neg=True)
    a.movrr(0x57, 0x14); a.sb(0x57, 0xFE); a.movrr0(0x1E, 0x57)
    a.sb(0x57, (lv["w"] - 96 + 1) & 0xFF); a.jmp(nr, cc="C", neg=True); a.movrr(0x57, 0x1E); a.movrr0(0x14, 0x57)
    a.label(nr)
    # copy the window: band b, columns cx..cx+95, through T
    a.ld(0x5C, 0)                                             # band
    a.label("band")
    a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x03); a.jmp("nb", cc="NZ")
    a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x04); a.jmp("b1", cc="NZ")
    D.gfx_cmd(a, 0); a.jmp("nb")
    a.label("b1"); D.gfx_cmd(a, 1)
    a.label("nb")
    a.movrr(0x57, 0x14); a.movrr0(0x39, 0x57)                 # IY = bitmap (band page, cx)
    a.movrr0(0x1E, 0x5C); a.ld(0x79, BM); a.addrr(0x79, 0x1E)
    a.ld(0x47, 4)                                             # 12 groups as 4 passes of 3
    a.label("grp")
    for _ in range(3):
        a.ldm(0x48, 0x4F, ireg=1, bank1=True)                # (LCD bit order: a plain blit)
        a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp("grp", cc="NZ")
    a.sb(0x5C, 0xFF); a.movrr0(0x1E, 0x5C); a.movrr(0x57, 0x1E); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)
    a.label("B")
    a.jmp("frame")
    emit_draw_shift(a)
    code = a.assemble()
    assert CODE + len(code) <= 0x3000 and LEV + len(lev) <= 0x1800
    dst = os.path.join(ROOT, "out", "rom-frak"); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for adr, blob in ((CODE, code), (TT, tt), (SPT, spt), (SPD, spd), (LEV, lev)):
        assert all(b == 0xFF for b in rom1[adr:adr + len(blob)]), hex(adr)
        rom1[adr:adr + len(blob)] = blob
    rom1[HOOK:HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, lv, len(code), len(spd) + len(spt) + len(lev)


def run(level, script, shot, cx0=0):
    labels, dst, lv, cs, ds = build(level, cx0)
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_REGS="14")
    open("/tmp/claude-0/frak/run.txt", "w").write("wait 2500\npress AC\nwait 1500\n" + script + "\nwait 600\nscale 1\nshot " + shot + "\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, "/tmp/claude-0/frak/run.txt"],
                         capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    cx = next((int(l.split("14=")[1][:2], 16) for l in out.splitlines() if l.startswith("REGS")), None)
    return cyc, cx, lv, cs, ds


if __name__ == "__main__":
    ok = True
    for level, sc, cx0 in (("room_A_1", "", 0), ("room_A_1", "hold 3000\npress RIGHT", 0), ("room_C_3", "", 0), ("room_E_2", "", 100)):
        cyc, cx, lv, cs, ds = run(level, sc, "/tmp/claude-0/frak/s.pgm", cx0)
        img = C.render(dict(lv, objs=[t for t in lv["objs"] if t[0] != "oTrogg"]), {})
        got = D.read_pgm("/tmp/claude-0/frak/s.pgm")
        print("cx", cx, "w", lv["w"])
        diff = sum(got[y][x] != (img[y][cx + x] if cx + x < lv["w"] else 0) for y in range(64) for x in range(96))
        ok &= diff == 0
        print(f"{level} cx={cx}: pixel diffs {diff}   frame {cyc} cyc = {910000/cyc:.1f} fps   code {cs} B, data {ds} B")
    print("all exact:", ok)
