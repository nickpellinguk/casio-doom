#!/usr/bin/env python3
"""Vortex game sequence: fly down a curving trench under the stars; a white gate grows out of the
distance, and as the ship passes through it the world flips to the vortex; a while later another
gate flips it back. Native, from external ROM.

Both backgrounds are 4-frame loops, 160 columns wide, shown through the same per-view column-gather
routines as vortex.py (the far side 1:1, the ship's side squeezed, the centre moving a little away
from the ship). Every band goes through one RAM page: gather, paint the gate (white: AND-clear the
gate's rows in its edge columns and its bar columns), patch in the ship, stream to the LCD.

The gate is a white rectangular frame whose size grows exponentially, step by step. Per step and
background, Python precomputes which rows of each band are its side edges and its top/bottom bars;
per step and view position, the clipped column runs of its left edge, right edge and bars.
"""
import math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, os.pardir, os.pardir, "tools")]
from asm import Asm, CMD, DAT
import logkernel as Kn, drawkernel as D, extrom as X
import vortex as V, trench as T, land as L, tvortex as TV, space as SP

ROOT = Kn.ROOT
W, NP, SW, SH, SY, XMAX, SX0 = V.W, V.NP, V.SW, V.SH, V.SY, V.XMAX, V.SX0
bit = V.bit

# ---- ROM layout (CPU addresses)
HW = W//2                                              # frames are left-right symmetric: only the left half is stored
ROT = {2}                                              # backgrounds whose right half is the left rotated 180 (else mirrored)
REV = 0x9A00                                           # band byte flipped upside down
NBG = 4                                                # land, trench, vortex, deep space
FPAGES = [[16*bg + 4*f for f in range(4)] for bg in range(NBG)]   # 4 pages a frame: 2 bands a page, 128 apart
FBT, PTAB, RTL, RTH = 0x9B00, 0x9C00, 0x9D00, 0x9E00   # frame pages; view per ship column; routine lo, hi
GTAB = 0xA100                                          # 4 pages per bg: white edge, bar rows; black edge, bar rows
SPR = 0xB200                                           # ship sprites: a page per bank
CODE = 0x8000                                          # main code, then the gather routines
GX = 0xB500                                            # gate column runs: page per view, 16 bytes a step (white, black)
RAMF = 0x4200                                          # RAM: the current background's right halves, decoded
BUF = 0x4100                                           # the band being built, columns at +1..+96

# ---- timing (in drawn frames)
WAIT, GSTEP, ANIM = 150, 2, 3                          # cruise before a gate; frames per gate step; per bg frame
GHW, GHH = 0.45, 0.45                                  # the gate in the trench: world half-width, half-height


def gate_size(k): return 2*1.2**k                      # screen half-width at step k (both backgrounds)


K = next(k for k in range(64) if gate_size(k) > 26)     # the step at which the ship reaches it


def floor_y(k):
    """Trench gate centre row if it stood on the floor."""
    z = T.FOCAL*GHW/gate_size(k)
    return T.HORIZON - T.FOCAL*(T.axis(z) - T.R + GHH + 0.05)/z


def gate_y(k, bg):
    """Gate centre row. Trench: a world rectangle standing on the floor, so it rides the curve up and away.
    Land, vortex and space: the same screen size, on the horizon / vortex centre / singularity, dropping
    toward the ship as it nears."""
    hw = gate_size(k)
    if bg == 0:
        return L.HORIZON + (SY + SH/2 - L.HORIZON)*(hw/gate_size(K - 1))**2
    if bg == 1:
        return floor_y(k) - (floor_y(K - 1) - (SY + SH/2))*(hw/gate_size(K - 1))**2   # lift: end on the ship
    return 31.5 + (SY + SH/2 - 31.5)*(hw/gate_size(K - 1))**2           # from the vortex centre to the ship


def gate_rows(k, bg, g=0):
    """Per band: (edge rows, bar rows) bit masks for step k; g = 1 grows the frame by a pixel each side
    (the black outline, drawn first, under the white frame)."""
    hw = gate_size(k); hh = hw; th = max(1, round(hh/7))
    y0, y1 = round(gate_y(k, bg) - hh) - g, round(gate_y(k, bg) + hh) + g
    E, H = [0]*8, [0]*8
    for y in range(max(0, y0), min(63, y1) + 1):
        E[y >> 3] |= bit(y & 7)
        if y < y0 + th + 2*g or y > y1 - th - 2*g: H[y >> 3] |= bit(y & 7)
    return E, H


def gate_cols(k, p, g=0):
    """(left edge, right edge, bars) as (start, count) column runs, clipped to the screen."""
    t = (p - (NP - 1)/2)/((NP - 1)/2)
    xc = round(48 - V.SHIFT*t)
    hw = gate_size(k); th = max(1, round(hw/7))
    x0, x1 = round(xc - hw) - g, round(xc + hw) + g
    th += 2*g
    def run(a, b):                                      # [a, b) clipped
        a, b = max(0, a), min(96, b)
        return (a, b - a) if b > a else (0, 0)
    return run(x0, x0 + th) + run(x1 - th + 1, x1 + 1) + run(x0, x1 + 1)


_frames = {}
def frames(bg):
    if bg not in _frames:
        def whole(img):
            if bg in ROT: return [img[y][:HW] + img[63 - y][:HW][::-1] for y in range(64)]
            return [row[:HW] + row[:HW][::-1] for row in img]
        _frames[bg] = [whole([L.frame, T.frame, TV.frame, SP.frame][bg](f)) for f in range(4)]

    return _frames[bg]


def model(idx, sx, bank, gate, k8):
    bg, f = idx >> 2, idx & 3
    img = frames(bg)[f]; p = V.pos(sx); S = V.colmap(p)
    out = [[row[c] for c in S] for row in img]
    if gate:
        k = k8 // 8
        for g, ink in ((1, 1), (0, 0)):                 # black outline, then the white frame
            E, H = gate_rows(k, bg, g); a0, an, b0, bn, c0, cn = gate_cols(k, p, g)
            for y in range(64):
                b, m = y >> 3, bit(y & 7)
                for x in list(range(a0, a0 + an)) + list(range(b0, b0 + bn)):
                    if E[b] & m: out[y][x] = ink
                for x in range(c0, c0 + cn):
                    if H[b] & m: out[y][x] = ink
    ink, cover = V.ship(bank)
    for y in range(SH):
        for x in range(SW):
            if cover[y][x]: out[SY + y][sx + x] = ink[y][x]
    return out


def tables():
    rom = []
    for bg in range(NBG):
        for f, img in enumerate(frames(bg)):
            data = bytearray()
            for b in range(8):
                data += bytes(sum(bit(w) for w in range(8) if img[8*b + w][x]) for x in range(HW)) + bytes(128 - HW)
            rom.append((FPAGES[bg][f] << 8, bytes(data)))
    rom.append((FBT, bytes(sum(FPAGES, []))))
    rom.append((REV, bytes(sum(bit(7 - w) for w in range(8) if v & bit(w)) for v in range(256))))
    rom.append((PTAB, bytes(V.pos(min(sx, XMAX)) for sx in range(256))))
    g = bytearray()
    for bg in range(NBG):
        for gr in (0, 1):
            E8, H8 = bytearray(256), bytearray(256)
            for k in range(K):
                E, H = gate_rows(k, bg, gr)
                for b in range(8): E8[8*k + b], H8[8*k + b] = E[b], H[b]
            g += E8 + H8
    rom.append((GTAB, bytes(g)))
    gx = bytearray()
    for p in range(NP):
        page = bytearray(256)
        for k in range(K): page[16*k:16*k + 12] = bytes(gate_cols(k, p) + gate_cols(k, p, 1))
        gx += page
    rom.append((GX, bytes(gx)))
    spr = bytearray()
    for bank in (-1, 0, 1):
        ink, cover = V.ship(bank)
        page = bytearray()
        for b in range(2):
            rows = [(w, 48 + 8*b + w - SY) for w in range(8)]
            col = lambda m, x: sum(bit(w) for w, y in rows if 0 <= y < SH and m[y][x])
            for gi in range(SW // 8):
                page += bytes(~col(cover, 8*gi + x) & 0xFF for x in range(8))
                page += bytes(col(ink, 8*gi + x) & col(cover, 8*gi + x) for x in range(8))
        spr += page + bytes(256 - len(page))
    rom.append((SPR, bytes(spr)))
    return rom


# ---------------------------------------------------------------- native
# bank 0: $10 ship column, $11 cruise timer, $12 sprite page (0..2), $13 frame page, $14 gate on,
# $15 anim count, $16 frame count, $18 gate step*8, $19 band, $1C gate row index, $1A routine lo, $1B gate step count,
# $1D background*4 + frame, $1F view, $20-$25 white / $26-$2B black gate column runs; bank 1: $5A routine hi, $5E gate page
def emit_decode(a):
    """Unpack the current background's 4 frames' right halves into RAM: each stored half band read
    backward from ROM, 8 bytes at a time, and written forward at RAMF (pages as in ROM, offset +1)."""
    a.label("decode")
    a.ld0(0x1C, 0)
    assert ROT == {2}
    a.movrr(0x57, 0x1D); a.an(0x57, 0x0C); a.sb(0x57, 8); a.jmp("drot", cc="NZ", neg=True)
    a.label("dpg")
    a.movrr(0x57, 0x1D); a.an(0x57, 0x0C)                                              # ROM page: 4 * (idx & $0C) + j
    for _ in range(2): a.movrr0(0x1E, 0x57); a.addrr(0x57, 0x1E)
    a.addrr(0x57, 0x1C); a.movrr0(0x1E, 0x57); a.movrr(0x78, 0x1E)
    a.ld(0x7A, RAMF >> 8); a.addrr(0x7A, 0x1C)
    for h in (0, 0x80):
        l = Kn.L("dl")
        a.ld0(0x38, h + HW - 1); a.ld0(0x3A, h); a.ld(0x41, HW // 8)
        a.label(l)
        for i in range(8): a.ldm(0x48 + i, 0x48 + i, ireg=0); a.ad(0x38, 0xFE)
        a.stm(0x48, 0x4F, ireg=2)
        a.sb(0x41, 1); a.jmp(l, cc="NZ")
    a.ad(0x1C, 1); a.movrr(0x57, 0x1C); a.sb(0x57, 16); a.jmp("dpg", cc="NZ")
    a.rtn()
    # rotated: RAM band b of a frame is ROM band 7 - b, read backward, each byte flipped upside down
    a.label("drot")
    a.ld(0x79, REV >> 8); a.ld0(0x39, 0)
    a.label("rpg")
    a.movrr(0x57, 0x1D); a.an(0x57, 0x0C)                                              # ROM page: 16 bg + (j ^ 3)
    for _ in range(2): a.movrr0(0x1E, 0x57); a.addrr(0x57, 0x1E)
    a.movrr(0x56, 0x1C); a.xr(0x56, 0x03); a.movrr0(0x1E, 0x56); a.addrr(0x57, 0x1E)
    a.movrr0(0x1E, 0x57); a.movrr(0x78, 0x1E)
    a.ld(0x7A, RAMF >> 8); a.addrr(0x7A, 0x1C)
    for h in (0, 0x80):
        l = Kn.L("rl")
        a.ld0(0x38, (h ^ 0x80) + HW - 1); a.ld0(0x3A, h); a.ld(0x41, HW // 8)
        a.label(l)
        for i in range(8):
            a.ldm(0x48 + i, 0x48 + i, ireg=0); a.ad(0x38, 0xFE)
            a.movrr0(0x1E, 0x48 + i); a.ld_ro(0x48 + i, 0x1E, ireg=1)                  # flip via the table
        a.stm(0x48, 0x4F, ireg=2)
        a.sb(0x41, 1); a.jmp(l, cc="NZ")
    a.ad(0x1C, 1); a.movrr(0x57, 0x1C); a.sb(0x57, 16); a.jmp("rpg", cc="NZ")
    a.rtn()


def emit_andrun(a):
    """andrun / orrun: AND / OR bank 0 $00-$07 into count $46 bytes of the band buffer from column $56."""
    for name, op in (("andrun", a.andm), ("orrun", a.orm)):
        x, l8, l1 = name + "x", name + "8", name + "1"
        a.label(name)
        a.an(0x46, 0xFF); a.jmp(x, cc="NZ", neg=True)
        a.ld(0x78, BUF >> 8); a.ld(0x7A, BUF >> 8)
        a.movrr0(0x3A, 0x56); a.sb(0x56, 0xFF); a.movrr0(0x38, 0x56)
        a.label(l8)
        a.movrr0(0x1E, 0x46); a.movrr(0x57, 0x1E); a.sb(0x57, 8); a.jmp(l1, cc="C")
        a.ldm(0x48, 0x4F, ireg=0); op(0x48, 0x00); a.stm(0x48, 0x4F, ireg=2)
        a.sb(0x46, 8); a.jmp(l8)
        a.label(l1)
        a.an(0x46, 0xFF); a.jmp(x, cc="NZ", neg=True)
        a.ldm(0x48, 0x48, ireg=0); op(0x48, 0x00, n=1); a.stm(0x48, 0x48, ireg=2)
        a.sb(0x46, 1); a.jmp(l1)
        a.label(x); a.rtn()


def emit_frame(a):
    V.emit_keys(a)
    a.ld(0x78, FBT >> 8); a.ld0(0x38, 0); a.ld_ro(0x57, 0x1D); a.movrr0(0x13, 0x57)     # frame page
    a.ld(0x78, PTAB >> 8); a.ld_ro(0x57, 0x10); a.movrr0(0x1F, 0x57)                   # view
    a.ld(0x78, RTL >> 8); a.ld_ro(0x57, 0x10); a.movrr0(0x1A, 0x57)
    a.ld(0x78, RTH >> 8); a.ld_ro(0x57, 0x10); a.movrr0(0x1E, 0x57); a.movrr(0x5A, 0x1E)
    a.movrr(0x5E, 0x1D); a.an(0x5E, 0x0C); a.sb(0x5E, (-(GTAB >> 8)) & 0xFF)  # gate rows page
    a.movrr(0x57, 0x18); a.addrr(0x57, 0x18); a.movrr0(0x39, 0x57)                     # gate column runs (16k)
    a.ld(0x79, GX >> 8); a.addrr(0x79, 0x1F); a.ldm(0x20, 0x27, ireg=1, bank1=False); a.ldm(0x28, 0x2B, ireg=1, bank1=False)
    a.movrr(0x56, 0x1D); a.an(0x56, 0x03)                                              # $17 = RAMF page + 4f
    for _ in range(2): a.movrr0(0x1E, 0x56); a.addrr(0x56, 0x1E)
    a.sb(0x56, (-(RAMF >> 8)) & 0xFF); a.movrr0(0x17, 0x56)
    a.ld0(0x19, 0)
    a.label("band")
    nb, b1 = Kn.L("nb"), Kn.L("b1")
    a.movrr(0x57, 0x19); a.an(0x57, 0x03); a.jmp(nb, cc="NZ")
    a.movrr(0x57, 0x19); a.an(0x57, 0x04); a.jmp(b1, cc="NZ")
    D.gfx_cmd(a, 0); a.jmp(nb)
    a.label(b1); D.gfx_cmd(a, 1)
    a.label(nb)
    hb = Kn.L("hb")
    a.ld0(0x38, 0); a.movrr(0x57, 0x19); a.clc(); a.rod(0x57); a.addrr(0x57, 0x13)                # page: band / 2
    a.movrr0(0x1E, 0x57); a.movrr(0x78, 0x1E)
    a.movrr(0x56, 0x19); a.an(0x56, 0x01); a.jmp(hb, cc="NZ", neg=True); a.ld0(0x38, 0x80)         # odd band: upper half
    a.label(hb)
    a.movrr(0x57, 0x19); a.clc(); a.rod(0x57); a.addrr(0x57, 0x17); a.movrr0(0x1E, 0x57)  # RAM page: $17 + band/2
    a.ld(0x7A, BUF >> 8); a.ld0(0x3A, 0)
    a.ijmp(0x1A, 0x5A)
    a.label("rram")
    # the gate
    a.movrr(0x57, 0x14); a.an(0x57, 0xFF); a.jmp("nogate", cc="NZ", neg=True)
    a.movrr(0x57, 0x18); a.addrr(0x57, 0x19); a.movrr0(0x1C, 0x57)                     # 8k + band
    for pg, runs, black in ((2, ((0x26, 0x27), (0x28, 0x29)), 1), (3, ((0x2A, 0x2B),), 1),
                            (0, ((0x20, 0x21), (0x22, 0x23)), 0), (1, ((0x24, 0x25),), 0)):
        skip = Kn.L("gs")
        a.movrr0(0x1E, 0x5E); a.movrr(0x78, 0x1E)                                     # bank 1 to bank 1 via bank 0
        if pg: a.sb(0x78, 0x100 - pg)
        a.ld0(0x38, 0); a.ld_ro(0x5D, 0x1C); a.an(0x5D, 0xFF); a.jmp(skip, cc="NZ", neg=True)
        if not black: a.inv(0x5D)
        for r in range(8): a.movrr0(r, 0x5D)
        for st, n in runs:
            a.movrr(0x56, st); a.movrr(0x46, n); a.cal("orrun" if black else "andrun")
        a.label(skip)
    a.label("nogate")
    # the ship, in bands 6 and 7
    a.movrr(0x57, 0x19); a.sb(0x57, 6); a.jmp("stream", cc="C")
    a.ld0(0x39, 0); a.an(0x57, 1); a.jmp("s0", cc="NZ", neg=True); a.ld0(0x39, 16*SW//8)
    a.label("s0"); a.ld(0x79, SPR >> 8); a.addrr(0x79, 0x12)
    a.ld(0x7A, BUF >> 8); a.ld(0x78, BUF >> 8)
    a.movrr(0x56, 0x10); a.movrr0(0x3A, 0x56); a.sb(0x56, 0xFF); a.movrr0(0x38, 0x56)
    for g in range(SW // 8):
        a.ldm(0x48, 0x4F, ireg=0); a.ldm(0x00, 0x07, ireg=1, bank1=False); a.ldm(0x08, 0x0F, ireg=1, bank1=False)
        a.andm(0x48, 0x00); a.orm(0x48, 0x08); a.stm(0x48, 0x4F, ireg=2)
    a.label("stream")
    a.ld(0x78, BUF >> 8); a.ld0(0x38, 1); a.ld(0x47, 12); a.label("sl")
    a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
    a.sb(0x47, 1); a.jmp("sl", cc="NZ")
    a.ad(0x19, 1); a.movrr(0x57, 0x19); a.an(0x57, 0x08); a.jmp("band", cc="NZ", neg=True)


def emit_state(a):
    """Advance the background loop, the cruise timer and the gate."""
    a.movrr(0x57, 0x15); a.sb(0x57, 1); a.movrr0(0x15, 0x57); a.jmp("an1", cc="NZ")
    a.ld0(0x15, ANIM)
    a.movrr(0x57, 0x1D); a.movrr(0x56, 0x1D); a.an(0x56, 0x0C); a.sb(0x57, 0xFF); a.an(0x57, 0x03)
    a.movrr0(0x1E, 0x56); a.addrr(0x57, 0x1E); a.movrr0(0x1D, 0x57)                  # idx = bg | (f + 1) & 3
    a.label("an1")
    a.movrr(0x57, 0x14); a.an(0x57, 0xFF); a.jmp("cruise", cc="NZ", neg=True)
    a.movrr(0x57, 0x1B); a.sb(0x57, 1); a.movrr0(0x1B, 0x57); a.jmp("sdone", cc="NZ")
    a.ld0(0x1B, GSTEP); a.movrr(0x57, 0x18); a.sb(0x57, 0xF8); a.movrr0(0x18, 0x57)    # next gate step
    a.sb(0x57, 8*K); a.jmp("sdone", cc="NZ")
    a.ld0(0x14, 0); a.ld0(0x11, WAIT)                                                 # reached: gate off
    a.movrr(0x57, 0x10); a.sb(0x57, 0x100 - SW//2)                                    # ship centre = sx + SW/2
    a.movrr(0x56, 0x24); a.movrr0(0x1E, 0x56); a.subrr(0x57, 0x1E)
    a.jmp("sdone", cc="C")                                                            # left of the gate: missed
    a.movrr(0x56, 0x25); a.movrr0(0x1E, 0x56); a.subrr(0x57, 0x1E)
    a.jmp("sdone", cc="C", neg=True)                                                  # right of it: missed
    nw = Kn.L("nw")
    a.movrr(0x57, 0x1D); a.sb(0x57, 0xFC); a.movrr(0x56, 0x1D); a.sb(0x56, 4*NBG - 4)   # next background, wrapping
    a.jmp(nw, cc="C"); a.movrr0(0x1E, 0x56); a.movrr(0x57, 0x1E)
    a.label(nw); a.movrr0(0x1D, 0x57); a.ld0(0x10, SX0); a.cal("decode"); a.jmp("sdone")   # through: ship snaps to the middle
    a.label("cruise")
    a.movrr(0x57, 0x11); a.sb(0x57, 1); a.movrr0(0x11, 0x57); a.jmp("sdone", cc="NZ")
    a.ld0(0x14, 1); a.ld0(0x18, 0); a.ld0(0x1B, GSTEP)
    a.label("sdone")


def emit_routines(r):
    """Per view, the band gather from a half-width symmetric frame. The caller points I0 at the band's
    stored half; all pointer moves are relative (ad $38), so the band may sit at either half of a page.
    Source columns past the centre come from the decoded right half in RAM (page in bank 0 $1E), read forward."""
    for p in range(NP):
        full = V.colmap(p)
        S = [c if c < HW else c - HW + 1 for c in full]          # offset in the ROM half, or in the RAM half (+1)
        r.label(f"ram{p}")
        cur, inram = 0, False
        for g in range(12):
            k = 0
            while k < 8:
                src = S[8*g + k]
                if full[8*g + k] >= HW and not inram: r.movrr(0x78, 0x1E); inram = True     # on to the RAM half
                if src != cur: r.ad(0x38, (src - cur) & 0xFF); cur = src
                n = 1
                while k + n < 8 and S[8*g + k + n] == src + n and (full[8*g + k + n] >= HW) == inram: n += 1
                r.ldm(0x48 + k, 0x48 + k + n - 1, ireg=0); cur += n; k += n
            r.stm(0x48, 0x4F, ireg=2)
        r.jmp("rram")


def build(stop_after=None):
    rom = tables()
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld0(0x10, SX0); a.ld0(0x11, WAIT); a.ld0(0x14, 0); a.ld0(0x18, 0); a.ld0(0x15, ANIM); a.ld0(0x1D, 0)
    a.ld0(0x16, 0)
    a.cal("decode")
    if stop_after is not None: a.ld(0x6E, stop_after & 0xFF); a.ld(0x6D, stop_after >> 8)
    a.label("frame"); a.label("A")
    emit_frame(a)
    a.label("B")
    if stop_after is not None:
        a.sb(0x6E, 1); a.jmp("go", cc="C", neg=True); a.sb(0x6D, 1); a.jmp("halt", cc="C")
        a.label("go")
    a.ad(0x16, 1)
    emit_state(a)
    a.jmp("frame")
    a.label("halt"); a.jmp("halt")
    emit_andrun(a); emit_decode(a)
    code = a.assemble()
    rbase = (CODE + len(code) + 0xFF) & ~0xFF
    r = Asm(rbase); r.labels["rram"] = a.labels["rram"]
    emit_routines(r); rcode = r.assemble()
    assert rbase + len(rcode) <= REV, (len(code), len(rcode))
    rt = [r.labels[f"ram{V.pos(min(sx, XMAX))}"] for sx in range(256)]
    rom += [(RTL, bytes(v & 0xFF for v in rt)), (RTH, bytes(v >> 8 for v in rt)), (CODE, code), (rbase, rcode)]
    spans = sorted((s, s + len(d)) for s, d in rom)
    assert all(e <= s2 for (_, e), (s2, _) in zip(spans, spans[1:])), "ROM overlap"
    dst = os.path.join(ROOT, "out", "rom-vortex-game"); os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, fn), "wb").write(open(os.path.join(ROOT, "rom", fn), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    X.wipe(rom1); X.place(rom1, rom)
    rom1[Kn.HOOK:Kn.HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a.labels, dst, len(code) + len(rcode)


def run(nframes, keys=""):
    labels, dst, cs = build(stop_after=nframes)
    shot = os.path.join(ROOT, "out", "vortex-game.pgm")
    env = dict(os.environ, BENCH_A=f"{labels['A']:04X}", BENCH_B=f"{labels['B']:04X}", BENCH_REGS="10,12,14,18,1D")
    sc = os.path.join(ROOT, "out", "vortex-game.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 200\n{keys}wait {300 + nframes*45}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = next((int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")), None)
    rd = {}
    for l in out.splitlines():
        if l.startswith("REGS "):
            for t in l.split()[1:]:
                k, v = t.split("="); rd[int(k, 16)] = int(v, 16)
    return cyc, D.read_pgm(shot), rd, cs


def record_gif(path=os.path.join(ROOT, "media", "vortex-game.gif"), ms=40, seconds=24):
    from PIL import Image
    labels, dst, _ = build()
    rec = os.path.join(ROOT, "out", "vortex-game-frames"); os.makedirs(rec, exist_ok=True)
    for fn in os.listdir(rec): os.remove(os.path.join(rec, fn))
    # weave left and right; going through each portal snaps the ship back to the middle, so after a
    # full cycle of levels the picture comes round to the opening frames again
    moves = [(k, t) for t in (400, 600, 300, 500, 400, 600, 300) for k in ("LEFT", "RIGHT")]
    body = "".join(f"wait 1200\nhold {t}\ngap 0\npress {k}\n" for k, t in moves)
    sc = os.path.join(ROOT, "out", "vortex-game-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 200\nrecord {rec} {ms} {labels['A']:04X}\n{body}wait 12000\nrecord off\n")
    subprocess.run([os.path.join(ROOT, "build", "fxrun"), "-d", dst, sc], check=True, capture_output=True)
    files = sorted(fn for fn in os.listdir(rec) if fn.endswith(".pgm"))
    raw = [open(os.path.join(rec, fn), "rb").read() for fn in files]
    # loop seamlessly: find a stretch whose end runs back into its start (two frames matching exactly),
    # spanning a full cycle of levels
    i, cut = next((i, k) for i in range(len(raw)//3) for k in range(i + len(raw)//2, len(raw) - 1)
                  if raw[k] == raw[i] and raw[k + 1] == raw[i + 1])
    files = files[i:cut]
    frames_ = [Image.open(os.path.join(rec, fn)).convert("L").resize((96*3, 64*3), Image.NEAREST).convert("P") for fn in files]
    frames_[0].save(path, save_all=True, append_images=frames_[1:], duration=ms, loop=0, optimize=True)
    print(f"{len(frames_)} frames -> {path}")


if __name__ == "__main__":
    if "gif" in sys.argv[1:]: record_gif(); sys.exit()
    ok = True
    for n, keys in ((0, ""), (40, ""), (160, ""), (175, ""), (188, ""), (200, ""), (370, ""), (400, ""),
                    (380, "hold 12000\npress LEFT\n"), (200, "hold 12000\npress LEFT\n"), (560, ""), (600, ""), (760, "")):
        cyc, got, rd, cs = run(n, keys)
        sx, bank, gate, k8, idx = rd[0x10], rd[0x12] - 1, rd[0x14], rd[0x18], rd[0x1D]
        want = model(idx, sx, bank, gate, k8)
        diff = sum(got[y][x] != want[y][x] for y in range(64) for x in range(96))
        ok &= diff == 0
        print(f"after {n:3d} frames: bg {idx >> 2} f {idx & 3} gate {gate} step {k8 // 8:2d} ship {sx:2d}: "
              f"pixel diffs {diff}   {cyc} cyc = {910000/cyc:.1f} fps")
    print(f"code {cs} bytes; K = {K}; all exact: {ok}")
