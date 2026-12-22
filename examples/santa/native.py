#!/usr/bin/env python3
"""Santa's Skidoo Run on the fx-7000G: the native build of nmodel.py.

The trench is the trench demo's engine (examples/trench/player.py): per frame the stream gives each
ring's bend offset, the calculator places the rings, walks the panels' edges into the edge-flag buffer,
and XOR-fills each row on its way to the LCD. On top of it, per tick:

  keys      LEFT / RIGHT steer, EXE starts
  game      nmodel.Game.tick: the title page, the round's box, the clock, the speed back after a spin, Santa's offset
            and sideways speed (16-bit, 1/16 pixel), the bend's throw times the speed from a table,
            the walls (stop dead, spin), the presents passed at this speed, the score, the round won or lost
  overlays  sprites are written into the edge-flag buffer before the fill, so that the fill itself
            produces them: for a sprite column, the buffer byte becomes (what the fill would show there,
            kept where the sprite is see-through, inked where it is solid) xor the previous column's
            shown byte; the column after the sprite is fixed up so the rest of the row is unchanged.
            The presents (per frame, from tables), Santa (one of four views), the HUD (11 character
            cells) and the box. The title page skips the trench: a flag in column 0 of every row turns
            the page white, then patches put the name, PRESS EXE or the high score, the snow and Santa on it.

Everything is in the 2 KB of RAM: the frame buffer (8 bands at $4000 + 256 b, columns at + 8 .. + 103),
and in the gaps of bands 0-1 the ring corners and the game state; the stack is
in band 7's gap.

    python3 examples/santa/native.py          build out/rom-santa, check frames against nmodel.py, time them
    python3 examples/santa/native.py gif      ... and record santa-native.gif (a scripted player)
"""
import os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import numpy as np
import nmodel as N
P = N.P
FL = P.FL
import extrom as XR, drawkernel as D
from asm import Asm, CMD, DAT

CODE = 0x8000
NRING, NFR = P.NRING, N.NFR
PT0, PT1 = 0x4068, 0x4168            # ring corners: rings 0-8 in band 0's gap, 9-10 in band 1's
SPLIT = 9


def pt(off):
    """RAM address of byte off of the ring-corner array (16 bytes a ring)."""
    i, r = divmod(off, 16)
    return (PT0 + 16 * i if i < SPLIT else PT1 + 16 * (i - SPLIT)) + r


VAR = 0x4190                          # the game state: bank 1 $48-$4F then $40-$43 while ticking
V_N, V_PX, V_VX, V_SP, V_Q, V_SPIN = 0, 1, 3, 5, 6, 7                 # $48 n .. $4F spin
V_STATE, V_ROUND, V_GOT, V_T = 8, 9, 10, 11                            # $40 state .. $43 ticks left
V_KEYS, V_RUN, V_CNT = 12, 13, 16                                      # keys; scripted keys; ticks left (tests)
V_TOT, V_PLAYED, V_BEST = 18, 21, 22                                   # the score's digits (units first); a game played; the high score's
K_L, K_R, K_EXE = N.K_L, N.K_R, N.K_EXE
READY, RUN, OVER, TITLE = N.READY, N.RUN, N.OVER, N.TITLE
HUD_CHARS = "0123456789 R/"           # the HUD's cells: 4 columns each (a black one, then the glyph)
TSX, TSY = 48 - N.SP.W // 2, 50 - N.SP.INK.shape[0]     # Santa on the title page

# ---------------------------------------------------------------- sprites to band patches


def patches(ink, sol, x, y):
    """(band high byte, x, n, data) per band the sprite covers; data = n x (keep, ink) bytes."""
    h, w = ink.shape; out = []
    for b in range(y // 8, (y + h - 1) // 8 + 1):
        data = bytearray()
        for c in range(w):
            keep, k = 0xFF, 0
            for r in range(8):
                yy = 8 * b + r - y
                if 0 <= yy < h and sol[yy, c]:
                    keep &= ~(0x80 >> r) & 0xFF
                    if ink[yy, c]: k |= 0x80 >> r
            data += bytes([keep, k])
        out.append((0x40 + b, x, w, bytes(data)))
    return out


def tables():
    """Every table and sprite the native code reads, as name -> bytes."""
    t = {}
    KW, KT, KD, KO = P.slot_tables()
    t.update(KW=KW, KT=KT, KD=KD, KO=KO, TRIG=P.TRIG)
    t["BXL"], t["BXH"], t["BYL"], t["BYH"] = P.centre_tables(KO)
    for n, s in enumerate(P.stream()): t[f"S{n}"] = s
    t["THR"] = bytes(e[1] & 0xFF for e in N.EXTRA)
    t["SXT"] = bytes(e[0] & 0xFF for e in N.EXTRA)
    gc, gl, gh = bytearray(NFR), bytearray(NFR), bytearray(NFR)
    for n in range(NFR):
        lane = N.GIFT[(n // 4 + 2) % len(N.GIFT)] if n % 4 == 3 else 0
        if lane:
            v = (N.LANEPX[lane] - N.CATCH + 1) & 0xFFFF
            gc[n], gl[n], gh[n] = 1, v & 0xFF, v >> 8
    t.update(GCF=bytes(gc), GLL=bytes(gl), GLH=bytes(gh))
    # the presents: per frame a record (count, then x, n, band, data lo, data hi per patch)
    spr, recs = {}, {}
    for n in range(NFR):
        pl = []
        for x, y, s in N.gifts_drawn(n):
            for bh, px, w, data in patches(*N.GSPR[s], x, y):
                key = f"G{len(spr)}" if data not in spr else spr[data]
                spr.setdefault(data, key); pl.append((px, w, bh, spr[data]))
        recs[n] = pl
    for data, key in spr.items(): t[key] = data
    t["_GREC"] = recs
    # Santa's four views, in the trench and on the title page: per view per band a patch
    for name, y in (("SV", N.SANTA_BOT - N.SP.INK.shape[0] + 1), ("TV", TSY)):
        for v, (ink, sol) in enumerate(N.SP.SPIN):
            for k, (bh, _, w, d) in enumerate(patches(ink, sol, 0, y)):
                t[f"{name}{4 * v + k}"] = d; t[f"_{name}B"] = bh - k
    t["SPF4"] = bytes(4 * ((sp + 3) // 2 % 4 if sp else 0) for sp in range(N.SPINT + 1))
    # the HUD's cells
    for c, ch in enumerate(HUD_CHARS):
        ink = N.hud_text(" " + ch, 8)[:, 4:8]; sol = np.zeros_like(ink, bool); sol[:7] = True
        t[f"C{c}"] = patches(ink, sol, 0, 0)[0][3]
    ci = HUD_CHARS.index
    secs = [-(-v // N.TPS) for v in range(N.TIME + 1)]
    t["STN"] = bytes(ci(f"{v:3d}"[1]) for v in secs); t["SUN"] = bytes(ci(f"{v:3d}"[2]) for v in secs)
    t["GTN"] = bytes(ci(f"{v:2d}"[0]) for v in range(100)); t["GUN"] = bytes(ci(f"{v:2d}"[1]) for v in range(100))
    t["NTN"] = bytes(ci(f"{N.need(r):2d}"[0]) for r in range(10)); t["NUN"] = bytes(ci(f"{N.need(r):2d}"[1]) for r in range(10))
    for name, st in (("BXR", READY), ("BXO", OVER)):
        t[name] = b"".join(d for _, _, _, d in patches(*N.BOXES[st], N.BOXX, N.BOXY))
    # the title page: the white page comes from the fill; these patches put the black on it
    trecs = {}
    sc = np.zeros((H, N.W), np.uint8); N.small_text(sc, "HI SCORE    ", 56)
    for d in range(11):
        g = np.zeros((5, 3), np.uint8) if d == 10 else N.glyph(str(d)).astype(np.uint8)
        gi = np.zeros((8, 3), np.uint8); gi[:5] = g
        t[f"TD{d}"] = patches(gi, gi.astype(bool), 0, 56)[0][3]
    for name, img in (("T0", title_static(False)), ("T1", title_static(True) ^ title_static(False)), ("T2", sc)):
        pl = []
        for b in range(8):
            cols = np.nonzero(img[8 * b:8 * b + 8].any(axis=0))[0]
            if len(cols) == 0: continue
            x0, x1 = int(cols[0]), int(cols[-1]) + 1
            key = f"{name}B{b}"
            sol = np.ones((H, x1 - x0), bool) if name == "T0" else img[:, x0:x1].astype(bool)
            t[key] = patches(img[:, x0:x1], sol, x0, 0)[b][3]
            pl.append((x0, x1 - x0, 0x40 + b, key))
        trecs[name] = pl
    t["_TREC"] = trecs
    t["PXL"] = bytes(v & 0xFF for v in N.PX0); t["PXH"] = bytes((v >> 8) & 0xFF for v in N.PX0)
    t["HX"] = bytes(4 * j if j < 6 else N.HUD_R[1] + 4 * (j - 6) for j in range(11))
    t["FX"] = bytes(x for x, _, _ in N.FLAKES); t["FY"] = bytes(y for _, y, _ in N.FLAKES)
    t["FW"] = bytes(3 * i & 15 for i in range(len(N.FLAKES))); t["WOB"] = bytes(w & 0xFF for w in N.WOB)
    assert [v for _, _, v in N.FLAKES] == [1] * 8 + [2] * 8
    return t


H = N.H


def title_static(blink):
    """The title page without Santa: the name, the snow's shadow line, PRESS EXE when blink."""
    img = np.zeros((H, N.W), np.uint8)
    N.big_text(img, "SANTA'S", 2); N.big_text(img, "SKIDOO RUN", 14); img[50, 34:62] = 1
    if blink: N.small_text(img, "PRESS EXE", 56)
    return img


# ---------------------------------------------------------------- native code
ADDR = {}


def tab(a, dst, name, off0):
    """bank-1 dst = name[bank-0 off0] (IY)."""
    a.ldw(1, ADDR[name]); a.ld_ro(dst, off0, ireg=1)


def emit(a, scripted, stop_after):
    T = 0x57
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ldm_fill(0x70, 0x77, 0)                                   # clear the frame buffer
    a.ldw(2, FL.FB + 7); a.ld(0x46, 8)
    a.label("t_clb"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("t_clr"); a.stm(0x70, 0x73, ireg=2); a.stm(0x74, 0x77, ireg=2)
    a.sb(0x47, 1); a.jmp("t_clr", cc="NZ")
    a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp("t_clb", cc="NZ")
    a.cal("reset"); a.ldw(2, VAR - 1); a.stm(0x48, 0x4F, ireg=2); a.stm(0x40, 0x43, ireg=2)
    a.ldm_fill(0x50, 0x56, 0); a.ldw(2, VAR + V_TOT - 1); a.stm(0x50, 0x56, ireg=2)   # no score, no game, no best yet
    if scripted:
        a.ldw(2, VAR + V_RUN - 1); a.ld(0x50, 0); a.ld(0x51, ADDR["KEYS"] & 0xFF); a.ld(0x52, ADDR["KEYS"] >> 8)
        a.ld(0x53, stop_after & 0xFF); a.ld(0x54, stop_after >> 8); a.stm(0x50, 0x54, ireg=2)
    a.label("loop")
    a.label("A")
    emit_keys(a, scripted)
    emit_tick(a)
    emit_frame(a)
    a.label("B")
    if scripted:
        a.ldw(1, VAR + V_CNT); a.ldm(0x50, 0x51, ireg=1)
        a.sb(0x50, 1); a.jmp("go", cc="C", neg=True); a.sb(0x51, 1)
        a.label("go"); a.ldw(2, VAR + V_CNT - 1); a.stm(0x50, 0x51, ireg=2)
        a.movrr0(0x10, 0x51); a.movrr(T, 0x10); a.movrr0(0x10, 0x50); a.orrr(T, 0x10); a.jmp("loop", cc="NZ")
        a.label("halt"); a.jmp("halt")
    a.jmp("loop")
    emit_reset(a)
    emit_patch(a)
    emit_muldiv(a)


def emit_reset(a):
    """reset and new_round of nmodel.Game, on the registers emit_tick keeps the state in."""
    a.label("reset")
    a.ld(0x48, 0); a.ld(0x41, 1); a.cal("newround"); a.ld(0x40, TITLE); a.rtn()
    a.label("newround")
    a.ld(0x40, READY); a.ld(0x4B, 0); a.ld(0x4C, 0)
    a.movrr0(0x10, 0x48); tab(a, 0x49, "PXL", 0x10); tab(a, 0x4A, "PXH", 0x10)   # Santa mid-screen
    a.ld(0x4D, N.SP0); a.ld(0x4E, 0); a.ld(0x4F, 0); a.ld(0x42, 0); a.ld(0x43, N.TIME)
    a.rtn()


def emit_keys(a, scripted):
    """VAR+V_KEYS <- the keys held this tick (K_L, K_R, K_EXE)."""
    T = 0x57
    if scripted:                                    # runs of (count, keys) from ROM
        a.ldw(1, VAR + V_RUN); a.ldm(0x50, 0x52, ireg=1)            # count left, pointer
        a.an(0x50, 0xFF); a.jmp("k_have", cc="NZ")
        a.movrr0(0x38, 0x51); a.movrr0(0x10, 0x52); a.movrr(0x78, 0x10)
        a.ldm(0x50, 0x51, ireg=0)                                   # count, keys
        a.movrr0(0x10, 0x51); a.ldw(2, VAR + V_KEYS - 1); a.movrr(0x53, 0x10); a.st_inc(0x53, 2)
        a.movrr(0x51, 0x38); a.movrr0(0x10, 0x78); a.movrr(0x52, 0x10)
        a.label("k_have")
        a.sb(0x50, 1); a.ldw(2, VAR + V_RUN - 1); a.stm(0x50, 0x52, ireg=2)
        return
    a.pst("KO", 0x44); a.gst_ki(0x50); a.an(0x50, 0x78); a.rod(0x50); a.rod(0x50); a.rod(0x50)   # L R (U D unused)
    a.pst("KO", 0x42); a.gst_ki(T)
    a.movrr0(0x10, T); a.movrr(0x51, 0x10); a.an(0x51, 0x08); a.jmp("k3", cc="NZ", neg=True); FL.or1(a, 0x50, K_EXE)
    a.label("k3"); a.ldw(2, VAR + V_KEYS - 1); a.st_inc(0x50, 2)


def emit_tick(a):
    """One tick of nmodel.Game.tick. Bank 1: $48 n, $49:$4A px, $4B:$4C vx, $4D sp, $4E q, $4F spin,
    $40 state, $41 round, $42 got, $43 ticks left; $50 the keys."""
    T = 0x57
    LIM = N.LIM
    a.ldw(1, VAR); a.ldm(0x48, 0x4F, ireg=1); a.ldm(0x40, 0x43, ireg=1); a.ldm(0x50, 0x50, ireg=1)
    def on_exe(lab):                                            # jump to lab unless EXE
        a.movrr0(0x11, 0x50); a.movrr(0x58, 0x11); a.an(0x58, K_EXE); a.jmp(lab, cc="NZ", neg=True)
    a.movrr0(0x11, 0x40); a.movrr(T, 0x11)                      # T = state - v, v = TITLE, OVER, READY in turn
    a.sb(T, TITLE); a.jmp("tk_s1", cc="NZ")
    a.sb(0x4F, 0xFF); on_exe("tk_st"); a.cal("newround")
    a.ldm_fill(0x51, 0x53, 0); a.ldw(2, VAR + V_TOT - 1); a.stm(0x51, 0x53, ireg=2)
    a.jmp("tk_st")
    a.label("tk_s1"); a.sb(T, (OVER - TITLE) & 0xFF); a.jmp("tk_s2", cc="NZ")
    on_exe("tk_st"); a.cal("reset"); a.jmp("tk_st")
    a.label("tk_s2"); a.sb(T, (READY - OVER) & 0xFF); a.jmp("tk_play", cc="NZ")
    on_exe("tk_st"); a.ld(0x40, RUN); a.jmp("tk_st")
    a.label("tk_play")
    a.an(0x4F, 0xFF); a.jmp("tk_ctl", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("tk_damp")
    a.label("tk_ctl")
    a.movrr0(0x11, 0x50)
    a.movrr0(0x12, 0x4D); a.movrr(T, 0x12); a.sb(T, N.SP0); a.jmp("tk_nd", cc="C", neg=True); a.sb(0x4D, 0xFF)
    a.label("tk_nd")
    # vx += (throw * sp) >> 2
    a.movrr0(0x10, 0x48)                                        # n (bank 0)
    tab(a, 0x51, "THR", 0x10)                                   # the throw, sign-extended into bank-0 $03:$04
    a.movrr0(0x03, 0x51); a.ld0(0x04, 0); a.an(0x51, 0x80); a.jmp("tk_tp", cc="NZ", neg=True); a.ld0(0x04, 0xFF)
    a.label("tk_tp")
    a.ld(0x53, 0); a.ld(0x54, 0); a.movrr0(0x12, 0x4D); a.movrr(0x55, 0x12)
    a.an(0x55, 0xFF); a.jmp("tk_m0", cc="NZ", neg=True)
    a.label("tk_ml"); a.addm(0x53, 0x03, 2); a.sb(0x55, 1); a.jmp("tk_ml", cc="NZ")
    a.label("tk_m0")
    a.movrr0(0x04, 0x54); a.movrr(T, 0x04); a.an(T, 0x80)
    for _ in range(2): a.pstfl(T); a.rod(0x54); a.rod(0x53)
    a.movrr0(0x03, 0x53); a.movrr0(0x04, 0x54); a.addm(0x4B, 0x03, 2)
    a.ld0(0x03, N.ACC); a.ld0(0x04, 0)
    a.movrr(T, 0x11); a.an(T, K_R); a.jmp("tk_nr", cc="NZ", neg=True); a.addm(0x4B, 0x03, 2)
    a.label("tk_nr"); a.movrr(T, 0x11); a.an(T, K_L); a.jmp("tk_damp", cc="NZ", neg=True); a.subm(0x4B, 0x03, 2)
    a.label("tk_damp")
    # vx -= vx >> 3 (arithmetic)
    a.movrr0(0x03, 0x4B); a.movrr0(0x04, 0x4C); a.movrr(0x53, 0x03); a.movrr(0x54, 0x04)
    a.movrr(T, 0x04); a.an(T, 0x80)
    for _ in range(3): a.pstfl(T); a.rod(0x54); a.rod(0x53)
    a.movrr0(0x03, 0x53); a.movrr0(0x04, 0x54); a.subm(0x4B, 0x03, 2)
    # px += vx
    a.movrr0(0x01, 0x4B); a.movrr0(0x02, 0x4C); a.addm(0x49, 0x01, 2)
    # the walls: px - (LIM + 1) >= 0, or px + LIM < 0: stop dead and spin
    def px_to_51():
        a.movrr0(0x01, 0x49); a.movrr0(0x02, 0x4A); a.movrr(0x51, 0x01); a.movrr(0x52, 0x02)
    px_to_51(); a.ld0(0x01, (LIM + 1) & 0xFF); a.ld0(0x02, (LIM + 1) >> 8); a.subm(0x51, 0x01, 2)
    a.an(0x52, 0x80); a.jmp("tk_wl", cc="NZ")
    a.ld(0x49, LIM & 0xFF); a.ld(0x4A, LIM >> 8); a.jmp("tk_bo")
    a.label("tk_wl")
    px_to_51(); a.ld0(0x01, LIM & 0xFF); a.ld0(0x02, LIM >> 8); a.addm(0x51, 0x01, 2)
    a.an(0x52, 0x80); a.jmp("tk_adv", cc="NZ", neg=True)
    a.ld(0x49, -LIM & 0xFF); a.ld(0x4A, (-LIM >> 8) & 0xFF)
    a.label("tk_bo")
    a.ld(0x4B, 0); a.ld(0x4C, 0); a.ld(0x4D, 0); a.ld(0x4F, N.SPINT)
    # q += sp; a frame per 4, a present reaching Santa on the 4th of a ring step
    a.label("tk_adv")
    a.movrr0(0x12, 0x4D); a.addrr(0x4E, 0x12)
    a.label("tk_al")
    a.sb(0x4E, 4); a.jmp("tk_ad", cc="C", neg=True); a.sb(0x4E, 0xFC); a.jmp("tk_time")
    a.label("tk_ad")
    a.movrr0(0x10, 0x48)
    tab(a, T, "GCF", 0x10); a.an(T, 0xFF); a.jmp("tk_next", cc="NZ", neg=True)
    px_to_51()
    tab(a, T, "GLL", 0x10); a.movrr0(0x01, T); tab(a, T, "GLH", 0x10); a.movrr0(0x02, T)
    a.subm(0x51, 0x01, 2)
    a.ld0(0x01, (2 * N.CATCH - 1) & 0xFF); a.ld0(0x02, (2 * N.CATCH - 1) >> 8); a.tsbm(0x51, 0x01, 2)
    a.jmp("tk_next", cc="C", neg=True)
    a.sb(0x42, 0xFF)
    a.ldw(1, VAR + V_TOT); a.ldm(0x51, 0x53, ireg=1)            # the score += 1, three digits, held at 999
    for k, d in enumerate((0x51, 0x52, 0x53)):
        a.movrr0(0x11, d); a.movrr(T, 0x11); a.sb(T, 9); a.jmp(f"tk_d{k}", cc="NZ"); a.ld(d, 0)
    a.ld(0x51, 9); a.ld(0x52, 9); a.ld(0x53, 9); a.jmp("tk_dst")
    for k, d in enumerate((0x51, 0x52, 0x53)):
        a.label(f"tk_d{k}"); a.sb(d, 0xFF); a.jmp("tk_dst")
    a.label("tk_dst"); a.ldw(2, VAR + V_TOT - 1); a.stm(0x51, 0x53, ireg=2)
    a.label("tk_next")
    a.sb(0x48, 0xFF); a.movrr0(0x10, 0x48); a.movrr(T, 0x10); a.sb(T, NFR); a.jmp("tk_al", cc="NZ"); a.ld(0x48, 0)
    a.jmp("tk_al")
    # the clock; the round won, or the time up
    a.label("tk_time")
    a.sb(0x43, 1)
    a.movrr0(0x11, 0x41); a.movrr(T, 0x11); a.sb(T, (-9) & 0xFF)             # need = 9 + round
    a.movrr0(0x11, T); a.movrr0(0x12, 0x42); a.movrr(T, 0x12); a.subrr(T, 0x11)
    a.jmp("tk_lost", cc="C")
    a.movrr0(0x11, 0x41); a.movrr(T, 0x11); a.sb(T, 9); a.jmp("tk_r9", cc="NZ", neg=True); a.sb(0x41, 0xFF)
    a.label("tk_r9"); a.cal("newround"); a.jmp("tk_st")
    a.label("tk_lost")
    a.an(0x43, 0xFF); a.jmp("tk_st", cc="NZ"); a.ld(0x40, OVER)
    a.ldw(1, VAR + V_TOT); a.ldm(0x50, 0x56, ireg=1)            # $50-$52 score, $53 played, $54-$56 best
    a.ld(0x53, 1)
    for k in range(3): a.movrr0(0x04 + k, 0x50 + k)
    a.tsbm(0x54, 0x04, 3); a.jmp("tk_nb", cc="C", neg=True)     # digit by digit, units first: best < score?
    for k in range(3): a.movrr(0x54 + k, 0x04 + k)
    a.label("tk_nb"); a.ldw(2, VAR + V_TOT - 1); a.stm(0x50, 0x56, ireg=2)
    a.label("tk_st")
    a.ldw(2, VAR - 1); a.stm(0x48, 0x4F, ireg=2); a.stm(0x40, 0x43, ireg=2)


def emit_frame(a):
    """Frame n: the trench player's rings and edges, then the overlays, then its fill."""
    KWA, KTA, KDA, KOA, TRIGA = ADDR["KW"], ADDR["KT"], ADDR["KD"], ADDR["KO"], ADDR["TRIG"]
    a.ldw(1, VAR + V_STATE); a.ldm(0x44, 0x44, ireg=1); a.sb(0x44, TITLE); a.jmp("f_game", cc="NZ")
    a.ld(0x44, 0xFF)                                            # a white page: flag column 0 of every row
    a.ldw(2, FL.FB + 8 - 1); a.ld(0x45, 8)
    a.label("f_wh"); a.stm(0x44, 0x44, ireg=2); a.adw(2, 255); a.sb(0x45, 1); a.jmp("f_wh", cc="NZ")
    emit_title(a); a.jmp("t_fill")
    a.label("f_game")
    a.ldw(1, VAR + V_N); a.ldm(0x44, 0x44, ireg=1); a.movrr0(0x10, 0x44)
    a.ldw(1, ADDR["FTL"]); a.ld_ro(0x44, 0x10, ireg=1); a.ldw(1, ADDR["FTH"]); a.ld_ro(0x45, 0x10, ireg=1)
    a.movrr0(0x38, 0x44); a.movrr0(0x1E, 0x45); a.movrr(0x78, 0x1E)
    a.ldm(0x44, 0x45, ireg=0)
    a.movrr0(0x30, 0x44); a.movrr0(0x32, 0x45)
    a.ldw(2, PT0 - 1); a.ld0(0x31, NRING)
    a.label("t_ring")
    a.movrr(0x57, 0x31); a.sb(0x57, NRING - SPLIT); a.jmp("t_rgo", cc="NZ"); a.ldw(2, PT1 - 1)
    a.label("t_rgo")
    a.ldm(0x40, 0x42, ireg=0)
    a.movrr0(0x14, 0x40)
    a.ldw(1, TRIGA); a.ld_ro(0x43, 0x14, ireg=1)
    a.ldw(1, TRIGA + 64); a.ld_ro(0x44, 0x14, ireg=1)
    for r, base in ((0x45, KWA), (0x46, KTA), (0x47, KDA), (0x48, KOA)):
        a.ldw(1, base); a.ld_ro(r, 0x30, ireg=1)

    def horner(m, tag):
        a.ldm_fill(0x60, 0x67, 0)
        for b in range(6, -1, -1):
            st, nx = f"{tag}s{b}", f"{tag}n{b}"
            a.bit_i(m, 1 << b); a.jmp(st, cc="NZ", neg=True)
            a.roum(0x60, 0x67); a.jmp(nx)
            a.label(st); a.roum(0x60, 0x67); a.addm(0x60, 0x00, 8)
            a.label(nx)
    AX, AY, TC, TS, DC, DS, BX, BY = 0x18, 0x1A, 0x0A, 0x08, 0x22, 0x20, 0x28, 0x2A
    a.xr(0x41, 0x80); a.xr(0x42, 0x80)
    for k in range(8): a.ld0(k, 0)
    a.movrr0(0x00, 0x41); a.movrr0(0x02, 0x42)
    horner(0x48, "t_ho")
    a.didm(0x61, 0x60); a.didm(0x63, 0x62)
    a.ldw(1, ADDR["BXL"]); a.ld_ro(0x68, 0x30, ireg=1); a.ldw(1, ADDR["BXH"]); a.ld_ro(0x69, 0x30, ireg=1)
    a.movrr0(BX, 0x68); a.movrr0(BX + 1, 0x69); a.addm(0x60, BX, 2); a.movrr0(BX, 0x60); a.movrr0(BX + 1, 0x61)
    a.ldw(1, ADDR["BYL"]); a.ld_ro(0x6A, 0x30, ireg=1); a.ldw(1, ADDR["BYH"]); a.ld_ro(0x6B, 0x30, ireg=1)
    a.movrr0(BY, 0x62); a.movrr0(BY + 1, 0x63); a.subm(0x6A, BY, 2); a.movrr0(BY, 0x6A); a.movrr0(BY + 1, 0x6B)
    for k in range(8): a.ld0(k, 0)
    a.movrr0(0x00, 0x45); a.movrr0(0x02, 0x46); a.movrr0(0x04, 0x47)
    for v, dsts, tag in ((0x44, (AX, TC, DC), "t_hc"), (0x43, (AY, TS, DS), "t_hs")):
        a.ld(0x4F, 0); a.bit_i(v, 0x80); a.jmp(f"{tag}p", cc="NZ"); a.cmp(v); a.ld(0x4F, 1)
        a.label(f"{tag}p")
        horner(v, tag)
        for _ in range(3): a.roum(0x60, 0x67)
        for j, d in enumerate(dsts):
            a.movrr0(0x14, 0x61 + 2 * j); a.movrr(0x6C, 0x14); a.ld(0x6D, 0)
            a.an(0x4F, 1); a.jmp(f"{tag}q{j}", cc="NZ", neg=True); a.cmpm(0x6C, 0x6D)
            a.label(f"{tag}q{j}"); a.movrr0(d, 0x6C); a.movrr0(d + 1, 0x6D)
    for (sx, tb) in P.CORN:
        for k, r in enumerate((BX, BX + 1, BY, BY + 1)): a.movrr(0x60 + k, r)
        (a.addm if sx > 0 else a.subm)(0x60, AX, 2)
        (a.subm if tb > 0 else a.addm)(0x60, TS if tb > 0 else DS, 2)
        (a.subm if sx > 0 else a.addm)(0x62, AY, 2)
        (a.subm if tb > 0 else a.addm)(0x62, TC if tb > 0 else DC, 2)
        a.stm(0x60, 0x63, ireg=2)
    a.ad(0x30, 1); a.movrr(0x57, 0x31); a.sb(0x57, 1); a.movrr0(0x31, 0x57); a.jmp("t_ring", cc="NZ")
    a.movrr(0x57, 0x32); a.an(0x57, 1); a.jmp("t_ep1", cc="NZ")
    for par in (0, 1):
        if par: a.label("t_ep1")
        for oa, ob in P.EL[par]:
            a.ldw(2, pt(oa)); a.ldm(0x18, 0x1B, ireg=2, bank1=False)
            a.ldw(2, pt(ob)); a.ldm(0x1C, 0x1F, ireg=2, bank1=False)
            a.cal("t_draw")
        a.jmp("t_ep2")
    a.label("t_draw")
    a.movrr(0x57, 0x19); a.orrr(0x57, 0x1B); a.orrr(0x57, 0x1D); a.orrr(0x57, 0x1F); a.jmp("t_slow", cc="NZ")
    for r, lim in ((0x1A, 65), (0x1E, 65), (0x18, 96), (0x1C, 96)):
        a.movrr(0x57, r); a.sb(0x57, lim); a.jmp("t_slow", cc="C", neg=True)
    a.movrr(0x50, 0x1E); a.subrr(0x50, 0x1A); a.jmp("t_ret", cc="NZ", neg=True)
    a.jmp("t_bup", cc="C")
    a.movrr(0x51, 0x1C); a.subrr(0x51, 0x18)
    a.movrr(0x57, 0x18); a.movrr0(0x38, 0x57); a.ad(0x38, 8)
    a.movrr(0x57, 0x1A); a.movrr0(0x16, 0x57); a.jmp("t_eg")
    a.label("t_bup"); a.cmp(0x50)
    a.movrr(0x51, 0x18); a.subrr(0x51, 0x1C)
    a.movrr(0x57, 0x1C); a.movrr0(0x38, 0x57); a.ad(0x38, 9)
    a.movrr(0x57, 0x1E); a.movrr0(0x16, 0x57)
    a.label("t_eg")
    a.movrr0(0x12, 0x50); a.movrr(0x54, 0x12)
    a.ldw(2, FL.ROWHI); a.ld_ro(0x78, 0x16, ireg=2)
    a.bit_i(0x51, 0x80); a.jmp("t_rp", cc="NZ"); a.cmp(0x51)
    for k in ("fm", "fp"):
        if k == "fp": a.label("t_rp")
        a.movrr0(0x13, 0x51); a.movrr(0x51, 0x12); a.sb(0x51, 1); P.enter(a, k)
    a.label("t_slow")
    P.emit_clamp(a)
    a.label("t_ret"); a.rtn()
    a.label("t_ep2")
    emit_overlays(a)
    # fill and show
    a.label("t_fill")
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(0, FL.FB + 8); a.ldw(2, FL.FB + 7)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"t_lfx{half}"); a.ld0(0x38, 8); a.ld0(0x3A, 7); a.ld(0x47, 12); a.ld0(0x30, 0xFF)
        a.label(f"t_lfy{half}")
        a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
        for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
        a.movrr0(0x30, 0x4F); a.swpm(0x48, 0x08, 8)
        a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"t_lfy{half}", cc="NZ")
        a.sb(0x78, -1 & 0xFF); a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp(f"t_lfx{half}", cc="NZ")


def recs(a, lo, hi):
    """I0 = the record at bank-1 lo, hi; then patch each of its (x, n, band, data) entries."""
    a.movrr0(0x38, lo); a.movrr0(0x11, hi); a.movrr(0x78, 0x11); a.cal("o_recs")


def emit_title(a):
    """The title page: the name and the shadow, PRESS EXE every other 4 ticks, Santa turning."""
    T = 0x57
    a.ld(0x44, ADDR["TR0"] & 0xFF); a.ld(0x45, ADDR["TR0"] >> 8); recs(a, 0x44, 0x45)
    a.ldw(1, VAR + V_SPIN); a.ldm(0x46, 0x46, ireg=1)
    a.movrr0(0x11, 0x46); a.movrr(T, 0x11); a.an(T, 4); a.jmp("ti_sc", cc="NZ", neg=True)
    a.ld(0x44, ADDR["TR1"] & 0xFF); a.ld(0x45, ADDR["TR1"] >> 8); recs(a, 0x44, 0x45); a.jmp("ti_nb")
    a.label("ti_sc")                                            # SCORE and its digits, leading zeros blank
    a.ldw(1, VAR + V_PLAYED); a.ldm(0x43, 0x43, ireg=1); a.ldm(0x40, 0x42, ireg=1)
    a.an(0x43, 0xFF); a.jmp("ti_nb", cc="NZ", neg=True)
    a.an(0x42, 0xFF); a.jmp("ti_z", cc="NZ"); a.ld(0x42, 10)
    a.an(0x41, 0xFF); a.jmp("ti_z", cc="NZ"); a.ld(0x41, 10)
    a.label("ti_z")
    a.ldw(2, HUDB - 1); a.stm(0x40, 0x42, ireg=2)
    a.ld(0x44, ADDR["TR2"] & 0xFF); a.ld(0x45, ADDR["TR2"] >> 8); recs(a, 0x44, 0x45)
    a.ld(0x4C, 2); a.ld(0x4D, SCX)                              # hundreds, tens, units
    a.label("ti_dl")
    a.movrr0(0x10, 0x4C); a.ldw(1, HUDB); a.ld_ro(0x40, 0x10, ireg=1); a.movrr0(0x10, 0x40)
    tab(a, 0x44, "TDL", 0x10); tab(a, 0x45, "TDH", 0x10)
    a.movrr0(0x39, 0x44); a.movrr0(0x11, 0x45); a.movrr(0x79, 0x11)
    a.movrr0(0x18, 0x4D); a.ld0(0x19, 3); a.ld0(0x1A, 0x47); a.cal("patch")
    a.sb(0x4D, 0xFC); a.sb(0x4C, 1); a.jmp("ti_dl", cc="C", neg=True)
    a.label("ti_nb")
    emit_snow(a)
    a.ldw(1, VAR + V_SPIN); a.ldm(0x46, 0x46, ireg=1)
    a.movrr0(0x11, 0x46); a.addrr(0x46, 0x11); a.an(0x46, 0x0C)  # 4 view, view = spin >> 1 & 3
    santa(a, "TV", TSX, TABS["_TVB"])


SNB = 0x41B0                          # a snowflake's patch: (keep, ink)
HUDB = 0x41B4                         # the HUD's 11 character cells
SCX = (N.W - 47) // 2 + 4 * 9         # the high score's digits on the title page (HI SCORE nnn)


def emit_snow(a):
    """nmodel.snow: per flake y = (y0 + spin v) & 63, x = x0 + WOB[(spin + 3i) & 15], a 1-column patch.
    Flakes 0-7 fall a row a tick, 8-15 two. Bank 1: $46 spin, $47 the flake, $48-$4B scratch."""
    T = 0x57
    a.ldw(1, VAR + V_SPIN); a.ldm(0x46, 0x46, ireg=1); a.ld(0x47, 0)
    a.label("sn_l")
    a.movrr0(0x10, 0x47)
    tab(a, 0x48, "FY", 0x10); a.movrr0(0x11, 0x46); a.addrr(0x48, 0x11)        # y0 + spin
    a.movrr(T, 0x10); a.sb(T, 8); a.jmp("sn_v1", cc="C")
    a.addrr(0x48, 0x11)                                                        # + spin again
    a.label("sn_v1"); a.an(0x48, 63)
    tab(a, 0x49, "FW", 0x10); a.addrr(0x49, 0x11); a.an(0x49, 15)              # (spin + 3i) & 15
    a.movrr0(0x12, 0x49); tab(a, 0x49, "WOB", 0x12)
    tab(a, 0x4A, "FX", 0x10); a.movrr0(0x12, 0x49); a.addrr(0x4A, 0x12)       # x
    a.movrr0(0x12, 0x48)
    a.ldw(1, FL.ROWHI); a.ld_ro(0x4B, 0x12, ireg=1)                            # the band
    a.ldw(1, FL.ROWHI + 192); a.ld_ro(0x49, 0x12, ireg=1)                      # the bit
    a.movrr0(0x13, 0x49); a.movrr(0x48, 0x13); a.xr(0x48, 0xFF)               # keep = ~bit
    a.ldw(2, SNB - 1); a.stm(0x48, 0x49, ireg=2)
    a.ldw(1, SNB)
    a.movrr0(0x18, 0x4A); a.ld0(0x19, 1); a.movrr0(0x1A, 0x4B)
    a.cal("patch")
    a.sb(0x47, 0xFF); a.movrr0(0x10, 0x47); a.movrr(T, 0x10); a.sb(T, len(N.FLAKES)); a.jmp("sn_l", cc="NZ")


def santa(a, name, x, band0, xreg=None):
    """Santa's view 4v (bank-1 $46) as 4 band patches at column x (or bank-0 xreg)."""
    T = 0x57
    for k in range(4):
        a.movrr0(0x10, 0x46); a.sb(0x46, 0xFF)
        tab(a, 0x44, name + "L", 0x10); tab(a, 0x45, name + "H", 0x10)
        a.movrr0(0x39, 0x44); a.movrr0(0x11, 0x45); a.movrr(0x79, 0x11)
        if xreg is None: a.ld0(0x18, x & 0xFF)
        else: a.movrr(T, xreg); a.movrr0(0x18, T)
        a.ld0(0x19, N.SP.W); a.ld0(0x1A, band0 + k)
        a.cal("patch")


def emit_overlays(a):
    """The presents, Santa, the HUD, the box, as patches (emit_patch)."""
    T = 0x57
    a.ldw(1, VAR + V_N); a.ldm(0x44, 0x44, ireg=1); a.movrr0(0x10, 0x44)
    tab(a, 0x44, "GTL", 0x10); tab(a, 0x45, "GTH", 0x10); recs(a, 0x44, 0x45)
    # Santa: x = SXT[n] + (px >> 4) - W/2, the view from the spin
    a.ldw(1, VAR); a.ldm(0x48, 0x4F, ireg=1)
    a.movrr0(0x10, 0x48)
    a.movrr0(0x01, 0x49); a.movrr0(0x02, 0x4A); a.movrr(0x51, 0x01); a.movrr(0x52, 0x02)
    a.didm(0x52, 0x51)
    tab(a, T, "SXT", 0x10); a.movrr0(0x11, T); a.addrr(0x51, 0x11); a.sb(0x51, N.SP.W // 2)
    a.movrr0(0x08, 0x51)                                        # bank-0 $08: Santa's left column
    a.movrr0(0x10, 0x4F); tab(a, 0x46, "SPF4", 0x10)
    santa(a, "SV", 0, TABS["_SVB"], xreg=0x08)
    # the HUD: R, round, blank, seconds (2), blank | got (2), /, need (2)
    a.ldw(1, VAR + V_ROUND); a.ldm(0x50, 0x52, ireg=1)         # round, got, t
    a.ld(0x40, HUD_CHARS.index("R")); a.movrr0(0x11, 0x50); a.movrr(0x41, 0x11); a.ld(0x42, 10)
    a.movrr0(0x10, 0x52); tab(a, 0x43, "STN", 0x10); tab(a, 0x44, "SUN", 0x10); a.ld(0x45, 10)
    a.movrr0(0x10, 0x51); tab(a, 0x46, "GTN", 0x10); tab(a, 0x47, "GUN", 0x10); a.ld(0x48, HUD_CHARS.index("/"))
    a.movrr0(0x10, 0x50); tab(a, 0x49, "NTN", 0x10); tab(a, 0x4A, "NUN", 0x10)
    a.ldw(2, HUDB - 1); a.stm(0x40, 0x47, ireg=2); a.stm(0x48, 0x4A, ireg=2)
    a.ld(0x4C, 0)
    a.label("o_hl")
    a.movrr0(0x10, 0x4C)
    a.ldw(1, HUDB); a.ld_ro(0x4D, 0x10, ireg=1); tab(a, 0x4E, "HX", 0x10); a.movrr0(0x18, 0x4E)
    a.movrr0(0x10, 0x4D); tab(a, 0x48, "CL", 0x10); tab(a, 0x49, "CH", 0x10)
    a.movrr0(0x39, 0x48); a.movrr0(0x11, 0x49); a.movrr(0x79, 0x11)
    a.ld0(0x19, 4); a.ld0(0x1A, 0x40); a.cal("patch")
    a.sb(0x4C, 0xFF); a.movrr0(0x10, 0x4C); a.movrr(0x57, 0x10); a.sb(0x57, 11); a.jmp("o_hl", cc="NZ")
    # the box: GET READY or TIME UP
    w = N.BOXW
    a.ldw(1, VAR + V_STATE); a.ldm(0x44, 0x44, ireg=1)
    for st, name in ((READY, "BXR"), (OVER, "BXO")):
        a.movrr0(0x11, 0x44); a.movrr(T, 0x11); a.sb(T, st); a.jmp(f"o_b{st}", cc="NZ")
        for k in range(2):
            a.ldw(1, ADDR[name] + 2 * w * k); a.ld0(0x18, N.BOXX); a.ld0(0x19, w); a.ld0(0x1A, 0x40 + N.BOXY // 8 + k)
            a.cal("patch")
        a.label(f"o_b{st}")
    a.jmp("o_end")
    a.label("o_recs")                                           # I0: count, then (x, n, band, lo, hi)
    a.ldm(0x40, 0x40, ireg=0)
    a.an(0x40, 0xFF); a.jmp("o_rd", cc="NZ", neg=True)
    a.label("o_g")
    a.ldm(0x41, 0x45, ireg=0)
    a.movrr0(0x18, 0x41); a.movrr0(0x19, 0x42); a.movrr0(0x1A, 0x43)
    a.movrr0(0x39, 0x44); a.movrr0(0x11, 0x45); a.movrr(0x79, 0x11)
    a.cal("patch")
    a.sb(0x40, 1); a.jmp("o_g", cc="NZ")
    a.label("o_rd"); a.rtn()
    a.label("o_end")


def emit_patch(a):
    """patch: write a sprite's band into the edge-flag buffer so the fill shows it.
    In: bank-0 $18 x (signed), $19 n columns, $1A band's high byte; IY the (keep, ink) pairs.
    Uses bank-0 $1B-$1F, bank-1 $57-$5B, IZ. Keeps I0, bank-1 $40-$4F."""
    T = 0x57
    a.label("patch")
    a.movrr(T, 0x18); a.an(T, 0x80); a.jmp("p_r", cc="NZ", neg=True)
    # off the left: skip -x columns of data
    a.movrr(0x58, 0x18); a.cmp(0x58)                            # $58 = -x
    a.movrr(T, 0x19); a.movrr0(0x1B, 0x58); a.subrr(T, 0x1B)    # n - (-x)
    a.jmp("p_ret", cc="C"); a.jmp("p_ret", cc="NZ", neg=True)
    a.movrr0(0x19, T)
    a.label("p_sk"); a.adw(1, 2); a.sb(0x58, 1); a.jmp("p_sk", cc="NZ")
    a.ld0(0x18, 0)
    a.label("p_r")
    a.movrr(T, 0x18); a.sb(T, 96); a.jmp("p_ret", cc="C", neg=True)   # x >= 96: nothing
    a.ld(0x5A, 1)                                               # 1: fix the column after
    a.movrr(T, 0x18); a.addrr(T, 0x19); a.sb(T, 96); a.jmp("p_n", cc="C")   # x + n <= 95: fine
    a.ld(T, 96); a.subrr(T, 0x18); a.movrr0(0x19, T); a.ld(0x5A, 0)        # n = 96 - x, nothing after
    a.label("p_n")
    a.ld0(0x3A, 8); a.movrr(0x7A, 0x1A)   # IZ = the band's column 0
    a.ld(0x58, 0xFF)                                            # RUN (bank 1): what the fill shows, before
    a.ld0(0x1F, 0xFF)                                           # PREV (bank 0): what is shown, after
    a.movrr(0x59, 0x18); a.an(0x59, 0xFF); a.jmp("p_s", cc="NZ", neg=True)
    a.label("p_pre"); a.ld_io(0x1B, 2, 0); a.xorrr(0x58, 0x1B); a.adw(2, 1); a.sb(0x59, 1); a.jmp("p_pre", cc="NZ")
    a.movrr0(0x1F, 0x58)
    a.label("p_s")
    a.movrr(0x59, 0x19)
    a.label("p_c")
    a.ldm(0x1C, 0x1D, ireg=1, bank1=False)                      # keep, ink
    a.ld_io(0x1B, 2, 0); a.xorrr(0x58, 0x1B)                    # RUN = the fill's byte here
    a.movrr0(0x1E, 0x58); a.movrr(0x5B, 0x1E)
    a.andrr(0x5B, 0x1C); a.orrr(0x5B, 0x1D)                     # shown = (run & keep) | ink
    a.movrr0(0x1E, 0x5B); a.xorrr(0x5B, 0x1F)                   # new flag byte = shown ^ prev
    a.movrr0(0x1B, 0x5B); a.st_io(0x1B, 2, 0)
    a.movrr(T, 0x1E); a.movrr0(0x1F, T)                         # prev = shown
    a.adw(2, 1); a.sb(0x59, 1); a.jmp("p_c", cc="NZ")
    a.an(0x5A, 0xFF); a.jmp("p_ret", cc="NZ", neg=True)
    a.ld_io(0x1B, 2, 0); a.movrr(0x5B, 0x1B)                    # after: flag ^ run ^ prev
    a.movrr0(0x1E, 0x58); a.xorrr(0x5B, 0x1E); a.xorrr(0x5B, 0x1F)
    a.movrr0(0x1B, 0x5B); a.st_io(0x1B, 2, 0)
    a.label("p_ret"); a.rtn()


def emit_muldiv(a):
    """The space engine's mu16 and dv32 (flight.py), used by the clamped edges."""
    a.label("mu16")
    a.ldm_fill(0x68, 0x6B, 0); a.ld(0x4D, 16)
    a.an(0x6D, 0xFF); a.jmp("mul6", cc="NZ")
    a.movrr0(0x14, 0x6C); a.movrr(0x6D, 0x14); a.ld(0x4D, 8)
    a.label("mul6")
    a.biu(0x68); a.rou(0x69); a.rou(0x6A); a.rou(0x6B); a.biu(0x6C); a.rou(0x6D)
    a.jmp("mun", cc="C", neg=True); a.addm(0x68, 0x10, 4)
    a.label("mun"); a.sb(0x4D, 1); a.jmp("mul6", cc="NZ"); a.rtn()
    a.label("dv32")
    a.ld(0x4D, 16)
    a.an(0x6B, 0xFF); a.jmp("dvl", cc="NZ")
    a.byum(0x68, 0x6B); a.tsbm(0x6A, 0x0A, 2); a.jmp("dv8", cc="C")
    a.bydm(0x6B, 0x68); a.jmp("dvl")
    a.label("dv8"); a.ld(0x4D, 8)
    a.label("dvl")
    a.biu(0x68); a.rou(0x69); a.rou(0x6A); a.rou(0x6B)
    a.tsbm(0x6A, 0x0A, 2); a.jmp("dvn", cc="C"); a.subm(0x6A, 0x0A, 2); FL.or1(a, 0x68, 1)
    a.label("dvn"); a.sb(0x4D, 1); a.jmp("dvl", cc="NZ"); a.rtn()


# ---------------------------------------------------------------- build
TABS = {}


def build(keys=None, stop_after=0, name="rom-santa"):
    if not TABS: TABS.update(tables())
    t = {k: v for k, v in TABS.items() if not k.startswith("_")}
    rows = bytes((FL.FB >> 8) + (y >> 3) for y in range(64)) + bytes(y & 7 for y in range(64)) + bytes(8 * (y & 7) for y in range(64))
    fixed = [(FL.ROWHI, rows + bytes(0x80 >> (y & 7) for y in range(64)))]
    t["FTL"] = bytes(NFR); t["FTH"] = bytes(NFR)
    PTRS = {"CL": [f"C{c}" for c in range(len(HUD_CHARS))], "SVL": [f"SV{k}" for k in range(16)],
            "TVL": [f"TV{k}" for k in range(16)], "TDL": [f"TD{d}" for d in range(11)]}
    for k, v in PTRS.items(): t[k] = bytes(len(v)); t[k[:-1] + "H"] = bytes(len(v))
    trecs = TABS["_TREC"]
    for k in ("T0", "T1", "T2"): t["TR" + k[1]] = bytes(1 + 5 * len(trecs[k]))
    t["GTL"] = bytes(NFR); t["GTH"] = bytes(NFR)
    recs = TABS["_GREC"]
    for n in range(NFR): t[f"R{n}"] = bytes(1 + 5 * len(recs[n]))
    if keys is not None:
        runs = []
        for k in keys:
            if runs and runs[-1][1] == k and runs[-1][0] < 255: runs[-1][0] += 1
            else: runs.append([1, k])
        t["KEYS"] = b"".join(bytes(r) for r in runs)
    t["JT"] = bytes(16 * len(P.KINDS))
    for k in t: ADDR.setdefault(k, 0)
    P.ADDR["JT"] = ADDR["JT"]
    size = None
    for it in range(6):
        a = Asm(CODE)
        emit(a, keys is not None, stop_after); code = a.assemble()
        keep = [(k0 + 0x4000, b"\0" * (k1 - k0)) for k0, k1 in XR.KEEP]
        free = P.free_ranges(fixed + keep + [(CODE, code)], CODE, 0xC000) + P.free_ranges(fixed, 0x0000, 0x3000) + P.free_ranges(fixed, 0x3000, 0x3900)
        for k in sorted(t, key=lambda k: -len(t[k])):
            r = next((r for r in free if r[1] - r[0] >= len(t[k])), None)
            if r is None: raise RuntimeError(f"no room for {k} ({len(t[k])} bytes); free {sum(r[1]-r[0] for r in free)}")
            ADDR[k] = r[0]; r[0] += len(t[k])
        left = sum(r[1] - r[0] for r in free)
        P.ADDR["JT"] = ADDR["JT"]
        t["JT"] = b"".join(bytes(a.labels[f"{k}{j}"] & 0xFF for j in range(8)) + bytes(a.labels[f"{k}{j}"] >> 8 for j in range(8)) for k in P.KINDS)
        t["FTL"] = bytes(ADDR[f"S{n}"] & 0xFF for n in range(NFR)); t["FTH"] = bytes(ADDR[f"S{n}"] >> 8 for n in range(NFR))
        for k, v in PTRS.items():
            t[k] = bytes(ADDR[x] & 0xFF for x in v); t[k[:-1] + "H"] = bytes(ADDR[x] >> 8 for x in v)
        for k in ("T0", "T1", "T2"):
            t["TR" + k[1]] = bytes([len(trecs[k])]) + b"".join(bytes([x, w, bh, ADDR[d] & 0xFF, ADDR[d] >> 8]) for x, w, bh, d in trecs[k])
        for n in range(NFR):
            t[f"R{n}"] = bytes([len(recs[n])]) + b"".join(bytes([x & 0xFF, w, bh, ADDR[k] & 0xFF, ADDR[k] >> 8]) for x, w, bh, k in recs[n])
        t["GTL"] = bytes(ADDR[f"R{n}"] & 0xFF for n in range(NFR)); t["GTH"] = bytes(ADDR[f"R{n}"] >> 8 for n in range(NFR))
        if size == (len(code), tuple(sorted(ADDR.items()))): break
        size = (len(code), tuple(sorted(ADDR.items())))
    else:
        raise RuntimeError("layout did not settle")
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    XR.wipe(rom1)
    XR.place(rom1, fixed + [(CODE, code)] + [(ADDR[k], v) for k, v in t.items()])
    rom1[FL.HOOK:FL.HOOK + 3] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return a, dst, len(code), left


def run(nticks, keys):
    a, dst, cs, left = build(keys=keys, stop_after=nticks, name="rom-santa-test")
    shot = os.path.join(ROOT, "out", "santa.pgm")
    env = dict(os.environ, BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}", BENCH_RAM2K="1")
    sc = os.path.join(ROOT, "out", "santa.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait {500 + nticks * 400}\nscale 1\nshot {shot}\n")
    out = subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], capture_output=True, text=True, env=env).stderr
    cyc = [int(l.split()[1]) for l in out.splitlines() if l.startswith("BENCH ")]
    return D.read_pgm(shot), cyc, cs, left, out


def model(nticks, keys):
    g = N.Game()
    for k in keys[:nticks]: g.tick(k)
    return N.draw(g)


def script_keys(n, seed=5):
    g = N.Game(); rng = random.Random(seed); ks = []
    for _ in range(n):
        k = N.bot_keys(g, rng); ks.append(k); g.tick(k)
    return ks


if __name__ == "__main__":
    keys = script_keys(400)
    ok = True
    for nt in [int(x) for x in os.environ.get("TICKS", "1,2,7,30,95,200").split(",")]:
        got, cyc, cs, left, out = run(nt, keys)
        want = model(nt, keys)
        diff = int((np.array(got).astype(np.uint8) != want).sum()); ok &= diff == 0
        print(f"tick {nt:3d}: pixel diffs {diff}", flush=True)
        if diff:
            from PIL import Image
            Image.fromarray(np.hstack([np.where(np.array(got), 40, 200), np.where(want, 40, 200), np.where(np.array(got).astype(np.uint8) != want, 0, 255)]).astype(np.uint8)).resize((288 * 3, 192), Image.NEAREST).save(os.path.join(ROOT, "out", f"santa-diff-{nt}.png"))
    print(f"code {cs} bytes, {left} bytes of ROM left; all exact: {ok}")


def record_gif(path=os.path.join(HERE, "santa-native.gif"), ms=100, ticks=330, tick_ms=227):
    """Play the real ROM through the keyboard at the calculator's real speed: the bot's keys, replayed
    as held key presses, one tick about tick_ms. Saves a GIF of what the LCD shows."""
    from PIL import Image
    a, dst, cs, left = build()
    keys = script_keys(ticks, seed=11)
    runs = []
    for k in keys:
        if runs and runs[-1][1] == k: runs[-1][0] += 1
        else: runs.append([1, k])
    body = "gap 0\n"
    for c, k in runs:
        name = next((nm for b, nm in ((N.K_L, "LEFT"), (N.K_R, "RIGHT"), (N.K_EXE, "EXE")) if k & b), None)
        body += f"hold {c * tick_ms}\npress {name}\n" if name else f"wait {c * tick_ms}\n"
    rec = os.path.join(ROOT, "out", "santa-frames"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "santa-rec.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nwait 300\nscale 3\nrecord {rec} {ms}\n{body}record off\n")
    subprocess.run([os.path.join(ROOT, "build/fxbench"), "-d", dst, sc], check=True, capture_output=True,
                   env=dict(os.environ, BENCH_RAM2K="1", BENCH_A=f"{a.labels['A']:04X}", BENCH_B=f"{a.labels['B']:04X}"))
    fr = [Image.open(os.path.join(rec, f)).convert("L") for f in sorted(os.listdir(rec))]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


if __name__ == "__main__" and "gif" in sys.argv[1:]:
    print("gif frames:", record_gif())
