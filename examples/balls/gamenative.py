"""Bauble Blast, natively: game.py on the calculator, frame for frame (EXE fires; a test build plays a script).

RAM: ball i's record at BS + 16 i: x lo, hi, phase lo, hi, direction, blast frames left, blast x, y (the bank-1
run $60-$67 while it is worked on), then speeds vx lo, hi, dp lo, hi (bank 0 $20-$23). Game state in bank 0:
$28 screen, $29 EXE last frame, $2A round, $2B score, $2C balls left, $2D seconds left, $2E frames to the next
second, $2F wait; the LFSR in bank 1 $74 (high) / $75 (low).

Drawing as in native.py (sprites in 8 row offsets, blocks of 8 columns through multi-byte AND and OR), plus a
3 x 5 font (4 column bytes a character) for the counters and the screens' text.

    python3 examples/balls/gamenative.py [check] [gif]
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import model as M, game as G, native as NB, art as A

CODE, FB = 0x8000, 0x4000
BS = 0x4080                                          # ball records (band 0's page, past the columns)
STATE, PREV, ROUND, SCORE, LEFT, TLEFT, FR, WAIT, FIRE = 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x25
ART = 0x24                                           # the round's backdrop, 0..len(ARTS)-1
SPH, SPL = 0x26, 0x27                                # the script pointer (test builds)
RH, RL = 0x74, 0x75
ADDR = {}
BIT = NB.BIT
NUMCODE = {"r": 0xF0, "m": 0xF1, "s": 0xF2, "h": 0xF3}
HI = 0x30                                            # the best score since power-on


def code4(ch): return 4 * G.CHARS.index(ch)


def font():
    return bytes(NB.col_byte(np.vstack([G.glyph(ch)] * 1), 0, x) for ch in G.CHARS for x in range(4))


def blast_data(k, s):
    ink, m = G.BLASTS[k]; n = ink.shape[0]
    ci, cm = np.zeros((24, 16), bool), np.zeros((24, 16), bool)
    ci[s:s + n, :n] = ink; cm[s:s + n, :n] = m
    return NB.enc_blocks(ci, cm, 3)


def screen_items(st):
    out = []
    for band, s in G.SCREENS[st]:
        x = G.centre(s.replace("{r}", "rr").replace("{m}", "mm").replace("{s}", "sss").replace("{h}", "hhh"))
        codes, k = [], 0
        while k < len(s):
            if s[k] == "{": codes.append(NUMCODE[s[k + 1]]); k += 3
            else: codes.append(code4(s[k])); k += 1
        d = FB + 256 * band + 8 + x - 1
        out += [d & 255, d >> 8, len(codes)] + codes
    return bytes([len(G.SCREENS[st])] + out)


def init_records():
    out = []
    for i in range(G.N):
        x, p = G.X0[i] << 8, G.P0[i]
        out += [x & 255, x >> 8, p & 255, p >> 8, G.DIR0[i], 0, 0, 0,
                G.VX0[i] & 255, G.VX0[i] >> 8, G.DP0[i] & 255, G.DP0[i] >> 8, 0, 0, 0, 0]
    return bytes(out)


def data(keys=None):
    b = {}
    for i in range(G.N):
        for s in range(8): b[f"S{i}{s}"] = NB.sprite_data(i, s)
        b[f"SPL{i}"] = b[f"SPH{i}"] = bytes(8)
        b[f"YT{i}"] = bytes(G.YT[i])
    for k in range(G.EXN):
        for s in range(8): b[f"B{k}{s}"] = blast_data(k, s)
    b["BLL"] = b["BLH"] = bytes(8 * G.EXN)
    for w in range(2, M.R + 1): b[f"W{w}"] = NB.shadow_data(w)
    b["SHL"] = b["SHH"] = bytes(64)
    b["SHO"] = bytes((7 + M.R - M.shadow_w(G.REST - y)) & 255 for y in range(64))
    b["DISK"] = bytes(int(G.DISK[v, u]) if u < 15 and v < 15 else 0 for v in range(16) for u in range(16))
    for k, im in enumerate(A.ARTS):
        full = M.frame_bg() | im
        b[f"ART{k}"] = bytes(NB.col_byte(full, band, x) for band in range(8) for x in range(M.W))
    b["ARTL"] = b["ARTH"] = bytes(len(A.ARTS))
    b["FONT"] = font(); b["FLOOR"] = NB.floor_band(); b["INIT"] = init_records()
    for st in (G.TITLE, G.INTRO_S, G.CLEAR, G.OVER): b[f"SCR{st}"] = screen_items(st)
    if keys is not None: b["KEYS"] = bytes(keys) + b"\xff"
    return b


def fill(b):
    for i in range(G.N):
        b[f"SPL{i}"] = bytes(ADDR[f"S{i}{s}"] & 255 for s in range(8)); b[f"SPH{i}"] = bytes(ADDR[f"S{i}{s}"] >> 8 for s in range(8))
    b["ARTL"] = bytes(ADDR[f"ART{k}"] & 255 for k in range(len(A.ARTS))); b["ARTH"] = bytes(ADDR[f"ART{k}"] >> 8 for k in range(len(A.ARTS)))
    b["BLL"] = bytes(ADDR[f"B{k}{s}"] & 255 for k in range(G.EXN) for s in range(8))
    b["BLH"] = bytes(ADDR[f"B{k}{s}"] >> 8 for k in range(G.EXN) for s in range(8))
    w = [M.shadow_w(G.REST - y) for y in range(64)]
    b["SHL"] = bytes(ADDR[f"W{min(max(v, 2), M.R)}"] & 255 for v in w); b["SHH"] = bytes(ADDR[f"W{min(max(v, 2), M.R)}"] >> 8 for v in w)


# ---------------------------------------------------------------- helpers
LN = [0]


def L():
    LN[0] += 1; return f"_L{LN[0]}"


def jz0(a, r, lab):                                  # jump if bank-0 r == 0
    a.movrr(0x4F, r); a.an(0x4F, 0xFF); a.jmp(lab, cc="NZ", neg=True)


def jnz0(a, r, lab):
    a.movrr(0x4F, r); a.an(0x4F, 0xFF); a.jmp(lab, cc="NZ")


def set0(a, r, v): a.ld0(r, v)


def tab(a, dst, table, off0):                        # dst(bank 1) <- table[off0 (bank 0)]
    a.ldw(0, ADDR[table]); a.ld_ro(dst, off0, ireg=0)


def load_ball(a, i):
    a.ldw(1, BS + 16 * i); a.ldm(0x60, 0x67, ireg=1); a.ldm(0x20, 0x23, ireg=1, bank1=False)


def store_ball(a, i):
    a.ldw(2, BS + 16 * i - 1); a.stm(0x60, 0x67, ireg=2); a.stm(0x20, 0x23, ireg=2, bank1=False)


def ball_y(a, i):                                    # $4D <- YT_i[phase]
    a.movrr0(0x18, 0x63); tab(a, 0x4D, f"YT{i}", 0x18)


# ---------------------------------------------------------------- the code
def emit(a, scripted, delay, tdelay):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld(RH, 0xAC); a.ld(RL, 0xE1)
    set0(a, STATE, 0); set0(a, HI, 0); set0(a, PREV, 0 if scripted else 1)      # a key still down from the launch is no shot
    if scripted: set0(a, SPL, ADDR["KEYS"] & 255); set0(a, SPH, ADDR["KEYS"] >> 8)
    a.label("F")
    # --- EXE, and a shot when it goes down
    if scripted:
        a.movrr(0x4E, SPL); a.movrr0(0x39, 0x4E); a.movrr(0x79, SPH)
        a.ldm(0x56, 0x56, ireg=1)
        a.movrr(0x4E, 0x39); a.movrr0(SPL, 0x4E); a.movrr0(SPH, 0x79)
        a.movrr0(0x18, 0x56); a.movrr(0x4F, 0x18); a.sb(0x4F, 0xFF); a.jmp("halt", cc="NZ", neg=True)     # $FF: the script's end
    else:
        a.pst("KO", 0x42); a.gst_ki(0x56); a.an(0x56, 0x08)
        a.movrr(0x4F, STATE); a.sb(0x4F, G.PLAY); a.jmp("k_one", cc="NZ")       # the other key: in play only
        a.pst("KO", 0x41); a.gst_ki(0x57); a.an(0x57, 0x01); a.movrr0(0x18, 0x57); a.orrr(0x56, 0x18)
        a.label("k_one")
    nk = L()
    a.ld(0x57, 0); a.an(0x56, 0xFF); a.jmp(nk, cc="NZ", neg=True); a.ld(0x57, 1)
    a.label(nk)
    a.movrr(0x55, PREV); a.xr(0x55, 1); a.movrr0(0x18, 0x57); a.andrr(0x55, 0x18)
    a.movrr0(FIRE, 0x55); a.movrr0(PREV, 0x57)
    a.cal("rng")
    a.movrr(0x4F, STATE)
    a.an(0x4F, 0xFF); a.jmp("s_title", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("s_intro", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("s_play", cc="NZ", neg=True)
    a.sb(0x4F, 1); a.jmp("s_clear", cc="NZ", neg=True)
    # OVER
    a.ldw(1, ADDR[f"SCR{G.OVER}"]); a.cal("screen")
    jz0(a, FIRE, "tend"); set0(a, STATE, G.TITLE); a.jmp("tend")
    a.label("s_title")
    a.ldw(1, ADDR[f"SCR{G.TITLE}"]); a.cal("screen")
    jz0(a, FIRE, "tend")
    set0(a, ROUND, 1); set0(a, SCORE, 0); set0(a, STATE, G.INTRO_S); set0(a, WAIT, G.INTRO)
    a.ldw(0, ADDR["INIT"]); a.ldw(2, BS - 1)                       # whole records: positions and speeds
    for i in range(G.N):
        a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2)
    a.jmp("tend")
    a.label("s_intro")
    a.ldw(1, ADDR[f"SCR{G.INTRO_S}"]); a.cal("screen")
    a.ad(WAIT, 0xFF); jnz0(a, WAIT, "tend")
    set0(a, STATE, G.PLAY); a.movrr(0x4F, ROUND); a.shl(0x4F, 1); a.sb(0x4F, 0xF8); a.movrr0(LEFT, 0x4F)   # 8 + 2 round
    set0(a, TLEFT, G.SECONDS); set0(a, FR, M.FPS)
    a.movrr(0x4F, ROUND); a.sb(0x4F, 1)                # (round - 1) mod the backdrops
    a.label("art3"); a.sb(0x4F, len(A.ARTS)); a.jmp("art3", cc="C", neg=True); a.sb(0x4F, (-len(A.ARTS)) & 255); a.movrr0(ART, 0x4F)
    a.ldw(0, ADDR["INIT"]); a.ldw(2, BS - 1)                       # positions only
    for i in range(G.N):
        a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.adw(0, 8); a.adw(2, 8)
    a.jmp("tend")
    a.label("s_clear")
    a.ldw(1, ADDR[f"SCR{G.CLEAR}"]); a.cal("screen")
    a.ad(WAIT, 0xFF); jnz0(a, WAIT, "tend")
    a.ad(ROUND, 1); set0(a, STATE, G.INTRO_S); set0(a, WAIT, G.INTRO)
    a.label("tend")                                 # text screens: pad to the play frames' length
    a.ld(0x5B, (tdelay % 256) + 1); a.ld(0x5C, tdelay // 256); a.jmp("show")

    a.label("s_play")
    emit_shot(a)
    for i in range(G.N):                            # move
        load_ball(a, i); sk = L()
        a.an(0x65, 0xFF); a.jmp(sk, cc="NZ")
        emit_move(a); store_ball(a, i)
        a.label(sk)
    a.cal("bgart")
    for i in range(G.N):                            # shadows
        load_ball(a, i); sk = L()
        a.an(0x65, 0xFF); a.jmp(sk, cc="NZ")
        ball_y(a, i)
        a.movrr0(0x1B, 0x4D)
        tab(a, 0x50, "SHL", 0x1B); tab(a, 0x51, "SHH", 0x1B); tab(a, 0x52, "SHO", 0x1B)
        a.movrr0(0x18, 0x61); a.addrr(0x52, 0x18); a.movrr0(0x19, 0x52); a.movrr(0x59, 0x19)
        a.ld(0x7A, 0x47); a.ld(0x5D, 1); ptr_i0(a); a.cal("blit")
        a.label(sk)
    for i in M.ORDER:                               # balls and blasts
        load_ball(a, i); bl, go = L(), L()
        a.an(0x65, 0xFF); a.jmp(bl, cc="NZ")
        ball_y(a, i); a.movrr0(0x19, 0x61)          # x in $19, y in $4D
        sprite_pos(a)
        tab(a, 0x50, f"SPL{i}", 0x1B); tab(a, 0x51, f"SPH{i}", 0x1B); a.jmp(go)
        a.label(bl)
        a.movrr0(0x19, 0x66); a.movrr0(0x18, 0x67); a.movrr(0x4D, 0x18)
        sprite_pos(a)                               # $1B = (EXN - ex) * 8 + row offset
        a.ld(0x4F, G.EXN); a.movrr0(0x18, 0x65); a.subrr(0x4F, 0x18); a.shl(0x4F, 3)
        a.addrr(0x4F, 0x1B); a.movrr0(0x1B, 0x4F)
        tab(a, 0x50, "BLL", 0x1B); tab(a, 0x51, "BLH", 0x1B)
        a.label(go)
        a.ld(0x5D, 3); ptr_i0(a); a.cal("blit")
    for off, v in ((44, 0x10), (45, 0x10), (46, 0x10), (47, 0xE0), (48, 0x10), (49, 0x10), (50, 0x10)):
        xor_byte(a, FB + 256 * 3 + 8 + off, v)
    xor_byte(a, FB + 256 * 4 + 8 + 47, 0x0E)
    a.ldw(0, ADDR["FONT"])
    a.ldw(2, FB + 8 + 1 - 1); a.movrr(0x57, TLEFT); a.cal("pnum2")
    a.ldw(2, FB + 8 + M.W - 8 - 1); a.movrr(0x57, LEFT); a.cal("pnum2")
    for i in range(G.N):                            # blasts run out: back at an edge
        load_ball(a, i); sk, rs, side = L(), L(), L()
        a.an(0x65, 0xFF); a.jmp(sk, cc="NZ", neg=True)
        a.sb(0x65, 1); a.jmp(rs, cc="NZ", neg=True); store_ball(a, i); a.jmp(sk)
        a.label(rs)
        a.ld(0x60, 0); a.ld(0x61, 0)
        a.cal("rng"); a.movrr0(0x18, RL); a.movrr(0x64, 0x18); a.an(0x64, 1)
        a.jmp(side, cc="NZ", neg=True); a.ld(0x61, G.XMAX)
        a.label(side)
        a.cal("rng"); a.ld(0x62, 0); a.movrr0(0x18, RL); a.movrr(0x63, 0x18)
        store_ball(a, i)
        a.label(sk)
    nt, done = L(), L()
    a.ad(FR, 0xFF); jnz0(a, FR, nt); set0(a, FR, M.FPS); a.ad(TLEFT, 0xFF)
    a.label(nt)
    jnz0(a, LEFT, nt + "b"); set0(a, STATE, G.CLEAR); set0(a, WAIT, G.INTRO); a.jmp(done)
    a.label(nt + "b")
    jnz0(a, TLEFT, done); set0(a, STATE, G.OVER)
    a.movrr(0x4F, HI); a.movrr0(0x18, 0x4F); a.movrr(0x4F, SCORE); a.subrr(0x4F, 0x18)   # score - best
    a.jmp(done, cc="C"); a.movrr(0x4F, SCORE); a.movrr0(HI, 0x4F)
    a.label(done)
    a.ld(0x5B, (delay % 256) + 1); a.ld(0x5C, delay // 256)

    a.label("show")
    a.ldw(0, FB + 8)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"sh_b{half}"); a.ld0(0x38, 8); a.ld(0x47, 12)
        a.label(f"sh_c{half}"); a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT)
        a.sb(0x47, 1); a.jmp(f"sh_c{half}", cc="NZ")
        a.sb(0x78, 0xFF); a.sb(0x46, 1); a.jmp(f"sh_b{half}", cc="NZ")
    a.label("dl"); a.sb(0x5B, 1); a.jmp("dl", cc="NZ"); a.sb(0x5C, 1); a.jmp("dl", cc="C", neg=True)
    a.jmp("F")
    a.label("halt"); a.jmp("halt")
    emit_subs(a)


def ptr_i0(a):                                       # I0 <- ($50, $51)
    a.movrr0(0x38, 0x50); a.movrr0(0x1C, 0x51); a.movrr(0x78, 0x1C)


def sprite_pos(a):
    """x in bank-0 $19, top row in $4D: dest $59 = x + 7, $7A = $40 + row / 8, $1B = row & 7."""
    a.movrr(0x59, 0x19); a.sb(0x59, 0xF9)
    a.movrr0(0x18, 0x4D); a.movrr(0x4C, 0x18); a.an(0x4C, 7); a.movrr0(0x1B, 0x4C)
    a.movrr(0x4B, 0x18); a.shr(0x4B, 3); a.sb(0x4B, 0xC0); a.movrr0(0x1A, 0x4B); a.movrr(0x7A, 0x1A)


def xor_byte(a, adr, v):
    a.ldw(2, adr); a.ld_io(0x18, 2, 0); a.movrr(0x4F, 0x18); a.xr(0x4F, v); a.movrr0(0x18, 0x4F); a.st_io(0x18, 2, 0)


def emit_move(a):
    """The ball in $60-$67 / $20-$23 a frame on: phase += dp; x += or -= vx, turning at 0 and XMAX."""
    a.addm(0x62, 0x22, 2)
    lt, ok = L(), L()
    a.movrr0(0x18, 0x64); a.movrr(0x4F, 0x18); a.an(0x4F, 0xFF); a.jmp(lt, cc="NZ")
    a.addm(0x60, 0x20, 2)
    a.movrr0(0x18, 0x61); a.movrr(0x4F, 0x18); a.sb(0x4F, G.XMAX); a.jmp(ok, cc="C")
    a.ld(0x60, 0); a.ld(0x61, G.XMAX); a.ld(0x64, 1); a.jmp(ok)
    a.label(lt)
    a.subm(0x60, 0x20, 2); a.jmp(ok, cc="C", neg=True)
    a.ld(0x60, 0); a.ld(0x61, 0); a.ld(0x64, 0)
    a.label(ok)


def emit_shot(a):
    """A shot: the frontmost live ball whose mask covers the crosshair's centre blows up; all speed up 1/32."""
    a.movrr(0x4F, FIRE); a.an(0x4F, 0xFF); a.jmp("shot_done", cc="NZ", neg=True)
    a.label("shoot")
    for i in reversed(M.ORDER):
        miss = L()
        load_ball(a, i)
        a.an(0x65, 0xFF); a.jmp(miss, cc="NZ")
        a.movrr0(0x18, 0x61); a.ld(0x4E, G.CX); a.subrr(0x4E, 0x18); a.movrr0(0x19, 0x4E)       # u
        a.sb(0x4E, 2 * M.R + 1); a.jmp(miss, cc="C", neg=True)
        ball_y(a, i)
        a.movrr0(0x18, 0x4D); a.ld(0x4C, G.CY); a.subrr(0x4C, 0x18)                              # v
        a.movrr0(0x1A, 0x4C); a.movrr(0x4B, 0x1A); a.sb(0x4B, 2 * M.R + 1); a.jmp(miss, cc="C", neg=True)
        a.diu(0x4C); a.addrr(0x4C, 0x19); a.movrr0(0x18, 0x4C); tab(a, 0x4B, "DISK", 0x18)
        a.an(0x4B, 0xFF); a.jmp(miss, cc="NZ", neg=True)
        a.ld(0x65, G.EXN); a.movrr0(0x1A, 0x61); a.movrr(0x66, 0x1A); a.movrr0(0x1A, 0x4D); a.movrr(0x67, 0x1A)
        store_ball(a, i)
        a.jmp("hit")
        a.label(miss)
    a.jmp("shot_done")
    a.label("hit")
    a.ad(LEFT, 0xFF); a.ad(SCORE, 1)
    for i in range(G.N):
        a.ldw(1, BS + 16 * i + 8); a.ldm(0x20, 0x23, ireg=1, bank1=False)
        a.movrr(0x68, 0x20); a.movrr(0x69, 0x21); a.shr16(0x68, 0x69, 4); a.shr16(0x68, 0x69, 2)
        a.movrr(0x6A, 0x22); a.movrr(0x6B, 0x23); a.shr16(0x6A, 0x6B, 4); a.shr16(0x6A, 0x6B, 2)
        a.addm0(0x20, 0x68, 2); a.addm0(0x22, 0x6A, 2)
        a.ldw(2, BS + 16 * i + 7); a.stm(0x20, 0x23, ireg=2, bank1=False)
    a.label("shot_done")


def emit_subs(a):
    a.label("rng")                                  # one LFSR step; the low byte in $75
    nx = L()
    a.clc(); a.rod(RH); a.rod(RL); a.jmp(nx, cc="C", neg=True); a.xr(RH, 0xB4)
    a.label(nx); a.rtn()

    a.label("bg")                                   # bands 0-6 clear, band 7 the floor
    a.ldm_fill(0x48, 0x4F, 0)
    a.ldw(2, FB + 7); a.ld(0x46, 7)
    a.label("cl_b"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("cl_c"); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("cl_c", cc="NZ")
    a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp("cl_b", cc="NZ")
    a.ld0(0x3A, 7); a.ldw(0, ADDR["FLOOR"]); a.ld(0x47, 12)
    a.label("fl"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("fl", cc="NZ")
    a.rtn()

    a.label("bgart")                                # the round's backdrop, floor and all
    tab(a, 0x50, "ARTL", ART); tab(a, 0x51, "ARTH", ART); ptr_i0(a)
    a.ldw(2, FB + 7); a.ld(0x46, 8)
    a.label("ba_b"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("ba_c"); a.ldm(0x48, 0x4F, ireg=0); a.stm(0x48, 0x4F, ireg=2); a.sb(0x47, 1); a.jmp("ba_c", cc="NZ")
    a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp("ba_b", cc="NZ")
    a.rtn()

    a.label("blit")                                 # I0 = sprite, $59 / $7A = dest - 1, $5D bands
    a.label("bl"); a.movrr0(0x3A, 0x59)
    for _ in range(2):
        a.ldm(0x60, 0x67, ireg=0); a.ldm(0x68, 0x6F, ireg=0)
        a.ldm_io(0x10, 0x17, 2, 1)
        a.andm0(0x10, 0x60, 8); a.orm0(0x10, 0x68, 8); a.stm(0x10, 0x17, ireg=2, bank1=False)
    a.sb(0x7A, 0xFF); a.sb(0x5D, 1); a.jmp("bl", cc="NZ")
    a.rtn()

    a.label("screen")                               # bg, then I1's text: [items] then [dest lo, hi, n, codes]
    a.cal("bg"); a.ldw(0, ADDR["FONT"])
    a.ldm(0x5E, 0x5E, ireg=1)
    a.label("sc_i")
    a.ldm(0x3A, 0x3A, ireg=1, bank1=False); a.ldm(0x7A, 0x7A, ireg=1); a.ldm(0x5C, 0x5C, ireg=1)
    a.label("sc_c")
    a.ldm(0x13, 0x13, ireg=1, bank1=False)
    a.movrr(0x4F, 0x13); a.sb(0x4F, 0xF0); a.jmp("sc_g", cc="C")
    nr, nm = L(), L()
    a.an(0x4F, 0xFF); a.jmp(nr, cc="NZ"); a.movrr(0x57, ROUND); a.cal("pnum2"); a.jmp("sc_n")
    a.label(nr); a.sb(0x4F, 1); a.jmp(nm, cc="NZ"); a.movrr(0x57, ROUND); a.shl(0x57, 1); a.sb(0x57, 0xF8); a.cal("pnum2"); a.jmp("sc_n")
    nh = L()
    a.label(nm); a.sb(0x4F, 1); a.jmp(nh, cc="NZ"); a.movrr(0x57, SCORE); a.cal("pnum3"); a.jmp("sc_n")
    a.label(nh); a.movrr(0x57, HI); a.cal("pnum3"); a.jmp("sc_n")
    a.label("sc_g"); a.cal("putc")
    a.label("sc_n"); a.sb(0x5C, 1); a.jmp("sc_c", cc="NZ")
    a.sb(0x5E, 1); a.jmp("sc_i", cc="NZ")
    a.rtn()

    a.label("putc")                                 # the glyph at FONT + $13 (bank 0) to (+I2)
    a.ldm_ro(0x53, 0x13, 4, ireg=0); a.stm(0x53, 0x56, ireg=2); a.rtn()

    def digits(lab):                                # $58 <- $57 / 10, $57 <- $57 mod 10
        a.ld(0x58, 0)
        a.label(lab); a.sb(0x57, 10); a.jmp(lab + "d", cc="C"); a.sb(0x58, 0xFF); a.jmp(lab)
        a.label(lab + "d"); a.sb(0x57, 0xF6)
    d0 = code4("0")

    def put_digit(r, blank_if_zero, lab):           # bank-1 r as a digit (or a space)
        if blank_if_zero:
            a.movrr0(0x18, r); a.movrr(0x4F, 0x18); a.an(0x4F, 0xFF); a.jmp(lab, cc="NZ")
            a.ld0(0x13, code4(" ")); a.cal("putc"); a.jmp(lab + "e")
            a.label(lab)
        a.movrr0(0x18, r); a.movrr(0x4F, 0x18); a.shl(0x4F, 2); a.sb(0x4F, (-d0) & 255); a.movrr0(0x13, 0x4F); a.cal("putc")
        if blank_if_zero: a.label(lab + "e")

    a.label("pnum2")                                # $57 (0..99) as 2 characters, a leading space for < 10
    digits("pn2"); put_digit(0x58, True, "pn2t"); put_digit(0x57, False, "pn2o"); a.rtn()
    a.label("pnum3")                                # $57 (0..255) as 3 characters, leading spaces
    a.ld(0x5A, 0)
    a.label("pn3h"); a.sb(0x57, 100); a.jmp("pn3hd", cc="C"); a.sb(0x5A, 0xFF); a.jmp("pn3h")
    a.label("pn3hd"); a.sb(0x57, 0x9C)              # + 100
    digits("pn3")
    put_digit(0x5A, True, "pn3a")
    ht, te = L(), L()                               # tens: blank only if the hundreds were blank too
    a.movrr0(0x18, 0x5A); a.movrr(0x4F, 0x18); a.an(0x4F, 0xFF); a.jmp(ht, cc="NZ", neg=True)
    put_digit(0x58, False, "pn3x"); a.jmp(te)
    a.label(ht); put_digit(0x58, True, "pn3t")
    a.label(te)
    put_digit(0x57, False, "pn3o"); a.rtn()


# ---------------------------------------------------------------- build and test
def free_ranges():
    return [list(r) for r in extrom.high_free()] + [[0x1000, 0x4000]]


def place(sizes, start):
    free = [[max(lo, start) if lo <= start < hi else lo, hi] for lo, hi in free_ranges() if hi > start or lo < 0x8000]
    out = {}
    for k in sorted(sizes, key=lambda k: -sizes[k]):
        r = next((r for r in free if r[1] - r[0] >= sizes[k]), None)
        assert r, f"no room for {k}"
        out[k] = r[0]; r[0] += sizes[k]
    return out


DELAY, TDELAY = 85, 400


def build(name="rom-baubleblast", keys=None, delay=None, tdelay=None):
    delay = DELAY if delay is None else delay; tdelay = TDELAY if tdelay is None else tdelay
    b = data(keys)
    for k in b: ADDR.setdefault(k, 0)
    for it in range(2):
        LN[0] = 0; a = Asm(CODE); emit(a, keys is not None, delay, tdelay); code = a.assemble()
        ADDR.update(place({k: len(v) for k, v in b.items()}, CODE + len(code)))
    fill(b)
    LN[0] = 0; a = Asm(CODE); emit(a, keys is not None, delay, tdelay); code = a.assemble()
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    extrom.wipe(rom1)
    extrom.place(rom1, [(CODE, code)] + [(ADDR[k], v) for k, v in b.items()])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), sum(len(v) for v in b.values())


def bench(dst, script, env=None):
    sc = os.path.join(ROOT, "out", "baubleblast.txt"); open(sc, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                          env=dict(os.environ, BENCH_RAM2K="1", **(env or {"BENCH_A": "0000", "BENCH_B": "0000"}))).stderr


def shoot(keys):
    """The screen after the scripted frames (the build halts at the script's end)."""
    from PIL import Image
    dst, *_ = build("rom-baubleblast-test", keys=keys, delay=1, tdelay=1)
    shot = os.path.join(ROOT, "out", "baubleblast.pgm")
    bench(dst, f"wait 2500\npress AC\nwait {800 + 60 * len(keys)}\nscale 1\nshot {shot}\n")
    return np.array(Image.open(shot))[:64, :96] < 128


def periods(keys, label="F"):
    dst, labels, _, _ = build("rom-baubleblast-test", keys=keys)
    err = bench(dst, f"wait 2500\npress AC\nwait {800 + 60 * len(keys)}\n",
                {"BENCH_A": "8000", "BENCH_B": "8000", "BENCH_M": f"{labels[label]:04X}"})
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])]


def record_gif(keys, path, ms=50):
    from PIL import Image
    dst, *_ = build("rom-baubleblast-test", keys=keys)
    rec = os.path.join(ROOT, "out", "bb-frames"); os.makedirs(rec, exist_ok=True)
    for fn in os.listdir(rec): os.remove(os.path.join(rec, fn))
    bench(dst, f"wait 2500\nscale 1\npress AC\nrecord {rec} {ms}\nwait {len(keys) * 1000 // M.FPS + 500}\nrecord off\n")
    files = sorted(fn for fn in os.listdir(rec) if fn.endswith(".pgm"))
    imgs = [Image.fromarray(np.where(np.array(Image.open(os.path.join(rec, fn)).convert("L"))[:64, :96] < 128, 35, 215)
                            .astype(np.uint8)).resize((384, 256), Image.NEAREST) for fn in files]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0)
    for fn in files: os.remove(os.path.join(rec, fn))
    return len(imgs)


if __name__ == "__main__":
    keys = G.script()
    p = periods(keys[:700])
    play = [q for q in p if q > 20000]
    print(f"frame work: {min(p)}-{max(p)} cycles")
    dst, labels, ncode, ndata = build()
    print(f"code {ncode} bytes, data {ndata} bytes")
    if "check" in sys.argv[1:]:
        ref = G.run(keys)
        for n in (1, 30, 61, 100, 150, 222, 300, 420, 555, 700, 900, 1100, 1399):
            print(n, "pixel diffs", int((shoot(keys[:n]) != ref[n - 1]).sum()), flush=True)
    if "gif" in sys.argv[1:]:
        print("frames", record_gif(keys, os.path.join(ROOT, "out", "baubleblast.gif")))
