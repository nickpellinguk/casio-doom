"""Mondo Casio smoke, natively: live procedural smoke, computed and drawn every frame (model: smoke.py).

RAM (2 KB, $4000-$47FF), Santa's layout: the frame buffer is 8 bands at $4000 + 256b, columns at +8 .. +103 (bit
per row in the LCD's own order, 1 = dark). The 32 blob slots (9 bytes: x lo/hi, y lo/hi, vx lo/hi, vy lo/hi, age)
live in the gaps of bands 0 and 1 ($4068, $4168, 16 each). The globals stay in registers: bank 1 $58 breath phase,
$59 frame count, $5A:$5B the LFSR.

Per frame:
  spawn     in the first PUFF frames of a breath, the first free slot gets a blob from three LFSR bytes
  update    each live blob: push decay, lift, climb decay, swirl (table SW), move, age; dies at LIFE or off-screen
  draw      each live blob, column by column: half-height from HALF, rows clipped to the screen, per band the
            rows' mask (MASK) AND the tone's pattern byte (solid $FF, checker by x's parity, knight's PT[x + b]), cleared
            from the buffer (lit)
  show      the buffer to the LCD, 8 bytes at a time with stlem, refilling it with black behind

    python3 examples/mondo/smokenative.py          # build out/rom-mondo-smoke, check frames against the model
    python3 examples/mondo/smokenative.py gif      # also record smoke-native.gif from the emulator
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools")]
import extrom
from asm import Asm, CMD, DAT
import smoke as M

CODE = 0x8000
TAB = 0x8600                              # tables after the code
BIT = [8 >> r if r < 4 else 0x80 >> (r - 4) for r in range(8)]     # row in band -> LCD bit (dark = 1)
GROUPS = (0x40, 0x41)                     # blob slots: 16 in each of these bands' gaps, from $68
T = 0x57                                  # bank-1 scratch
CHECK = [sum(BIT[r] for r in range(8) if (x + r) % 2 == 0) for x in (0, 1)]       # checker byte, by x parity


def tables():
    """name -> bytes, in placement order (COL and PT each start a page)."""
    t = {}
    col = bytearray(256)                                  # COL[v * 32 + p * 4 + k]: band k of the 3-band window from
    for v in range(8):                                    # row p (window rows p + 7 - v .. p + 7 + v lit)
        for p in range(8):
            for k in range(3):
                col[v * 32 + p * 4 + k] = sum(BIT[r] for r in range(8) if abs(8 * k + r - (p + 7)) <= v)
    t["COL"] = bytes(col)
    t["PT"] = bytes(sum(BIT[r] for r in range(8) if (i - 2 + 2 * r) % 5 == 0) for i in range(2 + 96 + 7))
    for b in range(-2, 10):                               # knight's pattern: (x + 2y) % 5 = (x + b + 2r) % 5,
        for x in range(96):                               # at PT[2 + x + b]
            if 0 <= b < 8: assert t["PT"][2 + x + b] == sum(BIT[r] for r in range(8) if M.TONES[2][8 * b + r, x])
    t["SW"] = bytes(v & 0xFF for v in M.SW)
    assert all(M.RAD[a] == M.RAD[a & ~1] and M.TONE[a] == M.TONE[a & ~1] for a in range(M.LIFE))
    t["RAD2"] = bytes(M.RAD[::2]); t["TONE2"] = bytes(M.TONE[::2])           # by age >> 1
    t["HALFS"] = bytes(32 * v for v in sum(M.HALF, []))                       # v * 32, rows of every radius
    t["HCEN"] = bytes(sum(len(h) for h in M.HALF[:r]) + r for r in range(M.RMAX + 1))   # each radius's centre column
    return t


ADDR = {}


def lookup(a, dst, name, idx0):
    """bank-1 dst = name[bank-0 idx0]."""
    a.ldw(1, ADDR[name]); a.ld_ro(dst, idx0, ireg=1)


def b1(a, dst, src):                      # bank 1 <- bank 1, via bank-0 $10
    a.movrr0(0x10, src); a.movrr(dst, 0x10)


def op16(a, op, dst, lo, hi):
    """bank-1 dst:dst+1 op= lo:hi, each ('r', bank-1 reg) or an int; through the bank-0 pair array ops need."""
    s = dst & 7
    for k, v in ((s, lo), (s + 1, hi)):
        if isinstance(v, int): a.ld0(k, v & 0xFF)
        else: a.movrr0(k, v[1])
    getattr(a, op)(dst, s, 2)


def asr16(a, lo, hi, n):                  # hi:lo >>= n, arithmetic
    b1(a, T, hi); a.an(T, 0x80)
    for _ in range(n): a.pstfl(T); a.rod(hi); a.rod(lo)


def lfsr(a, dst):
    a.clc(); a.rod(0x5B); a.rod(0x5A); a.jmp(f"lf{dst:x}", cc="C", neg=True); a.xr(0x5B, 0xB4)
    a.label(f"lf{dst:x}"); b1(a, dst, 0x5A)


def blob_loop(a, name, body):
    """For each of the 32 slots: I0 at the slot, the slot in bank 1 $48-$50, I2 at the slot - 1; body(skip label)."""
    a.ld(0x5D, GROUPS[0])
    a.label(f"{name}_g")
    a.ld0(0x38, 0x68); a.movrr0(0x10, 0x5D); a.movrr(0x78, 0x10)
    a.ld0(0x3A, 0x67); a.movrr(0x7A, 0x10)
    a.ld(0x5C, 16)
    a.label(f"{name}_l")
    a.ldm(0x48, 0x4F, ireg=0); a.ldm(0x50, 0x50, ireg=0)
    b1(a, T, 0x50); a.sb(T, M.DEAD); a.jmp(f"{name}_n", cc="NZ", neg=True)
    body(f"{name}_n")
    a.label(f"{name}_n")
    a.sb(0x5C, 1); a.jmp(f"{name}_l", cc="NZ")
    a.sb(0x5D, 0xFF); b1(a, T, 0x5D); a.sb(T, GROUPS[-1] + 1); a.jmp(f"{name}_g", cc="NZ")


def emit_spawn(a):
    b1(a, T, 0x58); a.sb(T, M.PUFF); a.jmp("sp_done", cc="C", neg=True)
    a.ld(0x5D, GROUPS[0])                                         # the first free slot (its age byte)
    a.label("sp_g")
    a.ld0(0x38, 0x68 + 8); a.movrr0(0x10, 0x5D); a.movrr(0x78, 0x10); a.ld(0x5C, 16)
    a.label("sp_l")
    a.ld_io(0x10, 0, 0); a.movrr(T, 0x10); a.sb(T, M.DEAD); a.jmp("sp_got", cc="NZ", neg=True)
    a.adw(0, 9); a.sb(0x5C, 1); a.jmp("sp_l", cc="NZ")
    a.sb(0x5D, 0xFF); b1(a, T, 0x5D); a.sb(T, GROUPS[-1] + 1); a.jmp("sp_g", cc="NZ")
    a.jmp("sp_done")
    a.label("sp_got")
    a.movrr(T, 0x38); a.movrr0(0x3A, T); a.movrr0(0x10, 0x78); a.movrr(0x7A, 0x10); a.sbw(2, 9)
    lfsr(a, 0x51); lfsr(a, 0x52); lfsr(a, 0x53)
    a.ld(0x40, 0); a.ld(0x41, M.MOUTH_X)
    b1(a, 0x42, 0x51); a.ld(0x43, 0); a.shl16(0x42, 0x43, 1); a.sb(0x43, (-(M.MOUTH_Y - 1)) & 0xFF)
    b1(a, 0x44, 0x52); a.ld(0x45, 0); a.shl16(0x44, 0x45, 1)
    op16(a, 'addm', 0x44, 900 & 0xFF, 900 >> 8); a.cmpm(0x44, 0x45)
    b1(a, 0x46, 0x53); a.ld(0x47, 0); a.shl16(0x46, 0x47, 1); a.sb(0x47, 1)
    a.ld(0x48, 0)
    a.stm(0x40, 0x47, ireg=2); a.stm(0x48, 0x48, ireg=2)
    a.label("sp_done")
    a.sb(0x58, 0xFF); b1(a, T, 0x58); a.sb(T, M.BREATH); a.jmp("ph_ok", cc="NZ"); a.ld(0x58, 0)
    a.label("ph_ok")


def emit_update(a):
    def body(skip):
        # vx -= vx >> 3
        b1(a, 0x51, 0x4C); b1(a, 0x52, 0x4D); asr16(a, 0x51, 0x52, 3)
        op16(a, 'subm', 0x4C, ('r', 0x51), ('r', 0x52))
        # vy -= 2 + (age >> 2)
        b1(a, 0x51, 0x50); a.shr(0x51, 2); a.sb(0x51, 0xFE)
        op16(a, 'subm', 0x4E, ('r', 0x51), 0)
        # vy -= vy >> 4
        b1(a, 0x51, 0x4E); b1(a, 0x52, 0x4F); asr16(a, 0x51, 0x52, 4)
        op16(a, 'subm', 0x4E, ('r', 0x51), ('r', 0x52))
        # the swirl
        b1(a, T, 0x50); a.sb(T, 8); a.jmp("up_nosw", cc="C")
        b1(a, 0x51, 0x4B); a.shr(0x51, 1); b1(a, 0x53, 0x59); a.shr(0x53, 2)
        a.movrr0(0x10, 0x53); a.addrr(0x51, 0x10); a.an(0x51, 15)
        a.movrr0(0x11, 0x51); lookup(a, 0x51, "SW", 0x11)                  # sx
        b1(a, 0x53, 0x49); a.shr(0x53, 1); b1(a, 0x54, 0x59); a.shr(0x54, 1)
        a.movrr0(0x10, 0x54); a.addrr(0x53, 0x10); a.sb(0x53, 0xFC); a.an(0x53, 15)
        a.movrr0(0x11, 0x53); lookup(a, 0x53, "SW", 0x11)                  # sy
        b1(a, T, 0x50); a.sb(T, 16); a.jmp("up_full", cc="C", neg=True)
        for r in (0x51, 0x53):
            b1(a, T, r); a.an(T, 0x80); a.pstfl(T); a.rod(r)
        a.label("up_full")
        for lo, dst in ((0x51, 0x48), (0x53, 0x4A)):                       # sign-extend, add
            a.ld(0x52, 0); b1(a, T, lo); a.an(T, 0x80); a.jmp(f"up_p{lo:x}", cc="NZ", neg=True); a.ld(0x52, 0xFF)
            a.label(f"up_p{lo:x}"); op16(a, 'addm', dst, ('r', lo), ('r', 0x52))
        a.label("up_nosw")
        op16(a, 'addm', 0x48, ('r', 0x4C), ('r', 0x4D))
        op16(a, 'subm', 0x48, M.DRIFT, 0)
        op16(a, 'addm', 0x4A, ('r', 0x4E), ('r', 0x4F))
        a.sb(0x50, 0xFF)
        b1(a, T, 0x50); a.sb(T, M.LIFE); a.jmp("up_dead", cc="NZ", neg=True)
        for r in (0x49, 0x4B):
            b1(a, T, r); a.sb(T, 0xF8); a.an(T, 0x80); a.jmp("up_dead", cc="NZ")
        a.jmp("up_st")
        a.label("up_dead"); a.ld(0x50, M.DEAD)
        a.label("up_st"); a.stm(0x48, 0x4F, ireg=2); a.stm(0x50, 0x50, ireg=2); a.jmp("up_next")
    # body runs inline once; the skip path still has to move I2 on
    a.ld(0x5D, GROUPS[0])
    a.label("up_g")
    a.ld0(0x38, 0x68); a.movrr0(0x10, 0x5D); a.movrr(0x78, 0x10)
    a.ld0(0x3A, 0x67); a.movrr(0x7A, 0x10)
    a.ld(0x5C, 16)
    a.label("up_l")
    a.ldm(0x48, 0x4F, ireg=0); a.ldm(0x50, 0x50, ireg=0)
    b1(a, T, 0x50); a.sb(T, M.DEAD); a.jmp("up_skip", cc="NZ", neg=True)
    body(None)
    a.label("up_skip"); a.adw(2, 9)
    a.label("up_next")
    a.sb(0x5C, 1); a.jmp("up_l", cc="NZ")
    a.sb(0x5D, 0xFF); b1(a, T, 0x5D); a.sb(T, GROUPS[-1] + 1); a.jmp("up_g", cc="NZ")
    a.sb(0x59, 0xFF)


def emit_draw(a):
    """Each live blob's disc, by column pairs (cx + dx and cx - dx share their rows). The disc's rows sit in a
    3-band window from row cy - 7 (band bt, phase p); a column of half-height v has its window's masks at
    COL[v * 32 + p * 4]. Bands off the screen get zero masks (the clip run): their writes change nothing.
    Bank 1: $40-$42 clip run, $60 r, $61 tone, $62 HALFS index, $63 pairs left, $64 dx, $65 cx + 8,
    $6C x + 8, $6D $40 + bt; bank 0: $13 p * 4, $15 2 + bt - 8, $20-$22 the masks."""
    def body(skip):
        b1(a, 0x60, 0x50); a.shr(0x60, 1); a.movrr0(0x10, 0x60)
        lookup(a, 0x61, "TONE2", 0x10); lookup(a, 0x60, "RAD2", 0x10)
        a.movrr0(0x11, 0x60); lookup(a, 0x62, "HCEN", 0x11)
        b1(a, 0x63, 0x60); a.sb(0x63, 0xFF); a.ld(0x64, 0)
        b1(a, 0x65, 0x49); a.sb(0x65, 0xF8)                                                 # cx + 8
        b1(a, 0x6D, 0x4B); a.sb(0x6D, 7)                                                    # cy - 7
        b1(a, T, 0x6D); a.an(T, 7); a.shl(T, 2, width=3); a.movrr0(0x13, T)                  # p * 4
        b1(a, T, 0x6D); a.an(T, 0x80)
        for _ in range(3): a.pstfl(T); a.rod(0x6D)                                           # bt (arithmetic)
        b1(a, T, 0x6D); a.sb(T, 6); a.movrr0(0x15, T); a.sb(0x6D, 0xC0)                     # 2 + bt - 8; $40 + bt
        a.movrr0(0x10, 0x6D); a.movrr(0x7A, 0x10)
        for k in range(3):                                                                   # band bt + k on screen?
            b1(a, T, 0x6D); a.sb(T, 0x40 - k); a.sb(T, 8); a.jmp(f"dr_c{k}", cc="C")
            a.ld(0x40 + k, 0); a.jmp(f"dr_d{k}")
            a.label(f"dr_c{k}"); a.ld(0x40 + k, 0xFF)
            a.label(f"dr_d{k}")
        a.label("dr_pair")
        a.movrr0(0x11, 0x62); lookup(a, T, "HALFS", 0x11); a.addrr(T, 0x13)
        a.movrr0(0x39, T); a.ld(0x79, ADDR["COL"] >> 8); a.ldm(0x20, 0x22, ireg=1, bank1=False)
        a.andm0(0x20, 0x40, 3)
        a.movrr0(0x12, 0x64)
        b1(a, 0x6C, 0x65); a.addrr(0x6C, 0x12); a.cal("col")                               # cx + dx (+ 8)
        a.an(0x64, 0xFF); a.jmp("dr_next", cc="NZ", neg=True)
        a.movrr0(0x12, 0x64); b1(a, 0x6C, 0x65); a.subrr(0x6C, 0x12); a.cal("col")        # cx - dx (+ 8)
        a.label("dr_next")
        a.sb(0x64, 0xFF); a.sb(0x62, 0xFF); a.sb(0x63, 1); a.jmp("dr_pair", cc="NZ")
    blob_loop(a, "dr", body)


def emit_col(a):
    """Column at buffer offset $6C (x + 8), if on screen: in each band of the window, buffer &= ~(mask & pattern).
    I2's high byte is left at $40 + bt for the next column."""
    a.label("col")
    b1(a, T, 0x6C); a.sb(T, 8); a.sb(T, 96); a.jmp("col_r", cc="C", neg=True)
    a.movrr0(0x3A, 0x6C)                                                                     # I2 = $40+bt : 8+x
    b1(a, T, 0x61); a.sb(T, 2); a.jmp("col_nk", cc="NZ")
    b1(a, T, 0x6C); a.addrr(T, 0x15); a.movrr0(0x39, T); a.ld(0x79, ADDR["PT"] >> 8)       # knight: PT[2 + x + bt ..]
    a.ldm(0x68, 0x6A, ireg=1); a.jmp("col_p")
    a.label("col_nk")
    a.ld(0x68, 0xFF); b1(a, T, 0x61); a.an(T, 0xFF); a.jmp("col_f", cc="NZ", neg=True)      # solid
    b1(a, T, 0x6C); a.an(T, 1); a.ld(0x68, CHECK[0]); a.jmp("col_f", cc="NZ", neg=True); a.ld(0x68, CHECK[1])
    a.label("col_f"); a.movrr0(0x10, 0x68); a.movrr(0x69, 0x10); a.movrr(0x6A, 0x10)
    a.label("col_p")
    a.nam(0x68, 0x20, 3)                                                                     # ~(pattern & mask)
    for k in range(3):
        a.ld_io(0x10 + k, 2, 0); a.andm0(0x10 + k, 0x68 + k, 1); a.st_io(0x10 + k, 2, 0)
        if k < 2: a.sb(0x7A, 0xFF)
    a.sb(0x7A, 2)
    a.label("col_r"); a.rtn()


def emit_show(a):
    """The buffer to the LCD, refilling it with black ($70-$77 hold $FF) as it goes."""
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 0x40 + 4 * half)
        a.label(f"sh{half}_b")
        a.ld0(0x38, 8); a.ld0(0x3A, 7); a.movrr0(0x10, 0x46); a.movrr(0x78, 0x10); a.movrr(0x7A, 0x10); a.ld(0x47, 12)
        a.label(f"sh{half}_g")
        a.ldm(0x48, 0x4F, ireg=0); a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"sh{half}_g", cc="NZ")
        a.sb(0x46, 0xFF); b1(a, T, 0x46); a.sb(T, 0x44 + 4 * half); a.jmp(f"sh{half}_b", cc="NZ")


def emit(a, stop, delay):
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)
    a.ld(0x58, 0); a.ld(0x59, 0); a.ld(0x5A, M.SEED & 0xFF); a.ld(0x5B, M.SEED >> 8)
    for g in GROUPS:                                                  # every slot free
        a.ldw(2, (g << 8) + 0x68 - 1); a.ld(0x5C, 16)
        a.label(f"in{g:x}"); a.adw(2, 8); a.st_imm(2, M.DEAD, "inc"); a.sb(0x5C, 1); a.jmp(f"in{g:x}", cc="NZ")
    a.ldm_fill(0x70, 0x77, 0); a.invm(0x70, 0x77)                     # $FF: black, for refilling the buffer
    a.ldw(2, 0x4007); a.ld(0x46, 8)                                   # the buffer starts black
    a.label("in_b"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("in_c"); a.stm(0x70, 0x77, ireg=2); a.sb(0x47, 1); a.jmp("in_c", cc="NZ")
    a.sb(0x7A, 0xFF); a.sb(0x46, 1); a.jmp("in_b", cc="NZ")
    if stop: a.ld(0x5E, stop)
    a.label("A")
    emit_spawn(a); emit_update(a); emit_draw(a); emit_show(a)
    a.label("B")
    if stop:
        a.sb(0x5E, 1); a.jmp("A", cc="NZ")
        a.label("halt"); a.jmp("halt")
    if delay:
        a.ld(0x66, delay)
        a.label("dl1"); a.ld(0x67, 24)
        a.label("dl2"); a.sb(0x67, 1); a.jmp("dl2", cc="NZ"); a.sb(0x66, 1); a.jmp("dl1", cc="NZ")
    a.jmp("A")
    emit_col(a)


def build(name="rom-mondo-smoke", stop=0, delay=0):
    t = tables(); blob = b""
    for k, v in t.items(): ADDR[k] = TAB + len(blob); blob += v
    assert ADDR["COL"] & 0xFF == 0 and ADDR["PT"] & 0xFF == 0
    a = Asm(CODE); emit(a, stop, delay); code = a.assemble()
    assert CODE + len(code) <= TAB, len(code)
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (TAB, blob)])
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), len(blob)


def bench(dst, script, env):
    sc = os.path.join(ROOT, "out", "mondo-smoke.txt"); open(sc, "w").write(script)
    return subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                          env=dict(os.environ, BENCH_RAM2K="1", **env)).stderr


def shoot(n):
    """The screen (1 = dark) after n frames."""
    from PIL import Image
    dst, labels, _, _ = build("rom-mondo-smoke-test", stop=n)
    shot = os.path.join(ROOT, "out", "mondo-smoke.pgm")
    bench(dst, f"wait 2500\npress AC\nwait {500 + 200 * n}\nscale 1\nshot {shot}\n", {"BENCH_A": "8000", "BENCH_B": "8000"})
    return (np.array(Image.open(shot)) < 128).astype(np.uint8)[:64, :96]


def periods(delay=0, ms=8000):
    dst, labels, _, _ = build("rom-mondo-smoke-test", delay=delay)
    err = bench(dst, f"wait 2500\npress AC\nwait {ms}\n", {"BENCH_A": "8000", "BENCH_B": "8000", "BENCH_M": f"{labels['A']:04X}"})
    m = [int(l.split()[1]) for l in err.splitlines() if l.startswith("MARK")]
    return [b - a for a, b in zip(m, m[1:])]


def record_gif(path, ms=125, secs=24):
    """Every distinct frame the emulator shows, one GIF frame each (so frames run at 8 fps whatever they took)."""
    from PIL import Image
    dst, _, _, _ = build()
    rec = os.path.join(ROOT, "out", "mondo-smoke-rec"); os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    bench(dst, f"wait 2500\npress AC\nscale 3\nwait 300\nhold {secs * 1000}\nrecord {rec} 10\npress UP\nrecord off\n",
          {"BENCH_A": "8000", "BENCH_B": "8000"})
    fr, last = [], None
    for f in sorted(os.listdir(rec)):
        im = Image.open(os.path.join(rec, f)).convert("L"); b = np.array(im)[1::3, 1::3][:64, :96] >= 128
        if last is None or (b != last).any(): fr.append(im); last = b
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0)
    return len(fr)


if __name__ == "__main__":
    _, _, ncode, ntab = build()
    print(f"code {ncode} bytes, tables {ntab} bytes, {ncode + ntab} in all")
    want = M.frames(64)
    bad = 0
    for n in (1, 2, 5, 12, 25, 40, 63):
        got = shoot(n); d = int((got != want[n - 1]).sum()); bad += d > 0
        print(f"frame {n}: {d} pixels unlike the model")
    p = periods()
    if p: print(f"frame cycles: min {min(p)}, mean {sum(p) // len(p)}, max {max(p)} ({len(p)} frames)")
    print("all frames match" if not bad else f"{bad} frames differ")
    if sys.argv[1:2] == ["gif"]:
        print("recorded", record_gif(os.path.join(HERE, "smoke-native.gif")), "frames")
