#!/usr/bin/env python3
"""The stellated dodecahedron on the fx-7000G: stream.py's frames, drawn natively.

Per frame: the point slots and the edge list are brought up to date from the stream; every edge
goes through the docking game's edge walker (examples/space/flight.py's "sw": a boundary or a
one-pixel line of toggles in the edge-flag buffer, the boundary moved a column right when its
face is on its left); then the docking game's screen pass fills each row by a running xor, writes
the LCD and clears the buffer.

    python3 examples/stellar/player.py            # check frames on the emulator, build out/rom-stellar
    python3 examples/stellar/player.py gif        # also record examples/stellar/stellar.gif
    python3 examples/stellar/player.py dungeon [gif]   # the dungeon walk: out/rom-dungeon, dungeon.gif
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir, os.pardir)
sys.path[:0] = [HERE, os.path.join(ROOT, "tools"), os.path.join(ROOT, "examples", "space")]
_argv = sys.argv; sys.argv = sys.argv[:1]             # flight.py reads its mode from argv: the plain one
import flight as FL
sys.argv = _argv
import extrom
import model as M
import stream as S
from asm import Asm, CMD, DAT

FB, ROWHI, BITY, MODE_ = FL.FB, FL.ROWHI, FL.BITY, FL.MODE_
CODE = 0x8000
FTAB = 0xA800                    # frame addresses: low bytes, then high bytes a page later
PT = 0x4800                      # the slots: x, 0, y, 0 each (128: two pages)
EL, ELN, FRN = 0x4A00, 0x4C00, 0x4C01   # the edge list (2 bytes each, two pages); its length; the frame number
DELAY = 0                        # extra wait per frame (units of 256 short loops)


def build_code(nblobs, first=0, loop=True, delay=DELAY):
    a = Asm(CODE)
    a.pst("IE", 0); a.pst("IF", 0x01)
    a.ld(0x40, 0x14); a.stlem(0x40, 0x40, CMD)               # display on
    a.ldm_fill(0x70, 0x77, 0)                                 # clear the flag buffer
    a.ldw(2, FB + 7); a.ld(0x46, 8)
    a.label("clb"); a.ld0(0x3A, 7); a.ld(0x47, 12)
    a.label("clr"); a.stm(0x70, 0x73, ireg=2); a.stm(0x74, 0x77, ireg=2)
    a.sb(0x47, 1); a.jmp("clr", cc="NZ")
    a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp("clb", cc="NZ")
    a.ldw(2, PT - 1)                                          # the slots' zero bytes
    for _ in range(64): a.stm(0x70, 0x77, ireg=2)
    a.ldw(2, ELN); a.st_imm(2, 0, "w")
    a.ldw(2, FRN); a.st_imm(2, first, "w")                  # the frame number (RAM: the screen pass uses $31)
    a.label("A")
    a.ldw(2, FRN); a.ld_io(0x31, 2, 0)
    a.ldw(0, FTAB); a.ld_ro(0x40, 0x31); a.ld(0x78, (FTAB >> 8) + 1); a.ld_ro(0x41, 0x31)
    a.movrr0(0x39, 0x40); a.movrr0(0x21, 0x41); a.movrr(0x79, 0x21)          # I1 = the frame's bytes
    # points: 16 mask bytes (two halves of 64 slots, a page each), then per set slot a delta byte or x, y
    a.ld(0x7A, PT >> 8); a.ld(0x76, 2)                        # I2 hi: the half's page; $76: halves to go
    a.label("ph"); a.ldm(0x60, 0x67, ireg=1)
    a.ld(0x70, 0)                                             # $70: 4 x the slot in this half
    a.ld(0x71, 8)
    a.label("pm"); a.movrr0(0x10, 0x60); a.movrr(0x68, 0x10)  # the next mask byte -> $68, the rest down
    for k in range(7): a.movrr0(0x10, 0x61 + k); a.movrr(0x60 + k, 0x10)
    a.ld(0x72, 8)
    a.label("pb"); a.biu(0x68); a.jmp("pn", cc="C", neg=True)
    a.movrr0(0x3A, 0x70)                                      # I2 = the slot's x
    a.ldm(0x69, 0x69, ireg=1)
    a.bit_i(0x69, 0x80); a.jmp("pa", cc="NZ")                 # top bit clear: absolute
    a.ld_io(0x10, 2, 0); a.ld_io(0x11, 2, 2)                  # x, y now
    a.movrr0(0x12, 0x69); a.movrr(0x6B, 0x12); a.did(0x6B); a.an(0x6B, 7)
    a.addrr(0x6B, 0x10); a.sb(0x6B, 4); a.movrr0(0x10, 0x6B)  # x += sss - 4
    a.movrr(0x6B, 0x12); a.an(0x6B, 15)
    a.addrr(0x6B, 0x11); a.sb(0x6B, 8); a.movrr0(0x11, 0x6B)  # y += dddd - 8
    a.jmp("ps")
    a.label("pa"); a.movrr0(0x10, 0x69); a.ldm(0x11, 0x11, ireg=1, bank1=False)
    a.label("ps"); a.st_io(0x10, 2, 0); a.st_io(0x11, 2, 2)
    a.label("pn"); a.sb(0x70, -4 & 0xFF)
    a.sb(0x72, 1); a.jmp("pb", cc="NZ")
    a.sb(0x71, 1); a.jmp("pm", cc="NZ")
    a.sb(0x7A, -1 & 0xFF); a.sb(0x76, 1); a.jmp("ph", cc="NZ")
    # edges: keep the masked ones (compacted in place), then append the new ones
    a.ldw(0, EL); a.ldw(2, EL - 1); a.ld(0x73, 0)             # $73: the new count
    a.ldw(2, ELN); a.ld_io(0x12, 2, 0); a.movrr(0x74, 0x12)   # $74: the old count
    a.ldw(2, EL - 1); a.ld(0x72, 1)
    a.an(0x74, 0xFF); a.jmp("en", cc="NZ", neg=True)
    a.label("ek"); a.sb(0x72, 1); a.jmp("ek1", cc="NZ")
    a.ldm(0x68, 0x68, ireg=1); a.ld(0x72, 8)
    a.label("ek1"); a.ldm(0x10, 0x11, ireg=0, bank1=False); a.biu(0x68); a.jmp("ek2", cc="C", neg=True)
    a.stm(0x10, 0x11, ireg=2, bank1=False); a.sb(0x73, -1 & 0xFF)
    a.label("ek2"); a.sb(0x74, 1); a.jmp("ek", cc="NZ")
    a.label("en"); a.ldm(0x74, 0x74, ireg=1); a.an(0x74, 0xFF); a.jmp("ed", cc="NZ", neg=True)
    a.label("enl"); a.ldm(0x10, 0x11, ireg=1, bank1=False); a.stm(0x10, 0x11, ireg=2, bank1=False)
    a.sb(0x73, -1 & 0xFF); a.sb(0x74, 1); a.jmp("enl", cc="NZ")
    a.label("ed"); a.movrr0(0x33, 0x73); a.ldw(2, ELN); a.st_io(0x33, 2, 0)
    # draw: per edge its ends, then the walker (it keeps bank-0 $30-$37)
    a.ld0(0x32, 0); a.ld0(0x37, EL >> 8); a.an0(0x33, 0xFF); a.jmp("fill", cc="NZ", neg=True)
    a.label("dl")                                             # the edge (bank 0 $37:$32): (2 a | double, 2 b)
    a.movrr(0x59, 0x32); a.movrr0(0x39, 0x59); a.movrr(0x79, 0x37); a.ldm_io(0x34, 0x35, 1, 0)
    a.movrr(MODE_, 0x34); a.an(MODE_, 1)                      # 1: a line
    def slot(src, dst, k):                                    # I1 = PT + 4 slot: 2 slot doubled, its top bit the page
        a.movrr(0x59, src); a.an(0x59, 0xFE); a.ld(0x79, PT >> 8); a.biu(0x59)
        a.jmp(f"dp{k}", cc="C", neg=True); a.ld(0x79, (PT >> 8) + 1)
        a.label(f"dp{k}"); a.movrr0(0x39, 0x59); a.ldm_io(dst, dst + 3, 1, 0)
    slot(0x34, 0x18, 0)                                       # A: x, 0, y, 0
    slot(0x35, 0x1C, 1)                                       # B
    a.an(MODE_, 0xFF); a.jmp("dw", cc="NZ")                   # a boundary: B below A -> one column right
    a.movrr(0x46, 0x1A); a.subrr(0x46, 0x1E); a.jmp("dw", cc="C", neg=True)
    a.ad(0x18, 1); a.ad(0x1C, 1)
    a.label("dw"); a.label("dsw"); a.cal("sw"); a.label("dr")
    a.ad(0x32, 2); a.an0(0x32, 0xFF); a.jmp("dq", cc="NZ"); a.ad(0x37, 1)
    a.label("dq"); a.movrr(0x59, 0x33); a.sb(0x59, 1); a.movrr0(0x33, 0x59); a.jmp("dl", cc="NZ")
    # the screen: the docking game's pass (fill by a running xor, write, clear)
    a.label("fill")
    a.ldm_fill(0x70, 0x77, 0)
    a.ldw(0, FB + 8); a.ldw(2, FB + 7)
    for half in (0, 1):
        p1 = (0x4 << 1) | half
        a.ld(0x40, 0x02 | (p1 << 4)); a.ld(0x41, 0); a.ld(0x42, 0); a.stlem(0x40, 0x42, CMD)
        a.ld(0x46, 4)
        a.label(f"lfx{half}"); a.ld0(0x38, 8); a.ld0(0x3A, 7); a.ld(0x47, 12); a.ld0(0x30, 0)
        a.label(f"lfy{half}")
        a.ldm(0x48, 0x4F, ireg=0); a.xorrr(0x48, 0x30)
        for k in range(7): a.movrr0(0x31, 0x48 + k); a.xorrr(0x49 + k, 0x31)
        a.movrr0(0x30, 0x4F); a.swpm(0x48, 0x08, 8)
        a.stlem(0x48, 0x4F, DAT); a.stm(0x70, 0x77, ireg=2)
        a.sb(0x47, 1); a.jmp(f"lfy{half}", cc="NZ")
        a.sb(0x78, -1 & 0xFF); a.sb(0x7A, -1 & 0xFF); a.sb(0x46, 1); a.jmp(f"lfx{half}", cc="NZ")
    a.label("FRAME")
    a.label("B")
    if not loop: a.jmp("B")
    if delay:
        a.ld(0x58, delay); a.ld(0x59, 0)
        a.label("dly"); a.sb(0x59, 1); a.jmp("dly", cc="NZ"); a.sb(0x58, 1); a.jmp("dly", cc="NZ")
    a.ldw(2, FRN); a.ld_io(0x31, 2, 0); a.ad(0x31, 1)
    a.movrr(0x5A, 0x31); a.sb(0x5A, nblobs); a.jmp("fs", cc="NZ"); a.ld0(0x31, 1)   # after the last: frame 1
    a.label("fs"); a.st_io(0x31, 2, 0); a.jmp("A")
    # the docking game's edge walker, whole (the parts this player doesn't reach stay unused)
    FL.emit_solid(a, a, a, a, a, a, a)
    a.label("div"); a.label("cvx"); a.rtn()
    return a




def layout(taken, blobs):
    free = [(0x0000, 0x4000)] + list(extrom.high_free())
    for t0, t1 in taken:
        nf = []
        for lo, hi in free:
            if t1 <= lo or hi <= t0: nf.append((lo, hi)); continue
            if lo < t0: nf.append((lo, t0))
            if t1 < hi: nf.append((t1, hi))
        free = nf
    adr = []
    for d in blobs:
        k = next(i for i, (lo, hi) in enumerate(free) if hi - lo >= len(d))
        lo, hi = free[k]; free[k] = (lo + len(d), hi); adr.append(lo)
    return adr, sum(hi - lo for lo, hi in free)


def build(blobs, first=0, loop=True, name="rom-stellar", delay=DELAY):
    a = build_code(len(blobs), first, loop, delay); code = a.assemble()
    assert CODE + len(code) <= FTAB, hex(CODE + len(code))
    rows = bytes((FB >> 8) + (y >> 3) for y in range(64)) + bytes(y & 7 for y in range(64)) + bytes(8 * (y & 7) for y in range(64))
    adr, spare = layout([(CODE, CODE + len(code)), (FTAB, FTAB + 0x200), (ROWHI, ROWHI + 0x100)], blobs)
    ftab = bytes([x & 0xFF for x in adr] + [0] * (256 - len(adr)) + [x >> 8 for x in adr])
    dst = os.path.join(ROOT, "out", name); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "rom")):
        open(os.path.join(dst, f), "wb").write(open(os.path.join(ROOT, "rom", f), "rb").read())
    rom1 = bytearray(open(os.path.join(dst, "rom1.bin"), "rb").read())
    for o in range(0x8000):
        if not any(k0 <= o < k1 for k0, k1 in extrom.KEEP): rom1[o] = 0xFF
    extrom.place(rom1, [(CODE, code), (FTAB, ftab), (ROWHI, rows), (BITY, bytes(FL.L.BIT[y & 7] for y in range(64)))] + list(zip(adr, blobs)))
    rom1[0x7138:0x713B] = bytes([0x70, CODE >> 8, CODE & 0xFF])
    open(os.path.join(dst, "rom1.bin"), "wb").write(rom1)
    return dst, a.labels, len(code), spare


MHZ_K = 910                                        # the emulated clock, kHz


def record(dst, labels, seconds, rec):
    """Every frame the emulator draws (a shot at FRAME, once the LCD is written): images and cycle times."""
    from PIL import Image
    os.makedirs(rec, exist_ok=True)
    for f in os.listdir(rec): os.remove(os.path.join(rec, f))
    sc = os.path.join(ROOT, "out", "stellar.txt")
    open(sc, "w").write(f"wait 2500\npress AC\nrecord {rec} 100\nwait {seconds * 1000}\nrecord off\n")
    err = subprocess.run([os.path.join(ROOT, "build", "fxbench"), "-d", dst, sc], capture_output=True, text=True,
                         env=dict(os.environ, BENCH_A="0000", BENCH_B="0000", BENCH_SHOT=f"{labels['FRAME']:04X}")).stderr
    t = [int(l.split()[2]) for l in err.splitlines() if l.startswith("SHOT ")]
    files = sorted(f for f in os.listdir(rec) if f.endswith(".pgm"))[:len(t)]
    return [np.array(Image.open(os.path.join(rec, f)).convert("L")) for f in files], t


def lcd_of(img):
    """The emulator's shot at scale 1 -> 64 x 96 booleans (black)."""
    if img.shape != (64, 96):
        from PIL import Image
        img = np.array(Image.fromarray(img).resize((96, 64), Image.NEAREST))
    return img < 128


if __name__ == "__main__":
    DUN = "dungeon" in sys.argv[1:]                      # the dungeon walk (dungeon.py) instead of the polyhedron
    if DUN: import dungeon
    NAME = "dungeon" if DUN else "stellar"
    fr = dungeon.frames() if DUN else M.frames(); blobs = S.encode(fr)
    want = [M.rasterise(*f) for f in fr]
    dst, labels, ncode, spare = build(blobs, name=f"rom-{NAME}")
    shots, t = record(dst, labels, 30, os.path.join(ROOT, "out", f"{NAME}-frames"))
    k0 = int(np.argmin([(lcd_of(shots[0]) != w).sum() for w in want]))     # where the recording came in
    bad = [k for k, im in enumerate(shots) if not (lcd_of(im) == want[(k0 + k) % len(fr)]).all()]
    dt = np.diff(t) / MHZ_K
    print(f"from frame {k0}: {len(shots)} frames recorded (the loop wraps at {len(fr)}), {len(bad)} differ from the model {bad[:10]}; "
          f"{dt.mean():.0f} ms a frame ({1000 / dt.mean():.1f} fps, slowest {dt.max():.0f} ms); "
          f"code {ncode} B, stream {sum(map(len, blobs))} B, ROM left {spare} B")
    if "gif" in sys.argv[1:]:                          # one loop at the calculator's own speed
        from PIL import Image
        n = len(fr); shots, t = record(dst, labels, int(n * 0.45) + 25, os.path.join(ROOT, "out", f"{NAME}-frames"))
        k0 = int(np.argmin([(lcd_of(shots[0]) != w).sum() for w in want]))
        s0 = (n - k0) % n                              # the shot of frame 0
        ims = [Image.fromarray(np.where(lcd_of(shots[s0 + k]), 40, 200).astype(np.uint8)).resize((288, 192), Image.NEAREST)
               for k in range(n)]
        ms = [round((t[s0 + k + 1] - t[s0 + k]) / MHZ_K / 10) * 10 for k in range(n)]
        out = os.path.join(HERE, f"{NAME}.gif")
        ims[0].save(out, save_all=True, append_images=ims[1:], duration=ms, loop=0, optimize=True)
        print(f"{out}: {n} frames, {sum(ms) / 1000:.1f} s")
